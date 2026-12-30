"""混合推荐引擎：把 MF / ItemCF / 内容 / 热度四路分数标准化后加权融合。"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .catalog import ExtendedCatalog
from .collaborative import BaselinePredictor, BiasedMF, ItemCF
from .config import Settings
from .content import ContentModel
from .dataset import Dataset


def _zscore(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """只在候选集上做标准化，避免把已看过的物品/冷启动零向量拉偏分布。"""
    if x is None:
        return np.zeros(len(mask))
    vals = x[mask] if mask.any() else x
    if vals.size < 2:
        return np.zeros_like(x, dtype=np.float64)
    std = float(vals.std())
    if std <= 1e-9:
        return np.zeros_like(x, dtype=np.float64)
    return (x - float(vals.mean())) / std


def apply_cold_start_quota(
    chosen: np.ndarray, blended: np.ndarray, pool: np.ndarray, slots: int, n_base: int
) -> np.ndarray:
    """新片保量：保证自定义/零交互电影至少占 slots 个展示位，从榜尾挤掉普通结果。

    用「槽位」而不是「加分」：z-score 空间里把一条只有 1/4 路有信号的分数抬进前列需要
    加 2σ 左右，既不可解释也会挤掉真正相关的结果；配额是工业界对新内容更常用的做法。
    """
    chosen = list(int(x) for x in chosen)
    if slots <= 0 or n_base <= 0:
        return np.asarray(chosen, dtype=np.int64)
    already = sum(1 for pos in chosen if pos >= n_base)
    need = min(slots, len(chosen)) - already
    if need <= 0:
        return np.asarray(chosen, dtype=np.int64)
    selected = set(chosen)
    candidates = [int(p) for p in pool if p >= n_base and int(p) not in selected]
    if not candidates:
        return np.asarray(chosen, dtype=np.int64)
    candidates.sort(key=lambda p: -float(blended[p]))
    fillers = candidates[:need]
    keep = [p for p in chosen if p < n_base][: len(chosen) - len(fillers)]
    return np.asarray(keep + fillers, dtype=np.int64)


class RecommenderEngine:
    def __init__(
        self,
        dataset: Dataset,
        mf: BiasedMF,
        item_cf: ItemCF,
        content: ContentModel,
        baseline: BaselinePredictor,
        settings: Settings = None,
        train_ratings: pd.DataFrame | None = None,
    ):
        self.dataset = dataset
        self.mf = mf
        self.item_cf = item_cf
        self.content = content
        self.baseline = baseline
        self.settings = settings or Settings()
        self.train_by_user = self._index_by_user(
            dataset, dataset.ratings if train_ratings is None else train_ratings
        )
        self.item_count, self.item_mean = self._item_stats(
            dataset, dataset.ratings if train_ratings is None else train_ratings
        )
        self.movie_lookup = dataset.movie_table()
        for mid in dataset.item_ids:
            self.movie_lookup.setdefault(
                int(mid),
                {"movie_id": int(mid), "title": f"movie #{int(mid)}",
                 "year": None, "genres": [], "imdb_id": None},
            )
        self.popularity = baseline.bi.copy()
        self.genre_pos = {
            g: i
            for i, g in enumerate(
                sorted({g for info in self.movie_lookup.values() for g in info["genres"]})
            )
        }
        self.genre_matrix = self._build_genre_matrix()
        self.catalog = ExtendedCatalog(self)

    def _build_genre_matrix(self) -> np.ndarray:
        """(内置物品 × 类型) 指示矩阵，供人群先验直接打分。"""
        matrix = np.zeros((self.dataset.n_items, max(1, len(self.genre_pos))), dtype=np.float32)
        for pos, mid in enumerate(self.dataset.item_ids):
            info = self.movie_lookup.get(int(mid))
            if not info:
                continue
            for g in info["genres"]:
                col = self.genre_pos.get(g)
                if col is not None:
                    matrix[pos, col] = 1.0
        return matrix

    # ------------------------------------------------------------ 统一位置空间
    def resolve_id(self, position: int) -> int:
        return self.catalog.movie_id(int(position))

    def resolve_info(self, position: int) -> dict | None:
        return self.catalog.info(int(position))

    def _stats_for(self, position: int) -> dict:
        if position >= self.catalog.n_base:
            return {"rating_count": 0, "mean_rating": None, "cold_start": True}
        stats = self._popularity_stats(int(position))
        stats["cold_start"] = False
        return stats

    # ---------------------------------------------------------------- 基础设施
    def _item_stats(self, dataset: Dataset, ratings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """训练集内的 (评分人数, 平均分)，用于前端展示，避免把留出集信息透出去。"""
        matrix = dataset.rating_matrix(ratings)
        counts = np.asarray((matrix > 0).sum(axis=0)).ravel()
        sums = np.asarray(matrix.sum(axis=0)).ravel()
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        return counts.astype(np.int32), means

    def _popularity_stats(self, item: int) -> dict:
        count = int(self.item_count[item])
        return {
            "rating_count": count,
            "mean_rating": round(float(self.item_mean[item]), 2) if count else None,
        }

    def _index_by_user(
        self, dataset: Dataset, ratings: pd.DataFrame
    ) -> dict[int, dict[str, np.ndarray]]:
        matrix = dataset.rating_matrix(ratings)
        out: dict[int, dict[str, np.ndarray]] = {}
        for user in range(dataset.n_users):
            row = matrix.getrow(user)
            out[user] = {
                "items": row.indices.astype(np.int64),
                "ratings": row.data.astype(np.float64),
            }
        return out

    def user_idx(self, user_id: int) -> int | None:
        return self.dataset.user_index.get(int(user_id))

    def item_idx(self, movie_id: int) -> int | None:
        return self.dataset.item_index.get(int(movie_id))

    def _title(self, movie_id: int) -> str:
        movie = self.movie_lookup.get(int(movie_id))
        return movie["title"] if movie else f"movie #{movie_id}"

    # ---------------------------------------------------------------- 分数组件
    def component_scores(self, user: int) -> dict[str, np.ndarray]:
        history = self.train_by_user.get(user, {"items": np.array([]), "ratings": np.array([])})
        items = history["items"]
        ratings = history["ratings"]
        liked_mask = ratings >= self.settings.relevance_threshold
        if not liked_mask.any() and len(ratings):
            liked_mask = ratings >= max(ratings) - 1e-9
        liked = items[liked_mask]
        if len(liked):
            weights = np.maximum(ratings[liked_mask] - float(ratings.mean()), 0.05)
        else:
            weights = np.array([])
        return {
            "mf": self.mf.rank_scores(user) if self.mf is not None else None,
            "item_cf": self.item_cf.rank_scores(user) if self.item_cf is not None else None,
            "content": self.content.scores_for_likes(liked, weights)
            if self.content is not None
            else None,
            "popularity": self.popularity,
        }

    def weights_for(self, strategy: str) -> dict[str, float]:
        s = self.settings
        table = {
            "hybrid": {
                "mf": s.weight_mf,
                "item_cf": s.weight_item_cf,
                "content": s.weight_content,
                "popularity": s.weight_popularity,
            },
            "mf": {"mf": 1.0},
            "item_cf": {"item_cf": 1.0},
            "content": {"content": 1.0},
            "popularity": {"popularity": 1.0},
        }
        if strategy not in table:
            raise ValueError(f"未知策略 {strategy}，可选: {sorted(table)}")
        return table[strategy]

    def rank(
        self,
        user_id: int,
        k: int = 10,
        strategy: str = "hybrid",
        exclude_seen: bool = True,
        cold_start_slots: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """返回候选 item 索引、融合分、以及各分量标准化后的分数。

        cold_start_slots 是产品层的新片保量曝光位，0 表示完全按模型分数排序。
        """
        user = self.user_idx(user_id)
        if user is None:
            raise KeyError(f"user {user_id} 不在训练集中")
        n_total = self.catalog.n_total
        comps = self.component_scores(user)
        comps = self.catalog.extend(comps, self.mf.P[user] if self.mf is not None else None)
        seen = self.train_by_user[user]["items"] if exclude_seen else np.array([], dtype=np.int64)
        mask = np.ones(n_total, dtype=bool)
        mask[seen] = False
        weights = self.weights_for(strategy)
        blended = np.zeros(n_total, dtype=np.float64)
        normalized: dict[str, np.ndarray] = {}
        for name, w in weights.items():
            raw = comps.get(name)
            if raw is None or w == 0:
                continue
            z = _zscore(np.asarray(raw, dtype=np.float64), mask)
            normalized[name] = z
            blended += w * z
        # 冷启动：没有任何历史时 blend 会退化成热度榜，这里显式兜底
        if not np.any(blended[mask]):
            blended = _zscore(self.catalog.full_scores(self.popularity), mask)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return idx, np.array([]), normalized
        take = min(k, idx.size)
        top = np.argpartition(-blended[idx], take - 1)[:take]
        top = top[np.argsort(-blended[idx][top])]
        chosen = apply_cold_start_quota(
            idx[top], blended, idx, int(cold_start_slots), self.catalog.n_base
        )
        order = np.argsort(-blended[chosen], kind="stable")
        chosen = chosen[order]
        return chosen, blended[chosen], normalized

    # ---------------------------------------------------------------- 对外 API
    def recommend(
        self,
        user_id: int,
        k: int = 10,
        strategy: str = "hybrid",
        exclude_seen: bool = True,
        cold_start_slots: int = 0,
    ) -> list[dict]:
        idx, scores, _ = self.rank(
            user_id, k=k, strategy=strategy, exclude_seen=exclude_seen,
            cold_start_slots=cold_start_slots,
        )
        out = []
        for pos, (item, score) in enumerate(zip(idx, scores), start=1):
            movie = self.resolve_info(int(item))
            if movie is None:
                continue
            out.append(
                {
                    "rank": pos,
                    **movie,
                    **self._stats_for(int(item)),
                    "score": round(float(score), 4),
                    "predicted_rating": self.predicted_rating(user_id, self.resolve_id(int(item))),
                    "reasons": self.explain(user_id, int(item)),
                }
            )
        return out

    def predicted_rating(self, user_id: int, movie_id: int) -> float | None:
        """对 (user, movie) 的显式评分预测，越界裁剪到 [0.5, 5]；新片用的是近似 q 向量。"""
        user = self.user_idx(user_id)
        item = self.catalog.position(movie_id)
        if user is None or item is None or self.mf is None:
            return None
        mu = self.mf.baseline.mu
        if item < self.catalog.n_base:
            value = float(self.mf.predict(np.array([user]), np.array([item]))[0])
        else:
            idx = item - self.catalog.n_base
            if idx >= len(self.catalog.custom_q):
                return None
            value = mu + self.mf.baseline.bu[user] + float(self.catalog.custom_q[idx] @ self.mf.P[user])
        return round(float(np.clip(value, 0.5, 5.0)), 2)

    def explain(self, user_id: int, item: int, limit: int = 3) -> list[str]:
        """从 ItemCF 邻居、内容近邻、类型命中三个角度给出可视化理由。"""
        user = self.user_idx(user_id)
        if user is None:
            return []
        reasons: list[str] = []
        n_base = self.catalog.n_base
        history = self.train_by_user[user]
        liked = history["items"][history["ratings"] >= self.settings.relevance_threshold]
        liked_set = set(int(x) for x in liked.tolist())
        rating_of = dict(zip((int(x) for x in history["items"]), history["ratings"]))
        if item >= n_base:
            reasons.append("你录入的新片：无共现数据，按内容相似度近似召回")
        if (
            self.item_cf is not None
            and self.item_cf.sim is not None
            and liked_set
            and item < n_base
        ):
            row = self.item_cf.sim.getrow(int(item))
            # 按相似度降序取证据，而不是按索引顺序随便挑两个邻居
            hits = sorted(
                ((float(s), int(c)) for c, s in zip(row.indices, row.data) if int(c) in liked_set),
                reverse=True,
            )[:2]
            for _, h in hits:
                reasons.append(f"你看过的《{self._title(self.resolve_id(h))}》({rating_of[h]:.1f}星) 与其高度相关")
        if self.content is not None and liked_set:
            nbrs, sims = self.content.similar(int(item), k=self.content.k)
            hit = next(((int(n), float(s)) for n, s in zip(nbrs, sims) if int(n) in liked_set), None)
            if hit:
                reasons.append(
                    f"内容特征与《{self._title(self.resolve_id(hit[0]))}》相似({hit[1]:.2f})"
                )
        info = self.resolve_info(int(item)) or {"genres": []}
        matched = [g for g in info["genres"] if g in self.top_genres(user_id, k=3)]
        if matched:
            reasons.append("命中你偏好的类型: " + " / ".join(matched))
        if not reasons:
            reasons.append("基于全库热度与偏好的探索性推荐")
        return reasons[:limit]

    def top_genres(self, user_id: int, k: int = 3) -> list[str]:
        user = self.user_idx(user_id)
        if user is None:
            return []
        history = self.train_by_user[user]
        liked = history["items"][history["ratings"] >= self.settings.relevance_threshold]
        counter: dict[str, int] = {}
        for item in liked:
            info = self.resolve_info(int(item)) or {"genres": []}
            for g in info["genres"]:
                counter[g] = counter.get(g, 0) + 1
        return [g for g, _ in sorted(counter.items(), key=lambda kv: -kv[1])[:k]]

    def similar_movies(
        self, movie_id: int, k: int = 10, strategy: str = "content"
    ) -> list[dict]:
        item = self.catalog.position(movie_id)
        if item is None:
            raise KeyError(f"movie {movie_id} 不在目录中")
        if strategy == "content":
            if self.content is None:
                return []
            idx, sims = self.content.similar(item, k=k)
        elif strategy == "cf":
            if self.item_cf is None or self.item_cf.sim is None:
                return []
            if item >= self.catalog.n_base:
                return []  # 自定义电影没有共现记录
            row = self.item_cf.sim.getrow(item)
            order = np.argsort(-row.data)[:k]
            idx, sims = row.indices[order], row.data[order]
        else:
            raise ValueError("strategy 只能是 content 或 cf")
        out = []
        for n, s in zip(idx, sims):
            movie = self.resolve_info(int(n))
            if movie is None or not np.isfinite(s):
                continue
            out.append(
                {
                    **movie,
                    **self._stats_for(int(n)),
                    "similarity": round(float(s), 4),
                }
            )
        return out[:k]

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """跨「内置目录 + 用户录入目录」的标题子串检索。"""
        text = str(query).strip().lower()
        if not text:
            return []
        titles = self.dataset.movies["title"].astype(str)
        contains = titles.str.contains(re.escape(text), case=False, regex=True)
        rows = self.dataset.movies.loc[contains]
        out = []
        for pos, m in zip(rows.index, rows["movieId"]):
            info = self.movie_lookup.get(int(m))
            if info:
                out.append(dict(info, exact=titles.iloc[pos].lower() == text, cold_start=False))
        for mid, info in self.catalog.custom_info.items():
            if text in str(info["title"]).lower():
                out.append(dict(info, exact=str(info["title"]).lower() == text, cold_start=True))
        out.sort(key=lambda d: (not d["exact"], d["title"]))
        return out[:limit]

    def user_profile(self, user_id: int) -> dict:
        user = self.user_idx(user_id)
        if user is None:
            raise KeyError(f"user {user_id} 不在训练集中")
        history = self.train_by_user[user]
        ratings = history["ratings"]
        return {
            "user_id": int(user_id),
            "rated_count": int(len(ratings)),
            "mean_rating": round(float(ratings.mean()), 3) if len(ratings) else None,
            "favorite_genres": self.top_genres(user_id),
            "top_rated": [
                self.movie_lookup[int(self.dataset.item_ids[i])]
                | {"rating": float(r)}
                for i, r in sorted(
                    zip(history["items"].tolist(), ratings.tolist()),
                    key=lambda kv: -kv[1],
                )[:5]
            ],
        }

