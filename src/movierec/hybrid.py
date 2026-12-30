"""混合推荐引擎：把 MF / ItemCF / 内容 / 热度四路分数标准化后加权融合。"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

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
        self, user_id: int, k: int = 10, strategy: str = "hybrid", exclude_seen: bool = True
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """返回候选 item 索引、融合分、以及各分量标准化后的分数。"""
        user = self.user_idx(user_id)
        if user is None:
            raise KeyError(f"user {user_id} 不在训练集中")
        comps = self.component_scores(user)
        seen = self.train_by_user[user]["items"] if exclude_seen else np.array([], dtype=np.int64)
        mask = np.ones(self.dataset.n_items, dtype=bool)
        mask[seen] = False
        weights = self.weights_for(strategy)
        blended = np.zeros(self.dataset.n_items, dtype=np.float64)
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
            blended = _zscore(self.popularity, mask)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return idx, np.array([]), normalized
        take = min(k, idx.size)
        top = np.argpartition(-blended[idx], take - 1)[:take]
        top = top[np.argsort(-blended[idx][top])]
        return idx[top], blended[idx][top], normalized

    # ---------------------------------------------------------------- 对外 API
    def recommend(
        self, user_id: int, k: int = 10, strategy: str = "hybrid", exclude_seen: bool = True
    ) -> list[dict]:
        idx, scores, _ = self.rank(user_id, k=k, strategy=strategy, exclude_seen=exclude_seen)
        out = []
        for pos, (item, score) in enumerate(zip(idx, scores), start=1):
            movie = self.movie_lookup.get(int(self.dataset.item_ids[item]))
            if movie is None:
                continue
            out.append(
                {
                    "rank": pos,
                    **movie,
                    **self._popularity_stats(int(item)),
                    "score": round(float(score), 4),
                    "predicted_rating": self.predicted_rating(user_id, int(self.dataset.item_ids[item])),
                    "reasons": self.explain(user_id, item),
                }
            )
        return out

    def predicted_rating(self, user_id: int, movie_id: int) -> float | None:
        """对 (user, movie) 的显式评分预测，越界裁剪到 [0.5, 5]。"""
        user = self.user_idx(user_id)
        item = self.item_idx(movie_id)
        if user is None or item is None or self.mf is None:
            return None
        value = float(self.mf.predict(np.array([user]), np.array([item]))[0])
        return round(float(np.clip(value, 0.5, 5.0)), 2)

    def explain(self, user_id: int, item: int, limit: int = 3) -> list[str]:
        """从 ItemCF 邻居、内容近邻、类型命中三个角度给出可视化理由。"""
        user = self.user_idx(user_id)
        if user is None:
            return []
        reasons: list[str] = []
        history = self.train_by_user[user]
        liked = history["items"][history["ratings"] >= self.settings.relevance_threshold]
        liked_set = set(int(x) for x in liked.tolist())
        rating_of = dict(zip((int(x) for x in history["items"]), history["ratings"]))
        if self.item_cf is not None and self.item_cf.sim is not None and liked_set:
            row = self.item_cf.sim.getrow(int(item))
            # 按相似度降序取证据，而不是按索引顺序随便挑两个邻居
            hits = sorted(
                ((float(s), int(c)) for c, s in zip(row.indices, row.data) if int(c) in liked_set),
                reverse=True,
            )[:2]
            for _, h in hits:
                reasons.append(f"你看过的《{self._title(int(self.dataset.item_ids[h]))}》({rating_of[h]:.1f}星) 与其高度相关")
        if self.content is not None and liked_set:
            nbrs, sims = self.content.similar(int(item), k=self.content.k)
            hit = next(((int(n), float(s)) for n, s in zip(nbrs, sims) if int(n) in liked_set), None)
            if hit:
                reasons.append(
                    f"内容特征与《{self._title(int(self.dataset.item_ids[hit[0]]))}》相似({hit[1]:.2f})"
                )
        genres = self.movie_lookup[int(self.dataset.item_ids[item])]["genres"]
        top_genres = self.top_genres(user_id, k=3)
        matched = [g for g in genres if g in top_genres]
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
            for g in self.movie_lookup[int(self.dataset.item_ids[item])]["genres"]:
                counter[g] = counter.get(g, 0) + 1
        return [g for g, _ in sorted(counter.items(), key=lambda kv: -kv[1])[:k]]

    def similar_movies(
        self, movie_id: int, k: int = 10, strategy: str = "content"
    ) -> list[dict]:
        item = self.item_idx(movie_id)
        if item is None:
            raise KeyError(f"movie {movie_id} 不在目录中")
        if strategy == "content":
            if self.content is None:
                return []
            idx, sims = self.content.similar(item, k=k)
        elif strategy == "cf":
            if self.item_cf is None or self.item_cf.sim is None:
                return []
            row = self.item_cf.sim.getrow(item)
            order = np.argsort(-row.data)[:k]
            idx, sims = row.indices[order], row.data[order]
        else:
            raise ValueError("strategy 只能是 content 或 cf")
        out = []
        for n, s in zip(idx, sims):
            movie = self.movie_lookup.get(int(self.dataset.item_ids[int(n)]))
            if movie is None or not np.isfinite(s):
                continue
            out.append(
                {
                    **movie,
                    **self._popularity_stats(int(n)),
                    "similarity": round(float(s), 4),
                }
            )
        return out[:k]

    def search(self, query: str, limit: int = 10) -> list[dict]:
        text = str(query).strip().lower()
        if not text:
            return []
        titles = self.dataset.movies["title"].astype(str)
        contains = titles.str.contains(re.escape(text), case=False, regex=True)
        rows = self.dataset.movies.loc[contains].head(limit)
        return [
            self.movie_lookup[int(m)] | {"exact": titles.iloc[pos].lower() == text}
            for pos, m in zip(rows.index, rows["movieId"])
        ]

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

