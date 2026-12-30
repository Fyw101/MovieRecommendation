"""扩展目录：把用户录入的电影并到推荐候选集里，不重训任何模型。

关键取舍
--------
自定义电影没有任何共现数据，所以：
- 内容路：可以精确算（类型/年代/标签都在用户输入里）；
- MF 路：用「内容近邻的 q 向量加权折叠」近似出一个 q_i，属于 cold-start 近似，不是学出来的；
- ItemCF 路 / 热度路：恒为 0（诚实边界，接口里用 cold_start 标记透出）。

近邻表用 ContentModel.add_items 做增量合并，因此录入一部新片是 O(n·k) 而不是重算 n×n。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GENRE_SCORE_SCALE = 1.0


class ExtendedCatalog:
    """维护「内置目录 + 用户目录」的统一位置空间（0..n_base-1 为内置）。"""

    def __init__(self, engine):
        self.engine = engine
        self.n_base = int(engine.dataset.n_items)
        self.custom_ids: list[int] = []
        self.custom_info: dict[int, dict] = {}
        self.custom_q: list[np.ndarray] = []          # 每个自定义电影的近似物品向量
        self.custom_prior: list[np.ndarray] = []       # 类型指示向量（人群先验用）

    # ------------------------------------------------------------------ 属性
    @property
    def n_total(self) -> int:
        return self.n_base + len(self.custom_ids)

    @property
    def n_custom(self) -> int:
        return len(self.custom_ids)

    def is_custom(self, position: int) -> bool:
        return position >= self.n_base

    def movie_id(self, position: int) -> int:
        if position < self.n_base:
            return int(self.engine.dataset.item_ids[position])
        return self.custom_ids[position - self.n_base]

    def position(self, movie_id: int) -> int | None:
        pos = self.engine.dataset.item_index.get(int(movie_id))
        if pos is not None:
            return int(pos)
        if int(movie_id) in self.custom_ids:
            return self.n_base + self.custom_ids.index(int(movie_id))
        return None

    def info(self, position: int) -> dict | None:
        if position < self.n_base:
            return self.engine.movie_lookup.get(self.movie_id(position))
        return self.custom_info.get(self.movie_id(position))

    def genre_vector(self, genres) -> np.ndarray:
        vec = np.zeros(len(self.engine.genre_pos), dtype=np.float32)
        for g in genres or []:
            col = self.engine.genre_pos.get(str(g).strip())
            if col is not None:
                vec[col] = 1.0
        return vec

    # ------------------------------------------------------------------ 同步
    def sync(self, store) -> dict:
        """把 SQLite 里的自定义电影接进内容索引与候选集，返回新增摘要。"""
        movies = store.list_movies(limit=max(1, store.count_movies()))
        return self.replace(movies)

    def replace(self, movies: list[dict]) -> dict:
        wanted = {int(m["movie_id"]) for m in movies}
        known = set(self.custom_ids)
        if wanted == known:
            return {"added": [], "removed": [], "n_custom": len(self.custom_ids)}

        if known - wanted:
            # 删除无法增量回滚（近邻表是按位置存的下标数组），整体重建后
            # 必须把剩下的电影全部重新加回来，否则会出现「库里有、目录没有」
            self._reset_to_base()
            keep = sorted(wanted)
        else:
            keep = sorted(wanted - known)

        if keep:
            keep_set = set(keep)
            frames = [m for m in movies if int(m["movie_id"]) in keep_set]
            self._append(frames)

        return {
            "added": keep,
            "removed": sorted(known - wanted),
            "n_custom": len(self.custom_ids),
        }

    def _append(self, frames: list[dict]) -> None:
        frame = pd.DataFrame(
            [
                {
                    "movieId": int(m["movie_id"]),
                    "title": m["title"],
                    "year": m.get("year"),
                    "genres": m.get("genres") or [],
                    "tag_text": m.get("tags") or "",
                }
                for m in frames
            ]
        )
        empty_tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
        added = self.engine.content.add_items(frame, empty_tags, frame["movieId"].to_numpy())
        base = self.engine
        for movie in frames:
            mid = int(movie["movie_id"])
            if mid not in set(int(x) for x in added):
                continue
            self.custom_ids.append(mid)
            self.custom_info[mid] = {
                "movie_id": mid,
                "title": movie["title"],
                "year": movie.get("year"),
                "genres": list(movie.get("genres") or []),
                "imdb_id": movie.get("imdb_id"),
                "cold_start": True,
            }
            pos = base.content.index_of(mid)
            if pos is None:
                continue
            self.custom_q.append(self._fold_item_vector(pos))
            self.custom_prior.append(self.genre_vector(movie.get("genres")))

    def _reset_to_base(self) -> None:
        """删除自定义电影：重建内容索引（低频操作，直接全量重建最省心）。"""
        base = self.engine
        base.content.fit(base.dataset.movies, base.dataset.tags, base.dataset.item_ids)
        self.custom_ids.clear()
        self.custom_info.clear()
        self.custom_q.clear()
        self.custom_prior.clear()
        self.n_base = int(base.dataset.n_items)

    def _fold_item_vector(self, content_position: int) -> np.ndarray:
        """用内容近邻的物品向量加权平均，近似出这个新片的 q（cold-start fold-in）。"""
        dims = self.engine.mf.Q.shape[1] if self.engine.mf is not None else 0
        if not dims:
            return np.zeros(dims, dtype=np.float32)
        nbrs, sims = self.engine.content.similar(content_position, k=10)
        weights = np.asarray(sims, dtype=np.float64)
        total = float(weights.sum())
        acc = np.zeros(dims, dtype=np.float64)
        for pos, w in zip(nbrs, weights):
            pos = int(pos)
            if pos < self.n_base and w > 0:
                acc += self.engine.mf.Q[pos] * w
        if total <= 0:
            return np.zeros(dims, dtype=np.float32)
        # 收缩 0.5：近似向量的置信度低于训练得到的向量
        return (acc / total * 0.5).astype(np.float32)

    # ------------------------------------------------------------------ 打分
    def full_scores(self, base_scores) -> np.ndarray:
        """把只覆盖内置目录的分数补长到完整候选集（新片补 0，不虚构热度）。"""
        values = np.asarray(base_scores, dtype=np.float64)
        if not self.custom_ids or len(values) >= self.n_total:
            return values
        return np.concatenate([values, np.zeros(self.n_total - len(values), dtype=np.float64)])

    def extend(self, components: dict[str, np.ndarray], user_vector: np.ndarray | None) -> dict[str, np.ndarray]:
        """把每一路的分数向量补长到 n_total。"""
        if not self.custom_ids:
            return components
        for name, values in components.items():
            if values is None:
                continue
            length = self.n_total - len(values)
            if length <= 0:
                continue
            if name == "mf" and user_vector is not None and self.custom_q:
                extra = np.array(
                    [float(q @ user_vector) for q in self.custom_q], dtype=np.float64
                )
            elif name == "popularity" and self.custom_prior:
                extra = np.zeros(length, dtype=np.float64)
            else:
                extra = np.zeros(length, dtype=np.float64)
            components[name] = np.concatenate([values, extra])
        return components

    def prior_scores(self, lifts: np.ndarray) -> np.ndarray | None:
        """人群先验在完整候选集（含自定义电影）上的打分。"""
        if lifts is None or not lifts.size:
            return None
        base = self.engine.genre_matrix @ lifts
        if self.custom_prior:
            extra = np.vstack(self.custom_prior) @ lifts
            return np.concatenate([base, extra])
        return base
