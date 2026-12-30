"""内容侧：类型 one-hot + 标签 TF-IDF + 年代 one-hot 的余弦相似。

负责冷启动与可解释性。额外支持 add_items() 增量插入用户录入的电影：
新物品只会改变「谁是 top-k」这件事，因此用 O(n·k + n·n_new) 的补丁合并，
而不是重算 n×n 的完整相似度矩阵。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms > 0, norms, 1.0)


def _genre_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(g).strip() for g in value if str(g).strip()]
    text = "" if pd.isna(value) else str(value)
    return [g.strip() for g in text.split("|") if g.strip()]


def _tag_text_of(tags, movie_id) -> str:
    if tags is None or len(tags) == 0 or "movieId" not in getattr(tags, "columns", []):
        return ""
    rows = tags.loc[tags["movieId"] == int(movie_id), "tag"]
    return " ".join(str(t).lower() for t in rows.tolist())


class ContentModel:
    """电影内容向量 = 类型 one-hot(稀有降权) + 标签 TF-IDF + 年代 one-hot。

    标签只覆盖 16% 的电影，因此类型是主干、标签是加分项；无标签电影退化为纯类型相似。
    """

    def __init__(
        self,
        k: int = 50,
        genre_weight: float = 1.0,
        tag_weight: float = 0.6,
        decade_weight: float = 0.45,
        max_tag_features: int = 800,
        chunk: int = 512,
    ):
        self.k = k
        self.genre_weight = genre_weight
        self.tag_weight = tag_weight
        self.decade_weight = decade_weight
        self.max_tag_features = max_tag_features
        self.chunk = chunk
        self.features: np.ndarray | None = None
        self.neighbors: np.ndarray | None = None
        self.scores: np.ndarray | None = None
        self.item_ids_: np.ndarray | None = None
        self.genres_: list[str] = []
        self.genre_pos_: dict[str, int] = {}
        self.decade_pos_: dict[str, int] = {}
        self.vectorizer_: TfidfVectorizer | None = None

    # ------------------------------------------------------------------ 拟合
    def fit(self, movies: pd.DataFrame, tags: pd.DataFrame, item_ids: np.ndarray) -> "ContentModel":
        self.item_ids_ = np.asarray(item_ids)
        info = self._info_frame(movies)

        genre_lists = [info["genres"].get(int(m), []) for m in self.item_ids_]
        universe = sorted({g for labels in genre_lists for g in _genre_list(labels)})
        self.genres_ = universe
        self.genre_pos_ = {g: i for i, g in enumerate(universe)}

        texts = [self._text_for(info, tags, int(m)) for m in self.item_ids_]
        self.vectorizer_ = None
        if any(t.strip() for t in texts):
            vec = TfidfVectorizer(sublinear_tf=True, stop_words="english",
                                  max_features=self.max_tag_features)
            try:
                vec.fit(texts)
                self.vectorizer_ = vec
            except ValueError:
                pass  # 语料只剩停用词：退化为「仅类型 + 年代」

        decades = sorted({self._decade_label(info["years"].get(int(m))) for m in self.item_ids_} - {""})
        self.decade_pos_ = {d: i for i, d in enumerate(decades)}

        self.features = self._encode(movies, tags, self.item_ids_)
        self._build_full_neighbors()
        return self

    @staticmethod
    def _info_frame(movies: pd.DataFrame) -> pd.DataFrame:
        frame = movies.drop_duplicates("movieId").set_index("movieId")
        out = pd.DataFrame(index=frame.index)
        if "genres" in frame.columns:
            out["genres"] = frame["genres"].map(_genre_list)
        else:
            out["genres"] = pd.Series([[] for _ in frame.index], index=frame.index, dtype=object)
        out["years"] = (
            pd.to_numeric(frame["year"], errors="coerce")
            if "year" in frame.columns
            else pd.Series(index=frame.index, dtype=float)
        )
        out["tags"] = frame["tag_text"] if "tag_text" in frame.columns else None
        return out

    @staticmethod
    def _text_for(info: pd.DataFrame, tags: pd.DataFrame, movie_id: int) -> str:
        if info["tags"] is not None:
            stored = info["tags"].get(movie_id)
            if isinstance(stored, str) and stored.strip():
                return stored
        return _tag_text_of(tags, movie_id)

    @staticmethod
    def _decade_label(year) -> str:
        if year is None or (isinstance(year, float) and np.isnan(year)):
            return ""
        try:
            value = float(year)
        except (TypeError, ValueError):
            return ""
        if not np.isfinite(value) or value < 1880:
            return ""
        return f"{int(value // 10 * 10)}s"

    def _encode(self, movies, tags, item_ids) -> np.ndarray:
        info = self._info_frame(movies)
        n = len(item_ids)
        genre_mat = np.zeros((n, max(1, len(self.genre_pos_))), dtype=np.float32)
        for row, mid in enumerate(item_ids):
            for g in info["genres"].get(int(mid), []):
                col = self.genre_pos_.get(g)
                if col is not None:
                    genre_mat[row, col] = 1.0
        # 稀有类型降权：避免两部都只有 Film-Noir 的片子被判为「完全相似」
        counts = genre_mat.sum(axis=0)
        idf = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        mean = idf.mean() if idf.size else 1.0
        genre_mat *= (idf / (mean or 1.0)).astype(np.float32)[None, :]

        if self.vectorizer_ is not None:
            texts = [self._text_for(info, tags, int(m)) for m in item_ids]
            tag_mat = self.vectorizer_.transform(texts).toarray().astype(np.float32)
        else:
            tag_mat = np.zeros((n, 0), dtype=np.float32)

        decade_mat = np.zeros((n, max(1, len(self.decade_pos_))), dtype=np.float32)
        for row, mid in enumerate(item_ids):
            col = self.decade_pos_.get(self._decade_label(info["years"].get(int(mid))))
            if col is not None:
                decade_mat[row, col] = 1.0

        feats = np.hstack([
            genre_mat * self.genre_weight,
            tag_mat * self.tag_weight,
            decade_mat * self.decade_weight,
        ])
        return _row_normalize(feats)

    # ------------------------------------------------------------------ 近邻
    def _build_full_neighbors(self) -> None:
        F = self.features
        n = F.shape[0]
        k = min(self.k, max(1, n - 1)) if n > 1 else 1
        neighbors = np.zeros((n, k), dtype=np.int64)
        scores = np.zeros((n, k), dtype=np.float32)
        for start in range(0, n, self.chunk):
            end = min(start + self.chunk, n)
            block = F[start:end] @ F.T
            rows = np.arange(start, end)
            block[rows - start, rows] = -np.inf
            idx = np.argsort(-block, axis=1)[:, :k]
            neighbors[start:end] = idx
            scores[start:end] = np.take_along_axis(block, idx, axis=1)
        self.neighbors = neighbors
        self.scores = np.clip(scores, 0.0, None)

    def add_items(self, movies: pd.DataFrame, tags: pd.DataFrame, item_ids) -> list[int]:
        """追加电影，返回实际新增的 movieId 列表。已存在的 id 只更新特征。"""
        item_ids = [int(m) for m in item_ids]
        F = self.features
        old_n = F.shape[0]
        known = {int(m) for m in self.item_ids_}
        fresh = [m for m in item_ids if m not in known]
        if not fresh:
            return []
        new_feats = self._encode(movies, tags, np.asarray(fresh))

        k = min(self.k, max(1, old_n + len(fresh) - 1))
        if self.neighbors.shape[1] < k:
            pad = k - self.neighbors.shape[1]
            self.neighbors = np.hstack([self.neighbors, np.zeros((old_n, pad), dtype=np.int64)])
            self.scores = np.hstack([self.scores, np.zeros((old_n, pad), dtype=np.float32)])
        elif self.neighbors.shape[1] > k:
            self.neighbors = self.neighbors[:, :k]
            self.scores = self.scores[:, :k]

        cross = F @ new_feats.T                      # (old_n, n_new) 只算新列
        new_idx = np.broadcast_to(
            old_n + np.arange(len(fresh), dtype=np.int64), (old_n, len(fresh))
        )
        merged_idx = np.hstack([self.neighbors, new_idx])
        merged_score = np.hstack([self.scores, cross])
        order = np.argsort(-merged_score, axis=1)[:, :k]
        self.neighbors = np.take_along_axis(merged_idx, order, axis=1)
        self.scores = np.take_along_axis(merged_score, order, axis=1)

        self.features = np.vstack([F, new_feats])
        self.item_ids_ = np.concatenate([self.item_ids_, np.asarray(fresh)])
        self._build_neighbors_for(fresh_count=len(fresh), k=k)
        return fresh

    def _build_neighbors_for(self, fresh_count: int, k: int) -> None:
        """给新物品建邻居表：它们要能看到全部物品，但要排除自己。"""
        F = self.features
        n = F.shape[0]
        start = n - fresh_count
        block = np.zeros((fresh_count, n), dtype=np.float32)
        for s in range(0, fresh_count, self.chunk):
            e = min(s + self.chunk, fresh_count)
            block[s:e] = F[start + s : start + e] @ F.T
        rows = np.arange(fresh_count)
        block[rows, start + rows] = -np.inf
        idx = np.argsort(-block, axis=1)[:, :k]
        self.neighbors = np.vstack([self.neighbors, idx.astype(np.int64)])
        self.scores = np.vstack(
            [self.scores, np.clip(np.take_along_axis(block, idx, axis=1), 0.0, None).astype(np.float32)]
        )

    # ------------------------------------------------------------------ 查询
    def similar(self, item_idx: int, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.neighbors is None or item_idx < 0 or item_idx >= self.features.shape[0]:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        k = k or self.k
        return self.neighbors[item_idx][:k], self.scores[item_idx][:k]

    def index_of(self, movie_id: int) -> int | None:
        hits = np.flatnonzero(self.item_ids_ == int(movie_id))
        return int(hits[0]) if hits.size else None

    def scores_for_likes(self, liked_idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """用户内容画像 = 喜爱电影特征向量的加权和，再与全库做余弦。"""
        n = self.features.shape[0]
        if len(liked_idx) == 0:
            return np.zeros(n, dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float32)
        profile = (self.features[liked_idx] * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(n, dtype=np.float32)
        return self.features @ (profile / norm)

    def profile_scores(self, profile: np.ndarray) -> np.ndarray:
        """直接用一个自定义内容画像（例如「我喜欢 Sci-Fi 且是 90 年代」）打分。"""
        vec = np.asarray(profile, dtype=np.float32)
        if vec.shape[0] != self.features.shape[1]:
            raise ValueError(f"画像维度 {vec.shape[0]} 与特征维度 {self.features.shape[1]} 不一致")
        norm = np.linalg.norm(vec)
        if norm == 0:
            return np.zeros(self.features.shape[0], dtype=np.float32)
        return self.features @ (vec / norm)

    def build_profile(self, genres=None, decades=None, keywords: str = "") -> np.ndarray:
        """把「类型 / 年代 / 关键词」这种稀疏人工偏好拼成一个内容画像向量。"""
        dim = self.features.shape[1]
        vec = np.zeros(dim, dtype=np.float32)
        n_genre = len(self.genre_pos_) or 1
        n_tag = len(self.vectorizer_.vocabulary_) if self.vectorizer_ is not None else 0
        decade_offset = n_genre + n_tag
        for g in genres or []:
            col = self.genre_pos_.get(str(g).strip())
            if col is not None:
                vec[col] = 1.0
        if keywords and self.vectorizer_ is not None:
            parsed = self.vectorizer_.transform([str(keywords).lower()]).toarray().astype(np.float32)
            vec[n_genre : n_genre + n_tag] = parsed[0]
        for d in decades or []:
            label = str(d).strip()
            if label and not label.endswith("s"):
                label = f"{int(float(label)) // 10 * 10}s"
            col = self.decade_pos_.get(label)
            if col is not None:
                vec[decade_offset + col] = 1.0
        return vec
