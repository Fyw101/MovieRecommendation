"""内容侧：类型 one-hot + 用户标签 TF-IDF 的余弦相似，负责冷启动与可解释性。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms > 0, norms, 1.0)


class ContentModel:
    """电影内容向量 = 类型 one-hot(权重 w_genre) + 标签 TF-IDF(权重 w_tag)。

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
        self.genres_: list[str] = []

    def fit(
        self,
        movies: pd.DataFrame,
        tags: pd.DataFrame,
        item_ids: np.ndarray,
        genre_counts: pd.Series | None = None,
    ) -> "ContentModel":
        n = len(item_ids)
        info = movies.drop_duplicates("movieId").set_index("movieId")
        genre_lists = [
            info["genres"].get(int(m), []) if int(m) in info.index else []
            for m in item_ids
        ]
        mlb = MultiLabelBinarizer()
        genre_mat = mlb.fit_transform(genre_lists).astype(np.float32)
        self.genres_ = list(mlb.classes_)

        # 稀有类型降权，避免「两片都只有 Film-Noir」被判为完全相似
        counts = np.asarray(genre_mat.sum(axis=0), dtype=np.float64)
        idf = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        genre_mat *= (idf / idf.mean()).astype(np.float32)[None, :]

        tag_text = self._tag_text(tags, item_ids)
        tag_mat = np.zeros((n, 0), dtype=np.float32)
        if any(text.strip() for text in tag_text):
            vectorizer = TfidfVectorizer(
                sublinear_tf=True, stop_words="english", max_features=self.max_tag_features
            )
            # 语料可能只剩停用词，此时退化为「仅类型相似」而不是直接报错
            try:
                tag_mat = vectorizer.fit_transform(tag_text).toarray().astype(np.float32)
            except ValueError:
                pass

        decade_mat = self._decade_matrix(info, item_ids)
        feats = np.hstack(
            [
                genre_mat * self.genre_weight,
                tag_mat * self.tag_weight,
                decade_mat * self.decade_weight,
            ]
        )
        self.features = _row_normalize(feats)
        self._build_neighbors()
        return self

    @staticmethod
    def _decade_matrix(info: pd.DataFrame, item_ids: np.ndarray) -> np.ndarray:
        """年代 one-hot：同类型但相隔 40 年的两部片不该被判为「完全相似」。"""
        n = len(item_ids)
        if "year" not in info.columns:
            return np.zeros((n, 1), dtype=np.float32)
        years = pd.to_numeric(info["year"], errors="coerce").reindex(item_ids)
        labels = [f"{int(y // 10 * 10)}s" if pd.notna(y) else "" for y in years]
        uniq = sorted({label for label in labels if label})
        pos = {label: idx for idx, label in enumerate(uniq)}
        mat = np.zeros((n, max(1, len(uniq))), dtype=np.float32)
        for row, label in enumerate(labels):
            if label:
                mat[row, pos[label]] = 1.0
        return mat

    @staticmethod
    def _tag_text(tags: pd.DataFrame, item_ids: np.ndarray) -> list[str]:
        if tags.empty:
            return ["" for _ in item_ids]
        joined = (
            tags.assign(tag=tags["tag"].astype(str).str.lower())
            .groupby("movieId")["tag"]
            .apply(lambda s: " ".join(s.tolist()))
        )
        return [joined.get(int(m), "") for m in item_ids]

    def _build_neighbors(self) -> None:
        F = self.features
        n = F.shape[0]
        k = min(self.k, max(1, n - 1))
        neighbors = np.zeros((n, k), dtype=np.int32)
        scores = np.zeros((n, k), dtype=np.float32)
        for start in range(0, n, self.chunk):
            end = min(start + self.chunk, n)
            block = F[start:end] @ F.T  # (chunk, n) 分块避免 n x n 稠密矩阵
            rows = np.arange(start, end)
            block[rows - start, rows] = -np.inf
            idx = np.argsort(-block, axis=1)[:, :k]
            neighbors[start:end] = idx
            scores[start:end] = np.take_along_axis(block, idx, axis=1)
        self.neighbors = neighbors
        self.scores = np.clip(scores, 0.0, None)

    def similar(self, item_idx: int, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if item_idx < 0 or item_idx >= self.features.shape[0]:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
        k = k or self.k
        return self.neighbors[item_idx][:k], self.scores[item_idx][:k]

    def scores_for_likes(self, liked_idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """用户内容画像 = 喜爱电影特征向量的加权和，再与全库做余弦。"""
        if len(liked_idx) == 0:
            return np.zeros(self.features.shape[0], dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float32)
        profile = (self.features[liked_idx] * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(self.features.shape[0], dtype=np.float32)
        return self.features @ (profile / norm)
