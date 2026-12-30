"""MovieLens 数据加载、索引构建与按时间切分。"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

_YEAR_RE = re.compile(r"\s*\((\d{4})\)[^()]*$")


def _extract_year(title: str) -> int | float:
    match = _YEAR_RE.search(str(title))
    return int(match.group(1)) if match else np.nan


def _clean_title(title: str) -> str:
    return _YEAR_RE.sub("", str(title)).strip()


def _split_genres(value) -> list[str]:
    text = "" if pd.isna(value) else str(value)
    return [g for g in text.split("|") if g]


def _clean_imdb(value) -> str | None:
    """links.csv 里的 imdbId 因含缺失值会被读成 float（114709.0），统一成 tt0114709。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    try:
        return f"tt{int(float(text)):07d}"
    except ValueError:
        return text if text.startswith("tt") else None


@dataclass
class Dataset:
    """持有原始表 + 内部索引，模型只使用内部索引（0..n-1）。"""

    ratings: pd.DataFrame
    movies: pd.DataFrame
    tags: pd.DataFrame
    user_ids: np.ndarray
    item_ids: np.ndarray

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def user_index(self) -> dict[int, int]:
        return {int(u): i for i, u in enumerate(self.user_ids)}

    @property
    def item_index(self) -> dict[int, int]:
        return {int(m): i for i, m in enumerate(self.item_ids)}

    def encode(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """把 (userId, movieId, rating) 映射为内部索引数组，无法映射的行丢弃。"""
        u_pos = pd.Series(np.arange(self.n_users), index=self.user_ids)
        i_pos = pd.Series(np.arange(self.n_items), index=self.item_ids)
        u = df["userId"].map(u_pos)
        i = df["movieId"].map(i_pos)
        mask = u.notna() & i.notna() & df["rating"].notna()
        return (
            u[mask].to_numpy(dtype=np.int32),
            i[mask].to_numpy(dtype=np.int32),
            df.loc[mask, "rating"].to_numpy(dtype=np.float64),
        )

    def rating_matrix(self, df: pd.DataFrame | None = None) -> sparse.csr_matrix:
        df = self.ratings if df is None else df
        u, i, r = self.encode(df)
        return sparse.csr_matrix(
            (r, (u, i)), shape=(self.n_users, self.n_items), dtype=np.float64
        )

    def movie_table(self) -> dict[int, dict]:
        """一次性导出 {movie_id: 元信息}，避免逐个 movie_info() 造成 O(n²) 扫描。"""
        out: dict[int, dict] = {}
        for row in self.movies.itertuples(index=False):
            genres = getattr(row, "genres", [])
            out[int(row.movieId)] = {
                "movie_id": int(row.movieId),
                "title": str(row.title),
                "year": None if pd.isna(row.year) else int(row.year),
                "genres": list(genres) if isinstance(genres, (list, tuple)) else [],
                "imdb_id": _clean_imdb(getattr(row, "imdb_id", None)),
            }
        return out

    def movie_info(self, movie_id: int) -> dict | None:
        rows = self.movies.loc[self.movies["movieId"] == int(movie_id)]
        if rows.empty:
            return {"movie_id": int(movie_id), "title": f"movie #{movie_id}",
                    "year": None, "genres": [], "imdb_id": None}
        row = rows.iloc[0]
        return {
            "movie_id": int(row["movieId"]),
            "title": str(row["title"]),
            "year": None if pd.isna(row["year"]) else int(row["year"]),
            "genres": list(row["genres"]),
            "imdb_id": _clean_imdb(row.get("imdb_id", None)),
        }

    def stats(self) -> dict:
        density = len(self.ratings) / max(1, self.n_users * self.n_items)
        return {
            "users": self.n_users,
            "catalog_size": self.n_items,
            "ratings": int(len(self.ratings)),
            "tags": int(len(self.tags)),
            "mean_rating": round(float(self.ratings["rating"].mean()), 4),
            "density": round(float(density), 5),
        }


def load_dataset(data_dir) -> Dataset:
    root = data_dir
    ratings_path = root / "ratings.csv"
    if not ratings_path.exists():
        raise FileNotFoundError(
            f"未找到 {ratings_path}，请先运行 python scripts/fetch_data.py 下载 MovieLens 数据"
        )

    ratings = pd.read_csv(ratings_path)
    raw_movies = pd.read_csv(root / "movies.csv")
    movies = raw_movies.copy()
    movies["year"] = movies["title"].map(_extract_year)
    movies["title"] = movies["title"].map(_clean_title)
    movies["genres"] = movies["genres"].map(_split_genres)

    links_path = root / "links.csv"
    if links_path.exists():
        links = pd.read_csv(links_path)[["movieId", "imdbId"]]
        movies = movies.merge(links, on="movieId", how="left").rename(
            columns={"imdbId": "imdb_id"}
        )
    else:
        movies["imdb_id"] = np.nan

    tags_path = root / "tags.csv"
    if tags_path.exists():
        tags = pd.read_csv(tags_path)
    else:
        tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])

    catalog = np.union1d(
        ratings["movieId"].dropna().astype("int64").unique(),
        movies["movieId"].dropna().astype("int64").unique(),
    )
    return Dataset(
        ratings=ratings,
        movies=movies.reset_index(drop=True),
        tags=tags,
        user_ids=np.sort(ratings["userId"].dropna().astype("int64").unique()),
        item_ids=np.sort(catalog),
    )


def temporal_split(
    ratings: pd.DataFrame, holdout_per_user: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每个用户按 timestamp 留出最后 N 条，模拟"用历史预测未来"。"""
    if holdout_per_user <= 0:
        return ratings.copy(), ratings.iloc[0:0].copy()
    ordered = ratings.sort_values(["userId", "timestamp", "movieId"], kind="mergesort")
    keep = ordered.groupby("userId").cumcount(ascending=False) >= holdout_per_user
    train = ordered[keep].reset_index(drop=True)
    test = ordered[~keep].reset_index(drop=True)
    return train, test


def random_split(
    ratings: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """随机切分，仅用于对照实验（时间泄露会让指标偏乐观）。"""
    shuffled = ratings.sample(frac=1.0, random_state=seed)
    cut = int(len(shuffled) * (1 - test_size))
    return shuffled.iloc[:cut].reset_index(drop=True), shuffled.iloc[cut:].reset_index(drop=True)
