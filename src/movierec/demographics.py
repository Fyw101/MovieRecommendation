"""人群偏好先验：从 ml-1m（含 age/gender/occupation）统计「人群 → 类型」的提升度。

为什么需要 ml-1m：当前主数据集 ml-latest-small 完全没有人口属性字段，
只用它就学不出「什么人群偏好什么类型」，年龄/性别栏只能退化成人工规则。
两个子集共享同一套 movieId，因此可以把这张先验表直接挂到现有模型上。

注意 ml-1m 也没有 education 字段，学历是用 occupation 做的**代理变量**（见 OCCUPATION_TO_EDU），
在接口与 README 里都按代理说明，不声称是从学历学出来的。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

AGE_BUCKETS = ["1", "18", "25", "35", "45", "50", "56"]
AGE_LABELS = {
    "1": "18 岁以下", "18": "18-24", "25": "25-34", "35": "35-44",
    "45": "45-49", "50": "50-55", "56": "56 岁以上",
}
GENDERS = ["F", "M"]
# ml-1m users.dat 里 occupation 是 0-20 的整数编码，官方含义见 README
OCCUPATIONS = {
    0: "other", 1: "academic/educator", 2: "artist", 3: "clerical/admin",
    4: "college/grad student", 5: "customer service", 6: "doctor/health care",
    7: "executive/managerial", 8: "farmer", 9: "homemaker", 10: "K-12 student",
    11: "lawyer", 12: "programmer", 13: "retired", 14: "sales/marketing",
    15: "scientist", 16: "self-employed", 17: "technician/engineer",
    18: "tradesman/craftsman", 19: "unemployed", 20: "writer",
}
# ml-1m 没有 education 字段。学历用职业做**代理**：code 4 本身就是 college/grad student，
# 其余按该职业通常所需学历归档；这只是代理变量，不是测量值。
OCCUPATION_TO_EDU = {
    "college/grad student": "graduate",
    "academic/educator": "graduate",
    "doctor/health care": "graduate",
    "lawyer": "graduate",
    "scientist": "graduate",
    "programmer": "bachelor",
    "technician/engineer": "bachelor",
    "executive/managerial": "bachelor",
    "sales/marketing": "bachelor",
    "writer": "bachelor",
    "artist": "bachelor",
    "clerical/admin": "high_school",
    "customer service": "high_school",
    "K-12 student": "high_school",
    "farmer": "high_school",
    "tradesman/craftsman": "high_school",
    "homemaker": "undisclosed",
    "retired": "undisclosed",
    "self-employed": "undisclosed",
    "unemployed": "undisclosed",
    "other": "undisclosed",
}
EDUCATION_OPTIONS = ["high_school", "bachelor", "graduate", "undisclosed"]
EDUCATION_LABELS = {
    "high_school": "高中/中专", "bachelor": "本科", "graduate": "研究生及以上", "undisclosed": "不愿透露",
}
MIN_SUPPORT = 25  # 低于该用户数时按 backoff 退到更粗的人群粒度


def occupation_name(code) -> str:
    """支持整数编码与名称两种写法。"""
    try:
        return OCCUPATIONS.get(int(code), "other")
    except (TypeError, ValueError):
        return str(code or "other").strip().lower()


def education_proxy(code_or_name) -> str:
    return OCCUPATION_TO_EDU.get(occupation_name(code_or_name), "undisclosed")


def _shrink(lift: float, support: float, damping: float = 30.0) -> float:
    """经验贝叶斯式收缩：样本少的分组先验往 0（无偏好）拉。"""
    return float(lift * support / (support + damping))


@dataclass
class DemographicPrior:
    """三层 backoff：(gender, age, edu) -> (gender, age) -> (age) -> 全局。"""

    cells: dict[tuple, dict[str, float]] = field(default_factory=dict)
    support: dict[tuple, int] = field(default_factory=dict)
    genres: list[str] = field(default_factory=list)
    source: str = "ml-1m"

    def __bool__(self) -> bool:
        return bool(self.cells)

    # ------------------------------------------------------------------ 构建
    @classmethod
    def build(
        cls,
        users: pd.DataFrame,
        ratings: pd.DataFrame,
        movie_genres: dict[int, list[str]],
        relevance_threshold: float = 4.0,
    ) -> "DemographicPrior":
        """users 需含 userId/gender/age/occupation，ratings 需含 userId/movieId/rating。

        全程向量化（merge + explode），6040 用户 / 100 万评分在秒级完成。
        """
        liked = ratings.loc[ratings["rating"] >= relevance_threshold, ["userId", "movieId"]].copy()
        if liked.empty:
            return cls()
        liked = liked.merge(
            users[["userId", "gender", "age", "occupation"]], on="userId", how="inner"
        )
        liked["gender"] = liked["gender"].astype(str).str.upper()
        liked["age"] = liked["age"].astype(str)
        liked = liked[liked["gender"].isin(GENDERS) & liked["age"].isin(AGE_BUCKETS)]
        if liked.empty:
            return cls()
        liked["edu"] = liked["occupation"].map(education_proxy)
        liked["genre"] = liked["movieId"].map(lambda m: movie_genres.get(int(m), []))
        frame = liked.explode("genre").dropna(subset=["genre"])
        frame = frame[frame["genre"].astype(str) != ""]
        if frame.empty:
            return cls()

        overall = frame["genre"].value_counts(normalize=True)
        genres = sorted(overall.index)
        model = cls(genres=genres)

        def register(key, part):
            counts = part["genre"].value_counts()
            share = counts / max(1, int(counts.sum()))
            support = int(part["userId"].nunique())
            lifts = {}
            for genre in genres:
                expected = float(overall.get(genre, 0.0))
                observed = float(share.get(genre, 0.0))
                if expected <= 0:
                    continue
                lifts[genre] = _shrink(np.log((observed + 1e-3) / (expected + 1e-3)), support)
            model.cells[key] = lifts
            model.support[key] = support

        for dims in (("gender", "age", "edu"), ("gender", "age"), ("age",)):
            for name, part in frame.groupby(list(dims)):
                key = name if isinstance(name, tuple) else (name,)
                register(tuple(str(x) for x in key), part)
        register(("all",), frame)
        return model

    @classmethod
    def from_ml1m(cls, data_dir, movies: pd.DataFrame | None = None) -> "DemographicPrior | None":
        """读 ml-1m 的 users.dat/ratings.dat；文件不存在时返回 None（调用方需优雅降级）。"""
        root = Path(data_dir)
        users_path = root / "users.dat"
        ratings_path = root / "ratings.dat"
        movies_path = root / "movies.dat"
        if not (users_path.exists() and ratings_path.exists() and movies_path.exists()):
            return None
        users = pd.read_csv(
            users_path, sep="::", encoding="latin-1", engine="python",
            names=["userId", "gender", "age", "occupation", "zipcode"],
        )
        ratings = pd.read_csv(
            ratings_path, sep="::", encoding="latin-1", engine="python",
            names=["userId", "movieId", "rating", "timestamp"],
        )
        if movies is None:
            movies = pd.read_csv(
                movies_path, sep="::", encoding="latin-1", engine="python",
                names=["movieId", "title", "genres"],
            )
        genre_map = {}
        for row in movies[["movieId", "genres"]].drop_duplicates("movieId").itertuples():
            raw = row.genres
            if isinstance(raw, (list, tuple)):
                genre_map[int(row.movieId)] = [str(g) for g in raw if str(g).strip()]
            else:
                genre_map[int(row.movieId)] = [g for g in str(raw).split("|") if g]
        return cls.build(users, ratings, genre_map)

    # ------------------------------------------------------------------ 持久化
    def save(self, path) -> None:
        """存成 JSON，让 API 启动时不用重读 100 万条 ml-1m 评分。"""
        payload = {
            "source": self.source,
            "genres": self.genres,
            "cells": {"|".join(k): v for k, v in self.cells.items()},
            "support": {"|".join(k): int(v) for k, v in self.support.items()},
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "DemographicPrior | None":
        file = Path(path)
        if not file.exists():
            return None
        payload = json.loads(file.read_text(encoding="utf-8"))
        return cls(
            cells={tuple(k.split("|")): v for k, v in payload["cells"].items()},
            support={tuple(k.split("|")): int(v) for k, v in payload["support"].items()},
            genres=payload.get("genres", []),
            source=payload.get("source", "cache"),
        )

    # ------------------------------------------------------------------ 使用
    def _lookup(self, gender, age_bucket, education) -> tuple[tuple, dict[str, float], int]:
        g = str(gender).upper() if gender else None
        a = str(age_bucket) if age_bucket else None
        e = str(education) if education else None
        for dims in ((g, a, e), (g, a), (a,)):
            key = tuple(x for x in dims if x)
            if key and self.support.get(key, 0) >= MIN_SUPPORT and key in self.cells:
                return key, self.cells[key], self.support[key]
        return ("all",), self.cells.get(("all",), {}), self.support.get(("all",), 0)

    def affinity(self, gender=None, age_bucket=None, education=None) -> dict[str, float]:
        """返回 {类型: log-lift}，全部为 0 表示没有可用先验。"""
        _, lifts, _ = self._lookup(gender, age_bucket, education)
        return dict(lifts)

    def describe(self, gender=None, age_bucket=None, education=None) -> dict:
        key, lifts, support = self._lookup(gender, age_bucket, education)
        ranked = sorted(lifts.items(), key=lambda kv: -kv[1])[:3]
        return {
            "group_key": "|".join(key),
            "group_support": int(support),
            "top_positive": [{"genre": g, "lift": round(v, 4)} for g, v in ranked if v > 0],
            "top_negative": [{"genre": g, "lift": round(v, 4)} for g, v in ranked[::-1][:3] if v < 0],
            "granularity": "cell" if len(key) == 3 else ("age" if len(key) == 1 else "gender+age"),
        }

    def to_vector(self, gender, age_bucket, education, genre_index: dict[str, int], dim: int) -> np.ndarray:
        """把人群偏好摊成与内容模型同尺度的向量，用于一路独立打分。"""
        vec = np.zeros(dim, dtype=np.float32)
        for genre, lift in self.affinity(gender, age_bucket, education).items():
            col = genre_index.get(genre)
            if col is not None and col < dim:
                vec[col] = float(lift)
        return vec
