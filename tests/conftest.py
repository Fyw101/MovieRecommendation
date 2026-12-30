from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.config import Settings
from movierec.dataset import Dataset
from movierec.train import build_engine, fit_models

GENRES = ["Drama", "Comedy", "Action", "Sci-Fi", "Horror"]


def make_dataset(n_users: int = 50, n_items: int = 60, seed: int = 7, density: float = 0.35) -> Dataset:
    """构造有真实结构的合成数据：用户对类型有偏好，评分 = 3 + 类型偏好 + 物品质量 + 噪声。

    单元测试全部依赖它，因此 CI 不需要下载 MovieLens。
    """
    rng = np.random.default_rng(seed)
    item_genre = [GENRES[i % len(GENRES)] for i in range(n_items)]
    item_quality = rng.normal(0, 0.7, n_items)
    user_pref = rng.normal(0, 0.8, (n_users, len(GENRES)))
    # 年份要像真实目录那样多个片子共享一个年代，等差数列会让年代特征退化成序号噪声
    item_year = rng.integers(1930, 2006, n_items)

    rows = []
    for user in range(n_users):
        for item in range(n_items):
            if rng.random() > density:
                continue
            base = 3.4 + item_quality[item] + user_pref[user, GENRES.index(item_genre[item])]
            rating = float(np.clip(np.round((base + rng.normal(0, 0.35)) * 2) / 2, 0.5, 5.0))
            rows.append((user + 1, item + 1, rating, rng.integers(1_000_000, 2_000_000)))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])

    movies = pd.DataFrame(
        {
            "movieId": np.arange(1, n_items + 1),
            "title": [f"Movie {i + 1} ({item_year[i]})" for i in range(n_items)],
            "year": item_year,
            "genres": [[g] for g in item_genre],
            "imdb_id": np.nan,
        }
    )
    tags = pd.DataFrame(
        {
            "userId": [1, 1, 2],
            "movieId": [1, 2, 3],
            "tag": ["space opera", "funny", "space"],
            "timestamp": [1, 1, 1],
        }
    )
    return Dataset(
        ratings=ratings,
        movies=movies,
        tags=tags,
        user_ids=np.arange(1, n_users + 1),
        item_ids=np.arange(1, n_items + 1),
    )


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return make_dataset()


@pytest.fixture(scope="session")
def split(dataset: Dataset):
    from movierec.dataset import temporal_split

    return temporal_split(dataset.ratings, holdout_per_user=2)


@pytest.fixture(scope="session")
def engine(dataset: Dataset, split):
    train, _ = split
    settings = Settings()
    models = fit_models(
        dataset, train, settings, factors=12, reg=4.0, bias_reg=8.0,
        iters=12, cf_k=20, content_k=15,
    )
    return build_engine(dataset, train, settings, models)
