from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.dataset import load_dataset, random_split, temporal_split


def test_temporal_split_keeps_last_n_per_user():
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 2, 2, 2],
            "movieId": [10, 11, 12, 13, 20, 21, 22],
            "rating": [5, 4, 3, 2, 5, 4, 3],
            "timestamp": [1, 4, 2, 3, 9, 5, 7],
        }
    )
    train, test = temporal_split(ratings, holdout_per_user=2)
    # user1 时间序: 10(1) 12(2) 13(3) 11(4) -> 最新两条 11,13; user2: 21(5) 22(7) 20(9) -> 20,22
    assert sorted(test["movieId"]) == [11, 13, 20, 22]
    assert set(train["movieId"]).isdisjoint(set(test["movieId"]))
    assert len(train) + len(test) == len(ratings)


def test_temporal_split_is_chronological():
    ratings = pd.DataFrame(
        {
            "userId": [1] * 5,
            "movieId": range(5),
            "rating": [3] * 5,
            "timestamp": [5, 4, 3, 2, 1],
        }
    )
    _, test = temporal_split(ratings, holdout_per_user=2)
    assert sorted(test["movieId"]) == [0, 1]  # 时间戳最新的两条


def test_holdout_zero_keeps_everything_in_train(dataset):
    train, test = temporal_split(dataset.ratings, holdout_per_user=0)
    assert len(test) == 0
    assert len(train) == len(dataset.ratings)


def test_encode_drops_unknown_ids(dataset):
    stray = pd.DataFrame({"userId": [1, 99999], "movieId": [1, 99999], "rating": [5.0, 5.0]})
    u, i, r = dataset.encode(stray)
    assert u.tolist() == [0]
    assert i.tolist() == [0]
    assert r.tolist() == [5.0]


def test_rating_matrix_shape_and_values(dataset):
    matrix = dataset.rating_matrix()
    assert matrix.shape == (dataset.n_users, dataset.n_items)
    assert abs(matrix.sum() - dataset.ratings["rating"].sum()) < 1e-6


def test_random_split_partition_sizes(dataset):
    train, test = random_split(dataset.ratings, test_size=0.25, seed=1)
    assert len(train) + len(test) == len(dataset.ratings)
    assert abs(len(test) / len(dataset.ratings) - 0.25) < 0.05


def test_load_dataset_parses_title_year_genres_and_links(tmp_path):
    pd.DataFrame(
        {"userId": [1, 1], "movieId": [1, 2], "rating": [5.0, 3.0], "timestamp": [1, 2]}
    ).to_csv(tmp_path / "ratings.csv", index=False)
    pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": [
                "Toy Story (1995)",
                "Star Wars: Episode V - A New Hope (1980)",
                "Untitled Short",
            ],
            "genres": ["Adventure|Animation|Children|Toy", "Action|Sci-Fi", "(no genres listed)"],
        }
    ).to_csv(tmp_path / "movies.csv", index=False)
    pd.DataFrame({"movieId": [1, 2, 3], "imdbId": [114709, np.nan, np.nan]}).to_csv(
        tmp_path / "links.csv", index=False
    )
    ds = load_dataset(tmp_path)
    assert ds.movies["title"].tolist() == ["Toy Story", "Star Wars: Episode V - A New Hope", "Untitled Short"]
    assert ds.movies["year"].tolist()[0] == 1995
    assert ds.movies["year"].tolist()[1] == 1980
    assert pd.isna(ds.movies["year"].iloc[2])
    assert ds.movies["genres"].iloc[0] == ["Adventure", "Animation", "Children", "Toy"]
    assert ds.movie_info(1)["imdb_id"] == "tt0114709"
    assert ds.movie_info(2)["imdb_id"] is None
    # 目录 = movies ∪ ratings，未被评分的电影也能进入候选集
    assert ds.item_ids.tolist() == [1, 2, 3]


def test_load_dataset_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_data"):
        load_dataset(tmp_path)
