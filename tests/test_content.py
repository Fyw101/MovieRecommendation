from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.content import ContentModel


@pytest.fixture(scope="module")
def tiny():
    item_ids = np.array([1, 2, 3, 4, 5])
    movies = pd.DataFrame(
        {
            "movieId": item_ids,
            "title": ["a", "b", "c", "d", "e"],
            "year": [2000] * 5,
            "genres": [["Sci-Fi", "Action"], ["Sci-Fi", "Action"], ["Romance"], ["Sci-Fi"], []],
            "imdb_id": np.nan,
        }
    )
    tags = pd.DataFrame(
        {
            "userId": [1, 1, 2],
            "movieId": [1, 2, 4],
            "tag": ["space battle", "space battle", "romantic comedy"],
            "timestamp": [1, 1, 1],
        }
    )
    return movies, tags, item_ids


def test_neighbors_prefer_same_genre_and_exclude_self(tiny):
    movies, tags, item_ids = tiny
    model = ContentModel(k=4).fit(movies, tags, item_ids)
    nbrs, sims = model.similar(0)
    assert 0 not in nbrs.tolist()
    assert nbrs[0] == 1  # 同为 Sci-Fi/Action 且标签相同
    assert nbrs.tolist().index(3) < nbrs.tolist().index(2)  # 同类型 > 不同类型
    assert np.all(sims <= 1.0 + 1e-6) and np.all(sims >= 0.0)


def test_no_tag_movie_still_gets_genre_similarity(tiny):
    movies, tags, item_ids = tiny
    model = ContentModel(k=4).fit(movies, tags, item_ids)
    nbrs, sims = model.similar(2)  # Romance，无标签
    assert len(nbrs) == 4
    assert sims[0] >= sims[-1]


def test_missing_movie_uses_empty_genres(tiny):
    movies, tags, item_ids = tiny
    extra = np.append(item_ids, 99)
    model = ContentModel(k=4).fit(movies, tags, extra)
    assert model.features.shape[0] == len(extra)
    nbrs, _ = model.similar(5)
    assert len(nbrs) > 0  # 目录外的电影也能兜底给出邻居


def test_scores_for_likes_requires_history(tiny):
    movies, tags, item_ids = tiny
    model = ContentModel(k=4).fit(movies, tags, item_ids)
    empty = model.scores_for_likes(np.array([], dtype=int), np.array([], dtype=float))
    assert np.allclose(empty, 0.0)
    liked = model.scores_for_likes(np.array([0, 1]), np.array([1.0, 1.0]))
    assert liked[0] > liked[2]  # 喜欢科幻时科幻片得分更高
    assert liked.shape == (5,)


def test_without_tags_file(tmp_path):
    item_ids = np.array([1, 2])
    movies = pd.DataFrame(
        {
            "movieId": item_ids,
            "title": ["x", "y"],
            "year": [1990, 1991],
            "genres": [["Drama"], ["Drama"]],
            "imdb_id": np.nan,
        }
    )
    model = ContentModel(k=1).fit(movies, pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"]), item_ids)
    nbrs, sims = model.similar(0)
    assert nbrs.tolist() == [1]
    assert sims[0] == pytest.approx(1.0, abs=1e-5)


def test_decade_breaks_identical_genre_ties():
    """三部同为 Crime/Drama 的片子，年代近的应排更前。"""
    item_ids = np.array([1, 2, 3])
    movies = pd.DataFrame(
        {
            "movieId": item_ids,
            "title": ["a", "b", "c"],
            "year": [1972, 2006, 1974],
            "genres": [["Crime", "Drama"], ["Crime", "Drama"], ["Crime", "Drama"]],
            "imdb_id": np.nan,
        }
    )
    model = ContentModel(k=2).fit(
        movies, pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"]), item_ids
    )
    nbrs, sims = model.similar(0)
    assert nbrs[0] == 2
    assert sims[0] > sims[1]
    assert sims[1] < 1.0  # 没有年代维度时这里会是 1.0 平局


def test_missing_year_column_is_tolerated():
    item_ids = np.array([1, 2])
    movies = pd.DataFrame(
        {"movieId": item_ids, "title": ["a", "b"], "genres": [["Drama"], ["Comedy"]]}
    )
    model = ContentModel(k=1).fit(
        movies, pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"]), item_ids
    )
    assert model.similar(0)[0].tolist() == [1]


def test_out_of_range_index_returns_empty(dataset):
    model = ContentModel(k=3).fit(dataset.movies, dataset.tags, dataset.item_ids)
    nbrs, sims = model.similar(model.features.shape[0] + 5)
    assert nbrs.size == 0 and sims.size == 0
