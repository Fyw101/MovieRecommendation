from __future__ import annotations

import numpy as np
import pytest

from movierec.config import Settings
from movierec.train import build_engine, fit_models


@pytest.fixture()
def live(dataset, split):
    """每个测试一套独立引擎，避免自定义电影污染 session 级 fixture。"""
    train, _ = split
    settings = Settings()
    models = fit_models(dataset, train, settings, factors=8, reg=4.0, bias_reg=8.0,
                        iters=8, cf_k=8, content_k=6)
    return build_engine(dataset, train, settings, models)


def _add(engine, movie_id=None, title="My New Film", genres=("Sci-Fi",), year=2024, tags="space"):
    from movierec.store import CUSTOM_ID_BASE

    mid = movie_id or CUSTOM_ID_BASE + 1
    movies = [
        {
            "movie_id": mid,
            "title": title,
            "year": year,
            "genres": list(genres),
            "tags": tags,
            "imdb_id": None,
            "source": "user",
        }
    ]
    return engine.catalog.replace(movies), mid


def test_empty_catalog_matches_dataset_size(live):
    assert live.catalog.n_custom == 0
    assert live.catalog.n_total == live.dataset.n_items


def test_adding_movie_extends_candidate_space(live):
    _, mid = _add(live)
    assert live.catalog.n_total == live.dataset.n_items + 1
    assert live.catalog.position(mid) == live.dataset.n_items
    assert live.catalog.is_custom(live.dataset.n_items)
    assert live.resolve_info(live.dataset.n_items)["title"] == "My New Film"


def test_new_movie_is_searchable(live):
    _add(live, title="Quantum Ketchup", genres=("Comedy",))
    hits = live.search("Ketchup")
    assert [h["movie_id"] for h in hits] and hits[0]["cold_start"] is True


def test_new_movie_gets_content_neighbors(live):
    _, mid = _add(live, genres=("Sci-Fi",), year=1972, tags="space battle")
    similar = live.similar_movies(mid, k=5, strategy="content")
    assert similar, "新片应能靠内容特征找到近邻"
    assert all(item["movie_id"] != mid for item in similar)
    assert similar[0]["similarity"] >= similar[-1]["similarity"]


def test_cf_neighbors_unavailable_for_new_movie(live):
    _, mid = _add(live)
    assert live.similar_movies(mid, k=5, strategy="cf") == []


def test_new_movie_needs_exploration_boost(live):
    """冷启动真相：新片没有共现/热度信号，纯模型分数排在中游；给了扶持位才进前列。

    这条测试刻意把「模型行为」和「产品决策」分开断言，避免用隐藏加权糊过去。
    """
    train = live.dataset.ratings
    seed_user = int(train.loc[train["rating"] >= 4.5, "userId"].iloc[0])
    seed_movie = int(train.loc[(train["userId"] == seed_user) & (train["rating"] >= 4.5), "movieId"].iloc[0])
    genres = live.dataset.movie_info(seed_movie)["genres"]
    _, mid = _add(live, title="Clone Movie", genres=tuple(genres), year=live.dataset.movie_info(seed_movie)["year"], tags="")

    full_idx, _, _ = live.rank(seed_user, k=live.catalog.n_total, strategy="hybrid")
    position = live.catalog.position(mid)
    natural_rank = int(np.where(full_idx == position)[0][0]) + 1
    assert natural_rank > 5, f"新片本应靠后被 discover，实际第 {natural_rank}"

    boosted = live.recommend(seed_user, k=5, strategy="hybrid", cold_start_slots=1)
    assert mid in {r["movie_id"] for r in boosted}
    assert sum(1 for r in boosted if r["cold_start"]) == 1, "保量位不应挤占多个名额"
    hit = next(r for r in boosted if r["movie_id"] == mid)
    assert hit["cold_start"] is True and hit["rating_count"] == 0
    assert any("新片" in reason for reason in hit["reasons"])


def test_cold_start_quota_is_bounded(live):
    """slots 大于 k 时不能把整个列表变成新片；没有新片时也不应报错。"""
    _add(live, title="One Film", genres=("Drama",))
    recs = live.recommend(1, k=4, cold_start_slots=10)
    assert len(recs) == 4
    assert sum(1 for r in recs if r["cold_start"]) <= 1
    live.catalog.replace([])
    assert len(live.recommend(1, k=4, cold_start_slots=3)) == 4


def test_scores_are_extended_for_every_strategy(live):
    _, mid = _add(live, genres=("Drama",))
    for strategy in ("hybrid", "mf", "item_cf", "content", "popularity"):
        idx, scores, _ = live.rank(1, k=live.dataset.n_items + 5, strategy=strategy)
        assert len(idx) == len(scores)
        assert idx.max() < live.catalog.n_total


def test_removing_one_movie_keeps_the_others(live):
    """回归：删除时必须把剩下的自定义电影重新挂回目录，不能一起清掉。"""
    from movierec.store import Store

    first = live.catalog.replace(
        [
            {"movie_id": 1_000_101, "title": "Alpha", "year": 2000, "genres": ["Drama"], "tags": ""},
            {"movie_id": 1_000_102, "title": "Beta", "year": 2001, "genres": ["Comedy"], "tags": ""},
        ]
    )
    assert sorted(first["added"]) == [1_000_101, 1_000_102]
    assert live.catalog.n_custom == 2

    second = live.catalog.replace(
        [{"movie_id": 1_000_102, "title": "Beta", "year": 2001, "genres": ["Comedy"], "tags": ""}]
    )
    assert second["removed"] == [1_000_101]
    assert live.catalog.n_custom == 1, "剩余的自定义电影应仍在候选集里"
    assert live.catalog.position(1_000_102) == live.catalog.n_base
    assert [h["movie_id"] for h in live.search("Beta")] == [1_000_102]
    assert live.search("Alpha") == []


def test_removing_all_movies_restores_state(live):
    _add(live, title="Temp", genres=("War",))
    assert live.catalog.n_total == live.dataset.n_items + 1
    live.catalog.replace([])
    assert live.catalog.n_custom == 0
    assert live.catalog.n_total == live.dataset.n_items
    assert live.search("Temp") == []
    # 内容索引也回到初始规模
    assert live.content.features.shape[0] == live.dataset.n_items


def test_catalog_and_store_stay_consistent(live, tmp_path):
    from movierec.store import Store

    store = Store(tmp_path / "consistency.db")
    a = store.add_movie("Keep A", ["Drama"])
    b = store.add_movie("Delete B", ["Comedy"])
    live.catalog.sync(store)
    assert live.catalog.n_custom == 2
    store.delete_movie(b)
    live.catalog.sync(store)
    assert live.catalog.n_custom == 1
    assert live.catalog.position(a) == live.catalog.n_base
    assert live.catalog.position(b) is None
    assert live.content.features.shape[0] == live.dataset.n_items + 1


def test_sync_reads_from_store(live, tmp_path):
    from movierec.store import Store

    store = Store(tmp_path / "s.db")
    mid = store.add_movie("From Store", ["Drama", "Romance"], 1999, "slow burn")
    report = live.catalog.sync(store)
    assert report["added"] == [mid]
    assert live.catalog.n_custom == 1
    # 幂等：再同步一次不会重复添加
    assert live.catalog.sync(store)["added"] == []
    assert live.catalog.n_custom == 1


def test_genre_matrix_and_positions(live):
    assert live.genre_matrix.shape[0] == live.dataset.n_items
    assert live.genre_matrix.shape[1] == len(live.genre_pos)
    assert live.genre_matrix.sum(axis=1).min() >= 1
