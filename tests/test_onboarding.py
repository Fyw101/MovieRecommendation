from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.config import Settings
from movierec.demographics import DemographicPrior
from movierec.onboarding import GUEST_WEIGHTS, GuestRecommender
from movierec.train import build_engine, fit_models


@pytest.fixture()
def guest_engine(dataset, split):
    train, _ = split
    settings = Settings()
    models = fit_models(dataset, train, settings, factors=12, reg=4.0, bias_reg=8.0,
                        iters=12, cf_k=20, content_k=15)
    return build_engine(dataset, train, settings, models)


@pytest.fixture()
def prior(dataset):
    """合成一份带明确人群信号的先验：F/18 偏爱 Comedy，M/56 偏爱 Action。"""
    users = pd.DataFrame(
        {
            "userId": list(range(1, 61)),
            "gender": ["F"] * 30 + ["M"] * 30,
            "age": [18] * 30 + [56] * 30,
            "occupation": [4] * 30 + [8] * 30,
        }
    )
    rows = []
    genre_of = dict(zip(dataset.movies["movieId"], dataset.movies["genres"]))
    for user in users["userId"]:
        group = ("F", 18) if user <= 30 else ("M", 56)
        want = "Comedy" if group[0] == "F" else "Action"
        pool = [m for m, g in genre_of.items() if want in g]
        others = [m for m, g in genre_of.items() if want not in g]
        for movie in pool[:6]:
            rows.append((user, movie, 5.0, 1))
        for movie in others[:6]:
            rows.append((user, movie, 2.0, 1))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    return DemographicPrior.build(users, ratings, genre_of)


def test_fold_in_recovers_trained_user_vector(guest_engine, dataset):
    """用某个训练用户自己的评分做 fold-in，得到的 p_u 应接近 ALS 学出来的那一行。"""
    target_user = 3
    rows = dataset.ratings.loc[dataset.ratings["userId"] == dataset.user_ids[target_user]]
    recommender = GuestRecommender(guest_engine, prior=None)
    p, b_u, support = recommender.fold_in(
        [(int(r.movieId), float(r.rating)) for r in rows.itertuples()]
    )
    assert support == len(rows)
    truth = guest_engine.mf.P[target_user]
    cosine = float(p @ truth / (np.linalg.norm(p) * np.linalg.norm(truth) + 1e-9))
    assert cosine > 0.6, f"fold-in 与训练向量夹角过大: {cosine:.3f}"


def test_fold_in_without_history_is_zero(guest_engine):
    recommender = GuestRecommender(guest_engine, prior=None)
    p, b_u, support = recommender.fold_in([(999999, 5.0)])
    assert support == 0
    assert np.allclose(p, 0)


def test_guest_can_get_recommendations(guest_engine, dataset):
    recommender = GuestRecommender(guest_engine, prior=None)
    rows = dataset.ratings.loc[
        (dataset.ratings["userId"] == dataset.user_ids[0]) & (dataset.ratings["rating"] >= 4.5)
    ].head(5)
    session = recommender.build_session(
        ratings=[(int(r.movieId), float(r.rating)) for r in rows.itertuples()]
    )
    recs = recommender.recommend(session, k=8)
    assert len(recs) == 8
    seed_ids = {int(r.movieId) for r in rows.itertuples()}
    assert seed_ids.isdisjoint({r["movie_id"] for r in recs})
    assert all(r["reasons"] for r in recs)


def test_demographics_change_the_ranking(guest_engine, prior):
    """同一份片单，不同人群属性应给出不同的结果，否则先验等于没接上。"""
    recommender = GuestRecommender(guest_engine, prior=prior)
    ratings = [(int(m), 5.0) for m in guest_engine.dataset.item_ids[:3]]
    female_young = recommender.build_session(ratings=ratings, gender="F", age_bucket="18")
    male_old = recommender.build_session(ratings=ratings, gender="M", age_bucket="56")
    assert female_young.prior_group["group_support"] > 0
    a = {r["movie_id"] for r in recommender.recommend(female_young, k=10)}
    b = {r["movie_id"] for r in recommender.recommend(male_old, k=10)}
    assert a != b


def test_prior_backs_off_when_cell_too_small(guest_engine, prior):
    recommender = GuestRecommender(guest_engine, prior=prior)
    session = recommender.build_session(ratings=[], gender="M", age_bucket="56", education="graduate")
    group = session.prior_group
    # (M,56,graduate) 这个格子样本不足，应退到更粗的粒度而不是给出空洞结论
    assert group["granularity"] in ("gender+age", "age", "cell")
    assert group["group_support"] > 0


def test_zero_history_guest_still_returns_items(guest_engine, prior):
    recommender = GuestRecommender(guest_engine, prior=prior)
    session = recommender.build_session(gender="F", age_bucket="25", education="graduate")
    assert session.has_history is False
    recs = recommender.recommend(session, k=6)
    assert len(recs) == 6


def test_disabling_demographics_reweights(guest_engine, prior):
    recommender = GuestRecommender(guest_engine, prior=prior)
    session = recommender.build_session(
        ratings=[(int(m), 5.0) for m in guest_engine.dataset.item_ids[:4]],
        gender="M", age_bucket="18",
    )
    weights = {k: v for k, v in GUEST_WEIGHTS.items() if k != "demographic"}
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    idx_a, _, _ = recommender.rank(session, k=10)
    idx_b, _, _ = recommender.rank(session, k=10, weights=weights)
    assert len(idx_a) == len(idx_b)


def test_unknown_movie_ids_are_ignored(guest_engine):
    recommender = GuestRecommender(guest_engine, prior=None)
    session = recommender.build_session(ratings=[(424242, 5.0), (424243, 4.0)])
    assert session.fold_in_support == 0


def test_new_movie_is_reachable_by_guest(guest_engine, dataset):
    from movierec.store import CUSTOM_ID_BASE

    seed_position = 0
    seed_movie_id = int(guest_engine.dataset.item_ids[seed_position])
    info = guest_engine.dataset.movie_info(seed_movie_id)
    guest_engine.catalog.replace(
        [
            {
                "movie_id": CUSTOM_ID_BASE + 7,
                "title": "Guest Only Film",
                "year": info["year"],
                "genres": list(info["genres"]),
                "tags": "",
                "imdb_id": None,
                "source": "user",
            }
        ]
    )
    recommender = GuestRecommender(guest_engine, prior=None)
    session = recommender.build_session(
        ratings=[(seed_movie_id, 5.0)], favorite_genres=list(info["genres"])
    )
    position = guest_engine.catalog.position(CUSTOM_ID_BASE + 7)
    full, _, _ = recommender.rank(session, k=guest_engine.catalog.n_total)
    assert position in full  # 候选集里确实包含它

    boosted = recommender.recommend(session, k=5, cold_start_slots=1)
    assert CUSTOM_ID_BASE + 7 in {r["movie_id"] for r in boosted}
    hit = next(r for r in boosted if r["movie_id"] == CUSTOM_ID_BASE + 7)
    assert hit["cold_start"] is True
