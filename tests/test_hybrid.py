from __future__ import annotations

import numpy as np
import pytest

from movierec.config import Settings


def test_rank_excludes_seen_items(engine, dataset, split):
    train, _ = split
    user_id = int(train["userId"].iloc[0])
    seen = set(train.loc[train["userId"] == user_id, "movieId"].astype(int))
    idx, _, _ = engine.rank(user_id, k=10, strategy="hybrid")
    rec = {int(dataset.item_ids[i]) for i in idx}
    assert rec.isdisjoint(seen)


def test_rank_can_keep_seen_items(engine, split):
    train, _ = split
    user_id = int(train["userId"].iloc[0])
    seen = set(train.loc[train["userId"] == user_id, "movieId"].astype(int))
    idx, _, _ = engine.rank(user_id, k=engine.dataset.n_items, strategy="mf", exclude_seen=False)
    rec = {int(engine.dataset.item_ids[i]) for i in idx}
    assert rec & seen  # 允许重排已看过的电影（用于「你看过这些」的解释场景）


def test_rank_is_deterministic(engine):
    a, sa, _ = engine.rank(1, k=8, strategy="hybrid")
    b, sb, _ = engine.rank(1, k=8, strategy="hybrid")
    assert a.tolist() == b.tolist()
    assert np.allclose(sa, sb)


def test_unknown_user_raises(engine):
    with pytest.raises(KeyError):
        engine.rank(999999, k=5)


def test_hybrid_beats_popularity_on_synthetic(engine, split):
    """合成数据里存在真实的类型偏好信号，混合策略应优于纯热度榜。"""
    from movierec.evaluate import ranking_metrics

    _, test = split
    hybrid = ranking_metrics(engine, test, "hybrid", k=5, threshold=4.0)
    pop = ranking_metrics(engine, test, "popularity", k=5, threshold=4.0)
    assert hybrid["ndcg"] >= pop["ndcg"]


def test_recommendation_payload_shape(engine):
    recs = engine.recommend(1, k=3, strategy="hybrid")
    assert len(recs) == 3
    for r in recs:
        assert set(r) >= {
            "movie_id", "title", "year", "genres", "score", "predicted_rating",
            "reasons", "rating_count", "mean_rating",
        }
        assert r["predicted_rating"] is None or 0.5 <= r["predicted_rating"] <= 5.0
        assert r["reasons"]


def test_item_stats_come_from_training_data_only(engine, split):
    """卡片上的平均分会来自训练集，留出集不会透出去。"""
    train, _ = split
    item = int(engine.dataset.item_index[2])
    rows = train.loc[train["movieId"] == 2, "rating"]
    assert engine.item_count[item] == len(rows)
    assert engine.item_mean[item] == pytest.approx(float(rows.mean()), abs=1e-6)


def test_components_are_z_normalised_before_blending(engine, split):
    """融合前每一路分数在候选集上应被标准化为 ~0 均值 / ~1 方差，否则量级大的分会吞掉其它信号。"""
    train, _ = split
    user_id = int(train["userId"].iloc[0])
    _, _, normalized = engine.rank(user_id, k=5, strategy="hybrid")
    assert normalized
    for name, z in normalized.items():
        # 常数列（该用户在这一路上没有任何信号）会被安全地置为全 0
        assert (z == 0).all() or 0.5 < float(z.std()) < 1.5, name


def test_flat_component_does_not_blow_up(engine):
    """某一路全为常数（例如冷启动用户的 MF）时，z-score 应给 0 而不是除零。"""
    from movierec.hybrid import _zscore

    mask = np.ones(10, dtype=bool)
    assert np.allclose(_zscore(np.zeros(10), mask), 0.0)
    assert np.allclose(_zscore(None, mask), 0.0)


def test_similar_movies_both_strategies(engine):
    content = engine.similar_movies(1, k=5, strategy="content")
    cf = engine.similar_movies(1, k=5, strategy="cf")
    assert all(set(m) >= {"movie_id", "title", "similarity"} for m in content + cf)
    assert all(a["similarity"] >= b["similarity"] for a, b in zip(content, content[1:]))
    with pytest.raises(ValueError):
        engine.similar_movies(1, k=3, strategy="magic")


def test_unknown_movie_raises(engine):
    with pytest.raises(KeyError):
        engine.similar_movies(424242, k=3)


def test_top_genres_follows_history(engine, dataset):
    profile = engine.user_profile(1)
    history = dataset.ratings.loc[
        (dataset.ratings["userId"] == 1) & (dataset.ratings["rating"] >= 4.0)
    ]
    assert set(profile["favorite_genres"]) <= {
        g for genres in dataset.movies.set_index("movieId")["genres"].loc[history["movieId"]] for g in genres
    }


def test_predict_rating_returns_clipped_value(engine, dataset):
    value = engine.predicted_rating(1, int(dataset.item_ids[0]))
    assert value is None or 0.5 <= value <= 5.0


def test_search_matches_substring(engine):
    title = engine.dataset.movies["title"].iloc[0]
    hits = engine.search(title[:4], limit=20)
    assert any(h["title"] == title for h in hits)
    assert engine.search("zzz_no_such_movie_zzz") == []


def test_cold_user_falls_back_to_popularity(dataset, split):
    """构造一个没有历史的引擎分支：候选分数应退化为热度榜而非报错。"""
    from movierec.hybrid import RecommenderEngine
    from movierec.train import fit_models, build_engine

    train, _ = split
    settings = Settings()
    models = fit_models(dataset, train, settings, factors=6, iters=8, cf_k=6, content_k=4)
    engine = build_engine(dataset, train, settings, models)
    engine.train_by_user[0] = {"items": np.array([], dtype=np.int64), "ratings": np.array([])}
    idx, scores, _ = engine.rank(int(dataset.user_ids[0]), k=5, strategy="hybrid")
    assert len(idx) == 5
    assert np.isfinite(scores).all()
    top_pop = np.argsort(-engine.popularity)[:20]
    assert set(idx.tolist()) & set(top_pop.tolist())
