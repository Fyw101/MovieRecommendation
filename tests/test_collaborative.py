from __future__ import annotations

import numpy as np
import pytest

from movierec.collaborative import (
    BaselinePredictor,
    BiasedMF,
    GlobalMean,
    ItemCF,
    _topk_per_row,
)
from movierec.evaluate import rating_metrics
from scipy import sparse


def _synthetic(n_users=40, n_items=25, seed=3):
    """r = mu + bu + bi + noise，带低秩交互项，供模型收敛性断言。"""
    rng = np.random.default_rng(seed)
    bu_true = rng.normal(0, 0.6, n_users)
    bi_true = rng.normal(0, 0.5, n_items)
    P = rng.normal(0, 0.3, (n_users, 4))
    Q = rng.normal(0, 0.3, (n_items, 4))
    u, i = np.meshgrid(np.arange(n_users), np.arange(n_items), indexing="ij")
    keep = rng.random(u.size) < 0.4
    u, i = u.ravel()[keep], i.ravel()[keep]
    r = 3.5 + bu_true[u] + bi_true[i] + np.einsum("ij,ij->i", P[u], Q[i]) + rng.normal(0, 0.1, len(u))
    r = np.clip(np.round(r * 2) / 2, 0.5, 5.0)
    return u, i, r, bu_true, bi_true, P, Q


def test_global_mean_is_constant():
    u, i, r, *_ = _synthetic()
    model = GlobalMean().fit(u, i, r)
    assert np.allclose(model.predict(np.zeros(5, dtype=int), np.zeros(5, dtype=int)), r.mean())


def test_baseline_recovers_user_and_item_offsets():
    u, i, r, bu_true, bi_true, *_ = _synthetic()
    base = BaselinePredictor(reg=1.0, iters=8).fit(u, i, r, n_users=40, n_items=25)
    assert np.corrcoef(base.bu, bu_true)[0, 1] > 0.9
    assert np.corrcoef(base.bi, bi_true)[0, 1] > 0.9
    assert rating_metrics(base.predict(u, i), r)["rmse"] < rating_metrics(
        GlobalMean().fit(u, i, r).predict(u, i), r
    )["rmse"]


def test_baseline_shrinks_cold_items_to_zero():
    u = np.array([0, 0, 1, 1])
    i = np.array([0, 1, 0, 1])
    r = np.array([5.0, 1.0, 4.0, 2.0])
    base = BaselinePredictor(reg=50.0).fit(u, i, r, n_users=2, n_items=4)
    assert base.bi[0] > 0 > base.bi[1]
    assert base.bi[2] == 0.0  # 从未被评分的物品
    assert np.isclose(base.predict(np.array([1]), np.array([2]))[0], base.mu + base.bu[1])


def test_mf_beats_baseline_on_low_rank_data():
    u, i, r, _, _, _, _ = _synthetic()
    split = len(u) * 4 // 5
    perm = np.random.default_rng(0).permutation(len(u))
    u, i, r = u[perm], i[perm], r[perm]
    tu, ti, tr = u[:split], i[:split], r[:split]
    su, si, sr = u[split:], i[split:], r[split:]
    base = BaselinePredictor().fit(tu, ti, tr, n_users=40, n_items=25)
    mf = BiasedMF(n_factors=6, reg=2.0, bias_reg=6.0, n_iter=20).fit(
        tu, ti, tr, n_users=40, n_items=25
    )
    rmse_base = rating_metrics(base.predict(su, si), sr)["rmse"]
    rmse_mf = rating_metrics(mf.predict(su, si), sr)["rmse"]
    assert rmse_mf < rmse_base
    assert mf.train_rmse < 0.5


def test_mf_shapes_and_rank_scores():
    u, i, r, *_ = _synthetic(n_users=12, n_items=10)
    mf = BiasedMF(n_factors=5, n_iter=8).fit(u, i, r, n_users=12, n_items=10)
    assert mf.P.shape == (12, 5)
    assert mf.Q.shape == (10, 5)
    scores = mf.rank_scores(0)
    assert scores.shape == (10,)
    assert np.isfinite(scores).all()


def test_itemcf_finds_twin_items():
    u = np.concatenate([np.arange(20), np.arange(20)])
    i = np.concatenate([np.full(20, 0), np.full(20, 1)])
    r = np.array([4.5] * 20 + [4.5] * 20)
    u2 = np.concatenate([u, np.arange(20)])
    i2 = np.concatenate([i, np.full(20, 2)])
    r2 = np.concatenate([r, np.full(20, 1.0)])
    cf = ItemCF(k=5).fit(u2, i2, r2, n_users=20, n_items=3, relevance_threshold=4.0)
    row = cf.sim.getrow(0)
    assert 1 in row.indices.tolist()
    assert 2 not in row.indices.tolist()  # 反向偏好不应成为正邻居
    assert 0 not in row.indices.tolist()  # 自身不入邻居表


def test_itemcf_rank_scores_prefer_twin_item():
    u = np.concatenate([np.arange(15), np.arange(15), np.arange(15)])
    i = np.concatenate([np.full(15, 0), np.full(15, 1), np.full(15, 2)])
    r = np.concatenate([np.full(15, 5.0), np.full(15, 4.5), np.full(15, 1.0)])
    cf = ItemCF(k=3).fit(u, i, r, n_users=15, n_items=4, relevance_threshold=4.0)
    # 0 号物品无人看过，但与 1 号孪生：用户 0 喜欢 1 号，应把 0 排在 2 之前
    user0_liked = cf.liked.getrow(0).indices.tolist()
    assert 1 in user0_liked and 2 not in user0_liked
    scores = cf.rank_scores(0)
    assert scores[0] > 0 and scores[0] >= scores[2]


def test_itemcf_prediction_improves_over_baseline():
    u, i, r, *_ = _synthetic(n_users=30, n_items=20, seed=11)
    split = len(u) * 4 // 5
    perm = np.random.default_rng(1).permutation(len(u))
    u, i, r = u[perm], i[perm], r[perm]
    tu, ti, tr = u[:split], i[:split], r[:split]
    su, si, sr = u[split:], i[split:], r[split:]
    cf = ItemCF(k=40, shrinkage=5.0).fit(tu, ti, tr, n_users=30, n_items=20)
    rmse_base = rating_metrics(cf.baseline.predict(su, si), sr)["rmse"]
    rmse_cf = rating_metrics(cf.predict(su, si), sr)["rmse"]
    assert rmse_cf < rmse_base


def test_topk_per_row_keeps_k_and_drops_self():
    mat = sparse.csr_matrix(
        np.array([[1.0, 0.9, 0.1, 0.0], [0.8, 1.0, 0.7, 0.2], [0.1, 0.6, 1.0, 0.9]])
    )
    out = _topk_per_row(mat, k=2)
    assert out.shape == mat.shape
    assert 0 not in out.getrow(0).indices.tolist()
    assert out.getrow(0).indices.tolist() == [1, 2]  # 0.0 的列被正数过滤掉
    assert out.getrow(1).indices.tolist() == [0, 2]
    assert out.getrow(2).indices.tolist() == [3, 1]


def test_unknown_strategy_raises(engine):
    with pytest.raises(ValueError, match="未知策略"):
        engine.weights_for("deep_cf")
