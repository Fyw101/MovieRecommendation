from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from movierec.evaluate import novelty, ranking_metrics, rating_metrics


class FakeEngine:
    """只实现 ranking_metrics 需要的最小接口，便于手算指标。"""

    def __init__(self, item_ids, ranking):
        self.item_ids = np.asarray(item_ids)
        self.ranking = ranking  # user_id -> 排序好的 movie_id 列表
        self.dataset = _FakeDataset(self.item_ids)

    def user_idx(self, user_id):
        return 0 if user_id in self.ranking else None

    def rank(self, user_id, k=10, strategy="hybrid", exclude_seen=True):
        order = self.ranking[user_id][:k]
        idx = np.array([int(np.where(self.item_ids == m)[0][0]) for m in order], dtype=int)
        return idx, np.arange(len(idx), dtype=float), {}


class _FakeDataset:
    def __init__(self, item_ids):
        self.item_ids = item_ids
        self.n_items = len(item_ids)

    def rating_matrix(self, df=None):
        return sparse.csr_matrix(
            (np.ones(self.n_items), (np.zeros(self.n_items, dtype=int), np.arange(self.n_items))),
            shape=(1, self.n_items),
        )


def _test_frame(rows):
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_rating_metrics_hand_computed():
    out = rating_metrics(np.array([4.0, 2.0]), np.array([3.0, 3.0]))
    assert out["rmse"] == pytest.approx(1.0)
    assert out["mae"] == pytest.approx(1.0)
    assert out["n"] == 2


def test_rating_metrics_clips_out_of_range_predictions():
    out = rating_metrics(np.array([9.0]), np.array([5.0]))
    assert out["rmse"] == pytest.approx(0.0)  # 9 -> clip 到 5


def test_hit_at_first_position():
    engine = FakeEngine([10, 11, 12, 13], {1: [10, 11, 12, 13]})
    test = _test_frame([(1, 10, 5.0, 1)])
    out = ranking_metrics(engine, test, k=2)
    assert out["precision"] == pytest.approx(0.5)
    assert out["recall"] == pytest.approx(1.0)
    assert out["ndcg"] == pytest.approx(1.0)
    assert out["map"] == pytest.approx(1.0)
    assert out["hit_rate"] == pytest.approx(1.0)


def test_hit_at_second_position_penalises_ndcg_and_map():
    engine = FakeEngine([10, 11, 12, 13], {1: [11, 10, 12, 13]})
    out = ranking_metrics(engine, _test_frame([(1, 10, 4.5, 1)]), k=2)
    assert out["precision"] == pytest.approx(0.5)
    assert out["ndcg"] == pytest.approx(1 / math.log2(3), abs=1e-4)
    assert out["map"] == pytest.approx(0.5)


def test_multiple_relevant_items_idcg_uses_k():
    engine = FakeEngine([10, 11, 12, 13], {1: [10, 11, 12, 13]})
    out = ranking_metrics(engine, _test_frame([(1, 10, 5.0, 1), (1, 11, 4.0, 2), (1, 12, 4.5, 3)]), k=2)
    assert out["precision"] == pytest.approx(1.0)
    assert out["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["ndcg"] == pytest.approx(1.0)
    # MAP@K 按 min(K, |rel|) 归一：前两位全命中即为 1.0，第三个正样本未被曝光只影响 recall
    assert out["map"] == pytest.approx(1.0)


def test_low_rated_items_are_not_relevant():
    engine = FakeEngine([10, 11], {1: [10, 11]})
    out = ranking_metrics(engine, _test_frame([(1, 10, 2.0, 1)]), k=2, threshold=4.0)
    assert math.isnan(out["precision"])  # 该用户没有正样本，被跳过


def test_unknown_users_skipped_and_coverage_reported():
    engine = FakeEngine([10, 11, 12], {1: [10, 11, 12]})
    out = ranking_metrics(engine, _test_frame([(1, 10, 5.0, 1), (77, 11, 5.0, 1)]), k=1)
    assert out["evaluated_users"] == 1
    assert out["coverage"] == pytest.approx(1 / 3, abs=1e-4)


def test_novelty_is_positive_and_bounded(engine, split):
    """self-information 上界是 log2(评分总数)：越冷门的物品被推得越多，新颖度越高。"""
    _, test = split
    total = len(engine.dataset.ratings)
    value = novelty(engine, test.head(20), strategy="popularity", k=5)
    assert np.isfinite(value) and 0 < value <= math.log2(total)
    assert novelty(engine, test.head(20), strategy="hybrid", k=5) > 0


def test_map_penalises_late_hits():
    """命中位置越靠后，MAP@K 越低（precision@pos 累加后归一）。"""
    frame = _test_frame([(1, 12, 4.5, 1)])
    early = ranking_metrics(FakeEngine([10, 11, 12], {1: [12, 10, 11]}), frame, k=2)
    late = ranking_metrics(FakeEngine([10, 11, 12], {1: [10, 11, 12]}), frame, k=2)
    assert early["map"] == pytest.approx(1.0)
    assert late["map"] == pytest.approx(0.0)  # 正样本落在 K 之外
