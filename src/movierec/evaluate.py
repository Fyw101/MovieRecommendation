"""离线评估：显式评分误差（RMSE/MAE）与隐式排序指标（P/R/NDCG/MAP/覆盖率/新颖度）。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def rating_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    pred = np.clip(np.asarray(pred, dtype=np.float64), 0.5, 5.0)
    err = pred - np.asarray(true, dtype=np.float64)
    return {
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "n": int(len(err)),
    }


def _dcg_gains(hits: list[int]) -> float:
    return sum(1.0 / math.log2(pos + 2) for pos, hit in enumerate(hits) if hit)


def ranking_metrics(
    engine, test: pd.DataFrame, strategy: str = "hybrid", k: int = 10, threshold: float = 4.0
) -> dict[str, float]:
    """协议：对每个用户，在「训练集未出现过」的候选中取 top-k，测试集里评分>=threshold 视为命中。"""
    test = test.loc[test["rating"] >= threshold]
    if test.empty:
        return {m: float("nan") for m in ("precision", "recall", "ndcg", "map", "hit_rate")}
    grouped = test.groupby("userId")["movieId"]
    n_items = engine.dataset.n_items
    served: set[int] = set()
    acc = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "map": 0.0, "hit_rate": 0.0}
    users = 0
    for user_id, rel_movies in grouped:
        if engine.user_idx(user_id) is None:
            continue
        rel = {int(m) for m in rel_movies}
        idx, _, _ = engine.rank(int(user_id), k=k, strategy=strategy)
        rec_ids = [int(engine.dataset.item_ids[i]) for i in idx]
        served.update(rec_ids)
        flags = [1 if r in rel else 0 for r in rec_ids]
        hits = sum(flags)
        acc["precision"] += hits / max(1, len(rec_ids))
        acc["recall"] += hits / len(rel)
        acc["ndcg"] += _dcg_gains(flags) / _dcg_gains([1] * min(len(rel), k))
        prec_at, ap_hits = 0.0, 0
        for pos, flag in enumerate(flags, start=1):
            if flag:
                ap_hits += 1
                prec_at += ap_hits / pos
        acc["map"] += prec_at / min(len(rel), k)
        acc["hit_rate"] += 1 if hits else 0
        users += 1
    if users == 0:
        return {m: float("nan") for m in ("precision", "recall", "ndcg", "map", "hit_rate")}
    out = {key: round(val / users, 4) for key, val in acc.items()}
    out["coverage"] = round(len(served) / n_items, 4)
    out["evaluated_users"] = users
    return out


def novelty(engine, test: pd.DataFrame, strategy: str = "hybrid", k: int = 10) -> float:
    """self-information 均值，越高说明推荐越不扎堆在爆款上。"""
    train_counts = np.asarray(
        (engine.dataset.rating_matrix() > 0).sum(axis=0), dtype=np.float64
    ).ravel()
    total = float(train_counts.sum())
    if total <= 0:
        return float("nan")
    probs = np.maximum(train_counts, 1.0) / total
    scores, n = 0.0, 0
    for user_id in test["userId"].unique():
        if engine.user_idx(user_id) is None:
            continue
        idx, _, _ = engine.rank(int(user_id), k=k, strategy=strategy)
        scores += float(-np.log2(probs[idx]).mean())
        n += 1
    return round(scores / n, 4) if n else float("nan")


def rating_report(dataset, train: pd.DataFrame, test: pd.DataFrame, models: dict) -> pd.DataFrame:
    tu, ti, tr = dataset.encode(train)
    su, si, sr = dataset.encode(test)
    rows = []
    for name, model in models.items():
        metrics = rating_metrics(model.predict(su, si), sr)
        metrics["model"] = name
        if hasattr(model, "train_rmse"):
            metrics["train_rmse"] = round(model.train_rmse, 4)
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("model").sort_values("rmse")


def ranking_report(engine, test: pd.DataFrame, strategies, k: int = 10, threshold=4.0) -> pd.DataFrame:
    rows = []
    for strategy in strategies:
        row = ranking_metrics(engine, test, strategy=strategy, k=k, threshold=threshold)
        row["strategy"] = strategy
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy").sort_values("ndcg", ascending=False)
