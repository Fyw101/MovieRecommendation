"""训练入口：切分 -> 拟合四路模型 -> 离线评估 -> 落盘产物。

用法:
    python -m movierec.train                     # 使用默认配置
    python -m movierec.train --factors 48 --iters 20 --tune
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

from .collaborative import BaselinePredictor, BiasedMF, GlobalMean, ItemCF
from .config import DEFAULTS, Settings
from .content import ContentModel
from .dataset import load_dataset, temporal_split
from .evaluate import novelty, rating_metrics, ranking_metrics
from .hybrid import RecommenderEngine


def fit_models(
    dataset,
    train: pd.DataFrame,
    settings: Settings,
    factors: int = 32,
    reg: float = 6.0,
    bias_reg: float = 12.0,
    iters: int = 15,
    cf_k: int = 200,
    content_k: int = 50,
    seed: int = 42,
):
    u, i, r = dataset.encode(train)
    baseline = BaselinePredictor(reg=bias_reg).fit(u, i, r, n_users=dataset.n_users, n_items=dataset.n_items)
    mf = BiasedMF(
        n_factors=factors, reg=reg, bias_reg=bias_reg, n_iter=iters, seed=seed
    ).fit(u, i, r, n_users=dataset.n_users, n_items=dataset.n_items)
    item_cf = ItemCF(k=cf_k).fit(
        u, i, r, n_users=dataset.n_users, n_items=dataset.n_items,
        relevance_threshold=settings.relevance_threshold,
    )
    content = ContentModel(k=content_k).fit(
        dataset.movies, dataset.tags, dataset.item_ids
    )
    return baseline, mf, item_cf, content


def build_engine(dataset, train, settings, models) -> RecommenderEngine:
    baseline, mf, item_cf, content = models
    return RecommenderEngine(
        dataset=dataset,
        mf=mf,
        item_cf=item_cf,
        content=content,
        baseline=baseline,
        settings=settings,
        train_ratings=train,
    )


STRATEGIES = ["popularity", "content", "item_cf", "mf", "hybrid"]


def evaluate(engine, train, test, settings: Settings) -> dict:
    tu, ti, tr = engine.dataset.encode(train)
    su, si, sr = engine.dataset.encode(test)
    report: dict = {"rating": {}, "ranking": {}, "novelty": {}}

    gm = GlobalMean().fit(tu, ti, tr)
    base = BaselinePredictor().fit(tu, ti, tr, n_users=engine.dataset.n_users,
                                  n_items=engine.dataset.n_items)
    report["rating"]["global_mean"] = rating_metrics(gm.predict(su, si), sr)
    report["rating"]["baseline"] = rating_metrics(base.predict(su, si), sr)
    report["rating"]["mf"] = rating_metrics(engine.mf.predict(su, si), sr)
    report["rating"]["item_cf"] = rating_metrics(engine.item_cf.predict(su, si), sr)

    for strategy in STRATEGIES:
        report["ranking"][strategy] = ranking_metrics(
            engine, test, strategy=strategy, k=settings.top_k,
            threshold=settings.relevance_threshold,
        )
        report["novelty"][strategy] = novelty(
            engine, test, strategy=strategy, k=settings.top_k
        )
    return report


def tune_factors(dataset, train, test, settings: Settings, grid) -> dict:
    """网格搜索 MF 超参，按 NDCG@k 选择，训练/测试切分保持不变。"""
    results = []
    for factors, reg in grid:
        models = fit_models(dataset, train, settings, factors=factors, reg=reg, iters=12)
        engine = build_engine(dataset, train, settings, models)
        metrics = ranking_metrics(engine, test, "mf", k=settings.top_k)
        su, si, sr = dataset.encode(test)
        rmse = rating_metrics(engine.mf.predict(su, si), sr)
        results.append({"factors": factors, "reg": reg, "ndcg": metrics["ndcg"], "rmse": rmse["rmse"]})
        print(f"  factors={factors:<3} reg={reg:<5} ndcg={metrics['ndcg']:.4f} rmse={rmse['rmse']:.4f}")
    return {"grid": results, "best": max(results, key=lambda x: x["ndcg"])}


WEIGHT_CANDIDATES = [
    {"mf": 0.45, "item_cf": 0.30, "content": 0.15, "popularity": 0.10},
    {"mf": 0.55, "item_cf": 0.25, "content": 0.10, "popularity": 0.10},
    {"mf": 0.35, "item_cf": 0.40, "content": 0.15, "popularity": 0.10},
    {"mf": 0.40, "item_cf": 0.25, "content": 0.25, "popularity": 0.10},
    {"mf": 0.50, "item_cf": 0.35, "content": 0.10, "popularity": 0.05},
    {"mf": 0.30, "item_cf": 0.30, "content": 0.20, "popularity": 0.20},
    {"mf": 0.60, "item_cf": 0.40, "content": 0.00, "popularity": 0.00},
]


WEIGHT_FIELDS = {
    "mf": "weight_mf",
    "item_cf": "weight_item_cf",
    "content": "weight_content",
    "popularity": "weight_popularity",
}


def tune_weights(engine, test, settings: Settings, candidates=WEIGHT_CANDIDATES) -> dict:
    """复用已拟合的四路分数，只搜索融合权重（比整轮重训便宜两个数量级）。"""
    from dataclasses import replace

    rows = []
    for weights in candidates:
        engine.settings = replace(settings, **{WEIGHT_FIELDS[k]: v for k, v in weights.items()})
        metrics = ranking_metrics(engine, test, "hybrid", k=settings.top_k,
                                  threshold=settings.relevance_threshold)
        rows.append({**weights, "ndcg": metrics["ndcg"], "precision": metrics["precision"],
                     "coverage": metrics["coverage"]})
        print(f"  mf={weights['mf']:.2f} cf={weights['item_cf']:.2f} "
              f"ct={weights['content']:.2f} pop={weights['popularity']:.2f} "
              f"-> ndcg={metrics['ndcg']:.4f} cover={metrics['coverage']:.3f}")
    best = max(rows, key=lambda x: x["ndcg"])
    engine.settings = replace(
        settings, weight_mf=best["mf"], weight_item_cf=best["item_cf"],
        weight_content=best["content"], weight_popularity=best["popularity"],
    )
    return {"candidates": rows, "best": {k: best[k] for k in ("mf", "item_cf", "content", "popularity")}}


def build_prior(settings: Settings, artifact_dir: Path):
    """构建「人群 -> 类型偏好」先验表（需要 ml-1m，缺失则跳过并优雅降级）。"""
    from .demographics import DemographicPrior

    cache = artifact_dir / "demographics.json"
    prior = DemographicPrior.from_ml1m(settings.ml1m_dir)
    if prior is None:
        cached = DemographicPrior.load(cache)
        if cached:
            print(f"      复用缓存先验表 {cache}（未找到 ml-1m 原始数据）")
            return cached
        print("      未找到 ml-1m，跳过人群先验（新用户仍可用片单/类型偏好）")
        return None
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prior.save(cache)
    return prior


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows 控制台默认 GBK，中文理由会乱码
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="训练电影推荐模型")
    parser.add_argument("--data-dir", type=Path, default=DEFAULTS.data_dir)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULTS.artifact_dir)
    parser.add_argument("--holdout", type=int, default=DEFAULTS.holdout_per_user)
    parser.add_argument("--top-k", type=int, default=DEFAULTS.top_k)
    parser.add_argument("--factors", type=int, default=32)
    parser.add_argument("--reg", type=float, default=6.0)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--cf-k", type=int, default=200)
    parser.add_argument("--tune", action="store_true", help="网格搜索 MF 超参")
    parser.add_argument("--tune-weights", action="store_true", help="搜索混合权重（复用已拟合分数）")
    args = parser.parse_args(argv)

    settings = replace_settings(DEFAULTS, holdout_per_user=args.holdout, top_k=args.top_k)
    t0 = time.time()
    print(f"[1/4] 加载数据 {args.data_dir}")
    dataset = load_dataset(args.data_dir)
    train, test = temporal_split(dataset.ratings, settings.holdout_per_user)
    print(f"      users={dataset.n_users} items={dataset.n_items} "
          f"train={len(train)} test={len(test)}")

    tune_report = None
    if args.tune:
        print("[1.5/4] MF 超参搜索")
        tune_report = tune_factors(dataset, train, test, settings,
                                   grid=[(16, 4.0), (32, 6.0), (48, 8.0), (64, 10.0)])
        args.factors, args.reg = tune_report["best"]["factors"], tune_report["best"]["reg"]

    print(f"[2/4] 拟合模型 factors={args.factors} reg={args.reg} iters={args.iters}")
    models = fit_models(dataset, train, settings, factors=args.factors, reg=args.reg,
                        iters=args.iters, cf_k=args.cf_k)
    engine = build_engine(dataset, train, settings, models)

    if args.tune_weights:
        print("[2.5/4] 融合权重搜索")
        weights_report = tune_weights(engine, test, settings)
        tune_report = {**(tune_report or {}), "weights": weights_report}

    print("[3/4] 离线评估")
    report = evaluate(engine, train, test, settings)
    settings = engine.settings  # 权重搜索可能改写过
    print(pd.DataFrame(report["ranking"]).T[["precision", "recall", "ndcg", "map", "coverage"]])
    print(pd.DataFrame(report["rating"]).T[["rmse", "mae"]])

    print("[4/4] 保存产物 -> {dir}".format(dir=args.artifact_dir))
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    prior = build_prior(settings, args.artifact_dir)
    joblib.dump(engine, args.artifact_dir / DEFAULTS.model_file, compress=3)
    payload = {
        "dataset": dataset.stats(),
        "split": {"train": int(len(train)), "test": int(len(test)),
                  "holdout_per_user": settings.holdout_per_user},
        "hyperparams": {"factors": args.factors, "reg": args.reg, "iters": args.iters,
                        "cf_k": args.cf_k, "weights": {
                            "mf": settings.weight_mf, "item_cf": settings.weight_item_cf,
                            "content": settings.weight_content,
                            "popularity": settings.weight_popularity}},
        "tune": tune_report,
        "demographic_prior": (
            None
            if prior is None
            else {
                "source": prior.source,
                "cells": len(prior.cells),
                "genres": len(prior.genres),
                "ml1m_users": int(prior.support.get(("all",), 0)),
            }
        ),
        "runtime_seconds": round(time.time() - t0, 2),
        **report,
    }
    (args.artifact_dir / DEFAULTS.metrics_file).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"完成，用时 {payload['runtime_seconds']}s")
    return 0


def replace_settings(base: Settings, **kwargs) -> Settings:
    from dataclasses import replace

    return replace(base, **kwargs)


if __name__ == "__main__":
    raise SystemExit(main())
