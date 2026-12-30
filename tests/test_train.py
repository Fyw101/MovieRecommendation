from __future__ import annotations

from movierec.config import Settings
from movierec.train import replace_settings, tune_weights


def test_tune_weights_updates_engine_settings(dataset, split):
    """回归测试：候选权重用的是简写键，必须正确映射到 Settings 的 weight_* 字段。"""
    train, test = split
    from movierec.train import build_engine, fit_models

    settings = Settings()
    models = fit_models(dataset, train, settings, factors=6, iters=6, cf_k=6, content_k=4)
    engine = build_engine(dataset, train, settings, models)
    candidates = [
        {"mf": 1.0, "item_cf": 0.0, "content": 0.0, "popularity": 0.0},
        {"mf": 0.0, "item_cf": 1.0, "content": 0.0, "popularity": 0.0},
    ]
    report = tune_weights(engine, test.head(40), settings, candidates=candidates)
    assert len(report["candidates"]) == 2
    assert set(report["best"]) == {"mf", "item_cf", "content", "popularity"}
    assert engine.settings.weight_mf == report["best"]["mf"]
    assert engine.settings.weight_item_cf == report["best"]["item_cf"]
    # 候选行里同时带着指标，方便写进 metrics.json
    assert {"ndcg", "precision", "coverage"} <= set(report["candidates"][0])


def test_replace_settings_keeps_other_fields():
    updated = replace_settings(Settings(), top_k=20)
    assert updated.top_k == 20
    assert updated.weight_mf == Settings().weight_mf
