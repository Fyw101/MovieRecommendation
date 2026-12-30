from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from movierec.api import create_app
from movierec.config import DEFAULTS, Settings


@pytest.fixture()
def client(engine):
    settings = replace(DEFAULTS, artifact_dir=Path("tests") / "__no_artifacts__")
    with TestClient(create_app(engine=engine, settings=settings)) as c:
        yield c


@pytest.fixture()
def cold_client():
    """没有训练产物时的服务：接口应返回 503 而不是 500。"""
    settings = replace(DEFAULTS, artifact_dir=Path("tests") / "__no_artifacts__")
    with TestClient(create_app(engine=None, settings=settings)) as c:
        yield c


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["dataset"]["users"] > 0
    assert "hybrid" in body["strategies"]


def test_health_without_artifacts(cold_client):
    body = cold_client.get("/health").json()
    assert body["model_loaded"] is False
    response = cold_client.get("/api/users/1/recommendations")
    assert response.status_code == 503
    assert "movierec.train" in response.json()["detail"]


def test_metrics_missing_returns_404(cold_client):
    assert cold_client.get("/api/metrics").status_code == 404


def test_list_users(client, dataset):
    body = client.get("/api/users", params={"limit": 3}).json()
    assert body["total"] == dataset.n_users
    assert len(body["items"]) == 3
    assert body["items"][0]["rated_count"] > 0


def test_recommendations_schema(client):
    res = client.get("/api/users/1/recommendations", params={"k": 5, "strategy": "hybrid"})
    assert res.status_code == 200
    items = res.json()
    assert len(items) == 5
    first = items[0]
    assert {"rank", "movie_id", "title", "genres", "score", "reasons", "rating_count", "mean_rating"} <= set(first)
    assert [it["rank"] for it in items] == [1, 2, 3, 4, 5]
    assert all(it["score"] >= items[-1]["score"] for it in items)


@pytest.mark.parametrize("strategy", ["hybrid", "mf", "item_cf", "content", "popularity"])
def test_every_strategy_serves_recommendations(client, strategy):
    res = client.get("/api/users/1/recommendations", params={"k": 3, "strategy": strategy})
    assert res.status_code == 200
    assert len(res.json()) == 3


def test_unknown_strategy_is_rejected(client):
    assert client.get("/api/users/1/recommendations", params={"strategy": "magic"}).status_code == 422


def test_unknown_user_is_404(client):
    assert client.get("/api/users/424242/recommendations").status_code == 404
    assert client.get("/api/users/424242/profile").status_code == 404


def test_k_bounds_are_validated(client):
    assert client.get("/api/users/1/recommendations", params={"k": 0}).status_code == 422
    assert client.get("/api/users/1/recommendations", params={"k": 5000}).status_code == 422


def test_profile(client, engine):
    body = client.get("/api/users/1/profile").json()
    assert body["user_id"] == 1
    assert body["rated_count"] == len(engine.train_by_user[0]["items"])
    assert isinstance(body["favorite_genres"], list)


def test_predicted_rating_vs_actual(client, dataset):
    row = dataset.ratings.iloc[0]
    body = client.get(
        "/api/users/{}/rating".format(int(row["userId"])), params={"movie_id": int(row["movieId"])}
    ).json()
    assert body["actual_rating"] == float(row["rating"])
    assert 0.5 <= body["predicted_rating"] <= 5.0


def test_similar_movies(client):
    for strategy in ("content", "cf"):
        res = client.get("/api/movies/1/similar", params={"k": 4, "strategy": strategy})
        assert res.status_code == 200, strategy
        items = res.json()
        assert items
        assert all("similarity" in it and it["movie_id"] != 1 for it in items)


def test_movie_detail_and_404(client):
    body = client.get("/api/movies/1").json()
    assert body["title"].startswith("Movie 1")
    assert client.get("/api/movies/999999").status_code == 404


def test_search(client):
    res = client.get("/api/search", params={"q": "Movie 1", "limit": 30})
    assert res.status_code == 200
    assert any(item["title"].startswith("Movie 1 (") for item in res.json())
    assert client.get("/api/search", params={"q": ""}).status_code == 422


def test_serves_frontend(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "电影推荐引擎" in page.text
    for asset in ("/static/app.js", "/static/styles.css"):
        assert client.get(asset).status_code == 200


def test_openapi_documents_all_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/api/metrics", "/api/users", "/api/search"} <= set(paths)
