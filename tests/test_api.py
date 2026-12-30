from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from movierec.api import create_app
from movierec.config import DEFAULTS, Settings


@pytest.fixture()
def api_settings(tmp_path):
    """隔离：不读真实 ml-1m，也不往项目目录写 SQLite。"""
    return replace(
        DEFAULTS,
        artifact_dir=tmp_path / "artifacts",
        db_path=tmp_path / "test.db",
        ml1m_dir=tmp_path / "no-ml-1m",
    )


@pytest.fixture()
def client(engine, api_settings):
    with TestClient(create_app(engine=engine, settings=api_settings, prior=None)) as c:
        yield c
    engine.catalog.replace([])  # 复位扩展目录，避免用例之间互相污染


@pytest.fixture()
def cold_client(api_settings):
    """没有训练产物时的服务：接口应返回 503 而不是 500。"""
    with TestClient(create_app(engine=None, settings=api_settings)) as c:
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


# ------------------------------------------------------------------ 自定义电影
def test_create_and_list_custom_movie(client):
    res = client.post(
        "/api/movies",
        json={"title": "My Weekend Film", "year": 2024, "genres": ["Comedy", "Romance"], "tags": "cheap fun"},
    )
    assert res.status_code == 200, res.text
    movie_id = res.json()["movie_id"]
    assert res.json()["cold_start"] is True
    assert res.json()["catalog"]["n_custom"] == 1

    listed = client.get("/api/custom-movies").json()
    assert [m["movie_id"] for m in listed] == [movie_id]
    assert listed[0]["genres"] == ["Comedy", "Romance"]

    detail = client.get(f"/api/movies/{movie_id}")
    assert detail.status_code == 200 and detail.json()["cold_start"] is True

    search = client.get("/api/search", params={"q": "Weekend"}).json()
    assert any(m["movie_id"] == movie_id for m in search)

    content_sim = client.get(f"/api/movies/{movie_id}/similar", params={"k": 5})
    assert content_sim.status_code == 200 and content_sim.json() != []
    # 没有共现数据，CF 口径应为空
    cf_sim = client.get(f"/api/movies/{movie_id}/similar", params={"strategy": "cf"})
    assert cf_sim.status_code == 200 and cf_sim.json() == []

    assert client.delete(f"/api/movies/{movie_id}").status_code == 200
    assert client.get("/api/custom-movies").json() == []
    assert client.get(f"/api/movies/{movie_id}").status_code == 404


def test_custom_movie_validation(client):
    assert client.post("/api/movies", json={"title": ""}).status_code == 422
    assert client.post("/api/movies", json={"title": "X", "year": 1200}).status_code == 422


def test_catalog_endpoint_reports_state(client):
    body = client.get("/api/catalog").json()
    assert body["n_custom"] == 0
    assert body["searchable"] == body["n_base"]
    assert body["store"]["visitors"] == 0


# ------------------------------------------------------------------ 访客推荐
def test_visitor_flow_end_to_end(client, dataset):
    user = int(dataset.user_ids[2])
    picked = dataset.ratings.loc[
        (dataset.ratings["userId"] == user) & (dataset.ratings["rating"] >= 4.0)
    ].head(6)
    payload = {
        "name": "面试演示",
        "gender": "F",
        "age_bucket": "25",
        "education": "bachelor",
        "favorite_genres": ["Sci-Fi"],
        "ratings": [
            {"movie_id": int(r.movieId), "rating": float(r.rating)} for r in picked.itertuples()
        ],
    }
    assert len({p["movie_id"] for p in payload["ratings"]}) == len(payload["ratings"])
    created = client.post("/api/visitors", json=payload)
    assert created.status_code == 200, created.text
    visitor_id = created.json()["visitor_id"]
    assert created.json()["fold_in_support"] == len(payload["ratings"])
    assert created.json()["prior_available"] is False  # 测试环境没有 ml-1m

    recs = client.get(f"/api/visitors/{visitor_id}/recommendations", params={"k": 5})
    assert recs.status_code == 200
    items = recs.json()
    assert len(items) == 5
    assert [it["rank"] for it in items] == [1, 2, 3, 4, 5]
    assert all(it["reasons"] for it in items)
    seed_ids = {p["movie_id"] for p in payload["ratings"]}
    assert seed_ids.isdisjoint({it["movie_id"] for it in items})

    again = client.get(f"/api/visitors/{visitor_id}")
    body = again.json()
    assert len(body["ratings"]) == len(payload["ratings"])
    assert body["favorite_genres"] == ["Sci-Fi"]
    assert body["catalog"]["n_base"] == dataset.n_items


def test_visitor_can_add_ratings_incrementally(client, dataset):
    visitor_id = client.post("/api/visitors", json={"gender": "M", "age_bucket": "18"}).json()["visitor_id"]
    movie_id = int(dataset.ratings["movieId"].iloc[0])
    res = client.post(f"/api/visitors/{visitor_id}/ratings", json=[{"movie_id": movie_id, "rating": 5.0}])
    assert res.status_code == 200
    assert res.json()["fold_in_support"] == 1
    assert client.post(f"/api/visitors/424242/ratings", json=[{"movie_id": movie_id, "rating": 5.0}]).status_code == 404


def test_visitor_demographics_are_validated(client):
    assert client.post("/api/visitors", json={"gender": "X"}).status_code == 422
    assert client.post("/api/visitors", json={"age_bucket": "99"}).status_code == 422
    assert client.post("/api/visitors", json={"education": "phd"}).status_code == 422
    assert client.post("/api/visitors", json={"ratings": [{"movie_id": 1, "rating": 9}]}).status_code == 422


def test_visitor_recommendations_can_disable_demographics(client, dataset):
    visitor_id = client.post(
        "/api/visitors",
        json={
            "gender": "F",
            "age_bucket": "35",
            "ratings": [{"movie_id": int(m), "rating": 5.0} for m in dataset.item_ids[:4]],
        },
    ).json()["visitor_id"]
    with_prior = client.get(f"/api/visitors/{visitor_id}/recommendations", params={"k": 5, "use_demographics": True})
    without = client.get(f"/api/visitors/{visitor_id}/recommendations", params={"k": 5, "use_demographics": False})
    assert with_prior.status_code == without.status_code == 200
    assert len(without.json()) == 5


def test_visitor_list_and_delete(client):
    first = client.post("/api/visitors", json={"gender": "M"}).json()["visitor_id"]
    listing = client.get("/api/visitors").json()
    assert listing["total"] == 1 and listing["items"][0]["visitor_id"] == first
    assert client.delete(f"/api/visitors/{first}").status_code == 200
    assert client.get(f"/api/visitors/{first}").status_code == 404
    assert client.delete("/api/visitors/4242").status_code == 404


def test_demographic_options_shape(client):
    body = client.get("/api/demographics/options").json()
    assert body["prior_available"] is False
    assert {g["code"] for g in body["age_buckets"]} == {"1", "18", "25", "35", "45", "50", "56"}
    assert "graduate" in {e["code"] for e in body["educations"]}
    assert "代理" in body["note"]
