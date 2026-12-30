"""FastAPI 服务：/api 提供推荐、相似电影、搜索与评估指标，/ 提供静态前端。

启动:
    uvicorn movierec.api:app --reload
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import DEFAULTS, Settings
from .hybrid import RecommenderEngine

Strategy = Literal["hybrid", "mf", "item_cf", "content", "popularity"]


class Movie(BaseModel):
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    imdb_id: str | None = None


class Recommendation(Movie):
    rank: int
    score: float
    predicted_rating: float | None = None
    reasons: list[str] = Field(default_factory=list)
    rating_count: int = 0
    mean_rating: float | None = None


class SimilarMovie(Movie):
    similarity: float
    rating_count: int = 0
    mean_rating: float | None = None


class UserProfile(BaseModel):
    user_id: int
    rated_count: int
    mean_rating: float | None = None
    favorite_genres: list[str] = Field(default_factory=list)
    top_rated: list[dict] = Field(default_factory=list)


class Health(BaseModel):
    status: str
    model_loaded: bool
    dataset: dict | None = None
    strategies: list[str] = Field(default_factory=list)


def load_engine(artifact_dir: Path) -> RecommenderEngine | None:
    path = Path(artifact_dir) / DEFAULTS.model_file
    if not path.exists():
        return None
    return joblib.load(path)


def _engine(request: Request) -> RecommenderEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="模型尚未就绪，请先运行 python -m movierec.train 生成 artifacts/model.joblib",
        )
    return engine


def create_app(engine: RecommenderEngine | None = None, settings: Settings = DEFAULTS) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine if engine is not None else load_engine(settings.artifact_dir)
        app.state.metrics = None
        metrics_path = Path(settings.artifact_dir) / DEFAULTS.metrics_file
        if metrics_path.exists():
            app.state.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        yield

    app = FastAPI(
        title="Movie Recommendation API",
        description="MovieLens ml-latest-small 上的混合推荐（MF + ItemCF + 内容 + 热度）",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=Health, tags=["meta"])
    def health(request: Request) -> Health:
        eng = getattr(request.app.state, "engine", None)
        return Health(
            status="ok",
            model_loaded=eng is not None,
            dataset=eng.dataset.stats() if eng else None,
            strategies=["hybrid", "mf", "item_cf", "content", "popularity"],
        )

    @app.get("/api/metrics", tags=["meta"])
    def metrics(request: Request) -> dict:
        payload = getattr(request.app.state, "metrics", None)
        if payload is None:
            raise HTTPException(status_code=404, detail="未找到 artifacts/metrics.json")
        return payload

    @app.get("/api/users", tags=["data"])
    def list_users(
        request: Request,
        limit: int = Query(20, ge=1, le=610),
        offset: int = Query(0, ge=0),
    ) -> dict:
        eng = _engine(request)
        ids = [int(x) for x in eng.dataset.user_ids]
        counts = getattr(request.app.state, "user_counts", None)
        if counts is None:
            counts = eng.dataset.ratings.groupby("userId").size()
            request.app.state.user_counts = counts
        return {
            "total": len(ids),
            "items": [
                {"user_id": uid, "rated_count": int(counts.get(uid, 0))}
                for uid in ids[offset : offset + limit]
            ],
        }

    @app.get("/api/users/{user_id}/recommendations", response_model=list[Recommendation], tags=["rec"])
    def recommendations(
        request: Request,
        user_id: int,
        k: int = Query(10, ge=1, le=100),
        strategy: Strategy = "hybrid",
        exclude_seen: bool = True,
    ) -> list[Recommendation]:
        eng = _engine(request)
        if eng.user_idx(user_id) is None:
            raise HTTPException(status_code=404, detail=f"user {user_id} 不在训练集中")
        try:
            return [
                Recommendation(**r)
                for r in eng.recommend(user_id, k=k, strategy=strategy, exclude_seen=exclude_seen)
            ]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/users/{user_id}/profile", response_model=UserProfile, tags=["rec"])
    def profile(request: Request, user_id: int) -> UserProfile:
        eng = _engine(request)
        try:
            return UserProfile(**eng.user_profile(user_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/users/{user_id}/rating", tags=["rec"])
    def predicted_rating(
        request: Request, user_id: int, movie_id: int = Query(..., ge=1)
    ) -> dict:
        eng = _engine(request)
        item = eng.item_idx(movie_id)
        if eng.user_idx(user_id) is None or item is None:
            raise HTTPException(status_code=404, detail="user 或 movie 不存在")
        return {
            "user_id": user_id,
            "movie_id": movie_id,
            "predicted_rating": eng.predicted_rating(user_id, movie_id),
            "actual_rating": _actual_rating(eng, user_id, movie_id),
        }

    @app.get("/api/movies/{movie_id}/similar", response_model=list[SimilarMovie], tags=["rec"])
    def similar(
        request: Request,
        movie_id: int,
        k: int = Query(10, ge=1, le=100),
        strategy: Literal["content", "cf"] = "content",
    ) -> list[SimilarMovie]:
        eng = _engine(request)
        if eng.item_idx(movie_id) is None:
            raise HTTPException(status_code=404, detail=f"movie {movie_id} 不在目录中")
        return [SimilarMovie(**m) for m in eng.similar_movies(movie_id, k=k, strategy=strategy)]

    @app.get("/api/movies/{movie_id}", response_model=Movie, tags=["data"])
    def movie(request: Request, movie_id: int) -> Movie:
        eng = _engine(request)
        info = eng.dataset.movie_info(movie_id)
        if info is None or eng.item_idx(movie_id) is None:
            raise HTTPException(status_code=404, detail=f"movie {movie_id} 不存在")
        return Movie(**info)

    @app.get("/api/search", response_model=list[Movie], tags=["data"])
    def search(
        request: Request, q: str = Query(..., min_length=1, max_length=60), limit: int = Query(10, ge=1, le=50)
    ) -> list[Movie]:
        eng = _engine(request)
        return [
            Movie(**{kk: vv for kk, vv in m.items() if kk in Movie.model_fields})
            for m in eng.search(q, limit=limit)
        ]

    static_dir = Path(settings.static_dir)
    if static_dir.exists():
        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(static_dir / "index.html")

        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    return app


def _actual_rating(engine: RecommenderEngine, user_id: int, movie_id: int) -> float | None:
    rows = engine.dataset.ratings
    hit = rows.loc[(rows["userId"] == user_id) & (rows["movieId"] == movie_id)]
    return None if hit.empty else float(hit["rating"].iloc[0])


app = create_app()
