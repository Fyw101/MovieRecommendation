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
from .onboarding import GUEST_WEIGHTS

Strategy = Literal["hybrid", "mf", "item_cf", "content", "popularity"]


class Movie(BaseModel):
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    imdb_id: str | None = None
    cold_start: bool = False
    source: str | None = None


class MovieInput(BaseModel):
    title: str = Field(..., min_length=1, max_length=140)
    year: int | None = Field(None, ge=1880, le=2100)
    genres: list[str] = Field(default_factory=list, max_length=20)
    tags: str = Field("", max_length=600)
    imdb_id: str | None = Field(None, max_length=16)


class RatingInput(BaseModel):
    movie_id: int = Field(..., ge=1)
    rating: float = Field(..., ge=0.5, le=5.0)


class VisitorInput(BaseModel):
    name: str | None = Field(None, max_length=40)
    gender: Literal["F", "M"] | None = None
    age_bucket: Literal["1", "18", "25", "35", "45", "50", "56"] | None = None
    education: Literal["high_school", "bachelor", "graduate", "undisclosed"] | None = None
    favorite_genres: list[str] = Field(default_factory=list, max_length=20)
    ratings: list[RatingInput] = Field(default_factory=list, max_length=200)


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


def _store(request: Request):
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="存储未就绪（需先加载模型）")
    return store


def _load_session(request: Request, visitor_id: int):
    """从 SQLite 读档案，折算成 GuestSession（fold-in 在这里发生）。"""
    store = _store(request)
    profile = store.get_visitor(visitor_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"visitor {visitor_id} 不存在")
    guest = request.app.state.guest
    session = guest.build_session(
        ratings=[(r["movie_id"], r["rating"]) for r in profile["ratings"]],
        gender=profile["gender"],
        age_bucket=profile["age_bucket"],
        education=profile["education"],
        favorite_genres=profile["favorite_genres"],
        visitor_id=int(visitor_id),
    )
    return profile, session


def _visitor_payload(request: Request, engine, visitor_id: int) -> dict:
    profile, session = _load_session(request, visitor_id)
    return {
        **profile,
        "fold_in_support": session.fold_in_support,
        "demographic_group": session.prior_group,
        "prior_available": bool(request.app.state.prior),
        "catalog": {"n_base": engine.catalog.n_base, "n_custom": engine.catalog.n_custom},
    }


def create_app(
    engine: RecommenderEngine | None = None,
    settings: Settings = DEFAULTS,
    prior=None,
    store=None,
) -> FastAPI:
    """prior / store 允许外部注入，测试里就不会去读真实 ml-1m，也不会写项目目录。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine if engine is not None else load_engine(settings.artifact_dir)
        app.state.metrics = None
        app.state.prior = prior
        app.state.store = store
        app.state.guest = None
        metrics_path = Path(settings.artifact_dir) / DEFAULTS.metrics_file
        if metrics_path.exists():
            app.state.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if app.state.engine is not None:
            from .demographics import DemographicPrior
            from .onboarding import GuestRecommender
            from .store import Store

            if app.state.prior is None:
                app.state.prior = DemographicPrior.load(
                    Path(settings.artifact_dir) / "demographics.json"
                ) or DemographicPrior.from_ml1m(settings.ml1m_dir)
            if app.state.store is None:
                app.state.store = Store(settings.db_path)
            app.state.engine.catalog.sync(app.state.store)
            app.state.guest = GuestRecommender(app.state.engine, app.state.prior, settings)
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
        cold_start_slots: int = Query(
            0, ge=0, le=10, description="新片保量曝光位：给零交互电影预留的展示名额，0 表示纯模型排序"
        ),
    ) -> list[Recommendation]:
        eng = _engine(request)
        if eng.user_idx(user_id) is None:
            raise HTTPException(status_code=404, detail=f"user {user_id} 不在训练集中")
        try:
            return [
                Recommendation(**r)
                for r in eng.recommend(
                    user_id, k=k, strategy=strategy, exclude_seen=exclude_seen,
                    cold_start_slots=cold_start_slots,
                )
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
        if eng.user_idx(user_id) is None or eng.catalog.position(movie_id) is None:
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
        if eng.catalog.position(movie_id) is None:
            raise HTTPException(status_code=404, detail=f"movie {movie_id} 不在目录中")
        return [SimilarMovie(**m) for m in eng.similar_movies(movie_id, k=k, strategy=strategy)]

    @app.get("/api/movies/{movie_id}", response_model=Movie, tags=["data"])
    def movie(request: Request, movie_id: int) -> Movie:
        eng = _engine(request)
        position = eng.catalog.position(movie_id)
        if position is None:
            raise HTTPException(status_code=404, detail=f"movie {movie_id} 不存在")
        info = eng.resolve_info(position) or {}
        is_custom = position >= eng.catalog.n_base
        fields = {
            k: v
            for k, v in info.items()
            if k in Movie.model_fields and k not in ("cold_start", "source")
        }
        return Movie(**fields, cold_start=is_custom, source="user" if is_custom else "movielens")

    @app.get("/api/search", response_model=list[Movie], tags=["data"])
    def search(
        request: Request, q: str = Query(..., min_length=1, max_length=60), limit: int = Query(10, ge=1, le=50)
    ) -> list[Movie]:
        eng = _engine(request)
        return [
            Movie(**{kk: vv for kk, vv in m.items() if kk in Movie.model_fields})
            for m in eng.search(q, limit=limit)
        ]

    # ------------------------------------------------------------ 自定义电影
    @app.post("/api/movies", tags=["custom"])
    def create_movie(payload: MovieInput, request: Request) -> dict:
        engine = _engine(request)
        store = _store(request)
        movie_id = store.add_movie(
            payload.title, payload.genres, payload.year, payload.tags, payload.imdb_id
        )
        sync = engine.catalog.sync(store)
        return {
            "movie_id": movie_id,
            "catalog": {"n_base": engine.catalog.n_base, "n_custom": engine.catalog.n_custom},
            "added": sync["added"],
            "cold_start": True,
        }

    @app.get("/api/custom-movies", response_model=list[Movie], tags=["custom"])
    def custom_movies(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[Movie]:
        _engine(request)
        rows = _store(request).list_movies(limit=limit)
        return [
            Movie(**{k: v for k, v in row.items() if k in Movie.model_fields}, cold_start=True)
            for row in rows
        ]

    @app.delete("/api/movies/{movie_id}", tags=["custom"])
    def delete_movie(movie_id: int, request: Request) -> dict:
        engine = _engine(request)
        if not _store(request).delete_movie(movie_id):
            raise HTTPException(status_code=404, detail=f"自定义电影 {movie_id} 不存在")
        sync = engine.catalog.sync(_store(request))
        return {"deleted": movie_id, "n_custom": engine.catalog.n_custom, "removed": sync["removed"]}

    # ------------------------------------------------------------ 访客 / 新用户
    @app.post("/api/visitors", tags=["guest"])
    def create_visitor(payload: VisitorInput, request: Request) -> dict:
        engine = _engine(request)
        store = _store(request)
        visitor_id = store.create_visitor(
            gender=payload.gender,
            age_bucket=payload.age_bucket,
            education=payload.education,
            favorite_genres=payload.favorite_genres,
            name=payload.name,
        )
        for item in payload.ratings:
            store.rate(visitor_id, item.movie_id, item.rating)
        return _visitor_payload(request, engine, visitor_id)

    @app.get("/api/visitors", tags=["guest"])
    def list_visitors(request: Request, limit: int = Query(20, ge=1, le=200)) -> dict:
        _engine(request)
        rows = _store(request).list_visitors(limit=limit)
        return {"total": _store(request).stats()["visitors"], "items": rows}

    @app.get("/api/visitors/{visitor_id}", tags=["guest"])
    def get_visitor(visitor_id: int, request: Request) -> dict:
        engine = _engine(request)
        if _store(request).get_visitor(visitor_id) is None:
            raise HTTPException(status_code=404, detail=f"visitor {visitor_id} 不存在")
        return _visitor_payload(request, engine, visitor_id)

    @app.post("/api/visitors/{visitor_id}/ratings", tags=["guest"])
    def rate_as_visitor(
        visitor_id: int, payload: list[RatingInput], request: Request
    ) -> dict:
        engine = _engine(request)
        store = _store(request)
        if store.get_visitor(visitor_id) is None:
            raise HTTPException(status_code=404, detail=f"visitor {visitor_id} 不存在")
        for item in payload:
            store.rate(visitor_id, item.movie_id, item.rating)
        return _visitor_payload(request, engine, visitor_id)

    @app.delete("/api/visitors/{visitor_id}", tags=["guest"])
    def delete_visitor(visitor_id: int, request: Request) -> dict:
        _engine(request)
        if not _store(request).delete_visitor(visitor_id):
            raise HTTPException(status_code=404, detail=f"visitor {visitor_id} 不存在")
        return {"deleted": visitor_id}

    @app.get("/api/visitors/{visitor_id}/recommendations", response_model=list[Recommendation], tags=["guest"])
    def visitor_recommendations(
        request: Request,
        visitor_id: int,
        k: int = Query(10, ge=1, le=50),
        use_demographics: bool = Query(True, description="关掉就只看片单/类型信号，便于做 A/B 对比"),
        cold_start_slots: int = Query(0, ge=0, le=10, description="新录入电影的保量曝光位"),
    ) -> list[Recommendation]:
        _engine(request)
        _, session = _load_session(request, visitor_id)
        weights = None
        if not use_demographics:
            weights = {key: value for key, value in GUEST_WEIGHTS.items() if key != "demographic"}
            total = sum(weights.values())
            weights = {key: value / total for key, value in weights.items()}
        return [
            Recommendation(**r)
            for r in request.app.state.guest.recommend(
                session, k=k, weights=weights, cold_start_slots=cold_start_slots
            )
        ]

    @app.get("/api/demographics/options", tags=["guest"])
    def demographic_options(request: Request) -> dict:
        from . import demographics as demo

        engine = _engine(request)
        prior = getattr(request.app.state, "prior", None)
        return {
            "genders": demo.GENDERS,
            "age_buckets": [{"code": c, "label": demo.AGE_LABELS[c]} for c in demo.AGE_BUCKETS],
            "educations": [
                {"code": c, "label": demo.EDUCATION_LABELS[c]} for c in demo.EDUCATION_OPTIONS
            ],
            "genres": sorted(engine.genre_pos),
            "prior_available": bool(prior),
            "prior_source": prior.source if prior else None,
            "prior_cells": len(prior.cells) if prior else 0,
            "note": "学历是 ml-1m 职业字段的代理变量，数据集中没有真实的 education 字段",
        }

    @app.get("/api/catalog", tags=["custom"])
    def catalog_state(request: Request) -> dict:
        engine = _engine(request)
        store = getattr(request.app.state, "store", None)
        return {
            "n_base": engine.catalog.n_base,
            "n_custom": engine.catalog.n_custom,
            "searchable": engine.catalog.n_total,
            "store": store.stats() if store else None,
        }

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
