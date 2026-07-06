"""FastAPI service exposing the movie recommender.

Run locally:
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    HealthResponse,
    MovieResult,
    RatingPredictionResponse,
    RecommendationResponse,
    SimilarMoviesResponse,
)
from src.logger import get_logger
from src.predict import MovieRecommender, get_recommender

logger = get_logger(__name__)

_load_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Warm the recommender cache at startup."""
    global _load_error
    try:
        get_recommender()
    except FileNotFoundError as exc:
        _load_error = str(exc)
        logger.warning("Recommender not available at startup: %s", exc)
    yield


app = FastAPI(
    title="Movie Recommender API",
    description="Matrix factorization collaborative filtering over the real MovieLens 1M dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness/readiness probe endpoint."""
    try:
        rec = get_recommender()
        return HealthResponse(
            status="ok", model_loaded=True,
            n_users=len(rec.model.user_id_to_idx), n_movies=len(rec.model.item_id_to_idx),
        )
    except FileNotFoundError:
        return HealthResponse(status="degraded", model_loaded=False)


@app.get("/recommend/{user_id}", response_model=RecommendationResponse, tags=["recommendations"])
def recommend(user_id: int, top_k: int = Query(10, ge=1, le=50)) -> RecommendationResponse:
    """Get top-K personalized movie recommendations for a user."""
    try:
        rec: MovieRecommender = get_recommender()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    is_known = rec.is_known_user(user_id)
    recommendations = rec.recommend(user_id, top_k=top_k) if is_known else []

    return RecommendationResponse(
        user_id=user_id,
        is_known_user=is_known,
        recommendations=[MovieResult(**r) for r in recommendations],
    )


@app.get("/similar/{movie_id}", response_model=SimilarMoviesResponse, tags=["recommendations"])
def similar_movies(movie_id: int, top_k: int = Query(10, ge=1, le=50)) -> SimilarMoviesResponse:
    """Get top-K movies most similar to a given movie (latent factor cosine similarity)."""
    try:
        rec: MovieRecommender = get_recommender()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    is_known = rec.is_known_movie(movie_id)
    results = rec.similar_movies(movie_id, top_k=top_k) if is_known else []

    return SimilarMoviesResponse(
        movie_id=movie_id,
        is_known_movie=is_known,
        similar_movies=[MovieResult(**r) for r in results],
    )


@app.get("/predict", response_model=RatingPredictionResponse, tags=["recommendations"])
def predict_rating(user_id: int, movie_id: int) -> RatingPredictionResponse:
    """Predict a single user's rating for a single movie."""
    try:
        rec: MovieRecommender = get_recommender()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return RatingPredictionResponse(
        user_id=user_id,
        movie_id=movie_id,
        predicted_rating=rec.predict_rating(user_id, movie_id),
        is_known_user=rec.is_known_user(user_id),
        is_known_movie=rec.is_known_movie(movie_id),
    )


@app.get("/", tags=["ops"])
def root() -> dict:
    """Basic service info."""
    return {"service": "movie-recommender-api", "status": "running", "docs": "/docs"}
