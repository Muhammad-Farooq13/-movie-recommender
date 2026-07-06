"""Pydantic response schemas for the movie recommender API."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class MovieResult(BaseModel):
    """A single recommended or similar movie."""

    movie_id: int
    title: str
    genres: str
    score: float = Field(..., description="Predicted rating (recommendations) or cosine similarity (similar movies)")


class RecommendationResponse(BaseModel):
    """Top-K recommendations for a user."""

    user_id: int
    is_known_user: bool = Field(..., description="False if this user was not in the training data (cold-start)")
    recommendations: List[MovieResult]


class SimilarMoviesResponse(BaseModel):
    """Top-K movies similar to a given movie."""

    movie_id: int
    is_known_movie: bool
    similar_movies: List[MovieResult]


class RatingPredictionResponse(BaseModel):
    """Predicted rating for a single user-movie pair."""

    user_id: int
    movie_id: int
    predicted_rating: float
    is_known_user: bool
    is_known_movie: bool


class HealthResponse(BaseModel):
    """Service health check response."""

    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    n_users: int | None = None
    n_movies: int | None = None
