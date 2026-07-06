"""Inference utilities: wraps the trained matrix factorization model with
movie/user metadata for human-readable recommendations.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

import pandas as pd

from src.config import load_config, resolve_path
from src.data import load_movies, load_ratings
from src.logger import get_logger
from src.matrix_factorization import MatrixFactorizationModel

logger = get_logger(__name__)


class MovieRecommender:
    """Wraps the fitted matrix factorization model with movie metadata lookups."""

    def __init__(self, config: Dict[str, Any] | None = None):
        self.config = config or load_config()
        model_cfg = self.config["model"]

        factors_path = resolve_path(model_cfg["factors_path"])
        if not factors_path.exists():
            raise FileNotFoundError(
                f"Model factors not found at {factors_path}. Run `python -m src.train` (or `make train`) first."
            )

        self.model = MatrixFactorizationModel.load(factors_path)
        self.movies_df = load_movies(self.config).set_index("movie_id")

        ratings = load_ratings(self.config)
        self.seen_by_user = ratings.groupby("user_id")["movie_id"].apply(set)

        logger.info("Loaded recommender: %d users, %d items in the trained model", len(self.model.user_id_to_idx), len(self.model.item_id_to_idx))

    def _movie_info(self, movie_id: int, score: float) -> Dict[str, Any]:
        if movie_id in self.movies_df.index:
            row = self.movies_df.loc[movie_id]
            title, genres = row["title"], row["genres"]
        else:
            title, genres = "Unknown", "Unknown"
        return {"movie_id": int(movie_id), "title": title, "genres": genres, "score": round(score, 4)}

    def recommend(self, user_id: int, top_k: int = 10) -> List[Dict[str, Any]]:
        """Recommend top-K unseen movies for a user, with titles/genres attached.

        Falls back to nothing (empty list) for a completely unknown user —
        the API layer is responsible for deciding what a cold-start fallback
        (e.g. popularity-based) should look like.
        """
        seen = self.seen_by_user.get(user_id, set())
        recs = self.model.recommend_for_user(user_id, seen, top_k=top_k)
        return [self._movie_info(movie_id, score) for movie_id, score in recs]

    def similar_movies(self, movie_id: int, top_k: int = 10) -> List[Dict[str, Any]]:
        """Find the top-K most similar movies by latent factor cosine similarity."""
        results = self.model.similar_items(movie_id, top_k=top_k)
        return [self._movie_info(mid, score) for mid, score in results]

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict a single user-movie rating."""
        return round(self.model.predict(user_id, movie_id), 4)

    def is_known_user(self, user_id: int) -> bool:
        return user_id in self.model.user_id_to_idx

    def is_known_movie(self, movie_id: int) -> bool:
        return movie_id in self.model.item_id_to_idx


@lru_cache(maxsize=1)
def get_recommender() -> MovieRecommender:
    """Return a process-wide cached ``MovieRecommender`` instance."""
    return MovieRecommender()
