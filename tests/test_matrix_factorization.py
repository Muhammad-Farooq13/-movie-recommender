"""Tests for the matrix factorization model, using a small synthetic
dataset so tests run in milliseconds rather than requiring the full
MovieLens training run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.matrix_factorization import MatrixFactorizationModel


@pytest.fixture
def toy_ratings() -> pd.DataFrame:
    """A small synthetic ratings dataset with a clear pattern:
    users 1-3 like movies 1-2, users 4-6 like movies 3-4."""
    rng = np.random.default_rng(0)
    rows = []
    for user in [1, 2, 3]:
        for movie in [1, 2]:
            rows.append({"user_id": user, "movie_id": movie, "rating": rng.integers(4, 6)})
        for movie in [3, 4]:
            rows.append({"user_id": user, "movie_id": movie, "rating": rng.integers(1, 3)})
    for user in [4, 5, 6]:
        for movie in [3, 4]:
            rows.append({"user_id": user, "movie_id": movie, "rating": rng.integers(4, 6)})
        for movie in [1, 2]:
            rows.append({"user_id": user, "movie_id": movie, "rating": rng.integers(1, 3)})
    return pd.DataFrame(rows)


def test_fit_produces_factors_of_correct_shape(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=10, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)
    assert model.user_factors.shape == (6, 5)
    assert model.item_factors.shape == (4, 5)


def test_fit_reduces_training_error(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=20, learning_rate=0.05, regularization=0.02)
    history = model.fit(toy_ratings)
    assert history["train_rmse"][-1] < history["train_rmse"][0]


def test_predict_known_pair_in_reasonable_range(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=30, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)
    pred = model.predict(1, 1)
    assert 1.0 <= pred <= 5.0


def test_predict_unknown_user_falls_back_to_item_stats(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=10, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)
    pred = model.predict(user_id=999, movie_id=1)
    assert 1.0 <= pred <= 5.0


def test_predict_completely_unknown_pair_returns_global_mean(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=10, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)
    pred = model.predict(user_id=999, movie_id=999)
    assert pred == pytest.approx(model.global_mean)


def test_recommend_for_user_excludes_seen_movies(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=20, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)
    seen = {1, 2}
    recs = model.recommend_for_user(1, seen_movie_ids=seen, top_k=5)
    recommended_ids = {movie_id for movie_id, _ in recs}
    assert recommended_ids.isdisjoint(seen)


def test_recommend_for_user_learns_preference_pattern(toy_ratings):
    """User 1 (who likes movies 1-2) should get movie 3 or 4 recommended
    with a lower predicted score than a user who actually likes those movies."""
    model = MatrixFactorizationModel(n_factors=5, n_epochs=50, learning_rate=0.05, regularization=0.02, seed=1)
    model.fit(toy_ratings)

    # user 1 likes {1,2}; predicted rating for unseen movie 3 or 4 should be
    # lower than for a user who actually prefers movies 3/4
    pred_user1_movie3 = model.predict(1, 3)
    pred_user4_movie3 = model.predict(4, 3)
    assert pred_user4_movie3 > pred_user1_movie3


def test_similar_items_excludes_self(toy_ratings):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=20, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)
    similar = model.similar_items(1, top_k=3)
    similar_ids = {movie_id for movie_id, _ in similar}
    assert 1 not in similar_ids


def test_save_and_load_roundtrip(toy_ratings, tmp_path):
    model = MatrixFactorizationModel(n_factors=5, n_epochs=10, learning_rate=0.05, regularization=0.02)
    model.fit(toy_ratings)

    path = tmp_path / "model.npz"
    model.save(path)
    loaded = MatrixFactorizationModel.load(path)

    assert loaded.n_factors == model.n_factors
    assert loaded.global_mean == pytest.approx(model.global_mean)
    assert loaded.predict(1, 1) == pytest.approx(model.predict(1, 1))
