"""Tests for the training pipeline's baseline computation and ranking metrics,
using a small synthetic dataset for speed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.matrix_factorization import MatrixFactorizationModel
from src.train import compute_baselines, precision_recall_at_k


@pytest.fixture
def toy_train_test():
    rng = np.random.default_rng(0)
    rows = []
    for user in range(1, 11):
        for movie in range(1, 6):
            rows.append({"user_id": user, "movie_id": movie, "rating": rng.integers(1, 6)})
    df = pd.DataFrame(rows)
    train_df = df.iloc[: int(len(df) * 0.8)].reset_index(drop=True)
    test_df = df.iloc[int(len(df) * 0.8):].reset_index(drop=True)
    return train_df, test_df


def test_compute_baselines_returns_both_baselines(toy_train_test):
    train_df, test_df = toy_train_test
    baselines = compute_baselines(train_df, test_df)
    assert "global_mean" in baselines
    assert "item_mean" in baselines
    for name, metrics in baselines.items():
        assert metrics["rmse"] >= 0
        assert metrics["mae"] >= 0


def test_compute_baselines_handles_unseen_items(toy_train_test):
    """An item in test but not in train should fall back to global mean, not crash."""
    train_df, test_df = toy_train_test
    test_df = pd.concat([test_df, pd.DataFrame([{"user_id": 1, "movie_id": 999, "rating": 3}])], ignore_index=True)
    baselines = compute_baselines(train_df, test_df)
    assert baselines["item_mean"]["rmse"] >= 0  # doesn't raise


def test_precision_recall_at_k_returns_valid_range(toy_train_test):
    train_df, test_df = toy_train_test
    model = MatrixFactorizationModel(n_factors=3, n_epochs=10, learning_rate=0.05, regularization=0.02)
    model.fit(train_df)

    metrics = precision_recall_at_k(
        model, train_df, test_df, k=3, relevance_threshold=4, n_eval_users=100, seed=42
    )
    assert 0.0 <= metrics["precision_at_k"] <= 1.0
    assert 0.0 <= metrics["recall_at_k"] <= 1.0


def test_precision_recall_at_k_no_relevant_items_returns_zero():
    """If no test ratings meet the relevance threshold, metrics should be 0, not crash."""
    train_df = pd.DataFrame([{"user_id": 1, "movie_id": 1, "rating": 5}])
    test_df = pd.DataFrame([{"user_id": 1, "movie_id": 2, "rating": 1}])  # below threshold

    model = MatrixFactorizationModel(n_factors=2, n_epochs=5, learning_rate=0.05, regularization=0.02)
    model.fit(train_df)

    metrics = precision_recall_at_k(
        model, train_df, test_df, k=5, relevance_threshold=4, n_eval_users=10, seed=42
    )
    assert metrics["precision_at_k"] == 0.0
    assert metrics["recall_at_k"] == 0.0
