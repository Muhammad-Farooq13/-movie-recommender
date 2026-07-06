"""Tests for data loading and per-user train/test splitting."""

from __future__ import annotations

import pytest

from src.config import load_config, resolve_path
from src.data import load_movies, load_ratings, load_users, train_test_split_per_user

pytestmark = pytest.mark.skipif(
    not resolve_path("data/raw/ratings.csv").exists(),
    reason="Raw data not found — run `make ingest` first.",
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def ratings(config):
    return load_ratings(config)


def test_load_ratings_row_count(ratings):
    assert len(ratings) == 1000209


def test_load_ratings_rating_range(ratings):
    assert ratings["rating"].between(1, 5).all()


def test_load_movies_row_count(config):
    movies = load_movies(config)
    assert len(movies) == 3883


def test_load_movies_no_null_titles(config):
    movies = load_movies(config)
    assert movies["title"].isnull().sum() == 0


def test_load_users_row_count(config):
    users = load_users(config)
    assert len(users) == 6040


def test_train_test_split_every_user_covered(ratings):
    train_df, test_df = train_test_split_per_user(ratings, test_size=0.2, seed=42)
    train_users = set(train_df["user_id"].unique())
    test_users = set(test_df["user_id"].unique())
    # every user with more than 1 rating should appear in both splits
    assert test_users <= train_users


def test_train_test_split_no_overlap(ratings):
    """The same (user, movie, timestamp) rating should never appear in both splits."""
    train_df, test_df = train_test_split_per_user(ratings, test_size=0.2, seed=42)
    train_keys = set(zip(train_df["user_id"], train_df["movie_id"], train_df["timestamp"]))
    test_keys = set(zip(test_df["user_id"], test_df["movie_id"], test_df["timestamp"]))
    assert len(train_keys & test_keys) == 0


def test_train_test_split_reproducible(ratings):
    train1, test1 = train_test_split_per_user(ratings, test_size=0.2, seed=42)
    train2, test2 = train_test_split_per_user(ratings, test_size=0.2, seed=42)
    assert len(train1) == len(train2)
    assert len(test1) == len(test2)


def test_train_test_split_approximate_ratio(ratings):
    train_df, test_df = train_test_split_per_user(ratings, test_size=0.2, seed=42)
    total = len(train_df) + len(test_df)
    test_fraction = len(test_df) / total
    assert 0.15 < test_fraction < 0.25
