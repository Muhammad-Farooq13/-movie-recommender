"""Data loading and per-user leave-out train/test splitting.

The raw files use tab separators with an unnamed leading index column (an
artifact of the source mirror having been exported from pandas). Splitting
is done **per user** rather than as one global random split — otherwise a
user with only 3 ratings could end up entirely in the test set with nothing
in train, which would make it impossible to even attempt a personalized
prediction for them.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.logger import get_logger

logger = get_logger(__name__)


def load_ratings(config: Dict[str, Any]) -> pd.DataFrame:
    """Load the raw ratings file."""
    path = resolve_path(config["source"]["raw_dir"]) / config["source"]["files"]["ratings"]
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}. Run `make ingest` first.")
    df = pd.read_csv(path, sep="\t", index_col=0)
    return df[["user_id", "movie_id", "rating", "timestamp"]]


def load_movies(config: Dict[str, Any]) -> pd.DataFrame:
    """Load the raw movies metadata file.

    Note: the original MovieLens files are Latin-1 encoded (some titles
    contain accented characters, e.g. foreign-language film titles) —
    reading as UTF-8 raises a UnicodeDecodeError partway through the file.
    """
    path = resolve_path(config["source"]["raw_dir"]) / config["source"]["files"]["movies"]
    if not path.exists():
        raise FileNotFoundError(f"Missing movies file: {path}. Run `make ingest` first.")
    df = pd.read_csv(path, sep="\t", index_col=0, encoding="latin-1")
    return df[["movie_id", "title", "genres"]]


def load_users(config: Dict[str, Any]) -> pd.DataFrame:
    """Load the raw user demographics file."""
    path = resolve_path(config["source"]["raw_dir"]) / config["source"]["files"]["users"]
    if not path.exists():
        raise FileNotFoundError(f"Missing users file: {path}. Run `make ingest` first.")
    df = pd.read_csv(path, sep="\t", index_col=0)
    return df


def train_test_split_per_user(
    ratings: pd.DataFrame, test_size: float, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train/test, holding out a fraction of each user's ratings.

    Args:
        ratings: Full ratings dataframe with a "user_id" column.
        test_size: Fraction of each user's ratings to hold out for testing.
        seed: Random seed for reproducibility.

    Returns:
        (train_df, test_df) — every user with enough ratings appears in both.
    """
    rng = np.random.default_rng(seed)
    test_indices = []

    for _, group in ratings.groupby("user_id"):
        n_test = max(1, int(len(group) * test_size)) if len(group) > 1 else 0
        if n_test == 0:
            continue
        chosen = rng.choice(group.index.values, size=n_test, replace=False)
        test_indices.extend(chosen)

    test_mask = ratings.index.isin(test_indices)
    test_df = ratings[test_mask].reset_index(drop=True)
    train_df = ratings[~test_mask].reset_index(drop=True)

    logger.info(
        "Per-user split: %d train ratings, %d test ratings (%d users covered in both)",
        len(train_df), len(test_df), ratings["user_id"].nunique(),
    )
    return train_df, test_df


def main() -> None:
    config = load_config()
    ratings = load_ratings(config)
    movies = load_movies(config)
    users = load_users(config)

    logger.info("Ratings: %d rows, %d users, %d movies", len(ratings), ratings["user_id"].nunique(), ratings["movie_id"].nunique())
    logger.info("Movies metadata: %d rows", len(movies))
    logger.info("Users metadata: %d rows", len(users))

    split_cfg = config["split"]
    train_df, test_df = train_test_split_per_user(ratings, split_cfg["test_size_per_user"], split_cfg["random_seed"])
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")


if __name__ == "__main__":
    main()
