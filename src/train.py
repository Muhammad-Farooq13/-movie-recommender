"""Training pipeline: fit matrix factorization, compare against baselines,
and evaluate both rating-prediction accuracy (RMSE/MAE) and recommendation
quality (Precision@K / Recall@K).

Run directly:
    python -m src.train
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data import load_ratings, train_test_split_per_user
from src.logger import get_logger
from src.matrix_factorization import MatrixFactorizationModel

logger = get_logger(__name__)


def compute_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute global-mean and item-mean baseline RMSE/MAE for honest comparison.

    Args:
        train_df: Training ratings.
        test_df: Held-out test ratings.

    Returns:
        Dict of baseline name -> {"rmse": ..., "mae": ...}.
    """
    global_mean = train_df["rating"].mean()
    item_means = train_df.groupby("movie_id")["rating"].mean()

    global_pred = np.full(len(test_df), global_mean)
    item_pred = test_df["movie_id"].map(item_means).fillna(global_mean).to_numpy()

    actual = test_df["rating"].to_numpy(dtype=np.float64)

    def rmse_mae(pred, actual):
        return {
            "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))),
            "mae": float(np.mean(np.abs(pred - actual))),
        }

    return {
        "global_mean": rmse_mae(global_pred, actual),
        "item_mean": rmse_mae(item_pred, actual),
    }


def precision_recall_at_k(
    model: MatrixFactorizationModel,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int,
    relevance_threshold: int,
    n_eval_users: int,
    seed: int,
) -> Dict[str, float]:
    """Compute Precision@K and Recall@K on a sample of users.

    A recommendation is scored against the user's held-out test ratings:
    a "hit" is a top-K recommended movie that the user actually rated
    ``>= relevance_threshold`` in the test set.

    Args:
        model: A fitted MatrixFactorizationModel.
        train_df: Training ratings (used to exclude already-seen movies).
        test_df: Held-out test ratings (ground truth for relevance).
        k: Number of recommendations to evaluate per user.
        relevance_threshold: Minimum test-set rating to count as "relevant".
        n_eval_users: Number of users to sample for this (relatively slow) evaluation.
        seed: Random seed for user sampling.

    Returns:
        Dict with mean "precision_at_k" and "recall_at_k" across sampled users.
    """
    rng = np.random.default_rng(seed)

    relevant_by_user = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
    )
    eval_users = relevant_by_user[relevant_by_user.apply(len) > 0].index.to_numpy()

    if len(eval_users) > n_eval_users:
        eval_users = rng.choice(eval_users, size=n_eval_users, replace=False)

    seen_by_user = train_df.groupby("user_id")["movie_id"].apply(set)

    precisions, recalls = [], []
    for user_id in eval_users:
        seen = seen_by_user.get(user_id, set())
        relevant = relevant_by_user.get(user_id, set())
        if not relevant:
            continue

        recs = model.recommend_for_user(user_id, seen, top_k=k)
        recommended_ids = {item_id for item_id, _ in recs}

        n_hits = len(recommended_ids & relevant)
        precisions.append(n_hits / k)
        recalls.append(n_hits / len(relevant))

    return {
        "precision_at_k": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "n_users_evaluated": len(precisions),
        "k": k,
    }


def train_and_evaluate(config: Dict[str, Any]) -> Dict[str, Any]:
    """Train the matrix factorization model end-to-end and return all metrics."""
    ratings = load_ratings(config)
    split_cfg = config["split"]
    train_df, test_df = train_test_split_per_user(ratings, split_cfg["test_size_per_user"], split_cfg["random_seed"])

    model_cfg = config["model"]
    model = MatrixFactorizationModel(
        n_factors=model_cfg["n_factors"],
        n_epochs=model_cfg["n_epochs"],
        learning_rate=model_cfg["learning_rate"],
        regularization=model_cfg["regularization"],
        seed=model_cfg["random_seed"],
    )

    logger.info("Training matrix factorization on %d ratings...", len(train_df))
    start = time.time()
    history = model.fit(train_df, val_df=test_df)
    train_seconds = time.time() - start
    logger.info("Training complete in %.1fs", train_seconds)

    baselines = compute_baselines(train_df, test_df)

    mf_rmse = model.evaluate_rmse(test_df)
    mf_preds = np.array([model.predict(u, m) for u, m in zip(test_df["user_id"], test_df["movie_id"])])
    mf_mae = float(np.mean(np.abs(mf_preds - test_df["rating"].to_numpy(dtype=np.float64))))

    eval_cfg = config["evaluation"]
    ranking_metrics = precision_recall_at_k(
        model, train_df, test_df,
        k=eval_cfg["top_k"],
        relevance_threshold=split_cfg["relevance_threshold"],
        n_eval_users=eval_cfg["n_eval_users"],
        seed=split_cfg["random_seed"],
    )

    metrics = {
        "matrix_factorization": {"rmse": mf_rmse, "mae": mf_mae},
        "baselines": baselines,
        "ranking": ranking_metrics,
        "training": {
            "n_train_ratings": int(len(train_df)),
            "n_test_ratings": int(len(test_df)),
            "n_factors": model_cfg["n_factors"],
            "n_epochs": model_cfg["n_epochs"],
            "train_seconds": round(train_seconds, 1),
            "train_rmse_by_epoch": history["train_rmse"],
            "val_rmse_by_epoch": history.get("val_rmse", []),
        },
    }

    logger.info(
        "Test RMSE — MF: %.4f | item-mean baseline: %.4f | global-mean baseline: %.4f",
        mf_rmse, baselines["item_mean"]["rmse"], baselines["global_mean"]["rmse"],
    )
    logger.info(
        "Precision@%d: %.4f | Recall@%d: %.4f (n=%d users)",
        eval_cfg["top_k"], ranking_metrics["precision_at_k"],
        eval_cfg["top_k"], ranking_metrics["recall_at_k"], ranking_metrics["n_users_evaluated"],
    )

    factors_path = resolve_path(model_cfg["factors_path"])
    factors_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(factors_path)
    logger.info("Saved model factors to %s", factors_path)

    metrics_path = resolve_path(model_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", metrics_path)

    return metrics


def main() -> None:
    config = load_config()
    train_and_evaluate(config)


if __name__ == "__main__":
    main()
