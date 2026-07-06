"""Matrix factorization collaborative filtering, implemented from scratch.

Predicts rating(u, i) = global_mean + user_bias[u] + item_bias[i] + user_factors[u] . item_factors[i]

Trained with plain stochastic gradient descent — no external recommender
library — so every part of the algorithm (the bias terms, the update rule,
the regularization) is visible and explainable rather than hidden behind a
`.fit()` call. See docs/architecture.md for why bias terms matter (a movie
being popular and a user being generous are both real, separate effects
that shouldn't have to be captured by the latent factors alone).
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.logger import get_logger

logger = get_logger(__name__)


class MatrixFactorizationModel:
    """SGD-trained matrix factorization with user/item bias terms."""

    def __init__(self, n_factors: int, n_epochs: int, learning_rate: float, regularization: float, seed: int = 42):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = learning_rate
        self.reg = regularization
        self.seed = seed

        self.user_id_to_idx: Dict[int, int] = {}
        self.item_id_to_idx: Dict[int, int] = {}
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.user_bias: np.ndarray | None = None
        self.item_bias: np.ndarray | None = None
        self.global_mean: float = 0.0

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> Dict[str, list]:
        """Train via SGD, optionally tracking validation RMSE per epoch.

        Args:
            train_df: DataFrame with user_id, movie_id, rating columns.
            val_df: Optional held-out DataFrame for per-epoch RMSE tracking.

        Returns:
            Dict with "train_rmse" and (if val_df given) "val_rmse" lists,
            one entry per epoch.
        """
        rng = np.random.default_rng(self.seed)

        unique_users = train_df["user_id"].unique()
        unique_items = train_df["movie_id"].unique()
        self.user_id_to_idx = {u: i for i, u in enumerate(unique_users)}
        self.item_id_to_idx = {m: i for i, m in enumerate(unique_items)}

        n_users, n_items = len(unique_users), len(unique_items)
        self.global_mean = float(train_df["rating"].mean())

        self.user_factors = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.item_factors = rng.normal(0, 0.1, size=(n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)

        u_idx = train_df["user_id"].map(self.user_id_to_idx).to_numpy()
        i_idx = train_df["movie_id"].map(self.item_id_to_idx).to_numpy()
        ratings = train_df["rating"].to_numpy(dtype=np.float64)

        history: Dict[str, list] = {"train_rmse": []}
        if val_df is not None:
            history["val_rmse"] = []

        n_samples = len(ratings)
        for epoch in range(self.n_epochs):
            start = time.time()
            perm = rng.permutation(n_samples)
            sq_error_sum = 0.0

            for idx in perm:
                u, i, r = u_idx[idx], i_idx[idx], ratings[idx]

                pred = (
                    self.global_mean + self.user_bias[u] + self.item_bias[i]
                    + self.user_factors[u] @ self.item_factors[i]
                )
                error = r - pred
                sq_error_sum += error ** 2

                # SGD updates
                self.user_bias[u] += self.lr * (error - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (error - self.reg * self.item_bias[i])

                uf = self.user_factors[u].copy()
                self.user_factors[u] += self.lr * (error * self.item_factors[i] - self.reg * self.user_factors[u])
                self.item_factors[i] += self.lr * (error * uf - self.reg * self.item_factors[i])

            train_rmse = float(np.sqrt(sq_error_sum / n_samples))
            history["train_rmse"].append(train_rmse)

            log_msg = f"Epoch {epoch + 1}/{self.n_epochs} — train RMSE: {train_rmse:.4f}"
            if val_df is not None:
                val_rmse = self.evaluate_rmse(val_df)
                history["val_rmse"].append(val_rmse)
                log_msg += f", val RMSE: {val_rmse:.4f}"
            log_msg += f" ({time.time() - start:.1f}s)"
            logger.info(log_msg)

        return history

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict a single rating, falling back gracefully for unseen users/items."""
        u = self.user_id_to_idx.get(user_id)
        i = self.item_id_to_idx.get(movie_id)

        if u is None and i is None:
            return self.global_mean
        if u is None:
            return float(self.global_mean + self.item_bias[i])
        if i is None:
            return float(self.global_mean + self.user_bias[u])

        pred = (
            self.global_mean + self.user_bias[u] + self.item_bias[i]
            + self.user_factors[u] @ self.item_factors[i]
        )
        return float(np.clip(pred, 1.0, 5.0))

    def evaluate_rmse(self, df: pd.DataFrame) -> float:
        """Compute RMSE on a held-out dataframe."""
        preds = np.array([self.predict(u, m) for u, m in zip(df["user_id"], df["movie_id"])])
        actual = df["rating"].to_numpy(dtype=np.float64)
        return float(np.sqrt(np.mean((preds - actual) ** 2)))

    def recommend_for_user(self, user_id: int, seen_movie_ids: set, top_k: int = 10) -> list:
        """Return the top-K predicted-highest unseen movie IDs for a user."""
        u = self.user_id_to_idx.get(user_id)
        if u is None:
            return []

        scores = self.global_mean + self.user_bias[u] + self.item_bias + (self.item_factors @ self.user_factors[u])
        idx_to_item_id = {v: k for k, v in self.item_id_to_idx.items()}

        ranked_idx = np.argsort(-scores)
        recommendations = []
        for idx in ranked_idx:
            item_id = idx_to_item_id[idx]
            if item_id in seen_movie_ids:
                continue
            recommendations.append((item_id, float(np.clip(scores[idx], 1.0, 5.0))))
            if len(recommendations) >= top_k:
                break
        return recommendations

    def similar_items(self, movie_id: int, top_k: int = 10) -> list:
        """Return the top-K most similar movies by cosine similarity of item latent factors."""
        i = self.item_id_to_idx.get(movie_id)
        if i is None:
            return []

        target_vec = self.item_factors[i]
        norms = np.linalg.norm(self.item_factors, axis=1) * np.linalg.norm(target_vec)
        norms[norms == 0] = 1e-10
        similarities = (self.item_factors @ target_vec) / norms

        idx_to_item_id = {v: k for k, v in self.item_id_to_idx.items()}
        ranked_idx = np.argsort(-similarities)

        results = []
        for idx in ranked_idx:
            candidate_id = idx_to_item_id[idx]
            if candidate_id == movie_id:
                continue
            results.append((candidate_id, float(similarities[idx])))
            if len(results) >= top_k:
                break
        return results

    def save(self, path) -> None:
        """Save all model state to a compressed .npz archive."""
        np.savez_compressed(
            path,
            user_factors=self.user_factors,
            item_factors=self.item_factors,
            user_bias=self.user_bias,
            item_bias=self.item_bias,
            global_mean=self.global_mean,
            user_ids=np.array(list(self.user_id_to_idx.keys())),
            user_idxs=np.array(list(self.user_id_to_idx.values())),
            item_ids=np.array(list(self.item_id_to_idx.keys())),
            item_idxs=np.array(list(self.item_id_to_idx.values())),
            n_factors=self.n_factors,
        )

    @classmethod
    def load(cls, path) -> "MatrixFactorizationModel":
        """Load a previously saved model from a .npz archive."""
        data = np.load(path)
        model = cls(n_factors=int(data["n_factors"]), n_epochs=0, learning_rate=0.0, regularization=0.0)
        model.user_factors = data["user_factors"]
        model.item_factors = data["item_factors"]
        model.user_bias = data["user_bias"]
        model.item_bias = data["item_bias"]
        model.global_mean = float(data["global_mean"])
        model.user_id_to_idx = dict(zip(data["user_ids"].tolist(), data["user_idxs"].tolist()))
        model.item_id_to_idx = dict(zip(data["item_ids"].tolist(), data["item_idxs"].tolist()))
        return model
