"""API tests using FastAPI's TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import resolve_path

pytestmark = pytest.mark.skipif(
    not resolve_path("models/mf_factors.npz").exists(),
    reason="Trained model not found — run `make train` first.",
)

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_users"] > 0
    assert body["n_movies"] > 0


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "movie-recommender-api"


def test_recommend_known_user():
    response = client.get("/recommend/1?top_k=5")
    assert response.status_code == 200
    body = response.json()
    assert body["is_known_user"] is True
    assert len(body["recommendations"]) == 5
    assert all("title" in r for r in body["recommendations"])


def test_recommend_unknown_user_returns_empty_not_error():
    response = client.get("/recommend/99999999")
    assert response.status_code == 200
    body = response.json()
    assert body["is_known_user"] is False
    assert body["recommendations"] == []


def test_recommend_top_k_bounds_enforced():
    response = client.get("/recommend/1?top_k=1000")
    assert response.status_code == 422


def test_similar_known_movie():
    response = client.get("/similar/1?top_k=5")
    assert response.status_code == 200
    body = response.json()
    assert body["is_known_movie"] is True
    assert len(body["similar_movies"]) == 5


def test_similar_excludes_the_movie_itself():
    response = client.get("/similar/1?top_k=10")
    body = response.json()
    returned_ids = {m["movie_id"] for m in body["similar_movies"]}
    assert 1 not in returned_ids


def test_predict_rating_known_pair():
    response = client.get("/predict?user_id=1&movie_id=318")
    assert response.status_code == 200
    body = response.json()
    assert 1.0 <= body["predicted_rating"] <= 5.0
    assert body["is_known_user"] is True
    assert body["is_known_movie"] is True


def test_predict_rating_unknown_pair_still_returns_valid_range():
    response = client.get("/predict?user_id=99999999&movie_id=88888888")
    assert response.status_code == 200
    body = response.json()
    assert 1.0 <= body["predicted_rating"] <= 5.0
    assert body["is_known_user"] is False
    assert body["is_known_movie"] is False
