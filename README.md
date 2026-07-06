<div align="center">

# 🎬 Movie Recommender — Matrix Factorization from Scratch

**Collaborative filtering over the real MovieLens 1M dataset: a from-scratch SGD matrix factorization model, evaluated on both rating-prediction accuracy and top-N recommendation quality — served via FastAPI.**

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![NumPy](https://img.shields.io/badge/NumPy-SGD_from_scratch-013243?logo=numpy&logoColor=white)](src/matrix_factorization.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688?logo=fastapi&logoColor=white)](api/main.py)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](docker/Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

Every platform with a catalog larger than a user can browse — streaming, e-commerce, music — depends on recommendation to surface what a person is actually likely to want next. This repository implements the technique that won the Netflix Prize — matrix factorization collaborative filtering — **from scratch in numpy**, not through a recommender-systems library, over the real, full MovieLens 1M dataset (1,000,209 ratings). It's evaluated two different ways that matter for two different reasons: rating-prediction accuracy (RMSE/MAE) and top-N recommendation quality (Precision@K/Recall@K), because a model can excel at one while being mediocre at the other.

## Business problem

| | |
|---|---|
| **Who faces it** | Any platform with more catalog items than a user can browse: streaming, e-commerce, music, news |
| **Why it matters** | Recommendation quality directly drives engagement and revenue — Netflix has stated its recommendation system saves over $1B/year in retained subscriptions |
| **Current industry approach** | Matrix factorization / latent-factor models (the Netflix Prize-winning technique), increasingly layered with deep learning, but the factorization core remains foundational |
| **Where this project fits** | A complete, working, from-scratch implementation of that foundational technique, honestly evaluated |

## Architecture

```mermaid
flowchart LR
    A[MovieLens 1M] --> B[Per-user train/test split]
    B --> C[Matrix Factorization\nSGD from scratch]
    C --> D[RMSE/MAE vs baselines]
    C --> E[Precision@K / Recall@K]
    C --> F[FastAPI]
```

Full architecture, the two-kinds-of-evaluation explanation, and an honest engineering trade-off writeup: **[docs/architecture.md](docs/architecture.md)**.

## Project structure

```
movie-recommender/
├── src/                          # ingest, data, matrix_factorization, train, predict, config, logger
├── api/                          # FastAPI service (main.py, pydantic schemas)
├── tests/                        # pytest: data splitting, MF model logic, training metrics, API
├── configs/config.yaml           # Single source of truth for paths & hyperparameters
├── data/                         # Ingested raw CSVs (+ README documenting provenance/license)
├── models/                       # mf_factors.npz (all learned factors + ID mappings)
├── artifacts/                    # metrics.json
├── docker/Dockerfile             # Ingests + trains at build time
├── docker-compose.yml
├── .github/workflows/ci.yml
├── docs/architecture.md          # Mermaid diagrams + evaluation methodology writeup
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Dataset

**Real**, not synthetic or subsampled: the full **MovieLens 1M** — 1,000,209 ratings from 6,040 users on 3,883 movies (GroupLens Research). Research/education license. Full provenance and citation: **[data/README.md](data/README.md)**.

## Results

Matrix factorization (20 latent factors, 15 SGD epochs, ~204 seconds to train), evaluated on the held-out per-user test split (197,656 ratings):

| Model | RMSE | MAE |
|---|---|---|
| **Matrix factorization (this model)** | **0.865** | **0.682** |
| Item-mean baseline | 0.979 | 0.783 |
| Global-mean baseline | 1.116 | 0.933 |

| Ranking metric | Result |
|---|---|
| Precision@10 | 7.3% |
| Recall@10 | 4.5% |

> **Honesty note:** Precision@10 of 7.3% looks low next to a typical classification accuracy, but it means roughly 1 in every 14 top-10 recommendations was a movie the user actually rated highly in their held-out data — against ~3,700 candidate movies, that's a large, real lift over random guessing (~0.27%). See [docs/architecture.md](docs/architecture.md) for why both RMSE and Precision/Recall@K are reported, and why they can disagree. Full report: [artifacts/metrics.json](artifacts/metrics.json).

## Example recommendations (real model output)

Recommending for a real user in the dataset (user 1) surfaced *Shawshank Redemption*, *Pather Panchali*, and *Rear Window* — well-regarded films across different genres, consistent with a user who rates broadly high-quality cinema. Asking for movies similar to *Toy Story* correctly surfaced *Toy Story 2* as the closest match by latent factor similarity, alongside other animated family films (*Aladdin*, *A Bug's Life*) — a genuine, checkable sanity signal that the learned factors capture real content similarity, not noise.

## Installation & usage

```bash
git clone <YOUR_GITHUB_URL>
cd movie-recommender
python -m venv .venv && source .venv/bin/activate
make install    # pip install -r requirements.txt
make train       # ingest -> split -> train (~3-4 minutes on the full 1M ratings) -> evaluate
make test          # pytest with coverage
make api            # runs the API locally at http://localhost:8000
```

Interactive API docs (Swagger UI): **http://localhost:8000/docs**

### Example requests

```bash
curl http://localhost:8000/recommend/1?top_k=5
curl http://localhost:8000/similar/1?top_k=5
curl "http://localhost:8000/predict?user_id=1&movie_id=318"
```

## Deployment (Docker)

```bash
docker compose up --build
```

The image ingests data and trains the model at build time (a few minutes, one-time cost), so `docker run` serves immediately.

> Note: the Dockerfile was validated by syntax/build-plan review in this build environment (no Docker daemon available in the sandbox); the underlying ingest → train → `uvicorn` pipeline was verified end-to-end by running each step directly and hitting all four live API endpoints with curl, including a cold-start (unknown user) case. Please run `docker compose up --build` locally to confirm before deploying.

## Testing & CI

31 tests (per-user split correctness, matrix factorization model logic on a synthetic dataset with a known learnable pattern, baseline/ranking-metric computation, and all API endpoints including cold-start and validation cases) run automatically on every push via **[.github/workflows/ci.yml](.github/workflows/ci.yml)** across Python 3.10 and 3.11, followed by a Docker build job.

```bash
make test
```

## API reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness/readiness probe, reports model size |
| `/recommend/{user_id}` | GET | Top-K personalized recommendations, with title/genre metadata |
| `/similar/{movie_id}` | GET | Top-K most similar movies by latent factor cosine similarity |
| `/predict` | GET | Predicted rating for a single user-movie pair |
| `/docs` | GET | Swagger UI (auto-generated OpenAPI spec) |

Full schemas: [`api/schemas.py`](api/schemas.py).

## Future work

- Reimplement the SGD inner loop in Numba/Cython for a real speedup, enabling more epochs and more latent factors within the same time budget
- Add implicit-feedback handling (watches/clicks, not just explicit star ratings) via a technique like weighted ALS
- Content-based cold-start fallback using genre/title features for users or movies the model has never seen, instead of an empty response
- Hyperparameter search (factors, learning rate, regularization) with the existing precision/recall@K harness as the objective
- A/B testing harness comparing this model's recommendations against the item-popularity baseline on simulated engagement

## License

MIT for this repository's code — see [LICENSE](LICENSE). The dataset is released by GroupLens Research for research/education use; see [data/README.md](data/README.md) for citation.

## Contact

**Muhammad Farooq Shafi**
📧 mfarooqsgafee333@gmail.com
💼 [LinkedIn](https://www.linkedin.com/in/muhammadfarooqshafi/)
📘 [Facebook](https://www.facebook.com/profile.php?id=61575167257313)
🔗 GitHub: https://github.com/Muhammad-Farooq13
