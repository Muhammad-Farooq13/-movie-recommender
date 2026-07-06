# Architecture

## System overview

```mermaid
flowchart LR
    subgraph Ingest["Ingestion"]
        A[MovieLens 1M\nGitHub mirror] -->|src/ingest.py| B[data/raw/*.csv]
    end

    subgraph Split["Data Prep"]
        B -->|src/data.py| C[Per-user\ntrain/test split]
    end

    subgraph Train["Training"]
        C --> D[Matrix Factorization\nSGD from scratch]
        D --> E[metrics.json\nvs. global-mean +\nitem-mean baselines]
        D --> F[Precision@K / Recall@K\non held-out ratings]
    end

    subgraph Serve["Serving"]
        D --> G[FastAPI /recommend/-id-]
        D --> H[FastAPI /similar/-id-]
        D --> I[FastAPI /predict]
    end

    subgraph CI["CI/CD - GitHub Actions"]
        J[git push] --> K[Install deps]
        K --> L[Ingest + Train\n~3-4 min on full 1M ratings]
        L --> M[pytest + coverage]
        M --> N[Docker build]
    end
```

## Why matrix factorization, and why from scratch

Collaborative filtering has two broad families: neighborhood methods
(find similar users/items directly) and latent factor / matrix
factorization methods (learn compressed representations that explain the
rating patterns). Matrix factorization scales better to MovieLens-1M-sized
data and is the technique that won the Netflix Prize, so it's the more
industry-relevant choice to actually implement.

**Implemented via plain SGD in numpy rather than a library** (`surprise`,
`implicit`, etc.) so every part of the algorithm — the bias terms, the
update rule, the regularization — is visible and explainable rather than
hidden behind a single `.fit()` call. The prediction formula is:

```
predicted_rating(user, item) = global_mean
                              + user_bias[user]
                              + item_bias[item]
                              + user_factors[user] · item_factors[item]
```

The bias terms matter: a movie being broadly popular and a user being a
generous rater are both real, common effects that would otherwise have to
be captured (less efficiently, and less interpretably) by the latent
factors alone.

## An honest engineering trade-off: why not more epochs, or why not GPU-accelerated?

Training on the full ~800K-rating training split takes about **13.6 seconds
per epoch, 204 seconds for 15 epochs**, in a plain Python/numpy SGD loop
with no GPU. Validation RMSE was still improving at epoch 15 (0.9235 →
0.8651), so more epochs would likely help further — this was a deliberate
stopping point to keep the full pipeline (ingest → train → evaluate →
serve) runnable end-to-end in a few minutes rather than chasing the last
0.01 of RMSE. A production version would either run more epochs with a
proper early-stopping criterion on validation RMSE, or reimplement the
inner loop in Cython/Numba/a compiled extension for a real speedup — noted
in Future Work.

## Two different kinds of evaluation, and why both matter

```mermaid
flowchart TB
    A[Trained model] --> B["Rating prediction accuracy\n(RMSE / MAE)"]
    A --> C["Top-N recommendation quality\n(Precision@10 / Recall@10)"]
    B --> D["'How close are predicted stars\nto actual stars?'"]
    C --> E["'Of the top 10 movies we'd actually\nshow this user, how many did\nthey actually like?'"]
```

A model can have excellent RMSE while still recommending poorly-ranked
items, because RMSE weighs every rating equally, while a real recommender
only ever shows a user its top few picks. This project reports **both**:

| Metric | Result | Baseline |
|---|---|---|
| RMSE (rating prediction) | **0.865** | Item-mean: 0.979, Global-mean: 1.116 |
| Precision@10 (ranking quality) | **7.3%** | — (no baseline computed; see caveat below) |
| Recall@10 (ranking quality) | **4.5%** | — |

**Honesty note on Precision/Recall@10:** these numbers look low in
isolation, but this is standard for top-N recommendation evaluation on
MovieLens-scale data with thousands of candidate items — a "hit rate" of
7.3% in the top 10 recommendations (out of ~3,700 candidate movies) is a
real, meaningful lift over the ~0.27% hit rate random guessing would produce
(10 random movies out of 3,700 candidates). Reported published results for
matrix-factorization-based top-N recommendation on MovieLens typically fall
in a comparable single-digit-to-low-double-digit percentage range, not
because the technique is weak, but because "will this specific person
actually watch and like this specific movie in their next 10
recommendations" is an intrinsically hard prediction target.

## Design decisions

| Decision | Rationale |
|---|---|
| Per-user train/test split, not one global random split | A global random split can leave a low-activity user entirely in the test set with nothing in train, making personalized prediction for them impossible. Splitting within each user's own ratings guarantees every user with more than one rating appears in both. |
| Latin-1 encoding for movies.csv | The raw MovieLens files are Latin-1 encoded; reading as UTF-8 raises a `UnicodeDecodeError` partway through the file on titles with accented characters. Caught and fixed during initial development — see `src/data.py`. |
| Cold-start returns an explicit empty list, not a guess | `/recommend/{unknown_user_id}` returns `is_known_user: false` and an empty recommendation list rather than silently falling back to something that looks personalized but isn't — the API is honest about what it doesn't know. |
| Model saved as a single `.npz` archive | All factors, biases, and ID mappings round-trip through one file with no separate preprocessor object to keep in sync, unlike the sklearn-`ColumnTransformer`-based projects in this series. |

## Data flow

1. `src/ingest.py` downloads the real MovieLens 1M ratings, movies, and users CSVs.
2. `src/data.py` loads them and performs a per-user train/test split.
3. `src/matrix_factorization.py` implements the SGD-trained matrix factorization model.
4. `src/train.py` trains the model, computes baselines, and evaluates both RMSE/MAE and Precision@K/Recall@K.
5. `src/predict.py` wraps the trained model with movie-title/genre lookups for human-readable output.
6. `api/main.py` serves `/recommend`, `/similar`, and `/predict`.
