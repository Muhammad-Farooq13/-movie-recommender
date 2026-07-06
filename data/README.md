# Dataset

**Source:** MovieLens 1M — GroupLens Research, University of Minnesota
**Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. "The MovieLens
Datasets: History and Context." ACM Transactions on Interactive Intelligent
Systems 5, 4: Article 19.
**Original page:** https://grouplens.org/datasets/movielens/1m/
**Fetched via:** a GitHub mirror (`src/ingest.py` downloads the three CSVs
at build time), since this sandbox has no direct network path to
`grouplens.org`.
**License:** GroupLens permits use of this dataset for research and
education, with the citation above and no redistribution of the data itself
for commercial purposes. This repository uses it exactly that way — a
portfolio/educational recommender systems project.

## What it contains

- **1,000,209 ratings** (1–5 stars) from **6,040 users** on **3,883 movies**, collected 2000–2003
- **User demographics**: gender, age bracket, occupation, zip code
- **Movie metadata**: title, release year (in title), pipe-separated genres

This is the real, full MovieLens 1M release — not a toy subsample — dense
enough (every user rated at least 20 movies, by MovieLens' own collection
criteria) to support genuine collaborative filtering rather than a
mostly-empty matrix.

## Why this dataset

MovieLens is the standard benchmark dataset for recommender systems
research — using it means results here are directly comparable to a huge
body of published work, and its size (1M+ ratings) is large enough to
actually need an efficient matrix factorization approach rather than a
naive nested loop, which is exactly the engineering trade-off this project
had to make (see `docs/architecture.md`).

## Re-fetching

```bash
python -m src.ingest
```
