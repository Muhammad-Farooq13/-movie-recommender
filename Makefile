.PHONY: install ingest train test api docker-build docker-run lint clean

install:
	pip install -r requirements.txt

ingest:
	python -m src.ingest

train: ingest
	python -m src.train

test:
	pytest --cov=src --cov=api --cov-report=term-missing

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -f docker/Dockerfile -t movie-recommender:latest .

docker-run:
	docker compose up --build

lint:
	python -m py_compile src/*.py api/*.py tests/*.py

clean:
	rm -rf data/raw/*.csv models/*.npz artifacts/*.json .pytest_cache __pycache__ */__pycache__
