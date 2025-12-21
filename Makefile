.PHONY: help up down restart logs train serve demo materialize test lint clean setup-data parity-test

# Default target
help:
	@echo "Fashion Recommendation MLOps Platform"
	@echo "======================================"
	@echo ""
	@echo "Infrastructure:"
	@echo "  make up              - Start all services (Docker Compose)"
	@echo "  make down            - Stop all services"
	@echo "  make restart         - Restart all services"
	@echo "  make logs            - View service logs"
	@echo ""
	@echo "Data & Features:"
	@echo "  make setup-data      - Download and prepare H&M dataset"
	@echo "  make features        - Generate feature tables"
	@echo "  make materialize     - Materialize features to online store"
	@echo "  make parity-test     - Run offline/online parity test"
	@echo ""
	@echo "Training:"
	@echo "  make train           - Train baseline + ranking models"
	@echo "  make train-baseline  - Train baseline recommender only"
	@echo "  make train-ranker    - Train ranking model only"
	@echo ""
	@echo "Serving:"
	@echo "  make serve           - Start FastAPI recommendation service"
	@echo "  make demo            - Run demo script with sample requests"
	@echo ""
	@echo "Monitoring:"
	@echo "  make drift-check     - Run feature drift detection"
	@echo ""
	@echo "Testing & Quality:"
	@echo "  make test            - Run all tests"
	@echo "  make test-e2e        - Run end-to-end integration tests"
	@echo "  make lint            - Run code linting"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean           - Clean generated files"
	@echo "  make shell           - Open shell in API container"

# ============================================================================
# Infrastructure
# ============================================================================

up:
	docker-compose up -d
	@echo "Waiting for services to be healthy..."
	@timeout 30
	@echo ""
	@echo "Services started! Access:"
	@echo "  - MLflow UI:    http://localhost:5000"
	@echo "  - MinIO UI:     http://localhost:9001"
	@echo "  - API:          http://localhost:8000"
	@echo "  - Prometheus:   http://localhost:9090"
	@echo "  - Grafana:      http://localhost:3000"

down:
	docker-compose down

restart:
	docker-compose restart

logs:
	docker-compose logs -f

logs-api:
	docker-compose logs -f api

logs-mlflow:
	docker-compose logs -f mlflow

# ============================================================================
# Data & Features
# ============================================================================

setup-data:
	@echo "Setting up H&M dataset..."
	python -m src.data.download_dataset
	python -m src.data.prepare_interactions
	@echo "Dataset ready!"

features:
	@echo "Generating features..."
	python -m src.features.build_features
	@echo "Features generated!"

materialize:
	@echo "Materializing features to online store..."
	cd feature_store && feast apply
	cd feature_store && feast materialize-incremental $(shell date -u +"%Y-%m-%dT%H:%M:%S")
	@echo "Features materialized!"

parity-test:
	@echo "Running offline/online parity test..."
	python -m src.features.parity_test
	@echo "Parity test complete!"

# ============================================================================
# Training
# ============================================================================

train: train-baseline train-ranker
	@echo "All models trained!"

train-baseline:
	@echo "Training baseline recommender..."
	python -m src.models.train_baseline
	@echo "Baseline training complete!"

train-ranker:
	@echo "Training ranking model..."
	python -m src.models.train_ranker
	@echo "Ranker training complete!"

# ============================================================================
# Serving
# ============================================================================

serve:
	docker-compose up -d api
	@echo "API service started at http://localhost:8000"
	@echo "API docs at http://localhost:8000/docs"

demo:
	@echo "Running demo..."
	python -m src.demo.run_demo
	@echo "Demo complete!"

# ============================================================================
# Monitoring
# ============================================================================

drift-check:
	@echo "Running drift detection..."
	python -m src.monitoring.drift_detection
	@echo "Drift check complete!"

# ============================================================================
# Testing & Quality
# ============================================================================

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-e2e:
	@echo "Running end-to-end tests..."
	pytest tests/e2e/ -v

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/

# ============================================================================
# Utilities
# ============================================================================

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf htmlcov
	rm -rf .coverage

shell:
	docker-compose exec api /bin/bash

# Install local development dependencies
install-dev:
	pip install -e ".[dev]"

# Create virtual environment
venv:
	python -m venv .venv
	@echo "Virtual environment created. Activate with:"
	@echo "  Windows: .venv\\Scripts\\activate"
	@echo "  Unix:    source .venv/bin/activate"
