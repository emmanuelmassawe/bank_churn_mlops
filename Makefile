TARGET=src api tests scripts
.PHONY: help install data train test lint fmt cov up down demo clean promote rollback drift retrain load cost report

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install pinned runtime + dev dependencies
	pip install -r requirements-dev.txt
	pre-commit install || true

data:  ## Generate (or download) the dataset
	python scripts/download_data.py --out $${DATA_PATH:-data/customer-churn-Records.csv}

train:  ## Train + register a model (alias @champion)
	python -m src.cli train

test:  ## Run the test suite
	python -m pytest tests -q

cov:  ## Run tests with a coverage gate
	python -m pytest tests --cov --cov-report=term-missing

lint:  ## Lint and format-check
	ruff check $(TARGET)
	ruff format --check $(TARGET)

fmt:  ## Auto-fix lint + format
	ruff check --fix $(TARGET)
	ruff format $(TARGET)

drift:  ## Run one drift-monitoring cycle
	python -m src.cli monitor

retrain:  ## Run the full cycle: monitor -> retrain -> gate -> rollout
	python -m src.cli cycle

promote:  ## Promote @challenger to @champion
	python -m src.cli promote

rollback:  ## Roll back to @previous_champion
	python -m src.cli rollback

load:  ## Run the load test and write docs/perf numbers
	python scripts/load_test.py --requests 2000

cost:  ## Generate docs/COST.md from pricing.yaml + measured throughput
	python scripts/cost_report.py

up:  ## Start the full local stack (MLflow, Postgres, API, Prefect)
	docker compose up -d --build

down:  ## Stop the local stack
	docker compose down -v

demo:  ## End-to-end demo: drift -> retrain -> gate -> shadow -> canary -> promote
	bash scripts/e2e_demo.sh

clean:  ## Remove generated artefacts (keeps data/)
	rm -rf reports mlruns .pytest_cache .ruff_cache __pycache__ build dist
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
