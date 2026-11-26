# Real-time predictive maintenance platform. Run `make help`.
SHELL := /bin/bash
JAVA_HOME ?= /usr/lib/jvm/java-21-openjdk-amd64

.PHONY: help up down clean logs ps test test-spark lint e2e demo-status contract

help: ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

up: ## build and start the whole platform
	docker compose up -d --build
	@echo; echo "Grafana http://localhost:3000 · API http://localhost:8000/docs · MLflow http://localhost:5000 · Airflow http://localhost:8080 · Spark UI http://localhost:4040"

down: ## stop (keeps data)
	docker compose --profile tools down

clean: ## stop and delete all data volumes
	docker compose --profile tools down -v

logs: ## follow the streaming job and simulator logs
	docker compose logs -f spark simulator

ps: ## container status
	docker compose ps

test: ## unit tests (no Spark)
	uv run pytest -q -m "not spark"

test-spark: ## Spark transformation tests on a local SparkSession (Java 17/21)
	JAVA_HOME=$(JAVA_HOME) uv run --group spark pytest -q -m spark

lint: ## ruff
	uv run ruff check . && uv run ruff format --check .

contract: ## regenerate the telemetry JSON Schema from the pydantic contract
	uv run predmaint contract

e2e: ## end-to-end check against a running stack
	uv run python scripts/e2e_check.py

demo-status: ## what the platform has done so far
	@curl -fsS localhost:8000/summary | python3 -m json.tool
