.PHONY: lint test format check data chunk up down

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

test:
	uv run pytest

format:
	uv run ruff check src tests --fix
	uv run ruff format src tests

check: lint test

data:
	@echo "TODO: Implement data generation in P1.3"

chunk:
	@echo "TODO: Implement chunking in P1.4"

up:
	@echo "TODO: Start Docker services"

down:
	@echo "TODO: Stop Docker services"