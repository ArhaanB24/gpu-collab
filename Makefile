.PHONY: help install dev build test lint smoke

help:
	@echo "install | dev | build | test | lint | smoke N=3 [SCENARIO=disconnect|sweep|data|data-relay|data-disconnect|big]"

install:
	cd server && uv sync --frozen
	cd web && npm ci

dev:
	cd server && uv run uvicorn app.main:app --port 8000 --reload & cd web && npm run dev

build:
	cd web && npm run build

test:
	cd server && uv run pytest -q
	cd web && npx vitest run && npx tsx tests/gpu-script.ts

lint:
	cd server && uv run ruff check . && uv run ruff format --check .
	cd web && npx tsc --noEmit

smoke:
	cd web && npx tsx e2e/smoke.ts $(N) $(SCENARIO)
