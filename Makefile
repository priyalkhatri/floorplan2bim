# Convenience wrappers. Everything here also works as a plain command.
SHELL := /bin/bash
CV    := services/cv
WEB   := apps/web
PY    := PYTHONPATH=$(CV)/src python3

.PHONY: help install dev-cv dev-web test lint eval dataset convert docker clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install the CV service (editable) and the web app
	cd $(CV) && pip install -e ".[all]"
	cd $(WEB) && npm install

dev-cv: ## Run the CV/IFC API on :8000 with reload
	cd $(CV) && $(PY) -m plan2ifc serve --reload

dev-web: ## Run the Next.js app on :3000
	cd $(WEB) && npm run dev

test: ## Unit + integration tests
	cd $(CV) && python3 -m pytest -q

lint: ## Ruff + tsc
	cd $(CV) && ruff check src tests
	cd $(WEB) && npm run typecheck

dataset: ## Generate the synthetic scored dataset
	$(PY) -m plan2ifc eval build-dataset $(CV)/datasets/synthetic

eval: ## Score the dataset against the committed baseline
	$(PY) -m plan2ifc eval run $(CV)/datasets/synthetic \
	  -o $(CV)/eval_out -j 4 --baseline $(CV)/eval/baseline.json

ifc-check: ## Byte-compare written IFC files against the recorded fingerprints
	$(PY) -m plan2ifc.eval.ifc_fingerprint check $(CV)/eval_out/*/*.ifc

ifc-record: ## Re-record IFC fingerprints after an intentional file-level change
	$(PY) -m plan2ifc.eval.ifc_fingerprint record $(CV)/eval_out/*/*.ifc

eval-update: ## Re-record the baseline after an intentional improvement
	$(PY) -m plan2ifc eval run $(CV)/datasets/synthetic \
	  -o $(CV)/eval_out -j 4 --baseline $(CV)/eval/baseline.json --update-baseline

convert: ## make convert PLAN=path/to/plan.jpg
	$(PY) -m plan2ifc convert $(PLAN) -o out

docker: ## Build and run everything
	docker compose up --build

clean:
	rm -rf $(CV)/eval_out $(CV)/out out $(CV)/.pytest_cache $(CV)/data
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
