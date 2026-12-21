.PHONY: setup lint format typecheck test audit check data results model serve docker clean

UV ?= uv
DATA_DIR ?= data/raw
# One OpenMP thread keeps scikit-learn's gradient boosting fast on small shared VMs.
export OMP_NUM_THREADS ?= 1

setup:            ## install the locked environment (runtime + dev tools)
	$(UV) sync --frozen

lint:             ## ruff lint + format check
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

format:
	$(UV) run ruff format src tests scripts
	$(UV) run ruff check --fix src tests scripts

typecheck:        ## mypy --strict (configured in pyproject.toml)
	$(UV) run mypy

test:             ## unit + integration tests with coverage (synthetic data, no download)
	$(UV) run pytest --cov=vns --cov-report=term-missing --cov-report=xml

audit:            ## known-vulnerability scan of the locked dependencies
	$(UV) export --frozen --no-hashes --no-emit-project -o .audit-requirements.txt
	$(UV) run pip-audit --strict -r .audit-requirements.txt
	rm -f .audit-requirements.txt

check: lint typecheck test

data:             ## download NASA C-MAPSS and verify SHA-256 checksums
	$(UV) run vns download --data-dir $(DATA_DIR)

results: data     ## reproduce results/results.json and results/RESULTS.md (~30 min on 4 CPU cores)
	$(UV) run vns evaluate --data-dir $(DATA_DIR) --out results

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml dist

model: data       ## train the FD001 model served by the API (artifacts/model.joblib)
	$(UV) run vns train-model --data-dir $(DATA_DIR) --subset FD001 --out artifacts/model.joblib

serve:            ## run the inference API on http://127.0.0.1:8000 (docs at /docs)
	$(UV) run vns serve --model artifacts/model.joblib

docker:           ## build the inference image
	docker build -t vns-rul .
