# VNS: Vehicle Nervous System — remaining-useful-life prediction

[![CI](https://github.com/KanavjeetS/VNS---Vehicle-Nervous-System/actions/workflows/ci.yml/badge.svg)](https://github.com/KanavjeetS/VNS---Vehicle-Nervous-System/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Watch one virtual car

[Start the live local demo](docs/car-twin.md#run-locally): a simulated passenger car streams
one set of readings per second over HTTP into a vehicle-scoped SQLite history. Its dashboard
shows speed, coolant, voltage, engine load, stale frames and the rules behind each flag.
No physical vehicle is connected. The car twin does **not** use the NASA turbofan model.
[Actual browser captures and independent stream checks](docs/evidence/car-dashboard/README.md).
An opt-in, separate [virtual coolant forecast](docs/evidence/car-forecast/README.md)
issues only a 5-second learned point estimate and broad synthetic interval; 15/30-second
forecasts abstain after the independently sealed comparison failed to establish their benefit.

## Separate turbofan research benchmark

**Problem.** Engines and other vehicle components degrade gradually and then fail. Predictive
maintenance tries to estimate the **remaining useful life (RUL)**, the number of operating
cycles left before failure, from sensor readings, so that parts are serviced before they break
but not long before.

This repository is a reproducible RUL pipeline on **NASA C-MAPSS**, the standard public
turbofan run-to-failure benchmark. It downloads the data with checksum verification, labels it,
normalises for flight conditions, trains three models and scores each on the four official test
sets with RMSE and the PHM08 (NASA) scoring function.

**Historical v1 result (from [`results/RESULTS.md`](results/RESULTS.md)):** on FD001's 100 official
test engines, gradient boosting on 30-cycle window statistics predicts RUL with an **RMSE of 13.5
cycles**. The 1D-CNN reaches 17.1 ± 0.4 over 5 seeds.

## Results

**Scope:** this is a simulated turbofan research benchmark, not evidence of safe maintenance
decisions for real cars or aircraft. Neither the official test nor repeated seeds constitute
an independent fleet validation. The table below is the checked-in *historical* result.
Its CNN stopped on disjoint validation engines, but their rows contributed to preprocessing.
The current `engine-isolated-v2` protocol fixes this by learning CNN condition clusters and
sensor scales exclusively on fit-engine IDs, using the frozen transform on validation and
official test data. Fixed-parameter ridge and GBM still use all training data, as before.
Each new report lists exact CNN fit/validation IDs and the three input SHA-256 digests.
Do not relabel historical numbers as v2. These are comparisons of complete pipelines:
the fixed-parameter baselines use 100% of training engines, while the CNN uses the fit
engines for weight updates and the rest for early stopping. This is not a controlled
comparison of model architectures under an identical training budget.

One prediction per test engine (the window ending at its last observed cycle), scored against
the official uncapped `RUL_FD00x.txt` ground truth. Lower is better for both metrics. The NASA
score is a sum over engines, so compare it only within a row.

| Subset | Conditions / fault modes | Test engines | Ridge (last cycle) RMSE | GBM (window stats) RMSE | 1D-CNN RMSE (5 seeds) | GBM NASA score | 1D-CNN NASA score |
|---|---|---:|---:|---:|---:|---:|---:|
| FD001 | 1 / 1 | 100 | 21.62 | **13.51** | 17.05 ± 0.44 | **256** | 480 ± 54 |
| FD002 | 6 / 1 | 259 | 32.77 | **26.68** | 28.99 ± 0.45 | **8,364** | 13,908 ± 2,074 |
| FD003 | 1 / 2 | 100 | 22.35 | **14.19** | 17.11 ± 0.86 | **311** | 801 ± 428 |
| FD004 | 6 / 2 | 248 | 36.35 | **27.21** | 28.81 ± 0.92 | **5,208** | 6,762 ± 1,189 |

Exact settings, library versions, per-seed runs and fit times are in
[`results/results.json`](results/results.json). The full run took 19.5 minutes on a 4-core CPU.

What the numbers say:

- A linear model on the latest cycle alone is a weak baseline (RMSE 21.6 to 36.3).
- Summarising the last 30 cycles (level, spread and trend of each sensor) and fitting gradient
  boosting is the strongest model here on every subset.
- The 1D-CNN, an architecture from the literature trained without per-subset tuning, beats the
  linear baseline but not the boosted trees. Its validation RMSE on held-out training engines
  (13 to 19) is noticeably better than its test RMSE, because validation scores every window
  of an engine, while the test protocol scores only the last one.
- FD002 and FD004 (six flight conditions) remain much harder, even with per-condition
  normalisation.

## Pipeline

```mermaid
flowchart LR
    A["NASA CMAPSSData.zip"] -->|"vns download<br/>SHA-256 check"| B["data/raw/*.txt"]
    B --> C["load + validate<br/>26 columns, consecutive cycles"]
    C --> D["RUL labels<br/>capped at 125"]
    D --> E["z-score per operating condition<br/>(k-means, k=6, FD002/FD004)"]
    E --> F["30-cycle windows<br/>14 informative sensors"]
    F --> G1["Ridge<br/>last cycle"]
    F --> G2["Gradient boosting<br/>window statistics"]
    F --> G3["1D-CNN (JAX)<br/>5 seeds, early stopping<br/>on held-out engines"]
    G1 --> H["RMSE + NASA score<br/>official test sets"]
    G2 --> H
    G3 --> H
    H --> I["results/results.json<br/>results/RESULTS.md"]
```

| Module | Responsibility |
|---|---|
| `vns.download` | Fetch the archive (https only, size-capped), extract only the 12 expected files by base name, verify SHA-256 before anything lands in `data/raw/` |
| `vns.data` | Parse and validate the text files (column count, numeric values, cycles +1 per step, RUL count matches test engines) |
| `vns.preprocess` | Capped RUL labels; `ConditionNormalizer` (k-means on the three settings, per-condition mean/std fitted on training data only) |
| `vns.windowing` | All full training windows per engine (the failure window included); one left-padded last window per test engine |
| `vns.features` | Last / mean / std / min / max / least-squares slope per sensor and window |
| `vns.models` | `LastCycleRidge`, `WindowStatsGbm`, `CnnRegressor` (JAX + optax) |
| `vns.metrics` | RMSE and the asymmetric PHM08 score |
| `vns.experiment`, `vns.cli` | Run everything, write `results.json` and `RESULTS.md` |
| `vns.inference`, `vns.api` | Saveable predictor with a SHA-256 sidecar; FastAPI service with strict input validation |

## Quickstart

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). Everything runs on CPU.

```bash
git clone https://github.com/KanavjeetS/VNS---Vehicle-Nervous-System.git
cd VNS---Vehicle-Nervous-System
uv sync --frozen          # or: make setup
make check                # ruff, mypy --strict, pytest (synthetic data, no download)

make data                 # download C-MAPSS into data/raw/ and verify checksums
make results              # retrain everything and rewrite results/ (~20-30 min)
```

Smaller runs:

```bash
uv run vns evaluate --subsets FD001 --seeds 0      # one subset, one CNN seed (~1 min)
uv run vns verify                                  # re-check data/raw/ against the checksums
uv run vns report                                  # re-render RESULTS.md from results.json
```

If the NASA URL is unreachable or moves, download `CMAPSSData.zip` yourself from the
[data.nasa.gov dataset page](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
and run `uv run vns download --archive path/to/CMAPSSData.zip`. The same checksums are enforced.

On machines with few cores shared with other work, keep `OMP_NUM_THREADS=1` (the Makefile sets
it): with four OpenMP threads, scikit-learn's gradient boosting was about 100 times slower on the
4-core VM used for the results.

## Serving predictions

A small FastAPI service exposes the FD001 gradient-boosting model for research. Send recent
simulated engine cycles to retrieve an RUL estimate. Serving and artifact training do not load JAX.

```bash
make model                # train on FD001 -> artifacts/model.joblib (+ .sha256, .json card)
make serve                # http://127.0.0.1:8000, interactive docs at /docs

uv run python scripts/request_from_test_set.py --unit 3 \
  | curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d @-
# {"rul_cycles":39.43,"rul_cap":125,"cycles_received":126,"cycles_used":30,"padded":false,...}
```

Or with Docker (the model is mounted, not baked into the image):

```bash
docker build -t vns-rul .
docker run -p 8000:8000 -v "$PWD/artifacts:/models:ro" vns-rul
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness plus the loaded model's card (subset, window, RUL cap, training engines) |
| `GET /ready` | Returns 503 without a validated model; otherwise returns its artifact digest and training card. |
| `GET /metrics` | Process-local counters for requests, rejected inputs, padding and out-of-range readings; reset on restart. |
| `POST /predict` | Body `{"cycles": [{"setting_1": ..., "setting_2": ..., "setting_3": ..., "s1": ..., "s21": ...}, ...]}`, oldest cycle first. Returns predicted RUL after the last cycle. |

Input handling: 1 to 1,000 cycles per request, exactly the 24 named fields per cycle, finite
numbers only (malformed input gets HTTP 422), request bodies over 1 MB get HTTP 413.
Histories shorter than 30 cycles are left-padded, and the response says so (`"padded": true`).
The service refuses to start if the model's SHA-256 sidecar is missing or does not match. It is
read-only and has no authentication; put it behind your own gateway before exposing it beyond
localhost. A recorded session with three simulated benchmark engines is in
[`docs/api-demo.md`](docs/api-demo.md).

## Data, credit and licence

- **Dataset:** C-MAPSS Aircraft Engine Simulator Data (turbofan engine degradation simulation),
  NASA Ames Prognostics Center of Excellence. Reference: A. Saxena, K. Goebel, D. Simon and
  N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation",
  *Proc. 1st International Conference on Prognostics and Health Management (PHM08)*, Denver CO,
  2008.
- **Licence:** data.nasa.gov lists the dataset with "License not specified". The data is not
  redistributed here: `vns download` fetches it from NASA's own distribution point. Check NASA's
  terms before redistributing it.
- **Checksums:** the pinned SHA-256 values in `src/vns/download.py` were computed from the
  original C-MAPSS text files that were previously committed to this repository.
- **CNN architecture:** after X. Li, Q. Ding and J.-Q. Sun, "Remaining useful life estimation in
  prognostics using deep convolution neural networks", *Reliability Engineering & System Safety*
  172 (2018).
- **Code:** MIT, see [LICENSE](LICENSE).

## Honest limits

- **Simulated data.** C-MAPSS is a simulation of one turbofan model, not field data from
  vehicles. Nothing here has been validated on real cars, brakes, batteries or tyres.
- **No per-subset tuning.** One configuration is used for all four subsets. The CNN design was
  picked on FD001 validation engines (a wider ReLU network overfitted within about 10 epochs).
  The test sets were never used for model selection. Published deep models report lower errors,
  especially on FD002/FD004. This repository does not reproduce those numbers.
- **Capped labels, uncapped truth.** Training labels are capped at 125 cycles, so the models
  learn to predict at most about 125 (the CNN output is clipped to 125). Test engines with a larger true RUL contribute error by design.
  Some papers also cap the test truth, which gives lower RMSE than reported here.
- **Served model: point estimates only.** A [separate, preregistered split-conformal study](docs/evidence/fd001-conformal/README.md)
  reached 100/100 coverage on FD001 at a 90% nominal target, but mean interval width was
  approximately **176 cycles**. Such broad intervals are not an actionable precision claim.
  They are not implemented as confidence on the served model or on the car simulator.
- **Download path.** The download and extraction code is covered by tests with local archives
  (nested zips, path traversal, checksum mismatch). The historical run used a matching local copy. The
  [FD002 independent replication](docs/evidence/fd002/README.md) fetched the catalog-listed
  archive and verified all 12 hashes; the public test-set replication is not field validation.
- **Model files are pickles.** `joblib` files can run code when loaded. The checksum sidecar
  catches truncated or swapped files, not a malicious file shipped with a matching checksum,
  so only serve models you trained yourself.
- **CPU timings** come from a shared 4-core cloud VM and vary between runs.

## Project layout

```text
src/vns/            Python package (pipeline, models, CLI, FastAPI service)
tests/              pytest suite (synthetic C-MAPSS-format fixtures)
results/            committed results.json, RESULTS.md and the training log
docs/api-demo.md    recorded API session on simulated FD001 test engines
scripts/            helper to build a /predict request from a test engine
Dockerfile          non-root inference image (model mounted at /models)
Makefile            setup / check / data / results targets
pyproject.toml      metadata and tool config; uv.lock pins every dependency
```

## Author

**Kanav Jeet Singh** — [github.com/KanavjeetS](https://github.com/KanavjeetS)
