# Inference API: recorded demo

Recorded run of the HTTP service against a model trained on the full FD001 training split
(`vns train-model --subset FD001`). It is the same gradient-boosting configuration as in
`results/RESULTS.md`, so these predictions equal that evaluation's predictions for the same
engines. Inputs are the first three engines of the official `test_FD001.txt`.

```console
$ uv run vns train-model --subset FD001
wrote artifacts/model.joblib (sha256 7cd97809fc1b...)

$ uv run vns serve --port 8765 &
$ curl -s localhost:8765/health
{"status":"ok","model_loaded":true,"version":"0.2.0","model":{"model":"gbm_window_stats","subset":"FD001","window":30,"rul_cap":125,"n_train_engines":100,"package_version":"0.2.0"}}

$ for u in 1 2 3; do
    uv run python scripts/request_from_test_set.py --unit $u \
      | curl -s -X POST localhost:8765/predict -H 'content-type: application/json' -d @-
  done
{"rul_cycles":117.9,"rul_cap":125,"cycles_received":31,"cycles_used":30,"padded":false,"model":"gbm_window_stats","trained_on":"FD001"}
{"rul_cycles":119.75,"rul_cap":125,"cycles_received":49,"cycles_used":30,"padded":false,"model":"gbm_window_stats","trained_on":"FD001"}
{"rul_cycles":39.43,"rul_cap":125,"cycles_received":126,"cycles_used":30,"padded":false,"model":"gbm_window_stats","trained_on":"FD001"}
```

| Test engine | Cycles observed | Predicted RUL | True RUL (`RUL_FD001.txt`) | Error |
|---:|---:|---:|---:|---:|
| 1 | 31 | 117.9 | 112 | +5.9 (late) |
| 2 | 49 | 119.8 | 98 | +21.8 (late) |
| 3 | 126 | 39.4 | 69 | −29.6 (early) |

Three engines are an illustration, not an evaluation; see `results/RESULTS.md` for the scores
over all 100 test engines. Malformed input is rejected with HTTP 422 (for example an empty
`cycles` list, a missing sensor, an unknown field, or `NaN`), and bodies over 1 MB with 413.

## Current serving contract (research simulation)

The transcript above predates the current artifact schema; it is not evidence of a live
deployment. Train a fresh artifact with the locked environment. This endpoint serves a
window-statistics GBM, not the experimental CNN. It estimates remaining cycles on a simulated
turbofan trajectory. **Do not use it to dispatch repairs or decide if a vehicle can operate.**

* `GET /health` is liveness. `GET /ready` is **503** without a loaded model; when ready
  it returns the exact loaded artifact SHA-256 and whether the digest was independently pinned.
* Save the trained artifact, matching `.sha256` and readable `.json` card together. The card
  records library/package and schema versions, training-engine and row counts, and an ordered
  frame digest (unit, cycle, three settings, sensors 1–21 serialized as little-endian float64).
  This fingerprint identifies the training values; it neither proves their source nor assigns
  legal/provenance status. Use the dataset manifest to identify the original raw files.
* Set `VNS_MODEL_SHA256` from a separately trusted release record before starting a worker.
  With no pin the checksum only detects accidental corruption. A pickle is executable:
  **never load a user-supplied or untrusted model**, even with a matching sidecar. The service
  checks the digest before loading from that same in-memory snapshot. No hot reload; replace
  an artifact by starting a new process. Keep the previous trusted artifact, compatible
  lockfile and digest for rollback. Pre-schema artifacts are rejected; retrain rather than
  hand-editing their cards.
* Send numeric JSON values, oldest cycle first, one engine per request. Booleans, numeric
  strings, unknown fields, nonfinite values and values outside ±1e12 are rejected (422);
  the magnitude bound is **numeric hygiene**, not a validated physical range. At most
  1,000 cycles and 1,000,000 body bytes (413) per POST, including streamed bodies.
  Per-worker defaults: four admitted POSTs, ten seconds to finish receiving each body.
  A busy worker immediately returns 429; an incomplete read times out with 408.
* Each successful response includes `artifact_sha256`, `padded`, and
  `outside_training_range`: input columns outside that training frame's empirical minimum
  or maximum in the cycles actually used. An empty list is **not** proof of in-distribution
  input. A non-empty list is a warning, not a calibrated rejection or failure prediction.
  No calibrated prediction interval is claimed (`confidence_interval: null`); a nonfinite
  model output yields 503 with **no estimate**.
* `GET /metrics` returns per-process counts of POST status codes and, when applicable, padded
  inputs, out-of-range inputs and abstentions. Counts reset at process restart and do not
  identify callers or store readings. These are service indicators, not fleet accuracy or a
  durable monitoring system. Keep this demo bound to loopback unless an authenticated,
  rate-limited gateway, network controls and a deployment review are in place.

Local regression checks: `uv run pytest tests/test_api.py`. Synthetic fixtures exercise
the transport and model contracts, not field accuracy. A successful readiness check is not
evidence of a production promotion, independent model calibration or field validation.

The optional pin is an operator allowlist for **one** trusted local artifact (for example,
copy the expected digest from an independently reviewed release manifest). This service
does **not** authenticate publishers or verify signed manifests. Deriving the pin from
the same untrusted download provides no additional trust. The numerical magnitude
limit protects preprocessing only. `rul_cap` describes the training labels, not an
empirically calibrated upper confidence bound; original model output semantics are unchanged.
