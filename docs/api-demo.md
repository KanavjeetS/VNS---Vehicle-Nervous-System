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
