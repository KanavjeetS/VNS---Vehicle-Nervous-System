# Independent FD002 re-execution: two positive controls, one unresolved CNN comparison

The dataset is **simulated turbofan run-to-failure**, not an operational vehicle fleet. The historical official split is public and is not a newly blinded test. Grouping is by engine; consecutive cycles are not independent samples.

The independent runner's [frozen protocol](../fd002-replication-protocol.md) was committed before model fitting at c13c314719250a08d31bbbc21c25413a0dd245dc (file SHA-256 b341678657c3fa4f36c5f28b3c54c01fa9d93ec0068c490dd648b1385c426084). The original release source is a4323d015317cb96b2b3c66d805385c0890a1788 (src/vns tree 6ca2043538434030384d65859f88ae16f6a8f280); adding the external protocol/driver did not change its package. Corrected modeling snapshot tested: 1a2c06b6836c28bee7eed77c2968b617ac76294d. The source URL, attribution and usage qualifications are in the protocol; the NASA catalog URL produced a fresh complete archive matching all 12 source pins. The separate local research copy used for the run passed the same 12 SHA-256 checks. No data or weights are redistributed here.

| Model, one final window per official test engine | N | Fresh RMSE (historical) | Fresh MAE | Mean signed error | NASA score (historical) |
|---|---:|---:|---:|---:|---:|
| Last-cycle ridge, full development set | 259 | 32.765 (32.765) | 23.947 | −7.442 | 20,197.2 (20,197.2) |
| Window-statistics GBM, full development set | 259 | 26.680 (26.680) | 17.271 | −8.753 | 8,363.8 (8,363.8) |

[Control receipts](controls.json) include dependency versions, data and prediction hashes, and the six last-cycle operating-condition group summaries. Default preprocessing and fitting hyperparameters were unchanged. To limit memory, the original GBM window feature function ran in chunks of 512 before fitting the original estimator; a one-shot 513-window matrix matched the concatenation of differently split blocks exactly. These controls do not choose a model using validation engines and therefore do **not** measure the CNN leakage fix.

The GBM's error is uneven. For its 72 predictions below 40 cycles, MAE was 3.25; for its 136 predictions at or above 80 cycles, MAE was 26.94 and mean signed error −15.24 cycles. Aggregate RMSE by last-cycle condition ranged from 23.79 to 30.54. These are descriptive conditional errors, not confidence intervals, calibrated failure probabilities, or a means of authorizing action.

**CNN result withheld.** The original seed-0 preprocessing/training run exited 137 after epoch 13 without early stopping or a test prediction. The corrected experiment's preparation completed separately (221 fit / 39 validation engines, zero overlap; observed peak RSS 515,688 KiB). Fitting those exact arrays in a clean, memory-mapped, reduced-import CPU process reached epoch 2 (411,072 KiB observed peak) and then exited 137. There is no completed corrected CNN score or paired bootstrap interval. Exit 137 / SIGKILL is observed; the exact reason for termination is not independently attested. The five-seed historical CNN results were not reproduced here. A separate adequately provisioned CPU runner can finish these **same** prespecified arms without tuning against the test set.

Reproduction with the locked project environment, obtained official dataset outside Git, and isolated baseline/candidate checkouts:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    PYTHONPATH="$BASE/src" "$PYTHON" "$DRIVER/scripts/benchmark_replication.py" --arm controls --data "$OFFICIAL_DATA" --output "$OUT"
    PYTHONPATH="$BASE/src" "$PYTHON" "$DRIVER/scripts/benchmark_replication.py" --arm legacy --data "$OFFICIAL_DATA" --output "$OUT" --private-dir "$PRIVATE"
    PYTHONPATH="$CANDIDATE/src" "$PYTHON" "$DRIVER/scripts/benchmark_replication.py" --arm corrected --data "$OFFICIAL_DATA" --output "$OUT" --private-dir "$PRIVATE"

Use a fresh external output directory and a private, disposable directory outside either checkout for per-engine residuals. Do not commit residuals. No inference about real vehicle maintenance follows from these simulation scores.
