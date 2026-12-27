# FD001: honest intervals can still be too wide to use

A single independently fitted GBM saw **80 development engines** (14,002 training windows). Twenty other development engines contributed exactly one preselected partial trajectory each. The model and the resulting interval radius (103.71 cycles; 19th of 20 absolute residuals) were locked before the 100 official test predictions. The ordered predictions were hashed before opening any numerical official targets. This model is not the deployed or published full-development-set GBM.

| Official FD001 simulated test | Measurement |
|---|---:|
| Nominal interval target | 90% |
| Actual coverage | 100 / 100 engines |
| Wilson 95% interval on empirical coverage | 96.30% – 100% |
| Mean / median prediction interval width | 175.96 / 194.36 cycles |
| Point error, RMSE / MAE | 15.12 / 10.95 cycles |
| Mean interval width for histories ≤60 cycles | 207.41 cycles (12 engines) |

**Interpretation:** coverage alone is not sufficient. These intervals were extremely wide; they do not demonstrate precise forecasting or suitability for maintenance decisions. The fit labels were capped at 125 cycles, but calibration labels were uncapped and no 125-cycle ceiling was imposed on reported intervals. The early pseudo-endpoints and official censoring processes may differ. This is not an exchangeability guarantee, an independent field validation, a deployed monitoring result, or a claim that every future simulation prediction will be covered.

[Protocol](protocol.md) committed at 846fa5c3e0c1e34b325d67a6fb104913b195f1a3, with SHA-256 aa270aa26be31d9de1ee1bf2d6cafb599d9dee9115bb53a792947cb8caf1ef13. Driver frozen at 543a20ee17d0063e8bcf0c81716ba8499471cd2d. Actual candidate modeling package: 1a2c06b6836c28bee7eed77c2968b617ac76294d (src/vns tree 30c63040a020fe94fef1d394c8b2c2d44a65d534). [Pre-test calibration receipt](run/before-test.json), [aggregate test results and by-length / by-predicted-RUL groups](run/official-test.json). See the adjacent FD002 protocol for NASA provenance and the published license status. No raw NASA observations, outcomes or trained weights are distributed.

Replay (CPU, locked dependencies, fresh external output directory):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$CANDIDATE/src" "$PYTHON" "$DRIVER/scripts/benchmark_conformal.py" --subset FD001 --data "$OFFICIAL_DATA" --output "$NEW_OUTPUT"
