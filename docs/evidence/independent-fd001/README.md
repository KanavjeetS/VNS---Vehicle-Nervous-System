# Independent FD001 replication (simulated turbofans)

The independently reviewed source was `e01affab954b82c3cb98eebdaafe4aa0a22cc168`
against baseline `a4323d015317cb96b2b3c66d805385c0890a1788`. This is an independent
execution of a **public, repeatedly measured simulation benchmark**, not external fleet evidence.

| Partition | Engines | Ridge/age comparator | GBM RMSE | GBM MAE | PHM08 |
|---|---:|---|---:|---:|---:|
| Official FD001 test | 100 | Not part of this replay | 13.5115 | 10.1368 | 255.996 |
| Independently assigned early-history endpoints | 20 | Age-only MAE 31.40 | 36.7484 | 27.1825 | 1125.297 |

On the public test the engine-bootstrap 95% RMSE interval was **11.4066–15.5031**. One of the
100 had at least one input outside its model's training extrema. On the 20-engine probe,
the paired GBM-minus-age MAE difference was approximately **−4.22 cycles**, but its interval
(**−11.94 to +3.21**) crossed zero. **No superiority is established** on this cohort. Public
and early-history holdout scores address different samples; do not pool them or tune to them.

All 120 HTTP responses were compared to direct prediction at the transport's numerical precision,
with no observed discrepancy. They are in-process ASGI results, not network load or field tests.
The independent intervention changed 216 training-feature coordinates in the legacy pipeline,
but zero in the corrected fit fold, while 72 validation coordinates still changed.

## Reproduce, with fresh output paths

Use the project lockfile and all 12 pinned NASA C-MAPSS files, checked by `vns verify`.
The verifier splits training and scoring into separate processes to fit small runners.
Create a file containing your own nonempty private split seed before running. Its exact cohort
will differ from the reviewer-private cohort; it is **not** an API credential. The official
partition is public and does not depend on this seed. Never pass actual credentials.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python docs/evidence/independent-fd001/verify_fd001.py train-official --data data/raw --out artifacts/review
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python docs/evidence/independent-fd001/verify_fd001.py train-holdout --data data/raw --out artifacts/review --key-file /path/to/a-reviewer-seed.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python docs/evidence/independent-fd001/verify_fd001.py score --data data/raw --out artifacts/review --key-file /path/to/a-reviewer-seed.txt
```

`baseline.json` also records the unsuccessful default bulk/locked experiments and the
nonlocked result (RMSE 13.9556 vs 13.5115 locked). Those runs were not replaced with
the successful outcome. `candidate.json` preserves aggregate metrics, versions and hashes;
private seed material, raw engine data and serialized models are not distributed.

A separate three-process loopback Uvicorn drill pinned two independently trained artifacts
and restored the first (A → B → A). For public FD001 unit 3 the observed results were
39.43 → 45.02 → 39.43 predicted cycles; each fresh process became ready with the intended
digest and its request counter reset before advancing from zero to one. This tests local
artifact selection and recovery, **not** deployed staging, fleet safety, or data durability.
The companion `replay_processes.py --help` lists the required local paths. The rehearsal calculates expected digests from its own locally trained artifacts; this is not external publisher authentication.
