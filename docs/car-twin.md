# One virtual car: research-only digital twin

This is a separate synthetic passenger-car demonstration, not a vehicle-specific
OEM digital twin, validated vehicle diagnostics, real-car connection or control
system. The NASA C-MAPSS turbofan GBM/CNN and its cycle/RUL targets **are not used**
for passenger-car readings. The virtual path uses a deterministic hypothetical
drive cycle, a first-order thermal relaxation equation, a voltage/load
relationship, odometer integration, and a bounded synthetic wear index. These
assumptions are deliberately simple and are not engineering operating limits.

## Run locally

```sh
# Terminal 1: start the local service with a fresh disposable database.
VNS_TWIN_DB="$(mktemp -d)/demo.sqlite3" uv run uvicorn vns.twin_api:create_app --factory --host 127.0.0.1 --port 8766
# Terminal 2: send 120 real, paced HTTP requests with synthetic car readings.
uv run python -m vns.twin_stream --port 8766 --vehicle car-demo --samples 120 --checkpoint ./car-demo.checkpoint.json
```

Open **http://127.0.0.1:8766/dashboard** in the same computer's browser. Watch speed,
coolant temperature, battery voltage and engine load update; the temperature trace and
diagnostic rules use the ingested readings, not local random numbers. Stop the feeder to
see the stream marked stale. Switch to an unused vehicle ID to see an empty vehicle with
no inherited state. No camera, vehicle, CAN adapter or sensor permissions are requested.

**Interrupt and resume the same producer:** keep the service database and checkpoint file.
After stopping the producer, run `uv run python -m vns.twin_stream --port 8766 --vehicle car-demo
--samples 120 --checkpoint ./car-demo.checkpoint.json --resume` (one line). This sends 120
**additional** frames after the validated durable tip. The restart reconstructs the bounded
deterministic scenario from the recorded simulation epoch and checks the saved vehicle ID,
port, simulator/recipe/schedule versions, last persisted reading and server receipt timestamp.
If exactly one frame was accepted immediately before a crash, it verifies and adopts that
frame instead of duplicating it. A fresh/wrong DB, incompatible checkpoint, or untracked
writer is refused, as is a simultaneous producer on the same checkpoint. The checkpoint is
a local integrity aid, not remote authentication. Do not share or modify it. Its small OS
lock file may remain after a clean stop.

Each vehicle is limited to **10,000 sequence numbers** (about 2h47 at 1 Hz). At most 1,000
recent frames per vehicle are retained; the history endpoint returns at most 100 per call.
This is a bounded demonstration, not infinite production telemetry or an outage-proof fleet.
The basic feeder without a checkpoint does **not** support automatic resumption.
The feeder refuses to overwrite an existing vehicle. For a second demonstration run,
use a fresh database or choose e.g. `--vehicle car-demo-two` and enter that ID in the
dashboard. This is an extension path, **not** a fleet-scale validation. Beyond a trusted
loopback environment, design authentication, isolation and safe human review first.

For the automated producer + consumer + restart rehearsal on POSIX:
```sh
uv run python scripts/rehearse_twin.py --period 1
```

The rehearsal launches its **own** disposable service and database and sends
one synthetic sample per virtual second, paced at one wall-clock second by
default. Its HTTP responses and persisted query state are real; sensor values,
fault scenarios and thresholds are synthetic. No traffic or deployment outside
loopback, no client hardware and no credentials are needed.

Open the running service's `/docs` or monitoring view to inspect live readings.
Endpoints are vehicle-scoped, with a local registry capped at 16 IDs; only one
vehicle (`car-demo`) was exercised in the live rehearsal. The service is
unauthenticated and meant for a local demo only. Fleet deployment requires
authentication/authorization, isolation and actual multi-vehicle load evidence.

## Telemetry contract

POST JSON to `/vehicles/car-demo/telemetry`. IDs match
`^[a-z][a-z0-9-]{0,31}$`. Every reading is required, with no extras,
numeric strings, booleans or nonfinite numbers.

| Field | Unit and **synthetic input** bounds |
| --- | --- |
| sequence | integer, 1–10,000, consecutive |
| sample_time_ms | increasing integer, simulation clock in ms |
| speed_kmh | 0–140 km/h |
| load_fraction | 0–1 |
| coolant_c | -20–150 Celsius |
| battery_v | 6–16 volts |
| odometer_km | 0–1,000,000 km |
| simulated_wear | authored index in [0,1], no calibrated life claim |

Successful POST returns 201 with accepted reading, receipt, UTC arrival timestamp
and diagnostic; exact retained retries return 200 without repeating a write.
Gaps, stale samples, conflicting duplicate sequences and non-increasing sample
timestamps return 409; invalid schema 422; oversized >4,096-byte body 413.
The server bounds POST readers to four in flight and five seconds each. SQLite
transactions enforce per-vehicle monotonic sequencing across process restarts.
The latest 1,000 samples per vehicle are retained; old samples that have expired
are stale, rather than deduplicated. Sequence 10,000 ends that synthetic run;
start a new disposable database for a new rehearsal. SQLite state is not an
encrypted, backed-up or distributed store.

GET `/vehicles/car-demo/state`, `/history?limit=20`, and
`/metrics` under the same vehicle prefix query genuine persisted data.
History accepts limits 1–100. Metrics are durable accepted, duplicate,
conflict and gap receipt counts, not field accuracy. `GET /health` identifies
the simulation and authored rules recipe.

## Separate ground truth and descriptive diagnostic

The simulator injects normal, heating, voltage-sag, and recovery phases.
Scenario labels are retained by the rehearsal driver only; they are not posted
or supplied to the diagnostic. The diagnostic reports `nominal` or
`review_simulated_anomaly` for records meeting authored virtual thresholds:
coolant >=105 °C, battery <=11.8 V, or synthetic wear index >=0.8.
These versions and thresholds are transparent; no model training, RUL,
probability calibration, real fault identification, or actual repair guidance
is implied. `calibrated_probability` is null. Do not use outputs for operating
or maintaining a real vehicle. The rehearsal proves the virtual data and
observation pathway, not automotive accuracy, failure prediction, causation,
or physical telemetry validation.

### Independent producer recovery

At `8526cde`, an independent test terminated the running feeder during a heat event
at frame 19, restarted the HTTP service over the same persistent database and port, and
verified an ordinary non-checkpoint producer could not take over. A new process using
the saved checkpoint emitted 27 more frames, reaching 46. All virtual sensor vectors,
simulated time offsets, and diagnostics matched a separately run, uninterrupted control;
there were 9 heat flags, 6 voltage flags and zero gaps, duplicate receipts or conflicts.
[Aggregate evidence](evidence/car-resume/independent-recovery.json). This is a local
synthetic recovery drill; no physical vehicle, cloud failover or fleet deployment was tested.

A separate loopback relay interrupted a successful HTTP response after SQLite had committed
frame 7 but before the sender recorded its acknowledgement. The process exited with checkpoint
6; the new process verified and reconciled the stored frame 7, then appended frames 8–12.
Result: 12 accepted, zero duplicate/conflicting/gap receipts, checkpoint 12.
[Lost acknowledgement receipt](evidence/car-resume/independent-lost-ack.json).

## Optional thermal forecast

The separate learned coolant model is trained on seeded variable virtual trips, not the
fixed demo's threshold labels, real car data, or NASA engines. It is disabled by default.
To opt in for local virtual experimentation, set the environment variable when launching:

```sh
VNS_TWIN_FORECAST_MODEL=docs/evidence/car-forecast/model.json \
VNS_TWIN_DB="$(mktemp -d)/forecast.sqlite3" \
uv run uvicorn vns.twin_api:create_app --factory --host 127.0.0.1 --port 8766
# Terminal 2: a separate variable virtual trip, with live 1 Hz pacing.
uv run python -m vns.thermal_stream --port 8766 --vehicle car-demo --samples 60
```

The variable-trip feeder accepts 12-300 samples, uses only localhost, and refuses a
previously used vehicle ID. It does not implement checkpointed resume: use a fresh
disposable database/ID for another manual demo.

The dashboard separately shows the newest stored 5-second synthetic forecast and the
most recent matured origin with its measured error. It shows unavailable if no model or
no suitable history. `GET /vehicles/{id}/forecasts?limit=20` exposes recent issued rows
with origin, target, coefficient artifact digest, `pending`, `matured` or `missed` status,
and actual and residual in Celsius (`actual - prediction`) only on exact target matching.
15/30-second predictions abstain in this service because their independent paired
benchmark did not establish improvement. No issuance with a missing model or unsuitable
sampling cadence. The wider research intervals are not reliable real-car confidence
ranges, and no field or safety claim is made. Full adverse results and the separate
simulation-native study are [recorded here](evidence/car-forecast/README.md).

### Disposable packaged smoke (CI)

After building the existing `Dockerfile`, run `bash scripts/smoke_packaged_twin.sh vns-rul:ci`
with an image tagged `vns-rul:ci`. It uses that exact local image ID (`--pull never`),
non-root installed wheel, network namespace with no external networking, Uvicorn bound to
container loopback and no published ports, read-only root, and a disposable writable SQLite
bind directory. The frozen forecast JSON is mounted read-only and its SHA-256 pin checked
both outside and inside the container. The real packaged HTTP client emits 18 synthetic
frames at one-second cadence, stores origin 12 before its target, stops/removes the first
container and starts a second using the same image/model/store, then checks exact maturity
at frame 17. It also checks invalid/duplicate/conflict/gap writes, no longer forecast
issuance, actual model identity, database integrity and packaged dashboard asset hashes.
The trap removes the disposable twin container and temporary storage. This is a local
container evidence gate, not an authenticated service, a deployed vehicle or fleet.
