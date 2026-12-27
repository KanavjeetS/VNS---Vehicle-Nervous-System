# Live passenger-car dashboard: what was exercised

These are **actual Chromium captures of a live, paced virtual car**, not design mockups or
physical hardware. The browser only reads the loopback service; predictions and historical
records come from its SQLite-backed API. Source under test: `f3ac080`.

![Independent browser capture of a simulated high-coolant flag](VNS_Live_Virtual_Car_Dashboard.png)

* An independent 48-frame, one-vehicle probe ran at 4 Hz across a real server restart.
  All 48 frames were accepted. For the injected conditions, the rule output matched
  32/32 nominal, 8/8 virtual heat and 8/8 virtual voltage cases. The output is deterministic
  threshold behavior, not accuracy on independently diagnosed mechanical faults.
  Median loopback request latency was 3.43 ms and p95 12.31 ms. Eight negative cases were
  checked, including duplicates, conflicts and ordering. See [receipt](independent-stream.json).
* An independent real Chromium session loaded a stale persisted reading, then watched four
  new frames, a heat flag and a voltage flag, followed by stale/disconnected transitions.
  No external requests or uncaught JavaScript errors were observed. The captured heat
  frame **#50** arrived at **2026-12-27 14:45:18 UTC**, with 117.4 °C simulated coolant.
  [Browser evidence](independent-browser.json).
* A separate 1 Hz run used the documented `vns.twin_stream` CLI and checked numeric values
  against the matching stored frame, a 20-point trace, no-data behavior, stale/disconnected
  states, a new ID clearing previous readings and the mobile layout. Captured
  **2026-12-27 14:46:04.811 UTC**. [Receipt](browser.json) · [Desktop](desktop.png) ·
  [390px mobile viewport](mobile.png). The two runs intentionally use different vehicles and
  readings; both are local simulations, not production or a multi-vehicle test.
