"use strict";
(() => {
  const el = id => document.getElementById(id);
  const fields = [
    ["speed_kmh", "Speed", "km/h", 1],
    ["coolant_c", "Coolant", "°C", 1],
    ["battery_v", "Battery", "V", 2],
    ["load_fraction", "Engine load", "%", 0, 100]
  ];
  const format = (n, decimals) => typeof n === "number" && Number.isFinite(n) ? n.toFixed(decimals) : "—";
  const label = (id, message, tone) => { el(id).textContent = message; if (tone) el(id).dataset.state = tone; };
  const setStatus = (message, tone) => label("state", message, tone);
  const append = (parent, tag, txt, cls) => {
    const node = document.createElement(tag);
    node.textContent = txt;
    if (cls) node.className = cls;
    parent.appendChild(node);
    return node;
  };
  for (const [key, name, unit] of fields) {
    const card = append(el("cards"), "div", "", "card");
    append(card, "small", name);
    const value = append(card, "span", "—", "value"); value.id = key;
    append(card, "span", unit, "unit");
  }
  let chosen = "car-demo", epoch = 0, latest = -1, changed = 0, inFlight = false, lastSummary = "";
  function reset() {
    latest = -1; changed = 0; lastSummary = "";
    for (const [k] of fields) label(k, "—");
    label("sequence","—"); label("timestamp","—"); label("observation","NO FRAME YET");
    label("range","RECENT FRAMES"); label("chartdesc","Waiting for consecutive frames.");
    el("line").setAttribute("points","");
    label("forecast","No forecast available."); label("diagnostics","No diagnostic frame received."); setStatus("Waiting","waiting");
  }
  const labels = {
    virtual_heat_threshold: "Simulated coolant exceeded the temperature threshold.",
    virtual_voltage_threshold: "Simulated battery voltage fell below the configured threshold.",
    virtual_wear_threshold: "Simulated wear exceeded the configured threshold."
  };
  function draw(rows) {
    const ys = rows.map(x => x.reading.coolant_c).filter(Number.isFinite);
    if (!ys.length) return;
    const min = Math.min(...ys), max = Math.max(...ys), span = Math.max(1, max-min);
    const pts = ys.map((v,i) => [ys.length === 1 ? 300 : 2+i*596/(ys.length-1), 87-(v-min)*75/span].join(","));
    el("line").setAttribute("points", pts.join(" "));
    label("chartdesc", "Coolant temperature: "+format(min,1)+" to "+format(max,1)+" °C. The horizontal axis follows frame order.");
    label("range", ys.length+" FRAME"+(ys.length === 1 ? "" : "S"));
  }
  function show(rows) {
    const record = rows[rows.length-1], r = record.reading, diag = record.diagnostic;
    const timeSinceReceipt = Date.now()-Date.parse(record.received_at);
    if (r.sequence !== latest) { latest = r.sequence; changed = performance.now(); }
    const stalled = performance.now()-changed > 4500 || timeSinceReceipt > 4500;
    if (timeSinceReceipt < -30000) setStatus("Clock mismatch","error");
    else if (stalled) setStatus("Stale · last reading","stale");
    else setStatus("Live · simulated","live");
    label("sequence", "#"+r.sequence);
    label("timestamp", new Date(r.sample_time_ms).toISOString().slice(11,19)+" UTC");
    el("timestamp").title = new Date(r.sample_time_ms).toISOString();
    label("observation", "RECEIVED "+new Date(record.received_at).toISOString().slice(11,19)+" UTC");
    for (const [k,, ,precision,multiplier] of fields) label(k, format(r[k]*(multiplier||1),precision));
    draw(rows);
    const summary = JSON.stringify([diag.outcome,diag.flags,diag.recipe]);
    if (summary !== lastSummary) {
      const box = el("diagnostics"); box.replaceChildren();
      append(box, "strong", diag.outcome === "nominal" ? "No virtual threshold crossed" : "Review simulated anomaly");
      const list = append(box, "ul", "");
      for (const flag of diag.flags) append(list, "li", labels[flag] || "Other configured virtual flag: "+String(flag));
      append(box, "span", "Rule set: "+diag.recipe+". These are simulated threshold flags, not calibrated failure probabilities.");
      lastSummary = summary;
    }
  }
  async function forecast(current, signal) {
    const response = await fetch("/vehicles/"+encodeURIComponent(chosen)+"/forecasts?limit=20", {cache:"no-store",signal});
    if (current !== epoch) return;
    if (!response.ok) { label("forecast","Forecast unavailable."); return; }
    const saved = await response.json();
    if (current !== epoch) return;
    const rows = Array.isArray(saved) ? saved : [];
    if (!rows.length) { label("forecast","No forecast recorded; model may be disabled or history too short."); return; }
    if (rows.some(r=>r.vehicle_id!==chosen || r.horizon_s!==5)) { label("forecast","Forecast response unavailable."); return; }
    const box = el("forecast"), newest=rows[0];
    box.replaceChildren();
    append(box,"strong","Origin #"+newest.origin_sequence+" · 5 s: "+format(newest.prediction_c,1)+" °C");
    append(box,"p","Synthetic calibration range: "+format(newest.lower_c,1)+"–"+format(newest.upper_c,1)+" °C; not a real-car confidence interval.");
    const matured=rows.find(r=>r.status==="matured");
    if (matured) append(box,"p","Latest matured origin #"+matured.origin_sequence+": "+format(matured.prediction_c,1)+" forecast / "+format(matured.actual_c,1)+" °C later observed (error "+format(matured.residual_c,1)+" °C).");
    append(box,"span","Stored predictions, not live vehicle readings. Longer horizons abstain; no maintenance or safety recommendation.");
  }
  async function poll() {
    if (inFlight) return;
    const current = epoch; inFlight = true; const ctl = new AbortController();
    const stop = setTimeout(()=>ctl.abort(),3000);
    try {
      const resp = await fetch("/vehicles/"+encodeURIComponent(chosen)+"/history?limit=60", {cache:"no-store",signal:ctl.signal});
      if (!resp.ok) throw Error("unavailable");
      const rows = await resp.json();
      if (current !== epoch) return;
      if (!Array.isArray(rows) || rows.some(x => x.vehicle_id !== chosen)) throw Error("bad response");
      if (!rows.length) { reset(); setStatus("No frames received","waiting"); }
      else { show(rows); try { await forecast(current,ctl.signal); } catch (_) { if(current===epoch) label("forecast","Forecast unavailable."); } }
    } catch (_) {
      if (current === epoch) {
        setStatus("Disconnected","error"); label("forecast","Disconnected · no current forecast observation.");
        label("observation", latest < 0 ? "NO FRAME YET" : "LAST OBSERVED · NOT LIVE");
      }
    } finally { clearTimeout(stop); inFlight = false; }
  }
  const vehiclePattern = /^[a-z][a-z0-9-]{0,31}$/;
  function select(id) {
    el("vehicle").setCustomValidity("");
    if (!vehiclePattern.test(id)) { el("vehicle").setCustomValidity("Use a valid vehicle identifier (lowercase letters, digits and hyphens; start with a letter)."); el("vehicle").reportValidity(); el("vehicle").value=chosen; return; }
    chosen = id; el("vehicle").value = id; epoch++; reset(); poll();
  }
  el("vehicle").addEventListener("change", () => select(el("vehicle").value.trim()));
  const initial = new URLSearchParams(location.search).get("vehicle") || "car-demo";
  select(vehiclePattern.test(initial) ? initial : "car-demo");
  setInterval(poll,1000);
})();
