#!/usr/bin/env bash
# One disposable, network-isolated smoke of the already built image; no registry or deployment.
set -euo pipefail
cd "$(dirname "$0")/.."
image="${1:?usage: bash scripts/smoke_packaged_twin.sh <local-image-tag-or-id>}"
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
model="$PWD/docs/evidence/car-forecast/model.json"
pin=974247539c2d195930f559b6f81b25ff8e21b45cff497d4412a4c418d0dc6a7c
printf '%s  %s\n' "$pin" "$model" | sha256sum --check --strict
scratch="$(mktemp -d -t vns-twin-package.XXXXXXXX)"
name="vns-twin-$(basename "$scratch")"
mkdir "$scratch/state"
# The disposable parent is private (0700); public write bits are only inside the bind mount
# for the image's fixed unprivileged uid. No host data or secrets in this directory.
chmod 0777 "$scratch/state"
cleanup() {
  local rc=$? remaining
  trap - EXIT
  if docker inspect "$name" >/dev/null 2>&1; then
    docker logs "$name" 2>/dev/null || true
    docker rm -f "$name" >/dev/null || rc=1
  fi
  remaining="$(docker ps -a --filter "name=^/${name}$" --format '{{.ID}}')" || rc=1
  if [[ -n "$remaining" ]]; then echo "Twin container remains: $remaining" >&2; rc=1; fi
  rm -rf -- "$scratch" || rc=1
  if [[ -e "$scratch" ]]; then echo 'Temporary bind store remains' >&2; rc=1; fi
  if [[ -z "$remaining" && ! -e "$scratch" ]]; then
    printf 'Disposed twin container and temporary bind store: %s\n' "$name"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start() {
  docker run -d --pull never --name "$name" --network none --read-only \
    --tmpfs /tmp:rw,nosuid,noexec,size=16m --cap-drop ALL \
    --security-opt no-new-privileges \
    --mount "type=bind,src=$model,dst=/models/forecast.json,readonly" \
    --mount "type=bind,src=$scratch/state,dst=/state" \
    -e VNS_TWIN_DB=/state/twin.sqlite3 -e VNS_TWIN_FORECAST_MODEL=/models/forecast.json \
    "$image_id" uvicorn vns.twin_api:create_app --factory --host 127.0.0.1 --port 8000
  docker inspect "$name" | python3 -c 'import json,sys; c=json.load(sys.stdin)[0]; h=c["HostConfig"]; assert c["Image"]==sys.argv[1] and h["NetworkMode"]=="none" and h["ReadonlyRootfs"] and not h["PortBindings"] and "ALL" in h["CapDrop"] and any(x in ("no-new-privileges", "no-new-privileges:true", "no-new-privileges=true") for x in h["SecurityOpt"]); m={m["Destination"]:m for m in c["Mounts"] if m["Type"]=="bind"}; assert set(m)=={"/models/forecast.json","/state"} and not m["/models/forecast.json"]["RW"] and m["/state"]["RW"]; print("verified isolated container",c["Id"],"image",c["Image"])' "$image_id"
  docker exec "$name" python -c 'import os, pathlib, vns; p=pathlib.Path(vns.__file__).resolve(); assert os.getuid()==10001 and str(p).startswith("/opt/venv/"); print("nonroot uid",os.getuid(),"installed package",p)'
  for _ in $(seq 1 30); do
    if docker exec "$name" python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health",timeout=2).close()' 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  return 1
}
start
docker exec -i "$name" python - before --state /state --artifact /models/forecast.json < scripts/check_packaged_twin.py | tee "$scratch/before.json"
first_id="$(docker inspect --format '{{.Id}}' "$name")"
docker stop --time 5 "$name" >/dev/null
docker logs "$name"
docker rm "$name" >/dev/null
start
second_id="$(docker inspect --format '{{.Id}}' "$name")"
test "$first_id" != "$second_id"
docker exec -i "$name" python - after --state /state --artifact /models/forecast.json < scripts/check_packaged_twin.py | tee "$scratch/after.json"
python3 - "$scratch/before.json" "$scratch/after.json" <<'PY'
import hashlib, json, pathlib, sys
expected = {url: hashlib.sha256(pathlib.Path('src/vns/twin_ui', filename).read_bytes()).hexdigest() for url, filename in (('/dashboard','index.html'),('/dashboard.js','dashboard.js'),('/dashboard.css','dashboard.css'))}
for path in sys.argv[1:]:
    report=json.loads(pathlib.Path(path).read_text())
    assert report['dashboard_assets']==expected, 'packaged assets differ from reviewed tree'
    assert .99 <= report['min_send_spacing_seconds'] <= report['max_send_spacing_seconds'] <= 2.5, 'send cadence outside declared bounds'
print('All three packaged asset SHA-256 digests match source; real pacing verified.')
PY
echo "PASS: isolated packaged twin forecast before/after actual container restart; image $image_id"
