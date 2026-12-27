"""Independently score VNS's exact FD001 in-process HTTP contract. Do not use on physical engines.

Run the three stages in separate processes to limit memory. --key-file is plain reviewer-owned
text used only for the independent 20-engine early-history probe, never an API token.
No sensor rows are saved by this verifier. Use fresh output directories for new runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train-official", "train-holdout", "score"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()
    if args.stage != "train-official" and args.key_file is None:
        parser.error("--key-file required; specify a checkpointed private reviewer seed")
    import numpy as np
    from vns.data import read_cycles, read_rul
    from vns.download import verify
    from vns.inference import INPUT_COLUMNS, RulPredictor
    from importlib.metadata import version
    verify(args.data)
    if args.stage == "train-official":
        args.out.mkdir(parents=True, exist_ok=True)
        tr = read_cycles(args.data / "train_FD001.txt")
        print(RulPredictor.train(tr, "FD001").save(args.out / "official.joblib"))
        return
    key = args.key_file.read_text().strip()
    def rank(unit, tag):
        return int.from_bytes(hashlib.sha256(f"{key}:{tag}:{unit}".encode()).digest(), "big")
    tr = read_cycles(args.data / "train_FD001.txt")
    hold = sorted(sorted(tr.unit.unique(), key=lambda u: rank(u, "membership"))[:20])
    fit = tr.loc[~tr.unit.isin(hold)]
    if args.stage == "train-holdout":
        args.out.mkdir(parents=True, exist_ok=True)
        print(RulPredictor.train(fit, "FD001").save(args.out / "reheld.joblib"))
        return
    from fastapi.testclient import TestClient
    from vns.api import create_app
    assert all(os.environ.get(n) is None for n in ("VNS_MODEL_PATH","VNS_MODEL_SHA256"))
    out = {"environment": {n: version(n) for n in ("numpy","pandas","scikit-learn","fastapi","joblib")}}
    def infer(tag, groups):
        model_path = args.out / (tag + ".joblib"); pin = digest(model_path.read_bytes())
        model = RulPredictor.load(model_path, pinned_sha256=pin)
        values, differences, flags, lengths = [], [], [], []
        with TestClient(create_app(model_path, pinned_sha256=pin)) as client:
            assert client.get("/ready").json()["artifact_sha256"] == pin
            for unit, frame in groups:
                data = frame[INPUT_COLUMNS]
                response = client.post("/predict", json={"cycles": data.to_dict("records")})
                assert response.status_code == 200, (unit, response.status_code)
                obj = response.json()
                assert obj["artifact_sha256"] == pin and obj["intended_use"] == "research_simulation_only"
                assert obj["confidence_interval"] is None
                values.append(obj["rul_cycles"]); differences.append(abs(values[-1]-model.predict_engine(data).rul_cycles))
                flags.append(bool(obj["outside_training_range"])); lengths.append(len(frame))
            assert client.post("/predict", json={"cycles":[]}).status_code == 422
            counts = client.get("/metrics").json()
        with TestClient(create_app(model_path, pinned_sha256=pin)) as client:
            assert client.get("/ready").json()["artifact_sha256"] == pin
        with TestClient(create_app()) as client:
            assert client.get("/ready").status_code==503 and client.get("/health").status_code==200
        preds = args.out / (tag + "-frozen-predictions.json")
        preds.write_text(json.dumps(values))
        out[tag+"_transport"]={"artifact_sha256":pin,"frozen_predictions_sha256":digest(preds.read_bytes()),
                              "http_200":len(values),"max_abs_http_direct":max(differences),
                              "outside_training_range_engines":sum(flags),"n_padded":sum(x<30 for x in lengths),
                              "counters":counts}
        return np.asarray(values)
    def score(y, pred):
        dif = np.asarray(pred) - np.asarray(y)
        boot = np.random.default_rng(77).integers(0,len(dif),(2000,len(dif)))
        return {"n":len(dif),"RMSE":float(np.sqrt(np.mean(dif*dif))),"MAE":float(abs(dif).mean()),
                "PHM08":float(np.expm1(np.where(dif>=0,dif/10,-dif/13)).sum()),
                "RMSE_engine_bootstrap_95":np.quantile(np.sqrt((dif[boot]**2).mean(1)),[.025,.975]).tolist(),
                "MAE_engine_bootstrap_95":np.quantile(abs(dif[boot]).mean(1),[.025,.975]).tolist()}
    official = infer("official", read_cycles(args.data / "test_FD001.txt").groupby("unit", sort=True))
    out["official"] = score(read_rul(args.data / "RUL_FD001.txt"), official)
    slices = []; cuts = {}
    for unit in hold:
        frame = tr.loc[tr.unit.eq(unit)]; cut = 65 + rank(unit,"cut")%50
        if frame.cycle.max() >= cut:
            slices.append((unit,frame.loc[frame.cycle.le(cut)])); cuts[unit]=cut
    pred = infer("reheld", slices)
    target = np.array([tr.loc[tr.unit.eq(u),"cycle"].max()-cuts[u] for u,_ in slices])
    training_lives = fit.groupby("unit").cycle.max().to_numpy()
    age = np.array([np.median(training_lives[training_lives>=cuts[u]]-cuts[u]) for u,_ in slices])
    out["holdout"] = score(target,pred); out["age_only"] = score(target,age)
    delta = abs(pred-target) - abs(age-target); idx=np.random.default_rng(77).integers(0,len(delta),(2000,len(delta)))
    out["gbm_minus_age_MAE"]=[float(delta.mean()),*np.quantile(delta[idx].mean(1),[.025,.975]).tolist()]
    write(args.out/"candidate-measurements.json",out)
    print(json.dumps(out,indent=2))

if __name__ == "__main__":
    main()
