"""Three local fresh-process rehearsals with pinned, previously trained simulation artifacts.
No external network, containers, release infrastructure, live vehicle or traffic are involved.
Example: python replay_processes.py --data /path/to/raw --artifacts /path/to/verify_fd001/output
"""
import argparse,hashlib,json,os,socket,subprocess,sys,time,urllib.request
from pathlib import Path

def get(url,body=None):
    req=urllib.request.Request(url,data=body,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=4) as resp:
        return resp.status,json.load(resp)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True);parser.add_argument("--artifacts",type=Path,required=True)
    args=parser.parse_args()
    names=["setting_1","setting_2","setting_3",*(f"s{i}" for i in range(1,22))]
    rows=[]
    with (args.data/"test_FD001.txt").open() as handle:
        for line in handle:
            tokens=line.split()
            if tokens[0]!="3": continue
            rows.append(dict(zip(names,map(float,tokens[2:]),strict=True)))
    assert rows
    payload=json.dumps({"cycles":rows}).encode();out=[]
    for label in ["official","reheld","official"]:
        path=args.artifacts/(label+".joblib");digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        base=f"http://127.0.0.1:{port}"
        env=dict(os.environ,VNS_MODEL_PATH=str(path),VNS_MODEL_SHA256=digest)
        child=subprocess.Popen([sys.executable,"-m","uvicorn","vns.api:create_app","--factory","--host","127.0.0.1","--port",str(port),"--log-level","warning"],env=env,stdout=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+25
            while True:
                if child.poll() is not None:raise RuntimeError(f"startup failed: {child.returncode}")
                try:
                    status,ready=get(base+"/ready")
                    break
                except (OSError,TimeoutError):
                    if time.monotonic()>deadline:raise TimeoutError("readiness")
                    time.sleep(.15)
            assert status==200 and ready=={"ready":True,"artifact_sha256":digest,"digest_pinned":True}
            _,initial=get(base+"/metrics")
            status,pred=get(base+"/predict",payload)
            assert status==200 and pred["artifact_sha256"]==digest
            assert pred["intended_use"]=="research_simulation_only" and pred["confidence_interval"] is None
            _,final=get(base+"/metrics")
            assert initial.get("http_200",0)==0 and final["http_200"]==1
            out.append({"label":label,"digest":digest,"rul_cycles":pred["rul_cycles"],"ready":ready["ready"],"initial_successes":initial.get("http_200",0),"final_successes":final["http_200"]})
        finally:
            child.terminate()
            try:child.wait(10)
            except subprocess.TimeoutExpired:child.kill();child.wait(3)
    assert out[0]==out[2] and out[0]["digest"]!=out[1]["digest"]
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
