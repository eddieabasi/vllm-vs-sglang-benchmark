#!/usr/bin/env python3
"""Box-side orchestrator: preflight -> pick GPU under cap -> create pod -> poll -> fetch
results -> ALWAYS terminate (finally + watchdog thread + in-pod self-destruct) -> verify.
Uses RunPod GraphQL (api.runpod.io) only; rest.runpod.io is not reachable from this box.
Usage: RUNPOD_API_KEY=... [HF_TOKEN=...] python3 scripts/orchestrate.py [--dry-run]
"""
import base64, json, os, signal, sys, threading, time, urllib.request, pathlib, datetime
import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs/benchmark.json").read_text())
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
KEY = os.environ.get("RUNPOD_API_KEY", "")
GQL = "https://api.runpod.io/graphql"
LEDGER = RES / "spend_ledger.json"
NOCACHE = {"Cache-Control": "no-cache"}  # RunPod proxy caches GETs; also add ?t= buster
DRY = "--dry-run" in sys.argv

def gql(query, variables=None):
    r = requests.post(GQL, json={"query": query, "variables": variables or {}},
                      headers={"Authorization": f"Bearer {KEY}"}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"GraphQL HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    if j.get("errors"):
        raise RuntimeError(f"GraphQL errors: {j['errors']}")
    return j["data"]

def log(*a):
    msg = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] " + " ".join(map(str, a))
    print(msg, flush=True)
    with open(RES / "orchestrator.log", "a") as f: f.write(msg + "\n")

def list_pods():
    return gql("query { myself { pods { id name desiredStatus costPerHr } } }")["myself"]["pods"]

def model_choice():
    hf = os.environ.get("HF_TOKEN")
    url = f"https://huggingface.co/{CFG['model_preferred']}/resolve/main/config.json"
    h = {"Authorization": f"Bearer {hf}"} if hf else {}
    ok = requests.get(url, headers=h, timeout=20, allow_redirects=False).status_code in (200, 302, 307)
    return (CFG["model_preferred"], hf) if ok else (CFG["model_fallback_ungated"], None)

def gpu_candidates():
    budget = CFG["spend_cap_usd"] - CFG["safety_margin_usd"]
    types = gql("query { gpuTypes { id communityPrice securePrice } }")["gpuTypes"]
    by = {t["id"]: t for t in types}; out = []
    for p in CFG["gpu_preference"]:
        t = by.get(p["gpuTypeId"])
        if not t: continue
        price = t["communityPrice"] if p["cloudType"] == "COMMUNITY" else t["securePrice"]
        if price and budget / price >= CFG["min_runtime_hours_for_gpu"]:
            out.append((p, price, budget / price))
    return out

def pick_gpu():
    budget = CFG["spend_cap_usd"] - CFG["safety_margin_usd"]
    types = gql("""query { gpuTypes { id communityPrice securePrice
                 lowestPrice(input:{gpuCount:1}){ uninterruptablePrice stockStatus } } }""")["gpuTypes"]
    by = {t["id"]: t for t in types}
    for p in CFG["gpu_preference"]:
        t = by.get(p["gpuTypeId"]);  # price per hr for chosen cloud
        if not t: continue
        price = t["communityPrice"] if p["cloudType"] == "COMMUNITY" else t["securePrice"]
        if not price: continue
        hours = budget / price
        if hours >= CFG["min_runtime_hours_for_gpu"]:
            return p, price, hours
    raise RuntimeError("No GPU fits the budget")

def main():
    if not KEY: sys.exit("RUNPOD_API_KEY missing")
    # ---- preflight: auth must work BEFORE anything is created ----
    me = gql("query { myself { id clientBalance currentSpendPerHr pods { id } } }")["myself"]
    log("auth ok; balance", me["clientBalance"], "existing pods", [p["id"] for p in me["pods"]])
    pre_existing = {p["id"] for p in me["pods"]}
    model, hf = model_choice(); log("model", model, "(HF token used)" if hf else "")
    cands = gpu_candidates()
    for gpu, price, hours in cands:
        log(f"candidate {gpu['gpuTypeId']} {gpu['cloudType']} ${price}/hr -> max {hours:.2f} h")
    if DRY: log("dry run; not creating pod"); return

    script = base64.b64encode((ROOT / "scripts/run_on_pod.sh").read_bytes()).decode()
    gpu, price, hours = cands[0]; max_s = int(hours * 3600)
    env = {"MODEL": model, "INPUT_LEN": CFG["input_len"], "OUTPUT_LEN": CFG["output_len"], "SEED": CFG["seed"],
           "MAX_MODEL_LEN": CFG["max_model_len"], "CONCS": " ".join(map(str, CFG["concurrencies"])),
           "MAX_SECONDS": max_s - 120, "SCRIPT_B64": script}
    if hf: env["HF_TOKEN"] = hf
    inp = {"cloudType": gpu["cloudType"], "gpuCount": 1, "gpuTypeId": gpu["gpuTypeId"],
           "name": "vllm-vs-sglang-bench", "imageName": CFG["image"], "containerDiskInGb": CFG["container_disk_gb"],
           "volumeInGb": 0, "ports": "8000/http", "supportPublicIp": False,
           "allowedCudaVersions": ["12.8", "12.9", "13.0", "13.1", "13.2", "13.3", "13.4"],
           "dockerArgs": "bash -c 'echo $SCRIPT_B64 | base64 -d > /run.sh && bash /run.sh'",
           "env": [{"key": k, "value": str(v)} for k, v in env.items()]}
    pod_id, t0, rate = None, None, price
    stop = threading.Event()

    def terminate(reason):
        if pod_id:
            for i in range(5):
                try:
                    gql("mutation($i:PodTerminateInput!){ podTerminate(input:$i) }", {"i": {"podId": pod_id}})
                    log("TERMINATED", pod_id, "reason:", reason); return
                except Exception as e:
                    log("terminate retry", i, e); time.sleep(5)

    def watchdog():
        if not stop.wait(max_s):
            log("WATCHDOG fired"); terminate("watchdog")
            os.kill(os.getpid(), signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        d = None
        for gpu, price, hours in cands:
            max_s = int(hours * 3600)
            inp.update(gpuTypeId=gpu["gpuTypeId"], cloudType=gpu["cloudType"])
            for e in inp["env"]:
                if e["key"] == "MAX_SECONDS": e["value"] = str(max_s - 120)
            try:
                d = gql("mutation($i:PodFindAndDeployOnDemandInput){ podFindAndDeployOnDemand(input:$i){ id costPerHr machineId } }",
                        {"i": inp})["podFindAndDeployOnDemand"]
                if d and d.get("id"): break
            except Exception as e:
                log("deploy failed on", gpu["gpuTypeId"], str(e)[:200]); d = None
        if not d: raise RuntimeError("could not deploy on any candidate GPU")
        pod_id, t0, rate = d["id"], time.time(), float(d["costPerHr"] or price)
        max_s = min(max_s, int((CFG["spend_cap_usd"] - CFG["safety_margin_usd"]) / rate * 3600))
        log("created pod", pod_id, "gpu", inp["gpuTypeId"], "rate", rate, "max_s", max_s)
        # independent detached watchdog process: survives if this process dies
        import subprocess
        subprocess.Popen([sys.executable, str(ROOT / "scripts/watchdog.py"), pod_id, str(max_s)],
                         start_new_session=True, stdout=open(RES / "watchdog.log", "a"), stderr=subprocess.STDOUT)
        LEDGER.write_text(json.dumps({"pod_id": pod_id, "rate": rate, "start": t0}))
        threading.Thread(target=watchdog, daemon=True).start()
        base = f"https://{pod_id}-8000.proxy.runpod.net"
        last, t_change, booted = "", time.time(), False
        while True:
            time.sleep(30)
            if not booted and time.time() - t0 > 20 * 60: raise RuntimeError("pod never served STATUS within 20 min")
            if booted and time.time() - t_change > 30 * 60: raise RuntimeError("no progress for 30 min")
            try:
                rr = requests.get(f"{base}/STATUS?t={time.time()}", timeout=15, headers=NOCACHE)
                if rr.status_code != 200: continue
                st = rr.text
            except Exception: continue
            if st != last: log("STATUS:\n" + st); last, t_change, booted = st, time.time(), True
            try:
                pl = requests.get(f"{base}/pod.log?t={time.time()}", timeout=15, headers=NOCACHE).text.splitlines()[-1:]
                log("pod.log tail:", pl)
            except Exception: pass
            if "ALL_DONE" in st or "SELF-DESTRUCT" in st: break
        # fetch everything listed in directory index
        import re
        for sub in ["", "raw/"]:
            idx = requests.get(f"{base}/{sub}?t={time.time()}", timeout=15, headers=NOCACHE).text
            for name in re.findall(r'href="([^"/?]+)"', idx):
                (RES / "pod" / sub).mkdir(parents=True, exist_ok=True)
                (RES / "pod" / sub / name).write_bytes(requests.get(f"{base}/{sub}{name}?t={time.time()}", timeout=60, headers=NOCACHE).content)
        log("fetched results")
    finally:
        stop.set(); terminate("finally")
        if t0:
            secs = time.time() - t0
            spend = {"pod_id": pod_id, "rate_usd_hr": rate, "seconds": round(secs),
                     "est_spend_usd": round(rate * secs / 3600, 3)}
            LEDGER.write_text(json.dumps(spend, indent=1)); log("spend", spend)
        time.sleep(10)
        pods = list_pods()
        ours = [p for p in pods if p["id"] == pod_id or p["name"] == "vllm-vs-sglang-bench"]
        (RES / "termination_verification.json").write_text(json.dumps({"all_pods": pods, "pods_from_this_run": ours}, indent=1))
        log("VERIFY pods on account:", pods, "| from this run:", ours)

if __name__ == "__main__":
    main()
