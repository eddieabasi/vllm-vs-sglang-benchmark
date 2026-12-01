#!/usr/bin/env python3
"""Manual cache-busted fetch of /results from a running pod. Usage: fetch_results.py POD_ID"""
import re, sys, time, pathlib, requests
pod = sys.argv[1]; base = f"https://{pod}-8000.proxy.runpod.net"
out = pathlib.Path(__file__).resolve().parent.parent / "results/pod"
for sub in ["", "raw/"]:
    idx = requests.get(f"{base}/{sub}?t={time.time()}", timeout=15).text
    for name in re.findall(r'href="([^"/?]+)"', idx):
        (out / sub).mkdir(parents=True, exist_ok=True)
        (out / sub / name).write_bytes(requests.get(f"{base}/{sub}{name}?t={time.time()}", timeout=60).content)
        print("got", sub + name)
