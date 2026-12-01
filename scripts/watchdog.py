#!/usr/bin/env python3
"""Detached hard watchdog: sleeps max_s then terminates the pod no matter what. Usage: watchdog.py POD_ID MAX_SECONDS"""
import os, sys, time, requests, datetime
pod, max_s = sys.argv[1], int(sys.argv[2])
print(datetime.datetime.now().isoformat(), "watchdog armed", pod, max_s, flush=True)
time.sleep(max_s)
for i in range(10):
    try:
        r = requests.post("https://api.runpod.io/graphql", headers={"Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"},
            json={"query": "mutation($i:PodTerminateInput!){ podTerminate(input:$i) }", "variables": {"i": {"podId": pod}}}, timeout=30)
        print(datetime.datetime.now().isoformat(), "terminate", r.status_code, r.text[:200], flush=True)
        if r.status_code == 200: break
    except Exception as e: print("err", e, flush=True)
    time.sleep(10)
