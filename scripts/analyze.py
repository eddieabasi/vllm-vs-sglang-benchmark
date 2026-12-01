#!/usr/bin/env python3
"""Parse results/pod/raw/{engine}_c{N}.json (vllm bench serve output) -> results/summary.csv + charts/*.png.
Cost per 1M output tokens uses the actual pod $/hr from results/spend_ledger.json."""
import json, pathlib, re, sys
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent
raw = sorted((ROOT / "results/pod/raw").glob("*_c*.json"))
if not raw: sys.exit("no raw results found - benchmark has not produced data")
rate = json.loads((ROOT / "results/spend_ledger.json").read_text())["rate_usd_hr"]
rows = []
for f in raw:
    eng, c = re.match(r"(\w+?)_c(\d+)\.json", f.name).groups(); d = json.loads(f.read_text())
    rows.append({"engine": eng, "concurrency": int(c), "completed": d.get("completed"),
        "ttft_mean_ms": d["mean_ttft_ms"], "ttft_p50_ms": d["median_ttft_ms"], "ttft_p99_ms": d["p99_ttft_ms"],
        "tpot_mean_ms": d["mean_tpot_ms"], "tpot_p50_ms": d["median_tpot_ms"], "tpot_p99_ms": d["p99_tpot_ms"],
        "itl_mean_ms": d["mean_itl_ms"], "itl_p99_ms": d["p99_itl_ms"],
        "output_tok_s": d["output_throughput"], "req_s": d["request_throughput"],
        "usd_per_1M_output_tok": rate / (d["output_throughput"] * 3600) * 1e6})
df = pd.DataFrame(rows).sort_values(["engine", "concurrency"])
df.to_csv(ROOT / "results/summary.csv", index=False)
print(df.round(2).to_markdown(index=False))
for col, title, fn in [("output_tok_s", "Output throughput (tok/s)", "throughput_vs_concurrency.png"),
                       ("ttft_p50_ms", "TTFT p50 (ms)", "ttft_vs_concurrency.png"),
                       ("tpot_p50_ms", "TPOT p50 (ms)", "tpot_vs_concurrency.png")]:
    plt.figure(figsize=(6, 4))
    for eng, g in df.groupby("engine"): plt.plot(g.concurrency, g[col], marker="o", label=eng)
    plt.xscale("log", base=2); plt.xlabel("concurrency"); plt.ylabel(title); plt.title(title + " vs concurrency")
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    out = ROOT / "charts" / fn
    plt.savefig(out, dpi=120)
    plt.savefig(out.with_suffix(".svg"))
    plt.close()
