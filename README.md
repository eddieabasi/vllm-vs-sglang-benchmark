# vLLM vs SGLang serving benchmark: Qwen2.5-7B-Instruct on 1x A100 SXM 80GB (RunPod)

Run 2026-12-01, 16:38–17:23 WAT (UTC+1). Hard cap $5. **Actual pod spend ≈ $1.50.** All pods were terminated and verified gone.

This repository has the setup, scripts, raw results, and charts from that run, so they can be reproduced and cited (including from a LinkedIn article).

## Setup
| | |
|---|---|
| Hardware | 1x NVIDIA A100-SXM4-80GB (81920 MiB), driver 595.112.07, RunPod **Secure Cloud** at **$2.19/hr** |
| Why not H100 | Community H100 ($2.69/hr) and every Community A100/L40S returned "no instances available"; Secure H100 ($4.39/hr) left <1 h under the cap |
| Model | **Qwen/Qwen2.5-7B-Instruct** (substitute: Llama-3.1-8B-Instruct is gated and no HF_TOKEN was available) |
| vLLM | **0.34.0** (torch 2.14.0+cu130), pip/uv venv, V1 engine, FLASH_ATTN attention, prefix caching ON (default) |
| SGLang | **1.0.0** (torch 2.14.1+cu130, flashinfer 0.7.4) from the official image `lmsysorg/sglang:v1.0.0-cu130`, FlashInfer attention, RadixAttention ON (default), chunked_prefill 8192, mem_fraction_static 0.83 |
| Common | bf16, max context 4096, port 30000, otherwise engine defaults; both ran sequentially on the **same pod** |
| Client | `vllm bench serve --backend openai --endpoint /v1/completions` (same client for both engines), random dataset, **512 in / 256 out** (`--ignore-eos`), seed 42, request-rate inf, `--max-concurrency` 1/4/16/64 with 32/64/160/320 prompts, a 16-request warmup per engine (not recorded). Client ran on the same pod. |
| Prefix cache | Random prompts: vLLM logged 0.0% hit rate; SGLang logged `#cached-token: 0` |

## Results (attempt 2, pod `msb63ad52hdbam`)
$/1M output tok = $2.19/hr ÷ (output tok/s × 3600) × 1e6, assuming the GPU stays saturated at that concurrency.

| engine | conc | out tok/s | req/s | TTFT mean | TTFT p50 | TTFT p99 | TPOT mean | TPOT p50 | TPOT p99 | ITL p99 | $/1M out tok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | 1 | 95.0 | 0.37 | 51.7 | 51.3 | 58.1 | 10.36 | 10.35 | 10.38 | 10.7 | 6.40 |
| SGLang | 1 | 97.9 | 0.38 | 55.8 | 49.7 | 137.7 | 10.03 | 10.03 | 10.05 | 10.7 | 6.21 |
| vLLM | 4 | 374.3 | 1.46 | 87.9 | 65.8 | 150.2 | 10.38 | 10.34 | 10.65 | 10.8 | 1.63 |
| SGLang | 4 | 382.2 | 1.49 | 94.6 | 77.5 | 168.4 | 10.13 | 10.07 | 10.42 | 10.5 | 1.59 |
| vLLM | 16 | 1295.5 | 5.06 | 196.2 | 171.8 | 503.9 | 11.62 | 11.49 | 12.66 | 19.9 | 0.47 |
| SGLang | 16 | 1305.0 | 5.10 | 253.9 | 170.5 | 498.0 | 11.30 | 10.98 | 12.46 | 13.3 | 0.47 |
| vLLM | 64 | 3413.4 | 13.33 | 400.4 | 384.6 | 1121.0 | 17.16 | 17.59 | 21.13 | 125.0 | 0.18 |
| SGLang | 64 | 3507.1 | 13.70 | 648.3 | 298.4 | 1848.9 | 15.73 | 14.64 | 20.64 | 24.5 | 0.17 |

All latencies in ms. Raw: `results/pod/raw/*.json`; table: `results/summary.csv`.

![Throughput vs concurrency](charts/throughput_vs_concurrency.svg)

![Time to first token (p50) vs concurrency](charts/ttft_vs_concurrency.svg)

![Time per output token (p50) vs concurrency](charts/tpot_vs_concurrency.svg)

## Findings
1. **Throughput is a tie within noise.** SGLang is 1–3% ahead at every concurrency (3507 vs 3413 tok/s at c=64), and cost per 1M output tokens is identical within a cent ($0.17 vs $0.18 at c=64). vLLM's own run-to-run spread across two pods was up to 3% (`results/vllm_repeatability_attempt1_vs_attempt2.csv`), so this gap isn't meaningful.
2. **SGLang decodes more smoothly at high load.** At c=64, SGLang TPOT p50 is 14.6 vs 17.6 ms (~17% lower), and ITL p99 is 24.5 vs 125 ms. vLLM shows occasional ~100+ ms decode stalls, likely because new prefills (chunked prefill) get mixed into decode steps. vLLM's TPOT reproduced across both pods (17.25 / 17.59 ms), so this gap looks real.
3. **vLLM has better TTFT tails at high load.** At c=64, vLLM TTFT mean/p99 is 400/1121 ms vs SGLang's 648/1849 ms, though SGLang has the better median (298 vs 385 ms). Each engine favours a different side: vLLM admits new requests faster, SGLang protects in-flight decode. Note that TTFT p50 moved 20–30% between the two vLLM runs, so TTFT differences under ~30% aren't reliable here.

## Caveats
- One run per point, ~1–5 min each, on one pod and one GPU type (A100, not H100). Different hardware could change the ranking.
- Synthetic random prompts with fixed 512/256 lengths and `--ignore-eos`: no prefix reuse (which would favour SGLang's RadixAttention), no realistic output-length spread.
- Engine defaults only, no tuning. The engines are not configured identically (e.g. memory fraction, chunked-prefill size, scheduler policy, CUDA-graph settings).
- Packaging differs: vLLM was pip-installed into a venv on the SGLang image; SGLang used its official image's install. vLLM chose FLASH_ATTN attention and FlashInfer sampling.
- Sampling: this `vllm bench serve` version no longer forces temperature 0, so server defaults were used for both.
- $/1M tokens counts only GPU time at a saturated steady state. It excludes boot, image pull, and idle time.

## What ran / what failed (honest log)
- **Attempt 1** (pod `54vw95awoqsyhl`, A100 SXM Secure, $2.19/hr, 843 s ≈ **$0.513**): image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1`. vLLM sweep completed; results archived in `results/attempt1_pod_54vw95awoqsyhl/`, used only for the repeatability check. **SGLang 1.0.0 (pip) crashed at startup**: FlashInfer JIT needed `ninja` and a CUDA 13 toolchain the image lacked. I terminated the pod early.
- **Attempt 2** (pod `msb63ad52hdbam`, same GPU type and price, 1614 s ≈ **$0.982**): switched to the official SGLang image. That took an ~11 min image pull (billed). Both sweeps completed. Reported results come from this attempt.
- First-run fixes made along the way:
  - A CUDA allow-list in the deploy request matched no hosts, because hosts report CUDA 13.2. It now allows 12.8–13.4.
  - Community Cloud was out of stock, so the GPU list now falls back to Secure Cloud.
  - The RunPod HTTP proxy cached GET responses, which left status polling stale. Requests now use `?t=` cache-busting plus a no-cache header.
  - SGLang now comes from its official image.
  - Termination verification now matches this run's pod ID and name. Another task's pod was on the account during attempt 1.

## Spend & teardown
- Pod spend, from rate × wall-clock: $0.513 + $0.982 = **$1.495** (`results/attempt1_pod_54vw95awoqsyhl/spend_ledger.json`, `results/spend_ledger.json`).
- The account balance went from $15.00 to $13.37 (−$1.63). The extra ~$0.14 is consistent with another task's pod (`ai-coding-infra-demo`, $0.59/hr) that was running on the same account during attempt 1. `runpodctl billing pods` returned `[]` (not populated yet).
- Safety layers: try/finally `podTerminate`, a detached box-side watchdog process (`scripts/watchdog.py`) set to the max runtime, and an in-pod self-destruct timer.
- Verification after teardown (`results/final_verification_api.json`): `{"myself":{"clientBalance":13.37,"currentSpendPerHr":0,"pods":[]},"a":null,"b":null}`. Zero pods on the account; both bench pod IDs return null.

## Reproduce
```
export RUNPOD_API_KEY=...            # read/write key
python3 scripts/orchestrate.py --dry-run   # auth + GPU candidates + max runtime only
python3 scripts/orchestrate.py             # deploy, run, fetch to results/pod/, terminate, verify
python3 scripts/analyze.py                 # results/summary.csv + charts/*.{png,svg}
```
Knobs: `configs/benchmark.json`. If a run's status polling stalls: `python3 scripts/fetch_results.py <POD_ID>`.

`spend_cap_usd` in `configs/benchmark.json` is reset to **5.00** for a fresh run (this published run used a temporary remaining cap of 4.45 after attempt 1 had already spent $0.51 of the $5 cap).

## License
MIT. See [LICENSE](LICENSE).
