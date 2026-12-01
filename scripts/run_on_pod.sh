#!/usr/bin/env bash
# Runs INSIDE the RunPod pod. Installs both engines in separate venvs, benchmarks
# each sequentially with the same client (vllm bench serve, OpenAI completions backend),
# and serves /results over HTTP on :8000 so the orchestrator can pull them.
set -uo pipefail
R=/results; mkdir -p $R; exec > >(tee -a $R/pod.log) 2>&1
cd $R && nohup python3 -m http.server 8000 >/dev/null 2>&1 &
echo "start $(date -u +%FT%TZ)" > $R/STATUS

# --- in-pod self-destruct (second watchdog, independent of the box) ---
if [ -n "${MAX_SECONDS:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  ( sleep "$MAX_SECONDS"; echo "SELF-DESTRUCT $(date -u)" >> $R/STATUS
    pip install -q runpod >/dev/null 2>&1 || pip install -q --break-system-packages runpod >/dev/null 2>&1
    python3 -c "import runpod,os; runpod.api_key=os.environ['RUNPOD_API_KEY']; runpod.terminate_pod(os.environ['RUNPOD_POD_ID'])" ) &
fi

MODEL=${MODEL:?}; IN=${INPUT_LEN:-512}; OUT=${OUTPUT_LEN:-256}; SEED=${SEED:-42}
MAXLEN=${MAX_MODEL_LEN:-4096}; CONCS=${CONCS:-"1 4 16 64"}
declare -A NP=( [1]=32 [4]=64 [16]=160 [32]=192 [64]=320 [128]=512 )

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > $R/gpu.csv
pip install -q uv 2>/dev/null || pip install -q --break-system-packages uv
uv venv -q /opt/vllm  --python 3.11 && VIRTUAL_ENV=/opt/vllm  uv pip install -q vllm   || { echo FAIL_VLLM_INSTALL >> $R/STATUS; }
# SGLang: prefer the official image's system install (ships FlashInfer kernels, ninja, CUDA toolkit);
# fall back to a pip venv if the image doesn't have it.
if python3 -c "import sglang" 2>/dev/null; then SGPY=python3; echo "sglang from image" > $R/sglang_source.txt
else uv venv -q /opt/sglang --python 3.11 && VIRTUAL_ENV=/opt/sglang uv pip install -q "sglang[all]" ninja || echo FAIL_SGLANG_INSTALL >> $R/STATUS
     SGPY=/opt/sglang/bin/python; export PATH=/opt/sglang/bin:$PATH; echo "sglang from pip venv" > $R/sglang_source.txt; fi
/opt/vllm/bin/python -c "import vllm,torch;print(vllm.__version__,torch.__version__)"  > $R/vllm_version.txt 2>&1
$SGPY -c "import sglang,torch,flashinfer;print(sglang.__version__,torch.__version__,'flashinfer',flashinfer.__version__)" > $R/sglang_version.txt 2>&1
(nvcc --version | tail -2; which ninja) > $R/toolchain.txt 2>&1

/opt/vllm/bin/huggingface-cli download "$MODEL" --local-dir /models/m --exclude "*.pth" "original/*" || /opt/vllm/bin/hf download "$MODEL" --local-dir /models/m
echo "installed+downloaded $(date -u +%FT%TZ)" >> $R/STATUS

wait_up() { for i in $(seq 1 180); do curl -sf localhost:30000/v1/models >/dev/null && return 0; sleep 5; done; return 1; }

for ENGINE in vllm sglang; do
  if [ $ENGINE = vllm ]; then
    /opt/vllm/bin/vllm serve /models/m --served-model-name bench --dtype bfloat16 \
      --max-model-len $MAXLEN --port 30000 --seed $SEED > $R/server_vllm.log 2>&1 &
  else
    $SGPY -m sglang.launch_server --model-path /models/m --served-model-name bench \
      --dtype bfloat16 --context-length $MAXLEN --port 30000 --random-seed $SEED > $R/server_sglang.log 2>&1 &
  fi
  SPID=$!
  if ! wait_up; then echo "FAIL_${ENGINE}_START" >> $R/STATUS; kill $SPID; sleep 10; continue; fi
  # warmup (not recorded)
  /opt/vllm/bin/vllm bench serve --backend openai --base-url http://localhost:30000 --endpoint /v1/completions \
    --model bench --tokenizer /models/m --dataset-name random --random-input-len $IN --random-output-len $OUT \
    --ignore-eos --num-prompts 16 --max-concurrency 16 --seed 7 >/dev/null 2>&1
  for C in $CONCS; do
    /opt/vllm/bin/vllm bench serve --backend openai --base-url http://localhost:30000 --endpoint /v1/completions \
      --model bench --tokenizer /models/m --dataset-name random --random-input-len $IN --random-output-len $OUT \
      --ignore-eos --num-prompts ${NP[$C]:-$((C*5))} --max-concurrency $C --request-rate inf --seed $SEED \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      --save-result --result-dir $R/raw --result-filename ${ENGINE}_c${C}.json \
      > $R/bench_${ENGINE}_c${C}.log 2>&1 || echo "FAIL_${ENGINE}_c${C}" >> $R/STATUS
    echo "done ${ENGINE} c${C} $(date -u +%FT%TZ)" >> $R/STATUS
  done
  kill $SPID; sleep 15; pkill -f "sglang|vllm serve" ; sleep 5
done
echo "ALL_DONE $(date -u +%FT%TZ)" >> $R/STATUS
sleep infinity
