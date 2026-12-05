#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  w2|w3) variant="$1" ;;
  *) printf '请指定当前运行的服务分支 w2 或 w3\n' >&2; exit 1 ;;
esac

: "${MODEL_DIR:?Set MODEL_DIR to the local tokenizer directory}"
RESULTS_DIR=${RESULTS_DIR:-runs/service_ab}
BASE_URL=${BASE_URL:-http://127.0.0.1:18080}
if ! VLLM_BIN=$(command -v -- "${VLLM_BIN:-vllm}"); then
  printf '找不到 vllm，请激活服务环境或设置 VLLM_BIN。\n' >&2
  exit 1
fi
export PATH="$(cd -- "$(dirname -- "$VLLM_BIN")" && pwd):$PATH"
export HF_HUB_OFFLINE=1
curl -fsS "${BASE_URL%/}/health"
mkdir -p "$RESULTS_DIR"

for round in 01 02 03; do
  "$VLLM_BIN" bench serve \
    --backend vllm \
    --base-url "${BASE_URL%/}" \
    --endpoint /v1/completions \
    --model qwen25-w4lab \
    --tokenizer "$MODEL_DIR" \
    --dataset-name random \
    --random-input-len 128 \
    --random-output-len 128 \
    --random-range-ratio 0.0 \
    --num-prompts 100 \
    --num-warmups 10 \
    --max-concurrency 1 \
    --request-rate inf \
    --seed 42 \
    --temperature 0 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,itl \
    --metric-percentiles 50,95,99 \
    --save-result \
    --result-dir "$RESULTS_DIR" \
    --result-filename "${variant}_r${round}.json"
done
