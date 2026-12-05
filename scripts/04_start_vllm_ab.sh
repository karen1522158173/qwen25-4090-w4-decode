#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  w2|w3) export W4_DECODE_VARIANT="$1" ;;
  *) printf '启动时指定 w2 或 w3\n' >&2; exit 1 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to the local Qwen checkpoint directory}"
export W4_WEIGHT_PATH="${WEIGHT_PATH:?Set WEIGHT_PATH to the calibrated D safetensors file}"
[[ -d "$MODEL_DIR" && -s "$W4_WEIGHT_PATH" ]] || { echo "Missing model or weights" >&2; exit 1; }
if ! VLLM_BIN=$(command -v -- "${VLLM_BIN:-vllm}"); then
  printf '找不到 vllm，请激活服务环境或设置 VLLM_BIN。\n' >&2
  exit 1
fi
export PATH="$(cd -- "$(dirname -- "$VLLM_BIN")" && pwd):$PATH"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18080}
export HF_HUB_OFFLINE=1
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTHONPATH="${root}/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$VLLM_BIN" serve \
  "$MODEL_DIR" \
  --served-model-name qwen25-w4lab \
  --host "$HOST" --port "$PORT" \
  --dtype float16 --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 1024 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --kv-cache-dtype auto \
  --kv-cache-memory-bytes 1073741824 \
  --generation-config vllm \
  --worker-cls w4_decode.worker.W4DecodeWorker \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}'
