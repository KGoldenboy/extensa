#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTENSA_BIN="${EXTENSA_BIN:-${SCRIPT_DIR}/build/extensa}"
MODEL_DIR="${MODEL_DIR:-/home/arco/apps/qwen4-nvme/extensa/qwen4-35b-a3b-nvfp4}"
DFLASH_DIR="${DFLASH_DIR:-/home/arco/apps/qwen4-nvme/extensa/qwen4-35b-a3b-dflash2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-131072}"
IDLE_SLEEP="${IDLE_SLEEP:-300}"

# Guard against overlapping heavy GPU processes on 8 GiB Pascal GTX 1080
CHECK_GPU_SCRIPT="/home/arco/apps/sm61-ai-stack/scripts/check_gpu_free.sh"
if [[ -x "${CHECK_GPU_SCRIPT}" ]]; then
    "${CHECK_GPU_SCRIPT}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
    if [[ -n "${used_mib}" && "${used_mib}" -gt 512 ]]; then
        echo "[run_extensa] ERROR: GPU VRAM already in use (${used_mib} MiB > 512 MiB); stop other GPU services first." >&2
        exit 1
    fi
fi

export LD_LIBRARY_PATH="/home/arco/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EXTENSA_CPU_THREADS="${EXTENSA_CPU_THREADS:-4}"
# Keep 4 KiB pinned pages by default at 128K ctx so spilled host KV pages pin cleanly on 31 GiB RAM;
# set EXTENSA_DISABLE_THP_PIN=0 to enable 2 MiB THP when running smaller contexts.
export EXTENSA_DISABLE_THP_PIN="${EXTENSA_DISABLE_THP_PIN:-1}"

if [[ ! -x "${EXTENSA_BIN}" ]]; then
    echo "[run_extensa] ERROR: binary not found at ${EXTENSA_BIN}. Build with ninja first." >&2
    exit 1
fi

ARGS=(
    serve "${MODEL_DIR}"
    --host "${HOST}"
    --port "${PORT}"
    --ctx "${CTX}"
    --idle-sleep "${IDLE_SLEEP}"
)

if [[ -n "${DFLASH_DIR}" && -d "${DFLASH_DIR}" ]]; then
    ARGS+=(--dflash "${DFLASH_DIR}")
fi

exec "${EXTENSA_BIN}" "${ARGS[@]}" "$@"
