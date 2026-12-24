#!/usr/bin/env bash
# Strictly Single-GPU Auto-Queue + Shared vLLM Server (BF16 + Prefix Caching + Continuous Batching)
# + 6-8 Lightweight Concurrent LIBERO Simulation Workers for Full 4x4 LIBERO-PRO (16 Suites, 160 Tasks).
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LIBERO_PRO_SRC="${LIBERO_PRO_SRC:?Set LIBERO_PRO_SRC to your LIBERO-PRO repo path}"
LIBERO_PRO_DATA="${LIBERO_PRO_DATA:-${PROJECT_ROOT}/data/libero_pro_5x4}"
if [[ ! -d "${LIBERO_PRO_DATA}/bddl_files" ]]; then
  LIBERO_PRO_DATA="${LIBERO_PRO_DATA}"
fi
LIBERO_PY="${LIBERO_PY:-python}"
VLLM_BIN="${VLLM_BIN:-vllm}"
AOGRASP_NPZ="${AOGRASP_NPZ:-}"
QWEN27B="${MODEL_PATH:?Set MODEL_PATH to your local Qwen VLM weights directory}"
ICL_DIR="${PROJECT_ROOT}/assets/icl_synthetic"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/vllm_4x4_pro}"
RUN_PREFIX="${RUN_PREFIX:-parallax_libero_pro}"
ACTIVE_VIEW_FLAG="${ACTIVE_VIEW_FLAG:---active-view}"
SUITES_CSV="${SUITES_CSV:-}"
INIT_INDICES="${INIT_INDICES:-0}"
SHARD_MODE="${SHARD_MODE:-suite}"
VERIFY_REPLAY="${VERIFY_REPLAY:-1}"
SAVE_BOARDS="${SAVE_BOARDS:-1}"
SINGLE_MAX_STEPS="${SINGLE_MAX_STEPS:-620}"
LONG_MAX_STEPS="${LONG_MAX_STEPS:-1150}"
EXTRA_EVAL_FLAGS="${EXTRA_EVAL_FLAGS:-}"
mkdir -p "${LOG_DIR}"

WORKERS="${WORKERS:-7}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
PORT="${VLLM_PORT:-8173}"
SERVED_MODEL="${SERVED_MODEL:-qwen38-27b}"
if [[ -z "${LIMIT_MM_JSON:-}" ]]; then LIMIT_MM_JSON='{"image":4,"video":0}'; fi
MAX_MODEL_LEN="${MAX_MODEL_LEN:-12288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-24}"
TARGET_GPU_IDX="${TARGET_GPU_IDX:-}"
QUANTIZATION="${QUANTIZATION:-none}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.86}"
MIN_FREE_MIB="${MIN_FREE_MIB:-72000}"
MAX_USED_MIB="${MAX_USED_MIB:-2500}"
ALLOW_SHARED_GPU="${ALLOW_SHARED_GPU:-0}"
POLL_SEC="${POLL_SEC:-30}"

export PYTHONDONTWRITEBYTECODE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_ROOT}/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${PROJECT_ROOT}/cache/cuda}"
export VLLM_CACHE_ROOT="${PROJECT_ROOT}/cache/vllm"
export LIBERO_CONFIG_PATH="${PROJECT_ROOT}/.libero_pro_config"
PY312_INC_ROOT="${PROJECT_ROOT}/cache/py312_dev/root/usr/include"
if [[ -d "${PY312_INC_ROOT}/python3.12" ]]; then
  export C_INCLUDE_PATH="${PY312_INC_ROOT}/python3.12:${PY312_INC_ROOT}:${C_INCLUDE_PATH:-}"
  export CPLUS_INCLUDE_PATH="${C_INCLUDE_PATH}"
fi
mkdir -p "${VLLM_CACHE_ROOT}"

# Prevent duplicate queue daemons
exec 9>"${LOG_DIR}/queue.lock"
if ! flock -n 9; then
  echo "[queue] Another single-GPU vLLM 4x4 queue is already active. Exiting."
  exit 0
fi

VLLM_PID=""
cleanup() {
  local rc=$?
  echo "[cleanup] Stopping vLLM server (PID=${VLLM_PID:-none}) at $(date)..."
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${VLLM_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${VLLM_PID}" 2>/dev/null || true
  fi
  echo "[cleanup] Done (exit=${rc}) at $(date)."
}
trap cleanup EXIT INT TERM

pick_free_single_gpu() {
  # Strictly pick ONE single GPU meeting free VRAM budget
  while IFS=, read -r idx uuid used free util; do
    idx=$(echo "$idx" | xargs)
    uuid=$(echo "$uuid" | xargs)
    used=$(echo "$used" | xargs)
    free=$(echo "$free" | xargs)
    if [[ -n "${TARGET_GPU_IDX}" && "${idx}" != "${TARGET_GPU_IDX}" ]]; then
      continue
    fi
    if [[ "${free}" -ge "${MIN_FREE_MIB}" ]]; then
      if [[ "${ALLOW_SHARED_GPU}" == "1" ]]; then
        echo "${idx},${uuid},${used},${free}"
        return 0
      elif [[ "${used}" -le "${MAX_USED_MIB}" ]]; then
        local nprocs
        nprocs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "${uuid}" || true)
        if [[ "${nprocs}" -eq 0 ]]; then
          echo "${idx},${uuid},${used},${free}"
          return 0
        fi
      fi
    fi
  done < <(nvidia-smi --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
  return 1
}

echo "=== SINGLE-GPU QUEUE STARTED $(date) (need 1 idle 80G GPU: free>=${MIN_FREE_MIB}MiB, used<=${MAX_USED_MIB}MiB, 0 procs) ==="
CHOSEN=""
while true; do
  if CHOSEN=$(pick_free_single_gpu); then
    break
  fi
  echo "[queue $(date +%H:%M:%S)] All 4 GPUs busy; sleeping ${POLL_SEC}s..."
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
  sleep "${POLL_SEC}"
done

IFS=, read -r GPU_IDX GPU_UUID GPU_USED GPU_FREE <<< "${CHOSEN}"
echo "=== ACQUIRED IDLE SINGLE GPU ${GPU_IDX} (${GPU_UUID}, used=${GPU_USED}MiB, free=${GPU_FREE}MiB) at $(date) ==="

# Bind strictly to ONE GPU (never multi-GPU!): PCI_BUS_ID ensures integer index matches nvidia-smi.
# Map PCI Bus ID -> sorted /dev/dri/by-path/pci-*-render index so MuJoCo EGL lands on the EXACT same GPU!
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
resolve_egl_device_id() {
  local target_idx="$1"
  local pci_raw pci_norm
  pci_raw=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F, -v idx="${target_idx}" '$1+0==idx {gsub(/^[ \t]+|[ \t]+$/,"",$2); print tolower($2)}')
  # Normalize 00000000:41:00.0 -> 0000:41:00.0
  pci_norm="${pci_raw#0000}"
  python3 - "${pci_norm}" <<'PY'
import os, sys, glob
target_pci = sys.argv[1]
nodes = []
for p in glob.glob("/dev/dri/by-path/pci-*-render"):
    real = os.path.basename(os.path.realpath(p))
    # renderD128 -> 128
    num = int("".join(c for c in real if c.isdigit()) or "0")
    nodes.append((num, os.path.basename(p)))
nodes.sort()
for egl_idx, (_, name) in enumerate(nodes):
    if target_pci in name.lower():
        print(egl_idx)
        sys.exit(0)
sys.exit(1)
PY
}
EGL_ID=$(resolve_egl_device_id "${GPU_IDX}" || echo "${GPU_IDX}")
export MUJOCO_EGL_DEVICE_ID="${EGL_ID}"
echo "=== GPU ${GPU_IDX} verified mapping: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID} ==="

start_vllm() {
  local extra_flags=("$@")
  if [[ -n "${EXTRA_VLLM_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    extra_flags+=(${EXTRA_VLLM_FLAGS})
  fi
  local quant_flags=()
  if [[ "${QUANTIZATION}" == "bitsandbytes" ]]; then
    quant_flags+=(--quantization bitsandbytes --load-format bitsandbytes)
  elif [[ "${QUANTIZATION}" != "none" && -n "${QUANTIZATION}" ]]; then
    quant_flags+=(--quantization "${QUANTIZATION}")
  fi
  local vllm_pypath="${PYTHONPATH:-}"
  if [[ "${QUANTIZATION}" == "bitsandbytes" && -d "${PROJECT_ROOT}/cache/bnb_only" ]]; then
    vllm_pypath="${PROJECT_ROOT}/cache/bnb_only:${vllm_pypath}"
  fi
  echo "[vllm] Launching on GPU ${GPU_IDX} (port ${PORT}, quant=${QUANTIZATION}, util=${GPU_MEM_UTIL}) with flags: ${extra_flags[*]}"
  PYTHONPATH="${vllm_pypath}" "${VLLM_BIN}" serve "${QWEN27B}" \
    --served-model-name "${SERVED_MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens 16384 \
    --limit-mm-per-prompt "${LIMIT_MM_JSON}" \
    "${quant_flags[@]}" \
    "${extra_flags[@]}" \
    > "${LOG_DIR}/vllm_server.log" 2>&1 9>&- &
  VLLM_PID=$!
  echo "${VLLM_PID}" > "${LOG_DIR}/vllm_server.pid"

  # Wait up to VLLM_STARTUP_TIMEOUT_SEC (default 1200s for cold HDD shards) for /health
  local startup_timeout="${VLLM_STARTUP_TIMEOUT_SEC:-1200}"
  local startup_polls=$(( startup_timeout / 2 ))
  for i in $(seq 1 "${startup_polls}"); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[vllm] Server exited prematurely during startup! Last 30 lines:"
      tail -n 30 "${LOG_DIR}/vllm_server.log" || true
      return 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
      echo "[vllm] Server READY on http://127.0.0.1:${PORT} after $((i*2))s (PID=${VLLM_PID})"
      return 0
    fi
    sleep 2
  done
  echo "[vllm] Timed out waiting for /health (${startup_timeout}s) — terminating PID=${VLLM_PID} and child EngineCore..."
  pkill -TERM -P "${VLLM_PID}" 2>/dev/null || true
  kill -TERM "${VLLM_PID}" 2>/dev/null || true
  sleep 3
  pkill -KILL -P "${VLLM_PID}" 2>/dev/null || true
  kill -KILL "${VLLM_PID}" 2>/dev/null || true
  VLLM_PID=""
  return 1
}

# Optionally adopt an already-running warm vLLM server on the same GPU (saves 5-min reload)
if [[ -n "${REUSE_VLLM_PID:-}" ]] && kill -0 "${REUSE_VLLM_PID}" 2>/dev/null && curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
  VLLM_PID="${REUSE_VLLM_PID}"
  echo "${VLLM_PID}" > "${LOG_DIR}/vllm_server.pid"
  echo "[vllm] Adopted warm vLLM server on http://127.0.0.1:${PORT} (PID=${VLLM_PID})"
else
  # Try with Automatic Prefix Caching + Mamba align cache first; fall back cleanly if unsupported
  if ! start_vllm --enable-prefix-caching --mamba-cache-mode align; then
    echo "[vllm] Retrying with default --enable-prefix-caching..."
    if ! start_vllm --enable-prefix-caching; then
      echo "[vllm] Retrying without prefix caching..."
      start_vllm --no-enable-prefix-caching
    fi
  fi
fi

# Live 1-second smoke test of OpenAIVLMClient (generate + prefill choice logprobs)
echo "[smoke] Verifying OpenAIVLMClient generate + exact choice logprobs..."
PYTHONPATH="${PROJECT_ROOT}" "${LIBERO_PY}" -u - <<PY
from PIL import Image
from icml_harness.vlm_backend import OpenAIVLMClient
c = OpenAIVLMClient("http://127.0.0.1:${PORT}/v1", served_model="${SERVED_MODEL}", examples_dir="${ICL_DIR}")
img = Image.new("RGB", (224, 224), (90, 110, 130))
ch, sc = c.choose_option_with_scores("direction", img, "pick up the bowl", "align gripper", ["A", "B", "C", "S"], use_icl=True)
print("[smoke] choice_with_scores OK:", ch, {k: round(v, 3) for k, v in sc.items()})
PY

nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv

# Run all 16 LIBERO-PRO suites (4 suites x 4 axes = 160 tasks, 1 trial each), longest suites first
run_one_unit() {
  local UNIT="$1"
  local SUITE="${UNIT%%:*}"
  local TASKS_ARG="0,1,2,3,4,5,6,7,8,9"
  local LOG_TAG="${SUITE}"
  if [[ "${UNIT}" == *:* ]]; then
    TASKS_ARG="${UNIT#*:}"
    LOG_TAG="${SUITE}_t${TASKS_ARG}"
  fi
  local MAX_STEPS="${SINGLE_MAX_STEPS}"
  if [[ "${SUITE}" == libero_10_* ]]; then
    MAX_STEPS="${LONG_MAX_STEPS}"
  fi
  local SLOG="${LOG_DIR}/suite_${LOG_TAG}.log"
  local extra_eval=()
  if [[ "${VERIFY_REPLAY}" == "1" ]]; then
    extra_eval+=(--verify-replay)
  fi
  if [[ "${SAVE_BOARDS}" == "0" ]]; then
    extra_eval+=(--no-save-boards)
  fi
  if [[ -n "${EXTRA_EVAL_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    extra_eval+=(${EXTRA_EVAL_FLAGS})
  fi
  echo "[worker] START ${LOG_TAG} (tasks=${TASKS_ARG}, max_steps=${MAX_STEPS}, inits=${INIT_INDICES}) at $(date +%H:%M:%S)"
  PYTHONPATH="${PROJECT_ROOT}:${LIBERO_PRO_SRC}" "${LIBERO_PY}" -u "${PROJECT_ROOT}/scripts/eval_libero.py" \
    --suite "${SUITE}" \
    --libero-pro-root "${LIBERO_PRO_DATA}" \
    --tasks "${TASKS_ARG}" \
    --init-indices "${INIT_INDICES}" \
    --image-size "${IMAGE_SIZE}" \
    --max-steps "${MAX_STEPS}" \
    --mode real2sim_3d \
    ${ACTIVE_VIEW_FLAG:---active-view} \
    --vlm-url "http://127.0.0.1:${PORT}/v1" \
    --served-model "${SERVED_MODEL}" \
    --affordance "${AOGRASP_NPZ}" \
    --examples "${ICL_DIR}" \
    "${extra_eval[@]}" \
    --resume \
    --out "${PROJECT_ROOT}/runs/${RUN_PREFIX}_${SUITE}" \
    > "${SLOG}" 2>&1
  local rc=$?
  local summary_line
  summary_line=$(grep -E "Summary:" "${SLOG}" | tail -n 1 || echo "no-summary")
  echo "[worker] DONE  ${LOG_TAG} (rc=${rc}) at $(date +%H:%M:%S) | ${summary_line}"
  return "${rc}"
}
export -f run_one_unit
export PROJECT_ROOT LIBERO_PRO_SRC LIBERO_PRO_DATA LIBERO_PY AOGRASP_NPZ ICL_DIR LOG_DIR RUN_PREFIX PORT SERVED_MODEL IMAGE_SIZE INIT_INDICES VERIFY_REPLAY SAVE_BOARDS SINGLE_MAX_STEPS LONG_MAX_STEPS ACTIVE_VIEW_FLAG EXTRA_EVAL_FLAGS
export PYTHONDONTWRITEBYTECODE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD MUJOCO_GL LIBERO_CONFIG_PATH CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID

if [[ -n "${SUITES_CSV}" ]]; then
  IFS=',' read -r -a SUITES <<< "${SUITES_CSV}"
else
  SUITES=(
    libero_10_env
    libero_10_task
    libero_10_object
    libero_10_swap
    libero_10_lan
    libero_goal_env
    libero_goal_task
    libero_goal_object
    libero_goal_swap
    libero_goal_lan
    libero_object_env
    libero_object_task
    libero_object_object
    libero_object_swap
    libero_object_lan
    libero_spatial_env
    libero_spatial_task
    libero_spatial_object
    libero_spatial_swap
    libero_spatial_lan
  )
fi

UNITS=()
if [[ "${SHARD_MODE}" == "task" ]]; then
  for s in "${SUITES[@]}"; do
    for t in 0 1 2 3 4 5 6 7 8 9; do
      UNITS+=("${s}:${t}")
    done
  done
else
  UNITS=("${SUITES[@]}")
fi

echo "=== LAUNCHING ${WORKERS} CONCURRENT LIBERO WORKERS OVER ${#UNITS[@]} UNITS (${#SUITES[@]} SUITES, shard=${SHARD_MODE}, inits=${INIT_INDICES}, prefix=${RUN_PREFIX}) AT $(date) ==="
printf "%s\n" "${UNITS[@]}" | xargs -P "${WORKERS}" -I {} bash -c 'run_one_unit "$@"' _ {}

echo "=== ALL ${#SUITES[@]} LIBERO-PRO SUITES COMPLETE AT $(date) ==="
