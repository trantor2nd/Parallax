#!/usr/bin/env bash
# Strictly Single-GPU Shared vLLM (BF16) + Concurrent RMBench Evaluator (Zero Leakage)
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RMBENCH_ROOT="${PROJECT_ROOT}/third_party/RMBench"
ROBOTWIN_PY="${ROBOTWIN_PY:-python}"
VLLM_BIN="${VLLM_BIN:-vllm}"
AOGRASP_NPZ="${AOGRASP_NPZ:-}"
QWEN27B="${MODEL_PATH:?Set MODEL_PATH to your local Qwen VLM weights directory}"
ICL_DIR="${PROJECT_ROOT}/assets/icl_synthetic"

RUN_NAME="${RUN_NAME:-parallax_rmbench_10tasks}"
ACTIVE_VIEW_FLAG="${ACTIVE_VIEW_FLAG:---active-view}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/${RUN_NAME}}"
TASKS_CSV="${TASKS_CSV:-observe_and_pickup,put_back_block,rearrange_blocks,press_button,battery_try,swap_blocks,swap_T,cover_blocks,place_block_mat,blocks_ranking_try}"
SEEDS="${SEEDS:-0}"
SEEDS_FILE="${SEEDS_FILE:-}"
MAX_STEPS="${MAX_STEPS:-260}"
MAX_SKILLS="${MAX_SKILLS:-24}"
WORKERS="${WORKERS:-2}"
PORT="${VLLM_PORT:-8192}"
SERVED_MODEL="${SERVED_MODEL:-qwen38-27b}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.74}"
ISOLATE_EPISODES="${ISOLATE_EPISODES:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-74000}"
MAX_USED_MIB="${MAX_USED_MIB:-2500}"
SAVE_BOARDS="${SAVE_BOARDS:-0}"
EXTRA_EVAL_FLAGS="${EXTRA_EVAL_FLAGS:-}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${PROJECT_ROOT}/cache/warp" "${PROJECT_ROOT}/cache/vllm"

export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_ROOT}/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${PROJECT_ROOT}/cache/cuda}"
export WARP_CACHE_DIR="${PROJECT_ROOT}/cache/warp"
export VLLM_CACHE_ROOT="${PROJECT_ROOT}/cache/vllm"

exec 9>"${LOG_DIR}/queue.lock"
if ! flock -n 9; then
  echo "[queue] Another RMBench queue is already active. Exiting."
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

echo "=== RMBENCH SINGLE-GPU QUEUE STARTED $(date) ==="
GPU_IDX=""
while [[ -z "${GPU_IDX}" ]]; do
  while IFS=, read -r idx used free; do
    idx="$(echo "${idx}" | xargs)"
    used="$(echo "${used}" | xargs)"
    free="$(echo "${free}" | xargs)"
    n_procs="$(nvidia-smi -i "${idx}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true)"
    if [[ "${n_procs}" -eq 0 && "${used}" -le "${MAX_USED_MIB}" && "${free}" -ge "${MIN_FREE_MIB}" ]]; then
      GPU_IDX="${idx}"
      break
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits)
  if [[ -z "${GPU_IDX}" ]]; then
    echo "[wait] No idle 80G GPU yet at $(date); retrying in 30s..."
    sleep 30
  fi
done

# Verified CUDA -> EGL mapping on gpu-server
case "${GPU_IDX}" in
  0) EGL_IDX=3 ;;
  1) EGL_IDX=2 ;;
  2) EGL_IDX=1 ;;
  3) EGL_IDX=0 ;;
  *) EGL_IDX=0 ;;
esac

export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
export MUJOCO_EGL_DEVICE_ID="${EGL_IDX}"
echo "=== ACQUIRED IDLE SINGLE GPU ${GPU_IDX} (CUDA_VISIBLE_DEVICES=${GPU_IDX}, MUJOCO_EGL_DEVICE_ID=${EGL_IDX}) at $(date) ==="

echo "[vllm] Launching Qwen3.8-27B BF16 on GPU ${GPU_IDX} (port ${PORT}, util=${GPU_MEM_UTIL})..."
"${VLLM_BIN}" serve "${QWEN27B}" \
  --served-model-name "${SERVED_MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len 12288 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 16384 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  > "${LOG_DIR}/vllm_server.log" 2>&1 &
VLLM_PID=$!
echo "${VLLM_PID}" > "${LOG_DIR}/vllm_server.pid"

READY=0
for i in $(seq 1 180); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[ERROR] vLLM exited prematurely!"
    tail -n 40 "${LOG_DIR}/vllm_server.log"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1; then
    READY=1
    echo "[vllm] Server READY on http://127.0.0.1:${PORT} after $((i * 2))s (PID=${VLLM_PID})"
    break
  fi
  sleep 2
done
if [[ "${READY}" -ne 1 ]]; then
  echo "[ERROR] vLLM readiness timeout!"
  tail -n 40 "${LOG_DIR}/vllm_server.log"
  exit 1
fi

echo "[smoke] Verifying OpenAIVLMClient generate + choice logprobs..."
PYTHONPATH="${PROJECT_ROOT}" "${ROBOTWIN_PY}" - <<PY
from PIL import Image
from icml_harness.vlm_backend import OpenAIVLMClient
cli = OpenAIVLMClient("http://127.0.0.1:${PORT}", served_model="${SERVED_MODEL}")
c, sc = cli.choose_option_with_scores("direction", Image.new("RGB", (64, 64), (100, 100, 100)), "pick block", "align", ["A", "B", "S"], use_icl=False)
print("[smoke] choice_with_scores OK:", c, {k: round(v, 3) for k, v in sc.items()})
PY

IFS=',' read -r -a TASK_ARR <<< "${TASKS_CSV}"
echo "=== LAUNCHING ${WORKERS} CONCURRENT RMBENCH WORKERS OVER ${#TASK_ARR[@]} TASKS (seeds=${SEEDS}, max_steps=${MAX_STEPS}, max_skills=${MAX_SKILLS}) AT $(date) ==="

BOARD_FLAG=""
if [[ "${SAVE_BOARDS}" -eq 0 ]]; then
  BOARD_FLAG="--no-save-boards"
fi
ISOLATE_FLAG=""
if [[ "${ISOLATE_EPISODES}" -ne 0 ]]; then
  ISOLATE_FLAG="--isolate-episodes"
fi

run_task() {
  local TNAME="$1"
  local WLOG="${LOG_DIR}/worker_${TNAME}.log"
  local T_STEPS="${MAX_STEPS}"
  local T_SKILLS="${MAX_SKILLS}"
  if [[ "${T_STEPS}" == "auto" ]]; then
    # Strictly <= official RMBench _eval_step_limit.yml (1000-3500 for long tasks, 250-700 for short tasks)
    case "${TNAME}" in
      place_block_mat|cover_blocks|blocks_ranking_try|swap_blocks|battery_try) T_STEPS=560 ;;
      *) T_STEPS=260 ;;
    esac
  fi
  if [[ "${T_SKILLS}" == "auto" ]]; then
    case "${TNAME}" in
      place_block_mat|cover_blocks|blocks_ranking_try|swap_blocks|battery_try) T_SKILLS=38 ;;
      *) T_SKILLS=24 ;;
    esac
  fi
  if [[ "${TNAME}" == "observe_and_pickup" && "${T_STEPS}" -gt 250 ]]; then
    T_STEPS=250
  fi
  local SEED_ARGS=()
  if [[ -n "${SEEDS_FILE}" ]]; then
    SEED_ARGS=(--seeds-file "${SEEDS_FILE}")
    echo "[worker] START ${TNAME} (seeds_file=${SEEDS_FILE}, max_steps=${T_STEPS}, max_skills=${T_SKILLS}) at $(date +%H:%M:%S)"
  else
    SEED_ARGS=(--seeds "${SEEDS}")
    echo "[worker] START ${TNAME} (seeds=${SEEDS}, max_steps=${T_STEPS}, max_skills=${T_SKILLS}) at $(date +%H:%M:%S)"
  fi
  PYTHONPATH="${PROJECT_ROOT}:${RMBENCH_ROOT}" "${ROBOTWIN_PY}" -u "${PROJECT_ROOT}/scripts/eval_robotwin.py" \
    --robotwin-root "${RMBENCH_ROOT}" \
    --task-config demo_clean \
    --tasks "${TNAME}" \
    "${SEED_ARGS[@]}" \
    --max-steps "${T_STEPS}" \
    --max-skills "${T_SKILLS}" \
    --mode real2sim_3d \
    ${ACTIVE_VIEW_FLAG:---active-view} \
    --vlm-url "http://127.0.0.1:${PORT}" \
    --served-model "${SERVED_MODEL}" \
    --affordance "${AOGRASP_NPZ}" \
    --examples "${ICL_DIR}" \
    ${BOARD_FLAG} \
    ${ISOLATE_FLAG} \
    ${EXTRA_EVAL_FLAGS} \
    --resume \
    --out "${OUT_DIR}" \
    > "${WLOG}" 2>&1
  local rc=$?
  local tail_line
  tail_line="$(grep -E -- "-> task=|RoboTwin Summary:" "${WLOG}" | tail -n 1 || true)"
  echo "[worker] DONE  ${TNAME} (rc=${rc}) at $(date +%H:%M:%S) | ${tail_line}"
  return "${rc}"
}

declare -a PIDS=()
for TNAME in "${TASK_ARR[@]}"; do
  while [[ "${#PIDS[@]}" -ge "${WORKERS}" ]]; do
    NEW_PIDS=()
    for pid in "${PIDS[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        NEW_PIDS+=("${pid}")
      else
        wait "${pid}" || true
      fi
    done
    PIDS=("${NEW_PIDS[@]}")
    if [[ "${#PIDS[@]}" -ge "${WORKERS}" ]]; then
      sleep 2
    fi
  done
  run_task "${TNAME}" &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  wait "${pid}" || true
done

echo "=== ALL ${#TASK_ARR[@]} RMBENCH TASKS COMPLETE AT $(date) ==="
cat "${OUT_DIR}/summary.json" | head -n 40 || true
