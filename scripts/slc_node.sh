#!/usr/bin/env bash
set -euo pipefail

# Homogeneous 8-GPU aihc (or 2-GPU rhos) work-stealing node launcher for Selective Real2Sim.
NODE_ID="${SLC_NODE_ID:-$(hostname -s)}"
OUT_ROOT="${SLC_OUT_ROOT:-/home/wangziyu-s/pfs/personal/real2sim-slc-outputs}"
REPO_ROOT="${SLC_REPO_ROOT:-/home/wangziyu-s/pfs/project/handzero/real2sim-layered}"
QUEUE_DIR="${SLC_QUEUE_DIR:-$OUT_ROOT/queue}"
QUEUE_SCRIPT="${SLC_QUEUE_SCRIPT:-$OUT_ROOT/slc_queue.py}"
VLLM_GPUS="${SLC_VLLM_GPUS:-0,1}"
WORKER_GPUS="${SLC_WORKER_GPUS:-2,3,4,5,6,7}"
SLOTS_PER_GPU="${SLC_SLOTS_PER_GPU:-2}"
OMP_THREADS="${SLC_OMP_THREADS:-8}"
IDLE_EXIT_S="${SLC_IDLE_EXIT_S:-1800}"
MAX_COLD_PER_GPU="${SLC_MAX_COLD_PER_GPU:-2}"

# 1. Align aihc PFS mount paths to canonical rhos paths so cache manifests stay portable.
if [ -d /mnt/workspace/wangziyu ] && [ -d /mnt/workspace/handzero-share ]; then
  mkdir -p /home/wangziyu-s/pfs/project /srv/shared-gpu-views/20013
  ln -sfn /mnt/workspace/wangziyu /srv/shared-gpu-views/20013/pfs-wangziyu
  ln -sfn /mnt/workspace/handzero-share /srv/shared-gpu-views/20013/pfs-HandZero_share
  ln -sfn /srv/shared-gpu-views/20013/pfs-wangziyu /home/wangziyu-s/pfs/personal
  ln -sfn /srv/shared-gpu-views/20013/pfs-HandZero_share /home/wangziyu-s/pfs/project/handzero
  export HOME=/home/wangziyu-s
fi

# shellcheck source=scripts/env.sh
source "$REPO_ROOT/scripts/env.sh"

LOG_DIR="$OUT_ROOT/logs/$NODE_ID"
mkdir -p "$LOG_DIR" "$OUT_ROOT/.cache/vllm" "$OUT_ROOT/.cache/triton" "$OUT_ROOT/.tmp"
export VLLM_CACHE_ROOT="$OUT_ROOT/.cache/vllm"
export TRITON_CACHE_DIR="$OUT_ROOT/.cache/triton"
export TMPDIR="$OUT_ROOT/.tmp"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

VLLM_BIN="$OUT_ROOT/.venv-vllm/bin/vllm"
MODEL_DIR="$REPO_ROOT/cache/hf/hub/models--Qwen--Qwen3.5-27B/snapshots/81a287ca484a5e71148f5beb7f367bb5286d70f9"
PY_BIN="$REPO_ROOT/.venv/bin/python"

# 2. Smoke-check repo venv, EGL, and custom_rasterizer before launching vLLM.
echo "[$NODE_ID] Running G0 environment & custom_rasterizer smoke..."
"$PY_BIN" -c '
import torch, custom_rasterizer, mujoco, cv2, trimesh
assert torch.cuda.is_available(), "CUDA unavailable"
print("G0_VENV_OK:", torch.__version__, "gpus=", torch.cuda.device_count(), "mujoco=", mujoco.__version__)
'

# 3. Pre-warm model weights once into node page cache, then launch vLLM replicas on VLLM_GPUS.
echo "[$NODE_ID] Pre-warming Qwen3.5-27B safetensors into node page cache..."
cat "$MODEL_DIR"/*.safetensors >/dev/null 2>&1 || true

IFS=',' read -r -a VGPU_ARR <<<"$VLLM_GPUS"
VLLM_PIDS=()
VLLM_URLS=()

# shellcheck disable=SC2329 # invoked indirectly via trap cleanup EXIT
cleanup() {
  for pid in "${VLLM_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

for idx in "${!VGPU_ARR[@]}"; do
  gpu="${VGPU_ARR[$idx]}"
  port=$((8000 + idx))
  VLLM_URLS+=("http://127.0.0.1:${port}/v1")
  echo "[$NODE_ID] Starting vLLM replica $idx on GPU $gpu (port $port)..."
  CUDA_VISIBLE_DEVICES="$gpu" \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    "$VLLM_BIN" serve "$MODEL_DIR" \
    --served-model-name Qwen/Qwen3.5-27B \
    --host 127.0.0.1 \
    --port "$port" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.88 \
    --max-model-len 32768 \
    --limit-mm-per-prompt '{"image": 16}' \
    --enable-prefix-caching \
    --max-num-seqs 32 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --trust-remote-code \
    >"$LOG_DIR/vllm_gpu${gpu}.log" 2>&1 &
  VLLM_PIDS+=("$!")
done

# 4. Wait for all vLLM replicas and verify JSON + no-thinking smoke.
for idx in "${!VLLM_URLS[@]}"; do
  url="${VLLM_URLS[$idx]}"
  pid="${VLLM_PIDS[$idx]}"
  ready=0
  for _ in $(seq 1 300); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[$NODE_ID] ERROR: vLLM replica $idx died early!"
      tail -n 30 "$LOG_DIR/vllm_gpu${VGPU_ARR[$idx]}.log" || true
      exit 1
    fi
    if curl -sf "${url}/models" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 3
  done
  if [ "$ready" -ne 1 ]; then
    echo "[$NODE_ID] ERROR: timeout waiting for $url"
    exit 1
  fi
  resp=$(curl -sf "${url}/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"Qwen/Qwen3.5-27B","messages":[{"role":"user","content":"Return JSON {\"ok\": true}"}],"response_format":{"type":"json_object"},"max_tokens":16,"temperature":0}')
  if echo "$resp" | grep -q "<think>"; then
    echo "[$NODE_ID] ERROR: thinking leak detected in $url"
    exit 1
  fi
  echo "[$NODE_ID] vLLM $url READY & JSON smoke OK"
done

# 5. Verify EGL offscreen rendering on each worker GPU and launch parallel worker slots.
IFS=',' read -r -a WGPU_ARR <<<"$WORKER_GPUS"
for gpu in "${WGPU_ARR[@]}"; do
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$gpu" \
    "$PY_BIN" -c '
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\"/></worldbody></mujoco>")
d = mujoco.MjData(m)
r = mujoco.Renderer(m, height=32, width=32)
r.update_scene(d)
assert r.render().shape == (32, 32, 3)
'
  echo "[$NODE_ID] EGL smoke OK on GPU $gpu"
done

WORKER_PIDS=()
slot_counter=0
num_vllm="${#VLLM_URLS[@]}"
for gpu in "${WGPU_ARR[@]}"; do
  for sub in $(seq 0 $((SLOTS_PER_GPU - 1))); do
    vurl="${VLLM_URLS[$((slot_counter % num_vllm))]}"
    wid="${NODE_ID}-g${gpu}-s${sub}"
    "$PY_BIN" "$QUEUE_SCRIPT" worker \
      --queue-dir "$QUEUE_DIR" \
      --worker-id "$wid" \
      --python-bin "$PY_BIN" \
      --vlm-url "$vurl" \
      --gpu-id "$gpu" \
      --egl-id "$gpu" \
      --omp-threads "$OMP_THREADS" \
      --idle-exit-s "$IDLE_EXIT_S" \
      --max-cold-per-gpu "$MAX_COLD_PER_GPU" \
      >"$LOG_DIR/worker_${wid}.log" 2>&1 &
    WORKER_PIDS+=("$!")
    slot_counter=$((slot_counter + 1))
  done
done

echo "[$NODE_ID] Launched $slot_counter worker slots across GPUs [$WORKER_GPUS]. Waiting..."
rc=0
for pid in "${WORKER_PIDS[@]}"; do
  wait "$pid" || rc=1
done
echo "[$NODE_ID] All worker slots finished (rc=$rc)."
exit "$rc"
