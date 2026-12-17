#!/usr/bin/env bash
set -euo pipefail

# Parameterized 8-GPU RoboDojo 42-task evaluation runner (3 workers/GPU = 24 concurrent workers).
# Configure via environment variables:
#   TAG, MODEL, THINKING_POLICY, MAX_TURNS, MAX_SECONDS, OUT_ROOT, EXTRA_FLAGS,
#   API_URL, KEY_FILE, ROBODOJO_ROOT, SAM3_CKPT, DEPTH_MODEL, ISAAC_PY.

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0"

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${REPO:-${CODE_ROOT}}"
TAG="${TAG:-eval}"
MODEL="${MODEL:-kimi-k3-1}"
THINKING_POLICY="${THINKING_POLICY:-adaptive_smart}"
MAX_TURNS="${MAX_TURNS:-40}"
MAX_SECONDS="${MAX_SECONDS:-1100.0}"
ENABLE_HISTORY="${ENABLE_HISTORY:-1}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

ROBODOJO_ROOT="${ROBODOJO_ROOT:-${REPO}/third_party/RoboDojo}"
SAM3_PY="${SAM3_PY:-python3}"
SAM3_SITE="${SAM3_SITE:-}"
PERC_SCRIPT="${CODE_ROOT}/scripts/serve_robodojo_perception.py"
SAM3_CKPT="${SAM3_CKPT:-${REPO}/sam3/sam3.pt}"
DEPTH_MODEL="${DEPTH_MODEL:-${REPO}/.models/depth-anything-v2-metric-indoor-base}"
ISAAC_PY="${ISAAC_PY:-python3}"
API_URL="${API_URL:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
KEY_FILE="${KEY_FILE:-${OPENAI_API_KEY_FILE:-}}"
OUT_ROOT="${OUT_ROOT:-${REPO}/outputs/${TAG}_robodojo_42tasks}"
LOG_DIR="${OUT_ROOT}/logs"

export LD_LIBRARY_PATH="${REPO}/.uv_py310/ext_libs:${LD_LIBRARY_PATH:-}"
export ISAAC_KIT_THREADS="${ISAAC_KIT_THREADS:-6}"

mkdir -p "${OUT_ROOT}/episodes" "${LOG_DIR}"
cd "${REPO}"

HIST_FLAG=()
if [[ "${ENABLE_HISTORY}" == "1" ]]; then
  HIST_FLAG=(--enable-history)
fi
EXTRA_ARR=()
if [[ -n "${EXTRA_FLAGS}" ]]; then
  read -ra EXTRA_ARR <<< "${EXTRA_FLAGS}"
fi

echo "=== [${TAG} ${MODEL}/${THINKING_POLICY} max_turns=${MAX_TURNS} hist=${ENABLE_HISTORY} | 8-GPU x 3 = 24 workers] CODE_ROOT=${CODE_ROOT} Host=$(hostname) Date=$(date -Iseconds) ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

if [[ ! -d "${DEPTH_MODEL}" ]]; then
  echo "FATAL: Local Depth-Anything-V2 model directory missing at ${DEPTH_MODEL}!" >&2
  exit 2
fi

# 1. Fail-fast check that API endpoint is reachable from this compute node
if ! "${ISAAC_PY}" - "${API_URL}" "${KEY_FILE}" <<'PY'
import sys, urllib.request
api_url, key_file = sys.argv[1].rstrip("/"), sys.argv[2]
key = open(key_file, encoding="utf-8").read().strip()
req = urllib.request.Request(f"{api_url}/models", headers={"Authorization": f"Bearer {key}"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(req, timeout=15) as r:
    assert r.status == 200, r.status
print(f"API HTTP 200 OK: {api_url}", flush=True)
PY
then
  echo "FATAL: API ${API_URL} is NOT reachable from $(hostname)!" >&2
  exit 2
fi

# 2. Launch 8 dedicated unified perception servers (SAM3 /segment + Depth-Anything-V2 /depth, 1 per GPU, ports 8110..8117)
PERC_PIDS=()
cleanup() {
  echo "=== Cleaning up unified perception servers ==="
  for pid in "${PERC_PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT

for g in 0 1 2 3 4 5 6 7; do
  port=$((8110 + g))
  CUDA_VISIBLE_DEVICES="${g}" "${SAM3_PY}" -u -c \
    "import runpy, site, sys; site.addsitedir('${SAM3_SITE}'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
    "${PERC_SCRIPT}" --checkpoint "${SAM3_CKPT}" --depth-model "${DEPTH_MODEL}" --host 127.0.0.1 --port "${port}" --device cuda:0 \
    >"${LOG_DIR}/perc_g${g}.log" 2>&1 &
  PERC_PIDS+=("$!")
done

echo "=== Waiting for 8 unified perception servers (ports 8110..8117) ==="
if ! "${ISAAC_PY}" - "${LOG_DIR}" <<'PY'
import base64, io, json, pathlib, sys, time, urllib.request, zlib
import numpy as np
from PIL import Image

log_dir = pathlib.Path(sys.argv[1])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

buf = io.BytesIO()
Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(buf, format="JPEG", quality=85)
depth_payload = json.dumps({"image_b64": base64.b64encode(buf.getvalue()).decode("ascii")}).encode("utf-8")

pending = set(range(8))
deadline = time.monotonic() + 260.0
while pending and time.monotonic() < deadline:
    for g in sorted(pending):
        port = 8110 + g
        try:
            with opener.open(f"http://127.0.0.1:{port}/docs", timeout=2) as r:
                if r.status != 200:
                    continue
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/depth",
                data=depth_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=10) as dr:
                assert dr.status == 200, dr.status
                dd = json.loads(dr.read().decode("utf-8"))
                arr = np.frombuffer(zlib.decompress(base64.b64decode(dd["depth_zlib_b64"])), dtype=np.float16)
                assert arr.size == int(dd["width"]) * int(dd["height"]) and np.isfinite(arr).all()
            print(f"PERCEPTION GPU {g} (:{port}) READY", flush=True)
            pending.discard(g)
        except Exception:
            pass
    if pending:
        time.sleep(2.0)
if pending:
    for g in sorted(pending):
        print(f"FATAL: Perception server GPU {g} failed to start!", file=sys.stderr)
        p = log_dir / f"perc_g{g}.log"
        if p.exists():
            print(p.read_text(errors="ignore")[-2500:], file=sys.stderr)
    sys.exit(3)
PY
then
  exit 3
fi
echo "=== All 8 unified perception servers READY ==="

# 3. Balanced 24-worker partition across 8 GPUs (18x2 + 6x1 = 42 canonical tasks)
SHARDS=(
  "stack_bowls,push_T"
  "pack_objects_into_box,fold_clothes"
  "hang_mugs,sweep_blocks"
  "pour_liquid_into_cup,make_toast"
  "arrange_largest_number,sort_nesting_dolls_by_size"
  "store_laptop_and_headphones,stack_blocks"
  "cover_blocks,match_and_pick_from_conveyor"
  "swap_blocks,swap_T"
  "press_by_number,imitate_sorting_sequence"
  "fasten_screws,plug_in_charger"
  "insert_tubes,pour_balls_into_vase"
  "play_Xylophone,deposit_coin"
  "insert_key,build_tower"
  "fill_pen_holder,classify_objects"
  "put_bottles_into_dustbin,play_tic_tac_toe"
  "fill_egg_holder,organize_table"
  "make_kong,play_stacking_toy"
  "align_blocks,general_pickup"
  "solve_equation"
  "stack_blocks_by_language"
  "classify_objects_by_language"
  "pick_from_conveyor_by_image"
  "store_tools_in_toolbox"
  "pour_by_language"
)

WORKER_PIDS=()
for idx in "${!SHARDS[@]}"; do
  g=$((idx % 8))
  port=$((8110 + g))
  tasks="${SHARDS[$idx]}"
  echo "=== [shard_${idx}/24] GPU ${g} (PERC :${port}): ${tasks} ==="
  (
    IFS=',' read -ra T_ARR <<< "${tasks}"
    for task in "${T_ARR[@]}"; do
      echo ">>> [shard_${idx} gpu=${g}] START ${task} $(date -Iseconds)"
      PYTHONPATH="${CODE_ROOT}/src" \
      ROBODOJO_ROOT="${ROBODOJO_ROOT}" \
      timeout -k 15 1500 "${ISAAC_PY}" -u "${CODE_ROOT}/scripts/run_robodojo_eval.py" \
        --single-task-worker \
        --robodojo-root "${ROBODOJO_ROOT}" \
        --task "${task}" \
        --seeds 0 \
        --eval-seed-set 0 \
        --device-id "${g}" \
        --model "${MODEL}" \
        --api-url "${API_URL}" \
        --key-file "${KEY_FILE}" \
        --sam3-url "http://127.0.0.1:${port}" \
        --dispatch-mode stream_evidence \
        --thinking-policy "${THINKING_POLICY}" \
        "${HIST_FLAG[@]}" \
        "${EXTRA_ARR[@]}" \
        --max-turns "${MAX_TURNS}" \
        --max-seconds "${MAX_SECONDS}" \
        --cache-dir "${REPO}/.cache/robodojo_${TAG}_c24_s${idx}" \
        --output-dir "${OUT_ROOT}/episodes" \
        --resume || echo ">>> [shard_${idx} gpu=${g}] WARN ${task} exited rc=$?"
    done
  ) >"${LOG_DIR}/shard_${idx}_g${g}.log" 2>&1 &
  WORKER_PIDS+=("$!")
  sleep 2
done

FAIL_COUNT=0
for idx in "${!WORKER_PIDS[@]}"; do
  pid="${WORKER_PIDS[$idx]}"
  if wait "${pid}"; then
    echo "=== shard_${idx} DONE (rc=0) ==="
  else
    rc=$?
    echo "=== shard_${idx} EXITED with rc=${rc} ==="
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done

# 4. Build unified 42-task aggregate.json atomically
PYTHONPATH="${CODE_ROOT}/src:${CODE_ROOT}/scripts" "${ISAAC_PY}" - \
  "${OUT_ROOT}" "${TAG}" "${MODEL}" "${THINKING_POLICY}" "${MAX_TURNS}" "${MAX_SECONDS}" "${ENABLE_HISTORY}" <<'PY'
import glob, json, pathlib, sys
import run_robodojo_eval as rde

out_root = pathlib.Path(sys.argv[1])
tag, model_name, think_pol = sys.argv[2], sys.argv[3], sys.argv[4]
max_turns, max_seconds, enable_hist = int(sys.argv[5]), float(sys.argv[6]), sys.argv[7] == "1"

rows_by_task = {}
for p in sorted(glob.glob(str(out_root / "episodes/robodojo_*_s0/summary.json"))):
    r = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    rows_by_task[r["task_name"]] = r

ordered = [rows_by_task[t] for t in rde.ALL_42_TASKS if t in rows_by_task]
overall = rde._summarize_subset(ordered)
by_dim = {}
for dim in rde.DIMENSION_TASKS:
    drows = [r for r in ordered if (r.get("dimension") or rde.TASK_TO_DIMENSION.get(r["task_name"])) == dim]
    if drows:
        by_dim[dim] = rde._summarize_subset(drows)

agg = {
    "suite": "robodojo_arx_x5",
    "version": tag,
    "model": model_name,
    "dispatch_mode": "stream_evidence",
    "thinking_policy": think_pol,
    "enable_history": enable_hist,
    "eval_seed_set": 0,
    "max_turns": max_turns,
    "max_seconds": max_seconds,
    "n": overall["n_valid"],
    **overall,
    "by_dimension": by_dim,
    "episodes": ordered,
}
(out_root / "aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
print(
    f"=== UNIFIED {tag} ({model_name}/{think_pol}) CLOUD 42-TASK AGGREGATE: {len(ordered)}/42 | "
    f"Valid SR={agg['sr_pct']}% ({agg['wins']}/{agg['n_valid']}) | "
    f"MeanScore={agg['mean_score']} | unst={agg['n_unstable']} to={agg['n_timeout']} err={agg['n_error']} ===",
    flush=True,
)
for dim, info in by_dim.items():
    print(f"  {dim:16s}: SR={info['sr_pct']:5.1f}% ({info['wins']}/{info['n_valid']}) score={info['mean_score']:5.2f}", flush=True)
PY

echo "=== [${TAG} ${MODEL}/${THINKING_POLICY} 8-GPU x 3] FINISHED fail_shards=${FAIL_COUNT} Date=$(date -Iseconds) ==="
exit "${FAIL_COUNT}"
