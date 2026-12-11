#!/bin/bash
# Main experiment (docs/PROTOCOL.md): A, B, C1, C2 x Qwen, DeepSeek, Seed-Coder on the MBPP+ tasks.
# Same settings, prompts and limits as the pilot (src/run_all.sh); only the task file changes.
#
#   cd ~/Team-Horizon
#   PHASE=dev  GPU=1 GPU_D=0 GPU_S=1 nohup bash src/run_main.sh > run_dev.log 2>&1 &    # 6 dev tasks: integration check
#   PHASE=main GPU=1 GPU_D=0 GPU_S=1 nohup bash src/run_main.sh > run_main.log 2>&1 &   # 90 tasks: 1080 runs
#   MODELS=seed PHASE=main ... (one model per GPU account is fine; RESUME=--resume continues a stopped run)
#
# The script stops if the task file or the code differs from the frozen version (see FROZEN below),
# so the main run can only be made with the protocol version of everything.
set -e
cd ~/Team-Horizon
PHASE=${PHASE:-dev}
GPU=${GPU:-2}
GPU_D=${GPU_D:-$GPU}
GPU_S=${GPU_S:-$GPU}
MODELS=${MODELS:-"qwen deepseek seed"}
RESUME=${RESUME:-}
REPAIRS=5; STEPS=24; VERSIONS=6   # fixed by the protocol (same as the pilot)

Q=Qwen/Qwen2.5-Coder-7B-Instruct
D=deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct
S=ByteDance-Seed/Seed-Coder-8B-Instruct
PY_Q=python
PY_D=$HOME/venv-glm/bin/python
SEED_CACHE=${SEED_CACHE:-/tmp/hf_cache}
COMMON="--dataset mbpp --max-new-tokens 512 $RESUME"

case $PHASE in
  dev)  F=Dataset/mbppplus_dev_6.jsonl ;;
  main) F=Dataset/mbppplus_main_90.jsonl ;;
  *)    echo "PHASE must be dev or main"; exit 1 ;;
esac

# ---- frozen inputs: task files and strategy code must match docs/PROTOCOL.md ----
FROZEN=docs/FROZEN.sha256
if [ "$PHASE" = main ]; then
  sha256sum -c $FROZEN || { echo "Files differ from the frozen protocol version: stop."; exit 1; }
fi
echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"

run() {
  local m=$1; shift
  case $m in
    qwen)     CUDA_VISIBLE_DEVICES=$GPU   $PY_Q -u "$@" --backend hf --model $Q $COMMON ;;
    deepseek) CUDA_VISIBLE_DEVICES=$GPU_D $PY_D -u "$@" --backend hf --model $D --no-remote-code $COMMON ;;
    seed)     HF_HUB_CACHE=$SEED_CACHE CUDA_VISIBLE_DEVICES=$GPU_S $PY_Q -u "$@" --backend hf --model $S \
                --no-remote-code $COMMON ;;
    *)        echo "unknown model: $m"; exit 1 ;;
  esac
}

echo "===== $PHASE: $F | models: $MODELS | GPUs: Qwen $GPU, DeepSeek $GPU_D, Seed-Coder $GPU_S ====="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
for M in $MODELS; do
  echo "===== $(date '+%H:%M') $M A ====="
  run $M src/baseline_oneshot.py --data-file $F
  echo "===== $(date '+%H:%M') $M B ====="
  run $M src/strategy_b.py --data-file $F --max-repairs $REPAIRS
  for START in own a; do
    echo "===== $(date '+%H:%M') $M C (start=$START) ====="
    run $M src/strategy_c.py --data-file $F --max-steps $STEPS --max-code-versions $VERSIONS --start $START
  done
done
echo "===== $(date '+%H:%M') checks ====="
$PY_Q src/verify_extraction.py --quiet
if [ "$PHASE" = main ]; then
  $PY_Q src/analyze_main.py --data mbppplus_main_90
fi
echo "===== $(date '+%H:%M') $PHASE DONE ====="
