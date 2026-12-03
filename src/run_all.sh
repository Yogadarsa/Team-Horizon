#!/bin/bash
# Runs A and B (1 + 5 repairs) for every model on both datasets, then C1 and C2 (agent, at most 6 code
# versions and 24 steps) on final_30.
# At the end it runs the checks and writes the failure reports to results/analysis/.
#
#   cd ~/Team-Horizon
#   GPU=1 GPU_D=0 GPU_S=1 nohup bash src/run_all.sh > run_all.log 2>&1 &
#   MODELS=seed GPU_S=1 nohup bash src/run_all.sh > run_seed.log 2>&1 &     # only Seed-Coder
#   tail -f run_all.log
#
# GPU = GPU for Qwen, GPU_D = DeepSeek (needs about 30 GB free), GPU_S = Seed-Coder (about 17 GB).
# Check nvidia-smi first. If it stops halfway, start it again with RESUME=--resume (finished tasks are skipped).
set -e
cd ~/Team-Horizon
GPU=${GPU:-2}
GPU_D=${GPU_D:-$GPU}
GPU_S=${GPU_S:-$GPU}
MODELS=${MODELS:-"qwen deepseek seed"}
RESUME=${RESUME:-}
REPAIRS=${REPAIRS:-5}   # Strategy B: repairs after the first try (5 -> at most 6 LLM calls)
STEPS=${STEPS:-24}      # Strategy C: max agent steps
VERSIONS=${VERSIONS:-6} # Strategy C: max saved code versions (same as B: 1 + 5)
ONLY_C=${ONLY_C:-}      # ONLY_C=1: skip A and B, run only C

Q=Qwen/Qwen2.5-Coder-7B-Instruct
D=deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct
S=ByteDance-Seed/Seed-Coder-8B-Instruct
PY_Q=python                    # Qwen and Seed-Coder: normal environment
PY_D=$HOME/venv-glm/bin/python # DeepSeek: venv-glm (transformers version that works with DeepSeek)
SEED_CACHE=${SEED_CACHE:-/tmp/hf_cache}  # Seed-Coder is kept in /tmp (home quota is full); deleted on restart
COMMON="--dataset mbpp --max-new-tokens 512 $RESUME"

run() {  # run <model> <script> <script arguments...>: same settings for every model
  local m=$1; shift
  case $m in
    qwen)     CUDA_VISIBLE_DEVICES=$GPU   $PY_Q -u "$@" --backend hf --model $Q $COMMON ;;
    deepseek) CUDA_VISIBLE_DEVICES=$GPU_D $PY_D -u "$@" --backend hf --model $D --no-remote-code $COMMON ;;
    seed)     HF_HUB_CACHE=$SEED_CACHE CUDA_VISIBLE_DEVICES=$GPU_S $PY_Q -u "$@" --backend hf --model $S \
                --no-remote-code $COMMON ;;
    *)        echo "unknown model: $m"; exit 1 ;;
  esac
}

echo "===== models: $MODELS | GPUs: Qwen $GPU, DeepSeek $GPU_D, Seed-Coder $GPU_S ====="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

for DATA in final_30 initial_10; do
  [ -n "$ONLY_C" ] && break
  F=Dataset/mbpp_$DATA.jsonl
  for M in $MODELS; do
    echo "===== $(date '+%H:%M') $M A  $DATA ====="
    run $M src/baseline_oneshot.py --data-file $F
    echo "===== $(date '+%H:%M') $M B  $DATA ====="
    run $M src/strategy_b.py --data-file $F --max-repairs $REPAIRS
  done
done
# C only on final_30: initial_10 was used to try out the agent (pilot), and all its tasks are in final_30
F=Dataset/mbpp_final_30.jsonl
for START in own a; do   # own = C1 (agent writes its first code), a = C2 (first code from A's prompt)
  for M in $MODELS; do
    echo "===== $(date '+%H:%M') $M C (start=$START)  final_30 ====="
    run $M src/strategy_c.py --data-file $F --max-steps $STEPS --max-code-versions $VERSIONS --start $START
  done
done
echo "===== $(date '+%H:%M') checks ====="
$PY_Q src/verify_extraction.py --quiet
$PY_Q src/reevaluate_sandbox.py
$PY_D src/sandbox_tests.py > /dev/null && echo "sandbox tests passed with the DeepSeek python too"
$PY_Q src/sandbox_tests.py
$PY_Q src/analyze_failures.py --data mbpp_final_30
$PY_Q src/analyze_failures.py --data mbpp_initial_10
echo "===== $(date '+%H:%M') ALL DONE ====="
