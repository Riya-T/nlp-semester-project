#!/usr/bin/env bash
set -euo pipefail
project=${1:?Project directory}
mode=${2:-all}
root="$project/full_20261208"
cd "$project/repo"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=8
export PYTHONPATH="$project/deps"
export CUDA_HOME=/opt/common/cuda/cuda-12.8.1
export TMPDIR="/tmp/cmsc723-full-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="$TMPDIR/cache" TRITON_CACHE_DIR="$TMPDIR/triton"
export TORCH_EXTENSIONS_DIR="$TMPDIR/torch_extensions"
export FLASHINFER_WORKSPACE_BASE="$TMPDIR/flashinfer"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
IFS=',' read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:?No allocated GPUs}"
if [[ ${#allocated_gpus[@]} -lt 2 ]]; then
  printf 'The complete-suite launcher requires two allocated GPUs\n' >&2
  exit 1
fi
train_env=/fs/nexus-scratch/jxu0818/venvs/opsd-cu121
generation_env=/fs/nexus-scratch/jxu0818/venvs/opsd-coding-b300
run_training_worker() (
  export CUDA_VISIBLE_DEVICES="$1"
  export CUDA_HOME=/opt/common/cuda/cuda-12.8.1
  export LD_LIBRARY_PATH="$train_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PATH="$train_env/bin:$CUDA_HOME/bin:$PATH"
  exec "$train_env/bin/python" -u scripts/full_worker.py --project "$project" --root "$root"
)
run_corrections_then_worker() (
  export CUDA_VISIBLE_DEVICES="${allocated_gpus[0]}"
  export CUDA_HOME=/opt/common/cuda/cuda-12.9.1
  export LD_LIBRARY_PATH="$generation_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PATH="$generation_env/bin:$CUDA_HOME/bin:$PATH"
  "$generation_env/bin/python" -u scripts/correct_texts.py --method qwen \
    --inputs "$root/data/correction_inputs.jsonl" --output "$root/corrections/qwen.jsonl" \
    --model-path /fs/cml-projects/opsd_analysis/OPSD_JX/hf_cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
    > "$root/logs/qwen_correction-${SLURM_JOB_ID}.log" 2>&1
  run_training_worker "${allocated_gpus[0]}"
)
if [[ "$mode" == correction-worker ]]; then
  run_corrections_then_worker
  exit $?
fi
run_training_worker "${allocated_gpus[1]}" > "$root/logs/worker1-${SLURM_JOB_ID}.log" 2>&1 &
worker1=$!
run_corrections_then_worker > "$root/logs/worker0-${SLURM_JOB_ID}.log" 2>&1 &
worker0=$!
status=0
wait "$worker0" || status=$?
wait "$worker1" || status=$?
exit "$status"
