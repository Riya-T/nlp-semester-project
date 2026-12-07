#!/bin/bash
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue

set -euo pipefail
project_root="${CMSC723_ROOT:?Set CMSC723_ROOT to the staged project directory}"
model_kind="${1:?Specify bertweet, qwen17, or qwen4}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export HF_HOME="$project_root/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$project_root/cache/xdg"
# DeepSpeed is imported by Accelerate even for single-GPU Trainer jobs.
# Its GPU compatibility probe requires nvcc from a matching CUDA toolkit.
export CUDA_HOME="${CMSC723_CUDA_HOME:-/opt/common/cuda/cuda-12.8.1}"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  printf 'CUDA compiler missing: %s/bin/nvcc\n' "$CUDA_HOME" >&2
  exit 1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export TMPDIR="${SLURM_TMPDIR:-/tmp}/cmsc723-${USER}-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="$TMPDIR/triton"
export TORCH_EXTENSIONS_DIR="$TMPDIR/torch_extensions"
export OMP_NUM_THREADS=4
export PYTHONPATH="$project_root/deps${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME"
cd "$project_root/repo"
python_bin=/fs/nexus-scratch/jxu0818/venvs/opsd-cu121/bin/python
model_args=()
case "$model_kind" in
  bertweet) batch_size=8; accumulation=4; eval_batch=32
    model_args=(--model-path "$(cat "$project_root/bertweet_snapshot.txt")") ;;
  qwen17) batch_size=4; accumulation=8; eval_batch=16
    model_args=(--model-path "${CMSC723_QWEN17:?Set cached Qwen snapshot path}") ;;
  qwen4) batch_size=2; accumulation=16; eval_batch=8
    model_args=(--model-path "${CMSC723_QWEN4:?Set cached Qwen snapshot path}") ;;
  *) printf 'Unsupported model: %s\n' "$model_kind" >&2; exit 2 ;;
esac
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
common=(--model "$model_kind" --data-root "$project_root/repo"
        --batch-size "$batch_size" --gradient-accumulation "$accumulation"
        --eval-batch-size "$eval_batch" --seed 42 --epochs 3 --max-length 128)
srun "$python_bin" scripts/train_sarcasm.py "${common[@]}" "${model_args[@]}" \
  --smoke --output-dir "$project_root/runs/smoke_${model_kind}"
srun "$python_bin" scripts/train_sarcasm.py "${common[@]}" "${model_args[@]}" \
  --output-dir "$project_root/runs/${model_kind}_clean_seed42"
