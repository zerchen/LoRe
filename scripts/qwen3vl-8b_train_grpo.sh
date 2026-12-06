#!/bin/bash
#SBATCH --job-name=lore-rl-qwen3vl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=71:59:59
#SBATCH --output=./outputs/output_logs/%x_%j.out
#SBATCH --error=./outputs/output_logs/%x_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p outputs/output_logs

if [ ! -f .venv/bin/activate ]; then
  echo ".venv/bin/activate not found. Run the project setup first." >&2
  exit 1
fi

source .venv/bin/activate

export HF_HOME="${PWD}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
mkdir -p "${HF_DATASETS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${TRANSFORMERS_CACHE}"

srun --ntasks=1 --ntasks-per-node=1 \
  python3 -m areal.launcher.local trains/grpo.py \
  --config configs/qwen3vl-8b_grpo.yaml \
  trial_name="${TRIAL_NAME:-qwen3vl-$(date +%Y-%m-%d-%H-%M-%S)}" \
  "$@"
