#!/bin/bash
# Short GPU job for tests and benchmarks: sbatch gpu_job.sh <python arguments>
#SBATCH --job-name=ctfb-tabpfn-test
#SBATCH --account=amath
#SBATCH --partition=gpu-rtx6k
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TABPFN_DISABLE_TELEMETRY=1 TABPFN_NO_BROWSER=1
export TABPFN_MODEL_CACHE_DIR=/mmfs1/gscratch/amath/alexeyy/.cache/tabpfn
export HF_HOME=/mmfs1/gscratch/amath/alexeyy/.cache/huggingface HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SLURM_SUBMIT_DIR"
exec .venv/bin/python "$@"
