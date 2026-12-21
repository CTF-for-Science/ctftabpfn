#!/bin/bash
# Build the TabPFN-TS environment for the buildings dataset in ./.venv.
# Run it inside a Slurm job, from this folder:  sbatch setup_env.sh
#SBATCH --job-name=ctfb-env-tabpfn
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=setup_env.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-$$" UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT
uv venv --clear --python 3.12 .venv
uv pip install --python .venv/bin/python "tabpfn-time-series==1.4.0" "tabpfn==10.5.0" "ray[tune]" pytest -e ../..
.venv/bin/python -c "import ray, torch, tabpfn, tabpfn_time_series; print('torch', torch.__version__)"
