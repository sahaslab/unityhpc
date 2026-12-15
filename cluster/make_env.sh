#!/bin/bash
# Create (or update) a lab conda env with uv-installed packages.
# Run on a compute node, not the login node:
#   srun -p cpu-preempt -c 8 --mem=16G -t 1:00:00 bash ~/unityhpc/cluster/make_env.sh [name] [requirements.txt]
set -euo pipefail

source "$(dirname "$0")/env.sh"

NAME="${1:-rl}"
REQS="${2:-${UNITYHPC_DIR}/cluster/requirements-rl.txt}"
PREFIX="${LAB_ENVS}/${NAME}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

mkdir -p "${LAB_ENVS}" "${CONDA_PKGS_DIRS}" "${UV_CACHE_DIR}"

if [ ! -d "${PREFIX}" ]; then
    conda create -y -p "${PREFIX}" "python=${PYTHON_VERSION}"
fi
conda activate "${PREFIX}"
pip install -q uv
uv pip install -r "${REQS}"

# Let other lab members use the env
chmod -R g+rX "${PREFIX}"

python --version
uv pip list 2>/dev/null | grep -iE "^(torch|jax|jaxlib|tensorflow) " || true
echo "env ready: conda activate ${PREFIX}"
