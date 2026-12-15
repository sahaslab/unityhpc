# Source this on the cluster (interactive shells and every job) to get the toolkit environment:
#   source ~/unityhpc/cluster/env.sh
# Works in bash and zsh. Needs config.env next to it, which `unity init` writes.

UNITYHPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
if [ ! -f "${UNITYHPC_DIR}/config.env" ]; then
    echo "unityhpc: ${UNITYHPC_DIR}/config.env is missing; run 'unity init <ssh-host>' on your laptop" >&2
    return 1
fi
source "${UNITYHPC_DIR}/config.env"
UNITY_USER="${USER}"
source "${UNITYHPC_DIR}/lab.env"
export UNITYHPC_DIR UNITY_USER LAB_ACCOUNT LAB_WORK LAB_ENVS LAB_SHARED USER_WORK USER_CODE USER_RUNS LAB_ENV

# Default Slurm account for sbatch/srun/salloc in this shell and the jobs it submits
export SBATCH_ACCOUNT="${LAB_ACCOUNT}"
export SLURM_ACCOUNT="${LAB_ACCOUNT}"
export SALLOC_ACCOUNT="${LAB_ACCOUNT}"

# Keep caches off the small home directory and on /work (same filesystem as the envs,
# so uv can hardlink instead of copy)
export CONDA_PKGS_DIRS="${USER_WORK}/.cache/conda-pkgs"
export UV_CACHE_DIR="${USER_WORK}/.cache/uv"
export PIP_CACHE_DIR="${USER_WORK}/.cache/pip"
export HF_HOME="${USER_WORK}/.cache/huggingface"
export TORCH_HOME="${USER_WORK}/.cache/torch"
export WANDB_DIR="${USER_RUNS}"
export WANDB_CACHE_DIR="${USER_WORK}/.cache/wandb"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"

module load conda/latest >/dev/null 2>&1

# Activate the default env if it exists and nothing else is active
if [ -d "${LAB_ENV}" ] && [ -z "${CONDA_PREFIX:-}" -o "${CONDA_DEFAULT_ENV:-}" = "base" ]; then
    conda activate "${LAB_ENV}"
fi
