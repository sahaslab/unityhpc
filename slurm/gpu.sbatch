#!/bin/bash
# One GPU job that survives preemption and time limits (see slurm/lib.sh).
#   sbatch slurm/gpu.sbatch "python train.py seed=1"
#   sbatch -p gpu-preempt-highvram,gpu-highvram -C a100 -t 2-00:00:00 slurm/gpu.sbatch "python train.py"
# Any #SBATCH value below can be overridden on the sbatch command line. The account comes from
# SBATCH_ACCOUNT, which cluster/env.sh sets (without it Slurm uses your default account).
# Pass several quoted commands to run them side by side on the same GPU.
#SBATCH --job-name=gpu
#SBATCH --partition=gpu-preempt,gpu
#SBATCH --constraint=sm_75
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

source "${UNITYHPC_DIR:-$HOME/unityhpc}/slurm/lib.sh"
run_all "$@"
