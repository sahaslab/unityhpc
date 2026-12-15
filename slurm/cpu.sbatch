#!/bin/bash
# CPU-only job (e.g. CPU-bound RL envs, evaluation, data prep). Same preemption handling as gpu.sbatch.
#   sbatch slurm/cpu.sbatch "python evaluate.py"
#   sbatch -c 64 --mem=128G slurm/cpu.sbatch "python rollouts.py"
#SBATCH --job-name=cpu
#SBATCH --partition=cpu-preempt,cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

source "${UNITYHPC_DIR:-$HOME/unityhpc}/slurm/lib.sh"
run_all "$@"
