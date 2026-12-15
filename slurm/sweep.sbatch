#!/bin/bash
# Job array over a file of commands, one command per line (blank lines and # comments skipped).
# PER_TASK commands are packed onto each task's GPU and run side by side: small RL networks
# rarely use a whole GPU, so 2-4 seeds per GPU often finishes a sweep several times faster.
#
#   N=$(grep -cvE '^\s*(#|$)' cmds.txt)            # number of commands
#   sbatch --array=0-$(( (N + 3) / 4 - 1 ))%16 --export=ALL,PER_TASK=4 slurm/sweep.sbatch cmds.txt
# (`unity sweep cmds.txt 4` does this arithmetic for you)
# %16 caps how many tasks run at once. Each command should write to its own run directory.
#SBATCH --job-name=sweep
#SBATCH --partition=gpu-preempt,gpu
#SBATCH --constraint=sm_75
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

source "${UNITYHPC_DIR:-$HOME/unityhpc}/slurm/lib.sh"

CMDS_FILE="$1"
PER_TASK="${PER_TASK:-1}"
FIRST=$(( SLURM_ARRAY_TASK_ID * PER_TASK + 1 ))
LAST=$(( FIRST + PER_TASK - 1 ))
mapfile -t TASK_CMDS < <(grep -vE '^\s*(#|$)' "${CMDS_FILE}" | sed -n "${FIRST},${LAST}p")
run_all "${TASK_CMDS[@]}"
