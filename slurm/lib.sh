# Sourced by the *.sbatch templates. Runs commands so that they survive preemption and
# time limits:
#   - SIGTERM (preemption, scancel) is forwarded to the commands, which should checkpoint
#     and exit (within 15 minutes on preemption, 30 seconds on scancel). A preempted job
#     then requeues itself; a cancelled one stays cancelled.
#   - SIGUSR1 (sent by --signal=B:USR1@600, ten minutes before the time limit) is forwarded
#     as SIGTERM too, and then the job requeues itself to continue from the checkpoint.
# The commands see RUN_RESTART_COUNT (0 on the first start) and should resume from their
# own checkpoints when restarted.

source "${UNITYHPC_DIR:-$HOME/unityhpc}/cluster/env.sh"

export RUN_RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"
JOB_START="${SECONDS}"
CHILDREN=()
REQUEUE=0

job_header() {
    echo "=== job ${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+ (array task ${SLURM_ARRAY_TASK_ID})} on $(hostname) partition=${SLURM_JOB_PARTITION} account=${SLURM_JOB_ACCOUNT} restart=${RUN_RESTART_COUNT} $(date -Is)"
    echo "=== cpus=${SLURM_CPUS_PER_TASK:-1} mem=${SLURM_MEM_PER_NODE:-?}M cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-none} env=${CONDA_PREFIX:-none}"
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    fi
}

gpu_monitor() {
    # One line per GPU per minute: spot under-used GPUs with `unity gpulog <jobid>`
    local id="${SLURM_JOB_ID}"
    if [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
        id="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    fi
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 60 \
            >> "${SLURM_SUBMIT_DIR}/logs/${SLURM_JOB_NAME}-${id}.gpu.csv" &
    fi
}

forward_term() {
    echo "=== $1 at $(date -Is): asking ${#CHILDREN[@]} process(es) to checkpoint and exit"
    local pid
    for pid in "${CHILDREN[@]}"; do
        kill -TERM -- "-${pid}" 2>/dev/null
    done
}

on_usr1() {
    # --signal=B:USR1@600 fires at once when the time limit is 10 minutes or less; requeueing
    # then would loop forever, so let such short jobs run to their limit instead.
    if [ $(( SECONDS - JOB_START )) -lt 120 ]; then
        echo "=== time limit is too short for the 10-minute warning; not requeueing, job ends at its limit"
        return
    fi
    REQUEUE=1
    forward_term "time limit near"
}

on_term() {
    # A preempted job that exits by itself during the grace period may end as COMPLETED
    # instead of being requeued, so requeue it ourselves. A plain scancel has no PreemptTime.
    if ! scontrol show job "${SLURM_JOB_ID}" | grep -q "PreemptTime=None"; then
        REQUEUE=1
    fi
    forward_term "SIGTERM (preempted or cancelled)"
}

# run_all CMD [CMD ...]: each argument is one shell command; all run concurrently
run_all() {
    trap on_usr1 USR1
    trap on_term TERM
    job_header
    gpu_monitor
    local cmd
    for cmd in "$@"; do
        echo "=== start: ${cmd}"
        # own process group, so SIGTERM reaches everything the command started
        setsid bash -c "${cmd}" &
        CHILDREN+=($!)
    done
    local status=0
    local pid
    local rc
    for pid in "${CHILDREN[@]}"; do
        wait "${pid}"
        rc=$?
        # wait returns early (rc > 128) when a trap fires; keep waiting until the process is gone
        while [ "${rc}" -gt 128 ] && kill -0 "${pid}" 2>/dev/null; do
            wait "${pid}"
            rc=$?
        done
        if [ "${rc}" -ne 0 ]; then
            status="${rc}"
        fi
    done
    if [ "${REQUEUE}" = 1 ]; then
        echo "=== requeueing ${SLURM_JOB_ID} to continue from checkpoint"
        scontrol requeue "${SLURM_JOB_ID}"
    fi
    echo "=== done status=${status} $(date -Is)"
    return "${status}"
}
