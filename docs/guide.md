# Unity cluster guide for ML and RL jobs

The guide below is the full reference for `unityhpc`. First install and set up the toolkit as
the [README](../README.md) describes.

Facts marked *(measured)* were checked on Unity in December 2026. The other facts come from the
Unity docs. Queue times and free GPUs change every hour, so check them live with
`unity gpus -m -e`.

## 1. Setup and first job

You need an ssh key registered with Unity, and an ssh host alias that logs in without a password
([Unity SSH docs](https://unityhpc.org/documentation/connecting/ssh/)). Then run the commands
below on your laptop.

```bash
git clone <this repo> && cd unityhpc
ln -s "$PWD/bin/unity" ~/.local/bin/unity     # or add bin/ to PATH
unity init unity                              # your ssh alias; detects user, account, storage
```

`unity init` prints your Slurm accounts and their fairshare. Fairshare is a Slurm score that
compares an account's past usage with its share of the cluster, and it sets job priority.
`unity init` picks the account with the highest fairshare that has a writable `/work/<account>`
directory. It then writes `~/.config/unityhpc/config` and installs the toolkit in `~/unityhpc`
on the cluster. To override its choices, use `--account`, `--work` or `--dir`. You can also edit
the config and run `unity setup`.

```bash
unity env                                    # build the default environment as a CPU job (once per group)
cd rl
unity gpu -- "python train.py seed=1"        # one run on one GPU
unity q                                      # queue status
unity log <jobid> -f                         # follow output
unity tb                                     # TensorBoard at http://localhost:6006
```

On the cluster, add the line below to `~/.zshrc` (or `~/.bashrc`), so that every shell gets the
setup.

```bash
source ~/unityhpc/cluster/env.sh
```

The line sets the Slurm account and activates the default software environment. It also moves
caches (conda, uv, pip, HuggingFace, torch, wandb) from home to `/work`.

### Configuration file

```bash
# ~/.config/unityhpc/config (laptop), copied to ~/unityhpc/config.env (cluster)
UNITY_HOST="unity"                    # ssh alias
UNITY_USER="netid_school_edu"         # cluster username
UNITY_DIR="unityhpc"                  # toolkit location on the cluster, relative to home
LAB_ACCOUNT="pi_someone_school_edu"   # Slurm account for every job
LAB_WORK="/work/pi_someone_school_edu"  # group storage
```

`lab.env` defines the paths that come from the config (`USER_WORK`, `USER_RUNS`, `LAB_ENVS`,
`LAB_ENV`, ...). You can override each path in the config. To keep several setups, e.g. one per
account, set `UNITY_CONFIG` to another file.

## 2. Slurm account selection

Most users belong to two kinds of account. The first is their PI's account (`pi_<pi>_<school>`),
which the group shares. The second is often an institution-wide account (for example
`pi_general_<school>`), which everyone at the school shares. Job priority depends on the
account's fairshare. Slurm reports fairshare as LevelFS, and a value above 1 means that the
account has used less than its share. A busy shared account can have a fairshare near 0, while a
group account is far above 1. On Unity the difference was about 3 days of queue time for the same
A100 request *(measured with `sbatch --test-only`)*.

`unity init` picks the account with the highest fairshare. `cluster/env.sh` exports the account
as `SBATCH_ACCOUNT`/`SALLOC_ACCOUNT`, so every job that you submit through the toolkit uses it.
To make the account your default everywhere, run the command below once on the cluster. The
default then also applies to OnDemand and to a plain `sbatch` in a shell without `env.sh`.

```bash
unity-slurm-set-default-account <account>
```

The caps on general partitions (section 3) apply per account. A group account therefore has its
own GPU and CPU caps, and it doesn't share them with the whole school.

## 3. Partitions

A partition is a named group of nodes with its own limits. Every general partition has a 5-day
maximum time limit and a 1-hour default time limit. You don't need `--qos=long` any more. Older
doc pages still say 48 h with `--qos=long`, but those pages are out of date.

| Partition | GPUs | Preemptible | Cap *(measured)* | Use for |
|---|---|---|---|---|
| `gpu-preempt` | < 40 GB (2080 Ti, L4, A16, V100, TITAN X, ...) | yes | 64 GPUs per account | most RL runs and sweeps |
| `gpu` | same as above | no | 64 GPUs per account | runs that must not be interrupted |
| `gpu-preempt-highvram` | >= 40 GB (A100, L40S, A40, H100, H200) | yes | 16 per account, 8 per user | large models, big batches |
| `gpu-highvram` | >= 40 GB (A100, L40S, A40, H100, RTX 8000) | no | 16 per account, 8 per user | same as `gpu-preempt-highvram`, when you can't checkpoint |
| `cpu-preempt` | none | yes | none | CPU-bound RL environment rollouts, evaluation, data preparation |
| `cpu` | none | no | 512 cores per account | same as `cpu-preempt`, without interruption |
| `arm-gpu` | GH200 (ARM CPU) | no | 2 nodes per user | only with an ARM build of your software environment |
| `power9-gpu` | V100 (POWER9 CPU) | no | none | only with a POWER9 build; x86 software environments and wheels do not run |
| `mpi` | none | no | 4 nodes | multi-node MPI (request form) |

Partitions named after groups (`gpupod-*`, `superpod-a100`, `ials-gpu`, ...) belong to groups
that bought hardware, and only the accounts of those groups can use them. `unity gpus` shows
which of these partitions your accounts can use.

Jobs on a `*-preempt` partition can be preempted *(measured: `PreemptMode=REQUEUE`,
`PreemptExemptTime=02:00:00`, `GraceTime=900`)*. Preemption means that Slurm stops a running job
to start a job with higher priority. A job on a `*-preempt` partition runs for at least 2 hours,
and after that a higher-priority job can stop it. The steps are as follows. First, Slurm sends
SIGTERM to the job. Second, Slurm waits 15 minutes. Third, Slurm kills the job and puts it back
in the queue (requeue). With the templates in this repo, the job saves a checkpoint and continues
from it when it starts again.

You can list several partitions, and Slurm then starts the job on the partition where it can
start first. The templates use `--partition=gpu-preempt,gpu`.

Before a big submission, check the estimated start times. Use `unity gpus -e` to check every
partition you can use. You can also use `sbatch --test-only` by hand, with one partition per
call.

```bash
unity gpus -m -e                         # 1 GPU, 12 h, every partition you can use
unity gpus -m -e -g 2 -C vram48 -T 2-00:00:00
sbatch --test-only -p gpu-preempt -C sm_75 -G 1 -t 1-00:00:00 --wrap=true
```

With a partition list such as `gpu-preempt,gpu`, `--test-only` reports the estimate for the
slowest partition *(measured: `gpu-preempt,gpu` said 8 h while `gpu-preempt` alone said 10 min)*.
Real jobs that you submit with a list do start on the partition that is free first.

Typical start times *(measured on a busy evening, one GPU)* were as follows. Small modern GPUs on
`gpu-preempt` and CPUs on `cpu-preempt` started in about 10 to 15 minutes. The non-preemptible
`gpu` and `cpu` partitions took 8 hours to 2 days. GPUs with 40 GB or more took 1 day on
`gpu-preempt-highvram` and 4 days on `gpu-highvram`, and H100s took about a week.

The `short` QoS is the fastest way to get a big GPU. A QoS (quality of service) is a set of
limits and priority that you add to a job with `-q`. The `short` QoS allows one job per user, for
up to 4 hours, with higher priority. With `-q short`, an A100/L40S-class request went from about
1 day to 10 minutes on `gpu-preempt-highvram`, and from 4 days to 5 hours on `gpu-highvram`
*(measured)*. Use the `short` QoS for debugging and short experiments.

Only `cpu` jobs with the `extended-exception` QoS can run longer than 5 days, and that QoS needs
an application form. For GPU jobs, use checkpoints instead. The templates already save and load
checkpoints.

## 4. GPU types and constraints

Request a GPU with `-G 1` (or `--gpus=1`). Specify the GPU type with `--constraint` (`-C`).

Use `-C sm_75` or newer. Current PyTorch wheels (2.15, CUDA 13.2, pinned in
`cluster/requirements-rl.txt`) support only compute capability 7.5 and newer *(measured)*.
Without a constraint, `gpu-preempt` often gives you a TITAN X or GTX 1080 Ti, and PyTorch fails
on them. About 500 of the GPUs on `gpu-preempt` are of these types. Constraint features are
cumulative. For example, a node with `sm_80` also has `sm_75`, so `-C sm_75` means "7.5 or
newer". The same holds for `vramNN`, which means "at least NN GB".

| Constraint | You get | VRAM | Partition |
|---|---|---|---|
| `sm_75` | 2080 Ti, L4, A16, A4000, RTX PRO 6000 MIG slices | 11 to 24 GB | `gpu`, `gpu-preempt` |
| `sm_89` | L4 | 24 GB | `gpu`, `gpu-preempt` |
| `a100` / `a100-80g` | A100 40/80 GB | 40/80 GB | `*-highvram` |
| `l40s` | L40S | 48 GB | `*-highvram` |
| `h100` | H100 | 80 GB | `*-highvram` |
| `vram48` | L40S, A40, RTX 8000, A100, H100 | >= 48 GB | `*-highvram` |

Combine features with `&`, e.g. `-C "sm_75&vram23"`. To list all features, run
`unity-slurm-list-constraints`. To see live availability, run `unity gpus`.

Unity kills jobs that leave a high-VRAM GPU idle. Since June 2026, jobs on GPUs with 40 GB or
more that don't use the GPU are terminated after a 2-hour grace period. Users with repeat cases
can lose access to the queue. Many RL jobs are limited by RL environment steps on the CPU, and
they leave a big GPU idle. Follow the rules below.

- Run small-network RL (MLP policies, Atari-size CNNs) on `gpu-preempt` with `-C sm_75`, not on A100s.
- Pack several seeds on one GPU (section 6).
- Use the high-VRAM partitions for GPU-side simulation (MJX, Isaac, Brax), large models or large batches.
- Check GPU use with `unity gpulog <jobid>`. Every template job writes one line of GPU utilisation per minute.

For small RL models, CPU speed often matters more than the GPU. For example, the example PPO run
did about 6,800 RL environment steps/s on an A16 node with a new AMD CPU. The same run did 2,200
steps/s on a 2080 Ti node with an older Intel CPU, and 8,600 steps/s with `cuda=false` on a
`cpu-preempt` node with no GPU *(measured)*. For MLP policies on CPU-simulated RL environments,
the CPU partitions are often the fastest and least busy option. Benchmark `cuda=false` on
`cpu-preempt` first. When RL environment steps take most of the run time, use
`--prefer=x86_64_v4` or a CPU feature such as `-C zen4`.

## 5. Job submission

Run all job commands from your project directory on the laptop. `unity` first syncs the directory
with rsync to `<work>/<user>/code/<project>`, and it skips `.git`, outputs, logs and checkpoints.
Then `unity` submits the job from the synced directory. Logs go to `logs/<name>-<jobid>.out` in
the synced directory.

```bash
unity gpu -- "python train.py seed=1"                       # defaults: gpu-preempt,gpu, sm_75, 8 CPUs, 32G, 12h
unity gpu -t 2-00:00:00 -J long -- "python train.py total_steps=1e8"
unity gpu -p gpu-preempt-highvram,gpu-highvram -C a100 --mem=128G -- "python big.py"
unity gpu -q short -p gpu-preempt-highvram -C l40s -t 4:00:00 -- "python debug.py"
unity gpu -- "python train.py seed=1" "python train.py seed=2"   # two runs share one GPU
unity cpu -c 32 --mem=64G -- "python rollouts.py"
unity bg "python train.py -m hydra/launcher=unity_gpu seed=0,1,2,3"    # Hydra sweep (section 6)
unity interactive                                            # shell on a GPU node (4h)
unity interactive -p cpu-preempt -c 4 --mem=8G -t 2:00:00    # CPU shell
```

Put any `sbatch` option before `--`. Useful options include `--mail-type=FAIL,END,TIME_LIMIT_80`,
`--dependency=afterok:<jobid>`, `--prefer=x86_64_v4` (faster CPUs if available) and
`--constraint=localscratch` (node has NVMe at `/localscratch`). To request more than one GPU on a
node, also add `-N 1`.

On the cluster, with `env.sh` sourced, the templates work the same way, as the example below
shows.

```bash
cd $USER_CODE/myproject && mkdir -p logs
sbatch ~/unityhpc/slurm/gpu.sbatch "python train.py seed=1"
```

### Template behavior (slurm/lib.sh)

- With `--requeue --open-mode=append`, a preempted job goes back in the queue, and it appends to
  the same log.
- With `--signal=B:USR1@600`, the job asks your program to stop 10 minutes before the time limit,
  and then the job requeues itself. A 12-hour limit is therefore not a cap on training length,
  because the run continues in a new allocation. Short limits are fine, and they start sooner
  because of backfill (Slurm starts short jobs in gaps between larger jobs). With a limit of about
  12 minutes or less, the warning comes right at the start, so such jobs run to their limit.
- The templates pass both SIGTERM (from preemption or `scancel`) and the time-limit signal to
  your program as SIGTERM. When Slurm preempts the job, it sets `PreemptTime`, and the job
  requeues itself after your program exits. The job therefore does not end as COMPLETED.
  `RUN_RESTART_COUNT` tells your program how many times the job has restarted.
- Each job log starts with a header that shows the node, GPU, account and software environment.
  The templates also write a GPU utilisation log with one line per minute
  (`logs/<name>-<jobid>.gpu.csv`).

### Program requirements for preemption and requeue

Your program must handle preemption and requeue, as the steps below describe.

1. Write all outputs to a run directory with two properties. First, the directory name must
   not depend on the time, because a requeued job must find its own files. Second, the directory
   must be different for every run, because two runs that share a directory resume each other's
   checkpoints. `rl/conf/config.yaml` names the directory after the command-line overrides, e.g.
   `runs/ppo/env_id=Acrobot-v1,lr=0.001,seed=3`. `train.py` refuses to resume a checkpoint whose
   saved config is different.
2. Save a checkpoint every few minutes, with the model, optimizer, step counters and RNG states.
   Write the checkpoint to a temp file and then rename it, so that a kill during the save never
   corrupts the checkpoint.
3. On start, load the checkpoint if it exists.
4. On SIGTERM, set a flag and finish the current update. Then save and exit within 15 minutes.

`rl/train.py` shows all four steps (`request_stop`, `save_checkpoint`, `load_checkpoint`).
`unity cancel <jobid>` also triggers the save, because Slurm allows 30 seconds before it kills a
cancelled job. You can therefore resume a cancelled run later, if you submit the same command
again.

## 6. Parameter sweeps

With Hydra and submitit, each run becomes one task of a Slurm job array. A job array is a set of
similar jobs that you submit with one command.

```bash
cd rl
unity bg "python train.py -m hydra/launcher=unity_gpu seed=0,1,2,3,4 env_id=CartPole-v1,Acrobot-v1"
unity bg "python train.py -m hydra/launcher=unity_cpu cuda=false seed=0,1,2,3"
unity bg "python train.py -m hydra/launcher=unity_gpu hydra.launcher.constraint=a100 hydra.launcher.partition=gpu-preempt-highvram,gpu-highvram lr=1e-4,3e-4"
```

The launcher configs are in `rl/conf/hydra/launcher/`, and they take the account from
`LAB_ACCOUNT`. Runs go to `runs/<exp>/<overrides>`. The path has no timestamp, so when you submit
the same sweep again, it resumes unfinished runs and skips finished runs. Use a new `exp=` name
for a new experiment. The Hydra process waits on the login node until every job has finished.
The wait is light work and is allowed. Start the Hydra process with `unity bg`, which detaches
the process and prints the path of its log. Per-run logs are in `runs/<exp>/.submitit/<jobid>/`.
To watch a short sweep in the foreground, use `unity run`.

Command-file arrays work with any program, not only Hydra, and they can pack several runs on one
GPU.

```bash
for s in $(seq 0 31); do echo "python train.py exp=sweep1 seed=$s"; done > cmds.txt
unity sweep cmds.txt 4            # 32 commands, 4 per GPU = 8 array tasks, at most 32 at once
unity sweep cmds.txt 1 -C a100 -p gpu-preempt-highvram,gpu-highvram
```

Small RL policies rarely use more than 10 to 20% of a GPU. If you run 2 to 4 seeds per GPU, a
sweep finishes several times faster for the same GPU count, and GPU utilisation stays above the
idle-kill threshold. Scale `--cpus-per-task` and `--mem` with the number of packed runs, because
each run needs CPU cores for its RL environments. For example, use
`unity sweep cmds.txt 4 -c 16 --mem=64G`.

Plan your sweeps around the job limits *(measured)*. Each user can have up to 2000 submitted jobs
and 1000 running jobs, and the per-account GPU caps in section 3 also apply. To change the
concurrency of an array later, run `scontrol update jobid=<id> arraytaskthrottle=N`.

## 7. Storage

| Path | Size *(measured)* | Backed up | Use for |
|---|---|---|---|
| `~` (`/home/$USER`) | 100 GB per user | 3-day snapshots | dotfiles and `~/unityhpc`, nothing big |
| `/work/<account>` | 1 TB per group by default, shared by its members | 3-day snapshots | software environments, code, run outputs, checkpoints |
| `/scratch` workspaces | large, per user, 30 days | no | big temporary data, e.g. datasets in processing, replay buffers, sweep outputs before you prune them |
| `/datasets` | read-only | n/a | shared models and datasets (HuggingFace layout) |
| `/project/<account>` | 5 TB free on request (the PI emails hpc@umass.edu) | snapshots | long-term storage, not job I/O |
| `/tmp` (`$TMPDIR`) on compute nodes | local disk, about 400 GB on the node checked, shared with other jobs | no | fast scratch space per job; delete your files at the end of the job |

The toolkit uses the directory layout below, which `lab.env` defines.

```
/work/<account>/
  envs/            shared conda envs (group-readable): rl, ...
  shared/          shared data and checkpoints for the group
  <user>/code/     synced projects (unity sync)
  <user>/runs/     run outputs ($USER_RUNS)
  <user>/logs/     env-build logs
  <user>/.cache/   conda, uv, pip, HuggingFace, torch caches
```

Scratch workspaces last at most 30 days. You can extend a workspace, and Unity deletes it after
it expires. Release the workspaces that you don't need.

```bash
ws_allocate -m <email> -r 3 replay 30       # prints the path; reminder 3 days before expiry
ws_allocate -G <account> shared-data 30     # shared with your group
ws_list; ws_extend replay 30; ws_release replay
```

Many small files are slow on VAST storage. Keep datasets as a few large files (tar, HDF5,
parquet, webdataset shards). If a job reads the files repeatedly, copy them to `/tmp` at job
start.

Check usage with `unity usage`, which shows group disk use per user, scratch quota and fairshare.
You can buy more `/work` space in 1 TB steps. `/project` space is free in 5 TB steps, and the PI
requests it by email to hpc@umass.edu.

`/datasets/ai/` holds about 100 collections of shared models and data in HuggingFace cache layout
(llama, qwen, deepseek, gemma, imagenet, coco, kinetics, lerobot, ...). To use a collection, point
at its snapshot path, or set `HF_HOME=/datasets/ai/<dir>` for that process. To get a missing
collection, request it through the Unity software/dataset form, and don't download it into
`/work`.

## 8. Software environments

`unity env` builds `<work>/envs/rl` from `cluster/requirements-rl.txt` as a CPU job. The
requirements pin torch 2.15.0, and they include gymnasium with MuJoCo, hydra and submitit,
tensorboard, wandb and nvitop. The whole group can read the environment, so one member builds it
and everyone uses it. `cluster/env.sh` activates the environment.

Other software environments use the same convention, with conda for Python and then uv for
packages.

```bash
unity env myproj path/to/requirements.txt        # builds <work>/envs/myproj (about 5 minutes)
LAB_ENV=<work>/envs/myproj unity gpu -- "python ..."   # or set LAB_ENV in the config
```

You can also build a software environment by hand on a compute node.

```bash
srun -p cpu-preempt -c 8 --mem=16G -t 1:00:00 --pty bash
module load conda/latest
conda create -y -p $LAB_ENVS/myproj python=3.12
conda activate $LAB_ENVS/myproj
pip install uv && uv pip install -r requirements.txt
```

The Unity docs add the notes below.

- Don't run `conda init`, and don't install your own conda, because both break OnDemand shells.
  Use `module load conda/latest`.
- CUDA comes with the PyTorch wheel, so PyTorch doesn't need `module load cuda`. You need the
  module only to compile CUDA code (`module avail cuda`).
- For MuJoCo rendering on GPU nodes, set `MUJOCO_GL=egl`. `env.sh` sets it for you.
- For containers, use Apptainer (`apptainer pull docker://...`). Docker is not available.
- To add a Jupyter kernel for OnDemand, run `python -m ipykernel install --user --name rl`
  inside the software environment.

## 9. Interactive sessions

- For a terminal session, run `unity interactive` (GPU), or run `unity ssh` and then `salloc ...`.
  Run `salloc` inside `tmux` on the login node, because `salloc` ends when your ssh connection
  drops. Use an ssh alias for one fixed login node (e.g. `login8`), so that you always return to
  the same tmux server.
- To get into a running job, run `unity attach <jobid>` and then `nvitop` or `htop`.
- OnDemand (https://ood.unity.rc.umass.edu) provides JupyterLab, VS Code and a desktop. Sessions
  last at most 8 h. Select the partition, GPU count and account in the form.
- To use desktop VS Code on a compute node, follow the steps below.
  1. Add a ProxyJump rule for `*.unity.rc.umass.edu` through your login alias (see the Unity SSH
     docs).
  2. Start `unity interactive`, and run `hostname -f` in the session.
  3. Connect VS Code Remote-SSH to that hostname.
  4. Enable the "Lockfiles in Tmp" setting.
- Never compute on login nodes. You can edit files, use git and rsync, submit jobs and run
  TensorBoard on login nodes.

## 10. Job monitoring and resource efficiency

| Command | Shows |
|---|---|
| `unity q` | your jobs, state, reason, estimated start |
| `unity log <id> [-f]` | job output |
| `unity gpulog <id>` | GPU utilisation per minute |
| `unity eff <id>` | CPU and memory efficiency of a finished job (`seff`) |
| `unity hist [days]` | recent jobs with resources and state |
| `unity gpus` | free GPUs by type and partition, your accounts' fairshare, GPU caps per partition and what you and your accounts hold now |
| `unity gpus -m -e` | only partitions you can use, plus a start-time estimate for each (`-g`, `-C`, `-T`, `-A` set the request) |
| `unity gpus -a` | also every GPU node and GPU use by user (filter with `-t a100`, `-p preempt`) |
| `unity usage` | group storage and fairshare |
| `unity-slurm-account-usage`, `unity-slurm-job-time-usage` | on the cluster: account usage and wait times |

Set request sizes from the `unity eff` output. Requests far above actual use lower your account's
fairshare with no benefit, and smaller requests start sooner. A PI is a Slurm coordinator for
their account. A coordinator can cancel or hold the group's jobs and set per-user limits, e.g.
`sacctmgr modify user where name=<user> account=<account> set MaxTRES=gres/gpu=16`.

## 11. Cluster rules

- Each job can run for at most 5 days. On preemptible partitions, use checkpoints for any job
  longer than 2 h.
- Don't run CPU-only work in GPU partitions. Slurm rejects GPU-partition jobs without a GPU.
- Unity kills jobs that leave a high-VRAM GPU idle for 2 h.
- Unity locks accounts after 180 days without a login to https://account.unityhpc.org.
- Don't use HIPAA, CUI, EAR or ITAR data on Unity.
- For help, email hpc@umass.edu, ask in Slack `#help-desk`, or go to office hours on Tuesdays
  from 2:30 to 4 PM ET. To request a time extension, ask in Slack `#job-extensions`. Extensions
  are not guaranteed.
