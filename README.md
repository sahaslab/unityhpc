<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="unityhpc" width="420">
  </picture>
</h1>

<p align="center">
  <code>unity</code> runs your training jobs, sweeps and notebooks on the Unity cluster from your laptop.
</p>

<p align="center">
  <img alt="Cluster Unity" src="https://img.shields.io/badge/cluster-Unity-333333">
  <img alt="Scheduler Slurm" src="https://img.shields.io/badge/scheduler-Slurm-333333">
  <img alt="Shell bash" src="https://img.shields.io/badge/shell-bash-333333?logo=gnubash&logoColor=white">
</p>

## Install

```bash
git clone <repository-url> unityhpc
ln -s "$PWD/unityhpc/bin/unity" ~/.local/bin/unity
unity init unity
```

Before you run `init`, register an ssh key with Unity and make an ssh alias that logs in without a
password. The [Unity SSH docs](https://unityhpc.org/documentation/connecting/ssh/) show how. Give
the alias to `init` as its argument.

`init` does these steps:

1. It lists your Slurm accounts and the fairshare of each one. Fairshare is the priority that Slurm
   gives your account, based on recent use.
2. It selects the account with the highest fairshare that also has group storage.
3. It writes `~/.config/unityhpc/config` on your laptop, and it installs the toolkit in
   `~/unityhpc` on the cluster.

Then add this line to your shell startup file on the cluster:

```bash
source ~/unityhpc/cluster/env.sh
```

## Common tasks

### Train on a GPU

```bash
cd my-project
unity gpu -- "python train.py seed=1"
unity log <jobid> -f
```

`gpu` copies the current folder to your space on the cluster, and then submits the command there.
The job gets 1 GPU that current PyTorch supports, 8 CPUs and 12 hours, and it uses your account.

The 12-hour limit doesn't limit the length of your training. When Slurm preempts the job or the job
reaches its time limit, your program gets SIGTERM. Your program then saves a checkpoint, and the job
goes back into the queue. To give other `sbatch` options, put them before `--`, for example
`-p gpu-preempt-highvram -C a100 -t 2-00:00:00`.

### Run a sweep

```bash
unity sweep cmds.txt 4
unity bg "python train.py -m hydra/launcher=unity_gpu seed=0,1,2,3"
```

`sweep` runs each line of `cmds.txt` as one task of a job array, and it puts 4 tasks on each GPU.
Small RL policies seldom use a full GPU, so several tasks can share one.

`bg` starts a Hydra sweep on the login node, and it continues after you log out. The
[`rl`](rl) example has Hydra launchers that submit each run as a separate job.

### Estimate GPU start times

```bash
unity gpus -m -e
unity gpus -m -e -g 2 -C vram48 -T 2-00:00:00
```

`gpus` shows the free GPUs by type and partition, the fairshare of your accounts, your GPU limits,
and the GPUs you use now. With `-e`, it also estimates a start time for each partition that you can
use.

The estimates can be very different between partitions. For example, on one busy evening, small
GPUs on `gpu-preempt` started in 10 minutes, but A100 GPUs on `gpu-highvram` needed 4 days. With
`-q short`, a 4-hour A100 job started in 10 minutes.

### Work interactively

```bash
unity interactive
unity attach <jobid>
unity tb
```

`interactive` opens a shell on a GPU node for 4 hours. `attach` opens a shell inside a running job,
so that you can run `nvitop` or `htop`. `tb` starts TensorBoard for your runs at
`http://localhost:6006`.

## Commands

| Command | What it does |
| --- | --- |
| `unity init` | Finds your user, accounts and storage, writes the config and installs the toolkit. |
| `unity setup` | Copies the toolkit and config to the cluster again, after a `git pull` or an edit. |
| `unity config` | Shows the config. |
| `unity env` | Builds a conda env for your group with uv, as a CPU job. |
| `unity sync` | Copies the current folder to the cluster. |
| `unity pull` | Copies the results back to your laptop. |
| `unity gpu` | Submits commands as a GPU job. |
| `unity cpu` | Submits commands as a CPU job. |
| `unity sweep` | Submits a file of commands as a job array, with several tasks on each GPU. |
| `unity run` | Runs a command in the project folder on the login node. |
| `unity bg` | Runs a command on the login node in the background. |
| `unity interactive` | Opens a shell on a compute node. |
| `unity q` | Lists your jobs, with their state and estimated start time. |
| `unity log` | Prints a job's output, or follows it. |
| `unity gpulog` | Shows a job's GPU use, one line for each minute. |
| `unity attach` | Opens a shell inside a running job. |
| `unity eff` | Shows how much of its CPU and memory a finished job used. |
| `unity hist` | Lists your recent jobs. |
| `unity cancel` | Cancels one job, or all of your jobs. |
| `unity gpus` | Shows GPU availability, your GPU access and start time estimates. |
| `unity usage` | Shows your group's storage and fairshare. |
| `unity tb` | Starts TensorBoard and shows it on your laptop. |
| `unity ssh` | Opens a shell on the login node, or runs a command there. |

Run `unity help` to see the options. Each job command copies your project to the cluster first,
but it doesn't copy `.git`, logs, runs or checkpoints. `cancel all` cancels all of your jobs, so
check the list from `unity q` first.

## Checkpoint and resume requirements

The job templates in [`slurm`](slurm) stop a job and put it back into the queue, but only your
program can save its own state. Your program must do these four things:

1. Write to a run folder that has the name of the run, not the time, so that a restarted job finds
   the same folder.
2. Save a checkpoint every few minutes. Write it to a temporary file first, and then rename the
   file.
3. When it starts, load the checkpoint if one exists.
4. When it gets SIGTERM, finish the current step, save a checkpoint and exit in less than 15
   minutes.

[`rl/train.py`](rl/train.py) is a small PPO trainer that does all four. It also has Hydra configs,
and launchers that submit Hydra sweeps to Slurm.

## Configuration

```bash
UNITY_HOST="unity"                      # ssh alias
UNITY_USER="netid_school_edu"           # cluster username
UNITY_DIR="unityhpc"                    # toolkit folder on the cluster, relative to home
LAB_ACCOUNT="pi_someone_school_edu"     # Slurm account for every job
LAB_WORK="/work/pi_someone_school_edu"  # group storage
```

`init` writes these settings to `~/.config/unityhpc/config`, and it copies the file to the cluster.
To use different values, give `--account`, `--work` or `--dir` to `init`. Or edit the file, and
then run `unity setup`.

[`lab.env`](lab.env) makes other paths from these settings, for example your runs folder and the
shared envs folder. You can set any of those paths in the config to override them. To keep two
setups, for example one for each account, set `UNITY_CONFIG` to the path of a second config file.

## Documentation

[`docs/guide.md`](docs/guide.md) is the full guide to Unity for ML and RL work. It covers accounts
and fairshare, partitions and preemption, GPU selection, the policy for idle GPUs, storage, envs,
OnDemand and VS Code, and the cluster rules. The facts that the guide marks as *measured* were
checked on the cluster in December 2026.

## Development

```bash
UNITY_CONFIG=/tmp/unity-test.config unity init unity --dir unityhpc-test
```

Use a second config and `--dir` to install a separate copy of the toolkit on the cluster, and test
your changes in that copy. Don't change the main install while you have jobs in the queue, because
waiting and requeued jobs load `cluster/env.sh` and `slurm/lib.sh` from it when they start.

To check the scripts, run `bash -n` on them. [`assets/logo.py`](assets/logo.py) draws the logo.
