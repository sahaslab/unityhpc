# Notes for coding agents

Read README.md first, and then docs/guide.md, which is the full guide. This file lists the rules
that an agent must follow to work safely on the cluster. If the current user keeps personal notes,
they are in AGENTS.local.md or CLAUDE.local.md, and git ignores both files.

## Configuration

- The user's settings are in `~/.config/unityhpc/config`, or in the file that `$UNITY_CONFIG`
  points to. The file gives the ssh host alias, the cluster username, the Slurm account and the
  group storage folder. Read the file, or run `unity config`, instead of guessing the values.
- If the file doesn't exist, the user must run `unity init <ssh-host>`.

## Cluster access

- Connect with `ssh $UNITY_HOST`, which uses a key. The login shell on the cluster can be zsh, so
  put a remote command with several words in `bash -lc '...'`. Or use `bin/unity ssh "<cmd>"`,
  which also loads `cluster/env.sh`.
- Use the `bin/unity` commands instead of your own ssh commands when one exists. To check jobs,
  use `unity q` and `unity log <id>`.

## Jobs

- Every job must use the configured account. The job templates get the account from
  `SBATCH_ACCOUNT`, which `cluster/env.sh` sets. A plain `sbatch` in a shell without `env.sh` uses
  the user's Slurm default account.
- Don't run training, builds or env creation on the login node. Use `srun` or `sbatch` for them,
  even for small work (for example `-p cpu-preempt -c 2`).
- To estimate start times, use `unity gpus -m -e`, or use `sbatch --test-only` with one partition
  in each call. With a list of partitions, `--test-only` reports the start time of the slowest
  partition.

## Changes to the toolkit

- Don't run `unity setup` while the user has jobs in the queue or running, unless the change is
  compatible with those jobs. Waiting and requeued jobs load `cluster/env.sh` and `slurm/lib.sh`
  from `~/$UNITY_DIR` when they start.
- Test changes in a separate install, with a second config and `--dir`.
- Python in this repo uses double quotes, `%` formatting, `def main()` first, type annotations,
  one argument per line in definitions with more than one argument, and no try/except.

## Files and data

- Don't edit the user's dotfiles on the cluster (`~/.zshrc`, `~/.bashrc`) unless the user agrees.
  Don't change other users' folders in the group's `/work` folder.
- Group storage is shared and has a limit, often 1 TB. Run `unity usage` before you write large
  outputs. Put large temporary data in a scratch workspace (`ws_allocate`).
- Don't commit personal data, for example usernames, account names, job ids, or hostnames that are
  not examples.
