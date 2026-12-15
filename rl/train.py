import os
import sys
import time
import signal
import subprocess
import random
import hydra
import torch
import numpy
import gymnasium
from typing import Callable
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

STOP_REQUESTED = False


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="config"
)
def main(cfg):
    signal.signal(signal.SIGTERM, request_stop)
    run_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    ckpt_path = os.path.join(run_dir, "checkpoint.pt")
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.cuda else "cpu")
    print("run_dir=%s device=%s restart=%s" % (run_dir, device, os.environ.get("RUN_RESTART_COUNT", "0")), flush=True)

    envs = gymnasium.vector.SyncVectorEnv(
        [make_env(cfg.env_id, cfg.seed + i) for i in range(cfg.num_envs)],
        autoreset_mode=gymnasium.vector.AutoresetMode.SAME_STEP
    )
    agent = Agent(
        obs_dim=int(numpy.prod(envs.single_observation_space.shape)),
        num_actions=int(envs.single_action_space.n),
        hidden=cfg.hidden
    ).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    # Resume
    state = {"update": 0, "global_step": 0}
    if os.path.exists(ckpt_path):
        saved = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
        assert saved == cfg, "%s holds a run with a different config" % run_dir
        state = load_checkpoint(ckpt_path, agent, optimizer)
        print("resumed from update %d (step %d)" % (state["update"], state["global_step"]), flush=True)
    else:
        seed_everything(cfg.seed)
        OmegaConf.save(cfg, os.path.join(run_dir, "config.yaml"))
    writer = SummaryWriter(os.path.join(run_dir, "tb"))

    # Training loop
    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = cfg.total_steps // batch_size
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs) + envs.single_observation_space.shape, device=device)
    act_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    rew_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    done_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    val_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    obs = torch.tensor(envs.reset(seed=cfg.seed + state["update"])[0], dtype=torch.float32, device=device)
    done = torch.zeros(cfg.num_envs, device=device)
    episode_returns = []
    start = time.time()
    start_step = state["global_step"]
    while state["update"] < num_updates and not STOP_REQUESTED:
        for t in range(cfg.num_steps):
            obs_buf[t] = obs
            done_buf[t] = done
            with torch.no_grad():
                action, logp, _, value = agent.act(obs)
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = value
            next_obs, reward, term, trunc, info = envs.step(action.cpu().numpy())
            rew_buf[t] = torch.tensor(reward, device=device)
            obs = torch.tensor(next_obs, dtype=torch.float32, device=device)
            done = torch.tensor(numpy.logical_or(term, trunc), dtype=torch.float32, device=device)
            # With SAME_STEP autoreset, stats of finished episodes are in final_info
            final = info.get("final_info", {})
            if "episode" in final:
                episode_returns.extend(final["episode"]["r"][final["_episode"]].tolist())
        state["global_step"] += batch_size

        with torch.no_grad():
            next_value = agent.value(obs)
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, done, next_value, cfg.gamma, cfg.gae_lambda)
        losses = ppo_update(agent, optimizer, cfg, obs_buf, act_buf, logp_buf, advantages, returns, envs.single_observation_space.shape)
        state["update"] += 1

        # Logging and periodic checkpoint
        if state["update"] % cfg.log_every == 0 and episode_returns:
            sps = (state["global_step"] - start_step) / (time.time() - start)
            mean_return = float(numpy.mean(episode_returns[-20:]))
            writer.add_scalar("charts/episode_return", mean_return, state["global_step"])
            writer.add_scalar("charts/sps", sps, state["global_step"])
            for name, value in losses.items():
                writer.add_scalar("losses/%s" % name, value, state["global_step"])
            print("update %d step %d return %.1f sps %.0f" % (state["update"], state["global_step"], mean_return, sps), flush=True)
        if state["update"] % cfg.checkpoint_every == 0:
            save_checkpoint(ckpt_path, agent, optimizer, state)

    save_checkpoint(ckpt_path, agent, optimizer, state)
    writer.close()
    envs.close()
    if STOP_REQUESTED:
        print("stopped at update %d; checkpoint saved, will resume on restart" % state["update"], flush=True)
        # Under a Hydra/submitit sweep there is no slurm/lib.sh to requeue a preempted job
        if "SUBMITIT_EXECUTOR" in os.environ and is_preempted():
            subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=True)
        sys.exit(0)
    print("finished %d updates" % state["update"], flush=True)


# ---------------------------------------------------------------- preemption + checkpoints


def request_stop(
    signum: int,
    frame: object
) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("signal %d received: will checkpoint and exit after this update" % signum, flush=True)


def is_preempted() -> bool:
    job = subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], capture_output=True, text=True, check=True)
    return "PreemptTime=None" not in job.stdout


def save_checkpoint(
    path: str,
    agent: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    state: dict
) -> None:
    payload = {
        "agent": agent.state_dict(),
        "optimizer": optimizer.state_dict(),
        "state": state,
        "rng": {
            "python": random.getstate(),
            "numpy": numpy.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        }
    }
    # Write then rename, so a kill during the save never leaves a corrupt checkpoint
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(
    path: str,
    agent: torch.nn.Module,
    optimizer: torch.optim.Optimizer
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    agent.load_state_dict(payload["agent"])
    optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["rng"]["python"])
    numpy.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    if payload["rng"]["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return payload["state"]


def seed_everything(
    seed: int
) -> None:
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- PPO


def make_env(
    env_id: str,
    seed: int
) -> Callable[[], gymnasium.Env]:
    def thunk() -> gymnasium.Env:
        env = gymnasium.make(env_id)
        env = gymnasium.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env
    return thunk


class Agent(torch.nn.Module):
    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: int
    ) -> None:
        super().__init__()
        self.critic = mlp(obs_dim, 1, hidden, 1.0)
        self.actor = mlp(obs_dim, num_actions, hidden, 0.01)

    def value(
        self,
        obs: torch.Tensor
    ) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def act(
        self,
        obs: torch.Tensor,
        action: torch.Tensor = None
    ) -> tuple:
        dist = torch.distributions.Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.value(obs)


def mlp(
    in_dim: int,
    out_dim: int,
    hidden: int,
    out_gain: float
) -> torch.nn.Sequential:
    layers = [
        torch.nn.Linear(in_dim, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, out_dim)
    ]
    for layer in layers[::2]:
        torch.nn.init.orthogonal_(layer.weight, numpy.sqrt(2))
        torch.nn.init.zeros_(layer.bias)
    torch.nn.init.orthogonal_(layers[-1].weight, out_gain)
    return torch.nn.Sequential(*layers)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_done: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float
) -> tuple:
    advantages = torch.zeros_like(rewards)
    last = 0
    num_steps = rewards.shape[0]
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            not_done = 1.0 - next_done
            next_v = next_value
        else:
            not_done = 1.0 - dones[t + 1]
            next_v = values[t + 1]
        delta = rewards[t] + gamma * next_v * not_done - values[t]
        last = delta + gamma * gae_lambda * not_done * last
        advantages[t] = last
    return advantages, advantages + values


def ppo_update(
    agent: Agent,
    optimizer: torch.optim.Optimizer,
    cfg: DictConfig,
    obs_buf: torch.Tensor,
    act_buf: torch.Tensor,
    logp_buf: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    obs_shape: tuple
) -> dict:
    b_obs = obs_buf.reshape((-1,) + obs_shape)
    b_act = act_buf.reshape(-1)
    b_logp = logp_buf.reshape(-1)
    b_adv = advantages.reshape(-1)
    b_ret = returns.reshape(-1)
    batch_size = b_obs.shape[0]
    minibatch_size = batch_size // cfg.num_minibatches
    for _ in range(cfg.update_epochs):
        perm = torch.randperm(batch_size, device=b_obs.device)
        for start in range(0, batch_size, minibatch_size):
            idx = perm[start:start + minibatch_size]
            _, logp, entropy, value = agent.act(b_obs[idx], b_act[idx])
            ratio = (logp - b_logp[idx]).exp()
            adv = (b_adv[idx] - b_adv[idx].mean()) / (b_adv[idx].std() + 1e-8)
            pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
            v_loss = 0.5 * ((value - b_ret[idx]) ** 2).mean()
            ent = entropy.mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()
    return {"policy": pg_loss.item(), "value": v_loss.item(), "entropy": ent.item()}


if __name__ == "__main__":
    main()
