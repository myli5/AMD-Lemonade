"""Proximal Policy Optimization in plain PyTorch.

This is the *only* place where the policy learns: rollouts, GAE, the clipped
surrogate objective and the gradient updates all happen here. The LLM never
touches gradients; it only chooses which reward PPO optimises.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .config import TrainConfig


def _layer(n_in: int, n_out: int, std: float = 2**0.5) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, 1, 1.0)
        )
        self.actor = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, n_actions, 0.01)
        )

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def act(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        dist = Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.value(obs)

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> int:
        logits = self.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(logits.argmax(-1).item())


class EnvPool:
    """Minimal synchronous vector env with explicit same-step autoreset.

    Kept local (rather than gymnasium.vector) so truncation bootstrapping is
    explicit and identical across Gymnasium versions.
    """

    def __init__(self, make: Callable[[], gym.Env], n: int, seed: int) -> None:
        self.envs = [make() for _ in range(n)]
        self.obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)])
        self.ep_return = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=int)

    def step(self, actions: np.ndarray):
        n = len(self.envs)
        next_obs = np.empty_like(self.obs)
        rewards = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=np.float32)
        final_obs: dict[int, np.ndarray] = {}  # truncated envs -> obs to bootstrap from
        finished: list[tuple[float, int]] = []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, _ = env.step(int(a))
            rewards[i] = r
            self.ep_return[i] += r
            self.ep_len[i] += 1
            if term or trunc:
                finished.append((float(self.ep_return[i]), int(self.ep_len[i])))
                self.ep_return[i], self.ep_len[i] = 0.0, 0
                if trunc and not term:
                    final_obs[i] = o
                dones[i] = 1.0
                o, _ = env.reset()
            next_obs[i] = o
        self.obs = next_obs
        return next_obs, rewards, dones, final_obs, finished


class RunningMeanStd:
    def __init__(self) -> None:
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: np.ndarray) -> None:
        b_mean, b_var, b_n = float(np.mean(x)), float(np.var(x)), x.size
        delta, total = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / total
        m2 = self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / total
        self.var, self.count = m2 / total, total


@dataclass
class TrainResult:
    model: ActorCritic
    history: list[dict[str, float]] = field(default_factory=list)
    seconds: float = 0.0


def train_ppo(
    make_env: Callable[[], gym.Env],
    cfg: TrainConfig,
    on_update: Callable[[int, dict[str, float]], None] | None = None,
) -> TrainResult:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    pool = EnvPool(make_env, cfg.n_envs, cfg.seed)
    probe = pool.envs[0]
    obs_dim = int(np.prod(probe.observation_space.shape))
    model = ActorCritic(obs_dim, probe.action_space.n, cfg.hidden_size)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    T, N = cfg.n_steps, cfg.n_envs
    batch = T * N
    mb_size = batch // cfg.n_minibatches
    n_updates = max(1, cfg.total_timesteps // batch)

    obs_buf = torch.zeros((T, N, obs_dim))
    act_buf = torch.zeros((T, N), dtype=torch.long)
    logp_buf = torch.zeros((T, N))
    rew_buf = torch.zeros((T, N))
    done_buf = torch.zeros((T, N))
    val_buf = torch.zeros((T, N))

    history: list[dict[str, float]] = []
    recent: list[tuple[float, int]] = []
    ret_rms = RunningMeanStd()
    disc_ret = np.zeros(N)
    start = time.time()
    obs = torch.as_tensor(pool.obs, dtype=torch.float32)

    for update in range(1, n_updates + 1):
        lr = cfg.learning_rate * (1.0 - (update - 1) / n_updates)  # linear anneal
        for g in opt.param_groups:
            g["lr"] = lr

        for t in range(T):
            with torch.no_grad():
                action, logp, _, value = model.act(obs)
            next_obs, raw_rew, done, final_obs, finished = pool.step(action.numpy())
            # Scale rewards by the running std of discounted returns so the
            # LLM's choice of overall weight magnitude doesn't destabilise PPO
            # (only the *relative* weights change what is learned).
            disc_ret = disc_ret * cfg.gamma + raw_rew
            ret_rms.update(disc_ret)
            disc_ret[done == 1.0] = 0.0
            rew = (raw_rew / np.sqrt(ret_rms.var + 1e-8)).astype(np.float32)
            if final_obs:  # bootstrap value of the truncated state
                idx = list(final_obs)
                with torch.no_grad():
                    v = model.value(torch.as_tensor(np.stack([final_obs[i] for i in idx]), dtype=torch.float32))
                rew[idx] += cfg.gamma * v.numpy()
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, value
            rew_buf[t] = torch.as_tensor(rew)
            done_buf[t] = torch.as_tensor(done)
            recent.extend(finished)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)

        # Generalised Advantage Estimation
        with torch.no_grad():
            next_value = model.value(obs)
            adv = torch.zeros_like(rew_buf)
            last = torch.zeros(N)
            for t in reversed(range(T)):
                nv = next_value if t == T - 1 else val_buf[t + 1]
                nonterminal = 1.0 - done_buf[t]
                delta = rew_buf[t] + cfg.gamma * nv * nonterminal - val_buf[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterminal * last
                adv[t] = last
            returns = adv + val_buf

        b_obs = obs_buf.reshape(batch, obs_dim)
        b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), returns.reshape(-1), val_buf.reshape(-1)

        clip_fracs, pg_losses, v_losses, ents, kls = [], [], [], [], []
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(batch)
            for s in range(0, batch, mb_size):
                mb = perm[s : s + mb_size]
                _, new_logp, ent, new_v = model.act(b_obs[mb], b_act[mb])
                ratio = (new_logp - b_logp[mb]).exp()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(
                    -mb_adv * ratio, -mb_adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
                ).mean()
                v_clipped = b_val[mb] + (new_v - b_val[mb]).clamp(-cfg.clip_coef, cfg.clip_coef)
                v_loss = 0.5 * torch.max((new_v - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                loss = pg_loss - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

                with torch.no_grad():
                    kls.append(((ratio - 1) - (new_logp - b_logp[mb])).mean().item())
                    clip_fracs.append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ents.append(ent.mean().item())

        recent = recent[-50:]
        row = {
            "timesteps": float(update * batch),
            "shaped_return": float(np.mean([r for r, _ in recent])) if recent else float("nan"),
            "episode_length": float(np.mean([l for _, l in recent])) if recent else float("nan"),
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ents)),
            "approx_kl": float(np.mean(kls)),
            "clip_frac": float(np.mean(clip_fracs)),
            "learning_rate": lr,
        }
        history.append(row)
        if on_update:
            on_update(update, row)

    return TrainResult(model=model, history=history, seconds=time.time() - start)
