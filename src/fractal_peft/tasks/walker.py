"""Domain 1: MuJoCo Walker2d morphological & surface-friction adaptation task."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from fractal_peft.adapters import (
    ALL_METHODS,
    CONTRASTIVE_METHODS,
    DEPIN_METHODS,
    HybridLoRASparseLinear,
    LoRALinear,
    SparseMaskLinear,
    inject_adapters,
    thermal_depin_adapters,
)
from fractal_peft.fisher import compute_empirical_fisher, compute_fisher_and_grad_orderings
from fractal_peft.ip_kernels import DEFAULT_FIELD_BIAS
from fractal_peft.metrics import effective_rank
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks import TaskRunResult

OBS_DIM = 17
ACT_DIM = 6
D_MODEL = 256
NUM_BLOCKS = 4

TARGET_LAYER_NAMES: list[str] = [
    f"trunk.block_{i}.{layer}" for i in range(NUM_BLOCKS) for layer in ("fc1", "fc2")
]
UNFREEZE_PREFIXES: tuple[str, ...] = ("policy_head.", "dyn_head.")

RIGHT_LEG_BODIES: tuple[str, ...] = ("thigh", "leg", "foot")
RIGHT_LEG_JOINTS: tuple[str, ...] = ("thigh_joint", "leg_joint", "foot_joint")
PERTURB_MASS_SCALE = 2.2
PERTURB_GEAR_SCALE = 1.0 / 2.2
PERTURB_FLOOR_FRICTION_SCALE = 0.45

CLEAN_TRAIN_SEED = 0
PERTURBED_TRAIN_SEED = 42
CLEAN_PRETRAIN_SEEDS = tuple(range(100, 140))  # 40 clean expert trajectories
CLEAN_TEST_SEEDS = tuple(range(200, 210))  # 10 held-out clean trajectories
PERT_TRAIN_SEEDS = tuple(range(1000, 1006))  # 6 scarce adaptation trajectories
PERT_VAL_SEEDS = tuple(range(2000, 2004))  # 4 validation trajectories (LR tuning)
PERT_TEST_SEEDS = tuple(range(3000, 3010))  # 10 held-out test trajectories
CLEAN_EVAL_SEEDS = tuple(range(4000, 4010))  # 10 clean retention rollout seeds
PERT_VAL_EVAL_SEEDS = tuple(range(5000, 5005))  # 5 perturbed val rollout seeds
PERT_TEST_EVAL_SEEDS = tuple(range(6000, 6010))  # 10 perturbed test rollout seeds


class _ResBlock(nn.Module):
    """Pre-norm 2-layer MLP residual block with 256x256 linear projections."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm1(x)))
        h = self.fc2(self.norm2(h))
        return x + h


class WalkerPolicyDynamicsNet(nn.Module):
    """4-block Policy + Forward-Dynamics MLP-ResNet (d_model=256) for Walker2d-v5."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        d_model: int = D_MODEL,
        num_blocks: int = NUM_BLOCKS,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.d_model = int(d_model)

        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

        self.obs_enc = nn.Linear(self.obs_dim, self.d_model)
        self.act_enc = nn.Linear(self.act_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.in_act = nn.SiLU()

        self.trunk = nn.ModuleDict(
            {f"block_{i}": _ResBlock(self.d_model) for i in range(num_blocks)}
        )
        self.out_norm = nn.LayerNorm(self.d_model)

        self.policy_head = nn.Linear(self.d_model, self.act_dim)
        self.dyn_head = nn.Linear(self.d_model, self.obs_dim)

    def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.obs_std.device).clamp(
            min=1e-4
        )
        self.obs_mean.copy_(mean_t)
        self.obs_std.copy_(std_t)

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)

    def _run_trunk(self, h: torch.Tensor) -> torch.Tensor:
        h = self.in_act(self.in_norm(h))
        for block in self.trunk.values():
            h = block(h)
        return self.out_norm(h)

    def forward_policy(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict deterministic action in [-1, 1] from raw observation."""
        obs_n = self.normalize_obs(obs)
        feat = self._run_trunk(self.obs_enc(obs_n))
        return torch.tanh(self.policy_head(feat))

    def forward_dynamics_normalized(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Predict normalized next observation from raw (obs, act)."""
        obs_n = self.normalize_obs(obs)
        feat = self._run_trunk(self.obs_enc(obs_n) + self.act_enc(act))
        return obs_n + self.dyn_head(feat)

    def forward_dynamics(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Predict raw next observation from raw (obs, act)."""
        next_n = self.forward_dynamics_normalized(obs, act)
        return next_n * self.obs_std + self.obs_mean

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pred_act = self.forward_policy(obs)
        if act is None:
            return pred_act
        pred_next_n = self.forward_dynamics_normalized(obs, act)
        return pred_act, pred_next_n


def make_perturbed_walker_env(seed: int | None = None) -> gym.Env:
    """Create Walker2d-v5 with 2.2x heavy/weakened right leg and 0.45x low-friction floor."""
    env = gym.make("Walker2d-v5")
    model = env.unwrapped.model
    data = env.unwrapped.data

    for body_name in RIGHT_LEG_BODIES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise RuntimeError(f"Body {body_name!r} not found in Walker2d-v5 model")
        model.body_mass[bid] *= PERTURB_MASS_SCALE
        model.body_inertia[bid] *= PERTURB_MASS_SCALE

    right_joint_ids: set[int] = set()
    for joint_name in RIGHT_LEG_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            raise RuntimeError(f"Joint {joint_name!r} not found in Walker2d-v5 model")
        right_joint_ids.add(int(jid))

    scaled_actuators = 0
    for act_idx in range(model.nu):
        if int(model.actuator_trnid[act_idx, 0]) in right_joint_ids:
            model.actuator_gear[act_idx] *= PERTURB_GEAR_SCALE
            scaled_actuators += 1
    if scaled_actuators != len(RIGHT_LEG_JOINTS):
        raise RuntimeError(
            f"Expected {len(RIGHT_LEG_JOINTS)} right-leg actuators, scaled {scaled_actuators}"
        )

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id < 0:
        raise RuntimeError("Geom 'floor' not found in Walker2d-v5 model")
    model.geom_friction[floor_id, 0] *= PERTURB_FLOOR_FRICTION_SCALE

    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)

    if seed is not None:
        env.reset(seed=int(seed))
    return env


class _RunningRMS:
    """Running mean/variance tracker for PPO observation & return scaling."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = int(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)

    def copy(self) -> _RunningRMS:
        out = _RunningRMS(self.mean.shape)
        out.mean = self.mean.copy()
        out.var = self.var.copy()
        out.count = float(self.count)
        return out


def _ortho_init(layer: nn.Linear, std: float = float(np.sqrt(2.0))) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class _PPOActorCritic(nn.Module):
    """Lightweight CleanRL-style PPO teacher for expert rollout generation."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 64)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 64)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x)


def _eval_ppo_teacher(
    agent: _PPOActorCritic,
    rms: _RunningRMS,
    make_env_fn: Any,
    seeds: tuple[int, ...],
) -> tuple[float, float]:
    returns: list[float] = []
    lengths: list[int] = []
    for s in seeds:
        env = make_env_fn(s)
        obs, _ = env.reset(seed=s)
        ep_ret = 0.0
        steps = 0
        done = False
        while not done:
            with torch.no_grad():
                x = torch.tensor(rms.normalize(obs[None]), dtype=torch.float32)
                act = np.clip(agent.actor_mean(x).numpy()[0], -1.0, 1.0)
            obs, reward, term, trunc, _ = env.step(act)
            ep_ret += float(reward)
            steps += 1
            done = bool(term or trunc)
        env.close()
        returns.append(ep_ret)
        lengths.append(steps)
    return float(np.mean(returns)), float(np.mean(lengths))


def _train_ppo_teacher(
    make_env_fn: Any,
    total_timesteps: int,
    seed: int,
    init_agent: _PPOActorCritic | None = None,
    init_rms: _RunningRMS | None = None,
    eval_seeds: tuple[int, ...] = (9000, 9001, 9002, 9003, 9004),
) -> tuple[_PPOActorCritic, _RunningRMS, float]:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        np.random.seed(seed)
        torch.manual_seed(seed)
        num_envs = 4
        num_steps = 512
        batch_size = num_envs * num_steps  # 2048
        minibatch_size = 64
        num_updates = max(1, total_timesteps // batch_size)
        lr = 3e-4

        envs = gym.vector.SyncVectorEnv(
            [lambda i=i: gym.wrappers.ClipAction(make_env_fn(seed + i)) for i in range(num_envs)]
        )
        agent = _PPOActorCritic()
        if init_agent is not None:
            agent.load_state_dict(init_agent.state_dict())
            # Restore exploration noise when adapting a converged policy to new dynamics
            agent.actor_logstd.data.fill_(-0.3)
        rms = init_rms.copy() if init_rms is not None else _RunningRMS((OBS_DIM,))

        opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

        obs_raw, _ = envs.reset(seed=seed)
        rms.update(obs_raw)
        next_obs = torch.tensor(rms.normalize(obs_raw), dtype=torch.float32)
        next_done = torch.zeros(num_envs, dtype=torch.float32)

        obs_buf = torch.zeros((num_steps, num_envs, OBS_DIM), dtype=torch.float32)
        act_buf = torch.zeros((num_steps, num_envs, ACT_DIM), dtype=torch.float32)
        logp_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        rew_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        done_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        val_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32)

        ret_rms = _RunningRMS(())
        running_ret = np.zeros(num_envs, dtype=np.float64)

        best_ret = -1e9
        best_state = {k: v.clone() for k, v in agent.state_dict().items()}
        best_rms = rms.copy()

        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / float(num_updates)
            opt.param_groups[0]["lr"] = lr * frac

            for step in range(num_steps):
                obs_buf[step] = next_obs
                done_buf[step] = next_done
                with torch.no_grad():
                    action, logp, _, val = agent.get_action_and_value(next_obs)
                    val_buf[step] = val.flatten()
                act_buf[step] = action
                logp_buf[step] = logp

                nxt, reward, term, trunc, _ = envs.step(action.numpy())
                done = np.logical_or(term, trunc)

                running_ret = running_ret * 0.99 + reward
                ret_rms.update(running_ret)
                norm_r = np.clip(reward / np.sqrt(ret_rms.var + 1e-8), -10.0, 10.0)
                running_ret[done] = 0.0

                rew_buf[step] = torch.tensor(norm_r, dtype=torch.float32)
                rms.update(nxt)
                next_obs = torch.tensor(rms.normalize(nxt), dtype=torch.float32)
                next_done = torch.tensor(done, dtype=torch.float32)

            with torch.no_grad():
                next_val = agent.get_value(next_obs).reshape(1, -1)
                adv = torch.zeros_like(rew_buf)
                lastgaelam = torch.zeros(num_envs, dtype=torch.float32)
                for t in reversed(range(num_steps)):
                    if t == num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_val.squeeze(0)
                    else:
                        nextnonterminal = 1.0 - done_buf[t + 1]
                        nextvalues = val_buf[t + 1]
                    delta = rew_buf[t] + 0.99 * nextvalues * nextnonterminal - val_buf[t]
                    lastgaelam = delta + 0.99 * 0.95 * nextnonterminal * lastgaelam
                    adv[t] = lastgaelam
                rets = adv + val_buf

            b_obs = obs_buf.reshape(-1, OBS_DIM)
            b_act = act_buf.reshape(-1, ACT_DIM)
            b_logp = logp_buf.reshape(-1)
            b_adv = adv.reshape(-1)
            b_rets = rets.reshape(-1)
            b_vals = val_buf.reshape(-1)

            inds = np.arange(batch_size)
            for _ in range(10):
                np.random.shuffle(inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = inds[start : start + minibatch_size]
                    _, newlogp, _, newval = agent.get_action_and_value(b_obs[mb], b_act[mb])
                    ratio = (newlogp - b_logp[mb]).exp()
                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 0.8, 1.2),
                    ).mean()
                    newval = newval.view(-1)
                    v_loss_unclipped = (newval - b_rets[mb]) ** 2
                    v_clipped = b_vals[mb] + torch.clamp(newval - b_vals[mb], -0.2, 0.2)
                    v_loss_clipped = (v_clipped - b_rets[mb]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    loss = pg_loss + 0.5 * v_loss
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    opt.step()

            if update % 40 == 0 or update == num_updates:
                eval_ret, _ = _eval_ppo_teacher(agent, rms, make_env_fn, eval_seeds)
                if eval_ret > best_ret:
                    best_ret = eval_ret
                    best_state = {k: v.clone() for k, v in agent.state_dict().items()}
                    best_rms = rms.copy()

        envs.close()
        agent.load_state_dict(best_state)
        return agent, best_rms, float(best_ret)
    finally:
        torch.set_num_threads(prev_threads)


def _collect_expert_trajectories(
    agent: _PPOActorCritic,
    rms: _RunningRMS,
    make_env_fn: Any,
    seeds: tuple[int, ...],
    max_steps_per_ep: int | None = None,
    action_noise_std: float = 0.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seeds[0] + 77)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    next_obs_list: list[np.ndarray] = []
    returns: list[float] = []
    lengths: list[int] = []

    for s in seeds:
        env = make_env_fn(s)
        obs, _ = env.reset(seed=s)
        ep_ret = 0.0
        steps = 0
        done = False
        while not done:
            with torch.no_grad():
                x = torch.tensor(rms.normalize(obs[None]), dtype=torch.float32)
                mean_act = agent.actor_mean(x).numpy()[0]
            if action_noise_std > 0.0:
                act = np.clip(
                    mean_act + rng.normal(0.0, action_noise_std, size=ACT_DIM),
                    -1.0,
                    1.0,
                ).astype(np.float32)
            else:
                act = np.clip(mean_act, -1.0, 1.0).astype(np.float32)

            nxt, reward, term, trunc, _ = env.step(act)
            obs_list.append(obs.astype(np.float32))
            act_list.append(act)
            next_obs_list.append(nxt.astype(np.float32))
            ep_ret += float(reward)
            steps += 1
            done = bool(term or trunc)
            if max_steps_per_ep is not None and steps >= max_steps_per_ep:
                break
            obs = nxt
        env.close()
        returns.append(ep_ret)
        lengths.append(steps)

    return {
        "obs": np.stack(obs_list, axis=0),
        "act": np.stack(act_list, axis=0),
        "next_obs": np.stack(next_obs_list, axis=0),
        "mean_return": np.array(float(np.mean(returns)), dtype=np.float64),
        "mean_length": np.array(float(np.mean(lengths)), dtype=np.float64),
    }


def _evaluate_policy_rollouts(
    model: WalkerPolicyDynamicsNet,
    make_env_fn: Any,
    seeds: tuple[int, ...],
    device: torch.device,
) -> dict[str, float]:
    del device  # Single-sample MuJoCo rollouts avoid host-device sync overhead on CPU
    eval_model = copy.deepcopy(model).to("cpu").eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    returns: list[float] = []
    lengths: list[int] = []
    try:
        with torch.no_grad():
            for s in seeds:
                env = make_env_fn(s)
                obs, _ = env.reset(seed=s)
                ep_ret = 0.0
                steps = 0
                done = False
                while not done:
                    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    act = eval_model.forward_policy(obs_t).squeeze(0).numpy()
                    obs, reward, term, trunc, _ = env.step(np.clip(act, -1.0, 1.0))
                    ep_ret += float(reward)
                    steps += 1
                    done = bool(term or trunc)
                env.close()
                returns.append(ep_ret)
                lengths.append(steps)
    finally:
        torch.set_num_threads(prev_threads)

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "std_length": float(np.std(lengths)),
    }


def _evaluate_dynamics_mse(
    model: WalkerPolicyDynamicsNet,
    obs: np.ndarray,
    act: np.ndarray,
    next_obs: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    was_training = model.training
    model.eval()
    total_sq = 0.0
    total_elems = 0
    try:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=device)
        nxt_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            for start in range(0, obs_t.shape[0], batch_size):
                sl = slice(start, start + batch_size)
                pred_n = model.forward_dynamics_normalized(obs_t[sl], act_t[sl])
                targ_n = model.normalize_obs(nxt_t[sl])
                diff = pred_n - targ_n
                total_sq += float(torch.sum(diff * diff).item())
                total_elems += int(diff.numel())
    finally:
        model.train(was_training)
    return float(total_sq / max(1, total_elems))


def _joint_loss(
    model: WalkerPolicyDynamicsNet,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    obs_b, act_b, nxt_b = batch
    pred_act, pred_next_n = model(obs_b, act_b)
    targ_next_n = model.normalize_obs(nxt_b)
    policy_loss = F.mse_loss(pred_act, act_b)
    dyn_loss = F.mse_loss(pred_next_n, targ_next_n)
    return policy_loss + dyn_loss


def _pretrain_base_model(
    train_obs: np.ndarray,
    train_act: np.ndarray,
    train_next_obs: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 256,
    seed: int = 0,
) -> WalkerPolicyDynamicsNet:
    torch.manual_seed(seed)
    model = WalkerPolicyDynamicsNet().to(device)
    obs_mean = train_obs.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(train_obs.std(axis=0), 1e-2).astype(np.float32)
    model.set_obs_stats(obs_mean, obs_std)

    obs_t = torch.as_tensor(train_obs, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(train_act, dtype=torch.float32, device=device)
    nxt_t = torch.as_tensor(train_next_obs, dtype=torch.float32, device=device)

    n = obs_t.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = _joint_loss(model, (obs_t[idx], act_t[idx], nxt_t[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


def ensure_walker_assets(
    cache_dir: str | Path = "checkpoints/walker",
    force: bool = False,
) -> dict[str, Path]:
    """Train/cache clean base policy-dynamics net and disjoint perturbed datasets."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    base_ckpt = cache_path / "base_model.pt"
    data_npz = cache_path / "datasets.npz"
    manifest_json = cache_path / "manifest.json"

    if not force and base_ckpt.exists() and data_npz.exists() and manifest_json.exists():
        return {
            "base_model": base_ckpt,
            "datasets": data_npz,
            "manifest": manifest_json,
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Clean PPO expert (800k steps with best-checkpoint selection -> >2500 return)
    clean_agent, clean_rms, clean_ppo_ret = _train_ppo_teacher(
        lambda s: gym.make("Walker2d-v5"),
        total_timesteps=800_000,
        seed=CLEAN_TRAIN_SEED,
        eval_seeds=CLEAN_EVAL_SEEDS[:5],
    )
    # 2. Collect clean expert rollouts for pretraining and held-out clean dynamics test
    clean_pretrain = _collect_expert_trajectories(
        clean_agent,
        clean_rms,
        lambda s: gym.make("Walker2d-v5"),
        seeds=CLEAN_PRETRAIN_SEEDS,
        action_noise_std=0.02,
    )
    clean_test = _collect_expert_trajectories(
        clean_agent,
        clean_rms,
        lambda s: gym.make("Walker2d-v5"),
        seeds=CLEAN_TEST_SEEDS,
        action_noise_std=0.0,
    )

    # 3. Pretrain WalkerPolicyDynamicsNet on clean rollouts
    base_model = _pretrain_base_model(
        clean_pretrain["obs"],
        clean_pretrain["act"],
        clean_pretrain["next_obs"],
        device=device,
        epochs=60,
        batch_size=256,
        seed=0,
    )
    base_clean_rollout = _evaluate_policy_rollouts(
        base_model,
        lambda s: gym.make("Walker2d-v5"),
        seeds=CLEAN_EVAL_SEEDS,
        device=device,
    )
    base_pert_rollout = _evaluate_policy_rollouts(
        base_model,
        make_perturbed_walker_env,
        seeds=PERT_TEST_EVAL_SEEDS,
        device=device,
    )

    # 4. Fine-tune PPO teacher on perturbed env -> collect strictly disjoint scarce train/val/test sets
    pert_agent, pert_rms, pert_ppo_ret = _train_ppo_teacher(
        make_perturbed_walker_env,
        total_timesteps=600_000,
        seed=PERTURBED_TRAIN_SEED,
        init_agent=clean_agent,
        init_rms=clean_rms,
        eval_seeds=PERT_TEST_EVAL_SEEDS[:5],
    )
    # 6 scarce training trajectories capped at 600 steps each (~3600 transitions)
    pert_train = _collect_expert_trajectories(
        pert_agent,
        pert_rms,
        make_perturbed_walker_env,
        seeds=PERT_TRAIN_SEEDS,
        max_steps_per_ep=600,
        action_noise_std=0.0,
    )
    pert_val = _collect_expert_trajectories(
        pert_agent,
        pert_rms,
        make_perturbed_walker_env,
        seeds=PERT_VAL_SEEDS,
        max_steps_per_ep=600,
        action_noise_std=0.0,
    )
    pert_test = _collect_expert_trajectories(
        pert_agent,
        pert_rms,
        make_perturbed_walker_env,
        seeds=PERT_TEST_SEEDS,
        max_steps_per_ep=600,
        action_noise_std=0.0,
    )

    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in base_model.state_dict().items()},
            "base_clean_return": base_clean_rollout["mean_return"],
            "base_perturbed_return": base_pert_rollout["mean_return"],
            "clean_ppo_return": clean_ppo_ret,
            "perturbed_ppo_return": pert_ppo_ret,
        },
        base_ckpt,
    )

    np.savez_compressed(
        data_npz,
        train_obs=pert_train["obs"],
        train_act=pert_train["act"],
        train_next_obs=pert_train["next_obs"],
        val_obs=pert_val["obs"],
        val_act=pert_val["act"],
        val_next_obs=pert_val["next_obs"],
        test_obs=pert_test["obs"],
        test_act=pert_test["act"],
        test_next_obs=pert_test["next_obs"],
        clean_test_obs=clean_test["obs"],
        clean_test_act=clean_test["act"],
        clean_test_next_obs=clean_test["next_obs"],
    )

    manifest = {
        "clean_ppo_eval_return": float(clean_ppo_ret),
        "clean_expert_rollout_return": float(clean_pretrain["mean_return"]),
        "perturbed_ppo_eval_return": float(pert_ppo_ret),
        "perturbed_teacher_train_return": float(pert_train["mean_return"]),
        "base_clean_return": float(base_clean_rollout["mean_return"]),
        "base_clean_horizon": float(base_clean_rollout["mean_length"]),
        "base_perturbed_return": float(base_pert_rollout["mean_return"]),
        "base_perturbed_horizon": float(base_pert_rollout["mean_length"]),
        "train_transitions": int(pert_train["obs"].shape[0]),
        "val_transitions": int(pert_val["obs"].shape[0]),
        "test_transitions": int(pert_test["obs"].shape[0]),
        "clean_test_transitions": int(clean_test["obs"].shape[0]),
        "seed_partitions": {
            "clean_pretrain": list(CLEAN_PRETRAIN_SEEDS),
            "clean_test": list(CLEAN_TEST_SEEDS),
            "pert_train": list(PERT_TRAIN_SEEDS),
            "pert_val": list(PERT_VAL_SEEDS),
            "pert_test": list(PERT_TEST_SEEDS),
            "clean_eval": list(CLEAN_EVAL_SEEDS),
            "pert_val_eval": list(PERT_VAL_EVAL_SEEDS),
            "pert_test_eval": list(PERT_TEST_EVAL_SEEDS),
        },
    }
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "base_model": base_ckpt,
        "datasets": data_npz,
        "manifest": manifest_json,
    }


def _compute_per_layer_erank(
    model: nn.Module,
    base_weights: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    named = dict(model.named_modules())
    out: dict[str, float] = {}
    for name in TARGET_LAYER_NAMES:
        mod = named[name]
        if isinstance(mod, (LoRALinear, SparseMaskLinear, HybridLoRASparseLinear)):
            dw = mod.delta_weight().detach()
        elif isinstance(mod, nn.Linear) and base_weights is not None and name in base_weights:
            dw = mod.weight.detach() - base_weights[name].to(mod.weight.device)
        else:
            dw = mod.weight.detach()
        out[name] = float(effective_rank(dw))
    return out


def run_walker_experiment(
    method: str,
    rank: int = 8,
    granularity: str = "element",
    inertia_force: float = 4.2,
    lr: float = 1e-3,
    seed: int = 0,
    split: str = "test",
    cache_dir: str | Path = "checkpoints/walker",
    epochs: int = 40,
    device: str = "cuda",
    ordering_cache: OrderedAxisCache | None = None,
) -> TaskRunResult:
    """Run one Walker2d perturbed adaptation experiment and return TaskRunResult."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS}")
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    t_start = time.perf_counter()
    torch_device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)

    paths = ensure_walker_assets(cache_dir=cache_dir)
    ckpt = torch.load(paths["base_model"], map_location="cpu", weights_only=False)
    data = np.load(paths["datasets"])

    model = WalkerPolicyDynamicsNet()
    model.load_state_dict(ckpt["state_dict"])
    model.to(torch_device)

    base_weights: dict[str, torch.Tensor] | None = None
    if method == "full_ft":
        named = dict(model.named_modules())
        base_weights = {name: named[name].weight.detach().clone() for name in TARGET_LAYER_NAMES}

    train_obs = torch.as_tensor(data["train_obs"], dtype=torch.float32, device=torch_device)
    train_act = torch.as_tensor(data["train_act"], dtype=torch.float32, device=torch_device)
    train_nxt = torch.as_tensor(data["train_next_obs"], dtype=torch.float32, device=torch_device)

    fisher_dict: dict[str, np.ndarray] | None = None
    prior_fisher_dict: dict[str, np.ndarray] | None = None
    grad_ordering_dict: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if method in ("fisher_topk", "fisher_ip") or method in CONTRASTIVE_METHODS:
        n_train = int(train_obs.shape[0])
        fisher_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99_991)
        f_idx = torch.randperm(n_train, generator=fisher_gen)[: min(512, n_train)].to(torch_device)
        mid = f_idx.numel() // 2
        fisher_batches = [
            (train_obs[f_idx[:mid]], train_act[f_idx[:mid]], train_nxt[f_idx[:mid]]),
            (train_obs[f_idx[mid:]], train_act[f_idx[mid:]], train_nxt[f_idx[mid:]]),
        ]
        fisher_dict = compute_empirical_fisher(
            model,
            target_names=TARGET_LAYER_NAMES,
            batches=fisher_batches,
            loss_fn=_joint_loss,
            device=torch_device,
            num_batches=2,
        )
    if method in CONTRASTIVE_METHODS:
        # Synthetic standard-normal state probes measuring frozen clean-policy/dynamics backbone energy
        # (touches zero val, test, or clean_test datasets).
        p_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77_773)
        probe1 = torch.randn((256, OBS_DIM), generator=p_gen).to(torch_device)
        probe2 = torch.randn((256, OBS_DIM), generator=p_gen).to(torch_device)

        def _clean_backbone_energy(m: WalkerPolicyDynamicsNet, xb: torch.Tensor) -> torch.Tensor:
            pred_act = m.forward_policy(xb)
            pred_next = m.forward_dynamics_normalized(xb, pred_act.detach())
            return 0.5 * ((pred_act**2).mean() + (pred_next**2).mean())

        prior_fisher_dict = compute_empirical_fisher(
            model,
            target_names=TARGET_LAYER_NAMES,
            batches=[probe1, probe2],
            loss_fn=_clean_backbone_energy,
            device=torch_device,
            num_batches=2,
        )
    if method in ("fractal_ip_grad", "fisher_ip_grad"):
        n_train = int(train_obs.shape[0])
        fisher_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99_991)
        limit = min(512, n_train)
        f_idx = torch.randperm(n_train, generator=fisher_gen)[:limit].to(torch_device)
        mb_size = max(8, limit // 8)
        micro_batches = [
            (
                train_obs[f_idx[s : s + mb_size]],
                train_act[f_idx[s : s + mb_size]],
                train_nxt[f_idx[s : s + mb_size]],
            )
            for s in range(0, limit, mb_size)
        ][:8]
        fisher_dict, grad_ordering_dict = compute_fisher_and_grad_orderings(
            model=model,
            target_names=TARGET_LAYER_NAMES,
            batches=micro_batches,
            loss_fn=_joint_loss,
            device=torch_device,
            num_batches=len(micro_batches),
            need_fisher=(method == "fisher_ip_grad"),
        )

    active_cache = ordering_cache if ordering_cache is not None else OrderedAxisCache()
    model, inject_info = inject_adapters(
        model,
        target_names=TARGET_LAYER_NAMES,
        method=method,
        rank=rank,
        granularity=granularity,
        inertia_force=inertia_force,
        field_bias=DEFAULT_FIELD_BIAS,
        fisher_dict=fisher_dict,
        prior_fisher_dict=prior_fisher_dict,
        ordering_cache=active_cache,
        grad_ordering_dict=grad_ordering_dict,
        seed=seed,
        unfreeze_prefixes=UNFREEZE_PREFIXES,
    )
    model.to(torch_device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )

    n_train = train_obs.shape[0]
    batch_size = 128
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    final_train_loss = 0.0
    depin_epoch = max(1, int(epochs) // 3)
    depin_done = False
    for _ep in range(epochs):
        perm = torch.randperm(n_train, generator=gen).to(torch_device)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = _joint_loss(model, (train_obs[idx], train_act[idx], train_nxt[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        final_train_loss = epoch_loss / max(1, steps)

        if method in DEPIN_METHODS and not depin_done and (_ep + 1) == depin_epoch:
            d_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 55_553)
            d_idx = torch.randperm(n_train, generator=d_gen)[: min(256, n_train)].to(torch_device)
            d_mid = max(1, d_idx.numel() // 2)
            depin_batches = [
                (train_obs[d_idx[:d_mid]], train_act[d_idx[:d_mid]], train_nxt[d_idx[:d_mid]]),
                (train_obs[d_idx[d_mid:]], train_act[d_idx[d_mid:]], train_nxt[d_idx[d_mid:]]),
            ]
            thermal_depin_adapters(
                model=model,
                target_names=TARGET_LAYER_NAMES,
                batches=depin_batches,
                loss_fn=_joint_loss,
                device=torch_device,
                optimizer=optimizer,
                prior_fisher_dict=prior_fisher_dict if method == "depin_cfisher_ip" else None,
                ordering_cache=active_cache,
                seed=int(seed),
            )
            depin_done = True

    per_layer_erank = _compute_per_layer_erank(model, base_weights=base_weights)
    mean_erank = float(np.mean(list(per_layer_erank.values())))

    if split == "val":
        pert_rollout = _evaluate_policy_rollouts(
            model,
            make_perturbed_walker_env,
            seeds=PERT_VAL_EVAL_SEEDS,
            device=torch_device,
        )
        val_dyn_mse = _evaluate_dynamics_mse(
            model,
            data["val_obs"],
            data["val_act"],
            data["val_next_obs"],
            device=torch_device,
        )
        extra: dict[str, Any] = {
            "final_train_loss": final_train_loss,
            "dynamics_mse": val_dyn_mse,
            "survival_horizon": pert_rollout["mean_length"],
            "perturbed_return_std": pert_rollout["std_return"],
            "per_layer_erank": per_layer_erank,
        }
    else:
        pert_rollout = _evaluate_policy_rollouts(
            model,
            make_perturbed_walker_env,
            seeds=PERT_TEST_EVAL_SEEDS,
            device=torch_device,
        )
        test_dyn_mse = _evaluate_dynamics_mse(
            model,
            data["test_obs"],
            data["test_act"],
            data["test_next_obs"],
            device=torch_device,
        )
        clean_rollout = _evaluate_policy_rollouts(
            model,
            lambda s: gym.make("Walker2d-v5"),
            seeds=CLEAN_EVAL_SEEDS,
            device=torch_device,
        )
        clean_dyn_mse = _evaluate_dynamics_mse(
            model,
            data["clean_test_obs"],
            data["clean_test_act"],
            data["clean_test_next_obs"],
            device=torch_device,
        )
        extra = {
            "final_train_loss": final_train_loss,
            "dynamics_mse": test_dyn_mse,
            "survival_horizon": pert_rollout["mean_length"],
            "survival_horizon_std": pert_rollout["std_length"],
            "perturbed_return_std": pert_rollout["std_return"],
            "clean_retention_return": clean_rollout["mean_return"],
            "clean_retention_std": clean_rollout["std_return"],
            "clean_survival_horizon": clean_rollout["mean_length"],
            "clean_dynamics_mse": clean_dyn_mse,
            "base_clean_return": float(ckpt["base_clean_return"]),
            "base_perturbed_return": float(ckpt["base_perturbed_return"]),
            "per_layer_erank": per_layer_erank,
        }

    wall_time = time.perf_counter() - t_start
    return TaskRunResult(
        domain="walker",
        task="walker2d_morph_surface",
        method=method,
        granularity=granularity,
        rank=int(rank),
        inertia_force=None
        if method in ("lora", "random_sparse", "fisher_topk", "contrastive_fisher_topk", "full_ft")
        else float(inertia_force),
        lr=float(lr),
        seed=int(seed),
        split=split,
        primary_metric_name="perturbed_return",
        primary_metric=float(pert_rollout["mean_return"]),
        adapter_params=int(inject_info["adapter_params"]),
        total_trainable_params=int(inject_info["total_trainable_params"]),
        mean_erank=mean_erank,
        mean_df_intrinsic=float(inject_info["mean_df_intrinsic"]),
        mean_df_mask=float(inject_info["mean_df_mask"]),
        spanning_fraction=float(inject_info["spanning_fraction"]),
        wall_time_sec=float(wall_time),
        extra=extra,
    )
