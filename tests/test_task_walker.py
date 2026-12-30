"""Tests for Domain 1: MuJoCo Walker2d morphological & surface-friction adaptation."""

from __future__ import annotations

import json

import gymnasium as gym
import mujoco
import numpy as np
import pytest
import torch
import torch.nn as nn

from fractal_peft.adapters import ALL_METHODS, OrderedAxisCache, assert_exact_budget_parity
from fractal_peft.tasks import TaskRunResult
from fractal_peft.tasks.walker import (
    PERTURB_FLOOR_FRICTION_SCALE,
    PERTURB_GEAR_SCALE,
    PERTURB_MASS_SCALE,
    RIGHT_LEG_BODIES,
    RIGHT_LEG_JOINTS,
    TARGET_LAYER_NAMES,
    WalkerPolicyDynamicsNet,
    ensure_walker_assets,
    make_perturbed_walker_env,
    run_walker_experiment,
)


def test_perturbed_walker_env_physics() -> None:
    """Verify exact 2.2x right-leg mass, 1/2.2x gear, 0.45x floor friction, and unchanged left leg."""
    clean_env = gym.make("Walker2d-v5")
    pert_env = make_perturbed_walker_env(seed=7)
    try:
        cm = clean_env.unwrapped.model
        pm = pert_env.unwrapped.model

        # Right leg mass & inertia scaled by 2.2x
        for bname in RIGHT_LEG_BODIES:
            bid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, bname)
            assert bid >= 0
            assert np.isclose(pm.body_mass[bid], cm.body_mass[bid] * PERTURB_MASS_SCALE)
            assert np.allclose(pm.body_inertia[bid], cm.body_inertia[bid] * PERTURB_MASS_SCALE)

        # Left leg and torso unchanged
        for bname in ("torso", "thigh_left", "leg_left", "foot_left"):
            bid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, bname)
            assert bid >= 0
            assert np.isclose(pm.body_mass[bid], cm.body_mass[bid])
            assert np.allclose(pm.body_inertia[bid], cm.body_inertia[bid])

        # Right-leg actuator gears scaled by 1/2.2; left-leg gears unchanged
        right_jids = {
            int(mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_JOINT, jn)) for jn in RIGHT_LEG_JOINTS
        }
        left_jids = {
            int(mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_JOINT, jn))
            for jn in ("thigh_left_joint", "leg_left_joint", "foot_left_joint")
        }
        for i in range(cm.nu):
            jid = int(cm.actuator_trnid[i, 0])
            if jid in right_jids:
                assert np.allclose(pm.actuator_gear[i], cm.actuator_gear[i] * PERTURB_GEAR_SCALE)
            elif jid in left_jids:
                assert np.allclose(pm.actuator_gear[i], cm.actuator_gear[i])

        # Floor sliding friction scaled by 0.45x
        fid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        assert fid >= 0
        assert np.isclose(
            pm.geom_friction[fid, 0], cm.geom_friction[fid, 0] * PERTURB_FLOOR_FRICTION_SCALE
        )
    finally:
        clean_env.close()
        pert_env.close()


def test_walker_model_architecture_and_gradients() -> None:
    """Verify 8 256x256 trunk target layers and joint policy+dynamics gradient flow."""
    model = WalkerPolicyDynamicsNet()
    named = dict(model.named_modules())
    assert len(TARGET_LAYER_NAMES) == 8
    for name in TARGET_LAYER_NAMES:
        mod = named[name]
        assert isinstance(mod, nn.Linear)
        assert mod.weight.shape == (256, 256)

    obs = torch.randn(4, 17)
    act = torch.tanh(torch.randn(4, 6))
    pred_act, pred_next = model(obs, act)
    assert pred_act.shape == (4, 6)
    assert pred_next.shape == (4, 17)
    loss = (pred_act**2).sum() + (pred_next**2).sum()
    loss.backward()
    for name in TARGET_LAYER_NAMES:
        assert named[name].weight.grad is not None
        assert torch.any(named[name].weight.grad != 0)


def test_walker_assets_cached_and_disjoint() -> None:
    """Verify cached PPO experts, base model return >= 1500, and strictly disjoint splits."""
    paths = ensure_walker_assets(cache_dir="checkpoints/walker")
    assert paths["base_model"].exists()
    assert paths["datasets"].exists()
    assert paths["manifest"].exists()

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["clean_ppo_eval_return"] >= 1500.0
    assert manifest["base_clean_return"] >= 1500.0
    assert manifest["perturbed_ppo_eval_return"] >= 1500.0

    # Verify strictly disjoint seed partitions
    partitions = manifest["seed_partitions"]
    all_seeds: list[int] = []
    for key, vals in partitions.items():
        assert len(vals) > 0, f"Empty seed partition {key}"
        all_seeds.extend(vals)
    assert len(all_seeds) == len(set(all_seeds)), "Seed overlap detected across partitions!"

    data = np.load(paths["datasets"])
    assert data["train_obs"].shape[0] >= 1000
    assert data["val_obs"].shape[0] >= 1000
    assert data["test_obs"].shape[0] >= 1000
    assert data["clean_test_obs"].shape[0] >= 1000


@pytest.mark.parametrize("granularity", ["element"])
def test_walker_experiment_smoke_all_methods_exact_parity(granularity: str) -> None:
    """Smoke-test all 7 methods (epochs=3) and assert bit-exact K parity across 6 PEFT methods."""
    cache = OrderedAxisCache()
    results: dict[str, TaskRunResult] = {}
    for method in ALL_METHODS:
        res = run_walker_experiment(
            method=method,
            rank=8,
            granularity=granularity,
            inertia_force=4.2,
            lr=1e-3,
            seed=0,
            split="test",
            cache_dir="checkpoints/walker",
            epochs=3,
            device="cuda",
            ordering_cache=cache,
        )
        results[method] = res
        assert isinstance(res, TaskRunResult)
        assert res.domain == "walker"
        assert res.primary_metric_name == "perturbed_return"
        assert np.isfinite(res.primary_metric)
        assert np.isfinite(res.mean_erank)
        assert "dynamics_mse" in res.extra
        assert "survival_horizon" in res.extra
        assert "clean_retention_return" in res.extra
        assert "clean_dynamics_mse" in res.extra
        assert len(res.extra["per_layer_erank"]) == len(TARGET_LAYER_NAMES)

    peft_methods = [m for m in ALL_METHODS if m != "full_ft"]
    adapter_counts = {m: results[m].adapter_params for m in peft_methods}
    total_counts = {m: results[m].total_trainable_params for m in peft_methods}
    assert_exact_budget_parity(adapter_counts)
    assert_exact_budget_parity(total_counts)
    assert results["full_ft"].total_trainable_params > results["lora"].total_trainable_params

    # Also verify val split path
    val_res = run_walker_experiment(
        method="fractal_ip",
        rank=4,
        granularity="block16",
        inertia_force=4.2,
        lr=1e-3,
        seed=1,
        split="val",
        cache_dir="checkpoints/walker",
        epochs=2,
        device="cuda",
        ordering_cache=cache,
    )
    assert val_res.split == "val"
    assert np.isfinite(val_res.primary_metric)
    assert np.isfinite(val_res.extra["dynamics_mse"])
