"""Empirical Fisher sensitivity landscape and dynamic gradient-covariance estimation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fractal_peft.ordering import compute_grad_covariance_ordering_from_cov


def compute_empirical_fisher(
    model: nn.Module,
    target_names: Iterable[str],
    batches: Iterable[Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    device: torch.device | str,
    num_batches: int = 2,
) -> dict[str, np.ndarray]:
    """Accumulate empirical Fisher S_ij = E[(dL/dW_ij)^2] over `num_batches` train batches.

    Temporarily enables gradients only on target linear layer weights, preserves
    the original training mode and `requires_grad` flags, and clears gradients.
    """
    target_set = set(target_names)
    named_modules = dict(model.named_modules())
    missing = [name for name in target_set if name not in named_modules]
    if missing:
        raise KeyError(f"Target layers not found in model: {missing[:5]}")

    saved_req_grad: dict[nn.Parameter, bool] = {}
    for p in model.parameters():
        saved_req_grad[p] = p.requires_grad
        p.requires_grad_(False)

    target_weights: dict[str, nn.Parameter] = {}
    accum: dict[str, np.ndarray] = {}
    for name in target_set:
        mod = named_modules[name]
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"Target module {name} must be nn.Linear, got {type(mod)}")
        mod.weight.requires_grad_(True)
        target_weights[name] = mod.weight
        accum[name] = np.zeros(tuple(mod.weight.shape), dtype=np.float64)

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    count = 0
    try:
        for batch in batches:
            if count >= num_batches:
                break
            model.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            loss.backward()
            for name, param in target_weights.items():
                if param.grad is not None:
                    g = param.grad.detach().float().cpu().numpy().astype(np.float64)
                    accum[name] += g * g
            count += 1
    finally:
        model.zero_grad(set_to_none=True)
        for p, flag in saved_req_grad.items():
            p.requires_grad_(flag)
        model.train(was_training)

    if count == 0:
        raise ValueError("compute_empirical_fisher received 0 batches")

    for name in accum:
        accum[name] /= float(count)
    return accum


def compute_fisher_and_grad_orderings(
    model: nn.Module,
    target_names: Iterable[str],
    batches: Iterable[Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    device: torch.device | str,
    num_batches: int = 8,
    knn: int = 32,
    need_fisher: bool = True,
) -> tuple[dict[str, np.ndarray] | None, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compute empirical Fisher S_ij and dynamic gradient-covariance Fiedler orderings.

    Accumulates `C_row = E[G G^T]` and `C_col = E[G^T G]` across `num_batches` training
    micro-batches on device in float32, then solves Fiedler orderings `(pi_r, pi_c)`.
    """
    target_list = list(target_names)
    named_modules = dict(model.named_modules())
    missing = [name for name in target_list if name not in named_modules]
    if missing:
        raise KeyError(f"Target layers not found in model: {missing[:5]}")

    dev = torch.device(device)
    saved_req_grad: dict[nn.Parameter, bool] = {}
    for p in model.parameters():
        saved_req_grad[p] = p.requires_grad
        p.requires_grad_(False)

    target_weights: dict[str, nn.Parameter] = {}
    fisher_acc: dict[str, torch.Tensor] = {}
    crow_acc: dict[str, torch.Tensor] = {}
    ccol_acc: dict[str, torch.Tensor] = {}
    for name in target_list:
        mod = named_modules[name]
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"Target module {name} must be nn.Linear, got {type(mod)}")
        mod.weight.requires_grad_(True)
        target_weights[name] = mod.weight
        d_out, d_in = int(mod.out_features), int(mod.in_features)
        if need_fisher:
            fisher_acc[name] = torch.zeros((d_out, d_in), device=dev, dtype=torch.float32)
        crow_acc[name] = torch.zeros((d_out, d_out), device=dev, dtype=torch.float32)
        ccol_acc[name] = torch.zeros((d_in, d_in), device=dev, dtype=torch.float32)

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    count = 0
    try:
        for batch in batches:
            if count >= num_batches:
                break
            model.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            loss.backward()
            with torch.no_grad():
                for name, param in target_weights.items():
                    if param.grad is not None:
                        g = param.grad.detach().to(device=dev, dtype=torch.float32)
                        if need_fisher:
                            fisher_acc[name].add_(g * g)
                        crow_acc[name].addmm_(g, g.T)
                        ccol_acc[name].addmm_(g.T, g)
            count += 1
    finally:
        model.zero_grad(set_to_none=True)
        for p, flag in saved_req_grad.items():
            p.requires_grad_(flag)
        model.train(was_training)

    if count == 0:
        raise ValueError("compute_fisher_and_grad_orderings received 0 batches")

    fisher_out: dict[str, np.ndarray] | None = {} if need_fisher else None
    ord_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    inv_c = 1.0 / float(count)
    for name in target_list:
        if fisher_out is not None:
            fisher_out[name] = (fisher_acc[name] * inv_c).cpu().numpy().astype(np.float64)
        ord_out[name] = compute_grad_covariance_ordering_from_cov(
            crow_acc[name] * inv_c,
            ccol_acc[name] * inv_c,
            knn=knn,
        )
    return fisher_out, ord_out


def pool_landscape_blocks(landscape: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Mean-pool a 2D sensitivity matrix into `(rows // block_size, cols // block_size)` tiles."""
    arr = np.asarray(landscape, dtype=np.float64)
    rows, cols = arr.shape
    if rows % block_size != 0 or cols % block_size != 0:
        raise ValueError(f"Shape {arr.shape} is not divisible by block_size={block_size}")
    r_b = rows // block_size
    c_b = cols // block_size
    return arr.reshape(r_b, block_size, c_b, block_size).mean(axis=(1, 3))


def rank_normalize_landscape(landscape: np.ndarray, seed: int = 0) -> np.ndarray:
    """Rank-normalize a 2D sensitivity landscape uniformly onto (0, 1].

    Adds infinitesimal deterministic jitter for tie-breaking so exact zeros do
    not collapse onto identical ranks while strictly preserving positive ordering.
    """
    arr = np.asarray(landscape, dtype=np.float64)
    flat = arr.ravel()
    n = flat.size
    if n == 0:
        raise ValueError("Cannot rank-normalize empty landscape")
    rng = np.random.default_rng(seed)
    scale = float(np.max(np.abs(flat))) if np.any(flat != 0.0) else 1.0
    jitter = rng.uniform(0.0, 1e-12 * scale, size=n)
    order = np.argsort(flat + jitter, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64) / float(n)
    return ranks.reshape(arr.shape)


def compute_contrastive_landscape(
    task_fisher: np.ndarray,
    prior_fisher: np.ndarray,
    obstacle_exponent: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Compute porous-media contrastive permeability C_ij = r_task * (1 - r_prior)^beta.

    High prior-sensitivity synapses act as low-permeability obstacles ('rocks'),
    routing invading clusters through task-sensitive pores with minimal prior interference.
    """
    s_task = np.asarray(task_fisher, dtype=np.float64)
    s_prior = np.asarray(prior_fisher, dtype=np.float64)
    if s_task.shape != s_prior.shape:
        raise ValueError(f"Fisher shape mismatch: {s_task.shape} != {s_prior.shape}")
    r_task = rank_normalize_landscape(s_task, seed=seed)
    r_prior = rank_normalize_landscape(s_prior, seed=seed + 7919)
    floor = 1.0 / float(max(r_prior.size, 1))
    pore_openness = np.maximum(1.0 - r_prior, floor) ** float(obstacle_exponent)
    contrastive = r_task * pore_openness
    return rank_normalize_landscape(contrastive, seed=seed + 15_485_863)
