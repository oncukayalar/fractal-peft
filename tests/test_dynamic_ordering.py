"""Unit and integration tests for Dynamic Gradient-Covariance Fiedler Ordering."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from fractal_peft import (
    build_mask_for_layer,
    compute_fiedler_ordering,
    compute_fisher_and_grad_orderings,
    compute_target_k,
)
from fractal_peft.tasks.symbolic import run_symbolic_experiment
from fractal_peft.tasks.vision import run_vision_experiment
from fractal_peft.tasks.walker import run_walker_experiment


def test_dynamic_grad_covariance_recovers_active_task_blocks_when_w0_is_isotropic() -> None:
    """When W0 is isotropic white noise, static Fiedler fails while grad-covariance recovers task blocks."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    n_out, n_in = 64, 64

    # Isotropic static weights: zero planted row/col correlation in W0 itself
    model = nn.Sequential(nn.Linear(n_in, n_out, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.randn(n_out, n_in))

    # Planted task subspace: 4 disjoint blocks of 16 output & 16 input channels, randomly shuffled
    perm_out = rng.permutation(n_out)
    perm_in = rng.permutation(n_in)
    inv_out = np.argsort(perm_out)
    inv_in = np.argsort(perm_in)

    batches = []
    # Smoothly chained 4-block task structure so the Fiedler eigenvalue is non-degenerate
    chain_mix = torch.tensor(
        [
            [1.0, 0.25, 0.0, 0.0],
            [0.25, 1.0, 0.25, 0.0],
            [0.0, 0.25, 1.0, 0.25],
            [0.0, 0.0, 0.25, 1.0],
        ]
    )
    for _ in range(16):
        z_in = (torch.randn(16, 4) @ chain_mix).repeat_interleave(16, dim=1) + 0.05 * torch.randn(
            16, n_in
        )
        x = z_in[:, torch.from_numpy(inv_in)]
        z_err = (torch.randn(16, 4) @ chain_mix).repeat_interleave(16, dim=1) + 0.05 * torch.randn(
            16, n_out
        )
        err_signal = z_err[:, torch.from_numpy(inv_out)]
        batches.append((x, err_signal))

    def _loss_fn(m: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        xb, upstream_grad = batch
        return -(m(xb) * upstream_grad).mean()

    fisher_dict, grad_ord = compute_fisher_and_grad_orderings(
        model=model,
        target_names=["0"],
        batches=batches,
        loss_fn=_loss_fn,
        device="cpu",
        num_batches=16,
        knn=15,
        need_fisher=True,
    )
    assert fisher_dict is not None and "0" in fisher_dict
    pi_r_dyn, _ = grad_ord["0"]
    pi_r_stat, _ = compute_fiedler_ordering(model[0].weight, knn=16)

    # Measure block-label contiguity (fraction of adjacent sorted neurons belonging to same planted block)
    true_block_id = np.repeat(np.arange(4), 16)[np.argsort(perm_out)]
    dyn_Purity = float(np.mean(true_block_id[pi_r_dyn[:-1]] == true_block_id[pi_r_dyn[1:]]))
    stat_Purity = float(np.mean(true_block_id[pi_r_stat[:-1]] == true_block_id[pi_r_stat[1:]]))

    assert dyn_Purity > 0.85, f"Expected dynamic ordering purity > 0.85, got {dyn_Purity:.3f}"
    assert dyn_Purity > stat_Purity + 0.45


@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_three_way_ordering_exact_k_and_degree_multiset_parity(granularity: str) -> None:
    """fractal_ip, fractal_ip_grad, and fractal_ip_permuted must share exact K and degree multisets."""
    rng = np.random.default_rng(77)
    w = rng.normal(size=(128, 128))
    target_k = compute_target_k(128, 128, rank=8, granularity=granularity)
    stat_ord = compute_fiedler_ordering(w)
    grad_ord = (rng.permutation(128).astype(np.int64), rng.permutation(128).astype(np.int64))

    m_stat, _ = build_mask_for_layer(
        w, "fractal_ip", target_k, granularity=granularity, ordering=stat_ord, seed=19
    )
    m_grad, _ = build_mask_for_layer(
        w, "fractal_ip_grad", target_k, granularity=granularity, ordering=grad_ord, seed=19
    )
    m_perm, _ = build_mask_for_layer(
        w, "fractal_ip_permuted", target_k, granularity=granularity, ordering=stat_ord, seed=19
    )

    assert int(m_stat.sum()) == target_k
    assert int(m_grad.sum()) == target_k
    assert int(m_perm.sum()) == target_k

    # All three are axis permutations of the EXACT SAME underlying fractal cluster!
    for m_other in (m_grad, m_perm):
        assert np.array_equal(np.sort(m_stat.sum(axis=1)), np.sort(m_other.sum(axis=1)))
        assert np.array_equal(np.sort(m_stat.sum(axis=0)), np.sort(m_other.sum(axis=0)))
    assert not np.array_equal(m_stat, m_grad)
    assert not np.array_equal(m_grad, m_perm)


def test_large_llm_dimension_sparse_fiedler_solver() -> None:
    """Verify scalable sparse Fiedler solver for n > 2048 (LLM layer size)."""
    rng = np.random.default_rng(11)
    w = rng.normal(size=(2304, 256)).astype(np.float32)
    pi_r, pi_c = compute_fiedler_ordering(w, knn=24)
    assert pi_r.shape == (2304,)
    assert pi_c.shape == (256,)
    assert np.unique(pi_r).size == 2304
    assert np.unique(pi_c).size == 256


def test_task_runners_support_dynamic_grad_methods() -> None:
    """Smoke-test fractal_ip_grad and fisher_ip_grad across all 3 task suites."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    r_sym1 = run_symbolic_experiment("fractal_ip_grad", rank=8, epochs=2, seed=0, device=device)
    r_sym2 = run_symbolic_experiment("fisher_ip_grad", rank=8, epochs=2, seed=0, device=device)
    assert r_sym1.adapter_params == r_sym2.adapter_params == 131_072

    r_wlk = run_walker_experiment("fractal_ip_grad", rank=8, epochs=2, seed=0, device=device)
    assert r_wlk.adapter_params == 32_768

    r_vis = run_vision_experiment(
        "eurosat", "fractal_ip_grad", rank=8, epochs=2, seed=0, device=device
    )
    assert r_vis.adapter_params == 516_096
