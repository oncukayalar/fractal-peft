"""Unit tests for inertial IP kernels, spanning connectivity, D_f monotonicity, and Fiedler ordering."""

from __future__ import annotations

import numpy as np
import pytest

from fractal_peft import (
    CANONICAL_F_VALUES,
    DEFAULT_FIELD_BIAS,
    box_count_df,
    build_mask_for_layer,
    compute_fiedler_ordering,
    generate_exact_k_ip_mask,
    run_inertial_ip_breakthrough,
    spanning_metrics,
)


def test_intrinsic_df_monotonic_across_inertia_forces() -> None:
    """Unconstrained breakthrough D_f(f) must decrease monotonically with inertia f."""
    means: list[float] = []
    for f in CANONICAL_F_VALUES:
        dfs = []
        for seed in range(6):
            w = np.random.default_rng(seed).random((192, 192))
            state, _, _, _, _, percolated, _ = run_inertial_ip_breakthrough(
                w, inertia_force=f, field_bias=DEFAULT_FIELD_BIAS
            )
            assert percolated
            dfs.append(box_count_df(state == 2))
        means.append(float(np.mean(dfs)))

    for i in range(len(means) - 1):
        assert means[i] > means[i + 1], (
            f"Expected strictly decreasing D_f(f), got {list(zip(CANONICAL_F_VALUES, means, strict=True))}"
        )
    assert means[0] > 1.65
    assert means[-1] < 1.25


@pytest.mark.parametrize("f", CANONICAL_F_VALUES)
def test_exact_k_spanning_across_low_and_high_f(f: float) -> None:
    """Exact-K IP masks must contain exactly K sites and span across the lattice when K >= L."""
    w = np.random.default_rng(17).random((128, 128))
    target_k = 2048  # matches r=8 on 128x128: 8 * (128 + 128) = 2048
    mask, info = generate_exact_k_ip_mask(
        w, target_k=target_k, inertia_force=f, field_bias=DEFAULT_FIELD_BIAS
    )
    assert int(np.count_nonzero(mask)) == target_k
    assert info["actual_k"] == target_k
    assert info["spanned"] is True
    span = spanning_metrics(mask)
    assert span["spans_rows"] is True
    assert span["shortest_spanning_path_len"] is not None
    # Low-f critical clusters form a single connected component; intermediate-f keeps >50% in main spanning cluster
    if f <= 2.2 and info["regime"] == "pruned_backbone":
        assert span["num_components"] == 1
    assert span["largest_component_fraction"] > 0.5


def test_auto_orient_spanning_on_rectangular_matrices() -> None:
    """Rectangular layers (d_out > d_in) span cleanly across the shorter axis."""
    rng = np.random.default_rng(5)
    w = rng.random((1536, 384))
    target_k = 8 * (1536 + 384)  # 15360
    mask, info = generate_exact_k_ip_mask(w, target_k=target_k, inertia_force=4.2)
    assert info["transposed"] is True
    assert int(np.count_nonzero(mask)) == target_k
    span = spanning_metrics(mask)
    assert span["spans_cols"] is True


def test_fiedler_ordering_recovers_block_correlation() -> None:
    """Fiedler ordering must group correlated rows/columns contiguously after shuffling."""
    rng = np.random.default_rng(99)
    # Construct 64x64 matrix with 4 distinct correlated feature blocks
    block_vecs = rng.normal(size=(4, 16))
    rows_clean = np.repeat(block_vecs, 16, axis=0) + 0.05 * rng.normal(size=(64, 16))
    cols_clean = rng.normal(size=(16, 4))
    base = rows_clean @ np.repeat(cols_clean, 16, axis=1)
    base += 0.02 * rng.normal(size=(64, 64))

    perm_r = rng.permutation(64)
    perm_c = rng.permutation(64)
    shuffled = base[np.ix_(perm_r, perm_c)]

    pi_r, pi_c = compute_fiedler_ordering(shuffled, knn=16)
    reordered = shuffled[np.ix_(pi_r, pi_c)]

    # Adjacent rows in reordered matrix should have much higher cosine similarity than shuffled
    def mean_adj_cos(mat: np.ndarray) -> float:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        u = mat / np.maximum(norms, 1e-12)
        return float(np.mean(np.sum(u[:-1] * u[1:], axis=1)))

    assert mean_adj_cos(reordered) > mean_adj_cos(shuffled) + 0.25


@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_ordered_vs_permuted_preserves_degree_multisets(granularity: str) -> None:
    """Fractal-IP and Fractal-IP-Permuted must share exact K and row/col degree multisets."""
    rng = np.random.default_rng(21)
    w = rng.normal(size=(128, 128))
    target_k = 8 * (128 + 128)  # 2048
    ordering = compute_fiedler_ordering(w)

    mask_ord, _ = build_mask_for_layer(
        w,
        method="fractal_ip",
        target_k=target_k,
        granularity=granularity,
        inertia_force=4.2,
        ordering=ordering,
        seed=13,
    )
    mask_perm, _ = build_mask_for_layer(
        w,
        method="fractal_ip_permuted",
        target_k=target_k,
        granularity=granularity,
        inertia_force=4.2,
        ordering=ordering,
        seed=13,
    )

    assert int(np.count_nonzero(mask_ord)) == target_k
    assert int(np.count_nonzero(mask_perm)) == target_k
    # Exact row and column degree multisets must be identical!
    assert np.array_equal(np.sort(mask_ord.sum(axis=1)), np.sort(mask_perm.sum(axis=1)))
    assert np.array_equal(np.sort(mask_ord.sum(axis=0)), np.sort(mask_perm.sum(axis=0)))
    # Yet the actual active coordinates differ
    assert not np.array_equal(mask_ord, mask_perm)
