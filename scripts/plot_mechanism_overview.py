"""Generate Paper Fig. 1 (fig0): White-vector 4-panel exact-K mechanism overview.

Runs the real Numba exact-K inertial invasion-percolation kernel, backbone-locked
thermal depinning, and PorousObstacleRegistry on a 96x96 synthetic prior-hub
landscape at bit-exact budget K = r * (H + W) = 384 (r = 2, 4.17% density)
across every panel.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_fractal_peft"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fractal_peft.adapters import _depin_single_mask_2d
from fractal_peft.continual import PorousObstacleRegistry
from fractal_peft.ip_kernels import (
    DEFAULT_FIELD_BIAS,
    extract_shortest_active_backbone,
    generate_exact_k_ip_mask,
)
from fractal_peft.metrics import effective_rank

N_SIDE = 96
RANK = 2
TARGET_K = RANK * (N_SIDE + N_SIDE)  # 384 (exact integer parity with LoRA r=2, 4.17% density)

# Okabe-Ito colorblind-safe publication palette
COL_PORCELAIN = "#FAFBFD"
COL_AMBER_FILL = "#F59E0B"
COL_AMBER_EDGE = "#B45309"
COL_LORA = "#CC79A7"
COL_TOPK = "#D55E00"
COL_IP = "#0072B2"
COL_DEPIN = "#009E73"
COL_GOLD = "#FFD700"
COL_GOLD_OUTLINE = "#1F2937"
STAGE_COLORS = ("#0072B2", "#009E73", "#AA3377", "#332288")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.4,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.6,
            "figure.facecolor": "white",
            "axes.facecolor": COL_PORCELAIN,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.85,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def _gaussian_2d(
    yy: np.ndarray,
    xx: np.ndarray,
    cy: float,
    cx: float,
    sy: float,
    sx: float,
    amp: float,
) -> np.ndarray:
    return amp * np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))


def _build_synthetic_landscapes() -> tuple[np.ndarray, list[np.ndarray]]:
    """Build 96x96 prior-knowledge hub field S_prior and 4 task-Fisher fields."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:N_SIDE, 0:N_SIDE].astype(np.float64)

    # Five interior prior-knowledge hubs leaving wide open porous corridors from row 0 -> 95
    s_prior = (
        _gaussian_2d(yy, xx, 24.0, 24.0, 6.2, 6.0, 1.05)
        + _gaussian_2d(yy, xx, 26.0, 62.0, 5.8, 5.0, 1.00)
        + _gaussian_2d(yy, xx, 68.0, 25.0, 6.0, 5.8, 1.00)
        + _gaussian_2d(yy, xx, 66.0, 63.0, 6.0, 5.0, 1.02)
        + _gaussian_2d(yy, xx, 46.0, 45.5, 5.8, 5.4, 0.98)
        + rng.uniform(0.0, 0.03, size=(N_SIDE, N_SIDE))
    )

    # Task corridors: each task strongly hits the shared prior hubs (realistic raw gradients)
    # while also exposing its own distinct porous channel across rows 0 -> 95.
    c1 = 0.90 * np.exp(-0.5 * ((xx - (9.0 + 3.5 * np.sin(yy / 14.0))) / 4.0) ** 2)
    c2 = 0.90 * np.exp(-0.5 * ((xx - (36.0 - 4.5 * np.sin(yy / 13.0))) / 3.8) ** 2)
    c3 = 0.90 * np.exp(-0.5 * ((xx - (56.0 + 4.0 * np.cos(yy / 13.0))) / 3.8) ** 2)
    c4 = 0.90 * np.exp(-0.5 * ((xx - (86.0 - 2.6 * np.cos(yy / 14.0))) / 4.0) ** 2)

    s_tasks = [
        1.15 * s_prior + c1 + rng.uniform(0.0, 0.04, size=(N_SIDE, N_SIDE)),
        1.40 * s_prior + c2 + rng.uniform(0.0, 0.04, size=(N_SIDE, N_SIDE)),
        1.40 * s_prior + c3 + rng.uniform(0.0, 0.04, size=(N_SIDE, N_SIDE)),
        1.40 * s_prior + c4 + rng.uniform(0.0, 0.04, size=(N_SIDE, N_SIDE)),
    ]
    return s_prior, s_tasks


def _mask_rgba(mask: np.ndarray, hex_color: str, alpha: float = 0.96) -> np.ndarray:
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float64)
    rgb = mcolors.to_rgb(hex_color)
    rgba[mask, 0] = rgb[0]
    rgba[mask, 1] = rgb[1]
    rgba[mask, 2] = rgb[2]
    rgba[mask, 3] = alpha
    return rgba


def _plot_prior_hubs(ax: plt.Axes, r0: np.ndarray) -> None:
    """Render shared prior-knowledge hubs R^(0)_ij identically on all 4 panels."""
    ax.imshow(
        np.full((N_SIDE, N_SIDE, 3), mcolors.to_rgb(COL_PORCELAIN)),
        interpolation="nearest",
        origin="upper",
        zorder=0,
    )
    amber_rgb = mcolors.to_rgb(COL_AMBER_FILL)
    amber_rgba = np.zeros((N_SIDE, N_SIDE, 4), dtype=np.float64)
    amber_rgba[..., 0] = amber_rgb[0]
    amber_rgba[..., 1] = amber_rgb[1]
    amber_rgba[..., 2] = amber_rgb[2]
    amber_rgba[..., 3] = np.clip((r0 - 0.55) / 0.45, 0.0, 1.0) * 0.52
    ax.imshow(amber_rgba, interpolation="nearest", origin="upper", zorder=1)
    ax.contour(
        r0,
        levels=[0.85],
        colors=[COL_AMBER_EDGE],
        linewidths=0.95,
        linestyles="--",
        origin="upper",
        zorder=4,
    )


def _trace_ordered_backbone(backbone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered (x_cols, y_rows) along a 4-connected top-to-bottom backbone via BFS."""
    from collections import deque

    rows, cols = backbone.shape
    parent: dict[tuple[int, int], tuple[int, int] | None] = {}
    q: deque[tuple[int, int]] = deque()
    for c in range(cols):
        if backbone[0, c]:
            node = (0, c)
            parent[node] = None
            q.append(node)
    target: tuple[int, int] | None = None
    while q:
        r, c = q.popleft()
        if r == rows - 1:
            target = (r, c)
            break
        for dr, dc in ((1, 0), (0, -1), (0, 1), (-1, 0)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and backbone[nr, nc]:
                nxt = (nr, nc)
                if nxt not in parent:
                    parent[nxt] = (r, c)
                    q.append(nxt)
    if target is None:
        return np.array([]), np.array([])
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = target
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    ys = np.array([p[0] for p in path], dtype=np.float64)
    xs = np.array([p[1] for p in path], dtype=np.float64)
    return xs, ys


def build_mechanism_figure(out_dir: Path) -> tuple[Path, Path]:
    _configure_style()
    s_prior, s_tasks = _build_synthetic_landscapes()

    # Initialize Stage-0 prior rock registry R^(0)_ij
    reg = PorousObstacleRegistry()
    reg.initialize_from_prior({"W": s_prior}, seed=7)
    r0 = reg.obstacles["W"]
    hub_core = r0 >= 0.85

    # Panel A: LoRA (r = 2, K = 2 * 192 = 384)
    rng_a = np.random.default_rng(19)
    b_mat = rng_a.standard_normal((N_SIDE, RANK)) / np.sqrt(RANK)
    a_mat = rng_a.standard_normal((RANK, N_SIDE)) / np.sqrt(RANK)
    assert b_mat.size + a_mat.size == TARGET_K
    dw_lora = b_mat @ a_mat
    lora_rank = int(np.linalg.matrix_rank(dw_lora))
    lora_dense_n = int(np.count_nonzero(np.abs(dw_lora) > 1e-9))
    assert lora_rank == RANK and lora_dense_n == N_SIDE * N_SIDE
    lora_erank = float(effective_rank(dw_lora))
    lora_norm = np.abs(dw_lora) / np.percentile(np.abs(dw_lora), 98.5)
    lora_norm = np.clip(lora_norm, 0.0, 1.0)

    # Panel B: Greedy Fisher-TopK / RoSA (exact K = 384)
    flat_order = np.argsort(s_tasks[0].ravel(), kind="mergesort")
    m_topk = np.zeros(N_SIDE * N_SIDE, dtype=bool)
    m_topk[flat_order[-TARGET_K:]] = True
    m_topk = m_topk.reshape((N_SIDE, N_SIDE))
    assert int(np.count_nonzero(m_topk)) == TARGET_K
    topk_spanned = bool(np.any(extract_shortest_active_backbone(m_topk)))
    assert not topk_spanned, "Expected Fisher-TopK to fail top-to-bottom spanning"
    hub_hit_topk = 100.0 * float(np.count_nonzero(m_topk & hub_core)) / float(TARGET_K)
    assert hub_hit_topk >= 45.0, f"Expected heavy hub collision, got {hub_hit_topk:.1f}%"

    # Panel C: Depin-CFisher-IP (single stage, f = 4.2, beta = 2.0, gamma = 1.8, exact K = 384)
    c1 = reg.compute_stage_permeability({"W": s_tasks[0]}, obstacle_exponent=2.0, seed=11)["W"]
    m_init, _ = generate_exact_k_ip_mask(
        c1,
        target_k=TARGET_K,
        inertia_force=4.2,
        field_bias=DEFAULT_FIELD_BIAS,
        degree_repulsion=1.8,
    )
    bb_init = extract_shortest_active_backbone(m_init)
    mag = 0.2 + 0.8 * c1 + 0.5 * bb_init.astype(np.float64)
    idx = np.arange(N_SIDE, dtype=np.int64)
    m_depin, n_swapped = _depin_single_mask_2d(
        m_init,
        mag,
        c1,
        idx,
        idx,
        granularity="element",
        depin_fraction=0.15,
        seed=13,
    )
    assert int(np.count_nonzero(m_depin)) == TARGET_K
    assert n_swapped > 0, "Expected non-zero depinning swaps"
    backbone_c = extract_shortest_active_backbone(m_depin)
    assert bool(np.any(backbone_c)), "Expected Depin-CFisher-IP to span top-to-bottom"
    hub_hit_c = 100.0 * float(np.count_nonzero(m_depin & hub_core)) / float(TARGET_K)
    assert int(np.count_nonzero(m_depin & (r0 >= 0.78))) == 0, (
        "Expected Panel C vein to visibly clear R0 >= 0.78"
    )
    rng_c = np.random.default_rng(23)
    dw_c = m_depin.astype(np.float64) * rng_c.standard_normal((N_SIDE, N_SIDE))
    ip_erank = float(effective_rank(dw_c))
    depin_new = m_depin & (~m_init)
    depin_surv = m_depin & m_init

    # Panel D: 4-Stage Continual Vein Merging (T1 -> T4, exact K = 384 each, zero replay)
    reg4 = PorousObstacleRegistry()
    reg4.initialize_from_prior({"W": s_prior}, seed=7)
    stage_masks: list[np.ndarray] = []
    stage_hub_hits: list[float] = []
    for t, st in enumerate(s_tasks, start=1):
        ct = reg4.compute_stage_permeability({"W": st}, obstacle_exponent=2.0, seed=100 + t)["W"]
        mt, _ = generate_exact_k_ip_mask(
            ct,
            target_k=TARGET_K,
            inertia_force=4.2,
            field_bias=DEFAULT_FIELD_BIAS,
            degree_repulsion=1.8,
        )
        assert int(np.count_nonzero(mt)) == TARGET_K
        assert bool(np.any(extract_shortest_active_backbone(mt))), f"Stage T{t} failed to span"
        reg4.solidify_stage(
            {"W": st},
            stage_name=f"T{t}",
            active_masks={"W": mt},
            solidification_mode="invaded",
            vein_hardness=0.98,
        )
        stage_masks.append(mt)
        assert int(np.count_nonzero(mt & (r0 >= 0.78))) == 0, (
            f"Expected stage T{t} to visibly clear R0 >= 0.78"
        )
        stage_hub_hits.append(100.0 * float(np.count_nonzero(mt & hub_core)) / float(TARGET_K))

    # Verify exact 0.0% cross-stage collision across all pairs
    total_coll = 0
    for i in range(len(stage_masks)):
        for j in range(i + 1, len(stage_masks)):
            total_coll += int(np.count_nonzero(stage_masks[i] & stage_masks[j]))
    assert total_coll == 0, f"Expected 0 cross-stage collisions, got {total_coll}"

    print(
        f"Verified exact K={TARGET_K} across all panels | "
        f"LoRA rank={lora_rank} erank={lora_erank:.1f} | "
        f"TopK hub_hit={hub_hit_topk:.1f}% span=0% | "
        f"Depin-CF hub_hit={hub_hit_c:.1f}% swaps={n_swapped} erank={ip_erank:.1f} span=100% | "
        f"4-Stage collisions=0 hub_hits={[round(x, 1) for x in stage_hub_hits]}",
        flush=True,
    )

    # Render 1x4 publication-grade white-vector figure
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 3.65))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.89, bottom=0.37, wspace=0.13)

    # Panel A: LoRA
    ax_a = axes[0]
    _plot_prior_hubs(ax_a, r0)
    lora_rgb = mcolors.to_rgb(COL_LORA)
    lora_rgba = np.zeros((N_SIDE, N_SIDE, 4), dtype=np.float64)
    lora_rgba[..., 0] = lora_rgb[0]
    lora_rgba[..., 1] = lora_rgb[1]
    lora_rgba[..., 2] = lora_rgb[2]
    lora_rgba[..., 3] = 0.08 + 0.66 * lora_norm
    ax_a.imshow(lora_rgba, interpolation="nearest", origin="upper", zorder=2)
    ax_a.set_title("A. LoRA (Dense $BA$)", fontsize=9.6, pad=5)
    ax_a.set_ylabel("Output Channels (96)", fontsize=8.9)
    ax_a.text(
        0.5,
        -0.21,
        f"100% perturbed | 100% hubs hit\nRank $\\leq {RANK}$ (erank {lora_erank:.1f})",
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#222222",
    )

    # Panel B: Fisher-TopK (Sparse)
    ax_b = axes[1]
    _plot_prior_hubs(ax_b, r0)
    ax_b.imshow(_mask_rgba(m_topk, COL_TOPK, alpha=0.92), interpolation="nearest", zorder=2)
    ax_b.set_title("B. Fisher-TopK (Sparse)", fontsize=9.6, pad=5)
    ax_b.text(
        0.5,
        -0.21,
        f"0% spanning (hub islands)\n{hub_hit_topk:.1f}% inside prior hubs",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#222222",
    )

    # Panel C: Depin-CFisher-IP
    ax_c = axes[2]
    _plot_prior_hubs(ax_c, r0)
    ax_c.imshow(_mask_rgba(depin_surv, COL_IP, alpha=0.94), interpolation="nearest", zorder=2)
    ax_c.imshow(_mask_rgba(depin_new, COL_DEPIN, alpha=0.96), interpolation="nearest", zorder=3)
    bb_xs, bb_ys = _trace_ordered_backbone(backbone_c)
    ax_c.plot(bb_xs, bb_ys, color=COL_GOLD_OUTLINE, lw=2.45, solid_capstyle="round", zorder=5)
    ax_c.plot(bb_xs, bb_ys, color=COL_GOLD, lw=1.35, solid_capstyle="round", zorder=6)
    ax_c.set_title("C. Depin-CFisher-IP", fontsize=9.6, pad=5)
    ax_c.text(
        0.5,
        -0.21,
        f"100% spanned | {hub_hit_c:.1f}% hub hits\nerank {ip_erank:.1f} ({n_swapped} swaps)",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#222222",
    )

    # Panel D: 4-Stage Continual Vein Merging
    ax_d = axes[3]
    _plot_prior_hubs(ax_d, r0)
    for mt, col in zip(stage_masks, STAGE_COLORS, strict=True):
        ax_d.imshow(_mask_rgba(mt, col, alpha=0.94), interpolation="nearest", zorder=2)
    ax_d.set_title("D. 4-Stage Vein Merging", fontsize=9.6, pad=5)
    ax_d.text(
        0.5,
        -0.21,
        "4$\\times$100% spanned | 0.0% overlap\n0.0% hub hits across $T_1$–$T_4$",
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#222222",
    )

    for idx_ax, ax in enumerate(axes):
        ax.set_xticks([0, N_SIDE - 1])
        ax.set_xticklabels(["0", "95"], fontsize=8.6)
        if idx_ax == 0:
            ax.set_yticks([0, N_SIDE - 1])
            ax.set_yticklabels(["0", "95"], fontsize=8.6)
        else:
            ax.set_yticks([])
        ax.grid(False)
        for sp_name in ("top", "right", "bottom", "left"):
            ax.spines[sp_name].set_visible(True)
            ax.spines[sp_name].set_linewidth(0.85)
            ax.spines[sp_name].set_color("#333333")

    fig.text(
        0.525,
        0.298,
        "Input Channels (96)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#222222",
    )

    # Single clean legend across the bottom (2 compact rows, clear of all captions)
    legend_handles = [
        mpatches.Patch(
            facecolor=(*mcolors.to_rgb(COL_AMBER_FILL), 0.45),
            edgecolor=COL_AMBER_EDGE,
            linestyle="--",
            linewidth=1.0,
            label="Prior Hubs $R^{(0)}_{ij} \\geq 0.85$",
        ),
        mpatches.Patch(facecolor=COL_LORA, alpha=0.72, label="LoRA Dense Smear"),
        mpatches.Patch(facecolor=COL_TOPK, alpha=0.92, label="Top-$K$ Hub Hits"),
        mpatches.Patch(facecolor=COL_IP, alpha=0.94, label="Porous IP (C) / $T_1$ (D)"),
        mpatches.Patch(facecolor=COL_DEPIN, alpha=0.96, label="15% Depin (C) / $T_2$ (D)"),
        Line2D(
            [0],
            [0],
            color=COL_GOLD,
            linewidth=2.3,
            solid_capstyle="round",
            label="Locked Backbone (Gold)",
            path_effects=[
                __import__("matplotlib.patheffects", fromlist=["Stroke"]).Stroke(
                    linewidth=3.6, foreground=COL_GOLD_OUTLINE
                ),
                __import__("matplotlib.patheffects", fromlist=["Normal"]).Normal(),
            ],
        ),
        mpatches.Patch(facecolor=STAGE_COLORS[2], alpha=0.94, label="Stage $T_3$ Vein"),
        mpatches.Patch(facecolor=STAGE_COLORS[3], alpha=0.94, label="Stage $T_4$ Vein"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.01),
        ncol=4,
        fontsize=8.5,
        frameon=True,
        edgecolor="#CCCCCC",
        facecolor="white",
        columnspacing=1.0,
        handletextpad=0.45,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig0_porous_mechanism_overview.png"
    pdf_path = out_dir / "fig0_porous_mechanism_overview.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} & {pdf_path}", flush=True)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper Fig. 1 (fig0 mechanism overview)")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    build_mechanism_figure(args.out_dir)


if __name__ == "__main__":
    main()
