"""Render 7 step-by-step physics & matrix animations (GIF) for the Visual Paper Guide and README.

Uses the actual Numba inertial invasion-percolation kernels (`src/fractal_peft/ip_kernels.py`),
parent-pointer/BFS backbone extractor, and `PorousObstacleRegistry` (`src/fractal_peft/continual.py`)
so every animated frame reflects exact algorithm and statistical-physics behavior.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, Phys. Rev. E 60(6), 7600-7603 (1999).
"""

from __future__ import annotations

import os
import tempfile
from collections import deque
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_fractal_peft"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fractal_peft.continual import PorousObstacleRegistry
from fractal_peft.fisher import rank_normalize_landscape
from fractal_peft.ip_kernels import (
    BC_CLOSED,
    DEFAULT_FIELD_BIAS,
    _run_inertial_ip_core,
    box_count_df_numba,
    extract_shortest_active_backbone,
    generate_exact_k_ip_mask,
)
from fractal_peft.quant.qfractal import NF4_CODEBOOK

BG_DARK = "#0b1120"
PANEL_BG = "#111827"
GRID_COL = "#1e293b"
TEXT_MAIN = "#f8fafc"
TEXT_SUB = "#94a3b8"
AMBER_ROCK = "#f59e0b"
CORAL_LORA = "#fb7185"
RED_ROSA = "#f43f5e"
CYAN_IP = "#22d3ee"
GOLD_BACKBONE = "#fde047"
GREEN_NEW = "#4ade80"
VIOLET_S3 = "#a78bfa"
ORANGE_S4 = "#fb923c"

STAGE_COLORS_8 = [
    ("#22d3ee", (0.13, 0.83, 0.94)),  # T1 SQL
    ("#4ade80", (0.29, 0.87, 0.50)),  # T2 Clinical
    ("#a78bfa", (0.65, 0.55, 0.98)),  # T3 Tool API
    ("#fb923c", (0.98, 0.57, 0.24)),  # T4 Titan-23
    ("#f472b6", (0.96, 0.45, 0.71)),  # T5 Cypher
    ("#38bdf8", (0.22, 0.74, 0.97)),  # T6 Sec Firewall
    ("#facc15", (0.98, 0.80, 0.08)),  # T7 K8s Manifest
    ("#2dd4bf", (0.18, 0.83, 0.75)),  # T8 PromQL
]


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return Image.fromarray(buf[:, :, :3].copy())


def _save_gif(
    frames: list[Image.Image],
    durations_ms: list[int],
    out_path: Path,
    *,
    colors: int = 128,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors) for fr in frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KiB, {len(frames)} frames)")


def _make_prior_and_task_landscapes(
    H: int = 48, W: int = 48, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """Create structured prior-knowledge hub rocks R_ij and task sensitivity S_task."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]

    prior = np.zeros((H, W), dtype=np.float64)
    hubs = [
        (12, 14, 5.5, 4.5, 1.0),
        (23, 31, 6.0, 5.0, 0.95),
        (35, 18, 5.0, 5.5, 0.92),
        (15, 37, 4.0, 4.0, 0.80),
        (38, 36, 4.5, 4.5, 0.85),
    ]
    for cy, cx, sy, sx, amp in hubs:
        prior += amp * np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
    prior[21:24, :] += 0.38
    prior[:, 13:16] += 0.34
    prior += 0.08 * rng.random((H, W))
    r_prior = rank_normalize_landscape(prior, seed=seed)

    task = 0.72 * prior.copy()
    task_channels = [
        (10, 25, 7.0, 4.0, 0.85),
        (26, 9, 8.0, 4.0, 0.88),
        (28, 23, 7.5, 3.8, 0.84),
        (40, 27, 6.5, 4.5, 0.90),
    ]
    for cy, cx, sy, sx, amp in task_channels:
        task += amp * np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
    task += 0.32 * rng.random((H, W))
    r_task = rank_normalize_landscape(task, seed=seed + 1)
    return r_prior, r_task


def _make_rank_one_fisher_landscape(H: int = 48, W: int = 48, seed: int = 23) -> np.ndarray:
    """Synthesize a heavy-tailed rank-one outer-product empirical Fisher matrix S = sum (g ⊗ a)^2."""
    rng = np.random.default_rng(seed)
    g_base = np.exp(rng.normal(0.0, 0.45, size=H))
    a_base = np.exp(rng.normal(0.0, 0.45, size=W))
    # Inject a handful of loud high-norm hub rows and columns (mimicking LLM/ViT projections)
    hot_rows = rng.choice(H, size=6, replace=False)
    hot_cols = rng.choice(W, size=6, replace=False)
    g_base[hot_rows] *= rng.uniform(5.0, 9.5, size=len(hot_rows))
    a_base[hot_cols] *= rng.uniform(5.0, 9.5, size=len(hot_cols))

    S = np.zeros((H, W), dtype=np.float64)
    for _ in range(16):
        g = g_base * np.abs(rng.normal(1.0, 0.32, size=H))
        a = a_base * np.abs(rng.normal(1.0, 0.32, size=W))
        S += np.outer(g**2, a**2)
    return S


def _trace_parent_backbone(parent_idx: np.ndarray, br_r: int, br_c: int, cols: int) -> np.ndarray:
    """Trace parent pointers from breakthrough site (br_r, br_c) back to row 0."""
    bb = np.zeros(parent_idx.shape, dtype=bool)
    if br_r < 0 or br_c < 0:
        return bb
    r, c = br_r, br_c
    seen = 0
    limit = parent_idx.size
    while r >= 0 and c >= 0 and seen < limit:
        bb[r, c] = True
        p = int(parent_idx[r, c])
        if p < 0:
            break
        r, c = p // cols, p % cols
        seen += 1
    return bb


def _bfs_shortest_backbone(occupied: np.ndarray) -> np.ndarray:
    """Find shortest 4-connected path from row 0 to row H-1 within occupied sites."""
    H, W = occupied.shape
    prev_r = np.full((H, W), -1, dtype=np.int32)
    prev_c = np.full((H, W), -1, dtype=np.int32)
    visited = np.zeros((H, W), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for c in range(W):
        if occupied[0, c]:
            visited[0, c] = True
            q.append((0, c))
    target = None
    while q:
        r, c = q.popleft()
        if r == H - 1:
            target = (r, c)
            break
        for dr, dc in ((1, 0), (0, -1), (0, 1), (-1, 0)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and occupied[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                prev_r[nr, nc] = r
                prev_c[nr, nc] = c
                q.append((nr, nc))
    bb = np.zeros((H, W), dtype=bool)
    if target is None:
        return bb
    r, c = target
    while r >= 0 and c >= 0:
        bb[r, c] = True
        pr, pc = int(prev_r[r, c]), int(prev_c[r, c])
        r, c = pr, pc
    return bb


def _chronological_fill_from_backbone(
    backbone: np.ndarray,
    occupied: np.ndarray,
    inv_time: np.ndarray,
    target_k: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Expand 4-connectedly from locked backbone by ascending invasion time until target_k."""
    import heapq

    H, W = occupied.shape
    kept = backbone.copy()
    added: list[tuple[int, int]] = []
    if int(np.count_nonzero(kept)) >= target_k:
        return kept, added

    queued = kept.copy()
    heap: list[tuple[int, int, int]] = []
    for r, c in np.argwhere(kept):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = int(r + dr), int(c + dc)
            if 0 <= nr < H and 0 <= nc < W and occupied[nr, nc] and not queued[nr, nc]:
                queued[nr, nc] = True
                t_val = int(inv_time[nr, nc]) if inv_time[nr, nc] >= 0 else 999999
                heapq.heappush(heap, (t_val, nr, nc))

    count = int(np.count_nonzero(kept))
    while heap and count < target_k:
        _, r, c = heapq.heappop(heap)
        kept[r, c] = True
        added.append((r, c))
        count += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and occupied[nr, nc] and not queued[nr, nc]:
                queued[nr, nc] = True
                t_val = int(inv_time[nr, nc]) if inv_time[nr, nc] >= 0 else 999999
                heapq.heappush(heap, (t_val, nr, nc))
    return kept, added


def _paint_prior_canvas(H: int, W: int, r_prior: np.ndarray) -> np.ndarray:
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.06
    rgb[:, :, 1] = 0.09
    rgb[:, :, 2] = 0.16
    rock_strength = np.clip((r_prior - 0.62) / 0.38, 0.0, 1.0) ** 1.4
    rgb[:, :, 0] += 0.78 * rock_strength
    rgb[:, :, 1] += 0.46 * rock_strength
    rgb[:, :, 2] += 0.03 * rock_strength
    return np.clip(rgb, 0.0, 1.0)


def render_anim1_matrix_comparison(out_dir: Path) -> Path:
    """Anim 1: Side-by-side matrix animation of LoRA vs RoSA/FISH vs Porous Fractal-IP."""
    H, W = 48, 48
    r = 4
    K = r * (H + W)  # Exact integer budget K = 384 out of 2,304 weights
    r_prior, r_task = _make_prior_and_task_landscapes(H, W, seed=11)
    rocks_mask = r_prior >= 0.80

    # 1. LoRA: rank-r outer product sum_{k=1}^r b_k a_k^T
    rng = np.random.default_rng(42)
    B_mat = rng.normal(0.0, 1.0, size=(H, r))
    A_mat = rng.normal(0.0, 1.0, size=(r, W))
    t_h = np.linspace(0, 2 * np.pi, H)
    t_w = np.linspace(0, 2 * np.pi, W)
    for k in range(r):
        B_mat[:, k] = 0.7 * np.sin((k + 1) * t_h + 0.4 * k) + 0.35 * B_mat[:, k]
        A_mat[k, :] = 0.7 * np.cos((k + 1) * t_w - 0.3 * k) + 0.35 * A_mat[k, :]

    # 2. RoSA / Greedy Top-K: rank-1 dense + greedy top-(K - (H+W)) task Fisher coordinates
    k_sparse_rosa = K - (H + W)
    flat_order_rosa = np.argsort(r_task.ravel())[::-1][:k_sparse_rosa]
    rosa_coords = [(int(idx // W), int(idx % W)) for idx in flat_order_rosa]

    # 3. Fractal-PEFT (Depin-CFisher-IP): exact beta = 2.0 + second CDF rank-normalization
    raw_perm = r_task * (np.maximum(1.0 - r_prior, 1e-6) ** 2.0)
    permeability = rank_normalize_landscape(raw_perm, seed=13)
    mask_ip, _ = generate_exact_k_ip_mask(
        permeability,
        target_k=K,
        inertia_force=4.2,
        field_bias=DEFAULT_FIELD_BIAS,
        degree_repulsion=1.8,
    )
    _, inv_time, _, _, _, _, _ = _run_inertial_ip_core(
        np.ascontiguousarray(permeability),
        4.2,
        DEFAULT_FIELD_BIAS,
        BC_CLOSED,
        H * W,
        False,
        1.8,
        K,
    )
    active_rc = np.argwhere(mask_ip)
    times = np.array(
        [inv_time[rc[0], rc[1]] if inv_time[rc[0], rc[1]] > 0 else 999999 for rc in active_rc]
    )
    ip_ordered = active_rc[np.argsort(times)]
    backbone = extract_shortest_active_backbone(mask_ip)

    n_growth = 22
    frames: list[Image.Image] = []
    durations: list[int] = []

    for step_idx in range(n_growth + 2):
        frac = min(1.0, (step_idx + 1) / float(n_growth))
        final_view = step_idx >= n_growth
        fig = plt.figure(figsize=(13.6, 5.6), dpi=108, facecolor=BG_DARK)
        fig.suptitle(
            "Same Parameter Budget K Modifying a Frozen Matrix W₀  (Amber = Prior Knowledge Hubs Rᵢⱼ)",
            color=TEXT_MAIN,
            fontsize=13.0,
            fontweight="bold",
            y=0.96,
        )
        gs = fig.add_gridspec(1, 3, left=0.04, right=0.98, top=0.82, bottom=0.18, wspace=0.18)

        # Panel 1: LoRA outer-product accumulation
        ax1 = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
        rgb1 = _paint_prior_canvas(H, W, r_prior)
        active_ranks = frac * r
        dw_lora = np.zeros((H, W), dtype=np.float64)
        for k in range(r):
            w_k = np.clip(active_ranks - k, 0.0, 1.0)
            if w_k > 0:
                dw_lora += w_k * np.outer(B_mat[:, k], A_mat[k, :])
        mag = np.clip(np.abs(dw_lora) / 1.45, 0.0, 1.0) * (0.35 + 0.65 * frac)
        rgb1[:, :, 0] = np.clip(rgb1[:, :, 0] * (1 - 0.65 * mag) + 0.98 * mag, 0, 1)
        rgb1[:, :, 1] = np.clip(rgb1[:, :, 1] * (1 - 0.65 * mag) + 0.32 * mag, 0, 1)
        rgb1[:, :, 2] = np.clip(rgb1[:, :, 2] * (1 - 0.65 * mag) + 0.48 * mag, 0, 1)

        pad_g, strip_r = 3, 5
        comp = np.full(
            (strip_r + pad_g + H, strip_r + pad_g + W, 3), [0.043, 0.067, 0.125], dtype=np.float32
        )
        comp[strip_r + pad_g :, strip_r + pad_g :] = rgb1
        n_r_done = int(np.ceil(active_ranks - 1e-6))
        for k in range(r):
            lit = k < n_r_done
            b_val = np.clip(np.abs(B_mat[:, k]) / 1.2, 0.15, 1.0)
            a_val = np.clip(np.abs(A_mat[k, :]) / 1.2, 0.15, 1.0)
            col_c = np.array([1.0, 0.38, 0.52]) if lit else np.array([0.22, 0.27, 0.36])
            comp[strip_r + pad_g :, k] = b_val[:, None] * col_c[None, :]
            comp[k, strip_r + pad_g :] = a_val[:, None] * col_c[None, :]

        ax1.imshow(comp, interpolation="nearest")
        ax1.text(
            1.5,
            strip_r + pad_g + H * 0.5,
            "B",
            color=GOLD_BACKBONE,
            fontsize=9.2,
            fontweight="bold",
            ha="center",
            va="center",
        )
        ax1.text(
            strip_r + pad_g + W * 0.5,
            1.6,
            "A",
            color=GOLD_BACKBONE,
            fontsize=9.2,
            fontweight="bold",
            ha="center",
            va="center",
        )
        ax1.text(
            strip_r + pad_g + W - 2,
            strip_r + pad_g + 3.8,
            "W₀ + B·A",
            color=TEXT_MAIN,
            fontsize=8.3,
            fontweight="bold",
            ha="right",
        )
        ax1.set_title(
            f"1. LoRA  (ΔW = B·A,  B∈ℝᴴˣʳ, A∈ℝʳˣᵂ)\nDense Outer-Product Smear  [{n_r_done}/{r} ranks]",
            color=CORAL_LORA,
            fontsize=10.3,
            fontweight="bold",
            pad=9,
        )
        rock_hit_lora = 100.0 if frac > 0.05 else 0.0
        ax1.set_xlabel(
            f"Dense global drift across all channels  |  erank ≤ {r}\nPrior hubs touched: {rock_hit_lora:.0f}% (100% entries shifted)",
            color=TEXT_SUB,
            fontsize=8.9,
            labelpad=8,
        )

        # Panel 2: RoSA / Greedy Fisher Top-K
        ax2 = fig.add_subplot(gs[0, 1], facecolor=PANEL_BG)
        rgb2 = _paint_prior_canvas(H, W, r_prior)
        if frac > 0.05:
            dw_r1 = 0.22 * min(1.0, frac * 2.0) * (np.abs(np.outer(B_mat[:, 0], A_mat[0, :])) / 1.3)
            rgb2[:, :, 0] = np.clip(rgb2[:, :, 0] + 0.35 * dw_r1, 0, 1)
            rgb2[:, :, 2] = np.clip(rgb2[:, :, 2] + 0.25 * dw_r1, 0, 1)

        n_rosa_now = int(round(frac * len(rosa_coords)))
        cur_rosa = np.zeros((H, W), dtype=bool)
        for rr, cc in rosa_coords[:n_rosa_now]:
            cur_rosa[rr, cc] = True
            rgb2[rr, cc] = [1.0, 0.15, 0.28] if rocks_mask[rr, cc] else [0.95, 0.42, 0.65]
        ax2.imshow(rgb2, interpolation="nearest")
        overlap_rosa = (
            100.0 * np.count_nonzero(cur_rosa & rocks_mask) / max(1, np.count_nonzero(cur_rosa))
        )
        ax2.set_title(
            f"2. RoSA / Greedy Fisher Top-K\nDisconnected Islands on Hubs  [{n_rosa_now}/{k_sparse_rosa}]",
            color=RED_ROSA,
            fontsize=10.3,
            fontweight="bold",
            pad=9,
        )
        ax2.set_xlabel(
            f"Sparse spanning: 0% (severed islands)\nPrior hub collisions: {overlap_rosa:.0f}% (accelerates forgetting)",
            color=TEXT_SUB,
            fontsize=8.9,
            labelpad=8,
        )

        # Panel 3: Porous Fractal-IP
        ax3 = fig.add_subplot(gs[0, 2], facecolor=PANEL_BG)
        rgb3 = _paint_prior_canvas(H, W, r_prior)
        n_ip_now = int(round(frac * K))
        cur_ip = np.zeros((H, W), dtype=bool)
        for idx_pt in range(n_ip_now):
            rr, cc = int(ip_ordered[idx_pt, 0]), int(ip_ordered[idx_pt, 1])
            cur_ip[rr, cc] = True
            rgb3[rr, cc] = [0.13, 0.83, 0.94]

        if not final_view and n_ip_now > 0:
            for idx_pt in range(max(0, n_ip_now - 10), n_ip_now):
                rr, cc = int(ip_ordered[idx_pt, 0]), int(ip_ordered[idx_pt, 1])
                rgb3[rr, cc] = [1.0, 0.96, 0.45]
        else:
            for rr, cc in np.argwhere(backbone):
                rgb3[rr, cc] = [0.99, 0.90, 0.25]

        ax3.imshow(rgb3, interpolation="nearest")
        overlap_ip = (
            100.0 * np.count_nonzero(cur_ip & rocks_mask) / max(1, np.count_nonzero(cur_ip))
        )
        spanned_now = bool(np.any(cur_ip[0, :]) and np.any(cur_ip[-1, :]) and final_view)
        span_txt = (
            "100% SPANNED (gold backbone locked)"
            if spanned_now
            else "Invading open pores around hubs..."
        )
        ax3.set_title(
            f"3. Fractal-PEFT  (Depin-CFisher-IP)\nC = q_task·(1−R)^β  (β = 2.0)  [{n_ip_now}/{K}]",
            color=CYAN_IP,
            fontsize=10.3,
            fontweight="bold",
            pad=9,
        )
        ax3.set_xlabel(
            f"{span_txt}\nPrior hub collisions: {overlap_ip:.1f}%  |  99.7% W₀ untouched (7B)",
            color=GREEN_NEW if spanned_now else TEXT_SUB,
            fontsize=8.9,
            labelpad=8,
        )

        for ax in (ax1, ax2, ax3):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.3)

        fig.text(
            0.5,
            0.032,
            "Exact Integer Budget Parity:  trainable_floats(LoRA) = trainable_floats(RoSA) = trainable_floats(Fractal-PEFT) = K = r·(d_out + d_in)",
            ha="center",
            color="#e2e8f0",
            fontsize=9.3,
            fontweight="bold",
        )
        frames.append(_fig_to_pil(fig))
        durations.append(135 if not final_view else (450 if step_idx == n_growth else 1800))
        plt.close(fig)

    out_path = out_dir / "anim1_lora_vs_rosa_vs_fractal_matrix.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def render_anim2_invasion_physics(out_dir: Path) -> Path:
    """Anim 2: Step-by-step inertial IP (Eqs. 1-2) + backbone-locked perimeter depinning."""
    H, W = 56, 56
    K = 8 * H  # 448 active sites
    rng = np.random.default_rng(1999)
    weights = rng.random((H, W))

    regimes = [
        (1.0, "f = 1.0  (Zero-Inertia Sponge)", "EuroSAT: f*=2.2"),
        (4.2, "f = 4.2  (Branched Dendritic)", "7B LLM & DTD"),
        (18.0, "f = 18.0  (Multi-Filament)", "Symbolic & Walker r=8"),
    ]
    traces: list[tuple[float, str, str, np.ndarray, np.ndarray, float]] = []
    for f_val, title, domain in regimes:
        mask, _ = generate_exact_k_ip_mask(
            weights,
            target_k=K,
            inertia_force=f_val,
            field_bias=DEFAULT_FIELD_BIAS,
            degree_repulsion=1.2,
        )
        _, inv_t, _, _, _, _, _ = _run_inertial_ip_core(
            np.ascontiguousarray(weights),
            f_val,
            DEFAULT_FIELD_BIAS,
            BC_CLOSED,
            H * W,
            False,
            1.2,
            K,
        )
        pts = np.argwhere(mask)
        t_vals = np.array([inv_t[p[0], p[1]] if inv_t[p[0], p[1]] > 0 else 999999 for p in pts])
        ordered = pts[np.argsort(t_vals)]
        bb = extract_shortest_active_backbone(mask)
        df_val = float(box_count_df_numba(mask))
        traces.append((f_val, title, domain, ordered, bb, df_val))

    _, _, _, ord_mid, bb_mid, _ = traces[1]
    full_mask_mid = np.zeros((H, W), dtype=bool)
    full_mask_mid[ord_mid[:, 0], ord_mid[:, 1]] = True
    non_bb_pts = np.argwhere(full_mask_mid & (~bb_mid))
    n_depin = int(round(0.15 * K))
    non_bb_w = np.array([weights[p[0], p[1]] for p in non_bb_pts])
    depinned_pts = non_bb_pts[np.argsort(non_bb_w)[:n_depin]]
    depin_mask = np.zeros((H, W), dtype=bool)
    depin_mask[depinned_pts[:, 0], depinned_pts[:, 1]] = True
    surviving = full_mask_mid & (~depin_mask)

    perim = np.zeros((H, W), dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.zeros_like(surviving)
        r_src = slice(max(0, -dr), min(H, H - dr))
        c_src = slice(max(0, -dc), min(W, W - dc))
        r_dst = slice(max(0, dr), min(H, H + dr))
        c_dst = slice(max(0, dc), min(W, W + dc))
        shifted[r_dst, c_dst] = surviving[r_src, c_src]
        perim |= shifted
    perim &= (~surviving) & (~depin_mask)
    cand_pts = np.argwhere(perim)
    cand_w = np.array([weights[p[0], p[1]] for p in cand_pts])
    reinvaded_pts = cand_pts[np.argsort(cand_w)[::-1][:n_depin]]

    n_inv_frames = 18
    n_depin_frames = 8
    frames: list[Image.Image] = []
    durations: list[int] = []

    for f_idx in range(n_inv_frames + n_depin_frames):
        fig = plt.figure(figsize=(13.8, 5.8), dpi=108, facecolor=BG_DARK)
        fig.suptitle(
            "Inertial Invasion-Percolation Surrogate (Eqs. 1–2) & Backbone-Locked Perimeter Depinning",
            color=TEXT_MAIN,
            fontsize=12.8,
            fontweight="bold",
            y=0.96,
        )
        gs = fig.add_gridspec(1, 4, left=0.032, right=0.985, top=0.81, bottom=0.195, wspace=0.15)
        inv_frac = min(1.0, (f_idx + 1) / float(n_inv_frames))
        n_cur = int(round(inv_frac * K))

        for p_i, (f_val, title, domain, ordered, bb, df_val) in enumerate(traces):
            ax = fig.add_subplot(gs[0, p_i], facecolor=PANEL_BG)
            rgb = np.zeros((H, W, 3), dtype=np.float32)
            bg_w = 0.06 + 0.14 * weights
            rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2] = bg_w * 0.65, bg_w * 0.85, bg_w * 1.25
            for k_pt in range(n_cur):
                rr, cc = int(ordered[k_pt, 0]), int(ordered[k_pt, 1])
                rgb[rr, cc] = [0.13, 0.83, 0.94]
            if f_idx < n_inv_frames and n_cur > 0:
                for k_pt in range(max(0, n_cur - 7), n_cur):
                    rr, cc = int(ordered[k_pt, 0]), int(ordered[k_pt, 1])
                    rgb[rr, cc] = [1.0, 0.95, 0.40]
            else:
                for rr, cc in np.argwhere(bb):
                    rgb[rr, cc] = [0.99, 0.88, 0.22]
            ax.imshow(rgb, interpolation="nearest")
            ax.set_title(
                f"{title}\nD_f^mask ≈ {df_val:.2f}  |  {domain}",
                color=CYAN_IP,
                fontsize=8.9,
                fontweight="bold",
                pad=9,
            )
            ax.set_xlabel(
                f"Active sites: {n_cur}/{K}\nTip inertia multiplier ×{f_val:g}",
                color=TEXT_SUB,
                fontsize=8.6,
                labelpad=7,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.2)

        ax4 = fig.add_subplot(gs[0, 3], facecolor=PANEL_BG)
        rgb4 = np.full((H, W, 3), [0.05, 0.08, 0.14], dtype=np.float32)
        if f_idx < n_inv_frames:
            for k_pt in range(n_cur):
                rr, cc = int(ord_mid[k_pt, 0]), int(ord_mid[k_pt, 1])
                rgb4[rr, cc] = [0.13, 0.83, 0.94]
            phase_status = f"Initial Invasion ({n_cur}/{K})\nGrowing exact-K spanning cluster"
            status_col = TEXT_SUB
        else:
            dep_step = f_idx - n_inv_frames
            for rr, cc in np.argwhere(surviving):
                rgb4[rr, cc] = [0.12, 0.68, 0.82]
            for rr, cc in np.argwhere(bb_mid):
                rgb4[rr, cc] = [0.99, 0.88, 0.20]
            if dep_step < 3:
                for rr, cc in depinned_pts:
                    rgb4[rr, cc] = [0.96, 0.24, 0.32]
                phase_status = f"Lock Gold Backbone\nPrune 15% weakest ({n_depin} red)"
                status_col = RED_ROSA
            else:
                re_frac = min(1.0, (dep_step - 2) / 4.0)
                n_re = int(round(re_frac * len(reinvaded_pts)))
                for rr, cc in depinned_pts:
                    rgb4[rr, cc] = [0.26, 0.11, 0.16]
                for rr, cc in reinvaded_pts[:n_re]:
                    rgb4[rr, cc] = [0.25, 0.95, 0.52]
                phase_status = (
                    f"Regrow Perimeter (+{n_re}/{n_depin} green)\nExact K={K} & AdamW moments kept"
                )
                status_col = GREEN_NEW

        ax4.imshow(rgb4, interpolation="nearest")
        ax4.set_title(
            "Perimeter Depinning (ρ = 15%)\nGold = Locked  |  Green = Regrown",
            color=GOLD_BACKBONE,
            fontsize=9.4,
            fontweight="bold",
            pad=9,
        )
        ax4.set_xlabel(phase_status, color=status_col, fontsize=8.6, labelpad=7)
        ax4.set_xticks([])
        ax4.set_yticks([])
        for sp in ax4.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(1.4)

        fig.text(
            0.5,
            0.032,
            "Effective Priority:  p_eff(i′, j′) = [1 + (f − 1)·ω(Δi; E)] · p_ij / [1 + γ·(d_i/d̄_i + d_j/d̄_j)]   (E = 0.72: ω(+1)=1, ω(0)=0.604, ω(−1)=0.028;  γ = 1.8)",
            ha="center",
            color="#e2e8f0",
            fontsize=8.9,
            fontweight="bold",
        )
        frames.append(_fig_to_pil(fig))
        durations.append(
            135
            if f_idx < n_inv_frames
            else (270 if f_idx < n_inv_frames + n_depin_frames - 1 else 1850)
        )
        plt.close(fig)

    out_path = out_dir / "anim2_invasion_percolation_physics.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def render_anim3_continual_porous_merging(out_dir: Path) -> Path:
    """Anim 3: 4-Stage Zero-Replay Continual Merging via real PorousObstacleRegistry (Global, Eq. 3)."""
    H, W = 52, 52
    K_stage = 210
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:H, 0:W]

    prior_raw = np.zeros((H, W), dtype=np.float64)
    for cy, cx, sy, sx in (
        (14, 15, 5, 5),
        (26, 28, 6, 5),
        (39, 17, 5, 5),
        (17, 40, 4.5, 4.5),
        (40, 39, 5, 4.5),
    ):
        prior_raw += np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
    prior_raw += 0.12 * rng.random((H, W))

    registry = PorousObstacleRegistry()
    registry.initialize_from_prior({"W": prior_raw}, seed=0)

    stage_specs = [
        (
            "Stage 1: T1_SQL",
            "Schema-Grounded SQL",
            STAGE_COLORS_8[0][1],
            STAGE_COLORS_8[0][0],
            "100.0%",
        ),
        (
            "Stage 2: T2_Clinical",
            "Clinical SOAP JSON",
            STAGE_COLORS_8[1][1],
            STAGE_COLORS_8[1][0],
            "23.8%",
        ),
        (
            "Stage 3: T3_Tool_API",
            "Enterprise Tool-Call",
            STAGE_COLORS_8[2][1],
            STAGE_COLORS_8[2][0],
            "100.0%",
        ),
        (
            "Stage 4: T4_Titan23",
            "2-Step CoT Reasoning",
            STAGE_COLORS_8[3][1],
            STAGE_COLORS_8[3][0],
            "69.2%",
        ),
    ]

    stage_ordered_pts: list[np.ndarray] = []
    stage_masks: list[np.ndarray] = []
    for s_idx, (s_name, _, _, _, _) in enumerate(stage_specs):
        angle = 0.65 * s_idx + 0.3
        wave = 0.5 + 0.5 * np.sin(0.18 * (xx * np.cos(angle) + yy * np.sin(angle)) + 1.3 * s_idx)
        task_f = 0.55 * wave + 0.45 * rng.random((H, W)) + 0.35 * prior_raw
        raw_perm = registry.compute_stage_permeability(
            {"W": task_f}, obstacle_exponent=2.0, seed=s_idx + 10
        )["W"]
        perm = rank_normalize_landscape(raw_perm, seed=s_idx + 100)
        mask_s, _ = generate_exact_k_ip_mask(
            perm,
            target_k=K_stage,
            inertia_force=4.2,
            field_bias=DEFAULT_FIELD_BIAS,
            degree_repulsion=1.8,
        )
        _, inv_t, _, _, _, _, _ = _run_inertial_ip_core(
            np.ascontiguousarray(perm),
            4.2,
            DEFAULT_FIELD_BIAS,
            BC_CLOSED,
            H * W,
            False,
            1.8,
            K_stage,
        )
        pts = np.argwhere(mask_s)
        t_v = np.array([inv_t[p[0], p[1]] if inv_t[p[0], p[1]] > 0 else 999999 for p in pts])
        stage_ordered_pts.append(pts[np.argsort(t_v)])
        stage_masks.append(mask_s)
        registry.solidify_stage(
            {"W": task_f},
            solidification_rate=0.90,
            solidification_mode="global",
            stage_name=s_name,
            seed=s_idx + 10,
        )

    frames: list[Image.Image] = []
    durations: list[int] = []
    # 2 intro frames + 4 stages * 6 steps + 2 outro frames = 28 frames
    total_frames = 2 + 4 * 6 + 2
    prior_norm = rank_normalize_landscape(prior_raw)

    for f_i in range(total_frames):
        fig = plt.figure(figsize=(13.5, 5.55), dpi=108, facecolor=BG_DARK)
        fig.suptitle(
            "Zero-Replay 4-Stage Continual Merging:  W ← W + ΔW⁽ᵗ⁾  via PorousObstacleRegistry (Global, Eq. 3)",
            color=TEXT_MAIN,
            fontsize=12.6,
            fontweight="bold",
            y=0.96,
        )
        gs = fig.add_gridspec(
            1,
            2,
            width_ratios=[1.12, 1.38],
            left=0.04,
            right=0.97,
            top=0.83,
            bottom=0.14,
            wspace=0.16,
        )

        ax_m = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
        rgb = _paint_prior_canvas(H, W, prior_norm)

        if f_i < 2:
            active_stage, sub_frac = -1, 1.0
            header_txt = "Stage 0: 32-Sequence Anchor Pack → Base Rocks R⁽⁰⁾ (Amber)"
            header_col = AMBER_ROCK
        elif f_i < 2 + 24:
            rel = f_i - 2
            active_stage, sub_step = rel // 6, rel % 6
            sub_frac = min(1.0, (sub_step + 1) / 4.5)
            s_label, s_desc, _, s_hex, _ = stage_specs[active_stage]
            act = "Solidify R⁽ᵗ⁾ & Merge W ← W + ΔW" if sub_step >= 4 else "Invading Open Pores..."
            header_txt = f"{s_label} ({s_desc}) — {act}"
            header_col = s_hex
        else:
            active_stage, sub_frac = 4, 1.0
            header_txt = "Single Merged Checkpoint (Zero Multi-Adapter Overhead)"
            header_col = GREEN_NEW

        for s_j in range(4):
            _, _, col_tup, _, _ = stage_specs[s_j]
            pts_j = stage_ordered_pts[s_j]
            if s_j < active_stage:
                for rr, cc in pts_j:
                    rgb[rr, cc] = [0.78 * col_tup[0], 0.78 * col_tup[1], 0.78 * col_tup[2]]
            elif s_j == active_stage:
                n_now = int(round(sub_frac * len(pts_j)))
                for rr, cc in pts_j[:n_now]:
                    rgb[rr, cc] = list(col_tup)
                if sub_frac < 1.0 and n_now > 0:
                    for rr, cc in pts_j[max(0, n_now - 8) : n_now]:
                        rgb[rr, cc] = [1.0, 0.98, 0.65]

        ax_m.imshow(rgb, interpolation="nearest")
        ax_m.set_title(header_txt, color=header_col, fontsize=10.1, fontweight="bold", pad=10)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.3)

        ax_t = fig.add_subplot(gs[0, 1], facecolor=PANEL_BG)
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")

        ax_t.text(
            0.3,
            9.28,
            "Global Solidification Equations (Eq. 3):",
            color=TEXT_MAIN,
            fontsize=10.5,
            fontweight="bold",
        )
        ax_t.text(
            0.35,
            8.42,
            "1. C⁽ᵗ⁾ᵢⱼ = q⁽ᵗ⁾_task,ᵢⱼ · max(1 − R⁽ᵗ⁻¹⁾ᵢⱼ, 10⁻⁶)²",
            color=CYAN_IP,
            fontsize=9.1,
            family="monospace",
        )
        ax_t.text(
            0.35,
            7.72,
            "2. W⁽ᵗ⁾ ← W⁽ᵗ⁻¹⁾ + ΔW⁽ᵗ⁾  (0 extra inference params)",
            color="#e2e8f0",
            fontsize=9.1,
            family="monospace",
        )
        ax_t.text(
            0.35,
            7.02,
            "3. R⁽ᵗ⁾ᵢⱼ = min(1−10⁻⁶, max(R⁽ᵗ⁻¹⁾ᵢⱼ, 0.90·q⁽ᵗ⁾_task,ᵢⱼ))",
            color=AMBER_ROCK,
            fontsize=9.0,
            family="monospace",
        )

        y_cards = [5.68, 4.48, 3.28, 2.08]
        for s_j, (s_label, s_desc, _, s_hex, ret_7b) in enumerate(stage_specs):
            yc = y_cards[s_j]
            done = (active_stage > s_j) or (active_stage == s_j and sub_frac >= 1.0)
            active_now = active_stage == s_j and sub_frac < 1.0
            edge_c = s_hex if (done or active_now) else "#334155"
            face_c = "#172554" if active_now else ("#0f172a" if done else "#0b1120")
            rect = patches.FancyBboxPatch(
                (0.3, yc - 0.42),
                9.4,
                0.92,
                boxstyle="round,pad=0.08,rounding_size=0.15",
                linewidth=1.5 if (done or active_now) else 0.9,
                edgecolor=edge_c,
                facecolor=face_c,
            )
            ax_t.add_patch(rect)
            badge = (
                f"MERGED & SHIELDED (7B T4 acc: {ret_7b})"
                if done
                else ("INVADING OPEN PORES..." if active_now else "PENDING")
            )
            b_col = s_hex if (done or active_now) else "#64748b"
            ax_t.text(
                0.52,
                yc + 0.17,
                f"{s_label} — {s_desc}",
                color=TEXT_MAIN if (done or active_now) else "#64748b",
                fontsize=9.0,
                fontweight="bold",
                va="center",
            )
            ax_t.text(
                0.52,
                yc - 0.18,
                badge,
                color=b_col,
                fontsize=8.2,
                fontweight="bold",
                family="monospace",
                va="center",
            )

        ax_t.text(
            0.3,
            0.94,
            "Qwen/Qwen2.5-7B After 4 Zero-Replay Merges (K = 20.19M/stage, 3 seeds):",
            color=GOLD_BACKBONE,
            fontsize=9.4,
            fontweight="bold",
        )
        ax_t.text(
            0.3,
            0.24,
            "• Ours (BSR-8): 73.23% Acc | BWT −0.14pp | MMLU 65.50% (0.00 loss) | GSM8K 78.0% | PPL 10.60\n"
            "• LoRA (r=8):   69.27% Acc | BWT −1.94pp | MMLU 64.50%             | GSM8K 77.7% | PPL 11.08\n"
            "• RoSA (8×8):   62.08% Acc | BWT −12.6pp | MMLU 63.17%             | GSM8K 77.7% | PPL 16.57",
            color="#cbd5e1",
            fontsize=8.3,
            family="monospace",
            va="center",
        )

        frames.append(_fig_to_pil(fig))
        durations.append(260 if f_i < total_frames - 1 else 1900)
        plt.close(fig)

    out_path = out_dir / "anim3_continual_porous_merging.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def render_anim4_bsr8_and_qfractal(out_dir: Path) -> Path:
    """Anim 4: B < B_crit (16x16 sub-critical vs 8x8 super-critical BSR-8) + 4-bit NF4 Deadzone Depinning."""
    g16_h, g16_w, k16 = 8, 28, 16  # eta = 16 / 28 = 0.571
    g8_h, g8_w, k8 = 16, 56, 64  # exact same float budget, eta = 64 / 56 = 1.143

    rng = np.random.default_rng(123)
    w16 = rng.random((g16_h, g16_w))
    w8 = rng.random((g8_h, g8_w))

    _, inv16, _, _, _, _, _ = _run_inertial_ip_core(
        np.ascontiguousarray(w16.T), 3.2, DEFAULT_FIELD_BIAS, BC_CLOSED, k16, False, 1.0, k16
    )
    pts16 = np.argwhere(inv16.T > 0)
    ord16 = pts16[np.argsort([inv16.T[p[0], p[1]] for p in pts16])]

    m8_T, _ = generate_exact_k_ip_mask(
        w8.T,
        target_k=k8,
        inertia_force=18.0,
        field_bias=2.6,
        auto_orient=False,
        degree_repulsion=0.6,
    )
    _, inv8, _, _, _, _, _ = _run_inertial_ip_core(
        np.ascontiguousarray(w8.T), 18.0, 2.6, BC_CLOSED, g8_h * g8_w, False, 0.6, k8
    )
    pts8 = np.argwhere(m8_T.T)
    ord8 = pts8[np.argsort([inv8.T[p[0], p[1]] if inv8.T[p[0], p[1]] > 0 else 99999 for p in pts8])]

    cb = np.array(NF4_CODEBOOK[5:11], dtype=np.float64)
    mids = 0.5 * (cb[:-1] + cb[1:])
    lora_deltas = np.array([0.018, -0.024, 0.031, -0.015, 0.027, -0.029, 0.021])
    qfrac_deltas = np.array([0.0, 0.155, 0.0, -0.172, 0.0, 0.235, 0.0])

    n_frames = 22
    frames: list[Image.Image] = []
    durations: list[int] = []

    for f_i in range(n_frames):
        frac = min(1.0, (f_i + 1) / 15.0)
        snap_phase = f_i >= 16

        fig = plt.figure(figsize=(13.6, 5.75), dpi=108, facecolor=BG_DARK)
        fig.suptitle(
            "Hardware & Quantization Physics:  Super-Critical BSR-8 Sizing (B < B_crit)  &  In-Place 4-Bit NF4 Depinning",
            color=TEXT_MAIN,
            fontsize=12.6,
            fontweight="bold",
            y=0.96,
        )
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.15, 1.15],
            left=0.045,
            right=0.975,
            top=0.825,
            bottom=0.18,
            wspace=0.20,
            hspace=0.42,
        )

        ax_tl = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
        rgb16 = np.full((g16_h, g16_w, 3), [0.08, 0.11, 0.18], dtype=np.float32)
        cut_col = int(round(0.571 * g16_w))
        rgb16[:, cut_col:, 0] = 0.22
        n16 = int(round(frac * len(ord16)))
        for rr, cc in ord16[:n16]:
            rgb16[rr, cc] = [0.96, 0.35, 0.45]
        ax_tl.imshow(rgb16, interpolation="nearest", aspect="auto")
        ax_tl.axvline(cut_col - 0.5, color=RED_ROSA, linestyle="--", linewidth=1.6)
        ax_tl.set_title(
            "Sub-Critical 16×16 on 7B GQA (512×3584, r=8):  η = 0.57 < 1",
            color=RED_ROSA,
            fontsize=9.8,
            fontweight="bold",
            pad=7,
        )
        ax_tl.set_xlabel(
            f"Budget exhausted at {n16}/{k16} tiles → 43% long-axis channels unreachable (GSM8K: 63.3%)",
            color=TEXT_SUB,
            fontsize=8.4,
        )
        ax_tl.set_xticks([])
        ax_tl.set_yticks([])

        ax_bl = fig.add_subplot(gs[1, 0], facecolor=PANEL_BG)
        rgb8 = np.full((g8_h, g8_w, 3), [0.08, 0.11, 0.18], dtype=np.float32)
        n8 = int(round(frac * len(ord8)))
        for rr, cc in ord8[:n8]:
            rgb8[rr, cc] = [0.13, 0.85, 0.95]
        ax_bl.imshow(rgb8, interpolation="nearest", aspect="auto")
        spanned8 = frac >= 0.95
        ax_bl.set_title(
            "Super-Critical 8×8 BSR-8 (Same K, B=8 < B_crit=9.14):  η = 1.14 > 1",
            color=CYAN_IP,
            fontsize=9.8,
            fontweight="bold",
            pad=7,
        )
        ax_bl.set_xlabel(
            "100% long-axis spanning (GSM8K: 78.0%) | 2 tiles/16×16 MMA (19%–26% faster single layer)"
            if spanned8
            else f"Invading 4× finer 8×8 tiles ({n8}/{k8}) across rectangular width...",
            color=GREEN_NEW if spanned8 else TEXT_SUB,
            fontsize=8.3,
        )
        ax_bl.set_xticks([])
        ax_bl.set_yticks([])

        ax_r = fig.add_subplot(gs[:, 1], facecolor=PANEL_BG)
        ax_r.set_xlim(-0.5, 7.35)
        ax_r.set_ylim(-0.23, 0.29)
        for lv in cb:
            ax_r.axhline(lv, color="#334155", linewidth=1.1, zorder=1)
            ax_r.text(
                7.25,
                lv + 0.005,
                f"NF4: {lv:+.3f}",
                color="#94a3b8",
                fontsize=7.7,
                ha="right",
                family="monospace",
            )
        dz_lo, dz_hi = float(mids[1]), float(mids[2])
        ax_r.axhspan(dz_lo, dz_hi, color="#f43f5e", alpha=0.16, zorder=1)
        ax_r.axhline(dz_hi, color=RED_ROSA, linestyle="--", linewidth=1.2, zorder=2)
        ax_r.axhline(dz_lo, color=RED_ROSA, linestyle="--", linewidth=1.2, zorder=2)
        ax_r.text(
            0.05,
            dz_hi + 0.008,
            "Voronoi Midpoint +Δq/2 (must cross to flip 4-bit nibble)",
            color=RED_ROSA,
            fontsize=8.1,
            fontweight="bold",
        )

        xs = np.arange(7, dtype=np.float64)

        def _nearest_nf4(vals: np.ndarray) -> np.ndarray:
            idx = np.argmin(np.abs(vals[:, None] - cb[None, :]), axis=1)
            return cb[idx]

        cur_lora = frac * lora_deltas
        cur_qfrac = frac * qfrac_deltas
        if snap_phase:
            snap_t = min(1.0, (f_i - 15) / 4.0)
            cur_lora = (1.0 - snap_t) * lora_deltas + snap_t * _nearest_nf4(lora_deltas)
            cur_qfrac = (1.0 - snap_t) * qfrac_deltas + snap_t * _nearest_nf4(qfrac_deltas)

        ax_r.scatter(
            xs - 0.14,
            cur_lora,
            s=70,
            color=CORAL_LORA,
            zorder=4,
            label="Dense LoRA (r=8): sub-LSB updates",
        )
        for x_i, y_v in zip(xs - 0.14, cur_lora, strict=True):
            ax_r.plot([x_i, x_i], [0.0, y_v], color=CORAL_LORA, linewidth=2.1, zorder=3)

        active_q = np.abs(qfrac_deltas) > 0
        ax_r.scatter(
            xs[~active_q] + 0.14,
            np.zeros(np.count_nonzero(~active_q)),
            s=40,
            color="#475569",
            zorder=3,
        )
        ax_r.scatter(
            xs[active_q] + 0.14,
            cur_qfrac[active_q],
            s=90,
            color=CYAN_IP,
            edgecolor=GOLD_BACKBONE,
            linewidth=1.2,
            zorder=5,
            label="Sparse QFractal (same K): crosses ±Δq/2",
        )
        for x_i, y_v in zip(xs[active_q] + 0.14, cur_qfrac[active_q], strict=True):
            ax_r.plot([x_i, x_i], [0.0, y_v], color=CYAN_IP, linewidth=2.7, zorder=4)

        phase_note = (
            "RE-QUANTIZED TO 4-BIT NF4 → LoRA snaps to 0.000 (0.0% Acc)\nQFractal locks new 4-bit levels (34.5% Hybrid / 32.8% Sparse, 80.8% SQL)"
            if snap_phase
            else "Accumulating stage update ΔWᵢⱼ before in-place 4-bit re-quantization..."
        )
        ax_r.set_title(
            "In-Place 4-Bit NF4 → NF4 Merging (QFractal vs. LoRA)",
            color=GOLD_BACKBONE,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax_r.set_xlabel(
            phase_note, color=GREEN_NEW if snap_phase else TEXT_SUB, fontsize=8.4, labelpad=8
        )
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels([f"w_{i}" for i in range(7)], color=TEXT_SUB, fontsize=8.5)
        ax_r.tick_params(axis="y", colors=TEXT_SUB, labelsize=8.3)
        ax_r.legend(
            loc="upper left",
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor=TEXT_MAIN,
            fontsize=8.2,
        )
        for sp in ax_r.spines.values():
            sp.set_edgecolor("#334155")

        fig.text(
            0.5,
            0.02,
            "Critical Tile Threshold (Eq. 5):   B_crit(r) = r · (1 + min(H, W) / max(H, W))   →   Qwen2.5-7B GQA k,v (r=8): B_crit = 9.14  (BSR-8 super-critical)",
            ha="center",
            color="#e2e8f0",
            fontsize=9.1,
            fontweight="bold",
        )
        frames.append(_fig_to_pil(fig))
        durations.append(155 if not snap_phase else (260 if f_i < n_frames - 1 else 1900))
        plt.close(fig)

    out_path = out_dir / "anim4_bsr8_and_qfractal_4bit.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def render_anim5_exact_k_two_regimes(out_dir: Path) -> Path:
    """Anim 5 (Sec. 2.2): Bit-exact K=448 matching in Pruned-Backbone (low f) vs Multi-Filament (high f)."""
    H, W = 56, 56
    K = 8 * H  # 448 exact floats
    rng = np.random.default_rng(314)
    weights = rng.random((H, W))

    # Left: Low inertia f=1.0 -> breakthrough mass N_break > K -> lock backbone + chronological fill
    st_low, t_low, p_low, br_r_low, br_c_low, _, mass_low = _run_inertial_ip_core(
        np.ascontiguousarray(weights), 1.0, DEFAULT_FIELD_BIAS, BC_CLOSED, 0, True, 0.0, K
    )
    occ_low = st_low == 2
    pts_low = np.argwhere(occ_low)
    ord_low = pts_low[np.argsort([t_low[p[0], p[1]] for p in pts_low])]
    bb_parent = _trace_parent_backbone(p_low, br_r_low, br_c_low, W)
    used_bfs = False
    if int(np.count_nonzero(bb_parent)) > K:
        bb_low = _bfs_shortest_backbone(occ_low)
        used_bfs = True
    else:
        bb_low = bb_parent
    kept_low, added_low = _chronological_fill_from_backbone(bb_low, occ_low, t_low, K)
    bb_len = int(np.count_nonzero(bb_low))

    # Right: High inertia f=18.0 -> first filament breakthroughs at N_break << K -> sequential row-0 nucleation
    st_hi_bt, t_hi_bt, _, _, _, _, mass_hi_bt = _run_inertial_ip_core(
        np.ascontiguousarray(weights), 18.0, DEFAULT_FIELD_BIAS, BC_CLOSED, 0, True, 0.0, K
    )
    mask_hi, _ = generate_exact_k_ip_mask(
        weights, target_k=K, inertia_force=18.0, field_bias=DEFAULT_FIELD_BIAS, degree_repulsion=0.0
    )
    _, t_hi_full, _, _, _, _, _ = _run_inertial_ip_core(
        np.ascontiguousarray(weights), 18.0, DEFAULT_FIELD_BIAS, BC_CLOSED, H * W, False, 0.0, K
    )
    pts_hi = np.argwhere(mask_hi)
    ord_hi = pts_hi[
        np.argsort(
            [t_hi_full[p[0], p[1]] if t_hi_full[p[0], p[1]] >= 0 else 999999 for p in pts_hi]
        )
    ]
    # Label first filament vs extra nucleated filaments
    first_fil_mask = st_hi_bt == 2

    frames: list[Image.Image] = []
    durations: list[int] = []
    # Timeline: 0..9 breakthrough phase, 10..12 lock backbone / pause, 13..20 prune+fill / multi-filament, 21 final hold
    total_f = 22

    for f_i in range(total_f):
        fig = plt.figure(figsize=(12.8, 5.7), dpi=108, facecolor=BG_DARK)
        fig.suptitle(
            f"Exact-K Budget Matching on a 56×56 Lattice  (Target Budget K = {K} Sites in Both Regimes)",
            color=TEXT_MAIN,
            fontsize=12.8,
            fontweight="bold",
            y=0.96,
        )
        gs = fig.add_gridspec(1, 2, left=0.05, right=0.97, top=0.81, bottom=0.19, wspace=0.18)

        # ---- Left Panel: Pruned-Backbone (f = 1.0) ----
        ax_l = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
        rgb_l = np.zeros((H, W, 3), dtype=np.float32)
        bg_w = 0.05 + 0.12 * weights
        rgb_l[:, :, 0], rgb_l[:, :, 1], rgb_l[:, :, 2] = bg_w * 0.6, bg_w * 0.85, bg_w * 1.25

        if f_i <= 9:
            frac_bt = (f_i + 1) / 10.0
            n_show = int(round(frac_bt * len(ord_low)))
            for rr, cc in ord_low[:n_show]:
                rgb_l[rr, cc] = [0.22, 0.72, 0.90]
            l_sub = f"Step 1: Unconstrained invasion ({n_show}/{mass_low} > K={K})"
            l_col = CYAN_IP
        elif f_i <= 12:
            for rr, cc in ord_low:
                rgb_l[rr, cc] = [0.16, 0.30, 0.42]
            for rr, cc in np.argwhere(bb_low):
                rgb_l[rr, cc] = [0.99, 0.88, 0.22]
            tag = "BFS geodesic" if used_bfs else "parent-pointer lineage"
            l_sub = f"Step 2: Lock {tag} ({bb_len} gold sites)"
            l_col = GOLD_BACKBONE
        else:
            fill_frac = min(1.0, (f_i - 12) / 7.0)
            n_add = int(round(fill_frac * len(added_low)))
            for rr, cc in ord_low:
                rgb_l[rr, cc] = [0.20, 0.12, 0.16]  # dim pruned overflow
            for rr, cc in added_low[:n_add]:
                rgb_l[rr, cc] = [0.13, 0.85, 0.94]
            for rr, cc in np.argwhere(bb_low):
                rgb_l[rr, cc] = [0.99, 0.88, 0.22]
            kept_now = bb_len + n_add
            l_sub = f"Step 3: Chronological fill → exact {kept_now}/{K} ({mass_low - K} pruned)"
            l_col = GREEN_NEW if kept_now == K else CYAN_IP

        ax_l.imshow(rgb_l, interpolation="nearest")
        ax_l.set_title(
            f"Pruned-Backbone Regime  (f = 1.0,  N_break = {mass_low} > K)",
            color=GOLD_BACKBONE,
            fontsize=10.6,
            fontweight="bold",
            pad=10,
        )
        ax_l.set_xlabel(l_sub, color=l_col, fontsize=9.1, labelpad=8)

        # ---- Right Panel: Multi-Filament (f = 18.0) ----
        ax_r = fig.add_subplot(gs[0, 1], facecolor=PANEL_BG)
        rgb_r = np.zeros((H, W, 3), dtype=np.float32)
        rgb_r[:, :, 0], rgb_r[:, :, 1], rgb_r[:, :, 2] = bg_w * 0.6, bg_w * 0.85, bg_w * 1.25

        if f_i <= 9:
            n_show_r = min(mass_hi_bt, int(round(((f_i + 1) / 10.0) * mass_hi_bt)))
            for rr, cc in ord_hi[:n_show_r]:
                rgb_r[rr, cc] = [0.99, 0.88, 0.22]
            r_sub = f"Step 1: Fast filament touches row H−1 ({n_show_r}/{mass_hi_bt} ≪ K={K})"
            r_col = GOLD_BACKBONE
        else:
            extra_frac = min(1.0, (f_i - 9) / 10.0)
            n_tot = mass_hi_bt + int(round(extra_frac * (K - mass_hi_bt)))
            for idx_p in range(min(len(ord_hi), n_tot)):
                rr, cc = int(ord_hi[idx_p, 0]), int(ord_hi[idx_p, 1])
                if first_fil_mask[rr, cc]:
                    rgb_r[rr, cc] = [0.99, 0.88, 0.22]
                else:
                    rgb_r[rr, cc] = [0.25, 0.92, 0.62]
            r_sub = f"Step 2: Nucleate new row-0 filaments → exact {n_tot}/{K}"
            r_col = GREEN_NEW if n_tot == K else CYAN_IP

        ax_r.imshow(rgb_r, interpolation="nearest")
        ax_r.set_title(
            f"Multi-Filament Regime  (f = 18.0,  N_break = {mass_hi_bt} < K)",
            color=GREEN_NEW,
            fontsize=10.6,
            fontweight="bold",
            pad=10,
        )
        ax_r.set_xlabel(r_sub, color=r_col, fontsize=9.1, labelpad=8)

        for ax in (ax_l, ax_r):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.3)

        fig.text(
            0.5,
            0.036,
            "Gold = initial breakthrough path   |   Cyan/Green = remaining budget to exact ‖M‖₀ = K   |   Dim red = pruned overflow (BFS geodesic replaces lineage if |P_span| > K)",
            ha="center",
            color="#cbd5e1",
            fontsize=8.9,
            fontweight="bold",
        )
        frames.append(_fig_to_pil(fig))
        durations.append(200 if f_i < total_f - 1 else 1950)
        plt.close(fig)

    out_path = out_dir / "anim5_exact_k_two_regimes.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def render_anim6_fisher_hub_trap_vs_surjective_ip(out_dir: Path) -> Path:
    """Anim 6 (Secs. 2.3 & 4.2): Greedy Fisher-TopK hub trap vs Surjective Fisher-IP vs Dynamic Grad-Sorted trap."""
    H, W = 48, 48
    K = 192  # r=2 exact budget (4.17% density on 48x48, matching Fig. 1)
    S_raw = _make_rank_one_fisher_landscape(H, W, seed=29)
    rng_n = np.random.default_rng(77)
    # Mild additive background variation prevents artificial zero-variance vertical stripes in sorted view
    S_raw = S_raw + 0.03 * float(np.median(S_raw)) * rng_n.random((H, W))
    q_s = rank_normalize_landscape(S_raw, seed=29)

    # Panel 1: Greedy Fisher-TopK (severed hub intersections)
    topk_idx = np.argsort(S_raw.ravel())[::-1][:K]
    topk_pts = np.array([(int(i // W), int(i % W)) for i in topk_idx])

    # Panel 2: Surjective Fisher-IP (f = 4.2) on native scattered coordinates
    mask_ip, _ = generate_exact_k_ip_mask(
        q_s, target_k=K, inertia_force=4.2, field_bias=DEFAULT_FIELD_BIAS, degree_repulsion=0.0
    )
    _, t_ip, _, _, _, _, _ = _run_inertial_ip_core(
        np.ascontiguousarray(q_s), 4.2, DEFAULT_FIELD_BIAS, BC_CLOSED, H * W, False, 0.0, K
    )
    ip_pts = np.argwhere(mask_ip)
    ip_ord = ip_pts[
        np.argsort([t_ip[p[0], p[1]] if t_ip[p[0], p[1]] >= 0 else 999999 for p in ip_pts])
    ]
    bb_ip = extract_shortest_active_backbone(mask_ip)

    # Panel 3: Dynamic gradient-covariance sorting concentrates hot rows/cols into top-left corner block
    # (Using f=1.0 sponge growth shows classic corner-hub trapping cleanly rather than a straight column stripe)
    row_order = np.argsort(S_raw.sum(axis=1))[::-1]
    col_order = np.argsort(S_raw.sum(axis=0))[::-1]
    q_sorted = rank_normalize_landscape(S_raw[np.ix_(row_order, col_order)], seed=31)
    mask_grad, _ = generate_exact_k_ip_mask(
        q_sorted, target_k=K, inertia_force=1.0, field_bias=DEFAULT_FIELD_BIAS, degree_repulsion=0.0
    )
    _, t_grad, _, _, _, _, _ = _run_inertial_ip_core(
        np.ascontiguousarray(q_sorted), 1.0, DEFAULT_FIELD_BIAS, BC_CLOSED, H * W, False, 0.0, K
    )
    grad_pts = np.argwhere(mask_grad)
    grad_ord = grad_pts[
        np.argsort([t_grad[p[0], p[1]] if t_grad[p[0], p[1]] >= 0 else 999999 for p in grad_pts])
    ]

    def _fisher_bg(q_mat: np.ndarray) -> np.ndarray:
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        hi = np.clip((q_mat - 0.55) / 0.45, 0.0, 1.0) ** 1.5
        rgb[:, :, 0] = 0.06 + 0.52 * hi
        rgb[:, :, 1] = 0.09 + 0.25 * hi
        rgb[:, :, 2] = 0.16 + 0.06 * hi
        return np.clip(rgb, 0.0, 1.0)

    n_growth = 20
    frames: list[Image.Image] = []
    durations: list[int] = []

    for f_i in range(n_growth + 2):
        frac = min(1.0, (f_i + 1) / float(n_growth))
        n_now = int(round(frac * K))
        final_view = f_i >= n_growth

        fig = plt.figure(figsize=(13.8, 5.7), dpi=108, facecolor=BG_DARK)
        fig.suptitle(
            f"Rank-One Empirical Fisher Landscape S = ∑(g ⊗ a)²  —  Same Exact K = {K} Active Entries",
            color=TEXT_MAIN,
            fontsize=12.8,
            fontweight="bold",
            y=0.96,
        )
        gs = fig.add_gridspec(1, 3, left=0.035, right=0.985, top=0.81, bottom=0.19, wspace=0.18)

        # Panel 1: Greedy Fisher-TopK
        ax1 = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
        rgb1 = _fisher_bg(q_s)
        cur1 = np.zeros((H, W), dtype=bool)
        for rr, cc in topk_pts[:n_now]:
            cur1[rr, cc] = True
            rgb1[rr, cc] = [1.0, 0.22, 0.34]
        cov1 = 100.0 * np.count_nonzero(cur1.any(axis=1)) / H
        ax1.imshow(rgb1, interpolation="nearest")
        ax1.set_title(
            f"1. Greedy Fisher-TopK  (FISH Mask)\nRow coverage dᵢ ≥ 1: {cov1:.0f}%  (hubs only)",
            color=RED_ROSA,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax1.set_xlabel(
            "2D Spanning: 0%  |  Many rows starved (dᵢ = 0)\nDTD r=8: 55.0%  |  Qwen-1.5B r=1: 42.4%",
            color=TEXT_SUB,
            fontsize=8.6,
            labelpad=8,
        )

        # Panel 2: Surjective Fisher-IP (f = 4.2)
        ax2 = fig.add_subplot(gs[0, 1], facecolor=PANEL_BG)
        rgb2 = _fisher_bg(q_s)
        cur2 = np.zeros((H, W), dtype=bool)
        for rr, cc in ip_ord[:n_now]:
            cur2[rr, cc] = True
            rgb2[rr, cc] = [0.13, 0.85, 0.95]
        if final_view:
            for rr, cc in np.argwhere(bb_ip):
                rgb2[rr, cc] = [0.99, 0.90, 0.25]
        cov2 = 100.0 * np.count_nonzero(cur2.any(axis=1)) / H
        ax2.imshow(rgb2, interpolation="nearest")
        ax2.set_title(
            f"2. Surjective Fisher-IP  (f = 4.2)\nRow coverage dᵢ ≥ 1: {cov2:.0f}%  (bridges channels)",
            color=CYAN_IP,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax2.set_xlabel(
            "DTD r=8: +6.94 pp (oracle f) | Symbolic: +9.63 pp\nQwen-1.5B r=1: 49.3% (+6.94 pp, p = 0.0345)",
            color=GREEN_NEW if cov2 >= 99.0 else TEXT_SUB,
            fontsize=8.6,
            labelpad=8,
        )

        # Panel 3: Dynamic Gradient-Sorted Corner Trap (Fisher-IP-Grad)
        ax3 = fig.add_subplot(gs[0, 2], facecolor=PANEL_BG)
        rgb3 = _fisher_bg(q_sorted)
        cur3 = np.zeros((H, W), dtype=bool)
        for rr, cc in grad_ord[:n_now]:
            cur3[rr, cc] = True
            rgb3[rr, cc] = [0.98, 0.57, 0.24]
        top_left_frac = (
            100.0 * np.count_nonzero(cur3[: H // 2, : W // 2]) / max(1, np.count_nonzero(cur3))
        )
        ax3.imshow(rgb3, interpolation="nearest")
        # Mark the high-Fisher corner trap box
        rect = patches.Rectangle(
            (-0.5, -0.5),
            W // 2,
            H // 2,
            fill=False,
            edgecolor=GOLD_BACKBONE,
            linestyle="--",
            linewidth=1.3,
        )
        ax3.add_patch(rect)
        ax3.set_title(
            f"3. Fisher-IP-Grad  (Grad-Sorted, f = 1.0)\n{top_left_frac:.0f}% mass trapped in top-left quadrant",
            color=ORANGE_S4,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax3.set_xlabel(
            "Hot neurons packed into one corner block\nSymbolic: −11.52 pp (p=0.0014) | 1.5B math: 81→21%",
            color=ORANGE_S4,
            fontsize=8.6,
            labelpad=8,
        )

        for ax in (ax1, ax2, ax3):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.3)

        fig.text(
            0.5,
            0.032,
            "Warm orange background = rank-normalized empirical Fisher Sᵢⱼ   |   Spanning the short axis guarantees dᵢ ≥ 1 across 100% of bottleneck channels (H4)",
            ha="center",
            color="#cbd5e1",
            fontsize=8.9,
            fontweight="bold",
        )
        frames.append(_fig_to_pil(fig))
        durations.append(150 if not final_view else (400 if f_i == n_growth else 1900))
        plt.close(fig)

    out_path = out_dir / "anim6_fisher_hub_trap_vs_surjective_ip.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def render_anim7_lifelong_8stage_vein_sealing(out_dir: Path) -> Path:
    """Anim 7 (Secs. 2.4 Eq. 4 & 4.7): 8-stage lifelong merging — RoSA vs Global (Eq. 3) vs Vein (Eq. 4)."""
    H, W = 56, 56
    K_b = 110
    rng = np.random.default_rng(808)
    yy, xx = np.mgrid[0:H, 0:W]

    prior_raw = np.zeros((H, W), dtype=np.float64)
    for cy, cx, sy, sx in (
        (14, 15, 5.2, 5.0),
        (28, 30, 5.5, 5.5),
        (42, 18, 5.0, 5.0),
        (16, 42, 4.5, 4.5),
        (42, 40, 4.8, 4.8),
    ):
        prior_raw += np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
    prior_raw += 0.12 * rng.random((H, W))
    prior_norm = rank_normalize_landscape(prior_raw, seed=0)

    stage_names = [
        "T1 SQL",
        "T2 Clinical",
        "T3 Tool API",
        "T4 Titan-23",
        "T5 Cypher",
        "T6 Firewall",
        "T7 K8s",
        "T8 PromQL",
    ]
    task_fields: list[np.ndarray] = []
    for s_idx in range(8):
        angle = 0.42 * s_idx + 0.15
        wave = 0.5 + 0.5 * np.sin(0.16 * (xx * np.cos(angle) + yy * np.sin(angle)) + 1.1 * s_idx)
        task_fields.append(0.45 * wave + 0.28 * rng.random((H, W)) + 0.68 * prior_raw)

    reg_global = PorousObstacleRegistry()
    reg_global.initialize_from_prior({"W": prior_raw}, seed=0)
    reg_vein = PorousObstacleRegistry()
    reg_vein.initialize_from_prior({"W": prior_raw}, seed=0)

    rosa_masks: list[np.ndarray] = []
    glob_masks: list[np.ndarray] = []
    vein_masks: list[np.ndarray] = []
    rosa_colls: list[float] = []
    glob_colls: list[float] = []
    vein_colls: list[float] = []

    rosa_seen = np.zeros((H, W), dtype=bool)
    glob_seen = np.zeros((H, W), dtype=bool)
    vein_seen = np.zeros((H, W), dtype=bool)

    for s_idx, tf in enumerate(task_fields):
        # 1. Unshielded RoSA-style Top-K
        top_i = np.argsort(tf.ravel())[::-1][:K_b]
        m_r = np.zeros((H, W), dtype=bool)
        m_r.ravel()[top_i] = True
        if s_idx > 0:
            rosa_colls.append(100.0 * np.count_nonzero(m_r & rosa_seen) / K_b)
        rosa_seen |= m_r
        rosa_masks.append(m_r)

        # 2. Global solidification (Eq. 3)
        p_g_raw = reg_global.compute_stage_permeability(
            {"W": tf}, obstacle_exponent=2.0, seed=s_idx + 10
        )["W"]
        p_g = rank_normalize_landscape(p_g_raw, seed=s_idx + 20)
        m_g, _ = generate_exact_k_ip_mask(
            p_g,
            target_k=K_b,
            inertia_force=4.2,
            field_bias=DEFAULT_FIELD_BIAS,
            degree_repulsion=1.8,
        )
        if s_idx > 0:
            glob_colls.append(100.0 * np.count_nonzero(m_g & glob_seen) / K_b)
        glob_seen |= m_g
        glob_masks.append(m_g)
        reg_global.solidify_stage(
            {"W": tf},
            solidification_rate=0.90,
            solidification_mode="global",
            stage_name=stage_names[s_idx],
            seed=s_idx + 10,
        )

        # 3. Invaded-channel mineral precipitation (Eq. 4, hard-zero V^(t-1))
        p_v_raw = reg_vein.compute_stage_permeability(
            {"W": tf},
            obstacle_exponent=2.0,
            seed=s_idx + 30,
            required_open_counts={"W": K_b},
        )["W"]
        # Rank-normalize strictly open pores so sealed V^(t-1) stays exact 0.0!
        open_mask = p_v_raw > 0.0
        p_v = np.zeros_like(p_v_raw)
        if np.any(open_mask):
            vals = p_v_raw[open_mask]
            ranks = np.argsort(np.argsort(vals)) + 1
            p_v[open_mask] = ranks / float(len(vals))
        m_v, _ = generate_exact_k_ip_mask(
            p_v,
            target_k=K_b,
            inertia_force=4.2,
            field_bias=DEFAULT_FIELD_BIAS,
            degree_repulsion=1.8,
        )
        if s_idx > 0:
            vein_colls.append(100.0 * np.count_nonzero(m_v & vein_seen) / K_b)
        vein_seen |= m_v
        vein_masks.append(m_v)
        reg_vein.solidify_stage(
            {"W": tf},
            solidification_mode="invaded",
            vein_hardness=0.98,
            active_masks={"W": m_v},
            stage_name=stage_names[s_idx],
            seed=s_idx + 30,
        )

    assert all(c == 0.0 for c in vein_colls), f"Expected exact 0% vein collisions, got {vein_colls}"

    # Render 1 frame per stage T1..T8 + 1 intro + 2 final summary holds = 19 frames (2 per stage? keep 16 + 1 + 1 = 18 crisp frames)
    frames: list[Image.Image] = []
    durations: list[int] = []

    def _draw_panel_rgb(masks: list[np.ndarray], up_to: int, highlight_overlap: bool) -> np.ndarray:
        rgb = _paint_prior_canvas(H, W, prior_norm)
        seen = np.zeros((H, W), dtype=bool)
        for j in range(up_to + 1):
            col_rgb = STAGE_COLORS_8[j][1]
            m = masks[j]
            if highlight_overlap:
                ov = m & seen
                fresh = m & (~seen)
                for rr, cc in np.argwhere(fresh):
                    rgb[rr, cc] = list(col_rgb) if j == up_to else [0.75 * c for c in col_rgb]
                for rr, cc in np.argwhere(ov):
                    rgb[rr, cc] = [1.0, 0.14, 0.28]
            else:
                for rr, cc in np.argwhere(m):
                    rgb[rr, cc] = list(col_rgb) if j == up_to else [0.78 * c for c in col_rgb]
            seen |= m
        return rgb

    for step in range(9):  # step 0..7 = T1..T8, step 8 = final hold
        s_idx = min(7, step)
        is_hold = step == 8
        toy_r_coll = float(np.mean(rosa_colls[:s_idx])) if s_idx > 0 else 0.0
        toy_g_coll = float(np.mean(glob_colls[:s_idx])) if s_idx > 0 else 0.0
        toy_v_coll = float(np.mean(vein_colls[:s_idx])) if s_idx > 0 else 0.0

        fig = plt.figure(figsize=(13.8, 5.75), dpi=108, facecolor=BG_DARK)
        stage_hdr = (
            "Final State After All 8 Sequential Zero-Replay Merges (T1 → T8)"
            if is_hold
            else f"8-Stage Lifelong Continual Merging — Adding {stage_names[s_idx]}  (Stage {s_idx + 1}/8)"
        )
        fig.suptitle(stage_hdr, color=TEXT_MAIN, fontsize=12.8, fontweight="bold", y=0.96)
        gs = fig.add_gridspec(1, 3, left=0.035, right=0.985, top=0.81, bottom=0.195, wspace=0.16)

        ax1 = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
        ax1.imshow(_draw_panel_rgb(rosa_masks, s_idx, True), interpolation="nearest")
        ax1.set_title(
            f"1. Unshielded RoSA-Hybrid\nDemo overlap: {toy_r_coll:.1f}%  (crimson = clash)",
            color=RED_ROSA,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax1.set_xlabel(
            "Qwen-7B 8-stg: MeanColl 50.63%\nAvgAcc₈ 35.99%  |  WikiPPL 18.10",
            color=TEXT_SUB,
            fontsize=8.6,
            labelpad=8,
        )

        ax2 = fig.add_subplot(gs[0, 1], facecolor=PANEL_BG)
        ax2.imshow(_draw_panel_rgb(glob_masks, s_idx, True), interpolation="nearest")
        ax2.set_title(
            f"2. Depin-CFisher-IP Global (Eq. 3)\nDemo overlap: {toy_g_coll:.1f}%  (R⁽ᵗ⁾ shields hubs)",
            color=CYAN_IP,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax2.set_xlabel(
            "Qwen-7B 8-stg: MeanColl 3.52%\nAvgAcc₈ 55.94% | MMLU 65.00% | PPL 10.62",
            color=GREEN_NEW if is_hold else TEXT_SUB,
            fontsize=8.6,
            labelpad=8,
        )

        ax3 = fig.add_subplot(gs[0, 2], facecolor=PANEL_BG)
        ax3.imshow(_draw_panel_rgb(vein_masks, s_idx, True), interpolation="nearest")
        ax3.set_title(
            f"3. Depin-CFisher-IP Vein (Eq. 4)\nDemo overlap: {toy_v_coll:.2f}%  (hard-zero V⁽ᵗ⁻¹⁾)",
            color=GOLD_BACKBONE,
            fontsize=10.1,
            fontweight="bold",
            pad=9,
        )
        ax3.set_xlabel(
            "Qwen-7B 8-stg: MeanColl 0.00% (2.47% total)\nAvgAcc₈ 54.27% | MMLU 63.50% | PPL 10.64",
            color=GREEN_NEW if is_hold else TEXT_SUB,
            fontsize=8.6,
            labelpad=8,
        )

        for ax in (ax1, ax2, ax3):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.3)

        # Bottom color-coded stage swatch strip for T1..T8
        swatch_xs = np.linspace(0.035, 0.705, 8)
        for j, (hex_c, _) in enumerate(STAGE_COLORS_8):
            fig.text(
                swatch_xs[j],
                0.03,
                f"■ {stage_names[j]}",
                ha="left",
                color=hex_c,
                fontsize=8.0,
                fontweight="bold",
            )
        fig.text(
            0.895,
            0.03,
            "Amber: hubs | Red: clash",
            ha="center",
            color="#cbd5e1",
            fontsize=7.8,
            fontweight="bold",
        )
        frames.append(_fig_to_pil(fig))
        durations.append(700 if not is_hold else 2200)
        plt.close(fig)

    out_path = out_dir / "anim7_lifelong_8stage_vein_sealing.gif"
    _save_gif(frames, durations, out_path, colors=128)
    return out_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    anim_dir = root / "docs" / "animations"
    prev_dir = Path(tempfile.gettempdir()) / "mpl_fractal_peft_preview"
    prev_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        render_anim1_matrix_comparison(anim_dir),
        render_anim2_invasion_physics(anim_dir),
        render_anim3_continual_porous_merging(anim_dir),
        render_anim4_bsr8_and_qfractal(anim_dir),
        render_anim5_exact_k_two_regimes(anim_dir),
        render_anim6_fisher_hub_trap_vs_surjective_ip(anim_dir),
        render_anim7_lifelong_8stage_vein_sealing(anim_dir),
    ]

    for gif_p in paths:
        im = Image.open(gif_p)
        mid_idx = im.n_frames // 2
        im.seek(mid_idx)
        im.convert("RGB").save(prev_dir / f"{gif_p.stem}_mid.png")
        im.seek(im.n_frames - 1)
        im.convert("RGB").save(prev_dir / f"{gif_p.stem}_final.png")
    total_mb = sum(p.stat().st_size for p in paths) / (1024 * 1024)
    print(f"All 7 GIFs rendered ({total_mb:.2f} MiB total). Previews saved -> {prev_dir}")


if __name__ == "__main__":
    main()
