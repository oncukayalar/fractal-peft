"""Geometric, spectral, and forgetting metrics for Fractal-PEFT."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from fractal_peft.ip_kernels import box_count_df_numba


def box_count_df(mask: np.ndarray | torch.Tensor) -> float:
    """Compute dyadic box-counting fractal dimension D_f of a 2D binary mask."""
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy() != 0
    else:
        arr = np.asarray(mask) != 0
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got {arr.shape}")
    return float(box_count_df_numba(np.ascontiguousarray(arr, dtype=np.bool_)))


def singular_spectrum(delta_w: np.ndarray | torch.Tensor) -> np.ndarray:
    """Return sorted descending singular values of `delta_w`."""
    if isinstance(delta_w, torch.Tensor):
        w = delta_w.detach().float().cpu()
        s = torch.linalg.svdvals(w).numpy()
    else:
        w = np.asarray(delta_w, dtype=np.float64)
        s = np.linalg.svd(w, compute_uv=False)
    return np.sort(s)[::-1]


def effective_rank(delta_w: np.ndarray | torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Roy-Vetterli effective rank: erank(dW) = exp(H(sigma / ||sigma||_1))."""
    s = singular_spectrum(delta_w)
    s = s[s > eps]
    if s.size == 0:
        return 0.0
    total = float(np.sum(s))
    if total <= eps:
        return 0.0
    p = s / total
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def _connected_components_4(mask_b: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4-connected components on a boolean 2D array."""
    rows, cols = mask_b.shape
    labels = np.zeros((rows, cols), dtype=np.int32)
    comp_id = 0
    for r in range(rows):
        for c in range(cols):
            if mask_b[r, c] and labels[r, c] == 0:
                comp_id += 1
                labels[r, c] = comp_id
                q = deque([(r, c)])
                while q:
                    cr, cc = q.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if mask_b[nr, nc] and labels[nr, nc] == 0:
                                labels[nr, nc] = comp_id
                                q.append((nr, nc))
    return labels, comp_id


def _shortest_spanning_len(mask_b: np.ndarray, axis: int) -> int | None:
    """BFS shortest 4-connected spanning path across `axis` (0=top-to-bottom, 1=left-to-right)."""
    work = mask_b if axis == 0 else mask_b.T
    rows, cols = work.shape
    dist = np.full((rows, cols), -1, dtype=np.int32)
    q: deque[tuple[int, int]] = deque()
    for c in range(cols):
        if work[0, c]:
            dist[0, c] = 1
            q.append((0, c))
    while q:
        r, c = q.popleft()
        if r == rows - 1:
            return int(dist[r, c])
        d_next = dist[r, c] + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if work[nr, nc] and dist[nr, nc] == -1:
                    dist[nr, nc] = d_next
                    q.append((nr, nc))
    return None


def spanning_metrics(mask: np.ndarray | torch.Tensor) -> dict[str, float | int | bool | None]:
    """Compute 4-connected spanning & fragmentation metrics for a 2D binary mask."""
    if isinstance(mask, torch.Tensor):
        mask_b = mask.detach().cpu().numpy() != 0
    else:
        mask_b = np.asarray(mask) != 0

    total_active = int(np.count_nonzero(mask_b))
    labels, num_comp = _connected_components_4(mask_b)

    row_len = _shortest_spanning_len(mask_b, axis=0)
    col_len = _shortest_spanning_len(mask_b, axis=1)
    spans_rows = row_len is not None
    spans_cols = col_len is not None

    if num_comp > 0 and total_active > 0:
        counts = np.bincount(labels.ravel())[1:]
        largest_frac = float(counts.max() / float(total_active))
    else:
        largest_frac = 0.0

    lengths = [x for x in (row_len, col_len) if x is not None]
    shortest_len = int(min(lengths)) if lengths else None

    return {
        "active_count": total_active,
        "spans_rows": spans_rows,
        "spans_cols": spans_cols,
        "spans_any": spans_rows or spans_cols,
        "num_components": int(num_comp),
        "largest_component_fraction": largest_frac,
        "shortest_spanning_path_len": shortest_len,
    }


def forgetting_metrics(
    pre_retention_score: float,
    post_retention_score: float,
    adapted_score: float,
) -> dict[str, float]:
    """Summarize adaptation vs. retention forgetting metrics."""
    drop = float(pre_retention_score - post_retention_score)
    rel_retention = (
        float(post_retention_score / pre_retention_score)
        if abs(pre_retention_score) > 1e-12
        else 0.0
    )
    return {
        "pre_retention_score": float(pre_retention_score),
        "post_retention_score": float(post_retention_score),
        "adapted_score": float(adapted_score),
        "forgetting_drop": drop,
        "relative_retention": rel_retention,
        "combined_mean": 0.5 * (float(adapted_score) + float(post_retention_score)),
    }
