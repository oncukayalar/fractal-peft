"""Standalone Numba O(N log N) 2D inertial invasion-percolation kernels.

Implements velocity-dependent tip persistence (`inertia_force` f >= 1.0) and
directional bias (`field_bias` E >= 0.0) following:
    Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces with inertia,"
    Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.

Extensions for Fractal-PEFT:
  - Single-site top-row queuing (invades only 1 seed site at step 1, preserving
    parameter budget K on narrow/sparse layers).
  - Explicit parent-pointer recording for shortest spanning backbone extraction.
  - Exact-K budget matching across both low-f (backbone + chronological fill) and
    high-f (multi-filament top-row re-nucleation) regimes.
"""

from __future__ import annotations

import numba as nb
import numpy as np

BC_CLOSED = 0
BC_PERIODIC_X = 1

# Calibrated directional field bias E for top-to-bottom invasion on 256x256 lattices
# so that f in {1.0, 2.2, 4.2, 8.0, 18.0} spans D_f^{int} in ~{1.73, 1.67, 1.58, 1.35, 1.08}.
DEFAULT_FIELD_BIAS = 0.72
CANONICAL_F_VALUES = (1.0, 2.2, 4.2, 8.0, 18.0)


@nb.njit(cache=True)
def _max_heap_push(
    heap_w: np.ndarray,
    heap_idx: np.ndarray,
    size: int,
    w: float,
    idx: int,
) -> int:
    pos = size
    heap_w[pos] = w
    heap_idx[pos] = idx
    while pos > 0:
        parent = (pos - 1) >> 1
        if heap_w[pos] > heap_w[parent]:
            tw = heap_w[parent]
            ti = heap_idx[parent]
            heap_w[parent] = heap_w[pos]
            heap_idx[parent] = heap_idx[pos]
            heap_w[pos] = tw
            heap_idx[pos] = ti
            pos = parent
        else:
            break
    return size + 1


@nb.njit(cache=True)
def _max_heap_pop(
    heap_w: np.ndarray,
    heap_idx: np.ndarray,
    size: int,
) -> tuple[float, int, int]:
    top_w = heap_w[0]
    top_idx = heap_idx[0]
    size -= 1
    if size > 0:
        heap_w[0] = heap_w[size]
        heap_idx[0] = heap_idx[size]
        pos = 0
        while True:
            left = (pos << 1) + 1
            if left >= size:
                break
            right = left + 1
            largest = left
            if right < size and heap_w[right] > heap_w[left]:
                largest = right
            if heap_w[largest] > heap_w[pos]:
                tw = heap_w[pos]
                ti = heap_idx[pos]
                heap_w[pos] = heap_w[largest]
                heap_idx[pos] = heap_idx[largest]
                heap_w[largest] = tw
                heap_idx[largest] = ti
                pos = largest
            else:
                break
    return top_w, top_idx, size


@nb.njit(cache=True)
def _min_heap_push(
    heap_t: np.ndarray,
    heap_idx: np.ndarray,
    size: int,
    t_val: int,
    idx: int,
) -> int:
    pos = size
    heap_t[pos] = t_val
    heap_idx[pos] = idx
    while pos > 0:
        parent = (pos - 1) >> 1
        if heap_t[pos] < heap_t[parent]:
            tt = heap_t[parent]
            ti = heap_idx[parent]
            heap_t[parent] = heap_t[pos]
            heap_idx[parent] = heap_idx[pos]
            heap_t[pos] = tt
            heap_idx[pos] = ti
            pos = parent
        else:
            break
    return size + 1


@nb.njit(cache=True)
def _min_heap_pop(
    heap_t: np.ndarray,
    heap_idx: np.ndarray,
    size: int,
) -> tuple[int, int, int]:
    top_t = heap_t[0]
    top_idx = heap_idx[0]
    size -= 1
    if size > 0:
        heap_t[0] = heap_t[size]
        heap_idx[0] = heap_idx[size]
        pos = 0
        while True:
            left = (pos << 1) + 1
            if left >= size:
                break
            right = left + 1
            smallest = left
            if right < size and heap_t[right] < heap_t[left]:
                smallest = right
            if heap_t[smallest] < heap_t[pos]:
                tt = heap_t[pos]
                ti = heap_idx[pos]
                heap_t[pos] = heap_t[smallest]
                heap_idx[pos] = heap_idx[smallest]
                heap_t[smallest] = tt
                heap_idx[smallest] = ti
                pos = smallest
            else:
                break
    return top_t, top_idx, size


@nb.njit(cache=True)
def _directional_inertia_weight(
    d: int,
    field_bias: float,
) -> float:
    """Directional weight in [0, 1] for tip persistence under downward field_bias.

    d: 0=N (-row), 1=S (+row), 2=W (-col), 3=E (+col).
    Matches the top-line directional weighting in classic_ip.py.
    """
    if field_bias <= 0.0:
        return 1.0
    sr = -1.0 if d == 0 else (1.0 if d == 1 else 0.0)
    cos_th = sr
    lat_w = 1.0 - 0.55 * field_bias
    if lat_w < 0.0:
        lat_w = 0.0
    if cos_th >= 0.65:
        return 1.0
    if cos_th >= 0.0:
        return lat_w
    back_w = lat_w + cos_th * (0.80 * field_bias)
    return back_w if back_w > 0.0 else 0.0


@nb.njit(cache=True)
def _push_neighbors(
    r: int,
    c: int,
    rows: int,
    cols: int,
    bc: int,
    weights: np.ndarray,
    state: np.ndarray,
    queued_parent: np.ndarray,
    heap_w: np.ndarray,
    heap_idx: np.ndarray,
    heap_size: int,
) -> int:
    parent_lin = r * cols + c
    for d in range(4):
        nr = r
        nc = c
        if d == 0:
            nr = r - 1
            if nr < 0:
                continue
        elif d == 1:
            nr = r + 1
            if nr >= rows:
                continue
        elif d == 2:
            nc = c - 1
            if nc < 0:
                if bc == BC_PERIODIC_X:
                    nc = cols - 1
                else:
                    continue
        else:
            nc = c + 1
            if nc >= cols:
                if bc == BC_PERIODIC_X:
                    nc = 0
                else:
                    continue

        if state[nr, nc] == 0:
            state[nr, nc] = 1
            queued_parent[nr, nc] = parent_lin
            heap_size = _max_heap_push(
                heap_w,
                heap_idx,
                heap_size,
                float(weights[nr, nc]),
                nr * cols + nc,
            )
    return heap_size


@nb.njit(cache=True)
def _repelled_site_weight(
    base_w: float,
    r: int,
    c: int,
    row_deg: np.ndarray,
    col_deg: np.ndarray,
    degree_repulsion: float,
    inv_mean_r: float,
    inv_mean_c: float,
) -> float:
    """Coulomb bipartite degree-repelled site permeability."""
    if degree_repulsion <= 0.0:
        return base_w
    load = float(row_deg[r]) * inv_mean_r + float(col_deg[c]) * inv_mean_c
    return base_w / (1.0 + degree_repulsion * load)


@nb.njit(cache=True)
def _pick_next_site(
    weights: np.ndarray,
    state: np.ndarray,
    heap_w: np.ndarray,
    heap_idx: np.ndarray,
    heap_size: int,
    last_r: int,
    last_c: int,
    rows: int,
    cols: int,
    bc: int,
    inertia_force: float,
    field_bias: float,
    row_deg: np.ndarray,
    col_deg: np.ndarray,
    degree_repulsion: float,
    inv_mean_r: float,
    inv_mean_c: float,
) -> tuple[int, int, bool, int]:
    """Select next site to invade (returns best_r, best_c, picked_from_heap, heap_size)."""
    while heap_size > 0:
        t_idx = int(heap_idx[0])
        tr = t_idx // cols
        tc = t_idx - tr * cols
        if state[tr, tc] == 2:
            _, _, heap_size = _max_heap_pop(heap_w, heap_idx, heap_size)
            continue
        if degree_repulsion > 0.0:
            stored_w = float(heap_w[0])
            cur_w = _repelled_site_weight(
                float(weights[tr, tc]),
                tr,
                tc,
                row_deg,
                col_deg,
                degree_repulsion,
                inv_mean_r,
                inv_mean_c,
            )
            if cur_w < stored_w - 1e-12:
                next_max = -1.0
                if heap_size >= 2 and heap_w[1] > next_max:
                    next_max = float(heap_w[1])
                if heap_size >= 3 and heap_w[2] > next_max:
                    next_max = float(heap_w[2])
                if cur_w >= next_max:
                    heap_w[0] = cur_w
                    break
                _, _, heap_size = _max_heap_pop(heap_w, heap_idx, heap_size)
                heap_size = _max_heap_push(heap_w, heap_idx, heap_size, cur_w, t_idx)
                continue
        break

    if heap_size == 0:
        return -1, -1, True, 0

    best_eff = float(heap_w[0])
    best_idx = int(heap_idx[0])
    picked_from_heap = True

    if inertia_force > 1.0 and last_r >= 0:
        for d in range(4):
            nr = last_r
            nc = last_c
            if d == 0:
                nr = last_r - 1
                if nr < 0:
                    continue
            elif d == 1:
                nr = last_r + 1
                if nr >= rows:
                    continue
            elif d == 2:
                nc = last_c - 1
                if nc < 0:
                    if bc == BC_PERIODIC_X:
                        nc = cols - 1
                    else:
                        continue
            else:
                nc = last_c + 1
                if nc >= cols:
                    if bc == BC_PERIODIC_X:
                        nc = 0
                    else:
                        continue

            if state[nr, nc] != 2:
                dw = _directional_inertia_weight(d, field_bias)
                mult = 1.0 + (inertia_force - 1.0) * dw
                base_site_w = _repelled_site_weight(
                    float(weights[nr, nc]),
                    nr,
                    nc,
                    row_deg,
                    col_deg,
                    degree_repulsion,
                    inv_mean_r,
                    inv_mean_c,
                )
                eff = mult * base_site_w
                if eff > best_eff:
                    best_eff = eff
                    best_idx = nr * cols + nc
                    picked_from_heap = False

    if picked_from_heap or best_idx == heap_idx[0]:
        _, _, heap_size = _max_heap_pop(heap_w, heap_idx, heap_size)

    r = best_idx // cols
    c = best_idx - r * cols
    return r, c, picked_from_heap, heap_size


@nb.njit(cache=True)
def _run_inertial_ip_core(
    weights: np.ndarray,
    inertia_force: float,
    field_bias: float,
    bc: int,
    target_mass: int,
    stop_on_breakthrough: bool,
    degree_repulsion: float = 0.0,
    repulsion_k: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, bool, int]:
    """Core Numba inertial IP solver supporting breakthrough, multi-filament fill, and degree repulsion."""
    rows, cols = weights.shape
    total = rows * cols
    state = np.zeros((rows, cols), dtype=np.uint8)
    invasion_time = np.full((rows, cols), -1, dtype=np.int32)
    parent_idx = np.full((rows, cols), -1, dtype=np.int32)
    queued_parent = np.full((rows, cols), -1, dtype=np.int32)
    heap_w = np.empty(total + 8, dtype=np.float64)
    heap_idx = np.empty(total + 8, dtype=np.int32)
    heap_size = 0

    row_deg = np.zeros(rows, dtype=np.int32)
    col_deg = np.zeros(cols, dtype=np.int32)
    ref_k = repulsion_k if repulsion_k > 0 else (target_mass if target_mass > 0 else rows * 8)
    eff_k = float(ref_k) if ref_k > 0 else 1.0
    inv_mean_r = float(rows) / eff_k
    inv_mean_c = float(cols) / eff_k

    # Queue open row-0 sites (weights > 0.0) without pre-invading them so step 1 invades 1 site.
    has_open_row0 = False
    for j in range(cols):
        if weights[0, j] > 0.0:
            has_open_row0 = True
            break
    if has_open_row0:
        for j in range(cols):
            if weights[0, j] > 0.0:
                state[0, j] = 1
                queued_parent[0, j] = -1
                heap_size = _max_heap_push(heap_w, heap_idx, heap_size, float(weights[0, j]), j)
    else:
        best_init_idx = -1
        best_init_w = 0.0
        for idx in range(total):
            rr = idx // cols
            cc = idx - rr * cols
            wv = float(weights[rr, cc])
            if wv > best_init_w:
                best_init_w = wv
                best_init_idx = idx
        if best_init_idx >= 0:
            ir = best_init_idx // cols
            ic = best_init_idx - ir * cols
            state[ir, ic] = 1
            queued_parent[ir, ic] = -1
            heap_size = _max_heap_push(heap_w, heap_idx, heap_size, best_init_w, best_init_idx)
        else:
            for j in range(cols):
                state[0, j] = 1
                queued_parent[0, j] = -1
                heap_size = _max_heap_push(heap_w, heap_idx, heap_size, float(weights[0, j]), j)

    step = 0
    mass = 0
    last_r = -1
    last_c = -1
    br_r = -1
    br_c = -1
    percolated = False

    # Phase 1: Single continuous invasion until breakthrough (or target_mass if not stopping)
    limit = total if target_mass <= 0 else target_mass
    while mass < total:
        if not stop_on_breakthrough and mass >= limit:
            break
        r, c, picked_from_heap, heap_size = _pick_next_site(
            weights,
            state,
            heap_w,
            heap_idx,
            heap_size,
            last_r,
            last_c,
            rows,
            cols,
            bc,
            inertia_force,
            field_bias,
            row_deg,
            col_deg,
            degree_repulsion,
            inv_mean_r,
            inv_mean_c,
        )
        if r < 0 or weights[r, c] <= 0.0:
            if stop_on_breakthrough:
                break
            best_rem_idx = -1
            best_rem_w = -1.0
            for idx in range(total):
                rr = idx // cols
                cc = idx - rr * cols
                if state[rr, cc] != 2 and weights[rr, cc] > 0.0:
                    w = _repelled_site_weight(
                        float(weights[rr, cc]),
                        rr,
                        cc,
                        row_deg,
                        col_deg,
                        degree_repulsion,
                        inv_mean_r,
                        inv_mean_c,
                    )
                    if w > best_rem_w:
                        best_rem_w = w
                        best_rem_idx = idx
            if best_rem_idx >= 0:
                r = best_rem_idx // cols
                c = best_rem_idx - r * cols
                queued_parent[r, c] = -1
                picked_from_heap = True
            elif r < 0:
                break

        state[r, c] = 2
        row_deg[r] += 1
        col_deg[c] += 1
        step += 1
        mass += 1
        invasion_time[r, c] = step
        if picked_from_heap:
            parent_idx[r, c] = queued_parent[r, c]
        else:
            parent_idx[r, c] = last_r * cols + last_c

        last_r = r
        last_c = c
        heap_size = _push_neighbors(
            r,
            c,
            rows,
            cols,
            bc,
            weights,
            state,
            queued_parent,
            heap_w,
            heap_idx,
            heap_size,
        )

        if r == rows - 1:
            if not percolated:
                percolated = True
                br_r = r
                br_c = c
            if stop_on_breakthrough:
                break

    # Phase 2 (multi-filament nucleation for high-f regime when mass < target_mass)
    if target_mass > 0 and mass < target_mass:
        while mass < target_mass:
            # Nucleate a fresh filament from the highest-weight uninvaded row-0 site
            best_top_c = -1
            best_top_w = -1.0
            for j in range(cols):
                if state[0, j] != 2 and weights[0, j] > 0.0:
                    w = _repelled_site_weight(
                        float(weights[0, j]),
                        0,
                        j,
                        row_deg,
                        col_deg,
                        degree_repulsion,
                        inv_mean_r,
                        inv_mean_c,
                    )
                    if w > best_top_w:
                        best_top_w = w
                        best_top_c = j

            if best_top_c >= 0:
                r = 0
                c = best_top_c
                state[r, c] = 2
                row_deg[r] += 1
                col_deg[c] += 1
                step += 1
                mass += 1
                invasion_time[r, c] = step
                parent_idx[r, c] = -1
                last_r = r
                last_c = c
                heap_size = _push_neighbors(
                    r,
                    c,
                    rows,
                    cols,
                    bc,
                    weights,
                    state,
                    queued_parent,
                    heap_w,
                    heap_idx,
                    heap_size,
                )
            else:
                # Row-0 exhausted: reset tip and branch from the highest-weight queued site
                last_r = -1
                last_c = -1

            # Propagate this filament until target_mass or next bottom-row breakthrough
            while mass < target_mass:
                r, c, picked_from_heap, heap_size = _pick_next_site(
                    weights,
                    state,
                    heap_w,
                    heap_idx,
                    heap_size,
                    last_r,
                    last_c,
                    rows,
                    cols,
                    bc,
                    inertia_force,
                    field_bias,
                    row_deg,
                    col_deg,
                    degree_repulsion,
                    inv_mean_r,
                    inv_mean_c,
                )
                if r < 0 or weights[r, c] <= 0.0:
                    # Prefer uninvaded open pores (weights > 0.0) before touching sealed veins.
                    best_rem_idx = -1
                    best_rem_w = -1.0
                    for idx in range(total):
                        rr = idx // cols
                        cc = idx - rr * cols
                        if state[rr, cc] != 2 and weights[rr, cc] > 0.0:
                            w = _repelled_site_weight(
                                float(weights[rr, cc]),
                                rr,
                                cc,
                                row_deg,
                                col_deg,
                                degree_repulsion,
                                inv_mean_r,
                                inv_mean_c,
                            )
                            if w > best_rem_w:
                                best_rem_w = w
                                best_rem_idx = idx
                    if best_rem_idx >= 0:
                        r = best_rem_idx // cols
                        c = best_rem_idx - r * cols
                        queued_parent[r, c] = -1
                        picked_from_heap = True
                    elif r < 0:
                        for idx in range(total):
                            rr = idx // cols
                            cc = idx - rr * cols
                            if state[rr, cc] != 2:
                                w = _repelled_site_weight(
                                    float(weights[rr, cc]),
                                    rr,
                                    cc,
                                    row_deg,
                                    col_deg,
                                    degree_repulsion,
                                    inv_mean_r,
                                    inv_mean_c,
                                )
                                if w > best_rem_w:
                                    best_rem_w = w
                                    best_rem_idx = idx
                        if best_rem_idx < 0:
                            break
                        r = best_rem_idx // cols
                        c = best_rem_idx - r * cols
                        queued_parent[r, c] = -1
                        picked_from_heap = True

                state[r, c] = 2
                row_deg[r] += 1
                col_deg[c] += 1
                step += 1
                mass += 1
                invasion_time[r, c] = step
                if picked_from_heap:
                    parent_idx[r, c] = queued_parent[r, c]
                else:
                    parent_idx[r, c] = last_r * cols + last_c

                last_r = r
                last_c = c
                heap_size = _push_neighbors(
                    r,
                    c,
                    rows,
                    cols,
                    bc,
                    weights,
                    state,
                    queued_parent,
                    heap_w,
                    heap_idx,
                    heap_size,
                )

                if r == rows - 1:
                    if not percolated:
                        percolated = True
                        br_r = r
                        br_c = c
                    break

    return state, invasion_time, parent_idx, br_r, br_c, percolated, mass


@nb.njit(cache=True)
def _extract_low_f_exact_k_mask(
    state: np.ndarray,
    invasion_time: np.ndarray,
    parent_idx: np.ndarray,
    br_r: int,
    br_c: int,
    target_k: int,
    bc: int,
) -> tuple[np.ndarray, int, bool]:
    """Prune an over-budget breakthrough cluster down to exact K while preserving spanning."""
    rows, cols = state.shape
    total = rows * cols
    mask = np.zeros((rows, cols), dtype=np.bool_)

    # 1. Trace parent-pointer path from (br_r, br_c) back to row 0
    path = np.empty(total, dtype=np.int32)
    plen = 0
    cur = br_r * cols + br_c
    seen = np.zeros(total, dtype=np.bool_)
    while cur >= 0 and plen < total:
        if seen[cur]:
            break
        seen[cur] = True
        path[plen] = cur
        plen += 1
        cr = cur // cols
        cc = cur - cr * cols
        cur = parent_idx[cr, cc]

    # 2. If parent path exceeds target_k, run BFS inside state==2 from all invaded row-0 sites
    if plen > target_k:
        bfs_parent = np.full(total, -2, dtype=np.int32)
        bfs_q = np.empty(total, dtype=np.int32)
        q_head = 0
        q_tail = 0
        for j in range(cols):
            if state[0, j] == 2:
                bfs_parent[j] = -1
                bfs_q[q_tail] = j
                q_tail += 1
        target_lin = br_r * cols + br_c
        found = False
        while q_head < q_tail:
            u = bfs_q[q_head]
            q_head += 1
            if u == target_lin:
                found = True
                break
            ur = u // cols
            uc = u - ur * cols
            for d in range(4):
                nr = ur
                nc = uc
                if d == 0:
                    nr = ur - 1
                    if nr < 0:
                        continue
                elif d == 1:
                    nr = ur + 1
                    if nr >= rows:
                        continue
                elif d == 2:
                    nc = uc - 1
                    if nc < 0:
                        if bc == BC_PERIODIC_X:
                            nc = cols - 1
                        else:
                            continue
                else:
                    nc = uc + 1
                    if nc >= cols:
                        if bc == BC_PERIODIC_X:
                            nc = 0
                        else:
                            continue
                if state[nr, nc] == 2:
                    v = nr * cols + nc
                    if bfs_parent[v] == -2:
                        bfs_parent[v] = u
                        bfs_q[q_tail] = v
                        q_tail += 1

        if found:
            plen = 0
            cur = target_lin
            while cur >= 0 and plen < total:
                path[plen] = cur
                plen += 1
                cur = bfs_parent[cur]

    # Mark backbone sites (ordered from row 0 downward if truncated)
    backbone_kept = 0
    if plen <= target_k:
        for i in range(plen):
            idx = path[i]
            pr = idx // cols
            pc = idx - pr * cols
            if not mask[pr, pc]:
                mask[pr, pc] = True
                backbone_kept += 1
        spanned = plen > 0
    else:
        # Shortest path still > target_k: keep target_k sites from row-0 end downward
        start = plen - 1
        for k in range(target_k):
            idx = path[start - k]
            pr = idx // cols
            pc = idx - pr * cols
            mask[pr, pc] = True
            backbone_kept += 1
        return mask, plen, False

    if backbone_kept == target_k:
        return mask, plen, spanned

    # 3. Expand outward from backbone over Phase-1 invaded sites ordered by invasion_time
    queued = np.zeros((rows, cols), dtype=np.bool_)
    heap_t = np.empty(total + 4, dtype=np.int32)
    heap_idx = np.empty(total + 4, dtype=np.int32)
    heap_size = 0

    for i in range(plen):
        idx = path[i]
        r = idx // cols
        c = idx - r * cols
        for d in range(4):
            nr = r
            nc = c
            if d == 0:
                nr = r - 1
                if nr < 0:
                    continue
            elif d == 1:
                nr = r + 1
                if nr >= rows:
                    continue
            elif d == 2:
                nc = c - 1
                if nc < 0:
                    if bc == BC_PERIODIC_X:
                        nc = cols - 1
                    else:
                        continue
            else:
                nc = c + 1
                if nc >= cols:
                    if bc == BC_PERIODIC_X:
                        nc = 0
                    else:
                        continue
            if state[nr, nc] == 2 and not mask[nr, nc] and not queued[nr, nc]:
                queued[nr, nc] = True
                heap_size = _min_heap_push(
                    heap_t,
                    heap_idx,
                    heap_size,
                    int(invasion_time[nr, nc]),
                    nr * cols + nc,
                )

    active = backbone_kept
    while active < target_k and heap_size > 0:
        _, idx, heap_size = _min_heap_pop(heap_t, heap_idx, heap_size)
        r = idx // cols
        c = idx - r * cols
        if mask[r, c]:
            continue
        mask[r, c] = True
        active += 1
        for d in range(4):
            nr = r
            nc = c
            if d == 0:
                nr = r - 1
                if nr < 0:
                    continue
            elif d == 1:
                nr = r + 1
                if nr >= rows:
                    continue
            elif d == 2:
                nc = c - 1
                if nc < 0:
                    if bc == BC_PERIODIC_X:
                        nc = cols - 1
                    else:
                        continue
            else:
                nc = c + 1
                if nc >= cols:
                    if bc == BC_PERIODIC_X:
                        nc = 0
                    else:
                        continue
            if state[nr, nc] == 2 and not mask[nr, nc] and not queued[nr, nc]:
                queued[nr, nc] = True
                heap_size = _min_heap_push(
                    heap_t,
                    heap_idx,
                    heap_size,
                    int(invasion_time[nr, nc]),
                    nr * cols + nc,
                )

    # Fallback if winning component had fewer than target_k invaded sites
    if active < target_k:
        rem_t = np.empty(total, dtype=np.int32)
        rem_idx = np.empty(total, dtype=np.int32)
        rem_n = 0
        for r in range(rows):
            for c in range(cols):
                if state[r, c] == 2 and not mask[r, c]:
                    rem_t[rem_n] = invasion_time[r, c]
                    rem_idx[rem_n] = r * cols + c
                    rem_n += 1
        order = np.argsort(rem_t[:rem_n])
        for i in range(rem_n):
            if active >= target_k:
                break
            idx = rem_idx[order[i]]
            r = idx // cols
            c = idx - r * cols
            mask[r, c] = True
            active += 1

    return mask, plen, spanned


@nb.njit(cache=True)
def extract_shortest_active_backbone(mask: np.ndarray) -> np.ndarray:
    """Extract a shortest 4-connected top-to-bottom path inside an active boolean mask."""
    rows, cols = mask.shape
    total = rows * cols
    backbone = np.zeros((rows, cols), dtype=np.bool_)
    if rows == 0 or cols == 0:
        return backbone

    bfs_parent = np.full(total, -2, dtype=np.int32)
    bfs_q = np.empty(total, dtype=np.int32)
    q_head = 0
    q_tail = 0
    for j in range(cols):
        if mask[0, j]:
            bfs_parent[j] = -1
            bfs_q[q_tail] = j
            q_tail += 1

    target_lin = -1
    while q_head < q_tail:
        u = bfs_q[q_head]
        q_head += 1
        ur = u // cols
        uc = u - ur * cols
        if ur == rows - 1:
            target_lin = u
            break
        for d in range(4):
            nr = ur
            nc = uc
            if d == 0:
                nr = ur - 1
                if nr < 0:
                    continue
            elif d == 1:
                nr = ur + 1
                if nr >= rows:
                    continue
            elif d == 2:
                nc = uc - 1
                if nc < 0:
                    continue
            else:
                nc = uc + 1
                if nc >= cols:
                    continue
            if mask[nr, nc]:
                v = nr * cols + nc
                if bfs_parent[v] == -2:
                    bfs_parent[v] = u
                    bfs_q[q_tail] = v
                    q_tail += 1

    if target_lin >= 0:
        cur = target_lin
        steps = 0
        while cur >= 0 and steps < total:
            cr = cur // cols
            cc = cur - cr * cols
            backbone[cr, cc] = True
            cur = bfs_parent[cur]
            steps += 1
    return backbone


@nb.njit(cache=True)
def box_count_df_numba(occupied: np.ndarray) -> float:
    """Fast full-grid dyadic box-counting OLS fractal dimension D_f on nonzero entries."""
    rows, cols = occupied.shape
    m = rows if rows < cols else cols
    side = 1
    while (side << 1) <= m:
        side <<= 1
    if side < 4:
        return 0.0

    hi = side // 2 if side >= 16 else side
    xs = np.empty(16, dtype=np.float64)
    ys = np.empty(16, dtype=np.float64)
    k = 0
    box_l = hi
    while box_l >= 1:
        nr = (rows + box_l - 1) // box_l
        nc = (cols + box_l - 1) // box_l
        cnt = 0
        for bx in range(nr):
            br = bx * box_l
            r_end = br + box_l
            if r_end > rows:
                r_end = rows
            for by in range(nc):
                bc_col = by * box_l
                c_end = bc_col + box_l
                if c_end > cols:
                    c_end = cols
                occ = False
                for rr in range(br, r_end):
                    for cc in range(bc_col, c_end):
                        if occupied[rr, cc]:
                            occ = True
                            break
                    if occ:
                        break
                if occ:
                    cnt += 1
        if cnt > 0:
            xs[k] = np.log(1.0 / float(box_l))
            ys[k] = np.log(float(cnt))
            k += 1
        if box_l == 1:
            break
        box_l //= 2

    if k < 2:
        return 0.0
    xm = 0.0
    ym = 0.0
    for i in range(k):
        xm += xs[i]
        ym += ys[i]
    xm /= float(k)
    ym /= float(k)
    sxx = 0.0
    sxy = 0.0
    for i in range(k):
        dx = xs[i] - xm
        dy = ys[i] - ym
        sxx += dx * dx
        sxy += dx * dy
    return float(sxy / sxx) if sxx > 0.0 else 0.0


def run_inertial_ip_breakthrough(
    weights: np.ndarray,
    inertia_force: float = 1.0,
    field_bias: float = DEFAULT_FIELD_BIAS,
    bc: int = BC_CLOSED,
    degree_repulsion: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, bool, int]:
    """Run unconstrained inertial invasion percolation until first bottom-row breakthrough."""
    w = np.ascontiguousarray(weights, dtype=np.float64)
    return _run_inertial_ip_core(
        w, float(inertia_force), float(field_bias), int(bc), -1, True, float(degree_repulsion), 0
    )


def generate_exact_k_ip_mask(
    weights: np.ndarray,
    target_k: int,
    inertia_force: float = 1.0,
    field_bias: float = DEFAULT_FIELD_BIAS,
    bc: int = BC_CLOSED,
    auto_orient: bool = True,
    degree_repulsion: float = 0.0,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Generate a binary mask with EXACTLY `target_k` True entries via inertial IP."""
    w_orig = np.asarray(weights, dtype=np.float64)
    if w_orig.ndim != 2:
        raise ValueError(f"weights must be 2D, got shape {w_orig.shape}")
    orig_rows, orig_cols = w_orig.shape
    total = orig_rows * orig_cols
    if target_k < 1 or target_k > total:
        raise ValueError(f"target_k={target_k} out of valid range [1, {total}]")

    transposed = auto_orient and (orig_rows > orig_cols)
    w_work = np.ascontiguousarray(w_orig.T if transposed else w_orig)
    rows, cols = w_work.shape
    rep_gamma = float(degree_repulsion)

    if target_k == total:
        mask = np.ones((orig_rows, orig_cols), dtype=bool)
        return mask, {
            "target_k": int(target_k),
            "actual_k": int(target_k),
            "transposed": bool(transposed),
            "breakthrough_mass": int(total),
            "percolated": True,
            "spanned": True,
            "regime": "full",
            "backbone_len": int(rows),
            "df_intrinsic": float(box_count_df_numba(mask)),
            "df_mask": float(box_count_df_numba(mask)),
            "degree_repulsion": rep_gamma,
        }

    # If target_k cannot possibly span even the shorter dimension, run direct K-step IP
    if target_k < rows:
        state, _, _, br_r, br_c, percolated, mass = _run_inertial_ip_core(
            w_work,
            float(inertia_force),
            float(field_bias),
            int(bc),
            int(target_k),
            False,
            rep_gamma,
            int(target_k),
        )
        mask_work = state == 2
        df_int = float(box_count_df_numba(mask_work))
        df_m = df_int
        regime = "subspanning"
        backbone_len = 0
        spanned = bool(percolated)
        br_mass = int(mass)
    else:
        # Phase 1: Breakthrough run to measure intrinsic cluster and breakthrough mass
        state, inv_time, parent_idx, br_r, br_c, percolated, br_mass = _run_inertial_ip_core(
            w_work,
            float(inertia_force),
            float(field_bias),
            int(bc),
            -1,
            True,
            rep_gamma,
            int(target_k),
        )
        df_int = float(box_count_df_numba(state == 2))

        if br_mass == target_k:
            mask_work = state == 2
            backbone_len = int(rows)
            spanned = bool(percolated)
            regime = "exact_breakthrough"
        elif br_mass < target_k:
            # High-f regime: multi-filament top-row re-nucleation until exact target_k
            state_k, _, _, _, _, percolated_k, _ = _run_inertial_ip_core(
                w_work,
                float(inertia_force),
                float(field_bias),
                int(bc),
                int(target_k),
                True,
                rep_gamma,
                int(target_k),
            )
            mask_work = state_k == 2
            backbone_len = int(rows)
            spanned = bool(percolated_k)
            regime = "multi_filament"
        else:
            # Low-f regime: prune over-budget cluster around spanning backbone
            mask_work, backbone_len, spanned = _extract_low_f_exact_k_mask(
                state,
                inv_time,
                parent_idx,
                int(br_r),
                int(br_c),
                int(target_k),
                int(bc),
            )
            regime = "pruned_backbone"

        df_m = float(box_count_df_numba(mask_work))

    mask = np.ascontiguousarray(mask_work.T if transposed else mask_work)
    actual_k = int(np.count_nonzero(mask))
    if actual_k != target_k:
        raise RuntimeError(f"Exact-K invariant violated: expected {target_k}, got {actual_k}")

    return mask, {
        "target_k": int(target_k),
        "actual_k": actual_k,
        "transposed": bool(transposed),
        "breakthrough_mass": int(br_mass),
        "percolated": bool(percolated),
        "spanned": bool(spanned),
        "regime": regime,
        "backbone_len": int(backbone_len),
        "df_intrinsic": df_int,
        "df_mask": df_m,
        "degree_repulsion": rep_gamma,
    }
