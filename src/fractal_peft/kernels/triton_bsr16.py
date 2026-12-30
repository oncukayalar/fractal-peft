"""Fused Triton 3.9 16x16 Block-Sparse Row (BSR-16) Tensor-Core kernels and adapters.

Implements zero-dense-workspace forward SpMM, lock-free transposed-BSR input-gradient
SpMM, and tile-streamed SDDMM weight-gradient kernels for block16 percolation masks.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_writable_triton_cache() -> None:
    """Redirect Triton's JIT cache to /tmp when ~/.triton/cache is read-only (e.g. sandbox/CI)."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    if "TRITON_CACHE_DIR" in os.environ:
        return
    default_cache = os.path.expanduser("~/.triton/cache")
    try:
        os.makedirs(default_cache, exist_ok=True)
        probe = tempfile.NamedTemporaryFile(dir=default_cache, prefix=".probe_", delete=True)
        probe.close()
    except OSError:
        os.environ["TRITON_CACHE_DIR"] = os.path.join(
            tempfile.gettempdir(), f"triton_cache_{os.getuid()}"
        )


_ensure_writable_triton_cache()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

TILE_SIZE = 16
TILE_ELEMS = TILE_SIZE * TILE_SIZE
_CPU_TILE_CHUNK = 128


@dataclass
class BSR16Topology:
    """Precomputed row-major and transposed BSR-B (B in {8, 16}) lookup buffers for lock-free SpMM/SDDMM."""

    h_blocks: int
    w_blocks: int
    k_tiles: int
    tile_rows: torch.Tensor
    tile_cols: torch.Tensor
    crow_offsets: torch.Tensor
    col_indices: torch.Tensor
    t_crow_offsets: torch.Tensor
    t_row_indices: torch.Tensor
    t_tile_perm: torch.Tensor
    tile_size: int = 16

    @property
    def device(self) -> torch.device:
        return self.tile_rows.device

    def to(self, device: torch.device | str) -> BSR16Topology:
        """Return a BSR16Topology with all index tensors moved to `device`."""
        target = torch.device(device)
        if (
            self.tile_rows.device == target
            and self.tile_cols.device == target
            and self.crow_offsets.device == target
            and self.col_indices.device == target
            and self.t_crow_offsets.device == target
            and self.t_row_indices.device == target
            and self.t_tile_perm.device == target
        ):
            return self
        return BSR16Topology(
            h_blocks=self.h_blocks,
            w_blocks=self.w_blocks,
            k_tiles=self.k_tiles,
            tile_rows=self.tile_rows.to(device=target),
            tile_cols=self.tile_cols.to(device=target),
            crow_offsets=self.crow_offsets.to(device=target),
            col_indices=self.col_indices.to(device=target),
            t_crow_offsets=self.t_crow_offsets.to(device=target),
            t_row_indices=self.t_row_indices.to(device=target),
            t_tile_perm=self.t_tile_perm.to(device=target),
            tile_size=self.tile_size,
        )

    def to_tile_mask_np(self) -> np.ndarray:
        """Reconstruct the 2D boolean `(H_b, W_b)` tile mask on CPU."""
        mask = np.zeros((self.h_blocks, self.w_blocks), dtype=bool)
        rows = self.tile_rows.detach().cpu().numpy()
        cols = self.tile_cols.detach().cpu().numpy()
        mask[rows, cols] = True
        return mask


def compile_bsr16_topology(
    tile_mask: np.ndarray | torch.Tensor,
    device: torch.device | str = "cpu",
    tile_size: int = 16,
) -> BSR16Topology:
    """Compile a 2D boolean `(H_b, W_b)` tile mask into row-major + transposed BSR-B indices."""
    if tile_size not in (8, 16):
        raise ValueError(f"tile_size must be 8 or 16, got {tile_size}")
    if isinstance(tile_mask, torch.Tensor):
        mask_np = tile_mask.detach().cpu().numpy().astype(bool, copy=False)
    else:
        mask_np = np.asarray(tile_mask, dtype=bool)

    if mask_np.ndim != 2:
        raise ValueError(f"tile_mask must be 2D (H_b, W_b), got shape {mask_np.shape}")
    h_blocks, w_blocks = int(mask_np.shape[0]), int(mask_np.shape[1])
    if h_blocks < 1 or w_blocks < 1:
        raise ValueError(f"tile_mask dimensions must be >= 1, got {(h_blocks, w_blocks)}")

    # np.flatnonzero on C-contiguous 2D array guarantees strict row-major (r_b, c_b) sorting
    mask_c = np.ascontiguousarray(mask_np)
    flat = np.flatnonzero(mask_c)
    k_tiles = int(flat.size)
    if k_tiles < 1:
        raise ValueError(
            f"tile_mask must contain at least 1 active {tile_size}x{tile_size} tile (K_b >= 1)"
        )

    rows_np = (flat // w_blocks).astype(np.int32)
    cols_np = (flat % w_blocks).astype(np.int32)

    row_counts = np.bincount(rows_np, minlength=h_blocks).astype(np.int32)
    crow_np = np.empty(h_blocks + 1, dtype=np.int32)
    crow_np[0] = 0
    np.cumsum(row_counts, dtype=np.int32, out=crow_np[1:])

    # Stable argsort on cols_np groups by c_b while preserving ascending r_b within each column
    perm_np = np.argsort(cols_np, kind="stable").astype(np.int32)
    cols_sorted = cols_np[perm_np]
    t_rows_np = rows_np[perm_np].astype(np.int32, copy=False)

    col_counts = np.bincount(cols_sorted, minlength=w_blocks).astype(np.int32)
    t_crow_np = np.empty(w_blocks + 1, dtype=np.int32)
    t_crow_np[0] = 0
    np.cumsum(col_counts, dtype=np.int32, out=t_crow_np[1:])

    target_dev = torch.device(device)
    tile_rows = torch.from_numpy(rows_np).to(device=target_dev, dtype=torch.int32).contiguous()
    tile_cols = torch.from_numpy(cols_np).to(device=target_dev, dtype=torch.int32).contiguous()
    crow_offsets = torch.from_numpy(crow_np).to(device=target_dev, dtype=torch.int32).contiguous()
    col_indices = tile_cols.clone()
    t_crow_offsets = (
        torch.from_numpy(t_crow_np).to(device=target_dev, dtype=torch.int32).contiguous()
    )
    t_row_indices = (
        torch.from_numpy(t_rows_np).to(device=target_dev, dtype=torch.int32).contiguous()
    )
    t_tile_perm = torch.from_numpy(perm_np).to(device=target_dev, dtype=torch.int32).contiguous()

    return BSR16Topology(
        h_blocks=h_blocks,
        w_blocks=w_blocks,
        k_tiles=k_tiles,
        tile_rows=tile_rows,
        tile_cols=tile_cols,
        crow_offsets=crow_offsets,
        col_indices=col_indices,
        t_crow_offsets=t_crow_offsets,
        t_row_indices=t_row_indices,
        t_tile_perm=t_tile_perm,
        tile_size=tile_size,
    )


@triton.jit
def _bsr16_spmm_fwd_kernel(
    x_ptr,
    tiles_ptr,
    crow_ptr,
    col_ptr,
    y_ptr,
    M,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused BSR-16 forward SpMM: Y = X @ S.T over grid (cdiv(M, BLOCK_M), H_b)."""
    pid_m = tl.program_id(0)
    r_b = tl.program_id(1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_16 = tl.arange(0, 16).to(tl.int64)

    row_start = tl.load(crow_ptr + r_b)
    row_end = tl.load(crow_ptr + r_b + 1)

    acc = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

    for idx in range(row_start, row_end):
        c_b = tl.load(col_ptr + idx).to(tl.int64)
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (c_b * 16 + offs_16[None, :]) * stride_xk
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

        w_ptrs = tiles_ptr + idx.to(tl.int64) * 256 + offs_16[:, None] * 16 + offs_16[None, :]
        w_tile = tl.load(w_ptrs)

        if IS_FP32:
            acc = tl.dot(
                x_tile.to(tl.float32),
                tl.trans(w_tile.to(tl.float32)),
                acc=acc,
                input_precision="ieee",
            )
        else:
            acc = tl.dot(
                x_tile,
                tl.trans(w_tile.to(x_tile.dtype)),
                acc=acc,
            )

    y_ptrs = (
        y_ptr + offs_m[:, None] * stride_ym + (r_b.to(tl.int64) * 16 + offs_16[None, :]) * stride_yn
    )
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _bsr16_spmm_bwd_dx_kernel(
    dy_ptr,
    tiles_ptr,
    t_crow_ptr,
    t_row_ptr,
    t_perm_ptr,
    dx_ptr,
    M,
    stride_dym,
    stride_dyn,
    stride_dxm,
    stride_dxk,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Lock-free transposed BSR-16 backward SpMM: dX = dY @ S over grid (cdiv(M, BLOCK_M), W_b)."""
    pid_m = tl.program_id(0)
    c_b = tl.program_id(1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_16 = tl.arange(0, 16).to(tl.int64)

    col_start = tl.load(t_crow_ptr + c_b)
    col_end = tl.load(t_crow_ptr + c_b + 1)

    acc = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

    for j in range(col_start, col_end):
        r_b = tl.load(t_row_ptr + j).to(tl.int64)
        tile_idx = tl.load(t_perm_ptr + j).to(tl.int64)

        dy_ptrs = dy_ptr + offs_m[:, None] * stride_dym + (r_b * 16 + offs_16[None, :]) * stride_dyn
        dy_tile = tl.load(dy_ptrs, mask=mask_m[:, None], other=0.0)

        # Load w_tile in (16_in, 16_out) transposed view and transpose in SRAM -> (16_out, 16_in)
        w_t_ptrs = tiles_ptr + tile_idx * 256 + offs_16[None, :] * 16 + offs_16[:, None]
        w_tile_t = tl.load(w_t_ptrs)
        w_tile = tl.trans(w_tile_t)

        if IS_FP32:
            acc = tl.dot(
                dy_tile.to(tl.float32),
                w_tile.to(tl.float32),
                acc=acc,
                input_precision="ieee",
            )
        else:
            acc = tl.dot(
                dy_tile,
                w_tile.to(dy_tile.dtype),
                acc=acc,
            )

    dx_ptrs = (
        dx_ptr
        + offs_m[:, None] * stride_dxm
        + (c_b.to(tl.int64) * 16 + offs_16[None, :]) * stride_dxk
    )
    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _bsr16_sddmm_bwd_dw_kernel(
    dy_ptr,
    x_ptr,
    tile_rows_ptr,
    tile_cols_ptr,
    dtiles_ptr,
    M,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xk,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused BSR-16 SDDMM weight gradient: dTiles[b] = dY[:, r_b].T @ X[:, c_b] over grid (K_b,)."""
    b = tl.program_id(0).to(tl.int64)
    r_b = tl.load(tile_rows_ptr + b).to(tl.int64)
    c_b = tl.load(tile_cols_ptr + b).to(tl.int64)

    offs_16 = tl.arange(0, 16).to(tl.int64)
    acc = tl.zeros((16, 16), dtype=tl.float32)

    num_m_blocks = tl.cdiv(M, BLOCK_M)
    for m_blk in range(0, num_m_blocks):
        offs_m = (m_blk * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < M

        dy_ptrs = dy_ptr + offs_m[:, None] * stride_dym + (r_b * 16 + offs_16[None, :]) * stride_dyn
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (c_b * 16 + offs_16[None, :]) * stride_xk

        dy_tile = tl.load(dy_ptrs, mask=mask_m[:, None], other=0.0)
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

        if IS_FP32:
            acc = tl.dot(
                tl.trans(dy_tile.to(tl.float32)),
                x_tile.to(tl.float32),
                acc=acc,
                input_precision="ieee",
            )
        else:
            acc = tl.dot(
                tl.trans(dy_tile),
                x_tile.to(dy_tile.dtype),
                acc=acc,
            )

    dt_ptrs = dtiles_ptr + b * 256 + offs_16[:, None] * 16 + offs_16[None, :]
    tl.store(dt_ptrs, acc.to(dtiles_ptr.dtype.element_ty))


@triton.jit
def _bsr8_spmm_fwd_kernel(
    x_ptr,
    tiles_ptr,
    crow_ptr,
    col_ptr,
    y_ptr,
    M,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused 2-tile-packed Tensor-Core BSR-8 forward SpMM: Y = X @ S.T over grid (cdiv(M, BLOCK_M), H_b)."""
    pid_m = tl.program_id(0)
    r_b = tl.program_id(1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_16 = tl.arange(0, 16).to(tl.int64)
    is_second = offs_16 >= 8
    sub_8 = offs_16 % 8
    row_valid = offs_16 < 8

    row_start = tl.load(crow_ptr + r_b)
    row_end = tl.load(crow_ptr + r_b + 1)

    acc = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

    for idx in range(row_start, row_end, 2):
        has_1 = (idx + 1) < row_end
        c_b0 = tl.load(col_ptr + idx).to(tl.int64)
        c_b1 = tl.load(col_ptr + idx + 1, mask=has_1, other=0).to(tl.int64)

        x_cols = tl.where(is_second, c_b1 * 8 + sub_8, c_b0 * 8 + sub_8)
        col_valid = tl.where(is_second, has_1, True)
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + x_cols[None, :] * stride_xk
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & col_valid[None, :], other=0.0)

        t_idx = tl.where(is_second, (idx + 1).to(tl.int64), idx.to(tl.int64))
        w_ptrs = tiles_ptr + t_idx[None, :] * 64 + sub_8[:, None] * 8 + sub_8[None, :]
        w_tile = tl.load(w_ptrs, mask=row_valid[:, None] & col_valid[None, :], other=0.0)

        if IS_FP32:
            acc = tl.dot(
                x_tile.to(tl.float32),
                tl.trans(w_tile.to(tl.float32)),
                acc=acc,
                input_precision="ieee",
            )
        else:
            acc = tl.dot(
                x_tile,
                tl.trans(w_tile.to(x_tile.dtype)),
                acc=acc,
            )

    y_cols = r_b.to(tl.int64) * 8 + sub_8
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + y_cols[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & row_valid[None, :])


@triton.jit
def _bsr8_spmm_bwd_dx_kernel(
    dy_ptr,
    tiles_ptr,
    t_crow_ptr,
    t_row_ptr,
    t_perm_ptr,
    dx_ptr,
    M,
    stride_dym,
    stride_dyn,
    stride_dxm,
    stride_dxk,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Lock-free 2-tile-packed Tensor-Core BSR-8 backward SpMM: dX = dY @ S over grid (cdiv(M, BLOCK_M), W_b)."""
    pid_m = tl.program_id(0)
    c_b = tl.program_id(1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_16 = tl.arange(0, 16).to(tl.int64)
    is_second = offs_16 >= 8
    sub_8 = offs_16 % 8
    col_valid = offs_16 < 8

    col_start = tl.load(t_crow_ptr + c_b)
    col_end = tl.load(t_crow_ptr + c_b + 1)

    acc = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

    for j in range(col_start, col_end, 2):
        has_1 = (j + 1) < col_end
        r_b0 = tl.load(t_row_ptr + j).to(tl.int64)
        r_b1 = tl.load(t_row_ptr + j + 1, mask=has_1, other=0).to(tl.int64)
        t_idx0 = tl.load(t_perm_ptr + j).to(tl.int64)
        t_idx1 = tl.load(t_perm_ptr + j + 1, mask=has_1, other=0).to(tl.int64)

        dy_cols = tl.where(is_second, r_b1 * 8 + sub_8, r_b0 * 8 + sub_8)
        pair_valid = tl.where(is_second, has_1, True)
        dy_ptrs = dy_ptr + offs_m[:, None] * stride_dym + dy_cols[None, :] * stride_dyn
        dy_tile = tl.load(dy_ptrs, mask=mask_m[:, None] & pair_valid[None, :], other=0.0)

        t_src = tl.where(is_second, t_idx1, t_idx0)
        w_ptrs = tiles_ptr + t_src[:, None] * 64 + sub_8[:, None] * 8 + sub_8[None, :]
        w_tile = tl.load(w_ptrs, mask=pair_valid[:, None] & col_valid[None, :], other=0.0)

        if IS_FP32:
            acc = tl.dot(
                dy_tile.to(tl.float32),
                w_tile.to(tl.float32),
                acc=acc,
                input_precision="ieee",
            )
        else:
            acc = tl.dot(
                dy_tile,
                w_tile.to(dy_tile.dtype),
                acc=acc,
            )

    dx_cols = c_b.to(tl.int64) * 8 + sub_8
    dx_ptrs = dx_ptr + offs_m[:, None] * stride_dxm + dx_cols[None, :] * stride_dxk
    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & col_valid[None, :])


@triton.jit
def _bsr8_sddmm_bwd_dw_kernel(
    dy_ptr,
    x_ptr,
    tile_rows_ptr,
    tile_cols_ptr,
    dtiles_ptr,
    M,
    K_b,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xk,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused 2-tile-packed Tensor-Core BSR-8 SDDMM: dTiles[b0,b1] over grid (cdiv(K_b, 2),)."""
    pid = tl.program_id(0).to(tl.int64)
    b0 = pid * 2
    b1 = b0 + 1
    has_1 = b1 < K_b

    r_b0 = tl.load(tile_rows_ptr + b0).to(tl.int64)
    c_b0 = tl.load(tile_cols_ptr + b0).to(tl.int64)
    r_b1 = tl.load(tile_rows_ptr + b1, mask=has_1, other=0).to(tl.int64)
    c_b1 = tl.load(tile_cols_ptr + b1, mask=has_1, other=0).to(tl.int64)

    offs_16 = tl.arange(0, 16).to(tl.int64)
    is_second = offs_16 >= 8
    sub_8 = offs_16 % 8
    dy_cols = tl.where(is_second, r_b1 * 8 + sub_8, r_b0 * 8 + sub_8)
    x_cols = tl.where(is_second, c_b1 * 8 + sub_8, c_b0 * 8 + sub_8)
    pair_valid = tl.where(is_second, has_1, True)

    acc = tl.zeros((16, 16), dtype=tl.float32)

    num_m_blocks = tl.cdiv(M, BLOCK_M)
    for m_blk in range(0, num_m_blocks):
        offs_m = (m_blk * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_mx = (offs_m < M)[:, None] & pair_valid[None, :]

        dy_ptrs = dy_ptr + offs_m[:, None] * stride_dym + dy_cols[None, :] * stride_dyn
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + x_cols[None, :] * stride_xk

        dy_tile = tl.load(dy_ptrs, mask=mask_mx, other=0.0)
        x_tile = tl.load(x_ptrs, mask=mask_mx, other=0.0)

        if IS_FP32:
            acc = tl.dot(
                tl.trans(dy_tile.to(tl.float32)),
                x_tile.to(tl.float32),
                acc=acc,
                input_precision="ieee",
            )
        else:
            acc = tl.dot(
                tl.trans(dy_tile),
                x_tile.to(dy_tile.dtype),
                acc=acc,
            )

    diag_0 = (~is_second[:, None]) & (~is_second[None, :])
    diag_1 = is_second[:, None] & is_second[None, :] & has_1
    store_mask = diag_0 | diag_1
    dst_b = tl.where(is_second[:, None], b1, b0)
    dt_ptrs = dtiles_ptr + dst_b * 64 + sub_8[:, None] * 8 + sub_8[None, :]
    tl.store(dt_ptrs, acc.to(dtiles_ptr.dtype.element_ty), mask=store_mask)


def _bsr16_forward_fallback(
    x_2d: torch.Tensor,
    tile_values: torch.Tensor,
    topology: BSR16Topology,
) -> torch.Tensor:
    """CPU / FP64 fallback computing Y = X @ S.T via chunked tile gather-BMM without dense S."""
    t_sz = topology.tile_size
    m_rows = int(x_2d.shape[0])
    d_out = t_sz * topology.h_blocks
    if m_rows == 0:
        return x_2d.new_zeros((0, d_out))

    acc_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    use_low_prec_weights = x_2d.dtype in (torch.bfloat16, torch.float16)

    x_blk = x_2d.view(m_rows, topology.w_blocks, t_sz)
    y_acc = torch.zeros((topology.h_blocks, m_rows, t_sz), device=x_2d.device, dtype=acc_dtype)

    for s in range(0, topology.k_tiles, _CPU_TILE_CHUNK):
        e = min(s + _CPU_TILE_CHUNK, topology.k_tiles)
        rows_c = topology.tile_rows[s:e].to(dtype=torch.long)
        cols_c = topology.tile_cols[s:e].to(dtype=torch.long)

        x_g = x_blk[:, cols_c, :].permute(1, 0, 2).to(dtype=acc_dtype)
        w_c = tile_values[s:e]
        if use_low_prec_weights:
            w_c = w_c.to(dtype=x_2d.dtype)
        w_c_t = w_c.to(dtype=acc_dtype).transpose(1, 2)

        prod = torch.bmm(x_g, w_c_t)
        y_acc.index_add_(0, rows_c, prod)

    return y_acc.permute(1, 0, 2).reshape(m_rows, d_out).to(dtype=x_2d.dtype)


def _bsr16_backward_fallback(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    tile_values: torch.Tensor,
    topology: BSR16Topology,
    need_dx: bool,
    need_dtiles: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """CPU / FP64 backward fallback computing (dX, dTiles) without allocating dense (d_out, d_in)."""
    t_sz = topology.tile_size
    m_rows = int(x_2d.shape[0])
    d_in = t_sz * topology.w_blocks
    if m_rows == 0:
        dx = x_2d.new_zeros((0, d_in)) if need_dx else None
        dtiles = torch.zeros_like(tile_values) if need_dtiles else None
        return dx, dtiles

    acc_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    use_low_prec_weights = x_2d.dtype in (torch.bfloat16, torch.float16)

    x_blk = x_2d.view(m_rows, topology.w_blocks, t_sz)
    dy_blk = dy_2d.view(m_rows, topology.h_blocks, t_sz)

    dx_acc = (
        torch.zeros((topology.w_blocks, m_rows, t_sz), device=x_2d.device, dtype=acc_dtype)
        if need_dx
        else None
    )
    dtiles = (
        torch.empty(
            (topology.k_tiles, t_sz, t_sz), device=tile_values.device, dtype=tile_values.dtype
        )
        if need_dtiles
        else None
    )

    for s in range(0, topology.k_tiles, _CPU_TILE_CHUNK):
        e = min(s + _CPU_TILE_CHUNK, topology.k_tiles)
        rows_c = topology.tile_rows[s:e].to(dtype=torch.long)
        cols_c = topology.tile_cols[s:e].to(dtype=torch.long)
        dy_sel = dy_blk[:, rows_c, :]  # (M, C, 16_out)

        if dx_acc is not None:
            dy_g = dy_sel.permute(1, 0, 2).to(dtype=acc_dtype)  # (C, M, 16_out)
            w_c = tile_values[s:e]
            if use_low_prec_weights:
                w_c = w_c.to(dtype=x_2d.dtype)
            prod_dx = torch.bmm(dy_g, w_c.to(dtype=acc_dtype))  # (C, M, 16_in)
            dx_acc.index_add_(0, cols_c, prod_dx)

        if dtiles is not None:
            dy_t = dy_sel.permute(1, 2, 0).to(dtype=acc_dtype)  # (C, 16_out, M)
            x_g = x_blk[:, cols_c, :].permute(1, 0, 2).to(dtype=acc_dtype)  # (C, M, 16_in)
            dtiles[s:e] = torch.bmm(dy_t, x_g).to(dtype=tile_values.dtype)

    dx_2d = (
        dx_acc.permute(1, 0, 2).reshape(m_rows, d_in).to(dtype=x_2d.dtype)
        if dx_acc is not None
        else None
    )
    return dx_2d, dtiles


class _BSR16LinearFn(torch.autograd.Function):
    """Autograd Function binding fused Triton 3.9 BSR-16 / BSR-8 forward, dx, and d_tiles kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        tile_values: torch.Tensor,
        topology: BSR16Topology,
    ) -> torch.Tensor:
        t_sz = topology.tile_size
        d_in = t_sz * topology.w_blocks
        d_out = t_sz * topology.h_blocks
        orig_shape = x.shape
        batch_shape = orig_shape[:-1]

        x_2d = x.reshape(-1, d_in).contiguous()
        tiles_c = tile_values.contiguous()
        topo = topology.to(x.device)

        m_rows = int(x_2d.shape[0])
        use_triton = x_2d.is_cuda and x_2d.dtype in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        )

        ctx.save_for_backward(x_2d, tiles_c)
        ctx.topology = topo
        ctx.orig_shape = orig_shape
        ctx.use_triton = use_triton

        if m_rows == 0:
            return x_2d.new_zeros((*batch_shape, d_out))

        if not use_triton:
            y_2d = _bsr16_forward_fallback(x_2d, tiles_c, topo)
            return y_2d.reshape(*batch_shape, d_out)

        y_2d = torch.empty((m_rows, d_out), device=x_2d.device, dtype=x_2d.dtype)
        block_m = 32 if m_rows <= 32 else 64
        is_fp32 = x_2d.dtype == torch.float32
        grid = (triton.cdiv(m_rows, block_m), topo.h_blocks)

        fwd_kernel = _bsr8_spmm_fwd_kernel if t_sz == 8 else _bsr16_spmm_fwd_kernel
        fwd_kernel[grid](
            x_2d,
            tiles_c,
            topo.crow_offsets,
            topo.col_indices,
            y_2d,
            m_rows,
            x_2d.stride(0),
            x_2d.stride(1),
            y_2d.stride(0),
            y_2d.stride(1),
            IS_FP32=is_fp32,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=2,
        )
        return y_2d.reshape(*batch_shape, d_out)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x_2d, tiles_c = ctx.saved_tensors
        topo: BSR16Topology = ctx.topology
        orig_shape: torch.Size = ctx.orig_shape
        use_triton: bool = ctx.use_triton

        need_dx = bool(ctx.needs_input_grad[0])
        need_dtiles = bool(ctx.needs_input_grad[1])
        if not need_dx and not need_dtiles:
            return None, None, None

        t_sz = topo.tile_size
        d_in = t_sz * topo.w_blocks
        d_out = t_sz * topo.h_blocks
        m_rows = int(x_2d.shape[0])

        if m_rows == 0:
            dx = torch.zeros(orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
            dtiles = torch.zeros_like(tiles_c) if need_dtiles else None
            return dx, dtiles, None

        dy_2d = grad_output.reshape(-1, d_out)
        if dy_2d.dtype != x_2d.dtype:
            dy_2d = dy_2d.to(dtype=x_2d.dtype)
        dy_2d = dy_2d.contiguous()

        if not use_triton:
            dx_2d, dtiles = _bsr16_backward_fallback(
                dy_2d, x_2d, tiles_c, topo, need_dx=need_dx, need_dtiles=need_dtiles
            )
            dx = dx_2d.reshape(orig_shape) if dx_2d is not None else None
            return dx, dtiles, None

        is_fp32 = x_2d.dtype == torch.float32
        dx: torch.Tensor | None = None
        dtiles: torch.Tensor | None = None

        if need_dx:
            dx_2d = torch.empty((m_rows, d_in), device=x_2d.device, dtype=x_2d.dtype)
            block_m_dx = 32 if m_rows <= 32 else 64
            grid_dx = (triton.cdiv(m_rows, block_m_dx), topo.w_blocks)
            bwd_dx_kernel = _bsr8_spmm_bwd_dx_kernel if t_sz == 8 else _bsr16_spmm_bwd_dx_kernel
            bwd_dx_kernel[grid_dx](
                dy_2d,
                tiles_c,
                topo.t_crow_offsets,
                topo.t_row_indices,
                topo.t_tile_perm,
                dx_2d,
                m_rows,
                dy_2d.stride(0),
                dy_2d.stride(1),
                dx_2d.stride(0),
                dx_2d.stride(1),
                IS_FP32=is_fp32,
                BLOCK_M=block_m_dx,
                num_warps=4,
                num_stages=2,
            )
            dx = dx_2d.reshape(orig_shape)

        if need_dtiles:
            dtiles = torch.empty(
                (topo.k_tiles, t_sz, t_sz), device=tiles_c.device, dtype=tiles_c.dtype
            )
            block_m_dw = 64
            if t_sz == 8:
                grid_dw = (triton.cdiv(topo.k_tiles, 2),)
                _bsr8_sddmm_bwd_dw_kernel[grid_dw](
                    dy_2d,
                    x_2d,
                    topo.tile_rows,
                    topo.tile_cols,
                    dtiles,
                    m_rows,
                    topo.k_tiles,
                    dy_2d.stride(0),
                    dy_2d.stride(1),
                    x_2d.stride(0),
                    x_2d.stride(1),
                    IS_FP32=is_fp32,
                    BLOCK_M=block_m_dw,
                    num_warps=4,
                    num_stages=2,
                )
            else:
                grid_dw = (topo.k_tiles,)
                _bsr16_sddmm_bwd_dw_kernel[grid_dw](
                    dy_2d,
                    x_2d,
                    topo.tile_rows,
                    topo.tile_cols,
                    dtiles,
                    m_rows,
                    dy_2d.stride(0),
                    dy_2d.stride(1),
                    x_2d.stride(0),
                    x_2d.stride(1),
                    IS_FP32=is_fp32,
                    BLOCK_M=block_m_dw,
                    num_warps=4,
                    num_stages=2,
                )

        return dx, dtiles, None


def bsr16_linear(
    x: torch.Tensor,
    tile_values: torch.Tensor,
    topology: BSR16Topology,
) -> torch.Tensor:
    """Compute block-sparse linear projection `Y = X @ S.T` without materializing `(d_out, d_in)`."""
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    t_sz = topology.tile_size
    expected_in = t_sz * topology.w_blocks
    if int(x.shape[-1]) != expected_in:
        raise ValueError(
            f"x.shape[-1]={int(x.shape[-1])} does not match {t_sz} * w_blocks={expected_in}"
        )
    if tile_values.ndim != 3 or tuple(tile_values.shape) != (topology.k_tiles, t_sz, t_sz):
        raise ValueError(
            f"tile_values must have shape ({topology.k_tiles}, {t_sz}, {t_sz}), "
            f"got {tuple(tile_values.shape)}"
        )
    if x.device != tile_values.device:
        raise ValueError(
            f"x.device ({x.device}) and tile_values.device ({tile_values.device}) must match"
        )
    if x.dtype not in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        raise TypeError(f"Unsupported activation dtype {x.dtype}")
    if tile_values.dtype not in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        raise TypeError(f"Unsupported tile_values dtype {tile_values.dtype}")

    out: torch.Tensor = _BSR16LinearFn.apply(x, tile_values, topology)
    return out


def _infer_module_device(module: nn.Module) -> torch.device:
    """Infer target device from the first parameter or buffer of `module` (fallback `cpu`)."""
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return torch.device("cpu")


def _normalize_tile_mask(
    tile_mask: np.ndarray | torch.Tensor,
    h_blocks: int,
    w_blocks: int,
    tile_size: int = 16,
) -> np.ndarray:
    """Validate `(H_b, W_b)` tile mask (or extract from a block-aligned `(B*H_b, B*W_b)` mask)."""
    if isinstance(tile_mask, torch.Tensor):
        arr = tile_mask.detach().cpu().numpy().astype(bool, copy=False)
    else:
        arr = np.asarray(tile_mask, dtype=bool)

    if arr.shape == (h_blocks, w_blocks):
        return arr

    d_out, d_in = tile_size * h_blocks, tile_size * w_blocks
    if arr.shape == (d_out, d_in):
        blocks = arr.reshape(h_blocks, tile_size, w_blocks, tile_size)
        if not np.array_equal(blocks, np.broadcast_to(blocks[:, :1, :, :1], blocks.shape)):
            raise ValueError(
                f"Element mask of shape {(d_out, d_in)} is not constant on {tile_size}x{tile_size} tiles"
            )
        return blocks[:, 0, :, 0].copy()

    raise ValueError(
        f"tile_mask shape {arr.shape} must match (H_b, W_b)={(h_blocks, w_blocks)} "
        f"(or block{tile_size}-constant {(d_out, d_in)})"
    )


def _validate_frozen_linear_base(base: nn.Module, tile_size: int = 16) -> tuple[int, int]:
    """Validate linear-like `base` (`nn.Linear` or 4-bit quantized linear) and freeze its params."""
    if tile_size not in (8, 16):
        raise ValueError(f"tile_size must be 8 or 16, got {tile_size}")
    if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
        raise TypeError(
            f"base module {type(base).__name__} must expose 'in_features' and 'out_features'"
        )
    d_out = int(base.out_features)
    d_in = int(base.in_features)
    if d_out < tile_size or d_in < tile_size or d_out % tile_size != 0 or d_in % tile_size != 0:
        raise ValueError(
            f"BSR-{tile_size} adapters require (out_features, in_features) divisible by {tile_size}, "
            f"got ({d_out}, {d_in})"
        )
    for p in base.parameters():
        p.requires_grad_(False)
    return d_out, d_in


class BSRSparseLinear(nn.Module):
    """Decoupled additive BSR-16 / BSR-8 sparse PEFT adapter compatible with bf16/fp32 and 4-bit bases."""

    tile_rows: torch.Tensor
    tile_cols: torch.Tensor
    crow_offsets: torch.Tensor
    col_indices: torch.Tensor
    t_crow_offsets: torch.Tensor
    t_row_indices: torch.Tensor
    t_tile_perm: torch.Tensor

    def __init__(
        self,
        base: nn.Module,
        tile_mask: np.ndarray | torch.Tensor,
        mask_info: dict[str, Any] | None = None,
        tile_size: int = 16,
    ) -> None:
        super().__init__()
        self.base = base
        self.tile_size = int(tile_size)
        self.d_out, self.d_in = _validate_frozen_linear_base(base, tile_size=self.tile_size)
        self.h_blocks = self.d_out // self.tile_size
        self.w_blocks = self.d_in // self.tile_size

        device = _infer_module_device(base)
        norm_mask = _normalize_tile_mask(
            tile_mask, self.h_blocks, self.w_blocks, tile_size=self.tile_size
        )
        topo = compile_bsr16_topology(norm_mask, device=device, tile_size=self.tile_size)
        self.k_tiles = topo.k_tiles

        self.register_buffer("tile_rows", topo.tile_rows)
        self.register_buffer("tile_cols", topo.tile_cols)
        self.register_buffer("crow_offsets", topo.crow_offsets)
        self.register_buffer("col_indices", topo.col_indices)
        self.register_buffer("t_crow_offsets", topo.t_crow_offsets)
        self.register_buffer("t_row_indices", topo.t_row_indices)
        self.register_buffer("t_tile_perm", topo.t_tile_perm)

        self.tile_values = nn.Parameter(
            torch.zeros(
                (self.k_tiles, self.tile_size, self.tile_size), device=device, dtype=torch.float32
            )
        )
        self.mask_info = dict(mask_info or {})

    def _get_topology(self) -> BSR16Topology:
        topo = BSR16Topology(
            h_blocks=self.h_blocks,
            w_blocks=self.w_blocks,
            k_tiles=self.k_tiles,
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
            crow_offsets=self.crow_offsets,
            col_indices=self.col_indices,
            t_crow_offsets=self.t_crow_offsets,
            t_row_indices=self.t_row_indices,
            t_tile_perm=self.t_tile_perm,
            tile_size=self.tile_size,
        )
        if topo.device != self.tile_values.device:
            return topo.to(self.tile_values.device)
        return topo

    def tile_mask_2d(self) -> torch.Tensor:
        """Return `(H_b, W_b)` boolean tile mask on the adapter's current device."""
        mask = torch.zeros(
            (self.h_blocks, self.w_blocks),
            device=self.tile_rows.device,
            dtype=torch.bool,
        )
        mask[self.tile_rows.long(), self.tile_cols.long()] = True
        return mask

    def mask_2d(self) -> torch.Tensor:
        """Return expanded `(d_out, d_in)` boolean mask on the adapter's current device."""
        tmask = self.tile_mask_2d()
        return (
            tmask[:, None, :, None]
            .expand(self.h_blocks, self.tile_size, self.w_blocks, self.tile_size)
            .reshape(self.d_out, self.d_in)
        )

    def delta_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize dense `(d_out, d_in)` delta weight (only when explicitly requested)."""
        zeros = torch.zeros(
            (self.h_blocks, self.w_blocks, self.tile_size, self.tile_size),
            device=self.tile_values.device,
            dtype=dtype,
        )
        rows = self.tile_rows.to(device=self.tile_values.device, dtype=torch.long)
        cols = self.tile_cols.to(device=self.tile_values.device, dtype=torch.long)
        blocks = zeros.index_put((rows, cols), self.tile_values.to(dtype=dtype))
        return blocks.permute(0, 2, 1, 3).reshape(self.d_out, self.d_in)

    @torch.no_grad()
    def add_delta_inplace_(self, weight_2d: torch.Tensor) -> torch.Tensor:
        """Add active `BxB` tiles directly into `weight_2d` without allocating `(d_out, d_in)`."""
        if tuple(weight_2d.shape) != (self.d_out, self.d_in):
            raise ValueError(
                f"weight_2d shape {tuple(weight_2d.shape)} != ({self.d_out}, {self.d_in})"
            )
        w_view = weight_2d.view(
            self.h_blocks, self.tile_size, self.w_blocks, self.tile_size
        ).permute(0, 2, 1, 3)
        rows = self.tile_rows.to(device=weight_2d.device, dtype=torch.long)
        cols = self.tile_cols.to(device=weight_2d.device, dtype=torch.long)
        vals = self.tile_values.detach().to(device=weight_2d.device, dtype=weight_2d.dtype)
        w_view.index_put_((rows, cols), vals, accumulate=True)
        return weight_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        bsr_out = bsr16_linear(x, self.tile_values, self._get_topology())
        return base_out + bsr_out.to(dtype=base_out.dtype)


class HybridBSRLoRALinear(nn.Module):
    """Decoupled additive `Base(x) + LoRA(x) + BSR(x)` hybrid PEFT adapter (`tile_size in {8, 16}`)."""

    tile_rows: torch.Tensor
    tile_cols: torch.Tensor
    crow_offsets: torch.Tensor
    col_indices: torch.Tensor
    t_crow_offsets: torch.Tensor
    t_row_indices: torch.Tensor
    t_tile_perm: torch.Tensor

    def __init__(
        self,
        base: nn.Module,
        lora_rank: int,
        tile_mask: np.ndarray | torch.Tensor,
        mask_info: dict[str, Any] | None = None,
        alpha: float | None = None,
        tile_size: int = 16,
    ) -> None:
        super().__init__()
        self.base = base
        self.tile_size = int(tile_size)
        self.d_out, self.d_in = _validate_frozen_linear_base(base, tile_size=self.tile_size)
        self.h_blocks = self.d_out // self.tile_size
        self.w_blocks = self.d_in // self.tile_size

        self.lora_rank = int(lora_rank)
        if self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
        self.alpha = float(self.lora_rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.lora_rank)

        device = _infer_module_device(base)
        norm_mask = _normalize_tile_mask(
            tile_mask, self.h_blocks, self.w_blocks, tile_size=self.tile_size
        )
        topo = compile_bsr16_topology(norm_mask, device=device, tile_size=self.tile_size)
        self.k_tiles = topo.k_tiles

        self.lora_A = nn.Parameter(
            torch.empty((self.lora_rank, self.d_in), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.d_out, self.lora_rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.register_buffer("tile_rows", topo.tile_rows)
        self.register_buffer("tile_cols", topo.tile_cols)
        self.register_buffer("crow_offsets", topo.crow_offsets)
        self.register_buffer("col_indices", topo.col_indices)
        self.register_buffer("t_crow_offsets", topo.t_crow_offsets)
        self.register_buffer("t_row_indices", topo.t_row_indices)
        self.register_buffer("t_tile_perm", topo.t_tile_perm)

        self.tile_values = nn.Parameter(
            torch.zeros(
                (self.k_tiles, self.tile_size, self.tile_size), device=device, dtype=torch.float32
            )
        )
        self.mask_info = dict(mask_info or {})

    def _get_topology(self) -> BSR16Topology:
        topo = BSR16Topology(
            h_blocks=self.h_blocks,
            w_blocks=self.w_blocks,
            k_tiles=self.k_tiles,
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
            crow_offsets=self.crow_offsets,
            col_indices=self.col_indices,
            t_crow_offsets=self.t_crow_offsets,
            t_row_indices=self.t_row_indices,
            t_tile_perm=self.t_tile_perm,
            tile_size=self.tile_size,
        )
        if topo.device != self.tile_values.device:
            return topo.to(self.tile_values.device)
        return topo

    def tile_mask_2d(self) -> torch.Tensor:
        """Return `(H_b, W_b)` boolean tile mask on the adapter's current device."""
        mask = torch.zeros(
            (self.h_blocks, self.w_blocks),
            device=self.tile_rows.device,
            dtype=torch.bool,
        )
        mask[self.tile_rows.long(), self.tile_cols.long()] = True
        return mask

    def mask_2d(self) -> torch.Tensor:
        """Return expanded `(d_out, d_in)` boolean mask on the adapter's current device."""
        tmask = self.tile_mask_2d()
        return (
            tmask[:, None, :, None]
            .expand(self.h_blocks, self.tile_size, self.w_blocks, self.tile_size)
            .reshape(self.d_out, self.d_in)
        )

    def delta_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize dense `(d_out, d_in)` combined `LoRA + BSR` delta weight."""
        zeros = torch.zeros(
            (self.h_blocks, self.w_blocks, self.tile_size, self.tile_size),
            device=self.tile_values.device,
            dtype=dtype,
        )
        rows = self.tile_rows.to(device=self.tile_values.device, dtype=torch.long)
        cols = self.tile_cols.to(device=self.tile_values.device, dtype=torch.long)
        bsr_blocks = zeros.index_put((rows, cols), self.tile_values.to(dtype=dtype))
        bsr_dense = bsr_blocks.permute(0, 2, 1, 3).reshape(self.d_out, self.d_in)
        lora_dense = ((self.lora_B @ self.lora_A) * self.scaling).to(dtype=dtype)
        return lora_dense + bsr_dense

    @torch.no_grad()
    def add_delta_inplace_(self, weight_2d: torch.Tensor) -> torch.Tensor:
        """Add combined `LoRA + BSR` delta into `weight_2d` without allocating `(d_out, d_in)`."""
        if tuple(weight_2d.shape) != (self.d_out, self.d_in):
            raise ValueError(
                f"weight_2d shape {tuple(weight_2d.shape)} != ({self.d_out}, {self.d_in})"
            )
        b_fp32 = self.lora_B.detach().to(device=weight_2d.device, dtype=torch.float32)
        a_fp32 = self.lora_A.detach().to(device=weight_2d.device, dtype=torch.float32)
        if weight_2d.dtype == torch.float32:
            weight_2d.addmm_(b_fp32, a_fp32, beta=1.0, alpha=self.scaling)
        else:
            row_chunk = 512
            for r0 in range(0, self.d_out, row_chunk):
                r1 = min(r0 + row_chunk, self.d_out)
                lora_slice = (b_fp32[r0:r1] @ a_fp32) * self.scaling
                weight_2d[r0:r1].add_(lora_slice.to(dtype=weight_2d.dtype))

        w_view = weight_2d.view(
            self.h_blocks, self.tile_size, self.w_blocks, self.tile_size
        ).permute(0, 2, 1, 3)
        rows = self.tile_rows.to(device=weight_2d.device, dtype=torch.long)
        cols = self.tile_cols.to(device=weight_2d.device, dtype=torch.long)
        vals = self.tile_values.detach().to(device=weight_2d.device, dtype=weight_2d.dtype)
        w_view.index_put_((rows, cols), vals, accumulate=True)
        return weight_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (
            F.linear(
                F.linear(x.to(dtype=self.lora_A.dtype), self.lora_A),
                self.lora_B,
            )
            * self.scaling
        )
        bsr_out = bsr16_linear(x, self.tile_values, self._get_topology())
        return base_out + lora_out.to(dtype=base_out.dtype) + bsr_out.to(dtype=base_out.dtype)
