"""Unit tests for Stage 3.1 Triton 3.9 16x16 BSR Tensor-Core kernels and PEFT adapters.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_peft.adapters import (
    LoRALinear,
    SparseMaskLinear,
    assert_exact_budget_parity,
    compute_target_k,
    trainable_float_count,
)
from fractal_peft.kernels import (
    BSR16Topology,
    BSRSparseLinear,
    HybridBSRLoRALinear,
    bsr16_linear,
    compile_bsr16_topology,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton tests")

PARITY_SHAPES = (
    (256, 256),
    (512, 1536),
    (1536, 512),
    (3584, 512),
)

TRICKY_M_VALUES = (1, 15, 16, 33, 257)


def _make_tile_mask(h_blocks: int, w_blocks: int, k_tiles: int, seed: int) -> np.ndarray:
    """Build a deterministic `(H_b, W_b)` boolean mask including guaranteed empty rows/cols."""
    rng = np.random.default_rng(seed)
    total = h_blocks * w_blocks
    k_eff = min(max(1, k_tiles), total)
    flat = np.zeros(total, dtype=bool)
    chosen = rng.choice(total, size=k_eff, replace=False)
    flat[chosen] = True
    return flat.reshape(h_blocks, w_blocks)


def _materialize_bsr_dense(
    tile_values: torch.Tensor,
    topology: BSR16Topology,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Explicit dense `(16*H_b, 16*W_b)` materialization reference for `tile_values`."""
    d_out = 16 * topology.h_blocks
    d_in = 16 * topology.w_blocks
    zeros = torch.zeros(
        (topology.h_blocks, topology.w_blocks, 16, 16),
        device=tile_values.device,
        dtype=dtype,
    )
    rows = topology.tile_rows.to(device=tile_values.device, dtype=torch.long)
    cols = topology.tile_cols.to(device=tile_values.device, dtype=torch.long)
    blocks = zeros.index_put((rows, cols), tile_values.to(dtype=dtype))
    return blocks.permute(0, 2, 1, 3).reshape(d_out, d_in)


class MockPacked4BitLinear(nn.Module):
    """Buffer-only mock quantized linear module (zero nn.Parameters) mimicking QFractal/NF4."""

    def __init__(self, in_features: int, out_features: int, device: str = "cpu") -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        gen = torch.Generator(device="cpu").manual_seed(99)
        packed = torch.randint(
            0,
            16,
            (out_features, in_features),
            generator=gen,
            dtype=torch.uint8,
        ).to(device)
        scale = (
            torch.rand((out_features, 1), generator=gen, dtype=torch.float32) * 0.02 + 0.01
        ).to(device)
        self.register_buffer("packed_qweight", packed)
        self.register_buffer("scales", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = (self.packed_qweight.to(torch.float32) - 8.0) * self.scales
        return F.linear(x, w_deq.to(dtype=x.dtype))


def test_compile_bsr16_topology_invariants_and_roundtrip() -> None:
    # Construct mask with empty first/middle/last row and empty columns
    mask = np.zeros((7, 9), dtype=bool)
    coords = [(1, 8), (5, 2), (1, 0), (5, 7), (3, 2)]
    for r, c in coords:
        mask[r, c] = True

    topo = compile_bsr16_topology(mask, device="cpu")
    assert topo.h_blocks == 7
    assert topo.w_blocks == 9
    assert topo.k_tiles == 5

    for buf in (
        topo.tile_rows,
        topo.tile_cols,
        topo.crow_offsets,
        topo.col_indices,
        topo.t_crow_offsets,
        topo.t_row_indices,
        topo.t_tile_perm,
    ):
        assert buf.dtype == torch.int32

    # Verify strict row-major sorting (r_b, c_b)
    flat_keys = topo.tile_rows.numpy() * topo.w_blocks + topo.tile_cols.numpy()
    assert np.all(np.diff(flat_keys) > 0)
    assert torch.equal(topo.col_indices, topo.tile_cols)

    # Empty row 0, 2, 4, 6 must satisfy crow_offsets[r] == crow_offsets[r + 1]
    for empty_r in (0, 2, 4, 6):
        assert int(topo.crow_offsets[empty_r]) == int(topo.crow_offsets[empty_r + 1])

    # Verify transposed BSR permutation maps accurately back to tile coordinates
    perm = topo.t_tile_perm.long()
    assert torch.equal(topo.tile_rows[perm], topo.t_row_indices)
    cols_by_perm = topo.tile_cols[perm].numpy()
    for c_b in range(topo.w_blocks):
        s = int(topo.t_crow_offsets[c_b])
        e = int(topo.t_crow_offsets[c_b + 1])
        assert np.all(cols_by_perm[s:e] == c_b)
        if e > s + 1:
            t_rows_slice = topo.t_row_indices[s:e].numpy()
            assert np.all(np.diff(t_rows_slice) > 0)

    assert np.array_equal(topo.to_tile_mask_np(), mask)

    if CUDA_AVAILABLE:
        topo_gpu = topo.to("cuda")
        assert topo_gpu.tile_rows.is_cuda
        assert topo_gpu.t_tile_perm.is_cuda
        assert np.array_equal(topo_gpu.to_tile_mask_np(), mask)
        topo_cpu = topo_gpu.to("cpu")
        assert not topo_cpu.tile_rows.is_cuda

    with pytest.raises(ValueError, match="at least 1 active"):
        compile_bsr16_topology(np.zeros((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="2D"):
        compile_bsr16_topology(np.ones((4,), dtype=bool))


@requires_cuda
@pytest.mark.parametrize("shape", PARITY_SHAPES)
@pytest.mark.parametrize("m_rows", TRICKY_M_VALUES)
@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 2e-2, 1e-2),
    ],
)
def test_bsr_sparse_linear_cuda_fwd_bwd_parity(
    shape: tuple[int, int],
    m_rows: int,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
) -> None:
    d_out, d_in = shape
    h_b, w_b = d_out // 16, d_in // 16
    k_tiles = max(1, (4 * (d_out + d_in)) // 256)
    seed = d_out * 13 + d_in * 7 + m_rows
    tile_mask = _make_tile_mask(h_b, w_b, k_tiles=k_tiles, seed=seed)
    # Explicitly force at least one empty row block and one empty column block to test zero-row paths
    if h_b > 2 and np.count_nonzero(tile_mask[1:, :]) >= 1:
        tile_mask[0, :] = False
    if w_b > 2 and np.count_nonzero(tile_mask[:, :-1]) >= 1:
        tile_mask[:, -1] = False

    torch.manual_seed(seed)
    base = nn.Linear(d_in, d_out, bias=True).to(device="cuda", dtype=dtype)
    adapter = BSRSparseLinear(base, tile_mask=tile_mask).to("cuda")
    with torch.no_grad():
        adapter.tile_values.normal_(mean=0.0, std=0.05)

    x = (torch.randn((m_rows, d_in), device="cuda", dtype=dtype) * 0.25).requires_grad_(True)
    dy = torch.randn((m_rows, d_out), device="cuda", dtype=dtype) * 0.25

    y = adapter(x)
    assert y.dtype == dtype
    y.backward(dy)
    assert x.grad is not None
    assert adapter.tile_values.grad is not None
    assert adapter.tile_values.grad.dtype == torch.float32
    assert adapter.base.weight.grad is None
    assert adapter.base.bias.grad is None

    gx_triton = x.grad.detach().clone()
    gt_triton = adapter.tile_values.grad.detach().clone()

    # Explicit dense materialization reference (fp32 master weights)
    adapter.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    s_dense_fp32 = _materialize_bsr_dense(
        adapter.tile_values, adapter._get_topology(), dtype=torch.float32
    )
    if dtype == torch.float32:
        y_ref = base(x_ref) + F.linear(x_ref, s_dense_fp32)
    else:
        y_ref = base(x_ref) + F.linear(x_ref.float(), s_dense_fp32).to(dtype=dtype)
    y_ref.backward(dy)

    assert x_ref.grad is not None
    assert adapter.tile_values.grad is not None
    torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gx_triton, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(gt_triton, adapter.tile_values.grad, atol=atol, rtol=rtol)


@requires_cuda
@pytest.mark.parametrize("shape", PARITY_SHAPES)
@pytest.mark.parametrize("m_rows", TRICKY_M_VALUES)
@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 2e-2, 1e-2),
    ],
)
def test_hybrid_bsr_lora_linear_cuda_fwd_bwd_parity(
    shape: tuple[int, int],
    m_rows: int,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
) -> None:
    d_out, d_in = shape
    h_b, w_b = d_out // 16, d_in // 16
    lora_rank = 2
    k_tiles = max(1, (4 * (d_out + d_in)) // 256)
    seed = d_out * 17 + d_in * 11 + m_rows
    tile_mask = _make_tile_mask(h_b, w_b, k_tiles=k_tiles, seed=seed)

    torch.manual_seed(seed)
    base = nn.Linear(d_in, d_out, bias=False).to(device="cuda", dtype=dtype)
    adapter = HybridBSRLoRALinear(base, lora_rank=lora_rank, tile_mask=tile_mask, alpha=4.0).to(
        "cuda"
    )
    assert trainable_float_count(adapter) == lora_rank * (d_out + d_in) + 256 * adapter.k_tiles

    with torch.no_grad():
        adapter.lora_B.normal_(mean=0.0, std=0.05)
        adapter.tile_values.normal_(mean=0.0, std=0.05)

    # Test 3D batched sequence tensor (2, m_rows, d_in) for m_rows <= 16, else 2D (m_rows, d_in)
    in_shape = (2, m_rows, d_in) if m_rows <= 16 else (m_rows, d_in)
    out_shape = (*in_shape[:-1], d_out)

    x = (torch.randn(in_shape, device="cuda", dtype=dtype) * 0.25).requires_grad_(True)
    dy = torch.randn(out_shape, device="cuda", dtype=dtype) * 0.25

    y = adapter(x)
    assert y.shape == out_shape
    assert y.dtype == dtype
    y.backward(dy)

    assert x.grad is not None
    assert adapter.tile_values.grad is not None
    assert adapter.lora_A.grad is not None
    assert adapter.lora_B.grad is not None
    assert adapter.base.weight.grad is None

    gx_got = x.grad.detach().clone()
    gt_got = adapter.tile_values.grad.detach().clone()
    ga_got = adapter.lora_A.grad.detach().clone()
    gb_got = adapter.lora_B.grad.detach().clone()

    # Explicit dense materialization reference
    adapter.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    dw_fp32 = adapter.delta_weight(dtype=torch.float32)
    if dtype == torch.float32:
        y_ref = base(x_ref) + F.linear(x_ref, dw_fp32)
    else:
        y_ref = base(x_ref) + F.linear(x_ref.float(), dw_fp32).to(dtype=dtype)
    y_ref.backward(dy)

    torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gx_got, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(gt_got, adapter.tile_values.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(ga_got, adapter.lora_A.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(gb_got, adapter.lora_B.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("shape", [(256, 256), (512, 256)])
@pytest.mark.parametrize("m_rows", [1, 15, 33])
def test_cpu_fallback_and_autograd_gradcheck(shape: tuple[int, int], m_rows: int) -> None:
    d_out, d_in = shape
    h_b, w_b = d_out // 16, d_in // 16
    tile_mask = _make_tile_mask(h_b, w_b, k_tiles=10, seed=101 + m_rows)
    topo = compile_bsr16_topology(tile_mask, device="cpu")

    torch.manual_seed(55 + m_rows)
    tiles = torch.randn((topo.k_tiles, 16, 16), dtype=torch.float32, requires_grad=True)
    x = torch.randn((m_rows, d_in), dtype=torch.float32, requires_grad=True)
    dy = torch.randn((m_rows, d_out), dtype=torch.float32)

    y = bsr16_linear(x, tiles, topo)
    y.backward(dy)
    gx_cpu = x.grad.detach().clone()
    gt_cpu = tiles.grad.detach().clone()

    x_ref = x.detach().clone().requires_grad_(True)
    tiles_ref = tiles.detach().clone().requires_grad_(True)
    s_ref = _materialize_bsr_dense(tiles_ref, topo, dtype=torch.float32)
    y_ref = F.linear(x_ref, s_ref)
    y_ref.backward(dy)

    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gx_cpu, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gt_cpu, tiles_ref.grad, atol=1e-5, rtol=1e-5)

    if shape == (256, 256) and m_rows == 1:
        small_mask = np.zeros((2, 3), dtype=bool)
        small_mask[0, 2] = True
        small_mask[1, 0] = True
        small_topo = compile_bsr16_topology(small_mask, device="cpu")
        x64 = torch.randn((3, 48), dtype=torch.float64, requires_grad=True)
        t64 = torch.randn((2, 16, 16), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp, tv: bsr16_linear(inp, tv, small_topo),
            (x64, t64),
            eps=1e-6,
            atol=1e-4,
        )


def test_zero_init_identity_delta_inplace_and_mock_4bit_base() -> None:
    device = "cuda" if CUDA_AVAILABLE else "cpu"
    d_out, d_in = 256, 512
    tile_mask = _make_tile_mask(d_out // 16, d_in // 16, k_tiles=14, seed=77)

    # 1. Mock 4-bit base (buffer-only, zero nn.Parameters)
    qbase = MockPacked4BitLinear(in_features=d_in, out_features=d_out, device=device)
    bsr_q = BSRSparseLinear(qbase, tile_mask=tile_mask)
    assert bsr_q.tile_values.device.type == device
    assert trainable_float_count(bsr_q) == 256 * 14

    x = torch.randn(
        (7, d_in), device=device, dtype=torch.bfloat16 if CUDA_AVAILABLE else torch.float32
    )
    # Zero-init exact identity
    torch.testing.assert_close(bsr_q(x), qbase(x), atol=0.0, rtol=0.0)
    assert torch.count_nonzero(bsr_q.delta_weight()) == 0

    # 2. HybridBSRLoRALinear zero-init identity & add_delta_inplace_ parity
    lin_base = nn.Linear(d_in, d_out, bias=True).to(device=device, dtype=torch.float32)
    hyb = HybridBSRLoRALinear(lin_base, lora_rank=3, tile_mask=tile_mask, alpha=6.0)
    x_fp32 = torch.randn((5, d_in), device=device, dtype=torch.float32)
    torch.testing.assert_close(hyb(x_fp32), lin_base(x_fp32), atol=0.0, rtol=0.0)
    assert torch.count_nonzero(hyb.delta_weight()) == 0

    with torch.no_grad():
        bsr_q.tile_values.normal_(0.0, 0.1)
        hyb.lora_B.normal_(0.0, 0.1)
        hyb.tile_values.normal_(0.0, 0.1)

    for dt, tol in [(torch.float32, 1e-6), (torch.bfloat16, 1e-2)]:
        w0 = torch.randn((d_out, d_in), device=device, dtype=dt)

        w_bsr_inplace = bsr_q.add_delta_inplace_(w0.clone())
        w_bsr_ref = w0 + bsr_q.delta_weight(dtype=dt)
        torch.testing.assert_close(w_bsr_inplace, w_bsr_ref, atol=tol, rtol=tol)

        w_hyb_inplace = hyb.add_delta_inplace_(w0.clone())
        w_hyb_ref = w0 + hyb.delta_weight(dtype=dt)
        torch.testing.assert_close(w_hyb_inplace, w_hyb_ref, atol=tol, rtol=tol)


@requires_cuda
def test_device_transfer_buffer_synchronization() -> None:
    d_out, d_in = 256, 256
    tile_mask = _make_tile_mask(16, 16, k_tiles=12, seed=314)
    base = nn.Linear(d_in, d_out, bias=True)
    adapter = HybridBSRLoRALinear(base, lora_rank=1, tile_mask=tile_mask)
    with torch.no_grad():
        adapter.lora_B.normal_(0.0, 0.05)
        adapter.tile_values.normal_(0.0, 0.05)

    x_cpu = torch.randn((11, d_in), dtype=torch.float32)
    y_cpu_before = adapter(x_cpu).detach().clone()

    # Move CPU -> CUDA -> CPU and verify every topology buffer tracks the module device
    adapter.to("cuda")
    for buf_name in (
        "tile_rows",
        "tile_cols",
        "crow_offsets",
        "col_indices",
        "t_crow_offsets",
        "t_row_indices",
        "t_tile_perm",
    ):
        assert getattr(adapter, buf_name).is_cuda
    assert adapter._get_topology().device.type == "cuda"

    y_cuda = adapter(x_cpu.to("cuda")).detach().cpu()
    torch.testing.assert_close(y_cuda, y_cpu_before, atol=1e-5, rtol=1e-5)

    adapter.to("cpu")
    for buf_name in (
        "tile_rows",
        "tile_cols",
        "crow_offsets",
        "col_indices",
        "t_crow_offsets",
        "t_row_indices",
        "t_tile_perm",
    ):
        assert not getattr(adapter, buf_name).is_cuda
    assert adapter._get_topology().device.type == "cpu"

    y_cpu_after = adapter(x_cpu).detach()
    torch.testing.assert_close(y_cpu_after, y_cpu_before, atol=1e-6, rtol=1e-6)


@requires_cuda
def test_peak_cuda_memory_4096_vs_scatter_dense() -> None:
    d_out, d_in = 4096, 4096
    rank = 8
    k_floats = rank * (d_out + d_in)  # 65,536 trainable floats = 256 tiles
    k_tiles = k_floats // 256
    tile_mask = _make_tile_mask(d_out // 16, d_in // 16, k_tiles=k_tiles, seed=2026)
    mask_2d = np.kron(tile_mask, np.ones((16, 16), dtype=bool))
    flat_indices = np.flatnonzero(mask_2d)

    m_tokens = 64
    dense_matrix_bytes = d_out * d_in * 4  # 64 MB (67,108,864 bytes)

    # 1. Measure BSRSparseLinear forward + backward transient peak VRAM
    base_bsr = nn.Linear(d_in, d_out, bias=False).to(device="cuda", dtype=torch.float32)
    bsr_adapter = BSRSparseLinear(base_bsr, tile_mask=tile_mask).to("cuda")
    assert trainable_float_count(bsr_adapter) == k_floats

    x = torch.randn((m_tokens, d_in), device="cuda", dtype=torch.float32, requires_grad=True)
    dy = torch.randn((m_tokens, d_out), device="cuda", dtype=torch.float32)

    # Warmup JIT & allocator
    y_warm = bsr_adapter(x)
    y_warm.backward(dy)
    bsr_adapter.zero_grad(set_to_none=True)
    x.grad = None
    del y_warm
    torch.cuda.synchronize()

    baseline_bsr = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y_bsr = bsr_adapter(x)
    y_bsr.backward(dy)
    torch.cuda.synchronize()
    bsr_peak_delta = torch.cuda.max_memory_allocated() - baseline_bsr

    del y_bsr, bsr_adapter, base_bsr
    torch.cuda.empty_cache()

    # 2. Measure Phase-2 scatter-dense SparseMaskLinear forward + backward transient peak VRAM
    base_dense = nn.Linear(d_in, d_out, bias=False).to(device="cuda", dtype=torch.float32)
    sparse_dense_adapter = SparseMaskLinear(base_dense, flat_indices=flat_indices).to("cuda")
    assert trainable_float_count(sparse_dense_adapter) == k_floats

    x.grad = None
    y_warm2 = sparse_dense_adapter(x)
    y_warm2.backward(dy)
    sparse_dense_adapter.zero_grad(set_to_none=True)
    x.grad = None
    del y_warm2
    torch.cuda.synchronize()

    baseline_dense = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y_dense = sparse_dense_adapter(x)
    y_dense.backward(dy)
    torch.cuda.synchronize()
    scatter_peak_delta = torch.cuda.max_memory_allocated() - baseline_dense

    # BSRSparseLinear must allocate vastly less than one 64 MB dense matrix (< 16 MB),
    # whereas SparseMaskLinear allocates > 128 MB for w_eff + dw_eff.
    assert bsr_peak_delta < (dense_matrix_bytes // 4), (
        f"Expected BSR peak delta << 64 MB, got {bsr_peak_delta / (1024**2):.2f} MB"
    )
    assert scatter_peak_delta > (2 * dense_matrix_bytes), (
        f"Expected SparseMaskLinear peak delta > 128 MB, got {scatter_peak_delta / (1024**2):.2f} MB"
    )
    assert scatter_peak_delta / max(bsr_peak_delta, 1) > 10.0


@requires_cuda
def test_fp16_parity_and_qwen7b_exact_budget_parity() -> None:
    # 1. Verify fp16 Tensor-Core forward + backward parity
    d_out, d_in, m_rows = 512, 1536, 33
    tile_mask = _make_tile_mask(d_out // 16, d_in // 16, k_tiles=32, seed=808)
    torch.manual_seed(808)
    base = nn.Linear(d_in, d_out, bias=True).to(device="cuda", dtype=torch.float16)
    adapter = BSRSparseLinear(base, tile_mask=tile_mask).to("cuda")
    with torch.no_grad():
        adapter.tile_values.normal_(0.0, 0.05)

    x = (torch.randn((m_rows, d_in), device="cuda", dtype=torch.float16) * 0.25).requires_grad_(
        True
    )
    dy = torch.randn((m_rows, d_out), device="cuda", dtype=torch.float16) * 0.25
    y = adapter(x)
    assert y.dtype == torch.float16
    y.backward(dy)
    gx_got = x.grad.detach().clone()
    gt_got = adapter.tile_values.grad.detach().clone()

    adapter.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    s_fp32 = _materialize_bsr_dense(adapter.tile_values, adapter._get_topology(), torch.float32)
    y_ref = base(x_ref) + F.linear(x_ref.float(), s_fp32).to(dtype=torch.float16)
    y_ref.backward(dy)

    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(gx_got, x_ref.grad, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(gt_got, adapter.tile_values.grad, atol=2e-2, rtol=1e-2)

    # 2. Bit-exact integer parameter budget parity K across all 4 adapter classes on Qwen2.5-7B shapes
    for q_out, q_in in ((3584, 3584), (512, 3584), (18944, 3584)):
        rank = 8
        target_k = compute_target_k(q_out, q_in, rank=rank, granularity="block16")
        tmask = _make_tile_mask(q_out // 16, q_in // 16, k_tiles=target_k // 256, seed=q_out + q_in)
        flat_idx = np.flatnonzero(np.kron(tmask, np.ones((16, 16), dtype=bool)))

        unit_k = q_out + q_in
        lora_r = 1 if (target_k - unit_k) % 256 == 0 else 2
        hyb_tmask = _make_tile_mask(
            q_out // 16,
            q_in // 16,
            k_tiles=(target_k - lora_r * unit_k) // 256,
            seed=q_out * 3 + q_in,
        )

        b1 = torch.nn.utils.skip_init(nn.Linear, q_in, q_out, bias=False)
        counts = {
            "LoRALinear": trainable_float_count(LoRALinear(b1, rank=rank)),
            "SparseMaskLinear": trainable_float_count(SparseMaskLinear(b1, flat_indices=flat_idx)),
            "BSRSparseLinear": trainable_float_count(BSRSparseLinear(b1, tile_mask=tmask)),
            "HybridBSRLoRALinear": trainable_float_count(
                HybridBSRLoRALinear(b1, lora_rank=lora_r, tile_mask=hyb_tmask)
            ),
        }
        assert_exact_budget_parity(counts)
        assert counts["BSRSparseLinear"] == target_k
