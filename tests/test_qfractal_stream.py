"""Unit and scientific-audit tests for Stage 3.2 QFractal NF4 quantization,
zero-OOM hook-streamed 16x16 tile-Fisher estimation, and BSR-16 tile percolation masks.

Author: Öncü Kayalar
"""

from __future__ import annotations

import copy
from itertools import chain

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import fractal_peft.quant.qfractal as qfractal_mod
from fractal_peft.adapters import trainable_float_count
from fractal_peft.fisher import compute_empirical_fisher, pool_landscape_blocks
from fractal_peft.metrics import spanning_metrics
from fractal_peft.ordering import apply_ordering, compute_fiedler_ordering
from fractal_peft.quant import (
    NF4_CODEBOOK,
    NF4QuantizedLinear,
    build_bsr16_tile_mask,
    compute_streamed_tile_fisher,
    extract_layer_tile_summary,
    quantize_model_nf4,
)


class _MiniTransformerBlock(nn.Module):
    """Compact causal/bidirectional multi-layer transformer block for frozen NF4 streaming tests."""

    def __init__(self, d_model: int = 256, d_ff: int = 512, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        x = x + self.o_proj(attn)
        m = self.norm2(x)
        x = x + self.down_proj(F.gelu(self.up_proj(m)))
        return x


class _MiniCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 256,
        d_ff: int = 512,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_MiniTransformerBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.final_norm(h))


def test_nf4_codebook_and_compression_on_1024x1024() -> None:
    assert len(NF4_CODEBOOK) == 16
    assert NF4_CODEBOOK[0] == -1.0
    assert NF4_CODEBOOK[7] == 0.0
    assert NF4_CODEBOOK[15] == 1.0
    assert all(NF4_CODEBOOK[i] < NF4_CODEBOOK[i + 1] for i in range(15))

    torch.manual_seed(42)
    lin = nn.Linear(1024, 1024, bias=True)
    qlin = NF4QuantizedLinear.from_linear(lin, blocksize=64, compute_dtype=torch.bfloat16)

    assert qlin.in_features == 1024
    assert qlin.out_features == 1024
    assert qlin.blocksize == 64
    assert qlin.packed_weight.dtype == torch.uint8
    assert qlin.packed_weight.shape == ((1024 * 1024) // 64, 32)
    assert qlin.absmax.shape == ((1024 * 1024) // 64,)
    assert trainable_float_count(qlin) == 0

    total_tensor_bytes = sum(
        int(t.numel() * t.element_size()) for t in chain(qlin.parameters(), qlin.buffers())
    )
    raw_bytes_per_param = total_tensor_bytes / float(1024 * 1024)
    assert qlin.bytes_per_param(include_bias=True) < 0.6
    assert raw_bytes_per_param < 0.6

    # Reconstruction SNR check (> 20 dB on standard initialized linear weights)
    w_orig = lin.weight.detach().float()
    w_deq = qlin.dequantize_weight(dtype=torch.float32)
    snr_db = float(
        10.0 * torch.log10(w_orig.square().sum() / (w_orig - w_deq).square().sum()).item()
    )
    assert snr_db > 20.0


@pytest.mark.parametrize("compute_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_chunked", [False, True])
def test_nf4_forward_accuracy_and_input_gradient_flow(
    compute_dtype: torch.dtype,
    use_chunked: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if use_chunked:
        monkeypatch.setattr(qfractal_mod, "_SINGLE_GEMM_MAX_ELEMENTS", 4096)
        monkeypatch.setattr(qfractal_mod, "_DEFAULT_DEQUANT_CHUNK_ROWS", 128)

    torch.manual_seed(123)
    lin = nn.Linear(1024, 1024, bias=True)
    with torch.no_grad():
        lin.weight.normal_(0.0, 0.02)
        lin.bias.normal_(0.0, 0.01)

    qlin = NF4QuantizedLinear.from_linear(lin, blocksize=64, compute_dtype=compute_dtype)
    deq_lin = qlin.to_linear(dtype=compute_dtype)

    x_q = torch.randn(4, 16, 1024, dtype=torch.float32, requires_grad=True)
    x_fp32 = x_q.detach().clone().requires_grad_(True)
    x_deq = x_q.detach().clone().requires_grad_(True)

    y_q = qlin(x_q)
    y_fp32 = lin(x_fp32)
    y_deq = deq_lin(x_deq.to(compute_dtype)).to(torch.float32)

    assert y_q.dtype == x_q.dtype
    cos_sim = float(F.cosine_similarity(y_q.reshape(-1), y_fp32.reshape(-1), dim=0).item())
    assert cos_sim > 0.995
    assert torch.allclose(y_q, y_deq, rtol=1e-4, atol=1e-5)

    upstream = torch.randn_like(y_q)
    (y_q * upstream).sum().backward()
    (y_deq * upstream).sum().backward()

    assert x_q.grad is not None
    assert x_deq.grad is not None
    assert qlin.bias is not None and qlin.bias.grad is None
    if not use_chunked:
        assert torch.allclose(x_q.grad, x_deq.grad, rtol=1e-5, atol=1e-6)
    else:
        # Chunked bf16 sums differ from monolithic GEMM on <0.05% of elements by at most 1 bf16 ULP
        tol_r = 1e-2 if compute_dtype == torch.bfloat16 else 1e-5
        tol_a = 1e-3 if compute_dtype == torch.bfloat16 else 1e-6
        assert torch.allclose(x_q.grad, x_deq.grad, rtol=tol_r, atol=tol_a)
        grad_cos = float(
            F.cosine_similarity(x_q.grad.reshape(-1), x_deq.grad.reshape(-1), dim=0).item()
        )
        assert grad_cos > 0.99999


def test_nf4_non_divisible_blocksize_and_tile_summary_parity() -> None:
    # Non-multiple of blocksize=64 (e.g. 48 * 80 = 3840 is divisible, 32 * 50 = 1600 -> 1600 % 64 == 0,
    # 48 * 36 = 1728 -> 1728 % 64 == 0, 16 * 52 = 832, 16 * 18 = 288 -> 288 % 64 == 32 != 0!)
    torch.manual_seed(9)
    w_odd = torch.randn(16, 18) * 0.05
    qlin_odd = NF4QuantizedLinear.from_weight(w_odd, blocksize=64, compute_dtype=torch.float32)
    w_rec = qlin_odd.dequantize_weight(dtype=torch.float32)
    assert w_rec.shape == (16, 18)
    assert float(F.cosine_similarity(w_odd.ravel(), w_rec.ravel(), dim=0).item()) > 0.995

    # Tile RMS summary parity between nn.Linear and NF4QuantizedLinear
    lin = nn.Linear(512, 256, bias=False)
    with torch.no_grad():
        lin.weight.normal_(0.02, 0.1)
    qlin = NF4QuantizedLinear.from_linear(lin, blocksize=64, compute_dtype=torch.bfloat16)

    t_lin = extract_layer_tile_summary(lin, block_size=16)
    t_qlin = extract_layer_tile_summary(qlin, block_size=16)
    t_deq = extract_layer_tile_summary(qlin.to_linear(dtype=torch.float32), block_size=16)

    assert t_lin.shape == (16, 32)
    assert t_lin.dtype == np.float64
    assert t_qlin.shape == (16, 32)
    assert t_qlin.dtype == np.float64

    # Exact formula match on dense linear: sign(mean) * sqrt(mean(w^2))
    w_np = lin.weight.detach().double().numpy().reshape(16, 16, 32, 16)
    ref_summary = np.sign(w_np.mean(axis=(1, 3))) * np.sqrt((w_np**2).mean(axis=(1, 3)))
    assert np.allclose(t_lin, ref_summary, rtol=1e-6, atol=1e-7)
    assert np.allclose(t_qlin, t_deq, rtol=1e-6, atol=1e-7)
    summary_cos = float(
        np.dot(t_lin.ravel(), t_qlin.ravel()) / (np.linalg.norm(t_lin) * np.linalg.norm(t_qlin))
    )
    assert summary_cos > 0.999


@pytest.mark.parametrize(
    "dev_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_streamed_tile_fisher_exact_parity_with_pooled_dense_fisher(dev_str: str) -> None:
    torch.manual_seed(2026)
    dev = torch.device(dev_str)

    # Include >512 out_features (768 = 48 row-blocks > chunk_rb=32) to exercise multi-chunk row streaming
    class _MultiLinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = nn.Linear(256, 768, bias=True)
            self.norm = nn.LayerNorm(768)
            self.proj_mid = nn.Linear(768, 384, bias=False)
            self.proj_out = nn.Linear(384, 128, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.norm(self.proj_in(x)))
            h = F.gelu(self.proj_mid(h))
            return self.proj_out(h)

    model = _MultiLinearNet().to(dev)
    # Set intentionally mixed training / requires_grad flags to verify exact state restoration
    model.train(True)
    model.proj_in.weight.requires_grad_(False)
    model.proj_mid.weight.requires_grad_(True)
    model.proj_out.weight.requires_grad_(False)
    saved_flags = {name: p.requires_grad for name, p in model.named_parameters()}

    batches = [
        (
            torch.randn(3, 12, 256, device=dev),
            torch.randn(3, 12, 128, device=dev),
        )
        for _ in range(3)
    ]

    def loss_fn(m: nn.Module, b: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return F.mse_loss(m(b[0]), b[1])

    targets = ["proj_in", "proj_mid", "proj_out"]
    dense_fisher = compute_empirical_fisher(
        model=model,
        target_names=targets,
        batches=batches,
        loss_fn=loss_fn,
        device=dev,
        num_batches=3,
    )
    streamed_fisher = compute_streamed_tile_fisher(
        model=model,
        target_names=targets,
        batches=batches,
        loss_fn=loss_fn,
        device=dev,
        num_batches=3,
        block_size=16,
    )

    assert model.training is True
    assert {name: p.requires_grad for name, p in model.named_parameters()} == saved_flags
    assert all(p.grad is None for p in model.parameters())
    for t_name in targets:
        sub = model.get_submodule(t_name)
        assert len(sub._forward_hooks) == 0
        assert len(sub._forward_pre_hooks) == 0

    for t_name in targets:
        ref_tiled = pool_landscape_blocks(dense_fisher[t_name], block_size=16)
        got_tiled = streamed_fisher[t_name]
        assert got_tiled.shape == ref_tiled.shape
        assert got_tiled.dtype == np.float64
        assert np.allclose(got_tiled, ref_tiled, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "dev_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_streamed_tile_fisher_on_100pct_frozen_nf4_transformer(dev_str: str) -> None:
    torch.manual_seed(77)
    dev = torch.device(dev_str)

    dense_model = _MiniCausalLM(vocab_size=128, d_model=256, d_ff=512, n_layers=3).to(dev)
    nf4_model = copy.deepcopy(dense_model)

    quantized_names = quantize_model_nf4(
        nf4_model,
        target_names=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        blocksize=64,
        compute_dtype=torch.bfloat16,
    )
    assert len(quantized_names) == 3 * 6
    for q_name in quantized_names:
        assert isinstance(nf4_model.get_submodule(q_name), NF4QuantizedLinear)
    # Untargeted lm_head remains dense nn.Linear
    assert isinstance(nf4_model.lm_head, nn.Linear)

    # Freeze 100% of parameters on nf4_model (including Embedding, LayerNorms, lm_head)
    for p in nf4_model.parameters():
        p.requires_grad_(False)
    assert trainable_float_count(nf4_model) == 0

    # Ensure model.to(bfloat16) preserves NF4 LUT float32 precision and clean forward execution
    nf4_model.to(dtype=torch.bfloat16)
    for q_name in quantized_names:
        q_mod = nf4_model.get_submodule(q_name)
        assert isinstance(q_mod, NF4QuantizedLinear)
        assert q_mod._byte_lut.dtype == torch.float32

    batches = [torch.randint(0, 128, (4, 24), device=dev) for _ in range(2)]

    def causal_loss(m: nn.Module, ids: torch.Tensor) -> torch.Tensor:
        logits = m(ids).float()
        return F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
        )

    nf4_tile_fisher = compute_streamed_tile_fisher(
        model=nf4_model,
        target_names=quantized_names,
        batches=batches,
        loss_fn=causal_loss,
        device=dev,
        num_batches=2,
        block_size=16,
    )

    assert trainable_float_count(nf4_model) == 0
    assert all(p.grad is None for p in nf4_model.parameters())
    assert set(nf4_tile_fisher.keys()) == set(quantized_names)

    # Compare against dense fp32 empirical Fisher pooled to 16x16 tiles
    dense_fisher = compute_empirical_fisher(
        model=dense_model,
        target_names=quantized_names,
        batches=batches,
        loss_fn=causal_loss,
        device=dev,
        num_batches=2,
    )

    for q_name in quantized_names:
        f_nf4 = nf4_tile_fisher[q_name]
        f_ref = pool_landscape_blocks(dense_fisher[q_name], block_size=16)
        assert f_nf4.shape == f_ref.shape
        assert f_nf4.dtype == np.float64
        assert np.all(np.isfinite(f_nf4))
        assert float(f_nf4.sum()) > 0.0
        cos = float(
            np.dot(f_nf4.ravel(), f_ref.ravel()) / (np.linalg.norm(f_nf4) * np.linalg.norm(f_ref))
        )
        assert cos > 0.98


@pytest.mark.parametrize(
    "tile_shape,k_tiles",
    [
        ((32, 32), 64),
        ((16, 96), 56),
        ((96, 24), 108),
    ],
)
def test_build_bsr16_tile_mask_all_methods_exact_k_and_spanning(
    tile_shape: tuple[int, int],
    k_tiles: int,
) -> None:
    rng = np.random.default_rng(31415)
    h_b, w_b = tile_shape
    w_tile = rng.standard_normal((h_b, w_b))
    s_task = rng.random((h_b, w_b)) + 0.05
    s_prior = rng.random((h_b, w_b)) + 0.05

    all_tile_methods = (
        "random_sparse",
        "fisher_topk",
        "rosa_topk",
        "contrastive_fisher_topk",
        "fractal_ip",
        "fractal_ip_permuted",
        "repulsive_fractal_ip",
        "depin_fractal_ip",
        "fisher_ip",
        "contrastive_fisher_ip",
        "depin_cfisher_ip",
    )
    spanning_ip_methods = {
        "fractal_ip",
        "repulsive_fractal_ip",
        "depin_fractal_ip",
        "fisher_ip",
        "contrastive_fisher_ip",
        "depin_cfisher_ip",
    }

    pi_rb, pi_cb = compute_fiedler_ordering(w_tile)

    for method in all_tile_methods:
        mask_tile, info = build_bsr16_tile_mask(
            w_tile_np=w_tile,
            method=method,
            k_tiles=k_tiles,
            inertia_force=4.2,
            tile_fisher_np=s_task,
            prior_tile_fisher_np=s_prior,
            seed=17,
        )
        assert mask_tile.shape == (h_b, w_b)
        assert mask_tile.dtype == np.bool_
        assert int(np.count_nonzero(mask_tile)) == k_tiles
        assert info["actual_k"] == 256 * k_tiles
        assert info["target_k"] == 256 * k_tiles
        assert info["k_tiles"] == k_tiles
        assert info["actual_k_tiles"] == k_tiles

        if method in spanning_ip_methods:
            assert bool(info["spanned"]) is True
            mask_ord = apply_ordering(mask_tile, pi_rb, pi_cb)
            assert spanning_metrics(mask_ord)["spans_any"] is True


def test_build_bsr16_tile_mask_polarity_and_permeability_override() -> None:
    # Use identity-ordered diagonal correlation structure so Fiedler ordering is deterministic
    coords = np.linspace(-1.0, 1.0, 32)
    w_tile = np.exp(-4.0 * (coords[:, None] - coords[None, :]) ** 2)
    pi_rb, pi_cb = compute_fiedler_ordering(w_tile)

    # 1. Verify fisher_ip invades HIGH-sensitivity corridor (not inverted low-sensitivity!)
    s_corridor = np.ones((32, 32), dtype=np.float64) * 0.01
    # Place high-sensitivity vertical corridor in ordered coordinates, then map to native
    s_ord = s_corridor.copy()
    s_ord[:, 12:16] = 100.0
    from fractal_peft.ordering import unapply_ordering

    s_native = unapply_ordering(s_ord, pi_rb, pi_cb)

    m_fip, info_fip = build_bsr16_tile_mask(
        w_tile_np=w_tile,
        method="fisher_ip",
        k_tiles=64,
        inertia_force=4.2,
        tile_fisher_np=s_native,
        seed=0,
    )
    assert int(np.count_nonzero(m_fip)) == 64
    assert bool(info_fip["spanned"]) is True
    m_fip_ord = apply_ordering(m_fip, pi_rb, pi_cb)
    corridor_frac = float(m_fip_ord[:, 12:16].sum()) / 64.0
    assert corridor_frac > 0.75

    # 2. Verify permeability_override_np routes contrastive IP & top-k around low-permeability rocks
    perm_ord = np.ones((32, 32), dtype=np.float64) * 0.5
    perm_ord[:, 8:24] = 1e-6  # Solidified multi-stage obstacle rock
    perm_ord[:, 2:6] = 10.0  # Open high-permeability pore channel
    perm_native = unapply_ordering(perm_ord, pi_rb, pi_cb)

    for method in ("contrastive_fisher_ip", "depin_cfisher_ip", "contrastive_fisher_topk"):
        m_ov, info_ov = build_bsr16_tile_mask(
            w_tile_np=w_tile,
            method=method,
            k_tiles=64,
            inertia_force=4.2,
            permeability_override_np=perm_native,
            seed=5,
        )
        assert int(np.count_nonzero(m_ov)) == 64
        m_ov_ord = apply_ordering(m_ov, pi_rb, pi_cb)
        rock_overlap = float(m_ov_ord[:, 8:24].sum()) / 64.0
        assert rock_overlap < 0.05
        if method != "contrastive_fisher_topk":
            assert bool(info_ov["spanned"]) is True
            assert spanning_metrics(m_ov_ord)["spans_any"] is True
