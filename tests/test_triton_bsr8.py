"""Unit and CUDA Tensor-Core numerical tests for 8x8 BSR (`block8`) kernels and HF pipeline.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, Phys. Rev. E 60(6), 7600-7603 (1999).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fractal_peft import assert_exact_budget_parity, compute_target_k, trainable_float_count
from fractal_peft.hf import FractalPeftConfig, FractalPeftModel, get_fractal_peft_model
from fractal_peft.hf.anchors import default_causal_lm_loss
from fractal_peft.kernels.triton_bsr16 import (
    bsr16_linear,
    compile_bsr16_topology,
)
from fractal_peft.tasks.llm import ByteLevelTestTokenizer, TinyGQAQwenForCausalLM


def _dense_from_tiles(
    tile_values: torch.Tensor,
    tile_rows: torch.Tensor,
    tile_cols: torch.Tensor,
    h_blocks: int,
    w_blocks: int,
    tile_size: int = 8,
) -> torch.Tensor:
    grid = torch.zeros(
        (h_blocks, w_blocks, tile_size, tile_size),
        device=tile_values.device,
        dtype=tile_values.dtype,
    )
    grid.index_put_((tile_rows.long(), tile_cols.long()), tile_values)
    return grid.permute(0, 2, 1, 3).reshape(h_blocks * tile_size, w_blocks * tile_size)


@pytest.mark.parametrize("k_tiles", [1, 7, 14, 31])
@pytest.mark.parametrize("m_rows", [1, 13, 33, 97])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_bsr8_triton_fwd_and_bwd_match_dense_reference(
    k_tiles: int,
    m_rows: int,
    dtype: torch.dtype,
) -> None:
    """Verify 2-tile-packed Tensor-Core BSR-8 forward, dX, and dTiles across odd/even tile counts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h_b, w_b = 7, 9  # 56 x 72 (not divisible by 16 -> exercises pure block8 dimensions!)
    rng = np.random.default_rng(100 + k_tiles * 17 + m_rows)
    flat_idx = rng.choice(h_b * w_b, size=k_tiles, replace=False)
    mask_np = np.zeros(h_b * w_b, dtype=bool)
    mask_np[flat_idx] = True
    mask_2d = mask_np.reshape(h_b, w_b)

    topo = compile_bsr16_topology(mask_2d, device=device, tile_size=8)
    torch.manual_seed(42 + k_tiles + m_rows)

    x_ref = torch.randn((m_rows, w_b * 8), device=device, dtype=dtype, requires_grad=True)
    tiles_ref = torch.randn((k_tiles, 8, 8), device=device, dtype=torch.float32, requires_grad=True)
    dy = torch.randn((m_rows, h_b * 8), device=device, dtype=dtype)

    x_bsr = x_ref.detach().clone().requires_grad_(True)
    tiles_bsr = tiles_ref.detach().clone().requires_grad_(True)

    y_bsr = bsr16_linear(x_bsr, tiles_bsr, topo)
    y_bsr.backward(dy)

    s_dense = _dense_from_tiles(tiles_ref, topo.tile_rows, topo.tile_cols, h_b, w_b, tile_size=8)
    y_ref = F.linear(x_ref, s_dense.to(dtype=dtype))
    y_ref.backward(dy)

    atol = 1e-4 if dtype == torch.float32 else (2.5e-2 if dtype == torch.bfloat16 else 5e-3)
    rtol = 1e-4 if dtype == torch.float32 else (2.5e-2 if dtype == torch.bfloat16 else 5e-3)

    assert torch.allclose(y_bsr, y_ref, atol=atol, rtol=rtol)
    assert x_bsr.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_bsr.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert tiles_bsr.grad is not None and tiles_ref.grad is not None
    dt_atol = 1e-4 if dtype == torch.float32 else 6e-2
    assert torch.allclose(tiles_bsr.grad, tiles_ref.grad, atol=dt_atol, rtol=rtol)


def test_bsr8_fp64_gradcheck() -> None:
    """Exact FP64 finite-difference autograd check for tile_size=8."""
    mask_2d = np.array([[True, False, True], [False, True, False]], dtype=bool)
    topo = compile_bsr16_topology(mask_2d, device="cpu", tile_size=8)
    torch.manual_seed(7)
    x = torch.randn((5, 24), dtype=torch.float64, requires_grad=True)
    tiles = torch.randn((3, 8, 8), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: bsr16_linear(a, b, topo), (x, tiles), eps=1e-6)


def test_qwen7b_block8_supercritical_spanning_and_exact_budget_parity() -> None:
    """Verify block8 restores eta(8) > 1 spanning on Qwen2.5-7B rectangular shapes at exact K."""
    for d_out, d_in in ((3584, 3584), (512, 3584), (18944, 3584)):
        k_lora = compute_target_k(d_out, d_in, rank=8, granularity="element")
        k_b16 = compute_target_k(d_out, d_in, rank=8, granularity="block16")
        k_b8 = compute_target_k(d_out, d_in, rank=8, granularity="block8")
        assert k_lora == k_b16 == k_b8
        k_tiles_8 = k_b8 // 64
        long_axis_8 = max(d_out, d_in) // 8
        assert k_tiles_8 > long_axis_8, (
            f"Expected super-critical eta(8) > 1 on ({d_out}, {d_in}), "
            f"got k_tiles_8={k_tiles_8} <= {long_axis_8}"
        )


@pytest.mark.parametrize("method", ["depin_cfisher_ip", "hybrid_lora_cfisher"])
@pytest.mark.parametrize("quantize_4bit", [False, True])
def test_hf_block8_roundtrip_depin_and_merge_exact_k(
    tmp_path: Path,
    method: str,
    quantize_4bit: bool,
) -> None:
    """End-to-end HF block8 adapter injection, exact-K parity, thermal depinning, save/load, and merge."""
    torch.manual_seed(19)
    tokenizer = ByteLevelTestTokenizer()
    base_a = TinyGQAQwenForCausalLM(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        num_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ff_size=256,
        max_len=128,
    )
    import copy

    base_b = copy.deepcopy(base_a)
    base_lora = copy.deepcopy(base_a)

    batch = {
        "input_ids": torch.randint(4, 90, (2, 24), dtype=torch.long),
        "attention_mask": torch.ones((2, 24), dtype=torch.long),
        "labels": torch.randint(4, 90, (2, 24), dtype=torch.long),
    }

    peft_lora = get_fractal_peft_model(
        base_lora,
        FractalPeftConfig(r=8, method="lora", granularity="block16", quantize_4bit=quantize_4bit),
    )
    peft_b8 = get_fractal_peft_model(
        base_a,
        FractalPeftConfig(
            r=8,
            method=method,
            granularity="block8",
            lora_rank=1,
            quantize_4bit=quantize_4bit,
            seed=123,
        ),
        tokenizer=tokenizer,
        task_batches=[batch, batch],
        loss_fn=default_causal_lm_loss,
    )

    assert_exact_budget_parity(
        {
            "lora": trainable_float_count(peft_lora),
            f"{method}_b8": trainable_float_count(peft_b8),
        }
    )

    opt = torch.optim.AdamW([p for p in peft_b8.parameters() if p.requires_grad], lr=3e-3)
    loss = default_causal_lm_loss(peft_b8, batch)
    loss.backward()
    opt.step()

    if method == "depin_cfisher_ip":
        stats = peft_b8.thermal_depin_step(optimizer=opt)
        assert stats["layers_depinned"] >= 1
        assert trainable_float_count(peft_b8) == trainable_float_count(peft_lora)

    save_dir = tmp_path / f"ckpt_{method}_{quantize_4bit}"
    peft_b8.save_pretrained(save_dir)
    reloaded = FractalPeftModel.from_pretrained(base_b, save_dir, quantize_4bit=quantize_4bit)
    assert trainable_float_count(reloaded) == trainable_float_count(peft_b8)

    test_ids = batch["input_ids"]
    with torch.no_grad():
        logits_orig = peft_b8(input_ids=test_ids).logits
        logits_rel = reloaded(input_ids=test_ids).logits
        assert torch.allclose(logits_orig, logits_rel, atol=1e-5)

    merged = reloaded.merge_and_unload(dequantize_4bit=True)
    assert trainable_float_count(merged) == 0
    with torch.no_grad():
        logits_merged = merged(input_ids=test_ids).logits
    if not quantize_4bit:
        assert torch.allclose(logits_orig, logits_merged, atol=1e-4)
