"""Regression tests guarding every critical and major finding from the Stage 1 adversarial audit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from fractal_peft.adapters import (
    HybridLoRASparseLinear,
    _depin_single_mask_2d,
    inject_adapters,
)
from fractal_peft.continual import DEFAULT_OBSTACLE_FILENAME, PorousObstacleRegistry
from fractal_peft.hf import FractalPeftConfig, FractalPeftModel, get_fractal_peft_model
from fractal_peft.ip_kernels import _directional_inertia_weight, box_count_df_numba
from fractal_peft.kernels.triton_bsr16 import BSRSparseLinear, bsr16_linear, compile_bsr16_topology
from fractal_peft.ordering import compute_fiedler_ordering
from fractal_peft.quant.qfractal import (
    NF4QuantizedLinear,
    compute_streamed_tile_fisher,
    fast_nf4_eval_cache,
)
from fractal_peft.tasks.llm import temporary_gpu_lm_head, unwrap_adapters
from fractal_peft.tasks.llm_continual import DOMAIN_MAX_NEW_TOKENS
from fractal_peft.tasks.public_benchmarks import _GSM8K_ANS_RE


class _TinySwiGLULM(nn.Module):
    def __init__(self, hidden: int = 32, ff: int = 64, vocab: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(use_cache=False)
        self.emb = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, ff, bias=False)
        self.up_proj = nn.Linear(hidden, ff, bias=False)
        self.down_proj = nn.Linear(ff, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        h = self.emb(input_ids)
        h = h + self.q_proj(h)
        h = h + self.down_proj(torch.nn.functional.silu(self.gate_proj(h)) * self.up_proj(h))
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1)
            )
        return SimpleNamespace(logits=logits, loss=loss)


def _dummy_batches(vocab: int = 32) -> list[dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, vocab, (2, 6), generator=g)
    return [{"input_ids": ids, "labels": ids.clone()}]


def test_domain_max_new_tokens_t1_sql_covers_mistral() -> None:
    assert DOMAIN_MAX_NEW_TOKENS["t1_sql"] >= 136


def test_box_count_df_full_grid_rectangular_and_inertia_clamp() -> None:
    arr_left = np.zeros((32, 224), dtype=bool)
    arr_left[:, 5] = True
    arr_mid = np.zeros((32, 224), dtype=bool)
    arr_mid[:, 112] = True
    assert box_count_df_numba(arr_left) == pytest.approx(1.0)
    assert box_count_df_numba(arr_mid) == pytest.approx(1.0)
    for d in (0, 1, 2, 3):
        w = _directional_inertia_weight(d, field_bias=3.0)
        assert 0.0 <= w <= 1.0


def test_vein_fraction_uses_exact_vein_masks_without_baseline_inflation() -> None:
    reg = PorousObstacleRegistry()
    rng = np.random.default_rng(0)
    prior = rng.uniform(0.0, 1.0, size=(10, 10))
    task = rng.uniform(0.0, 1.0, size=(10, 10))
    mask = np.zeros((10, 10), dtype=bool)
    mask[0, 0] = True
    reg.initialize_from_prior({"w": prior}, seed=0)
    stats = reg.solidify_stage(
        {"w": task},
        stage_name="s0",
        seed=0,
        active_masks={"w": mask},
        solidification_mode="invaded",
        vein_hardness=0.98,
    )
    assert stats["vein_fraction"] == pytest.approx(0.01)


def test_depin_single_mask_zero_breach_on_fully_sealed_perimeter() -> None:
    mask = np.zeros((8, 8), dtype=bool)
    mask[:, 3] = True
    drive = np.ones((8, 8), dtype=np.float64)
    # Seal all neighbors of column 3 (cols 2 and 4)
    drive[:, 2] = 0.0
    drive[:, 4] = 0.0
    mag = np.ones((8, 8), dtype=np.float64)
    ident = np.arange(8, dtype=np.int64)
    new_mask, swapped = _depin_single_mask_2d(
        mask_native=mask,
        mag_native=mag,
        drive_native=drive,
        pi_r=ident,
        pi_c=ident,
        granularity="element",
        depin_fraction=0.25,
        seed=0,
    )
    assert swapped == 0
    assert np.array_equal(new_mask, mask)


def test_save_and_from_pretrained_preserve_registry_and_veins(tmp_path: Path) -> None:
    torch.manual_seed(11)
    batches = _dummy_batches()
    base1 = _TinySwiGLULM()
    reg = PorousObstacleRegistry()
    prior_tile = {
        "q_proj": np.ones((4, 4), dtype=np.float64),
        "gate_proj": np.ones((8, 4), dtype=np.float64),
        "up_proj": np.ones((8, 4), dtype=np.float64),
        "down_proj": np.ones((4, 8), dtype=np.float64),
    }
    reg.initialize_from_prior(prior_tile, seed=0)
    vein_q = np.zeros((4, 4), dtype=bool)
    vein_q[:, :2] = True
    reg.solidify_stage(
        prior_tile,
        stage_name="s0",
        seed=0,
        active_masks={
            "q_proj": vein_q,
            "gate_proj": np.zeros((8, 4), dtype=bool),
            "up_proj": np.zeros((8, 4), dtype=bool),
            "down_proj": np.zeros((4, 8), dtype=bool),
        },
        solidification_mode="invaded",
    )
    cfg = FractalPeftConfig(
        r=2,
        method="depin_cfisher_ip",
        granularity="block8",
        target_modules=("q_proj", "gate_proj", "up_proj", "down_proj"),
        calib_batches=1,
        depin_fraction=0.25,
    )
    peft1 = get_fractal_peft_model(base1, cfg, task_batches=batches, obstacle_registry=reg)
    peft1.thermal_depin_step(task_batches=batches)
    assert peft1._depin_steps == 1
    save_dir = tmp_path / "ckpt"
    peft1.save_pretrained(save_dir)
    assert (save_dir / DEFAULT_OBSTACLE_FILENAME).exists()

    base2 = _TinySwiGLULM()
    base2.load_state_dict(base1.state_dict(), strict=False)
    peft2 = FractalPeftModel.from_pretrained(base2, save_dir)
    assert peft2.obstacle_registry is not None
    assert peft2._depin_steps == 1
    peft2.thermal_depin_step(task_batches=batches)
    q_mod = peft2.base_model.q_proj
    assert isinstance(q_mod, BSRSparseLinear)
    rows = q_mod.tile_rows.cpu().numpy()
    cols = q_mod.tile_cols.cpu().numpy()
    assert not any(bool(vein_q[r, c]) for r, c in zip(rows, cols, strict=True))

    # Reject unknown checkpoint key
    bad_dir = tmp_path / "bad_key"
    peft1.save_pretrained(bad_dir)
    weights_p = bad_dir / "fractal_adapter_model.safetensors"
    sd = load_file(str(weights_p))
    sd["rogue.unexpected_key"] = torch.zeros(1)
    save_file(sd, str(weights_p))
    with pytest.raises(ValueError, match="Unexpected checkpoint key"):
        FractalPeftModel.from_pretrained(_TinySwiGLULM(), bad_dir)

    # Reject asymmetric partial checkpoint keys
    partial_dir = tmp_path / "partial_key"
    peft1.save_pretrained(partial_dir)
    pw = partial_dir / "fractal_adapter_model.safetensors"
    psd = load_file(str(pw))
    del psd["q_proj.tile_coords"]
    save_file(psd, str(pw))
    with pytest.raises(ValueError, match="Incomplete tile checkpoint keys"):
        FractalPeftModel.from_pretrained(_TinySwiGLULM(), partial_dir)

    # Reject save_pretrained after merge_and_unload
    peft2.merge_and_unload()
    with pytest.raises(RuntimeError, match="Cannot save_pretrained"):
        peft2.save_pretrained(tmp_path / "post_merge")


def test_adamw_warm_variance_and_grad_reset_on_thermal_depin() -> None:
    torch.manual_seed(3)
    batches = _dummy_batches()
    base = _TinySwiGLULM()
    cfg = FractalPeftConfig(
        r=2,
        method="depin_cfisher_ip",
        granularity="block8",
        target_modules=("q_proj",),
        calib_batches=1,
        depin_fraction=0.5,
    )
    peft = get_fractal_peft_model(base, cfg, task_batches=batches, prior_batches=batches)
    q_mod = peft.base_model.q_proj
    assert isinstance(q_mod, BSRSparseLinear)
    opt = torch.optim.AdamW([q_mod.tile_values], lr=1e-2)
    # Simulate long training (T=500) so global AdamW bias correction ~ 1.0
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = peft(**batches[0])
        out.loss.backward()
        opt.step()
    # Set steady-state bias-corrected variance matching T=2000 (3 steps only fill 1-0.999^3)
    opt.state[q_mod.tile_values]["exp_avg_sq"].div_(1.0 - 0.999**3)
    opt.state[q_mod.tile_values]["step"] = torch.tensor(2000.0)
    # Populate stale .grad to verify reset
    q_mod.tile_values.grad = torch.ones_like(q_mod.tile_values)
    old_coords = {
        (int(r), int(c))
        for r, c in zip(q_mod.tile_rows.tolist(), q_mod.tile_cols.tolist(), strict=True)
    }
    res = peft.thermal_depin_step(task_batches=batches, optimizer=opt)
    assert res["swapped_tiles"] > 0
    assert q_mod.tile_values.grad is None
    new_coords = [
        (int(r), int(c))
        for r, c in zip(q_mod.tile_rows.tolist(), q_mod.tile_cols.tolist(), strict=True)
    ]
    regrown = [i for i, rc in enumerate(new_coords) if rc not in old_coords]
    assert regrown
    # First AdamW step on regrown tile with steady-state gradient must NOT spike ~3.16x lr
    v_warm = float(opt.state[q_mod.tile_values]["exp_avg_sq"][regrown].mean().item())
    assert v_warm > 0.0
    q_mod.tile_values.grad = torch.full_like(q_mod.tile_values, v_warm**0.5)
    before = q_mod.tile_values.detach().clone()
    opt.step()
    delta = (q_mod.tile_values.detach() - before)[regrown].abs().max().item()
    assert delta < 0.005, f"AdamW step spike detected on regrown tile: {delta} vs ~0.001 expected"


def test_streamed_tile_fisher_reentrant_ckpt_recurrent_and_empty_batches() -> None:
    class _CkptEmbLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(16, 16)
            self.lin = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.emb(x)
            h = checkpoint(lambda t: self.lin(t).tanh(), h, use_reentrant=True)
            return h.pow(2).mean()

    torch.manual_seed(0)
    m_ckpt = _CkptEmbLM()
    bx = torch.randint(0, 16, (2, 4))
    res = compute_streamed_tile_fisher(
        m_ckpt, ["lin"], [bx], lambda m, b: m(b), device="cpu", num_batches=1, block_size=8
    )
    assert float(res["lin"].sum()) > 0.0

    with pytest.raises(ValueError, match="0 batches"):
        compute_streamed_tile_fisher(
            m_ckpt, ["lin"], [], lambda m, b: m(b), device="cpu", num_batches=1, block_size=8
        )

    # Recurrent / weight-shared module invoked twice in one forward pass
    class _RecurrentM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(self.lin(x).tanh()).pow(2).mean()

    m_rec = _RecurrentM()
    rx = torch.randn(2, 16)
    streamed = compute_streamed_tile_fisher(
        m_rec, ["lin"], [rx], lambda m, b: m(b), device="cpu", num_batches=1, block_size=8
    )["lin"]
    m_rec.zero_grad(set_to_none=True)
    m_rec.lin.weight.requires_grad_(True)
    m_rec(rx).backward()
    g = m_rec.lin.weight.grad.detach().float().numpy().astype(np.float64)
    ref = g.reshape(2, 8, 2, 8).__pow__(2).mean(axis=(1, 3))
    assert np.allclose(streamed, ref, rtol=1e-5, atol=1e-8)


def test_nf4_apply_preserves_absmax_fp32_and_clears_eval_cache() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 64, dtype=torch.float32)
    q = NF4QuantizedLinear.from_weight(w, blocksize=64, compute_dtype=torch.float32)
    with fast_nf4_eval_cache(q):
        _ = q(torch.randn(2, 64))
        assert q._eval_weight_cache is not None
        q.to(dtype=torch.bfloat16)
        assert q.absmax.dtype == torch.float32
        assert q._eval_weight_cache is None


def test_bsr16_linear_rejects_int_weights_and_unwrap_handles_bsr() -> None:
    mask = np.zeros((2, 2), dtype=bool)
    mask[0, 0] = True
    topo = compile_bsr16_topology(mask, device="cpu", tile_size=8)
    with pytest.raises(TypeError, match="tile_values"):
        bsr16_linear(torch.randn(2, 16), torch.zeros((1, 8, 8), dtype=torch.int32), topo)

    lin = nn.Linear(16, 16, bias=False)
    wrap = nn.Sequential(BSRSparseLinear(lin, tile_mask=mask, tile_size=8))
    unwrap_adapters(wrap)
    assert isinstance(wrap[0], nn.Linear)


def test_temporary_gpu_lm_head_does_not_evict_buffer_only_gpu_module() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for buffer-only GPU lm_head regression")
    q_head = NF4QuantizedLinear.from_weight(torch.randn(16, 64), blocksize=64).to("cuda")
    m = nn.Module()
    m.lm_head = q_head
    m.model = nn.Module()
    m.model.embed_tokens = nn.Embedding(16, 64)
    m._cpu_embed_and_head = True
    with temporary_gpu_lm_head(m, "cuda"):
        pass
    assert q_head.packed_weight.device.type == "cuda"


def test_inject_adapters_exact_k_and_hybrid_alignment_and_ordering_fp64() -> None:
    m = nn.Sequential(nn.Linear(64, 128, bias=False))
    with pytest.raises(ValueError, match="cannot match"):
        inject_adapters(
            nn.Sequential(nn.Linear(1536, 896, bias=False)),
            ["0"],
            method="lora",
            rank=1,
            granularity="block16",
        )
    # (128, 64) r=8 block16: unit_k=192, target_k=1536; lora_r=4 -> 768 + 768 (3 tiles of 256)
    f = {"0": np.random.default_rng(0).random((128, 64))}
    wrapped, info = inject_adapters(
        m,
        ["0"],
        method="hybrid_lora_cfisher",
        rank=8,
        granularity="block16",
        fisher_dict=f,
        prior_fisher_dict=f,
    )
    assert isinstance(wrapped[0], HybridLoRASparseLinear)
    assert info["adapter_params"] == 1536

    w64 = torch.randn(8, 8, dtype=torch.float64)
    pi_r, pi_c = compute_fiedler_ordering(w64)
    assert pi_r.shape == (8,) and pi_c.shape == (8,)
    m_gsm = _GSM8K_ANS_RE.search("Total is #### $1,234.50")
    assert m_gsm is not None and m_gsm.group(1) == "1,234.50"
