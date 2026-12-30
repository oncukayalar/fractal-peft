"""Offline HuggingFace wrapper, safetensors round-trip, 4-bit merge, and H9 registry tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from fractal_peft.adapters import assert_exact_budget_parity, trainable_float_count
from fractal_peft.continual import MAX_OBSTACLE_CLAMP, PorousObstacleRegistry
from fractal_peft.hf import (
    ADAPTER_WEIGHTS_NAME,
    CONFIG_NAME,
    UNIVERSAL_PRIOR_ANCHORS,
    FractalPeftConfig,
    FractalPeftModel,
    build_anchor_batches,
    default_causal_lm_loss,
    get_fractal_peft_model,
    resolve_target_linear_names,
)
from fractal_peft.kernels.triton_bsr16 import BSRSparseLinear, HybridBSRLoRALinear
from fractal_peft.quant.qfractal import NF4QuantizedLinear


class _MockCharTokenizer:
    """Deterministic offline byte/char tokenizer for fast CPU causal-LM tests."""

    vocab_size: int = 256
    pad_token_id: int = 0
    eos_token_id: int = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [(b % 250) + 2 for b in text.encode("utf-8")]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids


@dataclass
class _TinyLMOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor


class _TinyAttention(nn.Module):
    def __init__(
        self, d_model: int = 128, d_kv: int = 128, n_heads: int = 4, n_kv_heads: int = 4
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_head_dim = d_kv // n_kv_heads
        self.kv_group = n_heads // n_kv_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_kv, bias=False)
        self.v_proj = nn.Linear(d_model, d_kv, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.kv_head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.kv_head_dim).transpose(1, 2)
        if self.kv_group > 1:
            k = k.repeat_interleave(self.kv_group, dim=1)
            v = v.repeat_interleave(self.kv_group, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        return self.o_proj(y)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int = 128, d_ff: int = 384) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 128, d_kv: int = 128, d_ff: int = 384) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.self_attn = _TinyAttention(d_model=d_model, d_kv=d_kv)
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model=d_model, d_ff=d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyQwenSwiGLUCausalLM(nn.Module):
    """Offline Qwen2/Llama-style CausalLM with `d_out + d_in` divisible by 256 (`128+128=256`, `128+384=512`)."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        d_kv: int = 128,
        d_ff: int = 384,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "hidden_size": d_model,
            "num_hidden_layers": num_layers,
        }
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_TinyDecoderLayer(d_model=d_model, d_kv=d_kv, d_ff=d_ff) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        # Keep vocab_size=256 and d_model=128 (both % 16 == 0) so `exclude_modules=('lm_head',)` is tested
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> _TinyLMOutput:
        h = self.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(self.norm(h))
        loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return _TinyLMOutput(loss=loss, logits=logits)


def _make_base_model(seed: int = 1234) -> _TinyQwenSwiGLUCausalLM:
    torch.manual_seed(seed)
    model = _TinyQwenSwiGLUCausalLM()
    model.eval()
    return model


def _make_task_batches(
    seed: int = 77, num_batches: int = 2, batch_size: int = 4, seq_len: int = 24
) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    batches: list[dict[str, torch.Tensor]] = []
    for _ in range(num_batches):
        ids = torch.randint(2, 250, (batch_size, seq_len), generator=gen, dtype=torch.long)
        mask = torch.ones_like(ids)
        mask[:, -3:] = 0
        ids[:, -3:] = 0
        labels = ids.clone()
        labels[mask == 0] = -100
        batches.append({"input_ids": ids, "attention_mask": mask, "labels": labels})
    return batches


def test_universal_prior_anchors_and_causal_lm_loss() -> None:
    assert len(UNIVERSAL_PRIOR_ANCHORS) == 32
    assert len(set(UNIVERSAL_PRIOR_ANCHORS)) == 32
    assert any("Öncü Kayalar" in text and "Ayşe Erzan" in text for text in UNIVERSAL_PRIOR_ANCHORS)

    tok = _MockCharTokenizer()
    batches = build_anchor_batches(tok, batch_size=8, max_length=96)
    assert len(batches) == 4
    for batch in batches:
        assert batch["input_ids"].shape[0] == 8
        assert batch["input_ids"].shape[1] <= 96
        assert batch["input_ids"].shape == batch["attention_mask"].shape == batch["labels"].shape
        pad_mask = batch["attention_mask"] == 0
        if bool(pad_mask.any()):
            assert torch.all(batch["labels"][pad_mask] == -100)

    base = _make_base_model()
    loss_hf = default_causal_lm_loss(base, batches[0])
    assert loss_hf.ndim == 0 and torch.isfinite(loss_hf)

    class _RawLogitsOnlyLM(nn.Module):
        def __init__(self, inner: _TinyQwenSwiGLUCausalLM) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids).logits

    loss_raw = default_causal_lm_loss(_RawLogitsOnlyLM(base), batches[0])
    assert torch.allclose(loss_hf, loss_raw, atol=1e-6)


def test_config_json_roundtrip(tmp_path: Path) -> None:
    cfg = FractalPeftConfig(r=8, method="hybrid_lora_cfisher", target_modules=["q_proj", "v_proj"])
    assert isinstance(cfg.target_modules, tuple)
    assert FractalPeftConfig.from_dict(cfg.to_dict()) == cfg

    saved_file = cfg.save_pretrained(tmp_path)
    assert saved_file == tmp_path / CONFIG_NAME
    loaded = FractalPeftConfig.from_pretrained(tmp_path)
    assert loaded == cfg


def test_bit_exact_budget_parity_and_auto_prior_anchors() -> None:
    tok = _MockCharTokenizer()
    task_batches = _make_task_batches()
    methods = (
        "lora",
        "rosa_hybrid",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
        "random_sparse",
    )

    probe_model = _make_base_model()
    resolved = resolve_target_linear_names(
        probe_model,
        FractalPeftConfig().target_modules,
        FractalPeftConfig().exclude_modules,
        require_block16=True,
    )
    assert len(resolved) == 14
    assert "lm_head" not in resolved

    # 2 layers * (4 * 8*(128+128) + 3 * 8*(128+384)) = 2 * (8192 + 12288) = 40,960 floats
    expected_total_k = 40_960
    counts: dict[str, int] = {}

    for method in methods:
        base = _make_base_model(seed=555)
        cfg = FractalPeftConfig(
            r=8,
            lora_rank=1,
            method=method,
            granularity="block16",
            auto_prior_shield=True,
            calib_batches=2,
            seed=42,
        )
        peft_model = get_fractal_peft_model(
            base,
            cfg,
            tokenizer=tok,
            task_batches=task_batches,
        )
        cnt = peft_model.adapter_trainable_parameters()
        assert cnt == trainable_float_count(peft_model)
        assert cnt == expected_total_k
        counts[method] = cnt

        if method in ("depin_cfisher_ip", "hybrid_lora_cfisher"):
            assert peft_model.obstacle_registry is not None
            assert peft_model.obstacle_registry.is_initialized
            assert len(peft_model.obstacle_registry.obstacles) == 14

    assert_exact_budget_parity(counts)


@pytest.mark.parametrize("method", ["hybrid_lora_cfisher", "depin_cfisher_ip", "lora"])
def test_train_save_from_pretrained_and_merge_roundtrip(tmp_path: Path, method: str) -> None:
    tok = _MockCharTokenizer()
    task_batches = _make_task_batches(seed=99)
    eval_ids = task_batches[0]["input_ids"]

    base = _make_base_model(seed=2026)
    with torch.no_grad():
        logits_before = base(eval_ids).logits.clone()

    cfg = FractalPeftConfig(
        r=8,
        lora_rank=1,
        method=method,
        granularity="block16",
        calib_batches=2,
        seed=17,
    )
    peft_model = get_fractal_peft_model(
        base,
        cfg,
        tokenizer=tok,
        task_batches=task_batches,
    )
    assert peft_model.config == base.config
    assert peft_model.device.type == "cpu"

    opt = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=2e-2,
    )
    peft_model.train()
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        loss = default_causal_lm_loss(peft_model, task_batches[step_idx % len(task_batches)])
        loss.backward()
        opt.step()
    peft_model.eval()

    with torch.no_grad():
        logits_trained = peft_model(eval_ids).logits.clone()
    assert not torch.allclose(logits_before, logits_trained, atol=1e-4)

    ckpt_dir = tmp_path / f"ckpt_{method}"
    peft_model.save_pretrained(ckpt_dir)

    weights_file = ckpt_dir / ADAPTER_WEIGHTS_NAME
    assert (ckpt_dir / CONFIG_NAME).exists()
    assert weights_file.exists()
    # 40,960 fp32 floats (~164 KB) + compact uint16 coords + safetensors header < 220 KB
    assert 0 < weights_file.stat().st_size < 240_000

    saved_tensors = load_file(str(weights_file))
    if method in ("hybrid_lora_cfisher", "depin_cfisher_ip"):
        coord_keys = [k for k in saved_tensors if k.endswith(".tile_coords")]
        val_keys = [k for k in saved_tensors if k.endswith(".tile_values")]
        assert len(coord_keys) == 14
        assert len(val_keys) == 14
        for ck in coord_keys:
            assert saved_tensors[ck].dtype == torch.uint16
            assert saved_tensors[ck].ndim == 2 and saved_tensors[ck].shape[1] == 2
    if method in ("hybrid_lora_cfisher", "lora"):
        assert len([k for k in saved_tensors if k.endswith(".lora_A")]) == 14
        assert len([k for k in saved_tensors if k.endswith(".lora_B")]) == 14

    fresh_base = _make_base_model(seed=2026)
    reloaded = FractalPeftModel.from_pretrained(fresh_base, ckpt_dir)
    reloaded.eval()
    with torch.no_grad():
        logits_reloaded = reloaded(eval_ids).logits.clone()
    assert torch.allclose(logits_trained, logits_reloaded, atol=1e-5)

    merged_model = reloaded.merge_and_unload()
    merged_model.eval()
    assert trainable_float_count(merged_model) == 0
    for _, mod in merged_model.named_modules():
        assert not isinstance(mod, (BSRSparseLinear, HybridBSRLoRALinear))
    with torch.no_grad():
        logits_merged = merged_model(eval_ids).logits.clone()
    assert torch.allclose(logits_trained, logits_merged, atol=1e-5)


def test_quantize_4bit_roundtrip_and_merge(tmp_path: Path) -> None:
    tok = _MockCharTokenizer()
    task_batches = _make_task_batches(seed=314)
    eval_ids = task_batches[0]["input_ids"]

    cfg = FractalPeftConfig(
        r=8,
        lora_rank=1,
        method="hybrid_lora_cfisher",
        granularity="block16",
        quantize_4bit=True,
        nf4_blocksize=64,
        calib_batches=2,
        seed=9,
    )
    base_q = _make_base_model(seed=4080)
    peft_q = get_fractal_peft_model(
        base_q,
        cfg,
        tokenizer=tok,
        task_batches=task_batches,
    )
    assert peft_q.adapter_trainable_parameters() == 40_960
    for name in peft_q.target_names:
        wrapped = dict(peft_q.base_model.named_modules())[name]
        assert isinstance(wrapped, HybridBSRLoRALinear)
        assert isinstance(wrapped.base, NF4QuantizedLinear)

    opt = torch.optim.AdamW([p for p in peft_q.parameters() if p.requires_grad], lr=2e-2)
    peft_q.train()
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        loss = default_causal_lm_loss(peft_q, task_batches[step_idx % len(task_batches)])
        loss.backward()
        opt.step()
    peft_q.eval()

    with torch.no_grad():
        logits_q_trained = peft_q(eval_ids).logits.clone()

    ckpt_dir = tmp_path / "ckpt_qfractal"
    peft_q.save_pretrained(ckpt_dir)

    # 1) Reload into 4-bit base -> verify exact parity -> merge with dequantize_4bit=True -> exact fp32 parity
    reloaded_deq = FractalPeftModel.from_pretrained(_make_base_model(seed=4080), ckpt_dir)
    reloaded_deq.eval()
    with torch.no_grad():
        logits_q_reloaded = reloaded_deq(eval_ids).logits.clone()
    assert torch.allclose(logits_q_trained, logits_q_reloaded, atol=1e-5)

    target_names_copy = list(reloaded_deq.target_names)
    merged_linear = reloaded_deq.merge_and_unload(dequantize_4bit=True)
    merged_linear.eval()
    assert trainable_float_count(merged_linear) == 0
    named_linear = dict(merged_linear.named_modules())
    for name in target_names_copy:
        assert isinstance(named_linear[name], nn.Linear)
    with torch.no_grad():
        logits_deq_merged = merged_linear(eval_ids).logits.clone()
    assert torch.allclose(logits_q_trained, logits_deq_merged, atol=1e-5)

    # 2) Reload and merge with dequantize_4bit=False -> re-quantized NF4QuantizedLinear layers
    reloaded_nf4 = FractalPeftModel.from_pretrained(_make_base_model(seed=4080), ckpt_dir)
    merged_nf4 = reloaded_nf4.merge_and_unload(dequantize_4bit=False)
    merged_nf4.eval()
    assert trainable_float_count(merged_nf4) == 0
    named_nf4 = dict(merged_nf4.named_modules())
    for name in target_names_copy:
        assert isinstance(named_nf4[name], NF4QuantizedLinear)
    with torch.no_grad():
        logits_nf4_merged = merged_nf4(eval_ids).logits.clone()
    assert torch.isfinite(logits_nf4_merged).all()
    assert torch.mean((logits_q_trained - logits_nf4_merged).abs()).item() < 0.25


def test_bsr16_thermal_depin_step_preserves_exact_k() -> None:
    tok = _MockCharTokenizer()
    task_batches = _make_task_batches(seed=515)
    base = _make_base_model(seed=808)
    cfg = FractalPeftConfig(
        r=8,
        method="depin_cfisher_ip",
        granularity="block16",
        depin_fraction=0.25,
        calib_batches=2,
        seed=21,
    )
    peft_model = get_fractal_peft_model(base, cfg, tokenizer=tok, task_batches=task_batches)
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=2e-2)

    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        loss = default_causal_lm_loss(peft_model, task_batches[step_idx])
        loss.backward()
        opt.step()

    stats = peft_model.thermal_depin_step(task_batches=task_batches, optimizer=opt)
    assert stats["layers_depinned"] > 0
    assert stats["swapped_tiles"] > 0
    assert stats["total_swapped_floats"] == stats["swapped_tiles"] * 256
    assert peft_model.adapter_trainable_parameters() == 40_960

    opt.zero_grad(set_to_none=True)
    loss_after = default_causal_lm_loss(peft_model, task_batches[0])
    loss_after.backward()
    opt.step()
    assert torch.isfinite(loss_after)


def test_porous_obstacle_registry_3_stage_solidification_and_safetensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(1999)
    shapes = {"layer.0.q_proj": (8, 8), "layer.0.gate_proj": (24, 8)}

    prior_fisher = {name: rng.exponential(scale=1.0, size=shape) for name, shape in shapes.items()}
    reg = PorousObstacleRegistry()
    assert not reg.is_initialized
    reg.initialize_from_prior(prior_fisher, seed=10)
    assert reg.is_initialized
    assert reg.stage_count == 0

    prev_obstacles = {k: v.copy() for k, v in reg.obstacles.items()}
    for arr in prev_obstacles.values():
        assert np.all(arr >= 0.0)
        assert np.all(arr <= MAX_OBSTACLE_CLAMP)

    for stage_idx in range(1, 4):
        stage_fisher = {
            name: rng.exponential(scale=float(stage_idx), size=shape)
            for name, shape in shapes.items()
        }
        perm = reg.compute_stage_permeability(
            stage_fisher, obstacle_exponent=2.0, seed=stage_idx * 100
        )
        for name, p_arr in perm.items():
            assert p_arr.shape == shapes[name]
            assert np.all(p_arr > 0.0) and np.all(p_arr <= 1.0)

        summary = reg.solidify_stage(
            stage_fisher,
            solidification_rate=0.90,
            stage_name=f"domain_{stage_idx}",
            seed=stage_idx * 100,
        )
        assert int(summary["stage"]) == stage_idx
        assert reg.stage_count == stage_idx
        assert 0.0 < summary["mean_saturation"] <= summary["p90_saturation"] <= MAX_OBSTACLE_CLAMP

        for name, cur_obs in reg.obstacles.items():
            assert np.all(cur_obs >= prev_obstacles[name])
            assert np.all(cur_obs < 1.0)
            assert np.all(cur_obs <= MAX_OBSTACLE_CLAMP)
            prev_obstacles[name] = cur_obs.copy()

    assert reg.stage_count == 3
    assert len(reg.history) == 3

    save_path = tmp_path / "obstacles_stage3.safetensors"
    reg.save(save_path)
    assert save_path.exists()

    loaded = PorousObstacleRegistry.load(save_path)
    assert loaded.stage_count == 3
    assert loaded.history == reg.history
    assert set(loaded.obstacles.keys()) == set(reg.obstacles.keys())
    for name in reg.obstacles:
        assert np.array_equal(loaded.obstacles[name], reg.obstacles[name])


def test_end_to_end_two_stage_continual_merging_with_registry() -> None:
    tok = _MockCharTokenizer()
    stage1_batches = _make_task_batches(seed=101)
    stage2_batches = _make_task_batches(seed=202)

    base = _make_base_model(seed=7000)
    registry = PorousObstacleRegistry()
    cfg = FractalPeftConfig(
        r=8,
        lora_rank=1,
        method="hybrid_lora_cfisher",
        granularity="block16",
        calib_batches=2,
        seed=42,
    )

    # Stage 1 initializes `registry` from Universal Prior Anchors automatically
    m1 = get_fractal_peft_model(
        base,
        cfg,
        tokenizer=tok,
        task_batches=stage1_batches,
        obstacle_registry=registry,
    )
    assert registry.is_initialized
    assert m1._last_task_tile_fisher is not None
    registry.solidify_stage(m1._last_task_tile_fisher, solidification_rate=0.90, stage_name="sql")
    assert registry.stage_count == 1
    base_after_s1 = m1.merge_and_unload()

    # Stage 2 reuses initialized `registry` directly without needing tokenizer/prior_batches
    m2 = get_fractal_peft_model(
        base_after_s1,
        cfg,
        task_batches=stage2_batches,
        obstacle_registry=registry,
    )
    assert m2.adapter_trainable_parameters() == 40_960
    assert m2._last_task_tile_fisher is not None
    registry.solidify_stage(
        m2._last_task_tile_fisher, solidification_rate=0.90, stage_name="biomed"
    )
    assert registry.stage_count == 2
    base_after_s2 = m2.merge_and_unload()
    assert trainable_float_count(base_after_s2) == 0
