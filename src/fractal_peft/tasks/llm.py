"""Domain 4 (Scale-Up): Multi-Billion Causal LLM Compositional Protocol Adaptation & Forgetting.

Supports HuggingFace Causal LMs (default flagship: `Qwen/Qwen2.5-7B`, 7.6B parameters,
112 adapted GQA attention projections with exact 256-divisible dimensions) as well as
an offline pure-PyTorch `tiny-qwen-test` GQA causal transformer for fast CPU unit testing.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import math
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_peft.adapters import (
    ALL_METHODS,
    CONTRASTIVE_METHODS,
    DEPIN_METHODS,
    HybridLoRASparseLinear,
    LoRALinear,
    SparseMaskLinear,
    adapter_float_count,
    compute_target_k,
    inject_adapters,
    thermal_depin_adapters,
    trainable_float_count,
)
from fractal_peft.fisher import compute_empirical_fisher, compute_fisher_and_grad_orderings
from fractal_peft.ip_kernels import DEFAULT_FIELD_BIAS
from fractal_peft.metrics import effective_rank
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks import TaskRunResult

TITAN_MOD: int = 23
TITAN_VAL_MAX: int = 15
SPLIT_SEED: int = 42

OP_SPECS: tuple[tuple[str, str], ...] = (
    ("<@>", "2*{a} + 3*{b} + 5"),
    ("<#>", "{a}*{b} + {a} + 1"),
    ("<$>", "3*{a} - {b} + 23"),
)

TEMPLATE_PAIRS: tuple[tuple[int, int, bool], ...] = (
    (0, 1, True),
    (1, 2, True),
    (2, 0, True),
    (0, 2, True),
    (1, 0, True),
    (2, 1, True),
    (0, 1, False),
    (1, 2, False),
    (2, 0, False),
    (0, 2, False),
    (1, 0, False),
    (2, 1, False),
)

FALLBACK_WIKI_PARAGRAPHS: tuple[str, ...] = (
    "Percolation theory describes the behavior of a network when nodes or links are added or removed. "
    "Near the critical threshold, spanning clusters exhibit scale-invariant fractal geometry characterized "
    "by universal critical exponents across two-dimensional and three-dimensional lattices.",
    "In statistical mechanics, self-organized criticality refers to dynamical systems that naturally evolve "
    "toward a critical point without fine-tuning an external control parameter, producing power-law avalanche "
    "size distributions and long-range spatiotemporal correlations.",
    "Parameter-efficient fine-tuning adapts large pretrained neural architectures to downstream domains by "
    "updating only a small fraction of weights while keeping the backbone frozen, reducing memory overhead "
    "and mitigating catastrophic forgetting on scarce supervision.",
    "The singular value decomposition factorizes any real or complex matrix into orthogonal input and output "
    "bases scaled by non-negative singular values, determining both algebraic rank and spectral entropy.",
    "MuJoCo simulates articulated rigid-body dynamics in generalized coordinates with smooth contact mechanics, "
    "enabling reproducible locomotion benchmarks under morphological and frictional perturbations.",
    "Satellite remote sensing classifies land cover and agricultural patterns across multispectral bands, "
    "requiring robust visual representations that transfer across seasonal and geographic shifts.",
    "Causal language models factorize joint sequence probabilities autoregressively using masked multi-head "
    "self-attention, grouped-query key-value projections, and position-wise feed-forward networks.",
    "Empirical Fisher information estimates local loss-surface curvature from squared first-order gradients, "
    "identifying sensitive parameter subspaces during early adaptation on downstream tasks.",
)

FALLBACK_PRIOR_PARAGRAPHS: tuple[str, ...] = (
    "Thermodynamic equilibrium in disordered magnetic systems balances configurational entropy against "
    "pairwise exchange interactions across quenched random coupling topologies.",
    "Digital signal processing decomposes non-stationary waveforms into localized time-frequency atoms "
    "using orthogonal wavelet filter banks and polyphase decimation cascades.",
    "Distributed consensus algorithms maintain replicated state-machine safety across asynchronous networks "
    "by requiring quorum intersection between leader election and log commitment phases.",
    "Oceanic thermohaline circulation transports heat and dissolved carbon from equatorial surface waters "
    "toward high-latitude sinking regions driven by salinity and temperature density gradients.",
)


@dataclass(frozen=True)
class TitanExample:
    """Single compositional symbolic-operator reasoning example."""

    prompt: str
    completion: str
    step1_val: int
    final_val: int
    template_id: int


def _eval_op_raw(op_id: int, a: int, b: int) -> tuple[int, str, int]:
    if op_id == 0:
        raw = 2 * a + 3 * b + 5
        trace = f"{2 * a} + {3 * b} + 5 = {raw}"
    elif op_id == 1:
        raw = a * b + a + 1
        trace = f"{a * b} + {a} + 1 = {raw}"
    elif op_id == 2:
        raw = 3 * a - b + TITAN_MOD
        trace = f"{3 * a} - {b} + {TITAN_MOD} = {raw}"
    else:
        raise ValueError(f"Invalid op_id={op_id}")
    return raw, trace, raw % TITAN_MOD


def _format_titan_example(x: int, y: int, z: int, template_id: int) -> TitanExample:
    op1_id, op2_id, left_assoc = TEMPLATE_PAIRS[template_id]
    sym1, _ = OP_SPECS[op1_id]
    sym2, _ = OP_SPECS[op2_id]

    if left_assoc:
        expr_str = f"(x {sym1} y) {sym2} z"
        _, tr1, s1 = _eval_op_raw(op1_id, x, y)
        _, tr2, s2 = _eval_op_raw(op2_id, s1, z)
        step1_str = f"{x} {sym1} {y}: {tr1}; mod 23 = {s1}"
        step2_str = f"{s1} {sym2} {z}: {tr2}; mod 23 = {s2}"
    else:
        expr_str = f"x {sym1} (y {sym2} z)"
        _, tr1, s1 = _eval_op_raw(op2_id, y, z)
        _, tr2, s2 = _eval_op_raw(op1_id, x, s1)
        step1_str = f"{y} {sym2} {z}: {tr1}; mod 23 = {s1}"
        step2_str = f"{x} {sym1} {s1}: {tr2}; mod 23 = {s2}"

    prompt = f"Protocol Titan-23:\nx = {x}, y = {y}, z = {z}. Evaluate R = {expr_str}.\nSolution:\n"
    completion = f"Step 1 ({step1_str}).\nStep 2 ({step2_str}).\nFinal Answer: {s2}"
    return TitanExample(
        prompt=prompt,
        completion=completion,
        step1_val=int(s1),
        final_val=int(s2),
        template_id=int(template_id),
    )


def build_titan31_splits(
    train_per_template: int = 32,
    val_per_template: int = 10,
    test_per_template: int = 30,
    seed: int = SPLIT_SEED,
) -> dict[str, list[TitanExample]]:
    """Construct strictly disjoint train/val/test splits across all 12 compositional templates."""
    n_templates = len(TEMPLATE_PAIRS)
    per_t = train_per_template + val_per_template + test_per_template
    total_needed = n_templates * per_t
    total_space = TITAN_VAL_MAX**3  # 3,375 unique (x, y, z) in {1..15}^3 (mod 23)
    if total_needed > total_space:
        raise ValueError(f"Requested {total_needed} > {total_space} unique triples")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_space)[:total_needed]

    def _decode(code: int) -> tuple[int, int, int]:
        x = (code // (TITAN_VAL_MAX * TITAN_VAL_MAX)) + 1
        rem = code % (TITAN_VAL_MAX * TITAN_VAL_MAX)
        y = (rem // TITAN_VAL_MAX) + 1
        z = (rem % TITAN_VAL_MAX) + 1
        return int(x), int(y), int(z)

    train_ex: list[TitanExample] = []
    val_ex: list[TitanExample] = []
    test_ex: list[TitanExample] = []
    seen_triples: set[tuple[int, int, int]] = set()

    cursor = 0
    for tid in range(n_templates):
        for split_list, count in (
            (train_ex, train_per_template),
            (val_ex, val_per_template),
            (test_ex, test_per_template),
        ):
            for _ in range(count):
                triple = _decode(int(perm[cursor]))
                cursor += 1
                if triple in seen_triples:
                    raise AssertionError("Duplicate triple detected across Titan-31 splits")
                seen_triples.add(triple)
                split_list.append(_format_titan_example(*triple, template_id=tid))

    # Deterministically shuffle each split so templates are interleaved across batches
    rng_shuf = np.random.default_rng(seed + 101)
    train_ex = [train_ex[i] for i in rng_shuf.permutation(len(train_ex))]
    val_ex = [val_ex[i] for i in rng_shuf.permutation(len(val_ex))]
    test_ex = [test_ex[i] for i in rng_shuf.permutation(len(test_ex))]
    return {"train": train_ex, "val": val_ex, "test": test_ex}


def build_standard_math_retention_set(count: int = 100, seed: int = 777) -> list[tuple[str, int]]:
    """Build 1-shot standard decimal 2-step arithmetic problems to test zero-replay math retention."""
    rng = np.random.default_rng(seed)
    items: list[tuple[str, int]] = []
    for _ in range(count):
        a = int(rng.integers(6, 25))
        b = int(rng.integers(4, 15))
        c = int(rng.integers(5, 30))
        ans = a * b + c
        prompt = (
            "Example:\n"
            "Question: A lab has 10 racks with 5 vials each, plus 7 spare vials. Total vials?\n"
            "Answer: 10 * 5 = 50. 50 + 7 = 57. Final Answer: 57\n\n"
            f"Question: A facility packs {a} trays with {b} sensors each, plus {c} spare sensors. Total sensors?\n"
            "Answer:"
        )
        items.append((prompt, int(ans)))
    return items


class ByteLevelTestTokenizer:
    """Offline byte-level tokenizer used strictly for `tiny-qwen-test` CPU unit tests."""

    vocab_size: int = 260
    pad_token_id: int = 256
    eos_token_id: int = 257

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            seq = [int(x) for x in ids.detach().cpu().tolist()]
        else:
            seq = [int(x) for x in ids]
        raw = bytes([b for b in seq if 0 <= b < 256])
        return raw.decode("utf-8", errors="replace")


class _TinyGQAAttention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden_size // n_heads
        self.kv_group = n_heads // n_kv_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_group > 1:
            k = k.repeat_interleave(self.kv_group, dim=1)
            v = v.repeat_interleave(self.kv_group, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_size)
        return self.o_proj(y)


class _TinyQwenBlock(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int, ff_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.self_attn = _TinyGQAAttention(hidden_size, n_heads, n_kv_heads)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, ff_size, bias=False)
        self.fc2 = nn.Linear(ff_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x))
        x = x + self.fc2(F.silu(self.fc1(self.ln2(x))))
        return x


@dataclass
class _CausalLMOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor


class TinyGQAQwenForCausalLM(nn.Module):
    """Offline GQA Causal LM matching HuggingFace Qwen2 layer naming (`model.layers.i.self_attn.*`)."""

    def __init__(
        self,
        vocab_size: int = 260,
        hidden_size: int = 256,
        num_layers: int = 2,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        ff_size: int = 512,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(max_len, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_TinyQwenBlock(hidden_size, n_heads, n_kv_heads, ff_size) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> _CausalLMOutput:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        h = self.embed_tokens(input_ids) + self.pos_emb(pos % self.pos_emb.num_embeddings)
        for blk in self.model.layers:
            h = blk(h)
        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return _CausalLMOutput(loss=loss, logits=logits)


def get_llm_attention_target_names(model: nn.Module) -> list[str]:
    """Discover all `self_attn.{q,k,v,o}_proj` nn.Linear modules in `model`."""
    suffixes = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    targets: list[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(s) for s in suffixes):
            if mod.out_features % 16 != 0 or mod.in_features % 16 != 0:
                raise ValueError(
                    f"Layer {name} shape {tuple(mod.weight.shape)} not divisible by 16"
                )
            targets.append(name)
    if not targets:
        raise ValueError("No self_attn.{q,k,v,o}_proj linear layers found in model")
    return targets


def unwrap_adapters(model: nn.Module) -> nn.Module:
    """Restore frozen base linear modules in-place (zero-copy reset between runs)."""
    from fractal_peft.kernels.triton_bsr16 import BSRSparseLinear, HybridBSRLoRALinear

    replacements: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(
            mod,
            (
                LoRALinear,
                SparseMaskLinear,
                HybridLoRASparseLinear,
                BSRSparseLinear,
                HybridBSRLoRALinear,
            ),
        ):
            replacements.append((name, mod.base))
    for dotted, base_lin in replacements:
        parts = dotted.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], base_lin)
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return model


def _weight_fingerprint(model: nn.Module, target_names: list[str]) -> str:
    named = dict(model.named_modules())
    h = hashlib.blake2b(digest_size=16)
    for name in (target_names[0], target_names[-1]):
        w = named[name].weight.detach().float().cpu().numpy()
        h.update(np.ascontiguousarray(w[:16, :16]).tobytes())
    return h.hexdigest()


def _move_tensors_to_device(obj: Any, device: torch.device | str) -> Any:
    """Recursively move tensors inside nested tuples/lists/dicts to `device`."""
    dev = torch.device(device)
    if isinstance(obj, torch.Tensor):
        return obj.to(dev) if obj.device != dev else obj
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_device(v, dev) for v in obj)
    if isinstance(obj, list):
        return [_move_tensors_to_device(v, dev) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors_to_device(v, dev) for k, v in obj.items()}
    return obj


def enable_cpu_embed_and_head(
    model: nn.Module,
    gpu_device: torch.device | str,
    cpu_offload_layers: int = 0,
) -> nn.Module:
    """Keep `embed_tokens`, `lm_head`, and optionally the first `N` decoder layers in CPU RAM.

    During `torch.enable_grad()` training/Fisher passes and full-sequence `no_grad()` evaluation
    (e.g. WikiText-2 NLL), `(B, L, V)` logits and FP32 cross-entropy stay on CPU (`0 MB` GPU logits
    VRAM). During single-step `@torch.no_grad()` `.generate()` or `logits_to_keep=1` MMLU passes
    (`out.ndim < 3 or out.shape[1] <= 2`), `lm_head` forwards bf16 logits back to `gpu_device`.
    """
    gpu_dev = torch.device(gpu_device)
    if getattr(model, "_cpu_embed_and_head", False):
        return model
    inner = getattr(model, "model", None)
    embed_mod = getattr(inner, "embed_tokens", None) if inner is not None else None
    head_mod = getattr(model, "lm_head", None)
    if not isinstance(embed_mod, nn.Module) or not isinstance(head_mod, nn.Module):
        return model.to(gpu_dev)

    layers_mod = getattr(inner, "layers", None) if inner is not None else None
    n_off = (
        max(0, min(int(cpu_offload_layers), len(layers_mod)))
        if isinstance(layers_mod, nn.ModuleList)
        else 0
    )

    embed_mod.to("cpu")
    head_mod.to("cpu")
    if inner is not None:
        for child_name, child_mod in inner.named_children():
            if child_name == "embed_tokens":
                continue
            if child_name == "layers" and n_off > 0 and isinstance(layers_mod, nn.ModuleList):
                for idx, lyr in enumerate(layers_mod):
                    lyr.to("cpu" if idx < n_off else gpu_dev)
            else:
                child_mod.to(gpu_dev)
    for top_name, top_mod in model.named_children():
        if top_name not in ("model", "lm_head"):
            top_mod.to(gpu_dev)

    def _embed_pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        embed_dev = (
            _m.weight.device
            if hasattr(_m, "weight") and isinstance(_m.weight, torch.Tensor)
            else torch.device("cpu")
        )
        if args and isinstance(args[0], torch.Tensor) and args[0].device != embed_dev:
            return (args[0].to(embed_dev), *args[1:])
        return None

    def _embed_post(_m: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
        if isinstance(out, torch.Tensor) and out.device != gpu_dev:
            return out.to(gpu_dev)
        return out

    def _head_pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        head_dev = (
            _m.weight.device
            if hasattr(_m, "weight") and isinstance(_m.weight, torch.Tensor)
            else torch.device("cpu")
        )
        if args and isinstance(args[0], torch.Tensor) and args[0].device != head_dev:
            return (args[0].to(head_dev), *args[1:])
        return None

    def _inner_pre(
        _m: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        new_kwargs = dict(kwargs)
        for key in ("attention_mask", "position_ids", "cache_position"):
            val = new_kwargs.get(key)
            if isinstance(val, torch.Tensor) and val.device != gpu_dev:
                new_kwargs[key] = val.to(gpu_dev)
        return args, new_kwargs

    def _head_post(_m: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
        if (
            not torch.is_grad_enabled()
            and isinstance(out, torch.Tensor)
            and out.device != gpu_dev
            and (out.ndim < 3 or out.shape[1] <= 2)
        ):
            return out.to(gpu_dev)
        return out

    if inner is not None:
        inner.register_forward_pre_hook(_inner_pre, with_kwargs=True)
    embed_mod.register_forward_pre_hook(_embed_pre)
    embed_mod.register_forward_hook(_embed_post)
    head_mod.register_forward_pre_hook(_head_pre)
    head_mod.register_forward_hook(_head_post)

    if n_off > 0 and isinstance(layers_mod, nn.ModuleList):

        def _cpu_layer_pre(
            _m: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            first_p = next(_m.parameters(), None)
            lyr_dev = first_p.device if first_p is not None else torch.device("cpu")
            new_kwargs = dict(kwargs)
            for key in (
                "attention_mask",
                "position_ids",
                "position_embeddings",
                "cache_position",
            ):
                if key in new_kwargs and new_kwargs[key] is not None:
                    new_kwargs[key] = _move_tensors_to_device(new_kwargs[key], lyr_dev)
            return _move_tensors_to_device(args, lyr_dev), new_kwargs

        def _cpu_layer_exit_post(_m: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
            return _move_tensors_to_device(out, gpu_dev)

        for idx in range(n_off):
            layers_mod[idx].register_forward_pre_hook(_cpu_layer_pre, with_kwargs=True)
        layers_mod[n_off - 1].register_forward_hook(_cpu_layer_exit_post)

    model._cpu_embed_and_head = True  # type: ignore[attr-defined]
    model._cpu_offload_layers = n_off  # type: ignore[attr-defined]
    return model


@contextlib.contextmanager
def temporary_gpu_lm_head(model: nn.Module, device: torch.device | str) -> Iterator[None]:
    """Temporarily stage offloaded `lm_head` and frozen CPU decoder layers on GPU for `no_grad()` decoding."""
    base_m = (
        model
        if getattr(model, "_cpu_embed_and_head", False)
        else (
            model.base_model
            if hasattr(model, "peft_config") and hasattr(model, "base_model")
            else model
        )
    )
    dev = torch.device(device)
    if not getattr(base_m, "_cpu_embed_and_head", False) or dev.type != "cuda":
        yield
        return
    head_mod = getattr(base_m, "lm_head", None)
    inner = getattr(base_m, "model", None)
    embed_mod = getattr(inner, "embed_tokens", None) if inner is not None else None
    head_tensors = (
        [*head_mod.parameters(), *head_mod.buffers()] if isinstance(head_mod, nn.Module) else []
    )
    stage_head = (
        isinstance(head_mod, nn.Module)
        and not (
            embed_mod is not None
            and getattr(embed_mod, "weight", None) is getattr(head_mod, "weight", None)
        )
        and bool(head_tensors)
        and all(t.device.type == "cpu" for t in head_tensors)
    )
    n_off = int(getattr(base_m, "_cpu_offload_layers", 0))
    layers_mod = getattr(inner, "layers", None)
    staged_layers: list[nn.Module] = []
    if (
        n_off > 0
        and isinstance(layers_mod, nn.ModuleList)
        and not any(p.requires_grad for p in base_m.parameters())
    ):
        for i in range(1, min(n_off, len(layers_mod))):
            lt = [*layers_mod[i].parameters(), *layers_mod[i].buffers()]
            if bool(lt) and all(t.device.type == "cpu" for t in lt):
                staged_layers.append(layers_mod[i])
    if not stage_head and not staged_layers:
        yield
        return
    moved_layers: list[nn.Module] = []
    moved_head = False
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if stage_head and isinstance(head_mod, nn.Module):
            moved_head = True
            head_mod.to(dev)
        for lyr in staged_layers:
            moved_layers.append(lyr)
            lyr.to(dev)
        yield
    finally:
        for lyr in moved_layers:
            lyr.to("cpu")
        if moved_head and isinstance(head_mod, nn.Module):
            head_mod.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_llm_and_tokenizer(
    model_name: str = "Qwen/Qwen2.5-7B",
    device: str = "cuda",
    cpu_embed_and_head: bool = False,
    cpu_offload_layers: int = 0,
) -> tuple[nn.Module, Any]:
    """Load HuggingFace CausalLM in bfloat16 (or `tiny-qwen-test` offline fixture)."""
    if model_name == "tiny-qwen-test":
        torch.manual_seed(0)
        tok = ByteLevelTestTokenizer()
        m = TinyGQAQwenForCausalLM().to(device)
        for p in m.parameters():
            p.requires_grad_(False)
        return m, tok

    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    tok = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=False, local_files_only=local_only
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map=None,
        trust_remote_code=False,
        use_kernels=False,
        local_files_only=local_only,
    )
    if (cpu_embed_and_head or cpu_offload_layers > 0) and use_cuda:
        model = enable_cpu_embed_and_head(model, device, cpu_offload_layers=cpu_offload_layers)
    else:
        model = model.to(device)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _tokenize_supervised_examples(
    examples: list[TitanExample],
    tokenizer: Any,
    max_length: int = 192,
) -> list[dict[str, torch.Tensor]]:
    eos_id = int(tokenizer.eos_token_id)
    out: list[dict[str, torch.Tensor]] = []
    for ex in examples:
        p_ids = list(tokenizer.encode(ex.prompt, add_special_tokens=False))
        c_ids = list(tokenizer.encode(ex.completion, add_special_tokens=False)) + [eos_id]
        full = (p_ids + c_ids)[:max_length]
        labels = ([-100] * len(p_ids) + c_ids)[:max_length]
        out.append(
            {
                "input_ids": torch.tensor(full, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
        )
    return out


def _collate_supervised(
    batch: list[dict[str, torch.Tensor]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(int(item["input_ids"].numel()) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for i, item in enumerate(batch):
        n = int(item["input_ids"].numel())
        input_ids[i, :n] = item["input_ids"].to(device)
        attn_mask[i, :n] = 1
        labels[i, :n] = item["labels"].to(device)
    return input_ids, attn_mask, labels


@torch.no_grad()
def _evaluate_supervised_nll(
    model: nn.Module,
    tokenized: list[dict[str, torch.Tensor]],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for start in range(0, len(tokenized), batch_size):
        inp, mask, lbl = _collate_supervised(
            tokenized[start : start + batch_size], pad_token_id, device
        )
        out = model(input_ids=inp, attention_mask=mask)
        shift_logits = out.logits[:, :-1, :].float()
        shift_labels = lbl[:, 1:].to(shift_logits.device)
        valid = int((shift_labels != -100).sum().item())
        if valid > 0:
            loss_sum = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_toks += valid
    return total_nll / max(total_toks, 1)


@torch.no_grad()
def _greedy_generate_batch(
    model: nn.Module,
    prompts: list[str],
    tokenizer: Any,
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    """Left-padded batched greedy decoding compatible with both HF CausalLM and TinyGQAQwen."""
    model.eval()
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    encoded = [list(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    bsz = len(encoded)
    max_p = max(len(seq) for seq in encoded)

    # Left-pad so the last column is always the active next-token prefix
    cur_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
    cur_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
    for i, seq in enumerate(encoded):
        cur_ids[i, max_p - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
        cur_mask[i, max_p - len(seq) :] = 1

    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    gen_tokens: list[torch.Tensor] = []

    use_hf_generate = hasattr(model, "generate") and not isinstance(model, TinyGQAQwenForCausalLM)
    if use_hf_generate:
        was_cache = getattr(model.config, "use_cache", False)
        model.config.use_cache = True
        try:
            out_ids = model.generate(
                input_ids=cur_ids,
                attention_mask=cur_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        finally:
            model.config.use_cache = was_cache
        new_part = out_ids[:, max_p:]
        return [tokenizer.decode(new_part[i], skip_special_tokens=True) for i in range(bsz)]

    for _ in range(max_new_tokens):
        logits = model(input_ids=cur_ids, attention_mask=cur_mask).logits[:, -1, :]
        next_tok = torch.argmax(logits, dim=-1).to(device)
        next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
        gen_tokens.append(next_tok)
        finished = finished | (next_tok == eos_id)
        cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
        cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(1)], dim=1)
        if bool(torch.all(finished)):
            break

    if not gen_tokens:
        return ["" for _ in range(bsz)]
    stacked = torch.stack(gen_tokens, dim=1)
    return [tokenizer.decode(stacked[i], skip_special_tokens=True) for i in range(bsz)]


_FINAL_RE = re.compile(r"Final Answer:\s*(-?\d+)")
_STEP1_RE = re.compile(r"Step 1[^.\n]*?mod 23 =\s*(-?\d+)")


def evaluate_titan_accuracy(
    model: nn.Module,
    examples: list[TitanExample],
    tokenizer: Any,
    batch_size: int,
    device: torch.device,
    max_new_tokens: int = 104,
) -> dict[str, float]:
    """Evaluate autoregressive Final Answer exact-match, Step-1 intermediate accuracy, and NLL."""
    tokenized = _tokenize_supervised_examples(examples, tokenizer)
    nll = _evaluate_supervised_nll(
        model, tokenized, int(tokenizer.pad_token_id), batch_size=batch_size, device=device
    )

    exact_hits = 0
    step1_hits = 0
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        preds = _greedy_generate_batch(
            model,
            [ex.prompt for ex in chunk],
            tokenizer,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        for ex, pred_txt in zip(chunk, preds, strict=True):
            m_fin = _FINAL_RE.search(pred_txt)
            if m_fin is not None and int(m_fin.group(1)) == ex.final_val:
                exact_hits += 1
            m_s1 = _STEP1_RE.search(pred_txt)
            if m_s1 is not None and int(m_s1.group(1)) == ex.step1_val:
                step1_hits += 1

    n = max(len(examples), 1)
    return {
        "exact_match_acc": exact_hits / float(n),
        "step1_acc": step1_hits / float(n),
        "completion_nll": float(nll),
        "completion_ppl": float(math.exp(min(nll, 20.0))),
    }


def load_wikitext_retention_paragraphs(max_paragraphs: int = 64) -> list[str]:
    """Load real WikiText-2 test paragraphs if `datasets` is available, else fallback corpus."""
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        paras = [
            t.strip() for t in ds["text"] if len(t.strip()) >= 160 and not t.strip().startswith("=")
        ]
        if len(paras) >= max_paragraphs:
            return paras[:max_paragraphs]
    except Exception:
        pass
    reps = (max_paragraphs // len(FALLBACK_WIKI_PARAGRAPHS)) + 1
    return list(FALLBACK_WIKI_PARAGRAPHS * reps)[:max_paragraphs]


@torch.no_grad()
def evaluate_retention_metrics(
    model: nn.Module,
    tokenizer: Any,
    wiki_paragraphs: list[str],
    std_math_items: list[tuple[str, int]],
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate zero-replay WikiText perplexity and standard decimal arithmetic retention."""
    model.eval()
    pad_id = int(tokenizer.pad_token_id)

    wiki_toks: list[dict[str, torch.Tensor]] = []
    for p in wiki_paragraphs:
        ids = list(tokenizer.encode(p, add_special_tokens=False))[:192]
        if len(ids) >= 8:
            t = torch.tensor(ids, dtype=torch.long)
            wiki_toks.append({"input_ids": t, "labels": t.clone()})
    is_cpu_offload = getattr(model, "_cpu_embed_and_head", False) or getattr(
        getattr(model, "base_model", None), "_cpu_embed_and_head", False
    )
    nll_bsz = min(4, max(1, batch_size)) if is_cpu_offload else batch_size
    wiki_nll = _evaluate_supervised_nll(model, wiki_toks, pad_id, batch_size=nll_bsz, device=device)

    math_hits = 0
    with temporary_gpu_lm_head(model, device):
        for start in range(0, len(std_math_items), batch_size):
            chunk = std_math_items[start : start + batch_size]
            preds = _greedy_generate_batch(
                model, [c[0] for c in chunk], tokenizer, max_new_tokens=48, device=device
            )
            for (_, ans), txt in zip(chunk, preds, strict=True):
                m = _FINAL_RE.search(txt)
                if m is not None and int(m.group(1)) == ans:
                    math_hits += 1

    return {
        "wikitext_nll": float(wiki_nll),
        "wikitext_ppl": float(math.exp(min(wiki_nll, 20.0))),
        "std_math_retention_acc": math_hits / float(max(len(std_math_items), 1)),
    }


def load_wikitext_prior_calibration_paragraphs(max_paragraphs: int = 16) -> list[str]:
    """Load general unlabeled WikiText-2 TRAIN-split paragraphs (disjoint from retention test set)."""
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        paras = [
            t.strip() for t in ds["text"] if len(t.strip()) >= 160 and not t.strip().startswith("=")
        ]
        if len(paras) >= max_paragraphs:
            return paras[:max_paragraphs]
    except Exception:
        pass
    reps = (max_paragraphs // len(FALLBACK_PRIOR_PARAGRAPHS)) + 1
    return list(FALLBACK_PRIOR_PARAGRAPHS * reps)[:max_paragraphs]


class LLMCalibrationCache:
    """Reusable per-model cache of static Fiedler orderings + per-seed Fisher & Grad-Cov orderings."""

    def __init__(self, knn: int = 32) -> None:
        self.static_cache = OrderedAxisCache(knn=knn)
        self.fisher_by_seed: dict[int, dict[str, np.ndarray]] = {}
        self.grad_ord_by_seed: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.prior_fisher: dict[str, np.ndarray] | None = None
        self.knn = knn

    def ensure_prior_fisher(
        self,
        model: nn.Module,
        target_names: list[str],
        tokenizer: Any,
        pad_token_id: int,
        device: torch.device,
        max_paragraphs: int = 16,
    ) -> dict[str, np.ndarray]:
        """Compute and cache task-agnostic prior language-modeling Fisher on WikiText-2 train."""
        if self.prior_fisher is not None:
            return self.prior_fisher

        prior_paras = load_wikitext_prior_calibration_paragraphs(max_paragraphs=max_paragraphs)
        toks: list[dict[str, torch.Tensor]] = []
        for p in prior_paras:
            ids = list(tokenizer.encode(p, add_special_tokens=False))[:192]
            if len(ids) >= 8:
                t = torch.tensor(ids, dtype=torch.long)
                toks.append({"input_ids": t, "labels": t.clone()})
        n_p = len(toks)
        half = max(1, n_p // 2)
        batches = [
            _collate_supervised(toks[:half], pad_token_id, device),
            _collate_supervised(toks[half:] if n_p >= 2 else toks[:half], pad_token_id, device),
        ]

        def _lm_loss(
            m: nn.Module, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ) -> torch.Tensor:
            inp, mask, lbl = batch
            return m(input_ids=inp, attention_mask=mask, labels=lbl).loss

        p_dict = compute_empirical_fisher(
            model=model,
            target_names=target_names,
            batches=batches,
            loss_fn=_lm_loss,
            device=device,
            num_batches=2 if n_p >= 2 else 1,
        )
        self.prior_fisher = {k: v.astype(np.float32) for k, v in p_dict.items()}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self.prior_fisher

    def ensure_seed_stats(
        self,
        model: nn.Module,
        target_names: list[str],
        tokenized_train: list[dict[str, torch.Tensor]],
        pad_token_id: int,
        device: torch.device,
        seed: int,
        need_fisher: bool,
        need_grad_ord: bool,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, tuple[np.ndarray, np.ndarray]] | None]:
        have_f = seed in self.fisher_by_seed
        have_g = seed in self.grad_ord_by_seed
        if (not need_fisher or have_f) and (not need_grad_ord or have_g):
            return (
                self.fisher_by_seed.get(seed) if need_fisher else None,
                self.grad_ord_by_seed.get(seed) if need_grad_ord else None,
            )

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99_991)
        n_tr = len(tokenized_train)
        n_cal = min(n_tr, 32)
        idx = torch.randperm(n_tr, generator=gen)[:n_cal].tolist()
        mb = max(2, n_cal // 8)
        micro_batches = [
            _collate_supervised([tokenized_train[i] for i in idx[s : s + mb]], pad_token_id, device)
            for s in range(0, n_cal, mb)
        ][:8]

        def _loss_fn(
            m: nn.Module, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ) -> torch.Tensor:
            inp, mask, lbl = batch
            return m(input_ids=inp, attention_mask=mask, labels=lbl).loss

        if need_grad_ord and not have_g:
            f_dict, g_dict = compute_fisher_and_grad_orderings(
                model=model,
                target_names=target_names,
                batches=micro_batches,
                loss_fn=_loss_fn,
                device=device,
                num_batches=len(micro_batches),
                knn=self.knn,
                need_fisher=True,
            )
            assert f_dict is not None
            # Store float32 on CPU to keep 7B 112-layer cache compact (~3.2 GB)
            self.fisher_by_seed[seed] = {k: v.astype(np.float32) for k, v in f_dict.items()}
            self.grad_ord_by_seed[seed] = g_dict
        elif need_fisher and not have_f:
            half = max(1, len(micro_batches) // 2)
            two_batches = [
                _collate_supervised(
                    [tokenized_train[i] for i in idx[: n_cal // 2]], pad_token_id, device
                ),
                _collate_supervised(
                    [tokenized_train[i] for i in idx[n_cal // 2 :]], pad_token_id, device
                ),
            ]
            f_dict = compute_empirical_fisher(
                model=model,
                target_names=target_names,
                batches=two_batches if n_cal >= 4 else micro_batches[:half],
                loss_fn=_loss_fn,
                device=device,
                num_batches=2 if n_cal >= 4 else 1,
            )
            self.fisher_by_seed[seed] = {k: v.astype(np.float32) for k, v in f_dict.items()}

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return (
            self.fisher_by_seed.get(seed) if need_fisher else None,
            self.grad_ord_by_seed.get(seed) if need_grad_ord else None,
        )


def run_llm_peft_experiment(
    model: nn.Module,
    tokenizer: Any,
    splits: dict[str, list[TitanExample]],
    wiki_paragraphs: list[str],
    std_math_items: list[tuple[str, int]],
    base_metrics: dict[str, float],
    method: str,
    rank: int = 8,
    granularity: str = "element",
    inertia_force: float = 4.2,
    lr: float = 1e-3,
    seed: int = 0,
    split: str = "test",
    epochs: int = 5,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    eval_batch_size: int = 16,
    device: str = "cuda",
    calib_cache: LLMCalibrationCache | None = None,
    model_tag: str = "Qwen2.5-7B",
) -> TaskRunResult:
    """Run a single zero-copy PEFT fine-tuning & evaluation experiment on a pretrained Causal LM."""
    if method not in ALL_METHODS or method == "full_ft":
        raise ValueError(f"Unsupported LLM PEFT method: {method!r}")
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    t0 = time.perf_counter()
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    unwrap_adapters(model)

    target_names = get_llm_attention_target_names(model)
    fp_before = _weight_fingerprint(model, target_names)

    named_before = dict(model.named_modules())
    expected_k = sum(
        compute_target_k(
            int(named_before[n].out_features),
            int(named_before[n].in_features),
            rank=rank,
            granularity=granularity,
        )
        for n in target_names
    )

    pad_id = int(tokenizer.pad_token_id)
    tok_train = _tokenize_supervised_examples(splits["train"], tokenizer)
    cache = calib_cache if calib_cache is not None else LLMCalibrationCache()

    need_fisher = method in ("fisher_topk", "fisher_ip", "fisher_ip_grad") or (
        method in CONTRASTIVE_METHODS
    )
    need_grad = method in ("fractal_ip_grad", "fisher_ip_grad")
    fisher_dict, grad_ord_dict = cache.ensure_seed_stats(
        model=model,
        target_names=target_names,
        tokenized_train=tok_train,
        pad_token_id=pad_id,
        device=dev,
        seed=seed,
        need_fisher=need_fisher,
        need_grad_ord=need_grad,
    )
    prior_fisher_dict: dict[str, np.ndarray] | None = None
    if method in CONTRASTIVE_METHODS:
        prior_fisher_dict = cache.ensure_prior_fisher(
            model=model,
            target_names=target_names,
            tokenizer=tokenizer,
            pad_token_id=pad_id,
            device=dev,
        )

    model, inject_info = inject_adapters(
        model=model,
        target_names=target_names,
        method=method,
        rank=rank,
        granularity=granularity,
        inertia_force=inertia_force,
        field_bias=DEFAULT_FIELD_BIAS,
        fisher_dict=fisher_dict,
        prior_fisher_dict=prior_fisher_dict,
        ordering_cache=cache.static_cache,
        grad_ordering_dict=grad_ord_dict,
        seed=seed,
        unfreeze_prefixes=(),
    )

    actual_k = adapter_float_count(model)
    total_k = trainable_float_count(model)
    if actual_k != expected_k or total_k != expected_k:
        unwrap_adapters(model)
        raise AssertionError(
            f"Bit-exact LLM budget parity violated for {method}: "
            f"adapter={actual_k}, total={total_k}, expected={expected_k}"
        )

    params = [p for p in model.parameters() if p.requires_grad]
    total_steps = max(
        1, math.ceil(len(tok_train) / float(batch_size * grad_accum_steps)) * int(epochs)
    )
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=lr * 0.1
    )

    train_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 7919 + 17)
    depin_epoch = max(1, int(epochs) // 3)
    depin_info: dict[str, int] | None = None
    model.train()
    final_loss = 0.0
    try:
        for ep in range(epochs):
            order = torch.randperm(len(tok_train), generator=train_gen).tolist()
            optimizer.zero_grad(set_to_none=True)
            micro_step = 0
            for start in range(0, len(order), batch_size):
                batch_items = [tok_train[i] for i in order[start : start + batch_size]]
                inp, mask, lbl = _collate_supervised(batch_items, pad_id, dev)
                loss = model(input_ids=inp, attention_mask=mask, labels=lbl).loss
                final_loss = float(loss.detach().item())
                (loss / float(grad_accum_steps)).backward()
                micro_step += 1
                if micro_step % grad_accum_steps == 0 or (start + batch_size) >= len(order):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            if method in DEPIN_METHODS and depin_info is None and (ep + 1) == depin_epoch:
                d_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 55_553)
                n_tr = len(tok_train)
                n_cal = min(n_tr, max(4, 2 * batch_size))
                d_idx = torch.randperm(n_tr, generator=d_gen)[:n_cal].tolist()
                d_half = max(1, n_cal // 2)
                depin_batches = [
                    _collate_supervised(
                        [tok_train[i] for i in d_idx[:d_half]], pad_token_id=pad_id, device=dev
                    ),
                    _collate_supervised(
                        [tok_train[i] for i in (d_idx[d_half:] if n_cal >= 2 else d_idx[:d_half])],
                        pad_token_id=pad_id,
                        device=dev,
                    ),
                ]

                def _depin_loss(
                    m: nn.Module, b: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
                ) -> torch.Tensor:
                    bi, bm, bl = b
                    return m(input_ids=bi, attention_mask=bm, labels=bl).loss

                depin_info = thermal_depin_adapters(
                    model=model,
                    target_names=target_names,
                    batches=depin_batches,
                    loss_fn=_depin_loss,
                    device=dev,
                    optimizer=optimizer,
                    prior_fisher_dict=prior_fisher_dict if method == "depin_cfisher_ip" else None,
                    ordering_cache=cache.static_cache,
                    seed=int(seed),
                )
                model.train()

        eval_examples = splits["val"] if split == "val" else splits["test"]
        titan_metrics = evaluate_titan_accuracy(
            model, eval_examples, tokenizer, batch_size=eval_batch_size, device=dev
        )

        # Compute effective rank on a strided subset of layers (every 4th layer = 28 layers on 7B)
        # so 3584x3584 SVDs take ~1.5s instead of 12s while capturing all blocks!
        eranks: list[float] = []
        named_now = dict(model.named_modules())
        stride = max(1, len(target_names) // 28)
        for lname in target_names[::stride]:
            mod = named_now[lname]
            if isinstance(mod, (LoRALinear, SparseMaskLinear, HybridLoRASparseLinear)):
                eranks.append(effective_rank(mod.delta_weight()))
        mean_er = float(np.mean(eranks)) if eranks else 0.0

        ret_metrics: dict[str, float] = {}
        if split == "test":
            ret_metrics = evaluate_retention_metrics(
                model,
                tokenizer,
                wiki_paragraphs=wiki_paragraphs,
                std_math_items=std_math_items,
                batch_size=eval_batch_size,
                device=dev,
            )
    finally:
        unwrap_adapters(model)
        fp_after = _weight_fingerprint(model, target_names)
        if fp_after != fp_before:
            raise RuntimeError("Frozen base LLM weights mutated during adapter run!")

    wall = time.perf_counter() - t0
    extra: dict[str, Any] = {
        "model_tag": model_tag,
        "final_train_loss": final_loss,
        "base_metrics": base_metrics,
        **titan_metrics,
        **ret_metrics,
    }
    if split == "test" and ret_metrics:
        extra["wikitext_ppl_delta"] = float(
            ret_metrics["wikitext_ppl"] - base_metrics.get("wikitext_ppl", 0.0)
        )
        extra["std_math_forgetting_drop"] = float(
            base_metrics.get("std_math_retention_acc", 0.0) - ret_metrics["std_math_retention_acc"]
        )

    if depin_info is not None:
        extra["depin_info"] = depin_info

    return TaskRunResult(
        domain="llm",
        task=f"{model_tag}_titan31",
        method=method,
        granularity=granularity,
        rank=int(rank),
        inertia_force=None
        if method in ("lora", "random_sparse", "fisher_topk", "contrastive_fisher_topk")
        else float(inertia_force),
        lr=float(lr),
        seed=int(seed),
        split=split,
        primary_metric_name="exact_match_acc",
        primary_metric=float(titan_metrics["exact_match_acc"]),
        adapter_params=int(actual_k),
        total_trainable_params=int(total_k),
        mean_erank=mean_er,
        mean_df_intrinsic=float(inject_info["mean_df_intrinsic"]),
        mean_df_mask=float(inject_info["mean_df_mask"]),
        spanning_fraction=float(inject_info["spanning_fraction"]),
        wall_time_sec=float(wall),
        extra=extra,
    )
