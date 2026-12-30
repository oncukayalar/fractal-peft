"""3-Line HuggingFace-compatible Fractal-PEFT model wrapper, safetensors IO, and merging.

Implements zero-knob model adaptation, compact `.safetensors` serialization, instant
mask reconstruction (`<0.1s`), in-place `merge_and_unload` (dense and 4-bit `NF4`),
and mid-training thermal perimeter depinning for `BSRSparseLinear` and
`HybridBSRLoRALinear`.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import inspect
import itertools
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from fractal_peft.adapters import (
    HybridLoRASparseLinear,
    LoRALinear,
    SparseMaskLinear,
    _depin_single_mask_2d,
    build_mask_for_layer,
    compute_target_k,
    thermal_depin_adapters,
    trainable_float_count,
)
from fractal_peft.continual import DEFAULT_OBSTACLE_FILENAME, PorousObstacleRegistry
from fractal_peft.fisher import (
    compute_empirical_fisher,
    rank_normalize_landscape,
)
from fractal_peft.hf.anchors import (
    _infer_model_device,
    build_anchor_batches,
    default_causal_lm_loss,
)
from fractal_peft.hf.config import FractalPeftConfig
from fractal_peft.kernels.triton_bsr16 import (
    BSRSparseLinear,
    HybridBSRLoRALinear,
    _infer_module_device,
    compile_bsr16_topology,
)
from fractal_peft.ordering import OrderedAxisCache

ADAPTER_WEIGHTS_NAME = "fractal_adapter_model.safetensors"

_NEEDS_TASK_FISHER: frozenset[str] = frozenset(
    {
        "fisher_topk",
        "fisher_ip",
        "rosa_hybrid",
        "contrastive_fisher_topk",
        "contrastive_fisher_ip",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
    }
)

_NEEDS_PRIOR_FISHER: frozenset[str] = frozenset(
    {
        "contrastive_fisher_topk",
        "contrastive_fisher_ip",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
    }
)

_REPULSIVE_METHODS: frozenset[str] = frozenset(
    {
        "repulsive_fractal_ip",
        "contrastive_fisher_ip",
        "depin_fractal_ip",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
    }
)

_ADAPTER_TYPES = (
    LoRALinear,
    SparseMaskLinear,
    HybridLoRASparseLinear,
    BSRSparseLinear,
    HybridBSRLoRALinear,
)

_CHECKPOINT_SUFFIXES: tuple[str, ...] = (
    ".tile_values",
    ".tile_coords",
    ".lora_A",
    ".lora_B",
    ".delta_values",
    ".flat_indices",
)


class _QuantSafeLoRALinear(LoRALinear):
    """`LoRALinear` subclass supporting 4-bit quantized base modules without `.weight`."""

    def __init__(
        self,
        base: nn.Module,
        rank: int,
        alpha: float | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.base = base  # type: ignore[assignment]
        self.d_out = int(base.out_features)  # type: ignore[arg-type]
        self.d_in = int(base.in_features)  # type: ignore[arg-type]
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.rank)

        for p in self.base.parameters():
            p.requires_grad_(False)

        device = _infer_module_device(base)
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.d_in), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.d_out, self.rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))


def _make_lora_adapter(base: nn.Module, rank: int, alpha: float | None = None) -> LoRALinear:
    if isinstance(base, nn.Linear):
        return LoRALinear(base, rank=rank, alpha=alpha)
    return _QuantSafeLoRALinear(base, rank=rank, alpha=alpha)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _infer_model_compute_dtype(model: nn.Module) -> torch.dtype:
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    for b in model.buffers():
        if b.is_floating_point():
            return b.dtype
    return torch.bfloat16


def _take_calib_batches(batches: Iterable[Any] | None, limit: int) -> list[Any]:
    if batches is None:
        return []
    if isinstance(batches, list):
        return batches[:limit]
    return list(itertools.islice(batches, limit))


def resolve_target_linear_names(
    model: nn.Module,
    target_modules: Sequence[str],
    exclude_modules: Sequence[str] = ("lm_head",),
    require_block16: bool = True,
    min_block_size: int | None = None,
) -> list[str]:
    """Discover target linear (or 4-bit quantized linear) layer names in `model`."""
    targets_clean = tuple(t.strip(".") for t in target_modules if t.strip("."))
    excludes_clean = tuple(e.strip(".") for e in exclude_modules if e.strip("."))
    match_all_linear = "all-linear" in targets_clean

    adapter_prefixes: list[str] = [
        name for name, mod in model.named_modules() if name and isinstance(mod, _ADAPTER_TYPES)
    ]

    resolved: list[str] = []
    for name, mod in model.named_modules():
        if not name:
            continue
        if any(name == pref or name.startswith(f"{pref}.") for pref in adapter_prefixes):
            continue

        parts = name.split(".")
        leaf = parts[-1]

        excluded = False
        for ex in excludes_clean:
            if leaf == ex or name == ex or name.endswith(f".{ex}") or ex in parts:
                excluded = True
                break
        if excluded:
            continue

        if not match_all_linear:
            matched = any(
                leaf == tm or name == tm or name.endswith(f".{tm}") for tm in targets_clean
            )
            if not matched:
                continue

        is_linear_like = isinstance(mod, nn.Linear) or (
            hasattr(mod, "in_features")
            and hasattr(mod, "out_features")
            and not isinstance(mod, _ADAPTER_TYPES)
            and not hasattr(mod, "base")
        )
        if not is_linear_like:
            continue

        d_out = int(mod.out_features)
        d_in = int(mod.in_features)
        eff_b = min_block_size if min_block_size is not None else (16 if require_block16 else 1)
        if eff_b > 1 and (d_out < eff_b or d_in < eff_b or d_out % eff_b != 0 or d_in % eff_b != 0):
            continue

        resolved.append(name)
    return resolved


def _resolve_hybrid_block16_split(
    d_out: int,
    d_in: int,
    target_k: int,
    preferred_lora_rank: int,
    max_rank: int,
    tile_elems: int = 256,
) -> tuple[int, int]:
    """Return `(eff_lora_rank, k_tiles)` such that `eff_lora_rank*(d_out+d_in) + tile_elems*k_tiles == target_k`."""
    unit_k = d_out + d_in
    for cand_r in range(preferred_lora_rank, max_rank):
        rem = target_k - cand_r * unit_k
        if rem >= tile_elems and rem % tile_elems == 0:
            return cand_r, rem // tile_elems
    for cand_r in range(1, preferred_lora_rank):
        rem = target_k - cand_r * unit_k
        if rem >= tile_elems and rem % tile_elems == 0:
            return cand_r, rem // tile_elems
    raise ValueError(
        f"Cannot partition block target_k={target_k} for shape ({d_out}, {d_in}) into "
        f"lora_rank * {unit_k} + {tile_elems} * k_tiles (preferred lora_rank={preferred_lora_rank}, r={max_rank}). "
        f"Ensure (r - lora_rank) * (d_out + d_in) is divisible by {tile_elems}."
    )


class FractalPeftModel(nn.Module):
    """HuggingFace-compatible PEFT wrapper maintaining exact-K parameter budget parity."""

    def __init__(
        self,
        base_model: nn.Module,
        peft_config: FractalPeftConfig,
        *,
        target_names: Sequence[str],
        obstacle_registry: PorousObstacleRegistry | None = None,
        last_task_tile_fisher: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.peft_config = peft_config
        self.target_names: list[str] = list(target_names)
        self.obstacle_registry = obstacle_registry
        self._last_task_tile_fisher = last_task_tile_fisher
        self._depin_steps = 0
        self._verify_exact_budget_parity()

    @property
    def config(self) -> Any:
        """Proxy underlying HuggingFace ``PretrainedConfig`` when present on ``base_model``."""
        return getattr(self.base_model, "config", None)

    @property
    def device(self) -> torch.device:
        """Proxy active ``torch.device`` of ``base_model``."""
        return _infer_model_device(self.base_model)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model(*args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if not hasattr(self.base_model, "generate"):
            raise AttributeError(f"{type(self.base_model).__name__} does not implement `.generate`")
        return self.base_model.generate(*args, **kwargs)

    def _iter_adapted_modules(self) -> list[tuple[str, nn.Module]]:
        named = dict(self.base_model.named_modules())
        out: list[tuple[str, nn.Module]] = []
        for name in self.target_names:
            mod = named.get(name)
            if isinstance(mod, _ADAPTER_TYPES):
                out.append((name, mod))
        return out

    @torch.no_grad()
    def extract_active_masks(self) -> dict[str, np.ndarray]:
        """Extract boolean active tile (or element) masks for all sparse adapter layers.

        Dense ``LoRALinear`` modules are omitted because they do not maintain sparse masks.
        Call this *before* :meth:`merge_and_unload` to record post-depinning invaded channels.
        """
        masks: dict[str, np.ndarray] = {}
        for name, mod in self._iter_adapted_modules():
            if isinstance(mod, (BSRSparseLinear, HybridBSRLoRALinear)):
                tile_mask = np.zeros((int(mod.h_blocks), int(mod.w_blocks)), dtype=bool)
                rows = mod.tile_rows.detach().cpu().numpy().astype(np.int64)
                cols = mod.tile_cols.detach().cpu().numpy().astype(np.int64)
                tile_mask[rows, cols] = True
                masks[name] = tile_mask
            elif isinstance(mod, (SparseMaskLinear, HybridLoRASparseLinear)):
                flat_mask = np.zeros(int(mod.d_out) * int(mod.d_in), dtype=bool)
                idx = mod.flat_indices.detach().cpu().numpy().astype(np.int64)
                flat_mask[idx] = True
                masks[name] = flat_mask.reshape(int(mod.d_out), int(mod.d_in))
        return masks

    def adapter_trainable_parameters(self) -> int:
        """Return exact integer scalar float count across all injected adapter layers."""
        return sum(trainable_float_count(mod) for _, mod in self._iter_adapted_modules())

    def get_nb_trainable_parameters(self) -> tuple[int, int]:
        """Return `(trainable_params, all_params)` mirroring HuggingFace `peft`."""
        trainable = trainable_float_count(self.base_model)
        total = sum(int(p.numel()) for p in self.base_model.parameters())
        return trainable, total

    def _verify_exact_budget_parity(self) -> None:
        adapted = self._iter_adapted_modules()
        if not adapted:
            raise ValueError("FractalPeftModel has 0 injected adapter layers")

        expected_budget = sum(
            compute_target_k(
                int(mod.d_out),
                int(mod.d_in),
                rank=self.peft_config.r,
                granularity=self.peft_config.granularity,
            )
            for _, mod in adapted
        )
        adapter_budget = self.adapter_trainable_parameters()
        total_trainable = trainable_float_count(self.base_model)
        if adapter_budget != expected_budget:
            raise AssertionError(
                f"Bit-exact parameter budget parity failed for method={self.peft_config.method!r}: "
                f"adapter_trainable_parameters={adapter_budget} != expected={expected_budget}"
            )
        if total_trainable != adapter_budget:
            raise AssertionError(
                f"Non-adapter parameters remain unfrozen: total_trainable={total_trainable} != "
                f"adapter_trainable_parameters={adapter_budget}"
            )

    def save_pretrained(self, save_dir: str | Path) -> Path:
        """Save `fractal_adapter_config.json`, `fractal_adapter_model.safetensors`, and obstacles."""
        adapted = self._iter_adapted_modules()
        if not adapted:
            raise RuntimeError(
                "Cannot save_pretrained after merge_and_unload() or with 0 adapted layers"
            )
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.peft_config.save_pretrained(out_dir)

        tensors: dict[str, torch.Tensor] = {}
        for name, mod in adapted:
            if isinstance(mod, BSRSparseLinear):
                rows_i64 = mod.tile_rows.detach().cpu().to(torch.int64)
                cols_i64 = mod.tile_cols.detach().cpu().to(torch.int64)
                if int(rows_i64.max()) >= 65536 or int(cols_i64.max()) >= 65536:
                    raise ValueError(f"Layer {name!r} tile indices exceed uint16 range")
                coords = torch.stack([rows_i64, cols_i64], dim=1).to(torch.uint16).contiguous()
                tensors[f"{name}.tile_values"] = mod.tile_values.detach().cpu().contiguous()
                tensors[f"{name}.tile_coords"] = coords
            elif isinstance(mod, HybridBSRLoRALinear):
                rows_i64 = mod.tile_rows.detach().cpu().to(torch.int64)
                cols_i64 = mod.tile_cols.detach().cpu().to(torch.int64)
                if int(rows_i64.max()) >= 65536 or int(cols_i64.max()) >= 65536:
                    raise ValueError(f"Layer {name!r} tile indices exceed uint16 range")
                coords = torch.stack([rows_i64, cols_i64], dim=1).to(torch.uint16).contiguous()
                tensors[f"{name}.tile_values"] = mod.tile_values.detach().cpu().contiguous()
                tensors[f"{name}.tile_coords"] = coords
                tensors[f"{name}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
                tensors[f"{name}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
            elif isinstance(mod, LoRALinear):
                tensors[f"{name}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
                tensors[f"{name}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
            elif isinstance(mod, SparseMaskLinear):
                tensors[f"{name}.delta_values"] = mod.delta_values.detach().cpu().contiguous()
                tensors[f"{name}.flat_indices"] = mod.flat_indices.detach().cpu().contiguous()
            elif isinstance(mod, HybridLoRASparseLinear):
                tensors[f"{name}.delta_values"] = mod.delta_values.detach().cpu().contiguous()
                tensors[f"{name}.flat_indices"] = mod.flat_indices.detach().cpu().contiguous()
                tensors[f"{name}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
                tensors[f"{name}.lora_B"] = mod.lora_B.detach().cpu().contiguous()

        weights_path = out_dir / ADAPTER_WEIGHTS_NAME
        save_file(
            tensors,
            str(weights_path),
            metadata={
                "format": "pt",
                "fractal_peft_version": "0.3.0",
                "depin_steps": str(int(self._depin_steps)),
            },
        )
        if self.obstacle_registry is not None and (
            self.obstacle_registry.is_initialized or self.obstacle_registry.vein_masks
        ):
            self.obstacle_registry.save(out_dir / DEFAULT_OBSTACLE_FILENAME)
        return out_dir

    @classmethod
    def from_pretrained(
        cls,
        base_model: nn.Module,
        save_dir: str | Path,
        quantize_4bit: bool | None = None,
    ) -> FractalPeftModel:
        """Reconstruct exact adapter topology and load `.safetensors` weights with zero calibration."""
        in_dir = Path(save_dir)
        cfg = FractalPeftConfig.from_pretrained(in_dir)
        eff_q4 = cfg.quantize_4bit if quantize_4bit is None else bool(quantize_4bit)
        if eff_q4 != cfg.quantize_4bit:
            cfg = replace(cfg, quantize_4bit=eff_q4)

        weights_path = in_dir / ADAPTER_WEIGHTS_NAME
        if not weights_path.exists():
            raise FileNotFoundError(f"Adapter weights not found at {weights_path}")
        state = load_file(str(weights_path))
        with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
        saved_depin_steps = int(meta.get("depin_steps", 0))

        layer_names: list[str] = []
        seen: set[str] = set()
        for key in state:
            matched_suf = False
            for suf in _CHECKPOINT_SUFFIXES:
                if key.endswith(suf):
                    lname = key[: -len(suf)]
                    if lname not in seen:
                        seen.add(lname)
                        layer_names.append(lname)
                    matched_suf = True
                    break
            if not matched_suf:
                raise ValueError(f"Unexpected checkpoint key {key!r} in {weights_path}")

        if not layer_names:
            raise ValueError(f"No adapter tensors found in {weights_path}")

        for p in base_model.parameters():
            p.requires_grad_(False)

        named = dict(base_model.named_modules())
        missing = [n for n in layer_names if n not in named]
        if missing:
            raise KeyError(f"Checkpoint target layers missing from base_model: {missing[:5]}")

        if eff_q4:
            from fractal_peft.quant.qfractal import NF4QuantizedLinear, quantize_model_nf4

            to_quant = [n for n in layer_names if not isinstance(named[n], NF4QuantizedLinear)]
            if to_quant:
                compute_dtype = _infer_model_compute_dtype(base_model)
                quantize_model_nf4(
                    base_model,
                    to_quant,
                    blocksize=cfg.nf4_blocksize,
                    compute_dtype=compute_dtype,
                )
                for p in base_model.parameters():
                    p.requires_grad_(False)
                named = dict(base_model.named_modules())

        with torch.no_grad():
            for name in layer_names:
                base_layer = named[name]
                d_out = int(base_layer.out_features)
                d_in = int(base_layer.in_features)
                dev = _infer_module_device(base_layer)

                has_tile_vals = f"{name}.tile_values" in state
                has_tile_coords = f"{name}.tile_coords" in state
                if has_tile_vals != has_tile_coords:
                    raise ValueError(f"Incomplete tile checkpoint keys for layer {name!r}")
                has_lora_a = f"{name}.lora_A" in state
                has_lora_b = f"{name}.lora_B" in state
                if has_lora_a != has_lora_b:
                    raise ValueError(f"Incomplete LoRA checkpoint keys for layer {name!r}")
                has_delta_vals = f"{name}.delta_values" in state
                has_flat_idx = f"{name}.flat_indices" in state
                if has_delta_vals != has_flat_idx:
                    raise ValueError(
                        f"Incomplete sparse element checkpoint keys for layer {name!r}"
                    )

                has_tiles = has_tile_vals and has_tile_coords
                has_lora = has_lora_a and has_lora_b
                has_elem = has_delta_vals and has_flat_idx

                if has_tiles:
                    coords_np = state[f"{name}.tile_coords"].to(torch.int64).cpu().numpy()
                    tv_saved = state[f"{name}.tile_values"]
                    tile_b = int(tv_saved.shape[-1])
                    h_b, w_b = d_out // tile_b, d_in // tile_b
                    tile_mask = np.zeros((h_b, w_b), dtype=bool)
                    tile_mask[coords_np[:, 0], coords_np[:, 1]] = True

                    if has_lora:
                        la = state[f"{name}.lora_A"]
                        lb = state[f"{name}.lora_B"]
                        adapter: nn.Module = HybridBSRLoRALinear(
                            base_layer,
                            lora_rank=int(la.shape[0]),
                            tile_mask=tile_mask,
                            alpha=cfg.alpha,
                            tile_size=tile_b,
                        )
                        assert isinstance(adapter, HybridBSRLoRALinear)
                        adapter.lora_A.data.copy_(la.to(device=dev, dtype=adapter.lora_A.dtype))
                        adapter.lora_B.data.copy_(lb.to(device=dev, dtype=adapter.lora_B.dtype))
                    else:
                        adapter = BSRSparseLinear(
                            base_layer,
                            tile_mask=tile_mask,
                            tile_size=tile_b,
                        )

                    assert isinstance(adapter, (BSRSparseLinear, HybridBSRLoRALinear))
                    saved_keys = coords_np[:, 0] * w_b + coords_np[:, 1]
                    cur_rows = adapter.tile_rows.detach().cpu().numpy().astype(np.int64)
                    cur_cols = adapter.tile_cols.detach().cpu().numpy().astype(np.int64)
                    cur_keys = cur_rows * w_b + cur_cols
                    if np.array_equal(saved_keys, cur_keys):
                        adapter.tile_values.data.copy_(
                            tv_saved.to(device=dev, dtype=adapter.tile_values.dtype)
                        )
                    else:
                        order = np.argsort(saved_keys)
                        perm_t = torch.from_numpy(order).to(dtype=torch.long)
                        adapter.tile_values.data.copy_(
                            tv_saved.index_select(0, perm_t).to(
                                device=dev, dtype=adapter.tile_values.dtype
                            )
                        )
                elif has_elem:
                    f_idx = state[f"{name}.flat_indices"].to(torch.int64).cpu().numpy()
                    d_vals = state[f"{name}.delta_values"]
                    if not isinstance(base_layer, nn.Linear):
                        raise TypeError("Element-granularity checkpoint requires nn.Linear base")
                    if has_lora:
                        la = state[f"{name}.lora_A"]
                        lb = state[f"{name}.lora_B"]
                        adapter = HybridLoRASparseLinear(
                            base_layer,
                            lora_rank=int(la.shape[0]),
                            flat_indices=f_idx,
                            alpha=cfg.alpha,
                        )
                        assert isinstance(adapter, HybridLoRASparseLinear)
                        adapter.delta_values.data.copy_(
                            d_vals.to(device=dev, dtype=adapter.delta_values.dtype)
                        )
                        adapter.lora_A.data.copy_(la.to(device=dev, dtype=adapter.lora_A.dtype))
                        adapter.lora_B.data.copy_(lb.to(device=dev, dtype=adapter.lora_B.dtype))
                    else:
                        adapter = SparseMaskLinear(base_layer, flat_indices=f_idx)
                        assert isinstance(adapter, SparseMaskLinear)
                        adapter.delta_values.data.copy_(
                            d_vals.to(device=dev, dtype=adapter.delta_values.dtype)
                        )
                elif has_lora:
                    la = state[f"{name}.lora_A"]
                    lb = state[f"{name}.lora_B"]
                    adapter = _make_lora_adapter(
                        base_layer,
                        rank=int(la.shape[0]),
                        alpha=cfg.alpha,
                    )
                    adapter.lora_A.data.copy_(la.to(device=dev, dtype=adapter.lora_A.dtype))
                    adapter.lora_B.data.copy_(lb.to(device=dev, dtype=adapter.lora_B.dtype))
                else:
                    raise ValueError(f"Incomplete checkpoint keys for layer {name!r}")

                _set_submodule(base_model, name, adapter)

        obs_path = in_dir / DEFAULT_OBSTACLE_FILENAME
        obstacle_registry: PorousObstacleRegistry | None = (
            PorousObstacleRegistry.load(obs_path) if obs_path.exists() else None
        )

        inst = cls(
            base_model,
            cfg,
            target_names=layer_names,
            obstacle_registry=obstacle_registry,
        )
        inst._depin_steps = saved_depin_steps
        return inst

    @torch.no_grad()
    def merge_and_unload(self, dequantize_4bit: bool = False) -> nn.Module:
        """Fold adapter deltas into base layers and unwrap back to clean `base_model`.

        Note: When merging into 4-bit ``NF4QuantizedLinear`` with ``dequantize_4bit=False``,
        standard 1D row-major ``blocksize=64`` NF4 quantization shares each row ``absmax`` scale
        across adjacent horizontal ``8x8`` (8 tiles) or ``16x16`` (4 tiles) blocks, so large
        updates in active tiles can slightly perturb frozen neighbor tile scales unless 2D
        tile-aligned quantization blocks are used.
        """
        for name, adapter in self._iter_adapted_modules():
            base = adapter.base
            if isinstance(base, nn.Linear):
                orig_dtype = base.weight.dtype
                if orig_dtype == torch.float32:
                    if hasattr(adapter, "add_delta_inplace_"):
                        adapter.add_delta_inplace_(base.weight.data)
                    else:
                        delta = adapter.delta_weight().to(
                            device=base.weight.device, dtype=torch.float32
                        )
                        base.weight.data.add_(delta)
                else:
                    w_fp32 = base.weight.data.to(torch.float32)
                    if hasattr(adapter, "add_delta_inplace_"):
                        adapter.add_delta_inplace_(w_fp32)
                    else:
                        delta = adapter.delta_weight().to(device=w_fp32.device, dtype=torch.float32)
                        w_fp32.add_(delta)
                    base.weight.data.copy_(w_fp32.to(orig_dtype))

                for p in base.parameters():
                    p.requires_grad_(False)
                _set_submodule(self.base_model, name, base)
            else:
                from fractal_peft.quant.qfractal import NF4QuantizedLinear

                if not isinstance(base, NF4QuantizedLinear):
                    raise TypeError(
                        f"Unsupported base layer type {type(base)} during merge_and_unload"
                    )
                deq_sig = inspect.signature(base.dequantize_weight)
                if "dtype" in deq_sig.parameters:
                    w_fp32 = base.dequantize_weight(dtype=torch.float32).contiguous()
                else:
                    w_fp32 = base.dequantize_weight().to(torch.float32).contiguous()

                if hasattr(adapter, "add_delta_inplace_"):
                    adapter.add_delta_inplace_(w_fp32)
                else:
                    delta = adapter.delta_weight().to(device=w_fp32.device, dtype=torch.float32)
                    w_fp32.add_(delta)

                if dequantize_4bit:
                    lin_dtype = getattr(base, "compute_dtype", torch.float32)
                    bias_t = getattr(base, "bias", None)
                    lin = nn.Linear(
                        int(base.in_features),
                        int(base.out_features),
                        bias=(bias_t is not None),
                        device=w_fp32.device,
                        dtype=lin_dtype,
                    )
                    lin.weight.data.copy_(w_fp32.to(dtype=lin_dtype))
                    if bias_t is not None and lin.bias is not None:
                        lin.bias.data.copy_(
                            bias_t.detach().to(device=w_fp32.device, dtype=lin_dtype)
                        )
                    for p in lin.parameters():
                        p.requires_grad_(False)
                    _set_submodule(self.base_model, name, lin)
                else:
                    fw_sig = inspect.signature(NF4QuantizedLinear.from_weight)
                    fw_kwargs: dict[str, Any] = {}
                    if "bias" in fw_sig.parameters:
                        fw_kwargs["bias"] = getattr(base, "bias", None)
                    if "blocksize" in fw_sig.parameters:
                        fw_kwargs["blocksize"] = int(
                            getattr(base, "blocksize", self.peft_config.nf4_blocksize)
                        )
                    if "compute_dtype" in fw_sig.parameters:
                        fw_kwargs["compute_dtype"] = getattr(base, "compute_dtype", torch.bfloat16)
                    merged_nf4 = NF4QuantizedLinear.from_weight(w_fp32, **fw_kwargs)
                    for p in merged_nf4.parameters():
                        p.requires_grad_(False)
                    _set_submodule(self.base_model, name, merged_nf4)

        self.target_names = []
        for p in self.base_model.parameters():
            p.requires_grad_(False)
            p.grad = None
        return self.base_model

    def thermal_depin_step(
        self,
        task_tile_fisher: dict[str, np.ndarray] | None = None,
        depin_fraction: float | None = None,
        *,
        task_batches: Iterable[Any] | None = None,
        loss_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        seed: int | None = None,
    ) -> dict[str, int]:
        """Execute one exact-K backbone-locked thermal perimeter depinning step."""
        frac = float(self.peft_config.depin_fraction if depin_fraction is None else depin_fraction)
        step_seed = int(
            (self.peft_config.seed + 1009 * (self._depin_steps + 1)) if seed is None else seed
        )
        self._depin_steps += 1
        if frac <= 0.0:
            return {"layers_depinned": 0, "swapped_tiles": 0, "total_swapped_floats": 0}

        adapted = self._iter_adapted_modules()
        bsr_layers = [
            (name, mod)
            for name, mod in adapted
            if isinstance(mod, (BSRSparseLinear, HybridBSRLoRALinear))
        ]
        if not bsr_layers:
            elem_layers = [
                name
                for name, mod in adapted
                if isinstance(mod, (SparseMaskLinear, HybridLoRASparseLinear))
            ]
            if elem_layers and task_batches is not None:
                res = thermal_depin_adapters(
                    self.base_model,
                    elem_layers,
                    task_batches,
                    loss_fn or default_causal_lm_loss,
                    device=self.device,
                    optimizer=optimizer,
                    prior_fisher_dict=(
                        self.obstacle_registry.obstacles
                        if self.obstacle_registry is not None
                        and self.obstacle_registry.is_initialized
                        else None
                    ),
                    depin_fraction=frac,
                    obstacle_exponent=self.peft_config.obstacle_exponent,
                    num_batches=self.peft_config.calib_batches,
                    seed=step_seed,
                    vein_masks_dict=(
                        self.obstacle_registry.vein_masks
                        if self.obstacle_registry is not None
                        else None
                    ),
                )
                return {
                    "layers_depinned": int(res["layers_depinned"]),
                    "swapped_tiles": 0,
                    "total_swapped_floats": int(res["total_swapped_floats"]),
                }
            return {"layers_depinned": 0, "swapped_tiles": 0, "total_swapped_floats": 0}

        from fractal_peft.quant.qfractal import (
            compute_streamed_tile_fisher,
            extract_layer_tile_summary,
        )

        tile_b_depin = int(bsr_layers[0][1].tile_size)
        active_fisher = task_tile_fisher
        if active_fisher is None and task_batches is not None:
            batch_list = _take_calib_batches(task_batches, self.peft_config.calib_batches)
            if batch_list:
                base_subnames = [f"{name}.base" for name, _ in bsr_layers]
                raw_fisher = compute_streamed_tile_fisher(
                    self.base_model,
                    base_subnames,
                    batch_list,
                    loss_fn or default_causal_lm_loss,
                    device=self.device,
                    num_batches=self.peft_config.calib_batches,
                    block_size=tile_b_depin,
                )
                active_fisher = {
                    (k[:-5] if k.endswith(".base") else k): v for k, v in raw_fisher.items()
                }
                self._last_task_tile_fisher = active_fisher
        if active_fisher is None:
            active_fisher = self._last_task_tile_fisher

        layers_depinned = 0
        total_swapped_tiles = 0

        depin_perm_map: dict[str, np.ndarray] = {}
        if active_fisher is not None:
            bsr_k_map = {dname: int(dmod.k_tiles) for dname, dmod in bsr_layers}
            for idx_d, (dname, _) in enumerate(bsr_layers):
                d_seed = step_seed * 2027 + idx_d * 53
                if dname in active_fisher:
                    if (
                        self.obstacle_registry is not None
                        and dname in self.obstacle_registry.obstacles
                    ):
                        depin_perm_map[dname] = self.obstacle_registry.compute_stage_permeability(
                            {dname: active_fisher[dname]},
                            obstacle_exponent=self.peft_config.obstacle_exponent,
                            seed=d_seed,
                            required_open_counts={dname: bsr_k_map[dname]},
                        )[dname]
                    else:
                        depin_perm_map[dname] = rank_normalize_landscape(
                            active_fisher[dname], seed=d_seed
                        )

        with torch.no_grad():
            for idx, (name, mod) in enumerate(bsr_layers):
                layer_seed = step_seed * 2027 + idx * 53
                h_b, w_b = mod.h_blocks, mod.w_blocks
                mod_b = int(mod.tile_size)

                old_rows = mod.tile_rows.detach().cpu().numpy().astype(np.int64)
                old_cols = mod.tile_cols.detach().cpu().numpy().astype(np.int64)
                old_tile_mask = np.zeros((h_b, w_b), dtype=bool)
                old_tile_mask[old_rows, old_cols] = True

                tv_np = mod.tile_values.detach().float().cpu().numpy().astype(np.float64)
                tile_norms = np.sqrt((tv_np * tv_np).sum(axis=(1, 2)))
                mag_tile = np.zeros((h_b, w_b), dtype=np.float64)
                mag_tile[old_rows, old_cols] = tile_norms

                from fractal_peft.quant.qfractal import _TILE_FIEDLER_CACHE

                w_tile_np = extract_layer_tile_summary(mod.base, block_size=mod_b)
                pi_rb, pi_cb = _TILE_FIEDLER_CACHE.get(f"tile{mod_b}", w_tile_np)

                if name in depin_perm_map:
                    drive_tile = depin_perm_map[name]
                else:
                    drive_tile = np.maximum(
                        np.random.default_rng(layer_seed).random((h_b, w_b), dtype=np.float64),
                        1e-12,
                    )
                    if (
                        self.obstacle_registry is not None
                        and name in self.obstacle_registry.vein_masks
                    ):
                        vm = np.asarray(self.obstacle_registry.vein_masks[name], dtype=bool)
                        if vm.shape == drive_tile.shape:
                            drive_tile = np.where(vm, 0.0, drive_tile)

                new_tile_mask, swapped_tiles = _depin_single_mask_2d(
                    mask_native=old_tile_mask,
                    mag_native=mag_tile,
                    drive_native=drive_tile,
                    pi_r=pi_rb,
                    pi_c=pi_cb,
                    granularity="element",
                    depin_fraction=frac,
                    seed=layer_seed,
                )
                if swapped_tiles <= 0:
                    continue

                dev = mod.tile_values.device
                new_topo = compile_bsr16_topology(new_tile_mask, device=dev, tile_size=mod_b)
                if new_topo.k_tiles != mod.k_tiles:
                    raise RuntimeError("Thermal depinning violated BSR exact tile count")

                old_keys = old_rows * w_b + old_cols
                new_rows = new_topo.tile_rows.detach().cpu().numpy().astype(np.int64)
                new_cols = new_topo.tile_cols.detach().cpu().numpy().astype(np.int64)
                new_keys = new_rows * w_b + new_cols
                old_pos = {int(k): pos for pos, k in enumerate(old_keys)}

                keep_new_idx: list[int] = []
                keep_old_idx: list[int] = []
                for new_i, nk in enumerate(new_keys):
                    old_i = old_pos.get(int(nk))
                    if old_i is not None:
                        keep_new_idx.append(new_i)
                        keep_old_idx.append(old_i)

                new_tv = torch.zeros_like(mod.tile_values.data)
                if keep_new_idx:
                    dst_idx = torch.tensor(keep_new_idx, device=dev, dtype=torch.long)
                    src_idx = torch.tensor(keep_old_idx, device=dev, dtype=torch.long)
                    new_tv.index_copy_(0, dst_idx, mod.tile_values.data.index_select(0, src_idx))
                mod.tile_values.data.copy_(new_tv)
                mod.tile_values.grad = None

                if optimizer is not None and mod.tile_values in optimizer.state:
                    opt_state = optimizer.state[mod.tile_values]
                    exp_avg = opt_state.get("exp_avg")
                    if isinstance(exp_avg, torch.Tensor) and exp_avg.shape == mod.tile_values.shape:
                        new_m = torch.zeros_like(exp_avg)
                        if keep_new_idx:
                            dst_b = torch.tensor(
                                keep_new_idx, device=exp_avg.device, dtype=torch.long
                            )
                            src_b = torch.tensor(
                                keep_old_idx, device=exp_avg.device, dtype=torch.long
                            )
                            new_m.index_copy_(0, dst_b, exp_avg.index_select(0, src_b))
                        exp_avg.copy_(new_m)
                    for skey in ("exp_avg_sq", "max_exp_avg_sq"):
                        buf = opt_state.get(skey)
                        if isinstance(buf, torch.Tensor) and buf.shape == mod.tile_values.shape:
                            if keep_new_idx:
                                dst_b = torch.tensor(
                                    keep_new_idx, device=buf.device, dtype=torch.long
                                )
                                src_b = torch.tensor(
                                    keep_old_idx, device=buf.device, dtype=torch.long
                                )
                                kept_vals = buf.index_select(0, src_b)
                                fill_val = float(kept_vals.mean().item())
                                new_buf = torch.full_like(buf, fill_val)
                                new_buf.index_copy_(0, dst_b, kept_vals)
                            else:
                                new_buf = torch.zeros_like(buf)
                            buf.copy_(new_buf)

                mod.tile_rows.copy_(new_topo.tile_rows)
                mod.tile_cols.copy_(new_topo.tile_cols)
                mod.crow_offsets.copy_(new_topo.crow_offsets)
                mod.col_indices.copy_(new_topo.col_indices)
                mod.t_crow_offsets.copy_(new_topo.t_crow_offsets)
                mod.t_row_indices.copy_(new_topo.t_row_indices)
                mod.t_tile_perm.copy_(new_topo.t_tile_perm)
                mod.mask_info["depinned_swapped_tiles"] = int(swapped_tiles)

                layers_depinned += 1
                total_swapped_tiles += int(swapped_tiles)

        self._verify_exact_budget_parity()
        return {
            "layers_depinned": layers_depinned,
            "swapped_tiles": total_swapped_tiles,
            "total_swapped_floats": total_swapped_tiles * (tile_b_depin * tile_b_depin),
        }


def get_fractal_peft_model(
    base_model: nn.Module,
    config: FractalPeftConfig,
    *,
    tokenizer: Any = None,
    task_batches: Iterable[Any] | None = None,
    prior_batches: Iterable[Any] | None = None,
    obstacle_registry: PorousObstacleRegistry | None = None,
    loss_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
    task_calib_batches: Iterable[Any] | None = None,
) -> FractalPeftModel:
    """Wrap a HuggingFace (or custom PyTorch) model with exact-K Fractal-PEFT adapters."""
    if task_batches is None and task_calib_batches is not None:
        task_batches = task_calib_batches

    min_b = 16 if config.granularity == "block16" else (8 if config.granularity == "block8" else 1)
    target_names = resolve_target_linear_names(
        base_model,
        target_modules=config.target_modules,
        exclude_modules=config.exclude_modules,
        require_block16=(min_b == 16),
        min_block_size=min_b,
    )
    if not target_names:
        raise ValueError(
            f"No matching linear layers found in base_model for target_modules={config.target_modules} "
            f"(exclude_modules={config.exclude_modules}, min_block_size={min_b})"
        )

    for p in base_model.parameters():
        p.requires_grad_(False)

    if config.quantize_4bit:
        from fractal_peft.quant.qfractal import quantize_model_nf4

        compute_dtype = _infer_model_compute_dtype(base_model)
        quantize_model_nf4(
            base_model,
            target_names,
            blocksize=config.nf4_blocksize,
            compute_dtype=compute_dtype,
        )
        for p in base_model.parameters():
            p.requires_grad_(False)

    eff_loss_fn = loss_fn if loss_fn is not None else default_causal_lm_loss
    device = _infer_model_device(base_model)

    need_task = config.method in _NEEDS_TASK_FISHER
    need_prior = config.method in _NEEDS_PRIOR_FISHER

    task_batch_list = _take_calib_batches(task_batches, config.calib_batches) if need_task else []
    if need_task and not task_batch_list:
        raise ValueError(
            f"task_batches must provide at least 1 calibration batch for method={config.method!r}"
        )

    active_registry: PorousObstacleRegistry | None = obstacle_registry
    task_tile_fisher: dict[str, np.ndarray] | None = None
    prior_tile_fisher: dict[str, np.ndarray] | None = None
    permeability_dict: dict[str, np.ndarray] | None = None

    if config.granularity in ("block16", "block8"):
        tile_b = 8 if config.granularity == "block8" else 16
        tile_elems = tile_b * tile_b
        if need_task:
            from fractal_peft.quant.qfractal import compute_streamed_tile_fisher

            task_tile_fisher = compute_streamed_tile_fisher(
                base_model,
                target_names,
                task_batch_list,
                eff_loss_fn,
                device=device,
                num_batches=config.calib_batches,
                block_size=tile_b,
            )

        named = dict(base_model.named_modules())
        if need_prior:
            assert task_tile_fisher is not None
            req_tiles_map: dict[str, int] = {}
            for tname in target_names:
                bl_req = named[tname]
                tk_req = compute_target_k(
                    int(bl_req.out_features),
                    int(bl_req.in_features),
                    rank=config.r,
                    granularity=config.granularity,
                )
                if config.method in ("hybrid_lora_cfisher", "rosa_hybrid"):
                    _, kt_req = _resolve_hybrid_block16_split(
                        d_out=int(bl_req.out_features),
                        d_in=int(bl_req.in_features),
                        target_k=tk_req,
                        preferred_lora_rank=config.lora_rank,
                        max_rank=config.r,
                        tile_elems=tile_elems,
                    )
                    req_tiles_map[tname] = kt_req
                else:
                    req_tiles_map[tname] = tk_req // tile_elems
            if active_registry is not None and active_registry.is_initialized:
                permeability_dict = active_registry.compute_stage_permeability(
                    task_tile_fisher,
                    obstacle_exponent=config.obstacle_exponent,
                    seed=config.seed,
                    required_open_counts=req_tiles_map,
                )
            else:
                prior_batch_list = _take_calib_batches(prior_batches, config.calib_batches)
                if not prior_batch_list and config.auto_prior_shield and tokenizer is not None:
                    prior_batch_list = build_anchor_batches(tokenizer)[: config.calib_batches]
                if not prior_batch_list:
                    raise ValueError(
                        f"method={config.method!r} requires prior shielding: pass `tokenizer=...` "
                        f"(with auto_prior_shield=True), `prior_batches=...`, or an initialized "
                        f"`obstacle_registry=...`"
                    )
                from fractal_peft.quant.qfractal import compute_streamed_tile_fisher

                prior_tile_fisher = compute_streamed_tile_fisher(
                    base_model,
                    target_names,
                    prior_batch_list,
                    eff_loss_fn,
                    device=device,
                    num_batches=config.calib_batches,
                    block_size=tile_b,
                )
                if active_registry is None:
                    active_registry = PorousObstacleRegistry()
                active_registry.initialize_from_prior(prior_tile_fisher, seed=config.seed)
                permeability_dict = active_registry.compute_stage_permeability(
                    task_tile_fisher,
                    obstacle_exponent=config.obstacle_exponent,
                    seed=config.seed,
                    required_open_counts=req_tiles_map,
                )

        for idx, name in enumerate(target_names):
            base_layer = named[name]
            d_out = int(base_layer.out_features)
            d_in = int(base_layer.in_features)
            target_k = compute_target_k(d_out, d_in, rank=config.r, granularity=config.granularity)
            layer_seed = int(config.seed) * 1009 + idx * 37

            if config.method == "lora":
                unit_k = d_out + d_in
                if target_k % unit_k != 0:
                    raise ValueError(
                        f"LoRA on layer {name!r} ({d_out}x{d_in}) cannot match {config.granularity} budget "
                        f"target_k={target_k} as an integer multiple of (d_out + d_in)={unit_k}"
                    )
                eff_rank = target_k // unit_k
                adapter: nn.Module = _make_lora_adapter(
                    base_layer, rank=eff_rank, alpha=config.alpha
                )
            else:
                from fractal_peft.quant.qfractal import (
                    build_bsr16_tile_mask,
                    extract_layer_tile_summary,
                )

                w_tile_np = extract_layer_tile_summary(base_layer, block_size=tile_b)
                uses_repulsion = config.method in _REPULSIVE_METHODS
                rep_val = config.degree_repulsion if uses_repulsion else 0.0

                if config.method in ("hybrid_lora_cfisher", "rosa_hybrid"):
                    eff_lora_rank, k_tiles = _resolve_hybrid_block16_split(
                        d_out=d_out,
                        d_in=d_in,
                        target_k=target_k,
                        preferred_lora_rank=config.lora_rank,
                        max_rank=config.r,
                        tile_elems=tile_elems,
                    )
                    mask_method = (
                        "rosa_topk" if config.method == "rosa_hybrid" else "contrastive_fisher_ip"
                    )
                    tile_mask, mask_info = build_bsr16_tile_mask(
                        w_tile_np,
                        method=mask_method,
                        k_tiles=k_tiles,
                        inertia_force=config.inertia_force,
                        tile_fisher_np=(
                            task_tile_fisher[name] if task_tile_fisher is not None else None
                        ),
                        prior_tile_fisher_np=(
                            prior_tile_fisher[name] if prior_tile_fisher is not None else None
                        ),
                        permeability_override_np=(
                            permeability_dict[name]
                            if (
                                permeability_dict is not None
                                and config.method == "hybrid_lora_cfisher"
                            )
                            else None
                        ),
                        degree_repulsion=rep_val,
                        obstacle_exponent=config.obstacle_exponent,
                        seed=layer_seed,
                        block_size=tile_b,
                    )
                    adapter = HybridBSRLoRALinear(
                        base_layer,
                        lora_rank=eff_lora_rank,
                        tile_mask=tile_mask,
                        mask_info=mask_info,
                        alpha=config.alpha,
                        tile_size=tile_b,
                    )
                else:
                    k_tiles = target_k // tile_elems
                    perm_override = (
                        permeability_dict[name] if permeability_dict is not None else None
                    )
                    if (
                        perm_override is None
                        and config.method == "depin_fractal_ip"
                        and active_registry is not None
                        and name in active_registry.vein_masks
                    ):
                        vm = np.asarray(active_registry.vein_masks[name], dtype=bool)
                        perm_override = np.where(vm, 0.0, 1.0)
                    tile_mask, mask_info = build_bsr16_tile_mask(
                        w_tile_np,
                        method=config.method,
                        k_tiles=k_tiles,
                        inertia_force=config.inertia_force,
                        tile_fisher_np=(
                            task_tile_fisher[name] if task_tile_fisher is not None else None
                        ),
                        prior_tile_fisher_np=(
                            prior_tile_fisher[name] if prior_tile_fisher is not None else None
                        ),
                        permeability_override_np=perm_override,
                        degree_repulsion=rep_val,
                        obstacle_exponent=config.obstacle_exponent,
                        seed=layer_seed,
                        block_size=tile_b,
                    )
                    adapter = BSRSparseLinear(
                        base_layer,
                        tile_mask=tile_mask,
                        mask_info=mask_info,
                        tile_size=tile_b,
                    )

            _set_submodule(base_model, name, adapter)
    else:
        # Element-granularity fallback (`SparseMaskLinear` / `HybridLoRASparseLinear`)
        dense_task_fisher: dict[str, np.ndarray] | None = None
        dense_prior_fisher: dict[str, np.ndarray] | None = None
        if need_task:
            dense_task_fisher = compute_empirical_fisher(
                base_model,
                target_names,
                task_batch_list,
                eff_loss_fn,
                device=device,
                num_batches=config.calib_batches,
            )
        elem_perm_dict: dict[str, np.ndarray] | None = None
        named = dict(base_model.named_modules())
        if need_prior:
            if active_registry is not None and active_registry.is_initialized:
                dense_prior_fisher = active_registry.obstacles
                if dense_task_fisher is not None:
                    req_elem_map: dict[str, int] = {}
                    for tname in target_names:
                        bl_e = named[tname]
                        if isinstance(bl_e, nn.Linear):
                            tk_e = compute_target_k(
                                int(bl_e.out_features),
                                int(bl_e.in_features),
                                rank=config.r,
                                granularity=config.granularity,
                            )
                            if config.method in ("hybrid_lora_cfisher", "rosa_hybrid"):
                                tk_e -= int(config.lora_rank) * (
                                    int(bl_e.out_features) + int(bl_e.in_features)
                                )
                            req_elem_map[tname] = max(1, tk_e)
                    elem_perm_dict = active_registry.compute_stage_permeability(
                        dense_task_fisher,
                        obstacle_exponent=config.obstacle_exponent,
                        seed=config.seed,
                        required_open_counts=req_elem_map,
                    )
            else:
                prior_batch_list = _take_calib_batches(prior_batches, config.calib_batches)
                if not prior_batch_list and config.auto_prior_shield and tokenizer is not None:
                    prior_batch_list = build_anchor_batches(tokenizer)[: config.calib_batches]
                if not prior_batch_list:
                    raise ValueError(
                        f"method={config.method!r} requires prior shielding (`tokenizer` or `prior_batches`)"
                    )
                dense_prior_fisher = compute_empirical_fisher(
                    base_model,
                    target_names,
                    prior_batch_list,
                    eff_loss_fn,
                    device=device,
                    num_batches=config.calib_batches,
                )

        ord_cache = OrderedAxisCache()
        named = dict(base_model.named_modules())

        for idx, name in enumerate(target_names):
            base_lin = named[name]
            if not isinstance(base_lin, nn.Linear):
                raise TypeError(f"Element granularity requires nn.Linear, got {type(base_lin)}")
            d_out = int(base_lin.out_features)
            d_in = int(base_lin.in_features)
            target_k = compute_target_k(d_out, d_in, rank=config.r, granularity="element")
            layer_seed = int(config.seed) * 1009 + idx * 37

            if config.method == "lora":
                adapter = LoRALinear(base_lin, rank=config.r, alpha=config.alpha)
            elif config.method in ("hybrid_lora_cfisher", "rosa_hybrid"):
                w_np = base_lin.weight.detach().cpu().float().numpy()
                lora_k = config.lora_rank * (d_out + d_in)
                sparse_k = target_k - lora_k
                elem_method = (
                    "fisher_topk" if config.method == "rosa_hybrid" else "contrastive_fisher_ip"
                )
                ordering = None if elem_method == "fisher_topk" else ord_cache.get(name, w_np)
                mask_2d, mask_info = build_mask_for_layer(
                    w_np,
                    method=elem_method,
                    target_k=sparse_k,
                    granularity="element",
                    inertia_force=config.inertia_force,
                    fisher_np=(dense_task_fisher[name] if dense_task_fisher is not None else None),
                    prior_fisher_np=(
                        dense_prior_fisher[name] if dense_prior_fisher is not None else None
                    ),
                    ordering=ordering,
                    seed=layer_seed,
                    degree_repulsion=(
                        config.degree_repulsion if config.method in _REPULSIVE_METHODS else 0.0
                    ),
                    obstacle_exponent=config.obstacle_exponent,
                    permeability_override_np=(
                        elem_perm_dict[name]
                        if (elem_perm_dict is not None and elem_method == "contrastive_fisher_ip")
                        else None
                    ),
                )
                adapter = HybridLoRASparseLinear(
                    base_lin,
                    lora_rank=config.lora_rank,
                    flat_indices=np.flatnonzero(mask_2d),
                    mask_info=mask_info,
                    alpha=config.alpha,
                )
            else:
                w_np = base_lin.weight.detach().cpu().float().numpy()
                uses_ord = config.method not in (
                    "random_sparse",
                    "fisher_topk",
                    "contrastive_fisher_topk",
                )
                ordering = ord_cache.get(name, w_np) if uses_ord else None
                mask_2d, mask_info = build_mask_for_layer(
                    w_np,
                    method=config.method,
                    target_k=target_k,
                    granularity="element",
                    inertia_force=config.inertia_force,
                    fisher_np=(dense_task_fisher[name] if dense_task_fisher is not None else None),
                    prior_fisher_np=(
                        dense_prior_fisher[name] if dense_prior_fisher is not None else None
                    ),
                    ordering=ordering,
                    seed=layer_seed,
                    degree_repulsion=(
                        config.degree_repulsion if config.method in _REPULSIVE_METHODS else 0.0
                    ),
                    obstacle_exponent=config.obstacle_exponent,
                    permeability_override_np=(
                        elem_perm_dict[name]
                        if (
                            elem_perm_dict is not None
                            and config.method in ("contrastive_fisher_ip", "depin_cfisher_ip")
                        )
                        else None
                    ),
                )
                adapter = SparseMaskLinear(
                    base_lin,
                    flat_indices=np.flatnonzero(mask_2d),
                    mask_info=mask_info,
                )

            _set_submodule(base_model, name, adapter)

    return FractalPeftModel(
        base_model,
        config,
        target_names=target_names,
        obstacle_registry=active_registry,
        last_task_tile_fisher=task_tile_fisher,
    )
