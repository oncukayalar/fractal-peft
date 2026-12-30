"""PyTorch PEFT adapters with bit-exact parameter-budget parity."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_peft.fisher import (
    compute_contrastive_landscape,
    pool_landscape_blocks,
    rank_normalize_landscape,
)
from fractal_peft.ip_kernels import (
    BC_CLOSED,
    DEFAULT_FIELD_BIAS,
    extract_shortest_active_backbone,
    generate_exact_k_ip_mask,
)
from fractal_peft.metrics import spanning_metrics
from fractal_peft.ordering import (
    OrderedAxisCache,
    apply_ordering,
    compute_fiedler_ordering,
    random_permutation_pair,
    unapply_ordering,
)

DEFAULT_DEGREE_REPULSION = 1.8
DEFAULT_OBSTACLE_EXPONENT = 2.0
DEFAULT_DEPIN_FRACTION = 0.15

ALL_METHODS = (
    "lora",
    "random_sparse",
    "fisher_topk",
    "fractal_ip",
    "fractal_ip_grad",
    "fractal_ip_permuted",
    "fisher_ip",
    "fisher_ip_grad",
    "repulsive_fractal_ip",
    "contrastive_fisher_topk",
    "contrastive_fisher_ip",
    "depin_fractal_ip",
    "depin_cfisher_ip",
    "hybrid_lora_cfisher",
    "full_ft",
)

SPARSE_METHODS = (
    "random_sparse",
    "fisher_topk",
    "fractal_ip",
    "fractal_ip_grad",
    "fractal_ip_permuted",
    "fisher_ip",
    "fisher_ip_grad",
    "repulsive_fractal_ip",
    "contrastive_fisher_topk",
    "contrastive_fisher_ip",
    "depin_fractal_ip",
    "depin_cfisher_ip",
)

CONTRASTIVE_METHODS = (
    "contrastive_fisher_topk",
    "contrastive_fisher_ip",
    "depin_cfisher_ip",
    "hybrid_lora_cfisher",
)

DEPIN_METHODS = (
    "depin_fractal_ip",
    "depin_cfisher_ip",
)

GRANULARITIES = ("element", "block8", "block16")


def trainable_float_count(module: nn.Module) -> int:
    """Return the exact integer count of trainable scalar floats in `module`."""
    return sum(int(p.numel()) for p in module.parameters() if p.requires_grad)


def adapter_float_count(module: nn.Module) -> int:
    """Return trainable float count belonging strictly to injected adapter layers."""
    from fractal_peft.kernels.triton_bsr16 import BSRSparseLinear, HybridBSRLoRALinear

    adapter_cls = (
        LoRALinear,
        SparseMaskLinear,
        HybridLoRASparseLinear,
        BSRSparseLinear,
        HybridBSRLoRALinear,
    )
    total = 0
    for mod in module.modules():
        if isinstance(mod, adapter_cls):
            total += trainable_float_count(mod)
    return total


def compute_target_k(
    d_out: int,
    d_in: int,
    rank: int,
    granularity: str = "element",
) -> int:
    """Compute exact trainable float budget K matching LoRA rank `r`."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    lora_k = int(rank) * (int(d_out) + int(d_in))
    if granularity == "element":
        return min(lora_k, int(d_out) * int(d_in))
    if granularity in ("block8", "block16"):
        b_sz = 8 if granularity == "block8" else 16
        b_elems = b_sz * b_sz
        if d_out % b_sz != 0 or d_in % b_sz != 0:
            raise ValueError(
                f"{granularity} requires dimensions divisible by {b_sz}, got ({d_out}, {d_in})"
            )
        blocks = max(1, round(lora_k / float(b_elems)))
        max_blocks = (d_out // b_sz) * (d_in // b_sz)
        return min(blocks, max_blocks) * b_elems
    raise ValueError(f"Unknown granularity {granularity!r}; expected one of {GRANULARITIES}")


def assert_exact_budget_parity(counts_by_method: dict[str, int]) -> None:
    """Assert bit-exact integer parameter-count parity across compared PEFT methods."""
    if not counts_by_method:
        raise ValueError("counts_by_method cannot be empty")
    items = list(counts_by_method.items())
    ref_name, ref_val = items[0]
    for name, val in items[1:]:
        if int(val) != int(ref_val):
            raise AssertionError(
                f"Parameter budget mismatch: {name}={val} != {ref_name}={ref_val} "
                f"(all={counts_by_method})"
            )


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer: dW = (alpha / r) * B @ A."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.d_out = int(base.out_features)
        self.d_in = int(base.in_features)
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.rank)

        for p in self.base.parameters():
            p.requires_grad_(False)

        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.d_in), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.d_out, self.rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (
            F.linear(
                F.linear(x.to(self.lora_A.dtype), self.lora_A),
                self.lora_B,
            )
            * self.scaling
        )
        return base_out + lora_out.to(base_out.dtype)


class SparseMaskLinear(nn.Module):
    """Exact-K sparse additive adapter wrapping a frozen nn.Linear: dW = M * U."""

    def __init__(
        self,
        base: nn.Linear,
        flat_indices: np.ndarray,
        mask_info: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.d_out = int(base.out_features)
        self.d_in = int(base.in_features)

        for p in self.base.parameters():
            p.requires_grad_(False)

        idx_np = np.asarray(flat_indices, dtype=np.int64).ravel()
        if idx_np.size == 0:
            raise ValueError("flat_indices cannot be empty")
        if np.unique(idx_np).size != idx_np.size:
            raise ValueError("flat_indices must contain unique coordinates")
        if idx_np.min() < 0 or idx_np.max() >= self.d_out * self.d_in:
            raise ValueError("flat_indices out of bounds for linear weight")

        device = base.weight.device
        self.register_buffer(
            "flat_indices",
            torch.from_numpy(idx_np).to(device=device, dtype=torch.int64),
        )
        self.delta_values = nn.Parameter(
            torch.zeros(idx_np.size, device=device, dtype=torch.float32)
        )
        self.mask_info = dict(mask_info or {})

    def delta_weight(self) -> torch.Tensor:
        out = torch.zeros(
            self.d_out * self.d_in,
            device=self.delta_values.device,
            dtype=self.delta_values.dtype,
        )
        out = out.scatter_add(0, self.flat_indices, self.delta_values)
        return out.view(self.d_out, self.d_in)

    def mask_2d(self) -> torch.Tensor:
        m = torch.zeros(
            self.d_out * self.d_in,
            device=self.flat_indices.device,
            dtype=torch.bool,
        )
        m[self.flat_indices] = True
        return m.view(self.d_out, self.d_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_flat = self.base.weight.reshape(-1)
        delta = self.delta_values.to(dtype=w_flat.dtype)
        w_eff = w_flat.scatter_add(0, self.flat_indices, delta).view(self.d_out, self.d_in)
        return F.linear(x, w_eff, self.base.bias)


class HybridLoRASparseLinear(nn.Module):
    """Bit-exact matched-budget hybrid: rank-r_low LoRA + exact-(K - K_lora) percolation mask."""

    def __init__(
        self,
        base: nn.Linear,
        lora_rank: int,
        flat_indices: np.ndarray,
        mask_info: dict[str, Any] | None = None,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.d_out = int(base.out_features)
        self.d_in = int(base.in_features)
        self.lora_rank = int(lora_rank)
        if self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
        self.alpha = float(self.lora_rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.lora_rank)

        for p in self.base.parameters():
            p.requires_grad_(False)

        idx_np = np.asarray(flat_indices, dtype=np.int64).ravel()
        if idx_np.size == 0:
            raise ValueError("flat_indices cannot be empty in HybridLoRASparseLinear")
        if np.unique(idx_np).size != idx_np.size:
            raise ValueError("flat_indices must contain unique coordinates")
        if idx_np.min() < 0 or idx_np.max() >= self.d_out * self.d_in:
            raise ValueError("flat_indices out of bounds for linear weight")

        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.lora_rank, self.d_in), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.d_out, self.lora_rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.register_buffer(
            "flat_indices",
            torch.from_numpy(idx_np).to(device=device, dtype=torch.int64),
        )
        self.delta_values = nn.Parameter(
            torch.zeros(idx_np.size, device=device, dtype=torch.float32)
        )
        self.mask_info = dict(mask_info or {})

    def delta_weight(self) -> torch.Tensor:
        out = torch.zeros(
            self.d_out * self.d_in,
            device=self.delta_values.device,
            dtype=self.delta_values.dtype,
        )
        out = out.scatter_add(0, self.flat_indices, self.delta_values).view(self.d_out, self.d_in)
        return out + (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_flat = self.base.weight.reshape(-1)
        delta = self.delta_values.to(dtype=w_flat.dtype)
        w_eff = w_flat.scatter_add(0, self.flat_indices, delta).view(self.d_out, self.d_in)
        sparse_out = F.linear(x, w_eff, self.base.bias)
        lora_out = (
            F.linear(
                F.linear(x.to(self.lora_A.dtype), self.lora_A),
                self.lora_B,
            )
            * self.scaling
        )
        return sparse_out + lora_out.to(sparse_out.dtype)


def _rank_normalize_preserving_zeros(mat: np.ndarray, k_req: int, seed: int) -> np.ndarray:
    """Rank-normalize strictly positive pores onto (0, 1] while holding sealed 0.0 veins at 0.0."""
    open_mask = mat > 0.0
    if np.all(open_mask) or int(np.count_nonzero(open_mask)) < int(k_req):
        return rank_normalize_landscape(mat, seed=seed)
    out = np.zeros_like(mat, dtype=np.float64)
    out[open_mask] = rank_normalize_landscape(mat[open_mask].reshape(1, -1), seed=seed).ravel()
    return out


def build_mask_for_layer(
    weight_np: np.ndarray,
    method: str,
    target_k: int,
    granularity: str = "element",
    inertia_force: float = 4.2,
    field_bias: float = DEFAULT_FIELD_BIAS,
    fisher_np: np.ndarray | None = None,
    prior_fisher_np: np.ndarray | None = None,
    ordering: tuple[np.ndarray, np.ndarray] | None = None,
    seed: int = 0,
    degree_repulsion: float | None = None,
    obstacle_exponent: float = DEFAULT_OBSTACLE_EXPONENT,
    permeability_override_np: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct an exact-K 2D boolean mask in native layer coordinates."""
    w = np.asarray(weight_np, dtype=np.float64)
    d_out, d_in = w.shape
    total = d_out * d_in
    if target_k < 1 or target_k > total:
        raise ValueError(f"target_k={target_k} out of range for shape {(d_out, d_in)}")

    rng = np.random.default_rng(seed)

    if method == "random_sparse":
        if granularity == "element":
            chosen = rng.choice(total, size=target_k, replace=False)
            mask = np.zeros(total, dtype=bool)
            mask[chosen] = True
            mask_native = mask.reshape(d_out, d_in)
        elif granularity in ("block8", "block16"):
            b_sz = 8 if granularity == "block8" else 16
            r_b, c_b = d_out // b_sz, d_in // b_sz
            k_tiles = target_k // (b_sz * b_sz)
            chosen_tiles = rng.choice(r_b * c_b, size=k_tiles, replace=False)
            mask_tile = np.zeros(r_b * c_b, dtype=bool)
            mask_tile[chosen_tiles] = True
            mask_native = np.kron(mask_tile.reshape(r_b, c_b), np.ones((b_sz, b_sz), dtype=bool))
        else:
            raise ValueError(f"Unknown granularity {granularity!r}")
        span = spanning_metrics(mask_native)
        return mask_native, {
            "method": method,
            "granularity": granularity,
            "target_k": int(target_k),
            "actual_k": int(np.count_nonzero(mask_native)),
            "df_intrinsic": float("nan"),
            "df_mask": float("nan"),
            "spanned": bool(span["spans_any"]),
            "num_components": int(span["num_components"]),
        }

    if method in ("fisher_topk", "contrastive_fisher_topk"):
        if fisher_np is None:
            raise ValueError(f"fisher_np is required for method={method!r}")
        s_mat = np.asarray(fisher_np, dtype=np.float64)
        if s_mat.shape != (d_out, d_in):
            raise ValueError(f"fisher_np shape {s_mat.shape} != {(d_out, d_in)}")
        is_contrastive = method == "contrastive_fisher_topk"
        if is_contrastive:
            if prior_fisher_np is None:
                raise ValueError("prior_fisher_np is required for method='contrastive_fisher_topk'")
            p_mat = np.asarray(prior_fisher_np, dtype=np.float64)
            if p_mat.shape != (d_out, d_in):
                raise ValueError(f"prior_fisher_np shape {p_mat.shape} != {(d_out, d_in)}")
        else:
            p_mat = None

        if granularity == "element":
            if is_contrastive and p_mat is not None:
                s_norm = compute_contrastive_landscape(
                    s_mat, p_mat, obstacle_exponent=obstacle_exponent, seed=seed
                ).ravel()
            else:
                s_norm = rank_normalize_landscape(s_mat, seed=seed).ravel()
            top_idx = np.argpartition(s_norm, -target_k)[-target_k:]
            mask = np.zeros(total, dtype=bool)
            mask[top_idx] = True
            mask_native = mask.reshape(d_out, d_in)
        elif granularity in ("block8", "block16"):
            b_sz = 8 if granularity == "block8" else 16
            r_b, c_b = d_out // b_sz, d_in // b_sz
            k_tiles = target_k // (b_sz * b_sz)
            s_tile = pool_landscape_blocks(s_mat, block_size=b_sz)
            if is_contrastive and p_mat is not None:
                p_tile = pool_landscape_blocks(p_mat, block_size=b_sz)
                s_norm = compute_contrastive_landscape(
                    s_tile, p_tile, obstacle_exponent=obstacle_exponent, seed=seed
                ).ravel()
            else:
                s_norm = rank_normalize_landscape(s_tile, seed=seed).ravel()
            top_idx = np.argpartition(s_norm, -k_tiles)[-k_tiles:]
            mask_tile = np.zeros(r_b * c_b, dtype=bool)
            mask_tile[top_idx] = True
            mask_native = np.kron(mask_tile.reshape(r_b, c_b), np.ones((b_sz, b_sz), dtype=bool))
        else:
            raise ValueError(f"Unknown granularity {granularity!r}")
        span = spanning_metrics(mask_native)
        return mask_native, {
            "method": method,
            "granularity": granularity,
            "target_k": int(target_k),
            "actual_k": int(np.count_nonzero(mask_native)),
            "df_intrinsic": float("nan"),
            "df_mask": float("nan"),
            "spanned": bool(span["spans_any"]),
            "num_components": int(span["num_components"]),
        }

    ip_methods = (
        "fractal_ip",
        "fractal_ip_grad",
        "fractal_ip_permuted",
        "fisher_ip",
        "fisher_ip_grad",
        "repulsive_fractal_ip",
        "contrastive_fisher_ip",
        "depin_fractal_ip",
        "depin_cfisher_ip",
    )
    if method in ip_methods:
        if ordering is None:
            if method in ("fractal_ip_grad", "fisher_ip_grad"):
                raise ValueError(f"ordering (grad covariance) is required for method={method!r}")
            pi_r, pi_c = compute_fiedler_ordering(w)
        else:
            pi_r, pi_c = ordering

        uses_repulsion = method in (
            "repulsive_fractal_ip",
            "contrastive_fisher_ip",
            "depin_fractal_ip",
            "depin_cfisher_ip",
        )
        rep_gamma = (
            float(degree_repulsion)
            if degree_repulsion is not None
            else (DEFAULT_DEGREE_REPULSION if uses_repulsion else 0.0)
        )

        is_quenched = method in (
            "fractal_ip",
            "fractal_ip_grad",
            "fractal_ip_permuted",
            "repulsive_fractal_ip",
            "depin_fractal_ip",
        )
        is_contrastive_ip = method in ("contrastive_fisher_ip", "depin_cfisher_ip")

        if is_quenched:
            if granularity == "element":
                landscape = rng.random((d_out, d_in), dtype=np.float64)
                mask_ord, ip_info = generate_exact_k_ip_mask(
                    landscape,
                    target_k=target_k,
                    inertia_force=inertia_force,
                    field_bias=field_bias,
                    bc=BC_CLOSED,
                    degree_repulsion=rep_gamma,
                )
            elif granularity in ("block8", "block16"):
                b_sz = 8 if granularity == "block8" else 16
                r_b, c_b = d_out // b_sz, d_in // b_sz
                landscape = rng.random((r_b, c_b), dtype=np.float64)
                mask_tile, ip_info = generate_exact_k_ip_mask(
                    landscape,
                    target_k=target_k // (b_sz * b_sz),
                    inertia_force=inertia_force,
                    field_bias=field_bias,
                    bc=BC_CLOSED,
                    degree_repulsion=rep_gamma,
                )
                mask_ord = np.kron(mask_tile, np.ones((b_sz, b_sz), dtype=bool))
            else:
                raise ValueError(f"Unknown granularity {granularity!r}")
        else:
            if permeability_override_np is not None:
                c_mat = np.asarray(permeability_override_np, dtype=np.float64)
                if c_mat.shape != (d_out, d_in):
                    raise ValueError(
                        f"permeability_override_np shape {c_mat.shape} != {(d_out, d_in)}"
                    )
                c_ord = apply_ordering(c_mat, pi_r, pi_c)
                if granularity == "element":
                    landscape = _rank_normalize_preserving_zeros(c_ord, k_req=target_k, seed=seed)
                    mask_ord, ip_info = generate_exact_k_ip_mask(
                        landscape,
                        target_k=target_k,
                        inertia_force=inertia_force,
                        field_bias=field_bias,
                        bc=BC_CLOSED,
                        degree_repulsion=rep_gamma,
                    )
                elif granularity in ("block8", "block16"):
                    b_sz = 8 if granularity == "block8" else 16
                    c_tile = pool_landscape_blocks(c_ord, block_size=b_sz)
                    k_tiles_req = target_k // (b_sz * b_sz)
                    landscape = _rank_normalize_preserving_zeros(
                        c_tile, k_req=k_tiles_req, seed=seed
                    )
                    mask_tile, ip_info = generate_exact_k_ip_mask(
                        landscape,
                        target_k=k_tiles_req,
                        inertia_force=inertia_force,
                        field_bias=field_bias,
                        bc=BC_CLOSED,
                        degree_repulsion=rep_gamma,
                    )
                    mask_ord = np.kron(mask_tile, np.ones((b_sz, b_sz), dtype=bool))
                else:
                    raise ValueError(f"Unknown granularity {granularity!r}")
            else:
                if fisher_np is None:
                    raise ValueError(f"fisher_np is required for method={method!r}")
                s_ord = apply_ordering(np.asarray(fisher_np, dtype=np.float64), pi_r, pi_c)
                p_ord: np.ndarray | None = None
                if is_contrastive_ip:
                    if prior_fisher_np is None:
                        raise ValueError(f"prior_fisher_np is required for method={method!r}")
                    p_ord = apply_ordering(
                        np.asarray(prior_fisher_np, dtype=np.float64), pi_r, pi_c
                    )

                if granularity == "element":
                    if is_contrastive_ip and p_ord is not None:
                        landscape = compute_contrastive_landscape(
                            s_ord, p_ord, obstacle_exponent=obstacle_exponent, seed=seed
                        )
                    else:
                        landscape = rank_normalize_landscape(s_ord, seed=seed)
                    mask_ord, ip_info = generate_exact_k_ip_mask(
                        landscape,
                        target_k=target_k,
                        inertia_force=inertia_force,
                        field_bias=field_bias,
                        bc=BC_CLOSED,
                        degree_repulsion=rep_gamma,
                    )
                elif granularity in ("block8", "block16"):
                    b_sz = 8 if granularity == "block8" else 16
                    s_tile = pool_landscape_blocks(s_ord, block_size=b_sz)
                    if is_contrastive_ip and p_ord is not None:
                        p_tile = pool_landscape_blocks(p_ord, block_size=b_sz)
                        landscape = compute_contrastive_landscape(
                            s_tile, p_tile, obstacle_exponent=obstacle_exponent, seed=seed
                        )
                    else:
                        landscape = rank_normalize_landscape(s_tile, seed=seed)
                    mask_tile, ip_info = generate_exact_k_ip_mask(
                        landscape,
                        target_k=target_k // (b_sz * b_sz),
                        inertia_force=inertia_force,
                        field_bias=field_bias,
                        bc=BC_CLOSED,
                        degree_repulsion=rep_gamma,
                    )
                    mask_ord = np.kron(mask_tile, np.ones((b_sz, b_sz), dtype=bool))
                else:
                    raise ValueError(f"Unknown granularity {granularity!r}")

        if method == "fractal_ip_permuted":
            if granularity == "element":
                rand_r, rand_c = random_permutation_pair(d_out, d_in, seed=seed + 1_000_003)
                mask_native = mask_ord[np.ix_(rand_r, rand_c)]
            else:
                b_sz = 8 if granularity == "block8" else 16
                r_b, c_b = d_out // b_sz, d_in // b_sz
                rand_rb, rand_cb = random_permutation_pair(r_b, c_b, seed=seed + 1_000_003)
                tile_view = mask_ord.reshape(r_b, b_sz, c_b, b_sz)[:, 0, :, 0]
                mask_native = np.kron(
                    tile_view[np.ix_(rand_rb, rand_cb)],
                    np.ones((b_sz, b_sz), dtype=bool),
                )
        else:
            mask_native = unapply_ordering(mask_ord, pi_r, pi_c)

        actual_k = int(np.count_nonzero(mask_native))
        if actual_k != target_k:
            raise RuntimeError(f"Mask count mismatch: {actual_k} != {target_k}")

        return mask_native, {
            "method": method,
            "granularity": granularity,
            "inertia_force": float(inertia_force),
            "field_bias": float(field_bias),
            "degree_repulsion": rep_gamma,
            "target_k": int(target_k),
            "actual_k": actual_k,
            "df_intrinsic": float(ip_info["df_intrinsic"]),
            "df_mask": float(ip_info["df_mask"]),
            "spanned": bool(ip_info["spanned"]),
            "regime": str(ip_info["regime"]),
        }

    raise ValueError(f"Unsupported mask method {method!r}")


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def inject_adapters(
    model: nn.Module,
    target_names: list[str],
    method: str,
    rank: int = 8,
    granularity: str = "element",
    inertia_force: float = 4.2,
    field_bias: float = DEFAULT_FIELD_BIAS,
    fisher_dict: dict[str, np.ndarray] | None = None,
    prior_fisher_dict: dict[str, np.ndarray] | None = None,
    ordering_cache: OrderedAxisCache | None = None,
    grad_ordering_dict: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    seed: int = 0,
    unfreeze_prefixes: tuple[str, ...] = (),
    lora_alpha: float | None = None,
    degree_repulsion: float | None = None,
    obstacle_exponent: float = DEFAULT_OBSTACLE_EXPONENT,
) -> tuple[nn.Module, dict[str, Any]]:
    """Replace `target_names` nn.Linear modules in `model` with the chosen PEFT adapter."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS}")

    named_modules = dict(model.named_modules())
    for name in target_names:
        if name not in named_modules:
            raise KeyError(f"Target layer {name!r} not found in model")
        if not isinstance(named_modules[name], nn.Linear):
            raise TypeError(
                f"Target layer {name!r} is {type(named_modules[name])}, expected nn.Linear"
            )

    # Freeze all parameters first, then selectively unfreeze either full_ft or unfreeze_prefixes
    if method == "full_ft":
        for p in model.parameters():
            p.requires_grad_(True)
        target_param_count = sum(named_modules[n].weight.numel() for n in target_names)
        return model, {
            "method": method,
            "granularity": granularity,
            "rank": int(rank),
            "adapter_params": int(target_param_count),
            "total_trainable_params": trainable_float_count(model),
            "mean_df_intrinsic": float("nan"),
            "mean_df_mask": float("nan"),
            "spanning_fraction": 1.0,
            "per_layer": {},
        }

    for p in model.parameters():
        p.requires_grad_(False)

    if unfreeze_prefixes:
        for pname, p in model.named_parameters():
            if any(pname.startswith(prefix) for prefix in unfreeze_prefixes):
                p.requires_grad_(True)

    cache = ordering_cache if ordering_cache is not None else OrderedAxisCache()
    per_layer: dict[str, dict[str, Any]] = {}
    df_int_list: list[float] = []
    df_mask_list: list[float] = []
    span_list: list[float] = []

    for idx, name in enumerate(target_names):
        base_linear = named_modules[name]
        assert isinstance(base_linear, nn.Linear)
        d_out = int(base_linear.out_features)
        d_in = int(base_linear.in_features)
        target_k = compute_target_k(d_out, d_in, rank=rank, granularity=granularity)

        if method == "lora":
            unit_k = d_out + d_in
            if target_k % unit_k != 0:
                raise ValueError(
                    f"LoRA on layer {name!r} ({d_out}x{d_in}) cannot match {granularity} budget "
                    f"target_k={target_k} as an integer multiple of (d_out + d_in)={unit_k}"
                )
            eff_rank = target_k // unit_k
            adapter: nn.Module = LoRALinear(base_linear, rank=eff_rank, alpha=lora_alpha)
            layer_info: dict[str, Any] = {
                "target_k": int(target_k),
                "actual_k": trainable_float_count(adapter),
                "spanned": False,
            }
        elif method == "hybrid_lora_cfisher":
            w_np = base_linear.weight.detach().cpu().float().numpy()
            ordering = cache.get(name, w_np)
            fisher_np = (
                fisher_dict[name] if fisher_dict is not None and name in fisher_dict else None
            )
            prior_np = (
                prior_fisher_dict[name]
                if prior_fisher_dict is not None and name in prior_fisher_dict
                else None
            )
            layer_seed = int(seed) * 1009 + idx * 37
            unit_k = d_out + d_in
            # Pick smallest LoRA rank in [1, rank) leaving a positive tile-aligned sparse quota
            lora_r = 1
            if granularity in ("block8", "block16") and rank > 1:
                b_elems = 64 if granularity == "block8" else 256
                found_r: int | None = None
                for cand_r in range(1, rank):
                    rem = target_k - cand_r * unit_k
                    if rem >= b_elems and rem % b_elems == 0:
                        found_r = cand_r
                        break
                if found_r is None:
                    raise ValueError(
                        f"Cannot partition block target_k={target_k} for layer {name!r} ({d_out}x{d_in}) "
                        f"into lora_rank * {unit_k} + {b_elems} * k_tiles (max_rank={rank})"
                    )
                lora_r = found_r
            lora_k = lora_r * unit_k
            if target_k <= lora_k:
                # Fallback to pure contrastive_fisher_ip at ultra-sparse r=1 where K == d_out + d_in
                mask_native, layer_info = build_mask_for_layer(
                    w_np,
                    method="contrastive_fisher_ip",
                    target_k=target_k,
                    granularity=granularity,
                    inertia_force=inertia_force,
                    field_bias=field_bias,
                    fisher_np=fisher_np,
                    prior_fisher_np=prior_np,
                    ordering=ordering,
                    seed=layer_seed,
                    degree_repulsion=degree_repulsion,
                    obstacle_exponent=obstacle_exponent,
                )
                flat_indices = np.flatnonzero(mask_native)
                adapter = SparseMaskLinear(
                    base_linear, flat_indices=flat_indices, mask_info=layer_info
                )
            else:
                sparse_k = target_k - lora_k
                mask_native, layer_info = build_mask_for_layer(
                    w_np,
                    method="contrastive_fisher_ip",
                    target_k=sparse_k,
                    granularity=granularity,
                    inertia_force=inertia_force,
                    field_bias=field_bias,
                    fisher_np=fisher_np,
                    prior_fisher_np=prior_np,
                    ordering=ordering,
                    seed=layer_seed,
                    degree_repulsion=degree_repulsion,
                    obstacle_exponent=obstacle_exponent,
                )
                flat_indices = np.flatnonzero(mask_native)
                layer_info["target_k"] = int(target_k)
                layer_info["actual_k"] = int(lora_k + flat_indices.size)
                layer_info["lora_rank"] = int(lora_r)
                layer_info["sparse_k"] = int(sparse_k)
                adapter = HybridLoRASparseLinear(
                    base_linear,
                    lora_rank=lora_r,
                    flat_indices=flat_indices,
                    mask_info=layer_info,
                )
            if not math.isnan(layer_info.get("df_intrinsic", float("nan"))):
                df_int_list.append(float(layer_info["df_intrinsic"]))
            if not math.isnan(layer_info.get("df_mask", float("nan"))):
                df_mask_list.append(float(layer_info["df_mask"]))
            span_list.append(1.0 if layer_info.get("spanned", False) else 0.0)
        else:
            w_np = base_linear.weight.detach().cpu().float().numpy()
            if method in ("fractal_ip_grad", "fisher_ip_grad"):
                if grad_ordering_dict is None or name not in grad_ordering_dict:
                    raise ValueError(
                        f"grad_ordering_dict missing layer {name!r} for method={method!r}"
                    )
                ordering = grad_ordering_dict[name]
            elif method in (
                "fractal_ip",
                "fractal_ip_permuted",
                "fisher_ip",
                "repulsive_fractal_ip",
                "contrastive_fisher_ip",
                "depin_fractal_ip",
                "depin_cfisher_ip",
            ):
                ordering = cache.get(name, w_np)
            else:
                ordering = None
            fisher_np = (
                fisher_dict[name] if fisher_dict is not None and name in fisher_dict else None
            )
            prior_np = (
                prior_fisher_dict[name]
                if prior_fisher_dict is not None and name in prior_fisher_dict
                else None
            )
            layer_seed = int(seed) * 1009 + idx * 37
            mask_native, layer_info = build_mask_for_layer(
                w_np,
                method=method,
                target_k=target_k,
                granularity=granularity,
                inertia_force=inertia_force,
                field_bias=field_bias,
                fisher_np=fisher_np,
                prior_fisher_np=prior_np,
                ordering=ordering,
                seed=layer_seed,
                degree_repulsion=degree_repulsion,
                obstacle_exponent=obstacle_exponent,
            )
            flat_indices = np.flatnonzero(mask_native)
            adapter = SparseMaskLinear(base_linear, flat_indices=flat_indices, mask_info=layer_info)
            if not math.isnan(layer_info.get("df_intrinsic", float("nan"))):
                df_int_list.append(float(layer_info["df_intrinsic"]))
            if not math.isnan(layer_info.get("df_mask", float("nan"))):
                df_mask_list.append(float(layer_info["df_mask"]))
            span_list.append(1.0 if layer_info.get("spanned", False) else 0.0)

        _set_submodule(model, name, adapter)
        per_layer[name] = layer_info

    summary = {
        "method": method,
        "granularity": granularity,
        "rank": int(rank),
        "inertia_force": float(inertia_force),
        "adapter_params": adapter_float_count(model),
        "total_trainable_params": trainable_float_count(model),
        "mean_df_intrinsic": float(np.mean(df_int_list)) if df_int_list else float("nan"),
        "mean_df_mask": float(np.mean(df_mask_list)) if df_mask_list else float("nan"),
        "spanning_fraction": float(np.mean(span_list)) if span_list else float("nan"),
        "per_layer": per_layer,
    }
    return model, summary


def _four_neighbor_perimeter(mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of inactive 4-connected neighbors of `mask`."""
    p = np.zeros_like(mask, dtype=bool)
    if mask.shape[0] > 1:
        p[1:, :] |= mask[:-1, :]
        p[:-1, :] |= mask[1:, :]
    if mask.shape[1] > 1:
        p[:, 1:] |= mask[:, :-1]
        p[:, :-1] |= mask[:, 1:]
    return p & (~mask)


def _depin_single_mask_2d(
    mask_native: np.ndarray,
    mag_native: np.ndarray,
    drive_native: np.ndarray,
    pi_r: np.ndarray,
    pi_c: np.ndarray,
    granularity: str = "element",
    depin_fraction: float = DEFAULT_DEPIN_FRACTION,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Thermally depin weakest non-backbone sites and re-invade highest-drive perimeter sites."""
    d_out, d_in = mask_native.shape
    mask_ord = apply_ordering(mask_native, pi_r, pi_c)
    mag_ord = apply_ordering(mag_native, pi_r, pi_c)
    drive_ord = apply_ordering(drive_native, pi_r, pi_c)

    if granularity in ("block8", "block16"):
        b_sz = 8 if granularity == "block8" else 16
        r_b, c_b = d_out // b_sz, d_in // b_sz
        m_grid = mask_ord.reshape(r_b, b_sz, c_b, b_sz)[:, 0, :, 0].copy()
        mag_grid = np.sqrt((mag_ord.reshape(r_b, b_sz, c_b, b_sz) ** 2).sum(axis=(1, 3)))
        drive_grid = pool_landscape_blocks(drive_ord, block_size=b_sz)
    elif granularity == "element":
        m_grid = mask_ord.copy()
        mag_grid = mag_ord
        drive_grid = drive_ord
    else:
        raise ValueError(f"Unknown granularity {granularity!r}")

    transposed = m_grid.shape[0] > m_grid.shape[1]
    m_work = np.ascontiguousarray(m_grid.T if transposed else m_grid)
    mag_work = np.ascontiguousarray(mag_grid.T if transposed else mag_grid)
    drive_work = np.ascontiguousarray(drive_grid.T if transposed else drive_grid)

    k_grid = int(np.count_nonzero(m_work))
    backbone = extract_shortest_active_backbone(m_work)
    droppable = np.flatnonzero(m_work & (~backbone))
    req_m = int(round(float(depin_fraction) * float(k_grid)))
    if req_m <= 0 or droppable.size == 0:
        return mask_native, 0

    rng = np.random.default_rng(seed)
    mag_vals = mag_work.ravel()[droppable]
    mag_scale = float(np.max(mag_vals)) if np.any(mag_vals > 0.0) else 1.0
    order_mag = np.argsort(
        mag_vals + rng.uniform(0.0, 1e-12 * mag_scale, size=droppable.size), kind="mergesort"
    )
    cand_drop = droppable[order_mag[: min(req_m, droppable.size)]]

    surviving = m_work.copy()
    surviving.ravel()[cand_drop] = False
    perim = _four_neighbor_perimeter(surviving) & (~m_work) & (drive_work > 0.0)
    perim_coords = np.flatnonzero(perim)
    actual_m = min(int(cand_drop.size), int(perim_coords.size))
    if actual_m <= 0:
        return mask_native, 0

    drop_flat = cand_drop[:actual_m]
    drive_vals = drive_work.ravel()[perim_coords]
    drive_scale = float(np.max(np.abs(drive_vals))) if np.any(drive_vals != 0.0) else 1.0
    order_drive = np.argsort(
        drive_vals + rng.uniform(0.0, 1e-12 * drive_scale, size=perim_coords.size),
        kind="mergesort",
    )
    grow_flat = perim_coords[order_drive[-actual_m:]]

    new_m_work = m_work.copy()
    new_m_work.ravel()[drop_flat] = False
    new_m_work.ravel()[grow_flat] = True
    if int(np.count_nonzero(new_m_work)) != k_grid:
        raise RuntimeError("Thermal depinning violated grid exact-K invariant")

    new_m_grid = np.ascontiguousarray(new_m_work.T if transposed else new_m_work)
    if granularity in ("block8", "block16"):
        b_sz = 8 if granularity == "block8" else 16
        new_mask_ord = np.kron(new_m_grid, np.ones((b_sz, b_sz), dtype=bool))
        swapped_floats = actual_m * (b_sz * b_sz)
    else:
        new_mask_ord = new_m_grid
        swapped_floats = actual_m

    new_mask_native = unapply_ordering(new_mask_ord, pi_r, pi_c)
    if int(np.count_nonzero(new_mask_native)) != int(np.count_nonzero(mask_native)):
        raise RuntimeError("Thermal depinning violated native exact-K invariant")
    return new_mask_native, int(swapped_floats)


def thermal_depin_adapters(
    model: nn.Module,
    target_names: Iterable[str],
    batches: Iterable[Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    prior_fisher_dict: dict[str, np.ndarray] | None = None,
    ordering_cache: OrderedAxisCache | None = None,
    depin_fraction: float = DEFAULT_DEPIN_FRACTION,
    obstacle_exponent: float = DEFAULT_OBSTACLE_EXPONENT,
    num_batches: int = 2,
    seed: int = 0,
    permeability_override_dict: dict[str, np.ndarray] | None = None,
    vein_masks_dict: dict[str, np.ndarray] | None = None,
) -> dict[str, int]:
    """Perform one exact-K backbone-locked thermal depinning regrowth step across sparse adapters."""
    target_list = list(target_names)
    named_modules = dict(model.named_modules())
    sparse_mods: dict[str, SparseMaskLinear | HybridLoRASparseLinear] = {}
    for name in target_list:
        mod = named_modules.get(name)
        if isinstance(mod, (SparseMaskLinear, HybridLoRASparseLinear)):
            sparse_mods[name] = mod
    if not sparse_mods:
        return {"layers_depinned": 0, "total_swapped_floats": 0}

    saved_req_grad: dict[nn.Parameter, bool] = {}
    for p in model.parameters():
        saved_req_grad[p] = p.requires_grad
        p.requires_grad_(False)

    grad_sq_acc: dict[str, np.ndarray] = {}
    for name, smod in sparse_mods.items():
        smod.base.weight.requires_grad_(True)
        grad_sq_acc[name] = np.zeros((smod.d_out, smod.d_in), dtype=np.float64)

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    count = 0
    try:
        for batch in batches:
            if count >= num_batches:
                break
            model.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            loss.backward()
            for name, smod in sparse_mods.items():
                if smod.base.weight.grad is not None:
                    g = smod.base.weight.grad.detach().float().cpu().numpy().astype(np.float64)
                    grad_sq_acc[name] += g * g
            count += 1
    finally:
        for smod in sparse_mods.values():
            smod.base.weight.grad = None
        model.zero_grad(set_to_none=True)
        for p, flag in saved_req_grad.items():
            p.requires_grad_(flag)
        model.train(was_training)

    if count == 0:
        raise ValueError("thermal_depin_adapters received 0 batches")

    cache = ordering_cache if ordering_cache is not None else OrderedAxisCache()
    total_swapped = 0
    layers_depinned = 0

    with torch.no_grad():
        for idx, (name, smod) in enumerate(sparse_mods.items()):
            g_sq = grad_sq_acc[name] / float(count)
            layer_seed = int(seed) * 2027 + idx * 53
            if permeability_override_dict is not None and name in permeability_override_dict:
                drive = np.asarray(permeability_override_dict[name], dtype=np.float64).copy()
            elif prior_fisher_dict is not None and name in prior_fisher_dict:
                drive = compute_contrastive_landscape(
                    g_sq,
                    np.asarray(prior_fisher_dict[name], dtype=np.float64),
                    obstacle_exponent=obstacle_exponent,
                    seed=layer_seed,
                )
            else:
                drive = rank_normalize_landscape(g_sq, seed=layer_seed)

            if vein_masks_dict is not None and name in vein_masks_dict:
                vm = np.asarray(vein_masks_dict[name], dtype=bool)
                if vm.shape == drive.shape:
                    drive = np.where(vm, 0.0, drive)

            w_np = smod.base.weight.detach().float().cpu().numpy()
            pi_r, pi_c = cache.get(name, w_np)
            old_idx = smod.flat_indices.detach().cpu().numpy().copy()
            mask_now = np.zeros((smod.d_out, smod.d_in), dtype=bool)
            mask_now.ravel()[old_idx] = True
            mag_now = np.zeros((smod.d_out, smod.d_in), dtype=np.float64)
            mag_now.ravel()[old_idx] = (
                smod.delta_values.detach().abs().float().cpu().numpy().astype(np.float64)
            )
            gran = str(smod.mask_info.get("granularity", "element"))

            new_mask, swapped = _depin_single_mask_2d(
                mask_native=mask_now,
                mag_native=mag_now,
                drive_native=drive,
                pi_r=pi_r,
                pi_c=pi_c,
                granularity=gran,
                depin_fraction=depin_fraction,
                seed=layer_seed,
            )
            if swapped <= 0:
                continue

            new_idx = np.flatnonzero(new_mask)
            if new_idx.size != old_idx.size:
                raise RuntimeError("Flat index count changed during thermal depinning")

            drop_slots = np.flatnonzero(~np.isin(old_idx, new_idx))
            added_flat = np.setdiff1d(new_idx, old_idx, assume_unique=True)
            if drop_slots.size != added_flat.size:
                raise RuntimeError("Mismatch between dropped and grown index counts")
            if drop_slots.size == 0:
                continue

            old_idx[drop_slots] = added_flat
            if np.unique(old_idx).size != old_idx.size:
                raise RuntimeError("Duplicate coordinates introduced during thermal depinning")

            smod.flat_indices.copy_(
                torch.from_numpy(old_idx).to(device=smod.flat_indices.device, dtype=torch.int64)
            )
            slots_t = torch.from_numpy(drop_slots).to(
                device=smod.delta_values.device, dtype=torch.long
            )
            smod.delta_values.data.index_fill_(0, slots_t, 0.0)
            smod.delta_values.grad = None

            if optimizer is not None and smod.delta_values in optimizer.state:
                opt_state = optimizer.state[smod.delta_values]
                exp_avg = opt_state.get("exp_avg")
                if isinstance(exp_avg, torch.Tensor) and exp_avg.shape == smod.delta_values.shape:
                    exp_avg.index_fill_(0, slots_t.to(device=exp_avg.device), 0.0)
                for skey in ("exp_avg_sq", "max_exp_avg_sq"):
                    st_val = opt_state.get(skey)
                    if isinstance(st_val, torch.Tensor) and st_val.shape == smod.delta_values.shape:
                        st_slots = slots_t.to(device=st_val.device)
                        surv_mask = torch.ones(
                            st_val.numel(), dtype=torch.bool, device=st_val.device
                        )
                        surv_mask[st_slots] = False
                        fill_val = (
                            float(st_val[surv_mask].mean().item()) if bool(surv_mask.any()) else 0.0
                        )
                        st_val.index_fill_(0, st_slots, fill_val)

            smod.mask_info["depinned_swapped_floats"] = int(swapped)
            total_swapped += int(swapped)
            layers_depinned += 1

    return {"layers_depinned": layers_depinned, "total_swapped_floats": total_swapped}
