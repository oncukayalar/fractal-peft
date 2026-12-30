"""QFractal: Dependency-free 4-bit NormalFloat (NF4) quantization, zero-OOM hook-streamed
16x16 tile-Fisher estimation, and native BSR-16 tile-grid inertial invasion percolation.

Author: Öncü Kayalar
Foundational Physics:
    Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces with inertia,"
    Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_peft.adapters import DEFAULT_DEGREE_REPULSION, DEFAULT_OBSTACLE_EXPONENT
from fractal_peft.fisher import (
    compute_contrastive_landscape,
    rank_normalize_landscape,
)
from fractal_peft.ip_kernels import (
    BC_CLOSED,
    DEFAULT_FIELD_BIAS,
    generate_exact_k_ip_mask,
)
from fractal_peft.metrics import spanning_metrics
from fractal_peft.ordering import (
    OrderedAxisCache,
    apply_ordering,
    random_permutation_pair,
    unapply_ordering,
)

_TILE_FIEDLER_CACHE = OrderedAxisCache()

# Exact 16-level QLoRA NormalFloat4 (NF4) lookup table spanning [-1.0, 1.0] with exact 0.0 at index 7.
NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# Above ~72M elements per layer (covers 7B MLP 18944x3584 = 67.9M in a single Tensor-Core GEMM
# while streaming >75M vocabulary lm_head layers in bounded row chunks).
_SINGLE_GEMM_MAX_ELEMENTS = 75_497_472
_DEFAULT_DEQUANT_CHUNK_ROWS = 2048


def _build_nf4_byte_lut(device: torch.device | str = "cpu") -> torch.Tensor:
    """Build `(256, 2)` float32 lookup table decoding any packed uint8 byte into two NF4 floats."""
    cb = torch.tensor(NF4_CODEBOOK, dtype=torch.float32, device=device)
    idx = torch.arange(256, dtype=torch.long, device=device)
    hi = (idx >> 4) & 0x0F
    lo = idx & 0x0F
    return torch.stack((cb[hi], cb[lo]), dim=-1).contiguous()


def _build_nf4_midpoints(device: torch.device | str = "cpu") -> torch.Tensor:
    """Build `(15,)` Voronoi decision midpoints `(c[k] + c[k+1]) / 2` for nearest-level NF4 quantization."""
    cb = torch.tensor(NF4_CODEBOOK, dtype=torch.float32, device=device)
    return (0.5 * (cb[:-1] + cb[1:])).contiguous()


def _quantize_tensor_nf4(
    weight: torch.Tensor,
    blocksize: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight tensor into packed uint8 NF4 nibbles and float32 per-block absmax scales."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if blocksize < 2 or blocksize % 2 != 0:
        raise ValueError(f"blocksize must be a positive even integer, got {blocksize}")

    device = weight.device
    numel = int(weight.numel())
    num_blocks = (numel + blocksize - 1) // blocksize
    padded_numel = num_blocks * blocksize

    midpoints = _build_nf4_midpoints(device=device)
    flat = weight.detach().reshape(-1)

    packed = torch.empty((num_blocks, blocksize // 2), dtype=torch.uint8, device=device)
    absmax = torch.empty((num_blocks,), dtype=torch.float32, device=device)

    # Quantize in bounded block chunks so peak temporary workspace stays <16 MB even at 70B scale
    chunk_blocks = max(1, (4 * 1024 * 1024) // blocksize)
    for b0 in range(0, num_blocks, chunk_blocks):
        b1 = min(b0 + chunk_blocks, num_blocks)
        m_cur = b1 - b0
        e0 = b0 * blocksize
        e1 = min(b1 * blocksize, numel)

        if e1 - e0 == m_cur * blocksize:
            w_chunk = flat[e0:e1].to(torch.float32).reshape(m_cur, blocksize)
        else:
            buf = torch.zeros((m_cur * blocksize,), dtype=torch.float32, device=device)
            if e1 > e0:
                buf[: e1 - e0] = flat[e0:e1].to(torch.float32)
            w_chunk = buf.reshape(m_cur, blocksize)

        block_max = w_chunk.abs().amax(dim=1)
        absmax[b0:b1] = block_max
        safe_max = torch.where(block_max > 0.0, block_max, torch.ones_like(block_max))
        normed = (w_chunk / safe_max.unsqueeze(1)).clamp(-1.0, 1.0)
        q_idx = torch.bucketize(normed, midpoints).to(torch.uint8)
        packed[b0:b1] = (q_idx[:, 0::2] << 4) | (q_idx[:, 1::2] & 0x0F)

    assert padded_numel >= numel
    return packed, absmax


def _dequantize_element_range(
    packed_weight: torch.Tensor,
    absmax: torch.Tensor,
    byte_lut: torch.Tensor,
    blocksize: int,
    elem_start: int,
    elem_end: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize flat element slice `[elem_start:elem_end]` without materializing the full matrix."""
    if elem_end <= elem_start:
        return torch.empty((0,), device=packed_weight.device, dtype=out_dtype)
    b0 = elem_start // blocksize
    b1 = (elem_end + blocksize - 1) // blocksize
    packed_sub = packed_weight[b0:b1]
    absmax_sub = absmax[b0:b1].to(torch.float32)
    lut_f32 = byte_lut.to(torch.float32)

    vals = F.embedding(packed_sub.to(torch.int32), lut_f32).reshape(b1 - b0, blocksize)
    vals = vals * absmax_sub.unsqueeze(1)
    flat_sub = vals.reshape(-1)
    local_start = elem_start - b0 * blocksize
    local_end = elem_end - b0 * blocksize
    return flat_sub[local_start:local_end].to(dtype=out_dtype)


def _nf4_linear_forward_impl(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    absmax: torch.Tensor,
    bias: torch.Tensor | None,
    byte_lut: torch.Tensor,
    out_features: int,
    in_features: int,
    blocksize: int,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Execute `F.linear` in `compute_dtype` against on-the-fly dequantized NF4 weights."""
    orig_dtype = x.dtype
    x_comp = x.to(dtype=compute_dtype)
    total_elems = out_features * in_features

    if total_elems <= _SINGLE_GEMM_MAX_ELEMENTS:
        w_comp = _dequantize_element_range(
            packed_weight,
            absmax,
            byte_lut,
            blocksize,
            0,
            total_elems,
            compute_dtype,
        ).reshape(out_features, in_features)
        b_comp = bias.to(dtype=compute_dtype) if bias is not None else None
        out = F.linear(x_comp, w_comp, b_comp)
        return out.to(dtype=orig_dtype)

    lead_shape = x_comp.shape[:-1]
    x_2d = x_comp.reshape(-1, in_features)
    y_2d = torch.empty((x_2d.shape[0], out_features), device=x.device, dtype=compute_dtype)
    for r0 in range(0, out_features, _DEFAULT_DEQUANT_CHUNK_ROWS):
        r1 = min(r0 + _DEFAULT_DEQUANT_CHUNK_ROWS, out_features)
        w_chunk = _dequantize_element_range(
            packed_weight,
            absmax,
            byte_lut,
            blocksize,
            r0 * in_features,
            r1 * in_features,
            compute_dtype,
        ).reshape(r1 - r0, in_features)
        b_chunk = bias[r0:r1].to(dtype=compute_dtype) if bias is not None else None
        y_2d[:, r0:r1] = F.linear(x_2d, w_chunk, b_chunk)
    return y_2d.reshape(*lead_shape, out_features).to(dtype=orig_dtype)


class _NF4LinearFn(torch.autograd.Function):
    """Memory-free autograd wrapper for frozen NF4 linear layers.

    Avoids PyTorch `MmBackward0` saving dequantized `(d_out, d_in)` bf16 weights
    across all layers during forward, keeping multi-layer 7B+ peak VRAM minimal.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        absmax: torch.Tensor,
        bias: torch.Tensor | None,
        byte_lut: torch.Tensor,
        out_features: int,
        in_features: int,
        blocksize: int,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(packed_weight, absmax, byte_lut)
        ctx.out_features = out_features
        ctx.in_features = in_features
        ctx.blocksize = blocksize
        ctx.compute_dtype = compute_dtype
        ctx.input_dtype = x.dtype
        return _nf4_linear_forward_impl(
            x=x,
            packed_weight=packed_weight,
            absmax=absmax,
            bias=bias,
            byte_lut=byte_lut,
            out_features=out_features,
            in_features=in_features,
            blocksize=blocksize,
            compute_dtype=compute_dtype,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if not ctx.needs_input_grad[0]:
            return (None, None, None, None, None, None, None, None, None)

        packed_weight, absmax, byte_lut = ctx.saved_tensors
        out_features: int = ctx.out_features
        in_features: int = ctx.in_features
        blocksize: int = ctx.blocksize
        compute_dtype: torch.dtype = ctx.compute_dtype
        input_dtype: torch.dtype = ctx.input_dtype

        dy_comp = grad_output.to(dtype=compute_dtype)
        total_elems = out_features * in_features
        if total_elems <= _SINGLE_GEMM_MAX_ELEMENTS:
            w_comp = _dequantize_element_range(
                packed_weight,
                absmax,
                byte_lut,
                blocksize,
                0,
                total_elems,
                compute_dtype,
            ).reshape(out_features, in_features)
            grad_x = torch.matmul(dy_comp, w_comp).to(dtype=input_dtype)
            return (grad_x, None, None, None, None, None, None, None, None)

        lead_shape = dy_comp.shape[:-1]
        dy_2d = dy_comp.reshape(-1, out_features)
        dx_2d = torch.zeros(
            (dy_2d.shape[0], in_features), device=dy_comp.device, dtype=torch.float32
        )
        for r0 in range(0, out_features, _DEFAULT_DEQUANT_CHUNK_ROWS):
            r1 = min(r0 + _DEFAULT_DEQUANT_CHUNK_ROWS, out_features)
            w_chunk = _dequantize_element_range(
                packed_weight,
                absmax,
                byte_lut,
                blocksize,
                r0 * in_features,
                r1 * in_features,
                compute_dtype,
            ).reshape(r1 - r0, in_features)
            dx_2d.addmm_(dy_2d[:, r0:r1].to(torch.float32), w_chunk.to(torch.float32))
        grad_x = (
            dx_2d.to(dtype=compute_dtype).reshape(*lead_shape, in_features).to(dtype=input_dtype)
        )
        return (grad_x, None, None, None, None, None, None, None, None)


class NF4QuantizedLinear(nn.Module):
    """Dependency-free groupwise 4-bit NormalFloat (`NF4`) frozen linear layer."""

    packed_weight: torch.Tensor
    absmax: torch.Tensor
    _byte_lut: torch.Tensor
    bias: nn.Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_weight: torch.Tensor,
        absmax: torch.Tensor,
        bias: torch.Tensor | None = None,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"in_features and out_features must be >= 1, got ({in_features}, {out_features})"
            )
        if blocksize < 2 or blocksize % 2 != 0:
            raise ValueError(f"blocksize must be a positive even integer, got {blocksize}")

        expected_blocks = (in_features * out_features + blocksize - 1) // blocksize
        if packed_weight.dtype != torch.uint8 or tuple(packed_weight.shape) != (
            expected_blocks,
            blocksize // 2,
        ):
            raise ValueError(
                f"packed_weight must have shape {(expected_blocks, blocksize // 2)} and dtype uint8, "
                f"got {tuple(packed_weight.shape)} ({packed_weight.dtype})"
            )
        if tuple(absmax.shape) != (expected_blocks,):
            raise ValueError(
                f"absmax must have shape {(expected_blocks,)}, got {tuple(absmax.shape)}"
            )

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.blocksize = int(blocksize)
        self.compute_dtype = compute_dtype

        self.register_buffer("packed_weight", packed_weight.contiguous())
        self.register_buffer("absmax", absmax.contiguous())
        self.register_buffer(
            "_byte_lut",
            _build_nf4_byte_lut(device=packed_weight.device),
            persistent=False,
        )

        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"bias must have shape {(self.out_features,)}, got {tuple(bias.shape)}"
                )
            self.bias = nn.Parameter(
                bias.detach().to(device=packed_weight.device).clone(),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)
        self._eval_weight_cache: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.packed_weight.device

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> NF4QuantizedLinear:
        absmax_f32 = self.absmax.detach().clone()
        super()._apply(fn, recurse=recurse)
        self.absmax = absmax_f32.to(device=self.packed_weight.device, dtype=torch.float32)
        if (
            self._byte_lut.dtype != torch.float32
            or self._byte_lut.device != self.packed_weight.device
        ):
            self._byte_lut = _build_nf4_byte_lut(device=self.packed_weight.device)
        self._eval_weight_cache = None
        return self

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> NF4QuantizedLinear:
        """Quantize a dense `(out_features, in_features)` weight tensor into 4-bit NF4."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        packed, absmax = _quantize_tensor_nf4(weight, blocksize=blocksize)
        return cls(
            in_features=in_features,
            out_features=out_features,
            packed_weight=packed,
            absmax=absmax,
            bias=bias,
            blocksize=blocksize,
            compute_dtype=compute_dtype,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> NF4QuantizedLinear:
        """Quantize an existing `nn.Linear` module into a frozen `NF4QuantizedLinear`."""
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear)}")
        return cls.from_weight(
            weight=linear.weight.detach(),
            bias=linear.bias.detach() if linear.bias is not None else None,
            blocksize=blocksize,
            compute_dtype=compute_dtype,
        )

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Dequantize packed NF4 buffer into a `(out_features, in_features)` tensor."""
        out_dt = self.compute_dtype if dtype is None else dtype
        total = self.out_features * self.in_features
        flat = _dequantize_element_range(
            self.packed_weight,
            self.absmax,
            self._byte_lut,
            self.blocksize,
            0,
            total,
            out_dt,
        )
        return flat.reshape(self.out_features, self.in_features)

    def to_linear(self, dtype: torch.dtype = torch.bfloat16) -> nn.Linear:
        """Materialize an equivalent dense `nn.Linear` module on the same device."""
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.packed_weight.device,
            dtype=dtype,
        )
        with torch.no_grad():
            lin.weight.copy_(self.dequantize_weight(dtype=dtype))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.to(dtype=dtype))
        return lin

    def tile_rms_summary(self, block_size: int = 16) -> np.ndarray:
        """Compute `(out_features // block_size, in_features // block_size)` float64 signed-RMS summary.

        Streams row-blocks in bounded chunks so the full dequantized matrix is never kept alive.
        """
        if self.out_features % block_size != 0 or self.in_features % block_size != 0:
            raise ValueError(
                f"Shape {(self.out_features, self.in_features)} is not divisible by block_size={block_size}"
            )
        h_b = self.out_features // block_size
        w_b = self.in_features // block_size
        out_summary = np.empty((h_b, w_b), dtype=np.float64)

        chunk_rb = max(1, _DEFAULT_DEQUANT_CHUNK_ROWS // block_size)
        with torch.no_grad():
            for rb0 in range(0, h_b, chunk_rb):
                rb1 = min(rb0 + chunk_rb, h_b)
                cur_rb = rb1 - rb0
                r0 = rb0 * block_size
                r1 = rb1 * block_size
                w_chunk = _dequantize_element_range(
                    self.packed_weight,
                    self.absmax,
                    self._byte_lut,
                    self.blocksize,
                    r0 * self.in_features,
                    r1 * self.in_features,
                    torch.float32,
                ).reshape(cur_rb, block_size, w_b, block_size)
                tile_mean = w_chunk.mean(dim=(1, 3))
                tile_rms = w_chunk.square().mean(dim=(1, 3)).sqrt()
                signed_rms = torch.sign(tile_mean) * tile_rms
                out_summary[rb0:rb1] = signed_rms.double().cpu().numpy()
        return out_summary

    def storage_bytes(self, include_bias: bool = True) -> int:
        """Return total quantized weight/scale (+ optional bias) storage in bytes."""
        total = int(self.packed_weight.numel() * self.packed_weight.element_size())
        total += int(self.absmax.numel() * self.absmax.element_size())
        if include_bias and self.bias is not None:
            total += int(self.bias.numel() * self.bias.element_size())
        return total

    def bytes_per_param(self, include_bias: bool = True) -> float:
        """Return effective storage bytes per original dense weight parameter."""
        return float(self.storage_bytes(include_bias=include_bias)) / float(
            self.out_features * self.in_features
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.requires_grad and torch.is_grad_enabled():
            return _NF4LinearFn.apply(
                x,
                self.packed_weight,
                self.absmax,
                self.bias,
                self._byte_lut,
                self.out_features,
                self.in_features,
                self.blocksize,
                self.compute_dtype,
            )
        if self._eval_weight_cache is not None and not torch.is_grad_enabled():
            x_comp = x.to(dtype=self.compute_dtype)
            b_comp = self.bias.to(dtype=self.compute_dtype) if self.bias is not None else None
            return F.linear(x_comp, self._eval_weight_cache, b_comp).to(dtype=x.dtype)
        return _nf4_linear_forward_impl(
            x=x,
            packed_weight=self.packed_weight,
            absmax=self.absmax,
            bias=self.bias,
            byte_lut=self._byte_lut,
            out_features=self.out_features,
            in_features=self.in_features,
            blocksize=self.blocksize,
            compute_dtype=self.compute_dtype,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, blocksize={self.blocksize}, "
            f"compute_dtype={self.compute_dtype}"
        )


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def quantize_model_nf4(
    model: nn.Module,
    target_names: Iterable[str],
    blocksize: int = 64,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> list[str]:
    """Replace matching `nn.Linear` submodules in-place with `NF4QuantizedLinear` one by one.

    Supports both exact dotted module names (e.g. `"layers.0.self_attn.q_proj"`) and
    leaf/suffix patterns (e.g. `"q_proj"`), freeing dense weights immediately per layer.
    """
    targets = list(dict.fromkeys(target_names))
    if not targets:
        return []

    all_module_names = {name for name, _ in model.named_modules() if name}
    exact_targets = {t for t in targets if t in all_module_names}
    suffix_targets = tuple(f".{t}" for t in targets if t not in all_module_names)
    leaf_targets = {t for t in targets if t not in all_module_names}

    matched_names: list[str] = []
    for name, mod in model.named_modules():
        if not name or not isinstance(mod, nn.Linear):
            continue
        if (
            name in exact_targets
            or name in leaf_targets
            or (suffix_targets and name.endswith(suffix_targets))
        ):
            matched_names.append(name)

    quantized: list[str] = []
    for name in matched_names:
        lin_mod = model.get_submodule(name)
        if not isinstance(lin_mod, nn.Linear):
            continue
        q_mod = NF4QuantizedLinear.from_linear(
            lin_mod,
            blocksize=blocksize,
            compute_dtype=compute_dtype,
        )
        _set_submodule(model, name, q_mod)
        del lin_mod
        quantized.append(name)

    return quantized


def extract_layer_tile_summary(module: nn.Module, block_size: int = 16) -> np.ndarray:
    """Compute `(H_b, W_b)` float64 signed-RMS tile summary `sign(mean) * sqrt(mean(w^2))`.

    Works identically on `NF4QuantizedLinear`, `nn.Linear`, and adapter-wrapped base layers
    in bounded row-block chunks without materializing full dequantized matrices.
    """
    if isinstance(module, NF4QuantizedLinear):
        return module.tile_rms_summary(block_size=block_size)

    if isinstance(module, nn.Linear):
        w = module.weight.detach()
        d_out, d_in = int(w.shape[0]), int(w.shape[1])
        if d_out % block_size != 0 or d_in % block_size != 0:
            raise ValueError(f"Shape {(d_out, d_in)} is not divisible by block_size={block_size}")
        h_b = d_out // block_size
        w_b = d_in // block_size
        out_summary = np.empty((h_b, w_b), dtype=np.float64)
        chunk_rb = max(1, _DEFAULT_DEQUANT_CHUNK_ROWS // block_size)
        with torch.no_grad():
            for rb0 in range(0, h_b, chunk_rb):
                rb1 = min(rb0 + chunk_rb, h_b)
                cur_rb = rb1 - rb0
                r0 = rb0 * block_size
                r1 = rb1 * block_size
                tiles = w[r0:r1].to(torch.float32).reshape(cur_rb, block_size, w_b, block_size)
                tile_mean = tiles.mean(dim=(1, 3))
                tile_rms = tiles.square().mean(dim=(1, 3)).sqrt()
                signed_rms = torch.sign(tile_mean) * tile_rms
                out_summary[rb0:rb1] = signed_rms.double().cpu().numpy()
        return out_summary

    base = getattr(module, "base", None)
    if isinstance(base, nn.Module) and base is not module:
        return extract_layer_tile_summary(base, block_size=block_size)

    raise TypeError(
        f"extract_layer_tile_summary expects nn.Linear or NF4QuantizedLinear, got {type(module)}"
    )


def _infer_linear_dims(module: nn.Module, name: str) -> tuple[int, int]:
    if hasattr(module, "out_features") and hasattr(module, "in_features"):
        return int(module.out_features), int(module.in_features)
    if hasattr(module, "d_out") and hasattr(module, "d_in"):
        return int(module.d_out), int(module.d_in)
    raise TypeError(
        f"Target module {name!r} ({type(module)}) does not expose (out_features, in_features)"
    )


def compute_streamed_tile_fisher(
    model: nn.Module,
    target_names: Sequence[str],
    batches: Iterable[Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    device: torch.device | str | None = None,
    num_batches: int = 2,
    block_size: int = 16,
) -> dict[str, np.ndarray]:
    """Zero-OOM hook-streamed `block_size x block_size` tile-pooled empirical Fisher estimator.

    Works when 100% of model parameters are frozen (including 4-bit `NF4QuantizedLinear`
    models where `.requires_grad_(True)` on packed `uint8` weights is impossible).
    Allocates zero dense `(d_out, d_in)` `.grad` buffers by streaming row-block chunks
    directly inside tensor backward hooks and immediately releasing captured activations.
    """
    _ = device  # Layer activations natively reside on each submodule's execution device.
    target_list = list(dict.fromkeys(target_names))
    if not target_list:
        return {}
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    named_modules = dict(model.named_modules())
    missing = [name for name in target_list if name not in named_modules]
    if missing:
        raise KeyError(f"Target layers not found in model: {missing[:5]}")

    dims_by_name: dict[str, tuple[int, int]] = {}
    accum: dict[str, np.ndarray] = {}
    for name in target_list:
        mod = named_modules[name]
        d_out, d_in = _infer_linear_dims(mod, name)
        if d_out % block_size != 0 or d_in % block_size != 0:
            raise ValueError(
                f"Target module {name!r} shape {(d_out, d_in)} is not divisible by block_size={block_size}"
            )
        dims_by_name[name] = (d_out, d_in)
        accum[name] = np.zeros((d_out // block_size, d_in // block_size), dtype=np.float64)

    was_training = model.training
    saved_req_grad: dict[nn.Parameter, bool] = {}
    for p in model.parameters():
        saved_req_grad[p] = p.requires_grad
        p.requires_grad_(False)

    had_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if had_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    model.eval()
    model.zero_grad(set_to_none=True)

    handles: list[torch.utils.hooks.RemovableHandle] = []
    live_cells: list[list[torch.Tensor | None]] = []
    fwd_counts: dict[str, int] = {n: 0 for n in target_list}
    multi_call_grads: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    bwd_fired = [0]
    chunk_rb = 32  # 32 * 16 = 512 output rows per chunk (<8 MB transient buffer at d_in=4096)

    def _emb_post_hook(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
        if (
            isinstance(output, torch.Tensor)
            and output.is_floating_point()
            and not output.requires_grad
        ):
            return output.detach().requires_grad_(True)
        return output

    def _register_module_hooks(layer_name: str, mod: nn.Module) -> None:
        d_out, d_in = dims_by_name[layer_name]
        h_b = d_out // block_size
        w_b = d_in // block_size

        def _pre_hook(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if not args or not isinstance(args[0], torch.Tensor):
                return None
            x = args[0]
            if not x.requires_grad:
                x_req = x.detach().requires_grad_(True)
                return (x_req, *args[1:])
            return None

        def _fwd_hook(_m: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            out_tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(out_tensor, torch.Tensor) or not out_tensor.requires_grad:
                return

            fwd_counts[layer_name] += 1
            x_saved = args[0].detach().cpu() if args[0].is_cuda else args[0].detach()
            cell: list[torch.Tensor | None] = [x_saved]
            live_cells.append(cell)

            def _bwd_hook(grad_out: torch.Tensor) -> None:
                x_det = cell[0]
                cell[0] = None
                if x_det is None:
                    return
                bwd_fired[0] += 1
                if fwd_counts[layer_name] > 1:
                    dy_saved = grad_out.detach().cpu() if grad_out.is_cuda else grad_out.detach()
                    multi_call_grads.setdefault(layer_name, []).append((dy_saved, x_det))
                    return
                with torch.no_grad():
                    dy_2d = grad_out.detach().reshape(-1, d_out).to(dtype=torch.float32)
                    x_2d = x_det.reshape(-1, d_in).to(device=dy_2d.device, dtype=torch.float32)
                    del x_det
                    target_acc = accum[layer_name]
                    for rb0 in range(0, h_b, chunk_rb):
                        rb1 = min(rb0 + chunk_rb, h_b)
                        cur_rb = rb1 - rb0
                        r0 = rb0 * block_size
                        r1 = rb1 * block_size
                        g_chunk = dy_2d[:, r0:r1].T @ x_2d
                        tile_sq = (
                            g_chunk.reshape(cur_rb, block_size, w_b, block_size)
                            .square()
                            .mean(dim=(1, 3))
                        )
                        target_acc[rb0:rb1] += tile_sq.double().cpu().numpy()

            out_tensor.register_hook(_bwd_hook)

        handles.append(mod.register_forward_pre_hook(_pre_hook))
        handles.append(mod.register_forward_hook(_fwd_hook))

    count = 0
    try:
        for mod in named_modules.values():
            if isinstance(mod, nn.Embedding):
                handles.append(mod.register_forward_hook(_emb_post_hook))
        for name in target_list:
            _register_module_hooks(name, named_modules[name])

        if num_batches > 0:
            with torch.enable_grad():
                for batch in batches:
                    if count >= num_batches:
                        break
                    for n_k in fwd_counts:
                        fwd_counts[n_k] = 0
                    multi_call_grads.clear()
                    bwd_fired[0] = 0
                    model.zero_grad(set_to_none=True)
                    loss = loss_fn(model, batch)
                    if not loss.requires_grad:
                        raise RuntimeError(
                            "compute_streamed_tile_fisher got loss with requires_grad=False; "
                            "cannot compute empirical Fisher"
                        )
                    loss.backward()
                    if bwd_fired[0] == 0:
                        raise RuntimeError(
                            "compute_streamed_tile_fisher fired 0 backward hooks across batch"
                        )
                    if multi_call_grads:
                        with torch.no_grad():
                            for layer_name, pairs in multi_call_grads.items():
                                d_out, d_in = dims_by_name[layer_name]
                                h_b = d_out // block_size
                                w_b = d_in // block_size
                                target_acc = accum[layer_name]
                                work_dev = pairs[0][0].device
                                dy_list = [
                                    dy.reshape(-1, d_out).to(device=work_dev, dtype=torch.float32)
                                    for dy, _ in pairs
                                ]
                                x_list = [
                                    xx.reshape(-1, d_in).to(device=work_dev, dtype=torch.float32)
                                    for _, xx in pairs
                                ]
                                for rb0 in range(0, h_b, chunk_rb):
                                    rb1 = min(rb0 + chunk_rb, h_b)
                                    cur_rb = rb1 - rb0
                                    r0 = rb0 * block_size
                                    r1 = rb1 * block_size
                                    g_chunk = dy_list[0][:, r0:r1].T @ x_list[0]
                                    for c_idx in range(1, len(dy_list)):
                                        g_chunk = g_chunk + (
                                            dy_list[c_idx][:, r0:r1].T @ x_list[c_idx]
                                        )
                                    tile_sq = (
                                        g_chunk.reshape(cur_rb, block_size, w_b, block_size)
                                        .square()
                                        .mean(dim=(1, 3))
                                    )
                                    target_acc[rb0:rb1] += tile_sq.double().cpu().numpy()
                        multi_call_grads.clear()
                    for cell in live_cells:
                        cell[0] = None
                    live_cells.clear()
                    del loss
                    count += 1
    finally:
        for cell in live_cells:
            cell[0] = None
        live_cells.clear()
        multi_call_grads.clear()
        for h in handles:
            h.remove()
        handles.clear()
        model.zero_grad(set_to_none=True)
        for p, flag in saved_req_grad.items():
            p.requires_grad_(flag)
        if had_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train(was_training)

    if num_batches > 0 and count == 0:
        raise ValueError("compute_streamed_tile_fisher received 0 batches")

    used_batches = float(max(1, count))
    for name in accum:
        accum[name] /= used_batches
    return accum


def _rank_normalize_preserving_zeros(mat: np.ndarray, k_req: int, seed: int) -> np.ndarray:
    """Rank-normalize strictly positive pores onto (0, 1] while holding sealed 0.0 veins at 0.0."""
    open_mask = mat > 0.0
    if np.all(open_mask) or int(np.count_nonzero(open_mask)) < int(k_req):
        return rank_normalize_landscape(mat, seed=seed)
    out = np.zeros_like(mat, dtype=np.float64)
    out[open_mask] = rank_normalize_landscape(mat[open_mask].reshape(1, -1), seed=seed).ravel()
    return out


def build_bsr16_tile_mask(
    w_tile_np: np.ndarray,
    method: str,
    k_tiles: int,
    inertia_force: float = 4.2,
    field_bias: float = DEFAULT_FIELD_BIAS,
    tile_fisher_np: np.ndarray | None = None,
    prior_tile_fisher_np: np.ndarray | None = None,
    permeability_override_np: np.ndarray | None = None,
    degree_repulsion: float | None = None,
    obstacle_exponent: float = DEFAULT_OBSTACLE_EXPONENT,
    seed: int = 0,
    block_size: int = 16,
    axis_ordering_override: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct an exact-`k_tiles` boolean `BxB` tile mask `(H_b, W_b)` directly on the tile grid.

    Avoids materializing dense `(B*H_b, B*W_b)` weight, Fisher, or Fiedler affinity matrices,
    scaling cleanly to 7B-70B linear projections (`actual_k = B^2 * k_tiles`, `B in {8, 16}`).
    """
    if block_size not in (8, 16):
        raise ValueError(f"block_size must be 8 or 16, got {block_size}")
    tile_elems = block_size * block_size
    gran_name = f"block{block_size}"
    w_tile = np.asarray(w_tile_np, dtype=np.float64)
    if w_tile.ndim != 2:
        raise ValueError(f"w_tile_np must be 2D, got shape {w_tile.shape}")
    h_b, w_b = int(w_tile.shape[0]), int(w_tile.shape[1])
    total_tiles = h_b * w_b
    k_req = int(k_tiles)
    if k_req < 1 or k_req > total_tiles:
        raise ValueError(
            f"k_tiles={k_tiles} out of range [1, {total_tiles}] for tile grid {(h_b, w_b)}"
        )

    rng = np.random.default_rng(seed)

    if method == "random_sparse":
        chosen = rng.choice(total_tiles, size=k_req, replace=False)
        flat_mask = np.zeros(total_tiles, dtype=bool)
        flat_mask[chosen] = True
        mask_tile_native = flat_mask.reshape(h_b, w_b)
        span = spanning_metrics(mask_tile_native)
        actual_tiles = int(np.count_nonzero(mask_tile_native))
        return mask_tile_native, {
            "method": method,
            "granularity": gran_name,
            "k_tiles": k_req,
            "actual_k_tiles": actual_tiles,
            "target_k": tile_elems * k_req,
            "actual_k": tile_elems * actual_tiles,
            "df_intrinsic": float("nan"),
            "df_mask": float("nan"),
            "spanned": bool(span["spans_any"]),
            "num_components": int(span["num_components"]),
        }

    if method in ("fisher_topk", "rosa_topk", "contrastive_fisher_topk"):
        if method == "contrastive_fisher_topk":
            if permeability_override_np is not None:
                c_mat = np.asarray(permeability_override_np, dtype=np.float64)
                if c_mat.shape != (h_b, w_b):
                    raise ValueError(
                        f"permeability_override_np shape {c_mat.shape} != {(h_b, w_b)}"
                    )
                scores = _rank_normalize_preserving_zeros(c_mat, k_req=k_req, seed=seed).ravel()
            else:
                if tile_fisher_np is None:
                    raise ValueError(
                        "tile_fisher_np is required for method='contrastive_fisher_topk'"
                    )
                if prior_tile_fisher_np is None:
                    raise ValueError(
                        "prior_tile_fisher_np is required for method='contrastive_fisher_topk'"
                    )
                s_mat = np.asarray(tile_fisher_np, dtype=np.float64)
                p_mat = np.asarray(prior_tile_fisher_np, dtype=np.float64)
                if s_mat.shape != (h_b, w_b):
                    raise ValueError(f"tile_fisher_np shape {s_mat.shape} != {(h_b, w_b)}")
                if p_mat.shape != (h_b, w_b):
                    raise ValueError(f"prior_tile_fisher_np shape {p_mat.shape} != {(h_b, w_b)}")
                scores = compute_contrastive_landscape(
                    s_mat,
                    p_mat,
                    obstacle_exponent=obstacle_exponent,
                    seed=seed,
                ).ravel()
        else:
            src_np = tile_fisher_np if tile_fisher_np is not None else permeability_override_np
            if src_np is None:
                raise ValueError(f"tile_fisher_np is required for method={method!r}")
            s_mat = np.asarray(src_np, dtype=np.float64)
            if s_mat.shape != (h_b, w_b):
                raise ValueError(f"tile_fisher_np shape {s_mat.shape} != {(h_b, w_b)}")
            scores = rank_normalize_landscape(s_mat, seed=seed).ravel()

        top_idx = np.argpartition(scores, -k_req)[-k_req:]
        flat_mask = np.zeros(total_tiles, dtype=bool)
        flat_mask[top_idx] = True
        mask_tile_native = flat_mask.reshape(h_b, w_b)
        span = spanning_metrics(mask_tile_native)
        actual_tiles = int(np.count_nonzero(mask_tile_native))
        return mask_tile_native, {
            "method": method,
            "granularity": gran_name,
            "k_tiles": k_req,
            "actual_k_tiles": actual_tiles,
            "target_k": tile_elems * k_req,
            "actual_k": tile_elems * actual_tiles,
            "df_intrinsic": float("nan"),
            "df_mask": float("nan"),
            "spanned": bool(span["spans_any"]),
            "num_components": int(span["num_components"]),
        }

    ip_methods = (
        "fractal_ip",
        "fractal_ip_permuted",
        "repulsive_fractal_ip",
        "depin_fractal_ip",
        "fisher_ip",
        "contrastive_fisher_ip",
        "depin_cfisher_ip",
    )
    if method in ip_methods:
        if axis_ordering_override is not None:
            pi_rb, pi_cb = axis_ordering_override
        else:
            pi_rb, pi_cb = _TILE_FIEDLER_CACHE.get(f"tile{block_size}", w_tile)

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
            "fractal_ip_permuted",
            "repulsive_fractal_ip",
            "depin_fractal_ip",
        )
        is_contrastive_ip = method in ("contrastive_fisher_ip", "depin_cfisher_ip")

        if is_quenched:
            landscape_ord = rng.random((h_b, w_b), dtype=np.float64)
            if permeability_override_np is not None:
                c_mat = np.asarray(permeability_override_np, dtype=np.float64)
                if c_mat.shape != (h_b, w_b):
                    raise ValueError(
                        f"permeability_override_np shape {c_mat.shape} != {(h_b, w_b)}"
                    )
                c_ord = apply_ordering(c_mat, pi_rb, pi_cb)
                landscape_ord = np.where(c_ord <= 0.0, 0.0, np.maximum(landscape_ord, 1e-12))
        elif is_contrastive_ip:
            if permeability_override_np is not None:
                c_mat = np.asarray(permeability_override_np, dtype=np.float64)
                if c_mat.shape != (h_b, w_b):
                    raise ValueError(
                        f"permeability_override_np shape {c_mat.shape} != {(h_b, w_b)}"
                    )
                c_ord = apply_ordering(c_mat, pi_rb, pi_cb)
                landscape_ord = _rank_normalize_preserving_zeros(c_ord, k_req=k_req, seed=seed)
            else:
                if tile_fisher_np is None:
                    raise ValueError(f"tile_fisher_np is required for method={method!r}")
                if prior_tile_fisher_np is None:
                    raise ValueError(f"prior_tile_fisher_np is required for method={method!r}")
                s_mat = np.asarray(tile_fisher_np, dtype=np.float64)
                p_mat = np.asarray(prior_tile_fisher_np, dtype=np.float64)
                if s_mat.shape != (h_b, w_b):
                    raise ValueError(f"tile_fisher_np shape {s_mat.shape} != {(h_b, w_b)}")
                if p_mat.shape != (h_b, w_b):
                    raise ValueError(f"prior_tile_fisher_np shape {p_mat.shape} != {(h_b, w_b)}")
                s_ord = apply_ordering(s_mat, pi_rb, pi_cb)
                p_ord = apply_ordering(p_mat, pi_rb, pi_cb)
                landscape_ord = compute_contrastive_landscape(
                    s_ord,
                    p_ord,
                    obstacle_exponent=obstacle_exponent,
                    seed=seed,
                )
        else:
            # method == "fisher_ip"
            src_np = tile_fisher_np if tile_fisher_np is not None else permeability_override_np
            if src_np is None:
                raise ValueError(f"tile_fisher_np is required for method={method!r}")
            s_mat = np.asarray(src_np, dtype=np.float64)
            if s_mat.shape != (h_b, w_b):
                raise ValueError(f"tile_fisher_np shape {s_mat.shape} != {(h_b, w_b)}")
            s_ord = apply_ordering(s_mat, pi_rb, pi_cb)
            landscape_ord = rank_normalize_landscape(s_ord, seed=seed)

        mask_tile_ord, ip_info = generate_exact_k_ip_mask(
            landscape_ord,
            target_k=k_req,
            inertia_force=inertia_force,
            field_bias=field_bias,
            bc=BC_CLOSED,
            degree_repulsion=rep_gamma,
        )

        if method == "fractal_ip_permuted":
            rand_rb, rand_cb = random_permutation_pair(h_b, w_b, seed=seed + 1_000_003)
            mask_tile_native = np.ascontiguousarray(mask_tile_ord[np.ix_(rand_rb, rand_cb)])
        else:
            mask_tile_native = np.ascontiguousarray(unapply_ordering(mask_tile_ord, pi_rb, pi_cb))

        actual_tiles = int(np.count_nonzero(mask_tile_native))
        if actual_tiles != k_req:
            raise RuntimeError(f"Tile mask count mismatch: {actual_tiles} != {k_req}")

        return mask_tile_native, {
            "method": method,
            "granularity": gran_name,
            "inertia_force": float(inertia_force),
            "field_bias": float(field_bias),
            "degree_repulsion": rep_gamma,
            "k_tiles": k_req,
            "actual_k_tiles": actual_tiles,
            "target_k": tile_elems * k_req,
            "actual_k": tile_elems * actual_tiles,
            "df_intrinsic": float(ip_info["df_intrinsic"]),
            "df_mask": float(ip_info["df_mask"]),
            "spanned": bool(ip_info["spanned"]),
            "regime": str(ip_info["regime"]),
        }

    raise ValueError(f"Unsupported tile mask method {method!r}")


@contextlib.contextmanager
def fast_nf4_eval_cache(model: nn.Module, min_total_vram_gb: float = 36.0) -> Any:
    """Temporarily cache dequantized NF4 weights during multi-step `@torch.no_grad()` decoding.

    Produces identical outputs to on-the-fly NF4 dequantization while accelerating
    autoregressive KV-cached `.generate()` ~12x on large-VRAM GPUs (e.g., 40-80 GB A100/H100).
    Automatically disabled during training or on <=16-24 GB GPUs when `min_total_vram_gb` > VRAM.
    """
    nf4_mods = [m for m in model.modules() if isinstance(m, NF4QuantizedLinear)]
    enable = bool(nf4_mods)
    if enable and nf4_mods[0].device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(nf4_mods[0].device).total_memory / float(
            1024**3
        )
        enable = total_gb >= float(min_total_vram_gb)
    if not enable:
        yield
        return

    try:
        with torch.no_grad():
            for m in nf4_mods:
                m._eval_weight_cache = m.dequantize_weight(dtype=m.compute_dtype)
        yield
    finally:
        for m in nf4_mods:
            m._eval_weight_cache = None


__all__ = [
    "NF4QuantizedLinear",
    "NF4_CODEBOOK",
    "build_bsr16_tile_mask",
    "compute_streamed_tile_fisher",
    "extract_layer_tile_summary",
    "fast_nf4_eval_cache",
    "quantize_model_nf4",
]
