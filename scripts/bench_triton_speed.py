#!/usr/bin/env python3
"""Wall-clock speed (ms/iter) and peak adapter VRAM profiler on Qwen2.5-7B shapes.

Compares forward+backward latency and transient autograd VRAM across:
  1. LoRALinear (PyTorch dense low-rank baseline)
  2. SparseMaskLinear (Phase-2 scatter-dense baseline)
  3. BSRSparseLinear (Phase-3 fused Triton 3.9 BSR-16 Tensor-Core kernel)
  4. HybridBSRLoRALinear (Phase-3 decoupled LoRA + Triton BSR-16 hybrid)

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fractal_peft.adapters import (
    LoRALinear,
    SparseMaskLinear,
    assert_exact_budget_parity,
    compute_target_k,
    trainable_float_count,
)
from fractal_peft.kernels import BSRSparseLinear, HybridBSRLoRALinear

QWEN_7B_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("attn_q_o (3584x3584)", 3584, 3584),
    ("mlp_gate_up (18944x3584)", 18944, 3584),
)


def _make_tile_mask(d_out: int, d_in: int, target_k: int, seed: int) -> np.ndarray:
    if target_k % 256 != 0:
        raise ValueError(f"target_k={target_k} must be divisible by 256 for block16")
    h_b, w_b = d_out // 16, d_in // 16
    k_tiles = target_k // 256
    rng = np.random.default_rng(seed)
    flat = np.zeros(h_b * w_b, dtype=bool)
    flat[rng.choice(h_b * w_b, size=k_tiles, replace=False)] = True
    return flat.reshape(h_b, w_b)


def _build_adapter(
    method: str,
    base: nn.Linear,
    rank: int,
    seed: int,
) -> nn.Module:
    d_out, d_in = int(base.out_features), int(base.in_features)
    target_k = compute_target_k(d_out, d_in, rank=rank, granularity="block16")

    if method == "LoRALinear":
        eff_r = target_k // (d_out + d_in)
        adapter: nn.Module = LoRALinear(base, rank=eff_r)
        with torch.no_grad():
            adapter.lora_B.normal_(0.0, 0.02)
        return adapter

    if method == "SparseMaskLinear":
        tmask = _make_tile_mask(d_out, d_in, target_k=target_k, seed=seed)
        mask_2d = np.kron(tmask, np.ones((16, 16), dtype=bool))
        adapter = SparseMaskLinear(base, flat_indices=np.flatnonzero(mask_2d))
        with torch.no_grad():
            adapter.delta_values.normal_(0.0, 0.02)
        return adapter

    if method == "BSRSparseLinear":
        tmask = _make_tile_mask(d_out, d_in, target_k=target_k, seed=seed)
        adapter = BSRSparseLinear(base, tile_mask=tmask)
        with torch.no_grad():
            adapter.tile_values.normal_(0.0, 0.02)
        return adapter

    if method == "HybridBSRLoRALinear":
        unit_k = d_out + d_in
        lora_r = 1 if (target_k - unit_k) % 256 == 0 else 2
        sparse_k = target_k - lora_r * unit_k
        tmask = _make_tile_mask(d_out, d_in, target_k=sparse_k, seed=seed)
        adapter = HybridBSRLoRALinear(base, lora_rank=lora_r, tile_mask=tmask)
        with torch.no_grad():
            adapter.lora_B.normal_(0.0, 0.02)
            adapter.tile_values.normal_(0.0, 0.02)
        return adapter

    raise ValueError(f"Unknown method {method!r}")


def _profile_single_adapter(
    method: str,
    d_out: int,
    d_in: int,
    rank: int,
    m_tokens: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int,
    iters: int,
    seed: int,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    base = nn.Linear(d_in, d_out, bias=False).to(device=device, dtype=dtype)
    adapter = _build_adapter(method, base=base, rank=rank, seed=seed).to(device=device)
    k_params = trainable_float_count(adapter)

    x = torch.randn((m_tokens, d_in), device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn((m_tokens, d_out), device=device, dtype=dtype)

    for _ in range(warmup):
        y = adapter(x)
        y.backward(dy)
        adapter.zero_grad(set_to_none=True)
        x.grad = None
        del y

    if device.type == "cuda":
        torch.cuda.synchronize()
        baseline_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y_mem = adapter(x)
        y_mem.backward(dy)
        torch.cuda.synchronize()
        peak_delta_bytes = max(0, torch.cuda.max_memory_allocated() - baseline_bytes)
        adapter.zero_grad(set_to_none=True)
        x.grad = None
        del y_mem
        torch.cuda.synchronize()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            y = adapter(x)
            y.backward(dy)
            adapter.zero_grad(set_to_none=True)
            x.grad = None
        end_ev.record()
        torch.cuda.synchronize()
        fwd_bwd_ms = float(start_ev.elapsed_time(end_ev)) / float(iters)
    else:
        peak_delta_bytes = 0
        t0 = time.perf_counter()
        for _ in range(iters):
            y = adapter(x)
            y.backward(dy)
            adapter.zero_grad(set_to_none=True)
            x.grad = None
        fwd_bwd_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)

    tokens_per_sec = (float(m_tokens) / (fwd_bwd_ms / 1000.0)) if fwd_bwd_ms > 0 else 0.0

    del y, x, dy, adapter, base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "method": method,
        "d_out": d_out,
        "d_in": d_in,
        "rank": rank,
        "trainable_params": k_params,
        "m_tokens": m_tokens,
        "dtype": str(dtype).replace("torch.", ""),
        "fwd_bwd_ms": round(fwd_bwd_ms, 4),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "peak_adapter_vram_mb": round(peak_delta_bytes / (1024.0 * 1024.0), 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Triton BSR-16 PEFT adapters vs LoRA and scatter-dense SparseMaskLinear."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run <3s smoke benchmark with fewer warmup/timed iterations.",
    )
    parser.add_argument("--rank", type=int, default=8, help="Matched LoRA rank budget r.")
    parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Flattened token batch M = batch * seq_len (default: 512 in --quick, 1024 otherwise).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Activation & frozen-base weight dtype.",
    )
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=None, help="Timed iterations.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON output file path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_wall_start = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    m_tokens = args.tokens if args.tokens is not None else (512 if args.quick else 1024)
    warmup = args.warmup if args.warmup is not None else (2 if args.quick else 10)
    iters = args.iters if args.iters is not None else (5 if args.quick else 30)

    methods = (
        "LoRALinear",
        "SparseMaskLinear",
        "BSRSparseLinear",
        "HybridBSRLoRALinear",
    )

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"=== Stage 3.1 Triton BSR-16 Speed & Peak-VRAM Profiler ===\n"
        f"Device: {gpu_name} | Dtype: {args.dtype} | Rank: r={args.rank} | "
        f"Tokens M={m_tokens} | Warmup={warmup} | Iters={iters}"
    )

    all_records: list[dict[str, Any]] = []
    for label, d_out, d_in in QWEN_7B_SHAPES:
        print(f"\n--- Layer: {label} ---")
        print(
            f"{'Method':<22} {'Params (K)':>12} {'Fwd+Bwd (ms)':>14} "
            f"{'Tok/s':>12} {'Peak VRAM (MB)':>16} {'vs LoRA':>10}"
        )
        shape_rows: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for method in methods:
            rec = _profile_single_adapter(
                method=method,
                d_out=d_out,
                d_in=d_in,
                rank=args.rank,
                m_tokens=m_tokens,
                dtype=dtype,
                device=device,
                warmup=warmup,
                iters=iters,
                seed=42 + d_out,
            )
            rec["layer"] = label
            shape_rows.append(rec)
            counts[method] = int(rec["trainable_params"])

        assert_exact_budget_parity(counts)
        lora_ms = shape_rows[0]["fwd_bwd_ms"]
        for rec in shape_rows:
            ratio = rec["fwd_bwd_ms"] / lora_ms if lora_ms > 0 else 1.0
            rec["time_ratio_vs_lora"] = round(ratio, 3)
            print(
                f"{rec['method']:<22} {rec['trainable_params']:>12,d} "
                f"{rec['fwd_bwd_ms']:>14.3f} {rec['tokens_per_sec']:>12,.0f} "
                f"{rec['peak_adapter_vram_mb']:>16.2f} {ratio:>9.2f}x"
            )
            all_records.append(rec)

    elapsed = time.perf_counter() - t_wall_start
    print(f"\nCompleted in {elapsed:.2f}s (bit-exact budget parity verified).")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": gpu_name,
            "dtype": args.dtype,
            "rank": args.rank,
            "m_tokens": m_tokens,
            "warmup": warmup,
            "iters": iters,
            "wall_seconds": round(elapsed, 3),
            "results": all_records,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
