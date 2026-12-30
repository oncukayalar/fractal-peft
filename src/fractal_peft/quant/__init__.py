"""QFractal 4-bit NormalFloat quantization and streamed 16x16 tile-Fisher package."""

from fractal_peft.quant.qfractal import (
    NF4_CODEBOOK,
    NF4QuantizedLinear,
    build_bsr16_tile_mask,
    compute_streamed_tile_fisher,
    extract_layer_tile_summary,
    fast_nf4_eval_cache,
    quantize_model_nf4,
)

__all__ = [
    "NF4QuantizedLinear",
    "NF4_CODEBOOK",
    "build_bsr16_tile_mask",
    "compute_streamed_tile_fisher",
    "extract_layer_tile_summary",
    "fast_nf4_eval_cache",
    "quantize_model_nf4",
]
