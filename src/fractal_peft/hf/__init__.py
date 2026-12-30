"""HuggingFace-compatible zero-knob API for Fractal-PEFT."""

from fractal_peft.hf.anchors import (
    UNIVERSAL_PRIOR_ANCHORS,
    build_anchor_batches,
    default_causal_lm_loss,
)
from fractal_peft.hf.config import (
    CONFIG_NAME,
    SUPPORTED_GRANULARITIES,
    SUPPORTED_HF_METHODS,
    FractalPeftConfig,
)
from fractal_peft.hf.model import (
    ADAPTER_WEIGHTS_NAME,
    FractalPeftModel,
    get_fractal_peft_model,
    resolve_target_linear_names,
)

__all__ = [
    "ADAPTER_WEIGHTS_NAME",
    "CONFIG_NAME",
    "FractalPeftConfig",
    "FractalPeftModel",
    "SUPPORTED_GRANULARITIES",
    "SUPPORTED_HF_METHODS",
    "UNIVERSAL_PRIOR_ANCHORS",
    "build_anchor_batches",
    "default_causal_lm_loss",
    "get_fractal_peft_model",
    "resolve_target_linear_names",
]
