"""Zero-knob HuggingFace configuration for Fractal-PEFT adapters.

Grounded in the inertial invasion-percolation physics of Öncü Kayalar and
Ayşe Erzan, "Dynamics of pinned interfaces with inertia," Physical Review E
60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

CONFIG_NAME = "fractal_adapter_config.json"

SUPPORTED_HF_METHODS: tuple[str, ...] = (
    "lora",
    "rosa_hybrid",
    "hybrid_lora_cfisher",
    "depin_cfisher_ip",
    "contrastive_fisher_ip",
    "contrastive_fisher_topk",
    "fisher_ip",
    "fisher_topk",
    "repulsive_fractal_ip",
    "depin_fractal_ip",
    "fractal_ip",
    "fractal_ip_permuted",
    "random_sparse",
)

SUPPORTED_GRANULARITIES: tuple[str, ...] = ("block16", "block8", "element")


@dataclass
class FractalPeftConfig:
    """Opinionated zero-knob configuration for HuggingFace Fractal-PEFT models."""

    r: int = 8
    method: str = "hybrid_lora_cfisher"
    granularity: str = "block16"
    lora_rank: int = 1
    alpha: float | None = None
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    exclude_modules: tuple[str, ...] = ("lm_head",)
    inertia_force: float = 4.2
    degree_repulsion: float = 1.8
    obstacle_exponent: float = 2.0
    depin_fraction: float = 0.15
    auto_prior_shield: bool = True
    quantize_4bit: bool = False
    nf4_blocksize: int = 64
    calib_batches: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        self.r = int(self.r)
        self.method = str(self.method)
        self.granularity = str(self.granularity)
        self.lora_rank = int(self.lora_rank)
        self.alpha = float(self.alpha) if self.alpha is not None else None
        self.target_modules = tuple(str(m) for m in self.target_modules)
        self.exclude_modules = tuple(str(m) for m in self.exclude_modules)
        self.inertia_force = float(self.inertia_force)
        self.degree_repulsion = float(self.degree_repulsion)
        self.obstacle_exponent = float(self.obstacle_exponent)
        self.depin_fraction = float(self.depin_fraction)
        self.auto_prior_shield = bool(self.auto_prior_shield)
        self.quantize_4bit = bool(self.quantize_4bit)
        self.nf4_blocksize = int(self.nf4_blocksize)
        self.calib_batches = int(self.calib_batches)
        self.seed = int(self.seed)

        if self.r < 1:
            raise ValueError(f"r must be >= 1, got {self.r}")
        if self.method not in SUPPORTED_HF_METHODS:
            raise ValueError(
                f"Unsupported method {self.method!r}; expected one of {SUPPORTED_HF_METHODS}"
            )
        if self.granularity not in SUPPORTED_GRANULARITIES:
            raise ValueError(
                f"Unsupported granularity {self.granularity!r}; expected one of {SUPPORTED_GRANULARITIES}"
            )
        if self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
        if self.method in ("hybrid_lora_cfisher", "rosa_hybrid") and self.lora_rank >= self.r:
            raise ValueError(
                f"lora_rank ({self.lora_rank}) must be strictly less than r ({self.r}) "
                f"for hybrid method {self.method!r}"
            )
        if not self.target_modules:
            raise ValueError("target_modules cannot be empty")
        if self.nf4_blocksize < 16:
            raise ValueError(f"nf4_blocksize must be >= 16, got {self.nf4_blocksize}")
        if self.calib_batches < 1:
            raise ValueError(f"calib_batches must be >= 1, got {self.calib_batches}")
        if not (0.0 <= self.depin_fraction < 1.0):
            raise ValueError(f"depin_fraction must be in [0.0, 1.0), got {self.depin_fraction}")
        if self.quantize_4bit and self.granularity not in ("block16", "block8"):
            raise ValueError("quantize_4bit=True requires granularity in ('block16', 'block8')")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["target_modules"] = list(self.target_modules)
        raw["exclude_modules"] = list(self.exclude_modules)
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FractalPeftConfig:
        """Construct a ``FractalPeftConfig`` from a dictionary."""
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)

    def save_pretrained(self, save_dir: str | Path) -> Path:
        """Write ``fractal_adapter_config.json`` inside ``save_dir``."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = out_dir / CONFIG_NAME
        cfg_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return cfg_path

    @classmethod
    def from_pretrained(cls, save_dir: str | Path) -> FractalPeftConfig:
        """Load ``FractalPeftConfig`` from ``save_dir/fractal_adapter_config.json``."""
        p = Path(save_dir)
        cfg_path = p if (p.is_file() and p.suffix == ".json") else (p / CONFIG_NAME)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Fractal-PEFT config not found at {cfg_path}")
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {cfg_path}, got {type(payload)}")
        return cls.from_dict(payload)
