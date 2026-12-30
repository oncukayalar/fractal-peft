"""Shared contracts and constants for Fractal-PEFT benchmark task suites."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

LR_GRID_PEFT: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2)
LR_GRID_FULL: tuple[float, ...] = (3e-5, 1e-4, 3e-4, 1e-3)
DEFAULT_F_VALUES: tuple[float, ...] = (1.0, 2.2, 4.2, 8.0, 18.0)
FISHER_F_VALUES: tuple[float, ...] = (1.0, 4.2, 8.0, 18.0)


@dataclass
class TaskRunResult:
    """Standardized result record returned by every domain task runner."""

    domain: str
    task: str
    method: str
    granularity: str
    rank: int
    inertia_force: float | None
    lr: float
    seed: int
    split: str
    primary_metric_name: str
    primary_metric: float
    adapter_params: int
    total_trainable_params: int
    mean_erank: float
    mean_df_intrinsic: float
    mean_df_mask: float
    spanning_fraction: float
    wall_time_sec: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
