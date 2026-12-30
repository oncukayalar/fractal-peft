"""Cumulative porous-media obstacle registry for multi-stage continual PEFT (H9).

Extends the inertial pinned-interface percolation framework of Öncü Kayalar and
Ayşe Erzan, "Dynamics of pinned interfaces with inertia," Physical Review E
60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600, to sequential multi-stage
capability merging without replay buffers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from fractal_peft.fisher import rank_normalize_landscape

DEFAULT_OBSTACLE_FILENAME = "porous_obstacles.safetensors"
MAX_OBSTACLE_CLAMP = 1.0 - 1e-6
_EMPTY_SENTINEL_KEY = "__empty_obstacle_registry_sentinel__"
_VEIN_MASK_PREFIX = "__vein_mask__."


class PorousObstacleRegistry:
    """Cumulative porous-media rock-map registry across sequential continual-learning stages.

    Maintains per-layer normalized obstacle maps ``R^(t)_ij in [0.0, 1.0)`` at ``16x16``
    tile (or element) resolution. High-sensitivity regions from general prior anchors
    and previously merged tasks solidify into low-permeability obstacles ("rocks"),
    routing subsequent task invasions through open pores via:

        C^(t)_ij = r^(t)_{task, ij} * (1 - R^(t-1)_ij)^beta
        R^(t)_ij = max(R^(t-1)_ij, lambda_t * r^(t)_{task, ij})
    """

    def __init__(
        self,
        obstacles: dict[str, np.ndarray] | None = None,
        stage_count: int = 0,
        history: list[dict[str, Any]] | None = None,
        vein_masks: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.obstacles: dict[str, np.ndarray] = {}
        if obstacles is not None:
            for name, arr in obstacles.items():
                self.obstacles[str(name)] = np.ascontiguousarray(
                    np.clip(np.asarray(arr, dtype=np.float64), 0.0, MAX_OBSTACLE_CLAMP),
                    dtype=np.float64,
                )
        self.vein_masks: dict[str, np.ndarray] = {}
        if vein_masks is not None:
            for name, mask in vein_masks.items():
                self.vein_masks[str(name)] = np.ascontiguousarray(np.asarray(mask, dtype=bool))
        self.stage_count: int = int(stage_count)
        self.history: list[dict[str, Any]] = [dict(item) for item in (history or ())]

    @property
    def is_initialized(self) -> bool:
        """Return True if at least one layer obstacle map has been populated."""
        return len(self.obstacles) > 0

    def initialize_from_prior(
        self,
        prior_tile_fisher: dict[str, np.ndarray],
        seed: int = 0,
    ) -> None:
        """Initialize Stage-0 base prior rock map ``R^(0)_ij`` from prior Fisher landscapes."""
        if not prior_tile_fisher:
            raise ValueError("prior_tile_fisher cannot be empty")
        self.obstacles = {}
        self.vein_masks = {}
        for idx, (name, arr) in enumerate(prior_tile_fisher.items()):
            r_prior = rank_normalize_landscape(
                np.asarray(arr, dtype=np.float64), seed=int(seed) + idx
            )
            self.obstacles[str(name)] = np.ascontiguousarray(
                np.clip(r_prior, 0.0, MAX_OBSTACLE_CLAMP),
                dtype=np.float64,
            )

    def compute_stage_permeability(
        self,
        task_tile_fisher: dict[str, np.ndarray],
        obstacle_exponent: float = 2.0,
        seed: int = 0,
        *,
        required_open_counts: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute contrastive stage permeability ``C^(t)_ij = r_task * (1 - R^(t-1))^beta``."""
        if obstacle_exponent < 0.0:
            raise ValueError(f"obstacle_exponent must be >= 0.0, got {obstacle_exponent}")
        permeability: dict[str, np.ndarray] = {}
        beta = float(obstacle_exponent)
        for idx, (name, arr) in enumerate(task_tile_fisher.items()):
            r_task = rank_normalize_landscape(
                np.asarray(arr, dtype=np.float64), seed=int(seed) + idx
            )
            if name not in self.obstacles:
                permeability[name] = np.ascontiguousarray(r_task, dtype=np.float64)
                continue
            rock = self.obstacles[name]
            if rock.shape != r_task.shape:
                raise ValueError(
                    f"Obstacle shape mismatch for layer {name!r}: "
                    f"registry has {rock.shape}, task Fisher has {r_task.shape}"
                )
            pore_openness = np.maximum(1.0 - rock, 1.0 - MAX_OBSTACLE_CLAMP) ** beta
            perm = r_task * pore_openness
            vmask = self.vein_masks.get(name)
            if vmask is not None and vmask.shape == perm.shape and np.any(vmask):
                k_req = (
                    1
                    if required_open_counts is None
                    else max(1, int(required_open_counts.get(name, 1)))
                )
                open_count = int(perm.size - int(np.count_nonzero(vmask)))
                if open_count >= k_req:
                    perm = np.where(vmask, 0.0, perm)
            permeability[name] = np.ascontiguousarray(perm, dtype=np.float64)
        return permeability

    def solidify_stage(
        self,
        task_tile_fisher: dict[str, np.ndarray],
        solidification_rate: float = 0.90,
        stage_name: str = "",
        seed: int = 0,
        *,
        active_masks: dict[str, np.ndarray] | None = None,
        solidification_mode: str = "global",
        vein_hardness: float = 0.98,
    ) -> dict[str, float]:
        """Update cumulative obstacle envelope globally or via invaded-channel mineral precipitation.

        In ``solidification_mode="global"`` (legacy), updates:
            ``R^(t) = max(R^(t-1), lambda_t * r_task)`` across 100% of tiles.
        In ``solidification_mode="invaded"``, precipitates mineral hardness ``vein_hardness``
        exclusively onto tiles where the post-depinning active mask ``M^(t)_ij`` is True,
        leaving uninvaded pores strictly open for future continual stages.
        """
        if not task_tile_fisher:
            raise ValueError("task_tile_fisher cannot be empty")
        lam = float(solidification_rate)
        if not (0.0 <= lam <= 1.0):
            raise ValueError(
                f"solidification_rate must be in [0.0, 1.0], got {solidification_rate}"
            )
        if solidification_mode not in ("global", "invaded"):
            raise ValueError(
                f"solidification_mode must be 'global' or 'invaded', got {solidification_mode!r}"
            )
        vh = float(vein_hardness)
        if not (0.0 <= vh <= 1.0):
            raise ValueError(f"vein_hardness must be in [0.0, 1.0], got {vein_hardness}")
        if solidification_mode == "invaded" and active_masks is None:
            raise ValueError("active_masks must be provided when solidification_mode='invaded'")

        vh_clamped = min(vh, MAX_OBSTACLE_CLAMP)
        for idx, (name, arr) in enumerate(task_tile_fisher.items()):
            arr_np = np.asarray(arr, dtype=np.float64)
            if solidification_mode == "invaded":
                assert active_masks is not None
                if name not in active_masks:
                    raise ValueError(
                        f"Missing active mask for layer {name!r} in solidification_mode='invaded'"
                    )
                mask_bool = np.asarray(active_masks[name], dtype=bool)
                if mask_bool.shape != arr_np.shape:
                    raise ValueError(
                        f"Active mask shape mismatch for layer {name!r}: "
                        f"mask has {mask_bool.shape}, task Fisher has {arr_np.shape}"
                    )
                new_rock = np.where(mask_bool, vh_clamped, 0.0)
                prev_vein = self.vein_masks.get(str(name))
                if prev_vein is not None and prev_vein.shape == mask_bool.shape:
                    self.vein_masks[str(name)] = np.ascontiguousarray(
                        prev_vein | mask_bool, dtype=bool
                    )
                else:
                    self.vein_masks[str(name)] = np.ascontiguousarray(mask_bool, dtype=bool)
            else:
                r_task = rank_normalize_landscape(arr_np, seed=int(seed) + idx)
                new_rock = np.clip(lam * r_task, 0.0, MAX_OBSTACLE_CLAMP)
            if name in self.obstacles:
                prev = self.obstacles[name]
                if prev.shape != new_rock.shape:
                    raise ValueError(
                        f"Obstacle shape mismatch for layer {name!r}: "
                        f"registry has {prev.shape}, task Fisher has {new_rock.shape}"
                    )
                updated = np.clip(np.maximum(prev, new_rock), 0.0, MAX_OBSTACLE_CLAMP)
            else:
                updated = np.clip(new_rock, 0.0, MAX_OBSTACLE_CLAMP)
            self.obstacles[str(name)] = np.ascontiguousarray(updated, dtype=np.float64)

        self.stage_count += 1
        all_vals = np.concatenate([obs.ravel() for obs in self.obstacles.values()])
        mean_sat = float(np.mean(all_vals))
        p90_sat = float(np.percentile(all_vals, 90.0))
        max_sat = float(np.max(all_vals))
        mean_open = float(np.mean(1.0 - all_vals))
        if solidification_mode == "invaded" or self.vein_masks:
            vein_count = 0
            for k in self.obstacles:
                vm = self.vein_masks.get(k)
                if vm is not None and vm.shape == self.obstacles[k].shape:
                    vein_count += int(np.count_nonzero(vm))
            vein_fraction = float(vein_count) / float(all_vals.size)
        else:
            vein_fraction = float(np.mean(all_vals >= (vh_clamped - 1e-6)))
        virgin_open_fraction = float(np.mean(all_vals < 0.5))

        label = str(stage_name).strip() or f"stage_{self.stage_count}"
        self.history.append(
            {
                "stage": int(self.stage_count),
                "stage_name": label,
                "solidification_mode": solidification_mode,
                "solidification_rate": lam,
                "vein_hardness": vh,
                "num_layers": int(len(self.obstacles)),
                "mean_saturation": mean_sat,
                "p90_saturation": p90_sat,
                "max_saturation": max_sat,
                "mean_open_pore": mean_open,
                "vein_fraction": vein_fraction,
                "virgin_open_fraction": virgin_open_fraction,
            }
        )
        return {
            "stage": float(self.stage_count),
            "solidification_rate": lam,
            "num_layers": float(len(self.obstacles)),
            "mean_saturation": mean_sat,
            "p90_saturation": p90_sat,
            "max_saturation": max_sat,
            "mean_open_pore": mean_open,
            "vein_fraction": vein_fraction,
            "virgin_open_fraction": virgin_open_fraction,
        }

    @staticmethod
    def _resolve_file_path(path: str | Path) -> Path:
        p = Path(path)
        if p.exists() and p.is_dir():
            return p / DEFAULT_OBSTACLE_FILENAME
        return p

    def save(self, path: str | Path) -> None:
        """Persist obstacle arrays and stage history to a ``.safetensors`` file."""
        file_path = self._resolve_file_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, np.ndarray] = {
            name: np.ascontiguousarray(arr, dtype=np.float64)
            for name, arr in self.obstacles.items()
        }
        for name, vmask in self.vein_masks.items():
            tensors[f"{_VEIN_MASK_PREFIX}{name}"] = np.ascontiguousarray(vmask, dtype=np.uint8)
        if not tensors:
            tensors[_EMPTY_SENTINEL_KEY] = np.zeros((0,), dtype=np.float64)
        metadata = {
            "stage_count": str(int(self.stage_count)),
            "history_json": json.dumps(self.history),
        }
        save_file(tensors, str(file_path), metadata=metadata)

    @classmethod
    def load(cls, path: str | Path) -> PorousObstacleRegistry:
        """Load a ``PorousObstacleRegistry`` saved via :meth:`save`."""
        file_path = cls._resolve_file_path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"PorousObstacleRegistry file not found: {file_path}")
        raw_tensors = load_file(str(file_path))
        obstacles = {
            k: np.ascontiguousarray(v, dtype=np.float64)
            for k, v in raw_tensors.items()
            if k != _EMPTY_SENTINEL_KEY and not k.startswith(_VEIN_MASK_PREFIX)
        }
        vein_masks = {
            k[len(_VEIN_MASK_PREFIX) :]: np.ascontiguousarray(v.astype(bool), dtype=bool)
            for k, v in raw_tensors.items()
            if k.startswith(_VEIN_MASK_PREFIX)
        }
        stage_count = 0
        history: list[dict[str, Any]] = []
        with safe_open(str(file_path), framework="np") as sf:
            meta = sf.metadata() or {}
            if "stage_count" in meta:
                stage_count = int(meta["stage_count"])
            if "history_json" in meta:
                loaded_hist = json.loads(meta["history_json"])
                if isinstance(loaded_hist, list):
                    history = loaded_hist
        return cls(
            obstacles=obstacles,
            stage_count=stage_count,
            history=history,
            vein_masks=vein_masks,
        )
