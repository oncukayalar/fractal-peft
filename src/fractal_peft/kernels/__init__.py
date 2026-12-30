"""Fused Triton 16x16 Block-Sparse Tensor-Core kernels and PEFT linear adapters.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from fractal_peft.kernels.triton_bsr16 import (
    BSR16Topology,
    BSRSparseLinear,
    HybridBSRLoRALinear,
    bsr16_linear,
    compile_bsr16_topology,
)

__all__ = [
    "BSR16Topology",
    "BSRSparseLinear",
    "HybridBSRLoRALinear",
    "bsr16_linear",
    "compile_bsr16_topology",
]
