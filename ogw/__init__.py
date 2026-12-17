"""
OGW — On-the-Fly Geometric Weight Generator, SRAM-Fused Triton Kernels & OGW-RDFL Engine.

Full-rank, matrix-free, multi-dimensional tensor-folded geometric linear operators with:
  - `OGW2DLinear`, `OGW2DFusedLinear`, `OGW3DLinear`, `OGW4DLinear`, `OGWMultiDimLinear`
  - Single-kernel SRAM-Fused Triton CUDA acceleration + exact PyTorch CPU fallback
  - Bit-packed `CSQ-Q4` multiplicative quantization (`OGW x Q4`)
  - `OGW-RDFL` looped-depth autoregressive LM (`O(1)` KV-cache) + teacher->student distillation
"""
from __future__ import annotations

__version__ = "0.1.0"

from .kernels import (
    LowRankLinear,
    OGW2DLinear,
    OGW2DRHTLinear,
    OGW3DLinear,
    OGW4DLinear,
    OGWMultiDimLinear,
    choose_ogw2d_shape,
    choose_q4_group_size,
    dequantize_csq_q4,
    factorize_dims,
    get_hadamard,
    ogw_fiber_matmul_triton,
    pack_q4,
    quantize_csq_q4,
    unpack_q4,
)
from .rdfl_distill import (
    DistillLossConfig,
    O1KVCache,
    OGWAttention,
    OGWRDFLConfig,
    OGWRDFLDistiller,
    OGWRDFLLM,
    OGWSwiGLUMLP,
    OGWTransformerBlock,
    RDFLStepModulator,
    RMSNorm,
    apply_rope,
    build_sink_window_causal_mask,
    compute_resident_sizing_table,
    distill_step,
    load_teacher_harvest,
    make_sinusoidal_step_table,
    save_teacher_harvest,
)
from .triton_fused import (
    _HAS_TRITON,
    OGW2DFusedLinear,
)

__all__ = [
    "__version__",
    "_HAS_TRITON",
    # Core geometric operators
    "OGW2DLinear",
    "OGW2DFusedLinear",
    "OGW2DRHTLinear",
    "OGW3DLinear",
    "OGW4DLinear",
    "OGWMultiDimLinear",
    "LowRankLinear",
    # Helpers & Triton fiber contraction
    "choose_ogw2d_shape",
    "factorize_dims",
    "get_hadamard",
    "ogw_fiber_matmul_triton",
    # Bit-packed CSQ-Q4 quantization
    "choose_q4_group_size",
    "pack_q4",
    "unpack_q4",
    "quantize_csq_q4",
    "dequantize_csq_q4",
    # OGW-RDFL architecture & distillation
    "RMSNorm",
    "apply_rope",
    "build_sink_window_causal_mask",
    "O1KVCache",
    "OGWAttention",
    "OGWSwiGLUMLP",
    "OGWTransformerBlock",
    "make_sinusoidal_step_table",
    "RDFLStepModulator",
    "OGWRDFLConfig",
    "OGWRDFLLM",
    "DistillLossConfig",
    "OGWRDFLDistiller",
    "distill_step",
    "save_teacher_harvest",
    "load_teacher_harvest",
    "compute_resident_sizing_table",
]
