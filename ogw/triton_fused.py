"""
SRAM-Fused, Stride-1 Coalesced, Zero-Atomic 2D Geometric Linear Kernels (`ogw.triton_fused`).

Computes the exact 2D geometric tensor-folded full-rank linear operator without ever
materializing a dense `[N, K]` weight matrix or an intermediate `[M, N0, K1]` VRAM tensor:

    v[m, n0, k1] = sum_{k0} x[m, k0, k1] * W0[n0, k0, k1]      (coalesced register FMA)
    y[m, n0, n1] = sum_{k1} v[m, n0, k1] * W1[n0, k1, n1] + b  (Tensor Core tl.dot)

On CUDA devices with Triton installed and power-of-2 inner tile dimensions `16 <= K1, N1 <= 64`,
execution dispatches to `_ogw2d_sram_tiled_fwd_kernel`. On CPU, non-CUDA backends, or arbitrary
non-power-of-2 shapes, execution falls back seamlessly to the exact FP32-accumulated PyTorch
`einsum` reference implementation.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def choose_ogw2d_shape(dim: int, max_inner: int = 64) -> Tuple[int, int]:
    """Select a balanced 2D folding `(d0, d1)` with `d0 * d1 == dim`.

    Prefers power-of-2 `d1 in [16, max_inner]` so the SRAM-Fused Triton kernel runs
    without register spills (supports common LLM widths such as 64, 128, 256, 512,
    640, 1024, 1280, 2048, 2560, 3584, 4096, 5120, 8192, 12288, 14336, 18944, 27648,
    and 32768). Falls back to the most balanced divisor pair (preferring even `d1` for
    4-bit nibble packing compatibility) on small or odd dimensions.
    """
    dim = int(dim)
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    target = math.sqrt(float(dim))

    best_p2: Optional[Tuple[int, int]] = None
    best_p2_score = float("inf")
    d1 = 16
    while d1 <= min(max_inner, dim):
        if dim % d1 == 0:
            d0 = dim // d1
            score = abs(math.log2(float(d0)) - math.log2(float(d1)))
            if score < best_p2_score:
                best_p2_score = score
                best_p2 = (d0, d1)
        d1 *= 2
    if best_p2 is not None:
        return best_p2

    best_pair = (1, dim)
    best_score = float("inf")
    for f in range(1, int(math.isqrt(dim)) + 1):
        if dim % f == 0:
            a, b = f, dim // f
            for d0_c, d1_c in ((a, b), (b, a)):
                even_bonus = 0.0 if (d1_c % 2 == 0) else 10.0
                score = abs(d0_c - target) + abs(d1_c - target) + even_bonus
                if score < best_score:
                    best_score = score
                    best_pair = (d0_c, d1_c)
    return best_pair


def _is_triton_ogw2d_eligible(K1: int, N1: int, x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and (16 <= K1 <= 64)
        and (16 <= N1 <= 64)
        and ((K1 & (K1 - 1)) == 0)
        and ((N1 & (N1 - 1)) == 0)
    )


# =============================================================================
# 1. Single-Kernel SRAM-Fused Forward & Zero-Atomic Backward Triton Kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _ogw2d_sram_tiled_fwd_kernel(
        x_ptr,          # [M, K0 * K1] contiguous
        w0_ptr,         # [N0, K0, K1] contiguous
        w1_ptr,         # [N0, K1, N1] contiguous
        bias_ptr,       # [N0 * N1] optional
        y_ptr,          # [M, N0 * N1] contiguous
        M,
        HAS_BIAS: tl.constexpr,
        FUSE_SILU: tl.constexpr,
        USE_FP16_DOT: tl.constexpr,
        K0: tl.constexpr,
        K1: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        BLOCK_M: tl.constexpr,
        TILE_N0: tl.constexpr,
    ):
        """Exact 2-hop SRAM-fused OGW_2D forward kernel (zero intermediate v buffer in VRAM)."""
        pid_m = tl.program_id(0)
        pid_ng = tl.program_id(1)
        n0_base = pid_ng * TILE_N0

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k1 = tl.arange(0, K1)
        offs_n1 = tl.arange(0, N1)
        mask_m = offs_m < M

        K = K0 * K1
        N = N0 * N1

        v0 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
        v1 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
        v2 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
        v3 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)

        x_base = x_ptr + offs_m[:, None] * K + offs_k1[None, :]
        w0_s = K0 * K1

        # Hop 0: stride-1 coalesced load of x[offs_m, k0, :] reused across TILE_N0 output slices
        for k0 in range(0, K0):
            x_sl = tl.load(x_base + k0 * K1, mask=mask_m[:, None], other=0.0).to(tl.float32)
            w0_0 = tl.load(w0_ptr + (n0_base + 0) * w0_s + k0 * K1 + offs_k1).to(tl.float32)
            v0 += x_sl * w0_0[None, :]
            if TILE_N0 >= 2:
                w0_1 = tl.load(w0_ptr + (n0_base + 1) * w0_s + k0 * K1 + offs_k1).to(tl.float32)
                v1 += x_sl * w0_1[None, :]
            if TILE_N0 >= 4:
                w0_2 = tl.load(w0_ptr + (n0_base + 2) * w0_s + k0 * K1 + offs_k1).to(tl.float32)
                v2 += x_sl * w0_2[None, :]
                w0_3 = tl.load(w0_ptr + (n0_base + 3) * w0_s + k0 * K1 + offs_k1).to(tl.float32)
                v3 += x_sl * w0_3[None, :]

        # Hop 1: one Tensor Core tl.dot per n0 slice outside the k0 loop
        w1_s = K1 * N1

        w1_0 = tl.load(w1_ptr + (n0_base + 0) * w1_s + offs_k1[:, None] * N1 + offs_n1[None, :])
        y0 = (
            tl.dot(v0.to(tl.float16), w1_0.to(tl.float16), out_dtype=tl.float32)
            if USE_FP16_DOT
            else tl.dot(v0, w1_0.to(tl.float32), allow_tf32=False)
        )
        if HAS_BIAS:
            y0 += tl.load(bias_ptr + (n0_base + 0) * N1 + offs_n1).to(tl.float32)[None, :]
        if FUSE_SILU:
            y0 = y0 * tl.sigmoid(y0)
        tl.store(
            y_ptr + offs_m[:, None] * N + (n0_base + 0) * N1 + offs_n1[None, :],
            y0.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

        if TILE_N0 >= 2:
            w1_1 = tl.load(w1_ptr + (n0_base + 1) * w1_s + offs_k1[:, None] * N1 + offs_n1[None, :])
            y1 = (
                tl.dot(v1.to(tl.float16), w1_1.to(tl.float16), out_dtype=tl.float32)
                if USE_FP16_DOT
                else tl.dot(v1, w1_1.to(tl.float32), allow_tf32=False)
            )
            if HAS_BIAS:
                y1 += tl.load(bias_ptr + (n0_base + 1) * N1 + offs_n1).to(tl.float32)[None, :]
            if FUSE_SILU:
                y1 = y1 * tl.sigmoid(y1)
            tl.store(
                y_ptr + offs_m[:, None] * N + (n0_base + 1) * N1 + offs_n1[None, :],
                y1.to(y_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )

        if TILE_N0 >= 4:
            w1_2 = tl.load(w1_ptr + (n0_base + 2) * w1_s + offs_k1[:, None] * N1 + offs_n1[None, :])
            y2 = (
                tl.dot(v2.to(tl.float16), w1_2.to(tl.float16), out_dtype=tl.float32)
                if USE_FP16_DOT
                else tl.dot(v2, w1_2.to(tl.float32), allow_tf32=False)
            )
            if HAS_BIAS:
                y2 += tl.load(bias_ptr + (n0_base + 2) * N1 + offs_n1).to(tl.float32)[None, :]
            if FUSE_SILU:
                y2 = y2 * tl.sigmoid(y2)
            tl.store(
                y_ptr + offs_m[:, None] * N + (n0_base + 2) * N1 + offs_n1[None, :],
                y2.to(y_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )

            w1_3 = tl.load(w1_ptr + (n0_base + 3) * w1_s + offs_k1[:, None] * N1 + offs_n1[None, :])
            y3 = (
                tl.dot(v3.to(tl.float16), w1_3.to(tl.float16), out_dtype=tl.float32)
                if USE_FP16_DOT
                else tl.dot(v3, w1_3.to(tl.float32), allow_tf32=False)
            )
            if HAS_BIAS:
                y3 += tl.load(bias_ptr + (n0_base + 3) * N1 + offs_n1).to(tl.float32)[None, :]
            if FUSE_SILU:
                y3 = y3 * tl.sigmoid(y3)
            tl.store(
                y_ptr + offs_m[:, None] * N + (n0_base + 3) * N1 + offs_n1[None, :],
                y3.to(y_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )

    @triton.jit
    def _ogw2d_sram_bwd_dx_kernel(
        w0_ptr,         # [N0, K0, K1]
        w1_ptr,         # [N0, K1, N1]
        dy_ptr,         # [M, N0 * N1]
        dx_ptr,         # [M, K0 * K1]
        M,
        USE_FP16_DOT: tl.constexpr,
        K0: tl.constexpr,
        K1: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        BLOCK_M: tl.constexpr,
        TILE_K0: tl.constexpr,
    ):
        """Zero-atomic dx kernel reusing dv = dy @ W1^T across TILE_K0 input slices."""
        pid_m = tl.program_id(0)
        pid_kg = tl.program_id(1)
        k0_base = pid_kg * TILE_K0

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k1 = tl.arange(0, K1)
        offs_n1 = tl.arange(0, N1)
        mask_m = offs_m < M

        K = K0 * K1
        N = N0 * N1
        w0_s = K0 * K1
        w1_s = K1 * N1

        dx0 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
        dx1 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
        dx2 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
        dx3 = tl.zeros((BLOCK_M, K1), dtype=tl.float32)

        for n0 in range(0, N0):
            dy_tile = tl.load(
                dy_ptr + offs_m[:, None] * N + n0 * N1 + offs_n1[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w1_t = tl.load(w1_ptr + n0 * w1_s + offs_k1[None, :] * N1 + offs_n1[:, None])
            if USE_FP16_DOT:
                dv = tl.dot(dy_tile.to(tl.float16), w1_t.to(tl.float16), out_dtype=tl.float32)
            else:
                dv = tl.dot(dy_tile.to(tl.float32), w1_t.to(tl.float32), allow_tf32=False)

            w0_0 = tl.load(w0_ptr + n0 * w0_s + (k0_base + 0) * K1 + offs_k1).to(tl.float32)
            dx0 += dv * w0_0[None, :]
            if TILE_K0 >= 2:
                w0_1 = tl.load(w0_ptr + n0 * w0_s + (k0_base + 1) * K1 + offs_k1).to(tl.float32)
                dx1 += dv * w0_1[None, :]
            if TILE_K0 >= 4:
                w0_2 = tl.load(w0_ptr + n0 * w0_s + (k0_base + 2) * K1 + offs_k1).to(tl.float32)
                dx2 += dv * w0_2[None, :]
                w0_3 = tl.load(w0_ptr + n0 * w0_s + (k0_base + 3) * K1 + offs_k1).to(tl.float32)
                dx3 += dv * w0_3[None, :]

        tl.store(
            dx_ptr + offs_m[:, None] * K + (k0_base + 0) * K1 + offs_k1[None, :],
            dx0.to(dx_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        if TILE_K0 >= 2:
            tl.store(
                dx_ptr + offs_m[:, None] * K + (k0_base + 1) * K1 + offs_k1[None, :],
                dx1.to(dx_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )
        if TILE_K0 >= 4:
            tl.store(
                dx_ptr + offs_m[:, None] * K + (k0_base + 2) * K1 + offs_k1[None, :],
                dx2.to(dx_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )
            tl.store(
                dx_ptr + offs_m[:, None] * K + (k0_base + 3) * K1 + offs_k1[None, :],
                dx3.to(dx_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )

    @triton.jit
    def _ogw2d_sram_bwd_dw_splitm_kernel(
        x_ptr,          # [M, K0 * K1]
        w0_ptr,         # [N0, K0, K1]
        w1_ptr,         # [N0, K1, N1]
        dy_ptr,         # [M, N0 * N1]
        dw0_part_ptr,   # [SPLIT_M, N0, K0, K1] float32 (zero atomics)
        dw1_part_ptr,   # [SPLIT_M, N0, K1, N1] float32 (zero atomics)
        M,
        SPLIT_M: tl.constexpr,
        USE_FP16_DOT: tl.constexpr,
        K0: tl.constexpr,
        K1: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Split-M parallel reduction for dW0 and dW1 with zero tl.atomic_add."""
        pid_s = tl.program_id(0)
        pid_n0 = tl.program_id(1)

        offs_k1 = tl.arange(0, K1)
        offs_n1 = tl.arange(0, N1)
        K = K0 * K1
        N = N0 * N1
        w0_s = K0 * K1
        w1_s = K1 * N1

        w1_t = tl.load(w1_ptr + pid_n0 * w1_s + offs_k1[None, :] * N1 + offs_n1[:, None])
        w1_t_tc = w1_t.to(tl.float16) if USE_FP16_DOT else w1_t.to(tl.float32)

        dw1_acc = tl.zeros((K1, N1), dtype=tl.float32)
        dw0_slice_base = dw0_part_ptr + (pid_s * N0 + pid_n0) * w0_s
        for k0 in range(0, K0):
            tl.store(dw0_slice_base + k0 * K1 + offs_k1, tl.zeros((K1,), dtype=tl.float32))

        m_start = pid_s * BLOCK_M
        stride_m = SPLIT_M * BLOCK_M
        w0_base = w0_ptr + pid_n0 * w0_s

        while m_start < M:
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            x_base = x_ptr + offs_m[:, None] * K + offs_k1[None, :]

            v_acc = tl.zeros((BLOCK_M, K1), dtype=tl.float32)
            for k0 in range(0, K0):
                x_sl = tl.load(x_base + k0 * K1, mask=mask_m[:, None], other=0.0).to(tl.float32)
                w0_sl = tl.load(w0_base + k0 * K1 + offs_k1).to(tl.float32)
                v_acc += x_sl * w0_sl[None, :]

            dy_tile = tl.load(
                dy_ptr + offs_m[:, None] * N + pid_n0 * N1 + offs_n1[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            if USE_FP16_DOT:
                dv = tl.dot(dy_tile.to(tl.float16), w1_t_tc, out_dtype=tl.float32)
                dw1_acc += tl.dot(tl.trans(v_acc.to(tl.float16)), dy_tile.to(tl.float16), out_dtype=tl.float32)
            else:
                dv = tl.dot(dy_tile.to(tl.float32), w1_t_tc, allow_tf32=False)
                dw1_acc += tl.dot(tl.trans(v_acc), dy_tile.to(tl.float32), allow_tf32=False)

            for k0 in range(0, K0):
                x_sl = tl.load(x_base + k0 * K1, mask=mask_m[:, None], other=0.0).to(tl.float32)
                p_off = dw0_slice_base + k0 * K1 + offs_k1
                tl.store(p_off, tl.load(p_off) + tl.sum(x_sl * dv, axis=0))

            m_start += stride_m

        tl.store(
            dw1_part_ptr + (pid_s * N0 + pid_n0) * w1_s + offs_k1[:, None] * N1 + offs_n1[None, :],
            dw1_acc,
        )


# =============================================================================
# 2. Autograd Function & Single-Branch Module (`OGW2DFusedLinear`)
# =============================================================================

class _OGW2DFusedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,            # [..., K0 * K1]
        w0: torch.Tensor,           # [N0, K0, K1]
        w1: torch.Tensor,           # [N0, K1, N1]
        bias: Optional[torch.Tensor],
        fuse_silu: bool,
    ) -> torch.Tensor:
        if not _HAS_TRITON:
            raise RuntimeError("Triton is not installed; use CPU/PyTorch fallback instead.")
        orig_shape = x.shape[:-1]
        N0, K0, K1 = w0.shape
        N1 = w1.shape[2]
        M = math.prod(orig_shape) if orig_shape else 1
        x_2d = x.reshape(M, K0 * K1).contiguous()
        w0_c = w0.to(dtype=x_2d.dtype).contiguous()
        w1_c = w1.to(dtype=x_2d.dtype).contiguous()
        y_2d = torch.empty((M, N0 * N1), device=x.device, dtype=x_2d.dtype)

        has_bias = bias is not None
        b_c = bias.to(dtype=x_2d.dtype).contiguous() if has_bias else w1_c
        use_fp16_dot = x_2d.dtype in (torch.float16, torch.bfloat16)

        if M <= 32:
            BLOCK_M = 16 if M <= 16 else 32
            TILE_N0 = 1
        elif N1 >= 64:
            BLOCK_M = 32
            TILE_N0 = 2 if (N0 % 2 == 0) else 1
        else:
            BLOCK_M = 64 if M >= 256 else 32
            TILE_N0 = 4 if (N0 % 4 == 0) else (2 if N0 % 2 == 0 else 1)

        grid = (triton.cdiv(M, BLOCK_M), N0 // TILE_N0)
        _ogw2d_sram_tiled_fwd_kernel[grid](
            x_2d,
            w0_c,
            w1_c,
            b_c,
            y_2d,
            M,
            HAS_BIAS=has_bias,
            FUSE_SILU=fuse_silu,
            USE_FP16_DOT=use_fp16_dot,
            K0=K0,
            K1=K1,
            N0=N0,
            N1=N1,
            BLOCK_M=BLOCK_M,
            TILE_N0=TILE_N0,
            num_warps=4,
        )
        ctx.save_for_backward(x_2d, w0_c, w1_c)
        ctx.has_bias = has_bias
        ctx.orig_dtype_w0 = w0.dtype
        ctx.orig_dtype_w1 = w1.dtype
        ctx.orig_dtype_b = bias.dtype if has_bias else None
        ctx.fuse_silu = fuse_silu
        ctx.orig_shape = orig_shape
        return y_2d.view(*orig_shape, N0 * N1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.fuse_silu:
            raise RuntimeError("Use fuse_silu=True only for inference; apply F.silu outside during training.")
        x_2d, w0_c, w1_c = ctx.saved_tensors
        N0, K0, K1 = w0_c.shape
        N1 = w1_c.shape[2]
        M = x_2d.shape[0]
        dy_2d = grad_out.reshape(M, N0 * N1).to(dtype=x_2d.dtype).contiguous()

        # Recompute intermediate v via batched cuBLAS/PyTorch bmm (zero saved v from forward)
        w0_k1 = w0_c.permute(2, 1, 0).contiguous()                   # [K1, K0, N0]
        x_k1 = x_2d.view(M, K0, K1).permute(2, 0, 1).contiguous()    # [K1, M, K0]
        v_k1 = torch.bmm(x_k1, w0_k1)                                # [K1, M, N0]
        v_n0 = v_k1.permute(2, 1, 0).contiguous()                    # [N0, M, K1]
        dy_n0 = dy_2d.view(M, N0, N1).permute(1, 0, 2).contiguous()  # [N0, M, N1]

        dw1 = torch.bmm(v_n0.transpose(1, 2), dy_n0).float()         # [N0, K1, N1]
        dv_n0 = torch.bmm(dy_n0, w1_c.transpose(1, 2))               # [N0, M, K1]
        dv_k1 = dv_n0.permute(2, 1, 0).contiguous()                  # [K1, M, N0]
        dw0_k1 = torch.bmm(x_k1.transpose(1, 2), dv_k1).float()      # [K1, K0, N0]
        dw0 = dw0_k1.permute(2, 1, 0).contiguous()                   # [N0, K0, K1]
        dx_k1 = torch.bmm(dv_k1, w0_k1.transpose(1, 2))              # [K1, M, K0]
        dx_2d = dx_k1.permute(1, 2, 0).contiguous().view(M, K0 * K1)

        dbias = dy_2d.float().sum(dim=0).to(dtype=ctx.orig_dtype_b) if ctx.has_bias else None
        return (
            dx_2d.view(*ctx.orig_shape, K0 * K1),
            dw0.to(dtype=ctx.orig_dtype_w0),
            dw1.to(dtype=ctx.orig_dtype_w1),
            dbias,
            None,
        )


class OGW2DFusedLinear(nn.Module):
    """Single-kernel SRAM-fused, coalesced, zero-atomic full-rank `OGW_2D` layer.

    Stores two tiny factor tensors:
      - `w0`: `[N0, K0, K1]` (per-k1 orthogonal K0 -> N0 transform)
      - `w1`: `[N0, K1, N1]` (per-n0 orthogonal K1 -> N1 transform)

    Dispatches to `_OGW2DFusedFn` (Triton) on CUDA when `16 <= K1, N1 <= 64` are powers
    of 2 and Triton is installed, and falls back to `forward_pytorch_ref` on CPU or
    unsupported shapes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        in_shape: Optional[Tuple[int, int]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
        bias: bool = False,
        use_triton: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_shape = tuple(int(v) for v in (in_shape if in_shape is not None else choose_ogw2d_shape(self.in_features)))
        self.out_shape = tuple(int(v) for v in (out_shape if out_shape is not None else choose_ogw2d_shape(self.out_features)))
        K0, K1 = self.in_shape
        N0, N1 = self.out_shape
        if K0 * K1 != self.in_features:
            raise ValueError(f"in_shape {self.in_shape} product != in_features {self.in_features}")
        if N0 * N1 != self.out_features:
            raise ValueError(f"out_shape {self.out_shape} product != out_features {self.out_features}")
        self.use_triton = bool(use_triton)

        self.w0 = nn.Parameter(torch.empty((N0, K0, K1), dtype=torch.float32))
        self.w1 = nn.Parameter(torch.empty((N0, K1, N1), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        self._init_orthogonal()

    def _init_orthogonal(self) -> None:
        N0, K0, K1 = self.w0.shape
        N1 = self.w1.shape[2]
        with torch.no_grad():
            gain0 = math.sqrt(float(N0) / float(K0)) if N0 > K0 else 1.0
            raw0 = torch.randn((K1, max(K0, N0), min(K0, N0)), dtype=torch.float32)
            q0, r0 = torch.linalg.qr(raw0, mode="reduced")
            s0 = torch.sign(torch.diagonal(r0, dim1=-2, dim2=-1))
            q0 = q0 * torch.where(s0 == 0, torch.ones_like(s0), s0).unsqueeze(-2)
            w0_k1_k0_n0 = (q0 if K0 >= N0 else q0.transpose(-1, -2)) * gain0
            self.w0.copy_(w0_k1_k0_n0.permute(2, 1, 0).contiguous())

            gain1 = math.sqrt(float(N1) / float(K1)) if N1 > K1 else 1.0
            raw1 = torch.randn((N0, max(K1, N1), min(K1, N1)), dtype=torch.float32)
            q1, r1 = torch.linalg.qr(raw1, mode="reduced")
            s1 = torch.sign(torch.diagonal(r1, dim1=-2, dim2=-1))
            q1 = q1 * torch.where(s1 == 0, torch.ones_like(s1), s1).unsqueeze(-2)
            self.w1.copy_((q1 if K1 >= N1 else q1.transpose(-1, -2)) * gain1)

    def virtual_dense_params(self) -> int:
        return self.in_features * self.out_features + (self.out_features if self.bias is not None else 0)

    def actual_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def compression_ratio(self) -> float:
        return float(self.virtual_dense_params()) / max(1.0, float(self.actual_params()))

    def forward_pytorch_ref(self, x: torch.Tensor, fuse_silu: bool = False) -> torch.Tensor:
        """Exact FP32-accumulated PyTorch reference forward (used on CPU and parity tests)."""
        orig_shape = x.shape[:-1]
        N0, K0, K1 = self.w0.shape
        N1 = self.w1.shape[2]
        M = math.prod(orig_shape) if orig_shape else 1
        x_3d = x.reshape(M, K0, K1)
        w0 = self.w0.to(dtype=x.dtype)
        w1 = self.w1.to(dtype=x.dtype)
        v = torch.einsum("mjk,njk->mnk", x_3d.float(), w0.float())
        y = torch.einsum("mnk,nkl->mnl", v, w1.float()).to(dtype=x.dtype).reshape(M, N0 * N1)
        if self.bias is not None:
            y = y + self.bias.to(dtype=x.dtype).unsqueeze(0)
        if fuse_silu:
            y = F.silu(y)
        return y.view(*orig_shape, N0 * N1)

    def forward(self, x: torch.Tensor, fuse_silu: bool = False) -> torch.Tensor:
        _, K1 = self.in_shape
        _, N1 = self.out_shape
        if self.use_triton and _is_triton_ogw2d_eligible(K1, N1, x):
            return _OGW2DFusedFn.apply(x, self.w0, self.w1, self.bias, fuse_silu)
        return self.forward_pytorch_ref(x, fuse_silu=fuse_silu)

    @torch.no_grad()
    def materialize_dense_for_test(self) -> torch.Tensor:
        """Small-D unit test helper: materializes W_virt [out_features, in_features]."""
        eye = torch.eye(self.in_features, device=self.w0.device, dtype=torch.float32)
        y = self.forward_pytorch_ref(eye)
        if self.bias is not None:
            y = y - self.bias.float().unsqueeze(0)
        return y.T.contiguous()


__all__ = [
    "_HAS_TRITON",
    "_OGW2DFusedFn",
    "_is_triton_ogw2d_eligible",
    "choose_ogw2d_shape",
    "OGW2DFusedLinear",
]
