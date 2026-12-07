"""
On-the-Fly Geometric Weight Generator Operators (`ogw.kernels`).

Provides matrix-free, full-rank, tensor-folded geometric linear layers that never
materialize dense `[N, K]` weight matrices in memory:

  - `OGW2DLinear`: Flagship multi-branch (`K >= 1`) 2D geometric linear operator with
    orthogonal per-fiber QR initialization, automatic SRAM-Fused Triton CUDA dispatch,
    exact PyTorch CPU fallback, and in-place bit-packed `CSQ-Q4` quantization (`OGW x Q4`).
  - `OGWMultiDimLinear`: General N-dimensional (`ndim >= 2`) hypercube tensor-folded
    linear operator with optional orthogonal Walsh-Hadamard (RHT) mixing between hops.
  - `OGW2DRHTLinear`, `OGW3DLinear`, `OGW4DLinear`: Convenience subclasses fixing `ndim`
    to 2, 3, and 4 respectively.
  - `LowRankLinear`: Standard `U @ V^T` factorized baseline for iso-byte comparisons.
  - Bit-packed `CSQ-Q4` primitives: `choose_q4_group_size`, `pack_q4`, `unpack_q4`,
    `quantize_csq_q4`, and `dequantize_csq_q4`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_fused import (
    _HAS_TRITON,
    _OGW2DFusedFn,
    _is_triton_ogw2d_eligible,
    choose_ogw2d_shape,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl


# =============================================================================
# 1. Exact Orthogonal Block Walsh-Hadamard & Hypercube Folding Helpers
# =============================================================================

_H_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached orthonormal `n x n` Walsh-Hadamard matrix (`H^T H = I`)."""
    key = (n, str(device), dtype)
    if key not in _H_CACHE:
        if n <= 0 or (n & (n - 1)) != 0:
            raise ValueError(f"Hadamard size must be a power of 2, got {n}")
        h = torch.ones((1, 1), dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = (h / math.sqrt(float(n))).to(device=device, dtype=dtype).contiguous()
        _H_CACHE[key] = h
    return _H_CACHE[key]


def factorize_dims(size: int, ndim: int) -> Tuple[int, ...]:
    """Balanced power-of-2 factorization of `size` into `ndim` factors (e.g. 512, 3 -> (8, 8, 8))."""
    if size <= 0 or (size & (size - 1)) != 0:
        raise ValueError(f"size must be a power of 2 for balanced hypercube folding, got {size}")
    if ndim < 1:
        raise ValueError(f"ndim must be >= 1, got {ndim}")
    log2_n = int(round(math.log2(size)))
    base = log2_n // ndim
    rem = log2_n % ndim
    exps = [base + (1 if i < rem else 0) for i in range(ndim)]
    return tuple(1 << e for e in exps)


# =============================================================================
# 2. Optional Fused Triton Batched Fiber Contraction Kernel (N-D Inference)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _ogw_fiber_matmul_kernel(
        x_ptr,          # [M, F, D_in]
        w_ptr,          # [F, D_in, D_out]
        s_ptr,          # [F, D_out] optional post-scale
        y_ptr,          # [M, F, D_out]
        M,
        F_cnt,
        stride_xm, stride_xf, stride_xk,
        stride_wf, stride_wk, stride_wn,
        stride_sf, stride_sn,
        stride_ym, stride_yf, stride_yn,
        HAS_SCALE: tl.constexpr,
        D_IN: tl.constexpr,
        D_OUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Computes y[m, f, :] = (x[m, f, :] @ w[f, :, :]) * s[f, :] directly in registers."""
        pid_m = tl.program_id(0)
        pid_f = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, D_IN)
        offs_n = tl.arange(0, D_OUT)
        mask_m = offs_m < M

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + pid_f * stride_xf + offs_k[None, :] * stride_xk
        w_ptrs = w_ptr + pid_f * stride_wf + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        w_tile = tl.load(w_ptrs).to(tl.float32)

        acc = tl.dot(x_tile, w_tile, allow_tf32=False)
        if HAS_SCALE:
            s_vec = tl.load(s_ptr + pid_f * stride_sf + offs_n * stride_sn).to(tl.float32)
            acc = acc * s_vec[None, :]

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + pid_f * stride_yf + offs_n[None, :] * stride_yn
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None])


def ogw_fiber_matmul_triton(
    x: torch.Tensor,            # [M, F, D_in]
    w: torch.Tensor,            # [F, D_in, D_out]
    scale: Optional[torch.Tensor] = None,  # [F, D_out]
) -> torch.Tensor:
    """Fused Triton batched fiber contraction for power-of-2 axis dimensions >= 16."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed; use PyTorch bmm fallback instead.")
    M, F_cnt, D_in = x.shape
    D_out = w.shape[2]
    if not (x.is_cuda and w.is_cuda):
        raise ValueError("ogw_fiber_matmul_triton requires CUDA tensors.")
    if not (D_in >= 16 and D_out >= 16 and (D_in & (D_in - 1)) == 0 and (D_out & (D_out - 1)) == 0):
        raise ValueError(f"D_in and D_out must be powers of 2 >= 16, got ({D_in}, {D_out}).")
    x_c = x.contiguous()
    w_c = w.contiguous()
    y = torch.empty((M, F_cnt, D_out), device=x.device, dtype=x.dtype)
    has_scale = scale is not None
    if has_scale:
        s_c = scale.contiguous()
        s_sf, s_sn = s_c.stride(0), s_c.stride(1)
    else:
        s_c = w_c
        s_sf, s_sn = 0, 0
    BLOCK_M = 32 if M >= 32 else 16
    grid = (triton.cdiv(M, BLOCK_M), F_cnt)
    _ogw_fiber_matmul_kernel[grid](
        x_c, w_c, s_c, y,
        M, F_cnt,
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        w_c.stride(0), w_c.stride(1), w_c.stride(2),
        s_sf, s_sn,
        y.stride(0), y.stride(1), y.stride(2),
        HAS_SCALE=has_scale,
        D_IN=D_in,
        D_OUT=D_out,
        BLOCK_M=BLOCK_M,
        num_warps=4,
    )
    return y


# =============================================================================
# 3. Exact Bit-Packed CSQ-Q4 Groupwise Quantizer (4-bit Nibbles + FP16 Scales)
# =============================================================================

def choose_q4_group_size(cols: int, requested_group_size: int = 64) -> int:
    """Pick the largest even divisor `<= requested_group_size` of `cols`."""
    if cols % 2 != 0:
        raise ValueError(f"CSQ-Q4 requires even inner dimension for 4-bit nibble packing, got cols={cols}")
    g = min(int(requested_group_size), int(cols))
    while g >= 2:
        if g % 2 == 0 and cols % g == 0:
            return g
        g -= 2
    return 2


def pack_q4(q_int: torch.Tensor) -> torch.Tensor:
    """Bit-pack uint8 values in `{0..15}` along the last dim (2 nibbles per uint8 byte)."""
    orig_shape = q_int.shape
    cols = orig_shape[-1]
    if cols % 2 != 0:
        raise ValueError(f"Last dimension must be even for Q4 packing, got {cols}")
    qi = q_int.to(torch.uint8).reshape(-1, cols // 2, 2)
    packed = (qi[:, :, 0] | (qi[:, :, 1] << 4)).contiguous()
    return packed.view(*orig_shape[:-1], cols // 2)


def unpack_q4(packed: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `pack_q4`: unpacks `uint8` nibbles into `{0..15}` uint8 tensor."""
    orig_shape = packed.shape
    cols2 = orig_shape[-1]
    p = packed.to(torch.int32).reshape(-1, cols2)
    q0 = p & 0xF
    q1 = (p >> 4) & 0xF
    unpacked = torch.stack([q0, q1], dim=-1).reshape(-1, cols2 * 2).to(torch.uint8)
    return unpacked.view(*orig_shape[:-1], cols2 * 2)


# 16-level symmetric Lloyd-Max optimal codebook for N(0, 1) (Max 1960):
# Matches Haar-orthogonal / Gaussianized OGW factor distributions with ~16% lower MSE than
# uniform 4-bit at identical 4.0-bit nibble + FP16 group-scale storage (4.25 bpp at g=64).
_CSQ_Q4_LM16_CENTROIDS = (
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326,
)
_LM16_CACHE: Dict[str, torch.Tensor] = {}


def _get_lm16_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _LM16_CACHE:
        _LM16_CACHE[key] = torch.tensor(_CSQ_Q4_LM16_CENTROIDS, device=device, dtype=torch.float32)
    return _LM16_CACHE[key]


@torch.no_grad()
def quantize_csq_q4(
    tensor: torch.Tensor,
    group_size: int = 64,
    codebook: str = "lloyd_max",
    clip_ratios: Optional[Tuple[float, ...]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric 4-bit groupwise CSQ-Q4 quantization with MSE-optimal per-group scale search.

    Codebooks (both pack into identical `uint8` 4-bit nibbles + FP16 group scales):
      - `"lloyd_max"` (default): 16-level Gaussian-optimal Lloyd-Max codebook.
      - `"uniform"`: 16-level symmetric mid-riser grid `{-7.5, ..., +7.5}`.
    Effective storage: `4.0 + 16.0 / eff_group_size` bits/param (4.25 bpp at `g=64`).
    """
    orig_shape = tensor.shape
    rows = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    cols = orig_shape[-1]
    if cols % 2 != 0:
        raise ValueError(f"Last dim must be even for CSQ-Q4, got shape {orig_shape}")
    eff_g = choose_q4_group_size(cols, group_size)
    wf = tensor.detach().float().reshape(rows, cols // eff_g, eff_g)

    if codebook == "lloyd_max":
        lut = _get_lm16_lut(wf.device)
        ratios = clip_ratios if clip_ratios is not None else (0.86, 0.92, 0.97, 1.00, 1.05, 1.12)
        rms = wf.pow(2).mean(dim=-1).sqrt().clamp(min=1e-7)
        best_s = rms
        best_mse = torch.full_like(best_s, float("inf"))
        for ratio in ratios:
            sc = (rms * ratio).clamp(min=1e-7)
            sc_fp16 = sc.to(torch.float16).float().clamp(min=1e-7)
            wn = wf / sc_fp16.unsqueeze(-1)
            q_idx = (wn.unsqueeze(-1) - lut.view(1, 1, 1, 16)).abs().argmin(dim=-1)
            recon = lut[q_idx] * sc_fp16.unsqueeze(-1)
            mse = (wf - recon).pow(2).mean(dim=-1)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_s = torch.where(better, sc, best_s)

        s_fp16 = best_s.to(torch.float16).contiguous()
        sc_eff = s_fp16.float().clamp(min=1e-7).unsqueeze(-1)
        q_int = (
            ((wf / sc_eff).unsqueeze(-1) - lut.view(1, 1, 1, 16))
            .abs()
            .argmin(dim=-1)
            .to(torch.uint8)
            .reshape(rows, cols)
        )
        q_packed = pack_q4(q_int).contiguous()
        return q_packed, s_fp16, eff_g

    if codebook == "uniform":
        ratios = clip_ratios if clip_ratios is not None else (0.86, 0.90, 0.94, 0.97, 1.00)
        max_abs = wf.abs().amax(dim=-1).clamp(min=1e-7)
        best_s = max_abs / 7.5
        best_mse = torch.full_like(best_s, float("inf"))
        for ratio in ratios:
            sc = (max_abs * ratio / 7.5).clamp(min=1e-7)
            sc_fp16 = sc.to(torch.float16).float().clamp(min=1e-7)
            q_try = torch.clamp(torch.round(wf / sc_fp16.unsqueeze(-1) + 7.5), 0.0, 15.0)
            recon = (q_try - 7.5) * sc_fp16.unsqueeze(-1)
            mse = (wf - recon).pow(2).mean(dim=-1)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_s = torch.where(better, sc, best_s)

        s_fp16 = best_s.to(torch.float16).contiguous()
        sc_eff = s_fp16.float().clamp(min=1e-7).unsqueeze(-1)
        q_int = torch.clamp(torch.round(wf / sc_eff + 7.5), 0.0, 15.0).to(torch.uint8).reshape(rows, cols)
        q_packed = pack_q4(q_int).contiguous()
        return q_packed, s_fp16, eff_g

    raise ValueError(f"Unsupported CSQ-Q4 codebook={codebook!r}; expected 'lloyd_max' or 'uniform'.")


def dequantize_csq_q4(
    q_packed: torch.Tensor,
    s_fp16: torch.Tensor,
    orig_shape: Tuple[int, ...],
    group_size: int,
    out_dtype: torch.dtype = torch.float32,
    codebook: str = "lloyd_max",
) -> torch.Tensor:
    """Exact dequantization from bit-packed `uint8` CSQ-Q4 nibbles + FP16 group scales."""
    rows = q_packed.shape[0]
    cols = q_packed.shape[1] * 2
    q_u8 = unpack_q4(q_packed)
    if codebook == "lloyd_max":
        lut = _get_lm16_lut(q_packed.device)
        vals = lut[q_u8.long()].reshape(rows, cols // group_size, group_size)
    elif codebook == "uniform":
        vals = q_u8.float().reshape(rows, cols // group_size, group_size) - 7.5
    else:
        raise ValueError(f"Unsupported CSQ-Q4 codebook={codebook!r}")
    recon = (vals * s_fp16.float().unsqueeze(-1)).reshape(orig_shape)
    return recon.to(dtype=out_dtype)


def _tensor_cos_and_rel_l2(ref: torch.Tensor, approx: torch.Tensor) -> Tuple[float, float]:
    a = ref.detach().float().reshape(-1)
    b = approx.detach().float().reshape(-1)
    denom = float(a.norm().item() * b.norm().item())
    cos = float(torch.dot(a, b).item() / max(denom, 1e-12))
    rel_l2 = float((a - b).norm().item() / max(float(a.norm().item()), 1e-12))
    return cos, rel_l2


# =============================================================================
# 4. OGW2DLinear: Multi-Branch Full-Rank 2D Operator (+ SRAM-Fused + CSQ-Q4)
# =============================================================================

class OGW2DLinear(nn.Module):
    """Multi-Branch (`K >= 1`) Full-Rank 2D Geometric Tensor-Folded Linear Operator.

    Factorizes virtual `[out_features, in_features]` into `K` parallel 2-hop branches:
      - `w0`: `[K, N0, K0, K1]` (Hop 0: per-k1 orthogonal K0 -> N0)
      - `w1`: `[K, N0, K1, N1]` (Hop 1: per-n0 orthogonal K1 -> N1)

    Properties:
      - Strictly full rank (`rank(W_virt) == min(in_features, out_features)`) even at `K = 1`.
      - Variance-preserving orthogonal per-fiber QR init (`init_std_ratio ~= 1.0`).
      - Dispatches to SRAM-Fused Triton on CUDA (when `16 <= K1, N1 <= 64` are powers of 2
        and Triton is installed) and exact FP32-accumulated PyTorch `einsum` on CPU or
        arbitrary non-power-of-2 shapes.
      - Supports in-place post-training `CSQ-Q4` bit-packed quantization (`OGW x Q4`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        in_shape: Optional[Tuple[int, int]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
        num_branches: int = 1,
        bias: bool = False,
        init_scale: float = 1.0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_shape = tuple(int(v) for v in (in_shape if in_shape is not None else choose_ogw2d_shape(self.in_features)))
        self.out_shape = tuple(int(v) for v in (out_shape if out_shape is not None else choose_ogw2d_shape(self.out_features)))
        if len(self.in_shape) != 2 or len(self.out_shape) != 2:
            raise ValueError("in_shape and out_shape must be 2-tuples.")
        K0, K1 = self.in_shape
        N0, N1 = self.out_shape
        if K0 * K1 != self.in_features:
            raise ValueError(f"in_shape {self.in_shape} != {self.in_features}")
        if N0 * N1 != self.out_features:
            raise ValueError(f"out_shape {self.out_shape} != {self.out_features}")
        if int(num_branches) < 1:
            raise ValueError(f"num_branches must be >= 1, got {num_branches}")
        self.num_branches = int(num_branches)
        self.init_scale = float(init_scale)
        self.use_triton = bool(use_triton)

        self.w0_shape = (self.num_branches, N0, K0, K1)
        self.w1_shape = (self.num_branches, N0, K1, N1)
        self.w0: Optional[nn.Parameter] = nn.Parameter(torch.empty(self.w0_shape, dtype=torch.float32))
        self.w1: Optional[nn.Parameter] = nn.Parameter(torch.empty(self.w1_shape, dtype=torch.float32))
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.is_q4: bool = False
        self.q4_w0_group_size: int = 0
        self.q4_w1_group_size: int = 0
        self.q4_codebook: str = "lloyd_max"
        self.register_buffer("w0_q4", None, persistent=True)
        self.register_buffer("w0_s16", None, persistent=True)
        self.register_buffer("w1_q4", None, persistent=True)
        self.register_buffer("w1_s16", None, persistent=True)

        self._init_orthogonal()

    def _init_orthogonal(self) -> None:
        assert self.w0 is not None and self.w1 is not None
        K_br, N0, K0, K1 = self.w0.shape
        N1 = self.w1.shape[3]
        with torch.no_grad():
            gain0 = math.sqrt(float(N0) / float(K0)) if N0 > K0 else 1.0
            gain1 = (math.sqrt(float(N1) / float(K1)) if N1 > K1 else 1.0) * (
                self.init_scale / math.sqrt(float(K_br))
            )
            for b in range(K_br):
                raw0 = torch.randn((K1, max(K0, N0), min(K0, N0)), dtype=torch.float32)
                q0, r0 = torch.linalg.qr(raw0, mode="reduced")
                s0 = torch.sign(torch.diagonal(r0, dim1=-2, dim2=-1))
                q0 = q0 * torch.where(s0 == 0, torch.ones_like(s0), s0).unsqueeze(-2)
                if K0 == N0:
                    # Sample from SO(K0) (det = +1) so multi-branch K=2 sums never hit
                    # the forced lambda=-1 zero singular value of det(O_0^T O_1) = -1 in O(2m).
                    det0 = torch.linalg.det(q0)
                    neg0 = (det0 < 0).view(-1, 1)
                    q0[:, :, 0] = torch.where(neg0, -q0[:, :, 0], q0[:, :, 0])
                w0_k1_k0_n0 = (q0 if K0 >= N0 else q0.transpose(-1, -2)) * gain0
                self.w0[b].copy_(w0_k1_k0_n0.permute(2, 1, 0).contiguous())

                raw1 = torch.randn((N0, max(K1, N1), min(K1, N1)), dtype=torch.float32)
                q1, r1 = torch.linalg.qr(raw1, mode="reduced")
                s1 = torch.sign(torch.diagonal(r1, dim1=-2, dim2=-1))
                q1 = q1 * torch.where(s1 == 0, torch.ones_like(s1), s1).unsqueeze(-2)
                if K1 == N1:
                    det1 = torch.linalg.det(q1)
                    neg1 = (det1 < 0).view(-1, 1)
                    q1[:, :, 0] = torch.where(neg1, -q1[:, :, 0], q1[:, :, 0])
                self.w1[b].copy_((q1 if K1 >= N1 else q1.transpose(-1, -2)) * gain1)

    def _can_use_triton(self, x: torch.Tensor) -> bool:
        _, K1 = self.in_shape
        _, N1 = self.out_shape
        return self.use_triton and _is_triton_ogw2d_eligible(K1, N1, x)

    def _get_factors(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_q4:
            assert self.w0_q4 is not None and self.w0_s16 is not None
            assert self.w1_q4 is not None and self.w1_s16 is not None
            w0_f = dequantize_csq_q4(
                self.w0_q4, self.w0_s16, self.w0_shape, self.q4_w0_group_size, out_dtype=dtype, codebook=self.q4_codebook
            )
            w1_f = dequantize_csq_q4(
                self.w1_q4, self.w1_s16, self.w1_shape, self.q4_w1_group_size, out_dtype=dtype, codebook=self.q4_codebook
            )
            return w0_f, w1_f
        assert self.w0 is not None and self.w1 is not None
        return self.w0, self.w1

    def forward_pytorch_ref(self, x: torch.Tensor, fuse_silu: bool = False) -> torch.Tensor:
        """Exact FP32-accumulated PyTorch reference forward (CPU and parity tests)."""
        orig_shape = x.shape[:-1]
        K0, K1 = self.in_shape
        N0, N1 = self.out_shape
        M = math.prod(orig_shape) if orig_shape else 1
        x_3d = x.reshape(M, K0, K1).float()
        w0_all, w1_all = self._get_factors(torch.float32)
        w0_f = w0_all.float()
        w1_f = w1_all.float()

        y_acc = torch.zeros((M, N0, N1), device=x.device, dtype=torch.float32)
        for b in range(self.num_branches):
            v = torch.einsum("mjk,njk->mnk", x_3d, w0_f[b])
            y_acc = y_acc + torch.einsum("mnk,nkl->mnl", v, w1_f[b])
        y = y_acc.reshape(M, N0 * N1)
        if self.bias is not None:
            y = y + self.bias.float().unsqueeze(0)
        if fuse_silu:
            y = F.silu(y)
        return y.to(dtype=x.dtype).view(*orig_shape, N0 * N1)

    def forward(self, x: torch.Tensor, fuse_silu: bool = False) -> torch.Tensor:
        if self._can_use_triton(x):
            w0_all, w1_all = self._get_factors(x.dtype)
            if self.num_branches == 1:
                return _OGW2DFusedFn.apply(x, w0_all[0], w1_all[0], self.bias, fuse_silu)
            y_acc = _OGW2DFusedFn.apply(x, w0_all[0], w1_all[0], self.bias, False)
            for b in range(1, self.num_branches):
                y_acc = y_acc + _OGW2DFusedFn.apply(x, w0_all[b], w1_all[b], None, False)
            if fuse_silu:
                y_acc = F.silu(y_acc)
            return y_acc
        return self.forward_pytorch_ref(x, fuse_silu=fuse_silu)

    @torch.no_grad()
    def quantize_csq_q4_(self, group_size: int = 64, codebook: str = "lloyd_max") -> Dict[str, Any]:
        """Convert float `w0, w1` in-place to real bit-packed `CSQ-Q4` (`uint8` + FP16 scale)."""
        if self.is_q4:
            raise RuntimeError("OGW2DLinear is already CSQ-Q4 quantized.")
        assert self.w0 is not None and self.w1 is not None

        w0_ref = self.w0.detach().float()
        w1_ref = self.w1.detach().float()
        K_br, N0, K0, K1 = self.w0_shape
        N1 = self.w1_shape[3]

        w0_mat = w0_ref.reshape(K_br * N0, K0 * K1)
        w1_mat = w1_ref.reshape(K_br * N0, K1 * N1)

        w0_q4, w0_s16, g0 = quantize_csq_q4(w0_mat, group_size=group_size, codebook=codebook)
        w1_q4, w1_s16, g1 = quantize_csq_q4(w1_mat, group_size=group_size, codebook=codebook)

        w0_rec = dequantize_csq_q4(w0_q4, w0_s16, self.w0_shape, g0, out_dtype=torch.float32, codebook=codebook)
        w1_rec = dequantize_csq_q4(w1_q4, w1_s16, self.w1_shape, g1, out_dtype=torch.float32, codebook=codebook)

        w0_cos, w0_rel = _tensor_cos_and_rel_l2(w0_ref, w0_rec)
        w1_cos, w1_rel = _tensor_cos_and_rel_l2(w1_ref, w1_rec)

        fp16_factor_bytes = (w0_ref.numel() + w1_ref.numel()) * 2
        q4_factor_bytes = (
            w0_q4.numel() * w0_q4.element_size()
            + w0_s16.numel() * w0_s16.element_size()
            + w1_q4.numel() * w1_q4.element_size()
            + w1_s16.numel() * w1_s16.element_size()
        )
        dense_fp16_bytes = self.in_features * self.out_features * 2

        self.register_parameter("w0", None)
        self.register_parameter("w1", None)
        self.w0_q4 = w0_q4
        self.w0_s16 = w0_s16
        self.w1_q4 = w1_q4
        self.w1_s16 = w1_s16
        self.q4_w0_group_size = g0
        self.q4_w1_group_size = g1
        self.q4_codebook = codebook
        self.is_q4 = True

        total_factor_elems = w0_ref.numel() + w1_ref.numel()
        return {
            "w0_cos": round(w0_cos, 6),
            "w1_cos": round(w1_cos, 6),
            "min_factor_cos": round(min(w0_cos, w1_cos), 6),
            "w0_rel_l2": round(w0_rel, 6),
            "w1_rel_l2": round(w1_rel, 6),
            "max_factor_rel_l2": round(max(w0_rel, w1_rel), 6),
            "g0": g0,
            "g1": g1,
            "effective_bpp": round(8.0 * q4_factor_bytes / max(1, total_factor_elems), 4),
            "ogw_fp16_bytes": int(fp16_factor_bytes),
            "ogw_q4_bytes": int(q4_factor_bytes),
            "dense_fp16_bytes": int(dense_fp16_bytes),
            "q4_compression_vs_ogw_fp16_x": round(fp16_factor_bytes / max(1, q4_factor_bytes), 3),
            "ogw_compression_vs_dense_x": round(dense_fp16_bytes / max(1, fp16_factor_bytes), 3),
            "multiplicative_total_compression_vs_dense_fp16_x": round(dense_fp16_bytes / max(1, q4_factor_bytes), 3),
        }

    def virtual_dense_params(self) -> int:
        return self.in_features * self.out_features + (self.out_features if self.bias is not None else 0)

    def actual_params(self) -> int:
        n_factors = math.prod(self.w0_shape) + math.prod(self.w1_shape)
        return n_factors + (self.out_features if self.bias is not None else 0)

    def memory_bytes(self) -> int:
        total = 0
        for p in self.parameters(recurse=False):
            total += p.numel() * p.element_size()
        for b in self.buffers(recurse=False):
            if b is not None:
                total += b.numel() * b.element_size()
        return total

    def compression_ratio(self) -> float:
        return float(self.virtual_dense_params()) / max(1.0, float(self.actual_params()))

    @torch.no_grad()
    def materialize_dense_for_test(self) -> torch.Tensor:
        """Small-D unit test helper: materializes W_virt [out_features, in_features]."""
        dev = self.w0.device if self.w0 is not None else self.w0_q4.device  # type: ignore[union-attr]
        eye = torch.eye(self.in_features, device=dev, dtype=torch.float32)
        y = self.forward_pytorch_ref(eye)
        if self.bias is not None:
            y = y - self.bias.float().unsqueeze(0)
        return y.T.contiguous()


# =============================================================================
# 5. OGWMultiDimLinear (N-D Hypercube) + 2D-RHT / 3D / 4D Subclasses
# =============================================================================

class OGWMultiDimLinear(nn.Module):
    """Matrix-Free N-Dimensional Geometric Linear Operator (`y = G_theta(x)`).

    Folds `in_features` into `in_shape = (k_0, ..., k_{m-1})` and applies fiber-varying
    orthogonal local matrices along each axis `j = 0..m-1` to `out_shape = (n_0, ..., n_{m-1})`,
    optionally interleaved with fixed orthogonal Walsh-Hadamard (RHT) mixing and learnable
    output diagonal modulation. Never materializes a dense `[out_features, in_features]` matrix.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        in_shape: Optional[Sequence[int]] = None,
        out_shape: Optional[Sequence[int]] = None,
        ndim: int = 3,
        n_paths: int = 1,
        use_rht: bool = True,
        bias: bool = False,
        use_triton_eval: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_shape = tuple(in_shape) if in_shape is not None else factorize_dims(self.in_features, ndim)
        self.out_shape = tuple(out_shape) if out_shape is not None else factorize_dims(self.out_features, ndim)
        if len(self.in_shape) != len(self.out_shape):
            raise ValueError("in_shape and out_shape must have equal ndim.")
        if math.prod(self.in_shape) != self.in_features:
            raise ValueError(f"prod(in_shape)={math.prod(self.in_shape)} != in_features={self.in_features}")
        if math.prod(self.out_shape) != self.out_features:
            raise ValueError(f"prod(out_shape)={math.prod(self.out_shape)} != out_features={self.out_features}")
        self.ndim = len(self.in_shape)
        self.n_paths = int(n_paths)
        self.use_rht = bool(use_rht)
        self.use_triton_eval = bool(use_triton_eval)

        self.paths = nn.ModuleList()
        for _ in range(self.n_paths):
            axes_params = nn.ParameterList()
            cur_dims = list(self.in_shape)
            for j in range(self.ndim):
                k_j = self.in_shape[j]
                n_j = self.out_shape[j]
                f_j = math.prod(cur_dims) // k_j
                w_j = nn.Parameter(torch.empty((f_j, k_j, n_j), dtype=torch.float32))
                gain = math.sqrt(float(n_j) / float(k_j)) if n_j > k_j else 1.0
                if j == self.ndim - 1:
                    gain = gain / math.sqrt(float(self.n_paths))
                with torch.no_grad():
                    raw = torch.randn((f_j, max(k_j, n_j), min(k_j, n_j)), dtype=torch.float32)
                    q, r = torch.linalg.qr(raw, mode="reduced")
                    diag_sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
                    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
                    q = q * diag_sign.unsqueeze(-2)
                    if k_j == n_j:
                        det_q = torch.linalg.det(q)
                        neg_q = (det_q < 0).view(-1, 1)
                        q[:, :, 0] = torch.where(neg_q, -q[:, :, 0], q[:, :, 0])
                    if k_j >= n_j:
                        w_j.copy_(q * gain)
                    else:
                        w_j.copy_(q.transpose(-1, -2) * gain)
                axes_params.append(w_j)
                cur_dims[j] = n_j
            mod = nn.Module()
            mod.axes = axes_params
            mod.diag_scale = nn.Parameter(torch.ones((self.out_features,), dtype=torch.float32))
            self.paths.append(mod)

        if self.use_rht:
            gen = torch.Generator(device="cpu").manual_seed(20261207 + self.in_features * 31 + self.out_features)
            for p_idx in range(self.n_paths):
                for j in range(self.ndim - 1):
                    dims_after = list(self.out_shape[: j + 1]) + list(self.in_shape[j + 1 :])
                    n_tot = math.prod(dims_after)
                    s_vec = (2 * torch.randint(0, 2, (n_tot,), generator=gen, dtype=torch.int8) - 1).float()
                    self.register_buffer(f"rht_sign_{p_idx}_{j}", s_vec, persistent=True)

        if bias:
            self.bias = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def virtual_dense_params(self) -> int:
        return self.in_features * self.out_features

    def actual_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def compression_ratio(self) -> float:
        return float(self.virtual_dense_params()) / max(1.0, float(self.actual_params()))

    def _apply_axis(
        self,
        z: torch.Tensor,           # [M, d_0, ..., d_{m-1}]
        j: int,
        w_j: torch.Tensor,         # [F_j, k_j, n_j]
    ) -> torch.Tensor:
        M = z.shape[0]
        dims = list(z.shape[1:])
        k_j = dims[j]
        n_j = w_j.shape[2]
        perm = [0] + [1 + i for i in range(self.ndim) if i != j] + [1 + j]
        z_p = z.permute(perm).contiguous()
        F_j = math.prod(dims) // k_j
        z_3d = z_p.view(M, F_j, k_j)

        can_triton = (
            _HAS_TRITON
            and self.use_triton_eval
            and (not torch.is_grad_enabled())
            and z_3d.is_cuda
            and k_j >= 16
            and n_j >= 16
            and (k_j & (k_j - 1)) == 0
            and (n_j & (n_j - 1)) == 0
        )
        if can_triton:
            y_3d = ogw_fiber_matmul_triton(z_3d, w_j.to(dtype=z_3d.dtype))
        else:
            z_fm = z_3d.transpose(0, 1)  # [F_j, M, k_j]
            y_fm = torch.bmm(z_fm, w_j.to(dtype=z_fm.dtype))
            y_3d = y_fm.transpose(0, 1).contiguous()

        other_dims = [dims[i] for i in range(self.ndim) if i != j]
        y_p = y_3d.view(M, *other_dims, n_j)
        inv_perm = [0] * (self.ndim + 1)
        for new_pos, old_pos in enumerate(perm):
            inv_perm[old_pos] = new_pos
        return y_p.permute(inv_perm).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        M = math.prod(orig_shape) if orig_shape else 1
        x_2d = x.reshape(M, self.in_features)
        y_acc: Optional[torch.Tensor] = None

        for p_idx, path in enumerate(self.paths):
            z = x_2d.view(M, *self.in_shape)
            for j in range(self.ndim):
                z = self._apply_axis(z, j, path.axes[j])
                if self.use_rht and j < self.ndim - 1:
                    s_vec = getattr(self, f"rht_sign_{p_idx}_{j}").to(device=z.device, dtype=z.dtype)
                    cur_sh = z.shape
                    z = (z.reshape(M, -1) * s_vec.unsqueeze(0)).view(cur_sh)
                    n_j = cur_sh[1 + j]
                    if (n_j & (n_j - 1)) == 0:
                        H = get_hadamard(n_j, z.device, z.dtype)
                        z = torch.tensordot(z, H, dims=([1 + j], [0]))
                        if j < self.ndim - 1:
                            axes_back = list(range(1 + j)) + [self.ndim] + list(range(1 + j, self.ndim))
                            z = z.permute(axes_back).contiguous()
            y_p = z.reshape(M, self.out_features) * path.diag_scale.to(dtype=z.dtype).unsqueeze(0)
            y_acc = y_p if y_acc is None else (y_acc + y_p)

        assert y_acc is not None
        if self.bias is not None:
            y_acc = y_acc + self.bias.to(dtype=y_acc.dtype).unsqueeze(0)
        return y_acc.view(*orig_shape, self.out_features)

    @torch.no_grad()
    def materialize_dense_for_test(self) -> torch.Tensor:
        """Small-D unit test helper: materializes W_virt [out_features, in_features]."""
        eye = torch.eye(self.in_features, device=self.paths[0].axes[0].device, dtype=torch.float32)
        y = self.forward(eye)
        if self.bias is not None:
            y = y - self.bias.unsqueeze(0)
        return y.T.contiguous()


class OGW2DRHTLinear(OGWMultiDimLinear):
    """2D hypercube geometric operator with orthogonal Walsh-Hadamard (RHT) mixing."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        in_shape: Optional[Sequence[int]] = None,
        out_shape: Optional[Sequence[int]] = None,
        n_paths: int = 1,
        use_rht: bool = True,
        bias: bool = False,
        use_triton_eval: bool = True,
    ):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            in_shape=in_shape,
            out_shape=out_shape,
            ndim=2,
            n_paths=n_paths,
            use_rht=use_rht,
            bias=bias,
            use_triton_eval=use_triton_eval,
        )


class OGW3DLinear(OGWMultiDimLinear):
    """3D hypercube geometric linear operator (`O(3 * D^(4/3))` parameters, full rank)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        in_shape: Optional[Sequence[int]] = None,
        out_shape: Optional[Sequence[int]] = None,
        n_paths: int = 1,
        use_rht: bool = True,
        bias: bool = False,
        use_triton_eval: bool = True,
    ):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            in_shape=in_shape,
            out_shape=out_shape,
            ndim=3,
            n_paths=n_paths,
            use_rht=use_rht,
            bias=bias,
            use_triton_eval=use_triton_eval,
        )


class OGW4DLinear(OGWMultiDimLinear):
    """4D hypercube geometric linear operator (`O(4 * D^(5/4))` parameters, full rank)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        in_shape: Optional[Sequence[int]] = None,
        out_shape: Optional[Sequence[int]] = None,
        n_paths: int = 1,
        use_rht: bool = True,
        bias: bool = False,
        use_triton_eval: bool = True,
    ):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            in_shape=in_shape,
            out_shape=out_shape,
            ndim=4,
            n_paths=n_paths,
            use_rht=use_rht,
            bias=bias,
            use_triton_eval=use_triton_eval,
        )


# =============================================================================
# 6. Standard Low-Rank Iso-Byte Baseline (`LowRankLinear`)
# =============================================================================

class LowRankLinear(nn.Module):
    """Standard factorized low-rank linear layer `y = (x @ V^T) @ U^T` for iso-byte A/B."""

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(float(in_features)))
        nn.init.normal_(self.up.weight, std=1.0 / math.sqrt(float(rank)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


__all__ = [
    "get_hadamard",
    "factorize_dims",
    "ogw_fiber_matmul_triton",
    "choose_ogw2d_shape",
    "choose_q4_group_size",
    "pack_q4",
    "unpack_q4",
    "quantize_csq_q4",
    "dequantize_csq_q4",
    "OGW2DLinear",
    "OGWMultiDimLinear",
    "OGW2DRHTLinear",
    "OGW3DLinear",
    "OGW4DLinear",
    "LowRankLinear",
]
