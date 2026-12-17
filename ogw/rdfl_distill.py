"""
OGW-RDFL Distillation & Resident-8GB Inference Engine (`ogw.rdfl_distill`).

Portable PyTorch (+ optional SRAM-Fused Triton CUDA) language model and teacher->student
distillation engine combining:
  1. `OGW2DLinear` (from `ogw.kernels`): Multi-branch (`K >= 1`) full-rank 2D geometric
     linear operators with orthogonal per-fiber QR initialization and SRAM-Fused Triton CUDA
     dispatch / exact PyTorch CPU fallback.
  2. `RDFL` Recurrent Looped Depth (`R = 1..8`): Weight-shared physical Transformer stack
     iterated `R` times with continuous sinusoidal + learned step embeddings, input-anchor
     residual injection, residual RMSNorm, gated recurrent merge, and an exact `O(1)`
     Attention-Sink + Sliding-Window KV-cache (`O1KVCache`) for autoregressive `step()`.
  3. Post-Training `CSQ-Q4` bit-packed 4-bit quantization (`OGW x Q4`) via
     `model.quantize_ogw_csq_q4_()`.
  4. `OGWRDFLDistiller` & `distill_step`: Temperature-scaled KL divergence
     (`T^2 * KL(p_teacher || p_student)`) + cosine hidden-state alignment + CE grounding,
     consuming live teacher callables, dense teacher logits, or sparse Top-K harvests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .kernels import (
    OGW2DLinear,
    choose_ogw2d_shape,
    choose_q4_group_size,
    dequantize_csq_q4,
    pack_q4,
    quantize_csq_q4,
    unpack_q4,
)
from .triton_fused import _HAS_TRITON


# =============================================================================
# 1. Core Building Blocks: RMSNorm, RoPE, Exact O(1) KV-Cache, OGW Attention/MLP
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def apply_rope(
    x: torch.Tensor,          # [B, H, T, D_h]
    positions: torch.Tensor,  # [T] int64
    theta: float = 10000.0,
) -> torch.Tensor:
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half))
    )
    angles = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half : 2 * half]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    if 2 * half < head_dim:
        out = torch.cat([out1, out2, xf[..., 2 * half :]], dim=-1)
    else:
        out = torch.cat([out1, out2], dim=-1)
    return out.to(dtype=x.dtype)


def build_sink_window_causal_mask(
    seq_len: int,
    sink_tokens: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean causal mask `[T, T]` matching `O1KVCache` exact sink + sliding-window visibility."""
    q_idx = torch.arange(seq_len, device=device)[:, None]
    k_idx = torch.arange(seq_len, device=device)[None, :]
    return (k_idx <= q_idx) & ((k_idx < sink_tokens) | ((q_idx - k_idx) < window_size))


class O1KVCache:
    """Strict O(1)-VRAM Attention-Sink + Ring Sliding-Window KV-Cache for RDFL Looped Decode.

    Pre-allocates fixed `[B, H_kv, sink_tokens + window_size, head_dim]` buffers per virtual
    layer (`v = r * n_base_layers + l`). Memory never grows beyond `capacity` for any decode length.
    """

    def __init__(
        self,
        num_virtual_layers: int,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        sink_tokens: int = 4,
        window_size: int = 2048,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        assert num_virtual_layers >= 1 and batch_size >= 1 and sink_tokens >= 0 and window_size >= 1
        self.num_virtual_layers = int(num_virtual_layers)
        self.batch_size = int(batch_size)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.sink_tokens = int(sink_tokens)
        self.window_size = int(window_size)
        self.capacity = self.sink_tokens + self.window_size
        self.device = device
        self.dtype = dtype

        self.k: List[torch.Tensor] = [
            torch.zeros((self.batch_size, self.n_kv_heads, self.capacity, self.head_dim), device=device, dtype=dtype)
            for _ in range(self.num_virtual_layers)
        ]
        self.v: List[torch.Tensor] = [
            torch.zeros((self.batch_size, self.n_kv_heads, self.capacity, self.head_dim), device=device, dtype=dtype)
            for _ in range(self.num_virtual_layers)
        ]
        self.layer_pos: List[int] = [0] * self.num_virtual_layers

    @property
    def seq_pos(self) -> int:
        return self.layer_pos[0]

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k) + sum(t.numel() * t.element_size() for t in self.v)

    def update_and_get(
        self,
        layer_idx: int,
        k_new: torch.Tensor,  # [B, H_kv, 1, D_h]
        v_new: torch.Tensor,  # [B, H_kv, 1, D_h]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = self.layer_pos[layer_idx]
        if t < self.capacity:
            slot = t
            valid_len = t + 1
        else:
            slot = self.sink_tokens + ((t - self.sink_tokens) % self.window_size)
            valid_len = self.capacity
        self.k[layer_idx][:, :, slot : slot + 1, :] = k_new.to(dtype=self.dtype)
        self.v[layer_idx][:, :, slot : slot + 1, :] = v_new.to(dtype=self.dtype)
        self.layer_pos[layer_idx] = t + 1
        return self.k[layer_idx][:, :, :valid_len, :], self.v[layer_idx][:, :, :valid_len, :]


class OGWAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        num_branches: int = 1,
        rope_theta: float = 10000.0,
        init_out_scale: float = 1.0,
        use_triton: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.rope_theta = float(rope_theta)

        self.q_proj = OGW2DLinear(self.d_model, self.d_model, num_branches=num_branches, bias=False, use_triton=use_triton)
        self.k_proj = OGW2DLinear(self.d_model, self.kv_dim, num_branches=num_branches, bias=False, use_triton=use_triton)
        self.v_proj = OGW2DLinear(self.d_model, self.kv_dim, num_branches=num_branches, bias=False, use_triton=use_triton)
        self.o_proj = OGW2DLinear(
            self.d_model,
            self.d_model,
            num_branches=num_branches,
            bias=False,
            init_scale=init_out_scale,
            use_triton=use_triton,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Optional[O1KVCache] = None,
        layer_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, positions, theta=self.rope_theta)
        k = apply_rope(k, positions, theta=self.rope_theta)

        if kv_cache is not None:
            assert T == 1, f"step() with O1KVCache expects T=1, got T={T}"
            k_all, v_all = kv_cache.update_and_get(layer_idx, k, v)
        else:
            k_all, v_all = k, v

        if self.n_rep > 1:
            k_eff = k_all.repeat_interleave(self.n_rep, dim=1)
            v_eff = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_eff, v_eff = k_all, v_all

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q.float(), k_eff.float().transpose(-2, -1)) * scale
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask[None, None, :, :], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_eff.float()).to(dtype=x.dtype)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(attn_out)


class OGWSwiGLUMLP(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_mlp: int,
        num_branches: int = 1,
        init_out_scale: float = 1.0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.w_gate = OGW2DLinear(d_model, d_mlp, num_branches=num_branches, bias=False, use_triton=use_triton)
        self.w_up = OGW2DLinear(d_model, d_mlp, num_branches=num_branches, bias=False, use_triton=use_triton)
        self.w_down = OGW2DLinear(
            d_mlp,
            d_model,
            num_branches=num_branches,
            bias=False,
            init_scale=init_out_scale,
            use_triton=use_triton,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class OGWTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_mlp: int,
        num_branches: int = 1,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        init_out_scale: float = 1.0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.attn = OGWAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            num_branches=num_branches,
            rope_theta=rope_theta,
            init_out_scale=init_out_scale,
            use_triton=use_triton,
        )
        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = OGWSwiGLUMLP(
            d_model=d_model,
            d_mlp=d_mlp,
            num_branches=num_branches,
            init_out_scale=init_out_scale,
            use_triton=use_triton,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Optional[O1KVCache] = None,
        layer_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), positions=positions, kv_cache=kv_cache, layer_idx=layer_idx, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


# =============================================================================
# 2. RDFL Looped-Depth Step Modulator & Residual Gate (R = 1..8)
# =============================================================================

def make_sinusoidal_step_table(max_steps: int, dim: int) -> torch.Tensor:
    """Deterministic sinusoidal step encodings `[max_steps, dim]` for loop steps `r=0..max_steps-1`."""
    pos = torch.arange(max_steps, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    div = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(10000.0) / max(1, half)))
    angles = pos * div.unsqueeze(0)
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if emb.shape[1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[1]))
    return emb.contiguous()


class RDFLStepModulator(nn.Module):
    """Per-loop RDFL conditioning & gated recurrent merge."""

    def __init__(
        self,
        d_model: int,
        num_loops: int = 4,
        max_supported_loops: int = 8,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        assert 1 <= num_loops <= max_supported_loops
        self.d_model = int(d_model)
        self.num_loops = int(num_loops)
        self.max_supported_loops = int(max_supported_loops)

        d_step = min(128, max(32, d_model // 4))
        d_gate = min(128, max(32, d_model // 8))
        self.register_buffer("sin_table", make_sinusoidal_step_table(self.max_supported_loops, d_step), persistent=True)

        self.step_mlp_in = nn.Linear(d_step, d_step, bias=True)
        self.step_mlp_out = nn.Linear(d_step, 2 * d_model, bias=True)
        nn.init.normal_(self.step_mlp_out.weight, std=0.02)
        nn.init.zeros_(self.step_mlp_out.bias)

        self.step_emb = nn.Parameter(torch.randn((self.num_loops, d_model), dtype=torch.float32) * 0.02)
        self.anchor_gate = nn.Parameter(torch.full((d_model,), 0.2, dtype=torch.float32))

        self.loop_in_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.loop_gate_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.loop_gate_in = nn.Linear(d_model, d_gate, bias=False)
        self.loop_gate_out = nn.Linear(d_gate, d_model, bias=True)
        nn.init.normal_(self.loop_gate_out.weight, std=0.02)
        nn.init.zeros_(self.loop_gate_out.bias)

    def step_signals(self, r: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        assert 0 <= r < self.max_supported_loops, f"Loop index r={r} outside [0, {self.max_supported_loops})"
        sin_r = self.sin_table[r].to(dtype=self.step_mlp_in.weight.dtype)
        mod = self.step_mlp_out(F.silu(self.step_mlp_in(sin_r)))
        shift, gate_bias = mod.chunk(2, dim=-1)
        if r < self.num_loops:
            shift = shift + self.step_emb[r].to(dtype=shift.dtype)
        return shift.to(dtype=dtype), gate_bias.to(dtype=dtype)

    def prepare_input(self, h: torch.Tensor, x0: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        ag = self.anchor_gate.to(dtype=h.dtype)
        return self.loop_in_norm(h + ag * x0 + shift)

    def merge_output(
        self,
        h_prev: torch.Tensor,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        gate_bias: torch.Tensor,
    ) -> torch.Tensor:
        g_logits = self.loop_gate_out(F.silu(self.loop_gate_in(self.loop_gate_norm(h_out)))) + gate_bias
        gate = torch.sigmoid(g_logits.float()).to(dtype=h_prev.dtype)
        return h_prev + gate * (h_out - h_in)


# =============================================================================
# 3. Complete `OGWRDFLLM` Language Model Architecture
# =============================================================================

@dataclass
class OGWRDFLConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    d_mlp: int = 256
    n_base_layers: int = 2
    num_loops: int = 4
    max_supported_loops: int = 8
    num_branches: int = 2
    sink_tokens: int = 4
    window_size: int = 128
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    use_triton: bool = True


class OGWRDFLLM(nn.Module):
    """Full `OGW-RDFL` Autoregressive Language Model with `O(1)` KV-cache & `CSQ-Q4`."""

    def __init__(self, cfg: OGWRDFLConfig):
        super().__init__()
        assert 1 <= cfg.num_loops <= cfg.max_supported_loops
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        emb_init_std = 1.0 / math.sqrt(float(cfg.d_model))
        self.emb_scale = math.sqrt(float(cfg.d_model))
        nn.init.normal_(self.tok_emb.weight, std=emb_init_std)

        eff_layers = cfg.n_base_layers * cfg.num_loops
        init_out_scale = 1.0 / math.sqrt(float(max(1, 2 * eff_layers)))
        self.blocks = nn.ModuleList(
            [
                OGWTransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    d_mlp=cfg.d_mlp,
                    num_branches=cfg.num_branches,
                    rope_theta=cfg.rope_theta,
                    rms_norm_eps=cfg.rms_norm_eps,
                    init_out_scale=init_out_scale,
                    use_triton=cfg.use_triton,
                )
                for _ in range(cfg.n_base_layers)
            ]
        )
        self.rdfl = RDFLStepModulator(
            d_model=cfg.d_model,
            num_loops=cfg.num_loops,
            max_supported_loops=cfg.max_supported_loops,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=emb_init_std)

    def init_kv_cache(
        self,
        batch_size: int,
        num_loops: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> O1KVCache:
        R = self.cfg.num_loops if num_loops is None else int(num_loops)
        assert 1 <= R <= self.cfg.max_supported_loops
        dev = device if device is not None else self.tok_emb.weight.device
        dt = dtype if dtype is not None else self.tok_emb.weight.dtype
        return O1KVCache(
            num_virtual_layers=R * self.cfg.n_base_layers,
            batch_size=batch_size,
            n_kv_heads=self.cfg.n_kv_heads,
            head_dim=self.cfg.d_model // self.cfg.n_heads,
            sink_tokens=self.cfg.sink_tokens,
            window_size=self.cfg.window_size,
            device=dev,
            dtype=dt,
        )

    def _run_loop_iteration(
        self,
        h: torch.Tensor,
        x0: torch.Tensor,
        r: int,
        positions: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        shift, gate_bias = self.rdfl.step_signals(r, dtype=h.dtype)
        h_in = self.rdfl.prepare_input(h, x0, shift)
        h_cur = h_in
        for l_idx, blk in enumerate(self.blocks):
            v_idx = r * self.cfg.n_base_layers + l_idx
            h_cur = blk(h_cur, positions=positions, kv_cache=None, layer_idx=v_idx, attn_mask=attn_mask)
        return self.rdfl.merge_output(h, h_in, h_cur, gate_bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: Optional[int] = None,
        return_hidden: bool = False,
        grad_checkpoint_loops: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Full-sequence causal forward `[B, T]` using exact `O(1)` sink+window mask semantics."""
        R = self.cfg.num_loops if num_loops is None else int(num_loops)
        assert 1 <= R <= self.cfg.max_supported_loops
        B, T = input_ids.shape
        device = input_ids.device

        positions = torch.arange(T, device=device, dtype=torch.long)
        attn_mask = build_sink_window_causal_mask(
            seq_len=T,
            sink_tokens=self.cfg.sink_tokens,
            window_size=self.cfg.window_size,
            device=device,
        )

        x0 = self.tok_emb(input_ids) * self.emb_scale
        h = x0
        use_ckpt = bool(grad_checkpoint_loops and self.training and torch.is_grad_enabled())
        for r in range(R):
            if use_ckpt:
                h = _grad_checkpoint(
                    lambda h_arg, x0_arg, r_idx=r: self._run_loop_iteration(h_arg, x0_arg, r_idx, positions, attn_mask),
                    h,
                    x0,
                    use_reentrant=False,
                )
            else:
                h = self._run_loop_iteration(h, x0, r, positions, attn_mask)

        h_final = self.norm_f(h)
        logits = self.lm_head(h_final)
        if return_hidden:
            return logits, h_final
        return logits

    def step(
        self,
        token_ids: torch.Tensor,
        kv_cache: O1KVCache,
        num_loops: Optional[int] = None,
        return_hidden: bool = False,
    ) -> Union[Tuple[torch.Tensor, O1KVCache], Tuple[torch.Tensor, torch.Tensor, O1KVCache]]:
        """Autoregressive single-token decode `[B]` or `[B, 1]` with strict `O(1)` KV-cache."""
        R = self.cfg.num_loops if num_loops is None else int(num_loops)
        assert 1 <= R <= self.cfg.max_supported_loops
        assert kv_cache.num_virtual_layers == R * self.cfg.n_base_layers

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        assert token_ids.ndim == 2 and token_ids.shape[1] == 1, f"step expects [B] or [B, 1], got {token_ids.shape}"

        pos_val = kv_cache.seq_pos
        positions = torch.tensor([pos_val], device=token_ids.device, dtype=torch.long)

        x0 = self.tok_emb(token_ids) * self.emb_scale
        h = x0
        for r in range(R):
            shift, gate_bias = self.rdfl.step_signals(r, dtype=h.dtype)
            h_in = self.rdfl.prepare_input(h, x0, shift)
            h_cur = h_in
            for l_idx, blk in enumerate(self.blocks):
                v_idx = r * self.cfg.n_base_layers + l_idx
                h_cur = blk(h_cur, positions=positions, kv_cache=kv_cache, layer_idx=v_idx, attn_mask=None)
            h = self.rdfl.merge_output(h, h_in, h_cur, gate_bias)

        h_final = self.norm_f(h)
        logits = self.lm_head(h_final)
        if return_hidden:
            return logits, h_final, kv_cache
        return logits, kv_cache

    @torch.no_grad()
    def quantize_ogw_csq_q4_(self, group_size: int = 64, codebook: str = "lloyd_max") -> Dict[str, Any]:
        """Quantize every `OGW2DLinear` in the model to bit-packed `CSQ-Q4` in-place."""
        per_module: Dict[str, Dict[str, Any]] = {}
        all_cos: List[float] = []
        all_rel: List[float] = []
        tot_ogw_fp16 = 0
        tot_ogw_q4 = 0
        tot_dense_fp16 = 0

        for name, mod in self.named_modules():
            if isinstance(mod, OGW2DLinear):
                st = mod.quantize_csq_q4_(group_size=group_size, codebook=codebook)
                per_module[name] = st
                all_cos.extend([st["w0_cos"], st["w1_cos"]])
                all_rel.extend([st["w0_rel_l2"], st["w1_rel_l2"]])
                tot_ogw_fp16 += st["ogw_fp16_bytes"]
                tot_ogw_q4 += st["ogw_q4_bytes"]
                tot_dense_fp16 += st["dense_fp16_bytes"]

        virt_looped_dense_fp16 = tot_dense_fp16 * self.cfg.num_loops
        return {
            "num_ogw_layers_quantized": len(per_module),
            "mean_factor_cos": round(sum(all_cos) / max(1, len(all_cos)), 6),
            "worst_factor_cos": round(min(all_cos), 6) if all_cos else 1.0,
            "mean_factor_rel_l2": round(sum(all_rel) / max(1, len(all_rel)), 6),
            "worst_factor_rel_l2": round(max(all_rel), 6) if all_rel else 0.0,
            "total_ogw_fp16_bytes": int(tot_ogw_fp16),
            "total_ogw_q4_bytes": int(tot_ogw_q4),
            "physical_dense_fp16_bytes": int(tot_dense_fp16),
            "virtual_looped_dense_fp16_bytes": int(virt_looped_dense_fp16),
            "q4_compression_vs_ogw_fp16_x": round(tot_ogw_fp16 / max(1, tot_ogw_q4), 3),
            "physical_ogw_x_q4_compression_x": round(tot_dense_fp16 / max(1, tot_ogw_q4), 3),
            "virtual_ogw_x_rdfl_x_q4_compression_x": round(virt_looped_dense_fp16 / max(1, tot_ogw_q4), 3),
            "per_module": per_module,
        }

    def count_params_and_bytes(self) -> Dict[str, Any]:
        ogw_actual = 0
        ogw_virtual_phys = 0
        ogw_bytes = 0
        for mod in self.modules():
            if isinstance(mod, OGW2DLinear):
                ogw_actual += mod.actual_params()
                ogw_virtual_phys += mod.virtual_dense_params()
                ogw_bytes += mod.memory_bytes()

        seen_ptrs = set()
        total_param_bytes = 0
        total_param_count = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total_param_count += p.numel()
                total_param_bytes += p.numel() * p.element_size()

        total_buffer_bytes = 0
        for b in self.buffers():
            if b is not None:
                total_buffer_bytes += b.numel() * b.element_size()

        return {
            "trainable_param_count": int(total_param_count),
            "ogw_logical_param_count": int(ogw_actual),
            "ogw_virtual_physical_params": int(ogw_virtual_phys),
            "ogw_virtual_looped_params": int(ogw_virtual_phys * self.cfg.num_loops),
            "ogw_memory_bytes": int(ogw_bytes),
            "total_param_bytes": int(total_param_bytes),
            "total_buffer_bytes": int(total_buffer_bytes),
            "total_model_bytes": int(total_param_bytes + total_buffer_bytes),
        }


# =============================================================================
# 4. Teacher->Student Distillation Trainer (`distill_step` + Harvest Cache)
# =============================================================================

@dataclass
class DistillLossConfig:
    temperature: float = 2.0
    alpha_kl: float = 0.70
    alpha_cos: float = 0.20
    alpha_ce: float = 0.10
    ignore_index: int = -100
    max_grad_norm: float = 1.0


class OGWRDFLDistiller(nn.Module):
    """Holds optional teacher->student hidden-state alignment projector (`hidden_proj`)."""

    def __init__(
        self,
        student: OGWRDFLLM,
        teacher_hidden_dim: Optional[int] = None,
        loss_cfg: Optional[DistillLossConfig] = None,
    ):
        super().__init__()
        self.student = student
        self.loss_cfg = loss_cfg if loss_cfg is not None else DistillLossConfig()
        if teacher_hidden_dim is not None and int(teacher_hidden_dim) != student.cfg.d_model:
            self.hidden_proj: Optional[nn.Linear] = nn.Linear(
                student.cfg.d_model, int(teacher_hidden_dim), bias=False
            )
            nn.init.normal_(self.hidden_proj.weight, std=1.0 / math.sqrt(float(student.cfg.d_model)))
        else:
            self.hidden_proj = None


def distill_step(
    student: OGWRDFLLM,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    teacher_logits: Optional[torch.Tensor] = None,
    teacher_topk_ids: Optional[torch.Tensor] = None,
    teacher_topk_logits: Optional[torch.Tensor] = None,
    teacher_hidden: Optional[torch.Tensor] = None,
    teacher_fn: Optional[Callable[[torch.Tensor], Dict[str, torch.Tensor]]] = None,
    hidden_proj: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    loss_cfg: Optional[DistillLossConfig] = None,
    num_loops: Optional[int] = None,
    grad_checkpoint_loops: bool = False,
) -> Dict[str, Any]:
    """Single Teacher->Student distillation step:

        L = alpha_kl * (T^2 * KL(p_teacher || p_student))
          + alpha_cos * (1 - cos(h_s, h_t))
          + alpha_ce * CE
    """
    cfg = loss_cfg if loss_cfg is not None else DistillLossConfig()
    if teacher_fn is not None:
        with torch.no_grad():
            t_out = teacher_fn(input_ids)
        if teacher_logits is None and "logits" in t_out:
            teacher_logits = t_out["logits"]
        if teacher_topk_ids is None and "topk_ids" in t_out:
            teacher_topk_ids = t_out["topk_ids"]
        if teacher_topk_logits is None and "topk_logits" in t_out:
            teacher_topk_logits = t_out["topk_logits"]
        if teacher_hidden is None and "hidden" in t_out:
            teacher_hidden = t_out["hidden"]

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    student_logits, student_hidden = student(
        input_ids, num_loops=num_loops, return_hidden=True, grad_checkpoint_loops=grad_checkpoint_loops
    )
    valid_mask = target_ids != cfg.ignore_index
    if not bool(valid_mask.any().item()):
        raise ValueError("distill_step received zero valid (non-ignored) target tokens.")

    T_temp = float(cfg.temperature)
    vocab_size = student_logits.shape[-1]

    loss_ce = F.cross_entropy(
        student_logits.float().reshape(-1, vocab_size),
        target_ids.reshape(-1),
        ignore_index=cfg.ignore_index,
    )

    if teacher_logits is not None:
        s_scaled = student_logits.float() / T_temp
        t_scaled = teacher_logits.detach().float() / T_temp
        log_p_s = F.log_softmax(s_scaled, dim=-1)
        log_p_t = F.log_softmax(t_scaled, dim=-1)
        p_t = torch.exp(log_p_t)
        kl_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        loss_kl = (T_temp * T_temp) * kl_tok[valid_mask].mean()
        kl_mode = "dense"
    elif teacher_topk_ids is not None and teacher_topk_logits is not None:
        s_topk = student_logits.float().gather(dim=-1, index=teacher_topk_ids.long()) / T_temp
        t_topk = teacher_topk_logits.detach().float() / T_temp
        log_p_s = F.log_softmax(s_topk, dim=-1)
        log_p_t = F.log_softmax(t_topk, dim=-1)
        p_t = torch.exp(log_p_t)
        kl_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        loss_kl = (T_temp * T_temp) * kl_tok[valid_mask].mean()
        kl_mode = "sparse_topk"
    else:
        loss_kl = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        kl_mode = "none"

    if teacher_hidden is not None:
        h_s = hidden_proj(student_hidden) if hidden_proj is not None else student_hidden
        h_s_f = h_s.float()
        h_t_f = teacher_hidden.detach().float()
        assert h_s_f.shape == h_t_f.shape, (
            f"Hidden dim mismatch: student(proj)={h_s_f.shape} vs teacher={h_t_f.shape}; provide hidden_proj."
        )
        cos_tok = F.cosine_similarity(h_s_f, h_t_f, dim=-1, eps=1e-8)
        cos_valid = cos_tok[valid_mask]
        loss_cos = (1.0 - cos_valid).mean()
        hidden_cos_mean = float(cos_valid.mean().item())
        hidden_cos_min = float(cos_valid.min().item())
    else:
        loss_cos = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        hidden_cos_mean = None
        hidden_cos_min = None

    total_loss = cfg.alpha_kl * loss_kl + cfg.alpha_cos * loss_cos + cfg.alpha_ce * loss_ce

    grad_norm: Optional[float] = None
    if optimizer is not None:
        total_loss.backward()
        all_params = list(student.parameters()) + (list(hidden_proj.parameters()) if hidden_proj is not None else [])
        if cfg.max_grad_norm > 0.0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm).item())
        else:
            sq = sum(float(p.grad.float().pow(2).sum().item()) for p in all_params if p.grad is not None)
            grad_norm = math.sqrt(sq)
        optimizer.step()

    result: Dict[str, Any] = {
        "loss_total": float(total_loss.detach().item()),
        "loss_kl": float(loss_kl.detach().item()),
        "loss_cos": float(loss_cos.detach().item()),
        "loss_ce": float(loss_ce.detach().item()),
        "kl_mode": kl_mode,
        "hidden_cos_mean": hidden_cos_mean,
        "hidden_cos_min": hidden_cos_min,
        "grad_norm": grad_norm,
    }
    if optimizer is None:
        result["loss_tensor"] = total_loss
    return result


def save_teacher_harvest(
    path: Union[str, Path],
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_hidden: Optional[torch.Tensor] = None,
    topk: int = 64,
) -> Path:
    """Save compact Top-K teacher logits + FP16 hiddens to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    k = min(int(topk), teacher_logits.shape[-1])
    vals, idxs = torch.topk(teacher_logits.detach().float(), k=k, dim=-1)
    payload: Dict[str, Any] = {
        "input_ids": input_ids.detach().cpu().to(torch.int32),
        "target_ids": target_ids.detach().cpu().to(torch.int32),
        "teacher_topk_ids": idxs.cpu().to(torch.int32),
        "teacher_topk_logits": vals.cpu().to(torch.float16),
    }
    if teacher_hidden is not None:
        payload["teacher_hidden"] = teacher_hidden.detach().cpu().to(torch.float16)
    torch.save(payload, out_path)
    return out_path


def load_teacher_harvest(path: Union[str, Path], device: torch.device = torch.device("cpu")) -> Dict[str, torch.Tensor]:
    """Load harvested teacher batch back onto `device` safely (`weights_only=True`)."""
    raw = torch.load(Path(path), map_location=device, weights_only=True)
    out = {
        "input_ids": raw["input_ids"].to(device=device, dtype=torch.long),
        "target_ids": raw["target_ids"].to(device=device, dtype=torch.long),
        "teacher_topk_ids": raw["teacher_topk_ids"].to(device=device, dtype=torch.long),
        "teacher_topk_logits": raw["teacher_topk_logits"].to(device=device, dtype=torch.float32),
    }
    if "teacher_hidden" in raw:
        out["teacher_hidden"] = raw["teacher_hidden"].to(device=device, dtype=torch.float32)
    return out


# =============================================================================
# 5. Analytical `OGW x RDFL x Q4` Resident-8GB Sizing & Roofline Calculator
# =============================================================================

def _ogw2d_exact_counts(
    d_in: int,
    d_out: int,
    num_branches: int,
    q4_group_size: int = 64,
) -> Tuple[int, int, int, int]:
    """Exact `(virtual_dense_params, actual_ogw_params, ogw_q4_bytes, ogw_macs_per_tok)`."""
    K0, K1 = choose_ogw2d_shape(d_in)
    N0, N1 = choose_ogw2d_shape(d_out)
    virt = d_in * d_out
    n_w0 = num_branches * N0 * K0 * K1
    n_w1 = num_branches * N0 * K1 * N1
    actual = n_w0 + n_w1

    g0 = choose_q4_group_size(K0 * K1, q4_group_size)
    g1 = choose_q4_group_size(K1 * N1, q4_group_size)
    q4_b0 = (n_w0 // 2) + (n_w0 // g0) * 2
    q4_b1 = (n_w1 // 2) + (n_w1 // g1) * 2
    return virt, actual, q4_b0 + q4_b1, actual


def compute_resident_sizing_table(
    gpu_vram_gb: float = 8.0,
    gpu_bw_gb_s: float = 448.0,
    bw_efficiency: float = 0.65,
    gpu_fp16_tflops: float = 14.4,
    q4_group_size: int = 64,
) -> Dict[str, Any]:
    """Byte-level sizing, roofline decode speed, and training-cost boundary table
    for virtual 7B / 8B / 32B / 180B-equivalent `OGW-RDFL + CSQ-Q4` students on an 8 GB GPU.
    """
    specs = [
        {
            "name": "OGW-RDFL-7B-Virt",
            "reference_arch": "7B dense geometry (D=3584, 7 blocks x R=4 = 28 eff layers, K=4)",
            "d_model": 3584,
            "d_mlp": 18944,
            "n_heads": 28,
            "n_kv_heads": 4,
            "n_base_layers": 7,
            "num_loops": 4,
            "num_branches": 4,
            "vocab_size": 151936,
            "kv_capacity": 2052,
            "kv_dtype_bytes": 2,
            "workspace_mb": 250.0,
        },
        {
            "name": "OGW-RDFL-8B-Virt",
            "reference_arch": "8B-Virt profile (D=4096, 4 blocks x R=8 = 32 eff layers, K=2)",
            "d_model": 4096,
            "d_mlp": 14336,
            "n_heads": 32,
            "n_kv_heads": 8,
            "n_base_layers": 4,
            "num_loops": 8,
            "num_branches": 2,
            "vocab_size": 151936,
            "kv_capacity": 2052,
            "kv_dtype_bytes": 2,
            "workspace_mb": 250.0,
        },
        {
            "name": "OGW-RDFL-32B-Virt",
            "reference_arch": "32B dense geometry (D=5120, 16 blocks x R=4 = 64 eff layers, K=4)",
            "d_model": 5120,
            "d_mlp": 27648,
            "n_heads": 40,
            "n_kv_heads": 8,
            "n_base_layers": 16,
            "num_loops": 4,
            "num_branches": 4,
            "vocab_size": 151936,
            "kv_capacity": 2052,
            "kv_dtype_bytes": 2,
            "workspace_mb": 300.0,
        },
        {
            "name": "OGW-RDFL-180B-Virt",
            "reference_arch": "180B dense-equivalent virtual operator (D=12288, 15 blocks x R=8 = 120 eff layers, K=4)",
            "d_model": 12288,
            "d_mlp": 32768,
            "n_heads": 96,
            "n_kv_heads": 8,
            "n_base_layers": 15,
            "num_loops": 8,
            "num_branches": 4,
            "vocab_size": 151936,
            "kv_capacity": 2052,
            "kv_dtype_bytes": 2,
            "workspace_mb": 350.0,
        },
        {
            "name": "Pieridae180B-Distill-Resident",
            "reference_arch": "MoE-180B aligned vocab & width (V=248320, D=2560, 12 blocks x R=4 = 48 eff layers, K=4)",
            "d_model": 2560,
            "d_mlp": 10240,
            "n_heads": 20,
            "n_kv_heads": 4,
            "n_base_layers": 12,
            "num_loops": 4,
            "num_branches": 4,
            "vocab_size": 248320,
            "kv_capacity": 4100,
            "kv_dtype_bytes": 2,
            "workspace_mb": 250.0,
        },
    ]

    rows: List[Dict[str, Any]] = []
    eff_bw = gpu_bw_gb_s * bw_efficiency

    for s in specs:
        D = s["d_model"]
        D_ff = s["d_mlp"]
        H = s["n_heads"]
        H_kv = s["n_kv_heads"]
        D_h = D // H
        D_kv = H_kv * D_h
        L_phys = s["n_base_layers"]
        R = s["num_loops"]
        L_eff = L_phys * R
        K_br = s["num_branches"]
        V = s["vocab_size"]

        projs = [
            ("q_proj", D, D),
            ("k_proj", D, D_kv),
            ("v_proj", D, D_kv),
            ("o_proj", D, D),
            ("w_gate", D, D_ff),
            ("w_up", D, D_ff),
            ("w_down", D_ff, D),
        ]
        layer_virt = 0
        layer_act = 0
        layer_q4_b = 0
        layer_macs = 0
        for _, di, do in projs:
            v_p, a_p, q_b, macs = _ogw2d_exact_counts(di, do, K_br, q4_group_size=q4_group_size)
            layer_virt += v_p
            layer_act += a_p
            layer_q4_b += q_b
            layer_macs += macs

        backbone_virt_params = layer_virt * L_eff + (2 * D) * L_eff
        backbone_act_params = layer_act * L_phys + (2 * D) * L_phys
        backbone_fp16_bytes = backbone_act_params * 2
        backbone_q4_bytes = layer_q4_b * L_phys + (2 * D * 2) * L_phys

        d_step = min(128, max(32, D // 4))
        d_gate = min(128, max(32, D // 8))
        rdfl_params = (
            d_step * d_step + d_step
            + d_step * (2 * D) + 2 * D
            + R * D + D
            + 2 * D
            + D * d_gate + d_gate * D + D
            + D
        )
        rdfl_fp16_bytes = rdfl_params * 2

        embed_params = V * D
        embed_fp16_bytes = embed_params * 2
        lm_head_fp16_bytes = embed_fp16_bytes
        g_emb = choose_q4_group_size(D, q4_group_size)
        embed_q4_bytes = (embed_params // 2) + (embed_params // g_emb) * 2
        lm_head_q4_bytes = embed_q4_bytes

        kv_bytes = L_eff * 2 * H_kv * s["kv_capacity"] * D_h * s["kv_dtype_bytes"]
        ws_bytes = int(s["workspace_mb"] * 1e6)

        total_virt_params = backbone_virt_params + 2 * embed_params
        total_act_params = backbone_act_params + rdfl_params + 2 * embed_params
        dense_fp16_gb = (total_virt_params * 2) / 1e9

        all_in_vram_bytes = backbone_q4_bytes + rdfl_fp16_bytes + embed_q4_bytes + lm_head_q4_bytes + kv_bytes + ws_bytes
        mmap_embed_vram_bytes = backbone_q4_bytes + rdfl_fp16_bytes + lm_head_q4_bytes + kv_bytes + ws_bytes
        fp16_all_in_vram_bytes = backbone_fp16_bytes + rdfl_fp16_bytes + embed_fp16_bytes + lm_head_fp16_bytes + kv_bytes + ws_bytes
        fp16_mmap_embed_vram_bytes = backbone_fp16_bytes + rdfl_fp16_bytes + lm_head_fp16_bytes + kv_bytes + ws_bytes

        bytes_read_per_tok = R * (backbone_q4_bytes + rdfl_fp16_bytes) + lm_head_q4_bytes + kv_bytes
        bytes_read_per_tok_fp16 = R * (backbone_fp16_bytes + rdfl_fp16_bytes) + lm_head_fp16_bytes + kv_bytes
        flops_per_tok = 2.0 * (L_eff * layer_macs + V * D + L_eff * 2 * H * s["kv_capacity"] * D_h)
        t_bw_ms = (bytes_read_per_tok / (eff_bw * 1e9)) * 1000.0
        t_bw_fp16_ms = (bytes_read_per_tok_fp16 / (eff_bw * 1e9)) * 1000.0
        t_comp_ms = (flops_per_tok / (gpu_fp16_tflops * 0.50 * 1e12)) * 1000.0
        t_launch_ms = (L_eff * 10) * 0.015
        est_tok_ms = max(t_bw_ms, t_comp_ms) + t_launch_ms
        est_tok_s = 1000.0 / max(est_tok_ms, 1e-6)
        est_tok_fp16_ms = max(t_bw_fp16_ms, t_comp_ms) + t_launch_ms
        est_tok_fp16_s = 1000.0 / max(est_tok_fp16_ms, 1e-6)

        train_adamw_gb = (total_act_params * 16.0) / 1e9
        bb_rdfl_params = backbone_act_params + rdfl_params
        bb_fp32_adamw_gb = (bb_rdfl_params * 16.0) / 1e9
        bb_adafactor_or_8bit_gb = (bb_rdfl_params * 6.0) / 1e9
        lora64_head_params = 2 * 64 * (V + D)
        lora64_adamw_gb = (lora64_head_params * 16.0) / 1e9
        grad_ckpt_act_ws_gb = 1.25
        local_8gb_recipe_fp32_bb_gb = bb_fp32_adamw_gb + (lm_head_q4_bytes / 1e9) + lora64_adamw_gb + grad_ckpt_act_ws_gb
        local_8gb_recipe_8bit_bb_gb = bb_adafactor_or_8bit_gb + (lm_head_q4_bytes / 1e9) + lora64_adamw_gb + grad_ckpt_act_ws_gb
        tied_all_adafactor_gb = ((bb_rdfl_params + embed_params) * 6.0) / 1e9 + grad_ckpt_act_ws_gb
        train_8bit_adam_backbone_gb = (backbone_act_params * 8.0 + 2 * embed_params * 4.0) / 1e9

        fits_8gb_infer = (all_in_vram_bytes / 1e9) < 4.5
        fits_8gb_fp16_infer = (fp16_all_in_vram_bytes / 1e9) < 4.5
        fits_8gb_full_train = train_adamw_gb < 6.5
        fits_8gb_backbone_lora_distill = local_8gb_recipe_8bit_bb_gb < 6.2
        fits_8gb_tied_adafactor = tied_all_adafactor_gb < 6.2

        rows.append(
            {
                "name": s["name"],
                "reference_arch": s["reference_arch"],
                "geometry": {
                    "d_model": D,
                    "d_mlp": D_ff,
                    "n_heads": H,
                    "n_kv_heads": H_kv,
                    "n_base_layers": L_phys,
                    "rdfl_loops_R": R,
                    "effective_depth_L_eff": L_eff,
                    "ogw_branches_K": K_br,
                    "vocab_size": V,
                    "o1_kv_capacity_tokens": s["kv_capacity"],
                },
                "virtual_dense_params_B": round(total_virt_params / 1e9, 3),
                "virtual_dense_fp16_GB": round(dense_fp16_gb, 2),
                "actual_backbone_params_M": round(backbone_act_params / 1e6, 2),
                "actual_total_params_B": round(total_act_params / 1e9, 3),
                "backbone_compression_ogw_x_rdfl_fp16": round(
                    (backbone_virt_params * 2) / max(1, backbone_fp16_bytes), 2
                ),
                "backbone_compression_ogw_x_rdfl_x_q4": round(
                    (backbone_virt_params * 2) / max(1, backbone_q4_bytes), 2
                ),
                "vram_breakdown_MB": {
                    "backbone_ogw_fp16_MB": round(backbone_fp16_bytes / 1e6, 2),
                    "backbone_ogw_q4_MB": round(backbone_q4_bytes / 1e6, 2),
                    "rdfl_step_gate_fp16_MB": round(rdfl_fp16_bytes / 1e6, 2),
                    "lm_head_fp16_MB": round(lm_head_fp16_bytes / 1e6, 2),
                    "lm_head_q4_MB": round(lm_head_q4_bytes / 1e6, 2),
                    "tok_emb_fp16_MB": round(embed_fp16_bytes / 1e6, 2),
                    "tok_emb_q4_MB": round(embed_q4_bytes / 1e6, 2),
                    "o1_kv_cache_MB": round(kv_bytes / 1e6, 2),
                    "activation_workspace_MB": round(ws_bytes / 1e6, 2),
                },
                "total_vram_fp16_all_resident_GB": round(fp16_all_in_vram_bytes / 1e9, 3),
                "total_vram_fp16_mmap_embed_GB": round(fp16_mmap_embed_vram_bytes / 1e9, 3),
                "total_vram_all_resident_GB": round(all_in_vram_bytes / 1e9, 3),
                "total_vram_mmap_embed_GB": round(mmap_embed_vram_bytes / 1e9, 3),
                "fits_under_4p5GB_on_8GB_gpu": bool(fits_8gb_infer),
                "fits_under_4p5GB_fp16_on_8GB_gpu": bool(fits_8gb_fp16_infer),
                "roofline_b1_decode": {
                    "bytes_read_per_tok_q4_GB": round(bytes_read_per_tok / 1e9, 3),
                    "bytes_read_per_tok_fp16_GB": round(bytes_read_per_tok_fp16 / 1e9, 3),
                    "gflops_per_tok": round(flops_per_tok / 1e9, 2),
                    "bw_time_q4_ms": round(t_bw_ms, 2),
                    "bw_time_fp16_ms": round(t_bw_fp16_ms, 2),
                    "compute_time_ms": round(t_comp_ms, 2),
                    "launch_overhead_ms": round(t_launch_ms, 2),
                    "est_decode_tok_per_sec": round(est_tok_s, 1),
                    "est_decode_fp16_tok_per_sec": round(est_tok_fp16_s, 1),
                    "caveat": "Q4 roofline assumes fused Q4->OGW unpack in SRAM; FP16 roofline uses the SRAM-Fused Triton OGW2D kernel directly.",
                },
                "honest_training_cost_boundary": {
                    "backbone_rdfl_fp32_adamw_GB": round(bb_fp32_adamw_gb, 2),
                    "backbone_rdfl_8bit_or_adafactor_GB": round(bb_adafactor_or_8bit_gb, 2),
                    "local_8gb_distill_backbone_fp32_plus_q4head_lora64_gradckpt_GB": round(local_8gb_recipe_fp32_bb_gb, 2),
                    "local_8gb_distill_backbone_8bit_plus_q4head_lora64_gradckpt_GB": round(local_8gb_recipe_8bit_bb_gb, 2),
                    "tied_embed_adafactor_gradckpt_est_GB": round(tied_all_adafactor_gb, 2),
                    "full_fp32_adamw_state_GB": round(train_adamw_gb, 2),
                    "backbone_8bit_adam_est_GB": round(train_8bit_adam_backbone_gb, 2),
                    "fits_single_8GB_gpu_backbone_plus_lora_distill": bool(fits_8gb_backbone_lora_distill),
                    "fits_single_8GB_gpu_tied_adafactor": bool(fits_8gb_tied_adafactor),
                    "fits_single_8GB_gpu_full_train": bool(fits_8gb_full_train),
                    "recommended_training_hardware": (
                        "Single 8 GB GPU feasible (full OGW-RDFL backbone in FP32/8-bit AdamW + grad_checkpoint_loops=True + frozen Q4/mmap embed + LoRA-r64 head; or tied Adafactor)"
                        if fits_8gb_backbone_lora_distill
                        else (
                            "Single 16-24 GB GPU (grad checkpointing + 8-bit AdamW / frozen mmap embed)"
                            if train_8bit_adam_backbone_gb < 16.0
                            else "Multi-GPU or 48-80 GB GPU (e.g. 1x A100/H100 80GB or 4x 24GB ZeRO-2) for full distillation; 8 GB GPU runs inference + adapter fine-tuning only"
                        )
                    ),
                },
            }
        )

    return {
        "target_gpu": {
            "vram_GB": gpu_vram_gb,
            "resident_budget_GB": 4.5,
            "theoretical_bw_GB_s": gpu_bw_gb_s,
            "assumed_effective_bw_GB_s": round(eff_bw, 1),
            "fp16_tflops_peak": gpu_fp16_tflops,
        },
        "models": rows,
        "post_hoc_moe_empirical_ceiling": {
            "source_json": "results/exp_180b_512experts_ogw_subspace.json",
            "verdict": "NO_POST_HOC_STRUCTURAL_COMPRESSION_REQUIRES_OGW_RDFL_DISTILLATION",
            "cross_expert_512_gram_layer00": {
                "down_proj_delta_eff_rank": "509.8 / 512",
                "down_proj_mean_abs_cos": 0.00176,
                "gate_up_delta_eff_rank": "509.0 / 512",
                "layer42_down_proj_delta_eff_rank": "510.4 / 512",
            },
            "post_hoc_e2e_swiglu_real_text_cos": {
                "ogw_awq_b4_4p0x_mean_worst_exp_worst_tok": [0.4906, 0.3764, 0.0918],
                "ogw_awq_b8_2p0x_mean_worst_exp_worst_tok": [0.7236, 0.6440, 0.4260],
                "dense_lr256_hessian_2p73x_mean_worst_exp_worst_tok": [0.7731, 0.7181, 0.3689],
            },
            "architectural_conclusion": (
                "Frozen 180B MoE experts are near-orthogonal across all 512 experts and spectrally "
                "isotropic across every 2D fold; post-hoc structural compression below 2.08 bpp E8P "
                "collapses E2E real-text cosine to 0.49 mean / 0.09 worst-tok. OGW geometry must be "
                "learned natively via training or teacher->student distillation."
            ),
        },
        "honest_scientific_boundaries": [
            "Shannon/Information-Theoretic Bound: OGW-RDFL + Q4 reduces parameter count via structured full-rank 2D folding + depth weight-sharing + 4-bit quantization. Factual memorization capacity scales with ACTUAL parameters, not virtual dense matrix size; reasoning depth scales with effective depth L_eff = n_base_layers * R.",
            "Post-Hoc Projection Ceiling: Converting pre-trained flat dense/MoE weights into OGW without retraining hits an exact algebraic projection ceiling (E2E SwiGLU real-text cos collapses to 0.49 mean / 0.09 worst-tok at 4x). High quality requires native training or teacher->student distillation.",
            "Local 8 GB Training vs Datacenter Pretraining: Small/mid OGW-RDFL backbones (e.g. 8B-Virt 52.5M backbone) fit local 8 GB distillation with loop checkpointing and frozen Q4/mmap embeddings, whereas full 180B-Virt training requires datacenter VRAM (48-80 GB+).",
            "Kernel Fusion Bound: Q4 roofline tok/s assumes fused CSQ-Q4 unpack inside the SRAM-Fused OGW_2D kernel; the reference prototype dequantizes small OGW factors before Triton OGW_2D.",
        ],
    }


__all__ = [
    "_HAS_TRITON",
    "OGW2DLinear",
    "choose_ogw2d_shape",
    "choose_q4_group_size",
    "pack_q4",
    "unpack_q4",
    "quantize_csq_q4",
    "dequantize_csq_q4",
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
