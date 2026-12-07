#!/usr/bin/env python3
"""
Real-Time Procedural Texture / Neural Shader Iso-Byte A/B Benchmark.

Compares iso-byte Implicit Neural Shaders `(u, v) -> RGB` on a deterministic multi-scale
high-frequency PBR-like masonry/rings/emblem texture (zero external assets required):
  1. `Dense_INR_IsoByte`     (D=116 dense MLP, ~109 KB FP16, 28.1x vs 3.0 MiB RGB8)
  2. `LowRank_INR_IsoByte`   (D=512 low-rank MLP, rank=14, ~109 KB FP16)
  3. `OGW_3D_Shader_IsoByte` (D=512 = 8x8x8 full-rank OGW-3D, ~97 KB FP16)
  4. `OGW_2D_Fused_D256`     (D=256 = 16x16 SRAM-Fused OGW_2D, ~63.5 KB FP16, 48.4x comp)
  5. `OGW_2D_Fused_D512`     (D=512 = 16x32 SRAM-Fused OGW_2D, ~171 KB FP16, 18.0x comp)

Evaluates strict 50/50 checkerboard held-out pixel PSNR (dB), worst 128x128 tile PSNR (dB),
render latency/FPS at 1024x1024 (plus 1080p estimate), and peak VRAM.

Usage:
  python3 -B benchmarks/bench_neural_shader_ab.py --smoke
  python3 -B benchmarks/bench_neural_shader_ab.py --device cuda --out results/custom_shader.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ogw import LowRankLinear, OGW2DFusedLinear, OGW3DLinear  # noqa: E402


def make_hard_pbr_texture(H: int = 1024, W: int = 1024, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Deterministic multi-scale high-frequency PBR masonry/rings/emblem texture `[H, W, 3]` in `[0, 1]`."""
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    row_id = torch.floor((yy + 1.0) * 8.0)
    shift = (row_id % 2.0) * 0.5
    u_brick = ((xx + 1.0) * 6.0 + shift) % 1.0
    v_brick = ((yy + 1.0) * 8.0) % 1.0
    mortar = ((u_brick < 0.05) | (v_brick < 0.07)).float()

    r = torch.sqrt((xx - 0.15) ** 2 + (yy + 0.1) ** 2 + 1e-6)
    rings = 0.5 + 0.5 * torch.sin(42.0 * r + 3.0 * torch.cos(14.0 * xx - 9.0 * yy))
    fbm = (
        0.45 * torch.sin(9.0 * xx + 7.0 * yy) * torch.cos(11.0 * xx - 5.0 * yy)
        + 0.30 * torch.sin(29.0 * xx - 23.0 * yy + 1.3)
        + 0.15 * torch.cos(67.0 * xx + 53.0 * yy)
        + 0.10 * torch.sin(131.0 * xx - 113.0 * yy)
    )
    fbm = (fbm + 1.0) * 0.5

    emblem = ((xx.abs() + yy.abs() < 0.45) & (xx.abs() + yy.abs() > 0.36)).float()

    red = torch.clamp((0.68 * (1.0 - mortar) + 0.18 * mortar) * (0.65 + 0.35 * fbm) + 0.35 * emblem, 0.0, 1.0)
    green = torch.clamp((0.36 * (1.0 - mortar) + 0.20 * mortar) * (0.55 + 0.45 * rings) + 0.25 * emblem, 0.0, 1.0)
    blue = torch.clamp((0.28 + 0.42 * rings) * (1.0 - 0.6 * mortar) + 0.40 * emblem * (1.0 - fbm), 0.0, 1.0)
    return torch.stack([red, green, blue], dim=-1).contiguous()


class GeometricNeuralShader(nn.Module):
    """Fourier coordinate encoding -> 3 residual hidden layers -> RGB."""

    def __init__(
        self,
        kind: str,
        d_hidden: int,
        lr_rank: int = 14,
        fused_shape: Tuple[int, int] = (16, 16),
    ):
        super().__init__()
        self.kind = kind
        self.d_hidden = d_hidden
        gen = torch.Generator(device="cpu").manual_seed(20261207)
        B_mat = torch.randn((2, 64), generator=gen, dtype=torch.float32) * 18.0
        self.register_buffer("B_mat", B_mat, persistent=True)
        in_dim = 128

        if kind == "dense":
            self.in_proj = nn.Linear(in_dim, d_hidden)
            self.h1 = nn.Linear(d_hidden, d_hidden)
            self.h2 = nn.Linear(d_hidden, d_hidden)
            self.h3 = nn.Linear(d_hidden, d_hidden)
        elif kind == "lowrank":
            self.in_proj = LowRankLinear(in_dim, d_hidden, rank=lr_rank, bias=True)
            self.h1 = LowRankLinear(d_hidden, d_hidden, rank=lr_rank, bias=True)
            self.h2 = LowRankLinear(d_hidden, d_hidden, rank=lr_rank, bias=True)
            self.h3 = LowRankLinear(d_hidden, d_hidden, rank=lr_rank, bias=True)
        elif kind == "ogw3d":
            self.in_proj = OGW3DLinear(
                in_dim, d_hidden, in_shape=(4, 4, 8), out_shape=(8, 8, 8), n_paths=1, use_rht=True, bias=True, use_triton_eval=False
            )
            self.h1 = OGW3DLinear(
                d_hidden, d_hidden, in_shape=(8, 8, 8), out_shape=(8, 8, 8), n_paths=1, use_rht=True, bias=True, use_triton_eval=False
            )
            self.h2 = OGW3DLinear(
                d_hidden, d_hidden, in_shape=(8, 8, 8), out_shape=(8, 8, 8), n_paths=1, use_rht=True, bias=True, use_triton_eval=False
            )
            self.h3 = OGW3DLinear(
                d_hidden, d_hidden, in_shape=(8, 8, 8), out_shape=(8, 8, 8), n_paths=1, use_rht=True, bias=True, use_triton_eval=False
            )
        elif kind == "ogw2d_fused":
            self.in_proj = OGW2DFusedLinear(in_dim, d_hidden, (8, 16), fused_shape, bias=True)
            self.h1 = OGW2DFusedLinear(d_hidden, d_hidden, fused_shape, fused_shape, bias=True)
            self.h2 = OGW2DFusedLinear(d_hidden, d_hidden, fused_shape, fused_shape, bias=True)
            self.h3 = OGW2DFusedLinear(d_hidden, d_hidden, fused_shape, fused_shape, bias=True)
        else:
            raise ValueError(f"Unknown shader kind: {kind}")

        self.out_proj = nn.Linear(d_hidden, 3)

    def forward(self, coords: torch.Tensor, infer_fuse_silu: bool = False) -> torch.Tensor:
        proj = coords @ self.B_mat.to(dtype=coords.dtype)
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        if infer_fuse_silu and self.kind == "ogw2d_fused":
            h = self.in_proj(feat, fuse_silu=True)
            h = h + self.h1(h, fuse_silu=True)
            h = h + self.h2(h, fuse_silu=True)
            h = h + self.h3(h, fuse_silu=True)
        else:
            h = F.silu(self.in_proj(feat))
            h = h + F.silu(self.h1(h))
            h = h + F.silu(self.h2(h))
            h = h + F.silu(self.h3(h))
        return torch.sigmoid(self.out_proj(h))

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def virtual_params(self) -> int:
        return 128 * self.d_hidden + 3 * self.d_hidden * self.d_hidden + self.d_hidden * 3


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(((pred.float() - target.float()) ** 2).mean().item())
    return round(10.0 * math.log10(1.0 / max(1e-12, mse)), 3)


def run_shader_arm(
    name: str,
    kind: str,
    d_hidden: int,
    lr_rank: int,
    fused_shape: Tuple[int, int],
    coords_flat: torch.Tensor,
    rgb_flat: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    H: int,
    W: int,
    device: torch.device,
    steps: int,
    batch_pixels: int,
    seed: int,
    n_render_frames: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = GeometricNeuralShader(kind=kind, d_hidden=d_hidden, lr_rank=lr_rank, fused_shape=fused_shape).to(device)
    tot_p = model.total_params()
    virt_p = model.virtual_params()

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    n_tr = train_idx.shape[0]
    gen = torch.Generator(device=device).manual_seed(777)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        prog = step / max(1, steps)
        cur_lr = 3e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        sel = train_idx[torch.randint(0, n_tr, (batch_pixels,), generator=gen, device=device)]
        c_b = coords_flat[sel]
        y_b = rgb_flat[sel]
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            pred = model(c_b)
            loss = F.mse_loss(pred, y_b)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if use_cuda:
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    model.eval()
    infer_fuse = kind == "ogw2d_fused"
    chunk_sz = min(65536, coords_flat.shape[0])
    preds = []
    with torch.no_grad():
        for i in range(0, coords_flat.shape[0], chunk_sz):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                preds.append(model(coords_flat[i : i + chunk_sz], infer_fuse_silu=infer_fuse).float())
        pred_full = torch.cat(preds, dim=0)
        test_psnr = compute_psnr(pred_full[test_idx], rgb_flat[test_idx])
        full_psnr = compute_psnr(pred_full, rgb_flat)

        tile = min(128, H, W)
        p_img = pred_full.view(H, W, 3)
        t_img = rgb_flat.view(H, W, 3)
        worst_tile_psnr = min(
            compute_psnr(p_img[r : r + tile, c : c + tile], t_img[r : r + tile, c : c + tile])
            for r in range(0, H, tile)
            for c in range(0, W, tile)
        )

        render_model = model.half() if use_cuda else model
        c_eval = coords_flat.half() if use_cuda else coords_flat
        r_chunk = min(131072, c_eval.shape[0])
        for _ in range(2):
            for i in range(0, c_eval.shape[0], r_chunk):
                _ = render_model(c_eval[i : i + r_chunk], infer_fuse_silu=infer_fuse)
        if use_cuda:
            torch.cuda.synchronize()
        tr0 = time.perf_counter()
        for _ in range(n_render_frames):
            for i in range(0, c_eval.shape[0], r_chunk):
                _ = render_model(c_eval[i : i + r_chunk], infer_fuse_silu=infer_fuse)
        if use_cuda:
            torch.cuda.synchronize()
        ms_frame = (time.perf_counter() - tr0) * 1000.0 / max(1, n_render_frames)
        fps_frame = 1000.0 / max(ms_frame, 1e-6)
        fps_1080p = fps_frame * (H * W) / (1920 * 1080)

    raw_rgb8_bytes = H * W * 3
    fp16_param_bytes = tot_p * 2
    peak_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if use_cuda else 0.0

    res = {
        "name": name,
        "total_params": tot_p,
        "virtual_params": virt_p,
        "fp16_model_KB": round(fp16_param_bytes / 1024.0, 2),
        "texture_compression_vs_rgb8_x": round(raw_rgb8_bytes / max(1, fp16_param_bytes), 2),
        "train_sec": round(train_s, 2),
        "heldout_test_psnr_dB": test_psnr,
        "full_image_psnr_dB": full_psnr,
        "worst_tile_psnr_dB": worst_tile_psnr,
        "render_frame_ms": round(ms_frame, 2),
        "render_frame_fps": round(fps_frame, 1),
        "render_1080p_est_fps": round(fps_1080p, 1),
        "peak_vram_MB": round(peak_mb, 1),
    }
    print(
        f"[{name:24s}] {fp16_param_bytes/1024:6.1f} KB ({raw_rgb8_bytes/max(1, fp16_param_bytes):4.1f}x) | "
        f"heldout={test_psnr:6.2f} dB (worst_tile={worst_tile_psnr:5.2f} dB) | "
        f"{H}px={fps_frame:5.1f} FPS | VRAM={peak_mb:5.1f} MB",
        flush=True,
    )
    del model, render_model, opt, scaler, pred_full
    if use_cuda:
        torch.cuda.empty_cache()
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time neural shader iso-byte A/B benchmark.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-pixels", type=int, default=16384)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--no-fused", action="store_true", help="Skip SRAM-Fused OGW_2D shader arms.")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (128x128, 12 steps, runs cleanly on CPU/GPU).")
    p.add_argument("--out", type=str, default="", help="Optional output JSON path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    H = W = 128 if args.smoke else args.resolution
    steps = 12 if args.smoke else args.steps
    batch_px = min(2048 if args.smoke else args.batch_pixels, (H * W) // 2)
    n_frames = 2 if args.smoke else 10

    print(f"=== OGW Neural Shader Iso-Byte A/B ({H}x{W}, steps={steps}) on {device} ===", flush=True)
    img = make_hard_pbr_texture(H, W, device=device)
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords_flat = torch.stack([xx, yy], dim=-1).view(-1, 2).contiguous()
    rgb_flat = img.view(-1, 3).contiguous()

    row_i = torch.arange(H, device=device)[:, None]
    col_i = torch.arange(W, device=device)[None, :]
    is_train = ((row_i + col_i) % 2 == 0).view(-1)
    train_idx = torch.nonzero(is_train, as_tuple=False).view(-1)
    test_idx = torch.nonzero(~is_train, as_tuple=False).view(-1)

    arms = [
        ("Dense_INR_IsoByte", "dense", 116, 0, (16, 16)),
        ("LowRank_INR_IsoByte", "lowrank", 512, 14, (16, 16)),
        ("OGW_3D_Shader_IsoByte", "ogw3d", 512, 0, (16, 16)),
    ]
    if not args.no_fused:
        arms.append(("OGW_2D_Fused_D256", "ogw2d_fused", 256, 0, (16, 16)))
        if not args.smoke:
            arms.append(("OGW_2D_Fused_D512", "ogw2d_fused", 512, 0, (16, 32)))

    results: Dict[str, Any] = {}
    for name, kind, dh, rk, fsh in arms:
        results[name] = run_shader_arm(
            name, kind, dh, rk, fsh, coords_flat, rgb_flat, train_idx, test_idx,
            H, W, device, steps=steps, batch_pixels=batch_px, seed=args.seed, n_render_frames=n_frames,
        )

    out = {
        "device": str(device),
        "smoke_mode": bool(args.smoke),
        "resolution": [H, W],
        "raw_rgb8_bytes": H * W * 3,
        "arms": results,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
