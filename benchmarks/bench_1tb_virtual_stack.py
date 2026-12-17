#!/usr/bin/env python3
"""
OGW Full-Rank Unit Verification & Live 1.10 TB Virtual Operator Stack Benchmark.

Verifies:
  1. Exact full rank (`rank == min(N, K)`) for OGW-3D (square & rectangular) and OGW-4D vs
     iso-parameter LowRankLinear rank ceiling.
  2. Exact matrix-free == materialized dense parity (`max_abs_err < 1e-4`) and variance-preserving
     orthogonal per-fiber QR initialization (`init_std_ratio ~= 1.0`).
  3. Real gradient & weight update flow (`dead_grads == 0`, `unchanged_params == 0`).
  4. On CUDA (with Triton): 4096x4096 FP16 OGW-3D Triton parity & timing, plus a live 1.10 TB
     (1.00 TiB) structured virtual FP16 operator stack (`128 layers x 65,536 x 65,536` OGW-4D)
     resident inside ~1.12 GB VRAM (0 OOM, 0 NaN).

Note: 1.10 TB is the dense-equivalent virtual operator footprint (128 x 65,536 x 65,536 FP16),
stored as 1.09 GB of structured geometric parameters (not arbitrary incompressible Shannon bytes).

Usage:
  python3 -B benchmarks/bench_1tb_virtual_stack.py --smoke
  python3 -B benchmarks/bench_1tb_virtual_stack.py --device cuda --out results/custom_1tb.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ogw import LowRankLinear, OGW3DLinear, OGW4DLinear, OGWMultiDimLinear, _HAS_TRITON  # noqa: E402


def _bench_ms(fn, device: torch.device, warmup: int = 10, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OGW full-rank verification and 1.10 TB virtual stack benchmark.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--num-layers", type=int, default=128, help="Layers in the virtual OGW-4D stack (default: 128).")
    p.add_argument("--dim", type=int, default=65536, help="Hidden dimension per layer (power of 2, default: 65536).")
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (small stack, runs quickly on CPU or CUDA).")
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

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    report: Dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "smoke_mode": bool(args.smoke),
    }

    # 1. Exact Full Rank & Matrix-Free Equivalence
    d_sq = 128 if args.smoke else 512
    d_rect_out = 256 if args.smoke else 2048
    d_4d = 64 if args.smoke else 256

    in_sh_sq = (4, 4, 8) if args.smoke else (8, 8, 8)
    out_sh_rect = (8, 4, 8) if args.smoke else (16, 16, 8)
    sh_4d = (2, 2, 4, 4) if args.smoke else (4, 4, 4, 4)

    ogw_sq = OGW3DLinear(d_sq, d_sq, in_shape=in_sh_sq, out_shape=in_sh_sq, n_paths=1, use_rht=True, use_triton_eval=False).to(device)
    W_sq = ogw_sq.materialize_dense_for_test()
    rank_sq = int(torch.linalg.matrix_rank(W_sq.float()).item())
    assert rank_sq == d_sq, f"Expected full rank {d_sq}, got {rank_sq}"

    lr_rank = max(1, ogw_sq.actual_params() // (d_sq + d_sq))
    lr_sq = LowRankLinear(d_sq, d_sq, rank=lr_rank).to(device)
    W_lr = (lr_sq.up.weight @ lr_sq.down.weight).float()
    rank_lr = int(torch.linalg.matrix_rank(W_lr).item())
    assert rank_lr == lr_rank

    x_t = torch.randn((16, d_sq), device=device, dtype=torch.float32)
    with torch.no_grad():
        y_mf = ogw_sq(x_t)
        y_mat = x_t @ W_sq.T
    mf_err = float((y_mf - y_mat).abs().max().item())
    assert mf_err < 1e-4, f"Matrix-free != materialized: {mf_err}"
    var_ratio_sq = float(y_mf.std().item() / max(float(x_t.std().item()), 1e-8))
    assert 0.7 < var_ratio_sq < 1.4, f"Bad init variance ratio: {var_ratio_sq}"

    ogw_rect = OGW3DLinear(
        d_sq, d_rect_out, in_shape=in_sh_sq, out_shape=out_sh_rect, n_paths=1, use_triton_eval=False
    ).to(device)
    W_rect = ogw_rect.materialize_dense_for_test()
    rank_rect = int(torch.linalg.matrix_rank(W_rect.float()).item())
    assert rank_rect == d_sq, f"Expected rectangular full rank {d_sq}, got {rank_rect}"

    ogw_4d = OGW4DLinear(d_4d, d_4d, in_shape=sh_4d, out_shape=sh_4d, n_paths=1, use_triton_eval=False).to(device)
    W_4d = ogw_4d.materialize_dense_for_test()
    rank_4d = int(torch.linalg.matrix_rank(W_4d.float()).item())
    assert rank_4d == d_4d, f"Expected 4D full rank {d_4d}, got {rank_4d}"

    report["rank_and_equivalence"] = {
        "sq_dim": d_sq,
        "ogw_sq_3d_params": ogw_sq.actual_params(),
        "dense_sq_params": ogw_sq.virtual_dense_params(),
        "ogw_sq_compression_x": round(ogw_sq.compression_ratio(), 2),
        "ogw_sq_rank": rank_sq,
        "iso_param_lowrank_rank": rank_lr,
        "matrix_free_vs_dense_max_err": mf_err,
        "init_std_ratio": round(var_ratio_sq, 4),
        "ogw_rect_rank": rank_rect,
        "ogw_rect_compression_x": round(ogw_rect.compression_ratio(), 2),
        "ogw_4d_dim": d_4d,
        "ogw_4d_rank": rank_4d,
        "ogw_4d_compression_x": round(ogw_4d.compression_ratio(), 2),
    }

    # 2. Real Gradient & Weight Update Flow (0 dead grads)
    ogw_grad = OGW3DLinear(d_sq, d_sq, in_shape=in_sh_sq, out_shape=in_sh_sq, n_paths=2, use_rht=True).to(device)
    before = {k: v.detach().clone() for k, v in ogw_grad.named_parameters()}
    opt = torch.optim.AdamW(ogw_grad.parameters(), lr=1e-2)
    x_g = torch.randn((8, d_sq), device=device, dtype=torch.float32)
    target_g = torch.randn((8, d_sq), device=device, dtype=torch.float32)
    loss = ((ogw_grad(x_g) - target_g) ** 2).mean()
    loss.backward()
    dead = sum(1 for _, p in ogw_grad.named_parameters() if p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    opt.step()
    unchanged = sum(1 for k, p in ogw_grad.named_parameters() if float((p.detach() - before[k]).abs().max().item()) == 0.0)
    assert dead == 0 and unchanged == 0, f"Gradient flow broken: dead={dead}, unchanged={unchanged}"
    report["grad_flow"] = {"dead_grads": dead, "unchanged_params": unchanged, "total_tensors": len(before)}

    # 3. Optional 4096x4096 FP16 OGW-3D Triton parity & benchmark (full CUDA mode)
    if device.type == "cuda" and (not args.smoke):
        ogw_4k = OGWMultiDimLinear(
            4096, 4096, in_shape=(16, 16, 16), out_shape=(16, 16, 16), n_paths=1, use_rht=True
        ).to(device).half()
        x_4k = torch.randn((32, 4096), device=device, dtype=torch.float16)
        with torch.no_grad():
            ogw_4k.use_triton_eval = _HAS_TRITON
            y_tri = ogw_4k(x_4k)
            ogw_4k.use_triton_eval = False
            y_ref = ogw_4k(x_4k)
        tri_err = float((y_tri.float() - y_ref.float()).abs().max().item())
        assert tri_err < 5e-3, f"Triton FP16 mismatch: {tri_err}"

        dense_4k = nn.Linear(4096, 4096, bias=False, device=device, dtype=torch.float16)
        with torch.no_grad():
            ms_dense_b32 = _bench_ms(lambda: dense_4k(x_4k), device)
            ogw_4k.use_triton_eval = _HAS_TRITON
            ms_ogw_tri_b32 = _bench_ms(lambda: ogw_4k(x_4k), device)
            ogw_4k.use_triton_eval = False
            ms_ogw_pt_b32 = _bench_ms(lambda: ogw_4k(x_4k), device)

            x_b1 = torch.randn((1, 4096), device=device, dtype=torch.float16)
            ms_dense_b1 = _bench_ms(lambda: dense_4k(x_b1), device, iters=200)
            ogw_4k.use_triton_eval = _HAS_TRITON
            ms_ogw_tri_b1 = _bench_ms(lambda: ogw_4k(x_b1), device, iters=200)
            ogw_4k.use_triton_eval = False
            ms_ogw_pt_b1 = _bench_ms(lambda: ogw_4k(x_b1), device, iters=200)

        report["bench_4096x4096_fp16"] = {
            "dense_bytes": dense_4k.weight.numel() * 2,
            "ogw_3d_bytes": ogw_4k.actual_params() * 2,
            "compression_x": round(ogw_4k.compression_ratio(), 2),
            "triton_vs_pytorch_fp16_max_err": round(tri_err, 6),
            "b32_dense_ms": round(ms_dense_b32, 4),
            "b32_ogw_triton_ms": round(ms_ogw_tri_b32, 4),
            "b32_ogw_pytorch_ms": round(ms_ogw_pt_b32, 4),
            "b1_dense_ms": round(ms_dense_b1, 4),
            "b1_ogw_triton_ms": round(ms_ogw_tri_b1, 4),
            "b1_ogw_pytorch_ms": round(ms_ogw_pt_b1, 4),
            "b1_speedup_ogw_triton_vs_dense": round(ms_dense_b1 / ms_ogw_tri_b1, 2),
            "b1_speedup_ogw_pytorch_vs_dense": round(ms_dense_b1 / ms_ogw_pt_b1, 2),
        }
        del dense_4k, ogw_4k, x_4k, x_b1, y_tri, y_ref
        torch.cuda.empty_cache()

    # 4. Live Virtual OGW-4D Stack Proof (1.10 TB virtual FP16 in full mode, scaled down in --smoke)
    if args.smoke:
        n_layers = 4
        d_big = 256
        stack_dtype = torch.float32
    else:
        n_layers = args.num_layers
        d_big = args.dim
        stack_dtype = torch.float16 if device.type == "cuda" else torch.float32

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_build0 = time.perf_counter()
    layers_stack = nn.ModuleList()
    for _ in range(n_layers):
        lay = OGW4DLinear(d_big, d_big, n_paths=1, use_rht=False, use_triton_eval=(device.type == "cuda"))
        if stack_dtype == torch.float16:
            lay = lay.half()
        layers_stack.append(lay.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    build_s = time.perf_counter() - t_build0

    virtual_bytes = n_layers * d_big * d_big * 2  # dense FP16 equivalent
    actual_bytes = sum(p.numel() * p.element_size() for p in layers_stack.parameters())
    x_big = torch.randn((1, d_big), device=device, dtype=stack_dtype)

    with torch.no_grad():
        _ = layers_stack[0](x_big)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_run0 = time.perf_counter()
        h = x_big
        for lay in layers_stack:
            h = h + 0.05 * lay(h)
        if device.type == "cuda":
            torch.cuda.synchronize()
        run_ms = (time.perf_counter() - t_run0) * 1000.0
        nan_cnt = int((~torch.isfinite(h)).sum().item())
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        out_std = float(h.float().std().item())

    assert nan_cnt == 0, f"NaN/Inf detected in virtual stack forward: {nan_cnt}"
    report["live_virtual_stack_proof"] = {
        "num_layers": n_layers,
        "dim_per_layer": d_big,
        "hypercube_shape": list(layers_stack[0].in_shape),
        "virtual_dense_fp16_bytes": virtual_bytes,
        "virtual_dense_fp16_TB": round(virtual_bytes / 1e12, 6 if args.smoke else 3),
        "actual_param_bytes": actual_bytes,
        "actual_param_GB": round(actual_bytes / 1e9, 6 if args.smoke else 3),
        "compression_x": round(virtual_bytes / max(1, actual_bytes), 1),
        "peak_vram_GB": round(peak_vram_gb, 3),
        "build_sec": round(build_s, 2),
        "full_stack_forward_ms": round(run_ms, 2),
        "ms_per_layer": round(run_ms / max(1, n_layers), 3),
        "effective_virtual_TB_per_sec": round((virtual_bytes / 1e12) / max(run_ms / 1000.0, 1e-9), 4),
        "nan_count": nan_cnt,
        "out_std": round(out_std, 4),
        "honest_note": (
            "Virtual TB measures the dense-equivalent FP16 operator footprint represented by "
            "structured full-rank geometric factors, not arbitrary incompressible Shannon-random bytes."
        ),
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
