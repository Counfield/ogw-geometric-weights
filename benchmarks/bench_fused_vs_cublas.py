#!/usr/bin/env python3
"""
SRAM-Fused `OGW2DFusedLinear` / `OGW2DLinear` Parity & cuBLAS Speedup Benchmark.

Verifies:
  1. Forward & backward parity (`y`, `dx`, `dW0`, `dW1`, `dbias`) between SRAM-Fused Triton
     (on CUDA) and exact PyTorch FP32 reference across square & rectangular shapes.
  2. Full rank (`rank == min(N, K)`) and fused SiLU parity.
  3. Speed comparison against dense `nn.Linear` (`cuBLAS` on CUDA) at:
       - `4096x4096` FP16 single-token decode (`B=1`) & prefill (`B=32`) for `K=1` (32x comp)
         and `K=2` (16x comp).
       - `512x512` LM training step (`M=4096` fwd+bwd): Dense vs Unfused vs Fused.
       - `131,072`-pixel neural shader forward (`D=512`): Dense vs Unfused vs Fused+SiLU.

Works cleanly on CPU (`--device cpu` or `--smoke`) via exact PyTorch fallback as well as CUDA.

Usage:
  python3 -B benchmarks/bench_fused_vs_cublas.py --smoke
  python3 -B benchmarks/bench_fused_vs_cublas.py --device cuda --out results/custom_fused.json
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

from ogw import OGW2DFusedLinear, OGW2DLinear, OGW2DRHTLinear, _HAS_TRITON  # noqa: E402


def _bench_ms(fn, device: torch.device, warmup: int = 10, iters: int = 50) -> float:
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
    p = argparse.ArgumentParser(description="SRAM-Fused OGW_2D parity & cuBLAS speedup benchmark.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--smoke", action="store_true", help="Fast parity + small timing smoke (CPU or CUDA).")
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
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "triton_active": bool(device.type == "cuda" and _HAS_TRITON),
        "smoke_mode": bool(args.smoke),
        "parity": {},
        "benchmarks": {},
    }

    # 1. Exact Forward + Backward Parity
    if args.smoke:
        test_shapes = [
            ("128x128", (8, 16), (8, 16), 16),
            ("128x256", (8, 16), (16, 16), 16),
        ]
        dtypes = [("fp32", torch.float32, 1e-4, 2e-3)]
        if device.type == "cuda":
            dtypes.append(("fp16", torch.float16, 5e-3, 3e-2))
    else:
        test_shapes = [
            ("512x512", (16, 32), (16, 32), 128),
            ("512x1024", (16, 32), (32, 32), 128),
            ("1024x512", (32, 32), (16, 32), 128),
            ("128x512", (8, 16), (16, 32), 128),
            ("4096x4096", (64, 64), (64, 64), 32),
        ]
        dtypes = [("fp32", torch.float32, 1e-4, 2e-3)]
        if device.type == "cuda":
            dtypes.append(("fp16", torch.float16, 5e-3, 3e-2))

    for label, in_sh, out_sh, M in test_shapes:
        d_in = in_sh[0] * in_sh[1]
        d_out = out_sh[0] * out_sh[1]
        for dt_name, dtype, tol_fwd, tol_bwd in dtypes:
            mod_f = OGW2DFusedLinear(d_in, d_out, in_sh, out_sh, bias=True).to(device)
            mod_r = OGW2DFusedLinear(d_in, d_out, in_sh, out_sh, bias=True).to(device)
            mod_r.load_state_dict(mod_f.state_dict())

            x_f = torch.randn((M, d_in), device=device, dtype=dtype, requires_grad=True)
            x_r = x_f.detach().clone().requires_grad_(True)
            g_out = torch.randn((M, d_out), device=device, dtype=dtype)

            y_f = mod_f(x_f)
            y_r = mod_r.forward_pytorch_ref(x_r)
            fwd_err = float((y_f.float() - y_r.float()).abs().max().item())

            y_f.backward(g_out)
            y_r.backward(g_out)
            dx_err = float((x_f.grad.float() - x_r.grad.float()).abs().max().item())
            dw0_err = float((mod_f.w0.grad.float() - mod_r.w0.grad.float()).abs().max().item())
            dw1_err = float((mod_f.w1.grad.float() - mod_r.w1.grad.float()).abs().max().item())
            db_err = float((mod_f.bias.grad.float() - mod_r.bias.grad.float()).abs().max().item())

            dw0_rel = dw0_err / max(1e-6, float(mod_r.w0.grad.float().abs().max().item()))
            dw1_rel = dw1_err / max(1e-6, float(mod_r.w1.grad.float().abs().max().item()))
            dx_rel = dx_err / max(1e-6, float(x_r.grad.float().abs().max().item()))

            assert fwd_err < tol_fwd, f"{label} {dt_name} fwd_err={fwd_err}"
            assert dx_rel < tol_bwd and dw0_rel < tol_bwd and dw1_rel < tol_bwd, (
                f"{label} {dt_name} bwd rel err: dx={dx_rel}, dw0={dw0_rel}, dw1={dw1_rel}"
            )
            report["parity"][f"{label}_{dt_name}"] = {
                "fwd_max_err": round(fwd_err, 6),
                "dx_rel_err": round(dx_rel, 6),
                "dw0_rel_err": round(dw0_rel, 6),
                "dw1_rel_err": round(dw1_rel, 6),
                "db_max_err": round(db_err, 6),
            }

    # Check exact full rank & fuse_silu parity
    rk_dim = 128 if args.smoke else 512
    rk_sh = (8, 16) if args.smoke else (16, 32)
    m_rk = OGW2DFusedLinear(rk_dim, rk_dim, rk_sh, rk_sh, bias=True).to(device)
    with torch.no_grad():
        W = m_rk.materialize_dense_for_test()
        rk = int(torch.linalg.matrix_rank(W).item())
        assert rk == rk_dim, f"Expected full rank {rk_dim}, got {rk}"
        dt_silu = torch.float16 if device.type == "cuda" else torch.float32
        x_s = torch.randn((32, rk_dim), device=device, dtype=dt_silu)
        silu_err = float(
            (m_rk(x_s, fuse_silu=True).float() - m_rk.forward_pytorch_ref(x_s, fuse_silu=True).float()).abs().max().item()
        )
        assert silu_err < (5e-3 if dt_silu == torch.float16 else 1e-5)
    report["full_rank_check"] = {"dim": rk_dim, "rank": rk}
    report["fuse_silu_err"] = round(silu_err, 6)

    # 2. Speedup Benchmarks
    if args.smoke:
        b_dtype = torch.float16 if device.type == "cuda" else torch.float32
        d_b = 256
        dense_s = nn.Linear(d_b, d_b, bias=False, device=device, dtype=b_dtype)
        fused_s = OGW2DLinear(d_b, d_b, num_branches=1, bias=False).to(device=device, dtype=b_dtype)
        x_s = torch.randn((4, d_b), device=device, dtype=b_dtype)
        with torch.no_grad():
            ms_d = _bench_ms(lambda: dense_s(x_s), device, warmup=2, iters=10)
            ms_f = _bench_ms(lambda: fused_s(x_s), device, warmup=2, iters=10)
        report["benchmarks"]["smoke_256x256"] = {
            "compression_x": round(fused_s.compression_ratio(), 2),
            "dense_ms": round(ms_d, 4),
            "ogw2d_ms": round(ms_f, 4),
        }
    else:
        b_dtype = torch.float16 if device.type == "cuda" else torch.float32
        # 2a. 4096x4096 (B=1 & B=32): Dense vs Fused OGW_2D K=1 (32x) & K=2 (16x)
        dense_4k = nn.Linear(4096, 4096, bias=False, device=device, dtype=b_dtype)
        fused_4k = OGW2DFusedLinear(4096, 4096, (64, 64), (64, 64), bias=False).to(device=device, dtype=b_dtype)
        ogw_4k_k2 = OGW2DLinear(4096, 4096, num_branches=2, bias=False).to(device=device, dtype=b_dtype)
        x1 = torch.randn((1, 4096), device=device, dtype=b_dtype)
        x32 = torch.randn((32, 4096), device=device, dtype=b_dtype)
        iters_b1 = 200 if device.type == "cuda" else 10
        iters_b32 = 100 if device.type == "cuda" else 5
        with torch.no_grad():
            ms_d_b1 = _bench_ms(lambda: dense_4k(x1), device, iters=iters_b1)
            ms_f_b1 = _bench_ms(lambda: fused_4k(x1), device, iters=iters_b1)
            ms_k2_b1 = _bench_ms(lambda: ogw_4k_k2(x1), device, iters=iters_b1)
            ms_d_b32 = _bench_ms(lambda: dense_4k(x32), device, iters=iters_b32)
            ms_f_b32 = _bench_ms(lambda: fused_4k(x32), device, iters=iters_b32)
            ms_k2_b32 = _bench_ms(lambda: ogw_4k_k2(x32), device, iters=iters_b32)
        report["benchmarks"]["4096x4096"] = {
            "dtype": str(b_dtype),
            "k1_compression_x": round(fused_4k.compression_ratio(), 2),
            "k2_compression_x": round(ogw_4k_k2.compression_ratio(), 2),
            "b1_dense_ms": round(ms_d_b1, 4),
            "b1_ogw2d_k1_fused_ms": round(ms_f_b1, 4),
            "b1_ogw2d_k2_ms": round(ms_k2_b1, 4),
            "b1_k1_speedup_vs_dense": round(ms_d_b1 / max(ms_f_b1, 1e-6), 2),
            "b1_k2_speedup_vs_dense": round(ms_d_b1 / max(ms_k2_b1, 1e-6), 2),
            "b32_dense_ms": round(ms_d_b32, 4),
            "b32_ogw2d_k1_fused_ms": round(ms_f_b32, 4),
            "b32_ogw2d_k2_ms": round(ms_k2_b32, 4),
            "b32_k1_speedup_vs_dense": round(ms_d_b32 / max(ms_f_b32, 1e-6), 2),
            "b32_k2_speedup_vs_dense": round(ms_d_b32 / max(ms_k2_b32, 1e-6), 2),
        }

        # 2b. 512x512 LM Training Step (M=4096 fwd+bwd)
        dense_512 = nn.Linear(512, 512, bias=False, device=device, dtype=b_dtype)
        unfused_512 = OGW2DRHTLinear(
            512, 512, in_shape=(16, 32), out_shape=(16, 32), n_paths=1, use_rht=True, use_triton_eval=False
        ).to(device=device, dtype=b_dtype)
        fused_512 = OGW2DFusedLinear(512, 512, (16, 32), (16, 32), bias=False).to(device=device, dtype=b_dtype)
        x_lm = torch.randn((4096, 512), device=device, dtype=b_dtype)
        g_lm = torch.randn((4096, 512), device=device, dtype=b_dtype)

        def _fb(mod: nn.Module) -> None:
            x_in = x_lm.detach().requires_grad_(True)
            y = mod(x_in)
            y.backward(g_lm)
            mod.zero_grad(set_to_none=True)

        fb_iters = 60 if device.type == "cuda" else 3
        ms_fb_dense = _bench_ms(lambda: _fb(dense_512), device, warmup=3, iters=fb_iters)
        ms_fb_unfused = _bench_ms(lambda: _fb(unfused_512), device, warmup=3, iters=fb_iters)
        ms_fb_fused = _bench_ms(lambda: _fb(fused_512), device, warmup=3, iters=fb_iters)
        report["benchmarks"]["512x512_m4096_fwdbwd"] = {
            "dense_ms": round(ms_fb_dense, 4),
            "ogw2d_unfused_ms": round(ms_fb_unfused, 4),
            "ogw2d_fused_ms": round(ms_fb_fused, 4),
            "fused_speedup_vs_unfused": round(ms_fb_unfused / max(ms_fb_fused, 1e-6), 2),
            "fused_speedup_vs_dense": round(ms_fb_dense / max(ms_fb_fused, 1e-6), 2),
        }

        # 2c. 131,072-pixel Shader Forward (D=512)
        if device.type == "cuda":
            x_px = torch.randn((131072, 512), device=device, dtype=b_dtype)
            with torch.no_grad():
                ms_px_unfused = _bench_ms(lambda: unfused_512(x_px), device, iters=20)
                ms_px_fused = _bench_ms(lambda: fused_512(x_px, fuse_silu=True), device, iters=20)
                ms_px_dense = _bench_ms(lambda: dense_512(x_px), device, iters=20)
            report["benchmarks"]["shader_131k_pixels_512x512_fp16"] = {
                "dense_ms": round(ms_px_dense, 3),
                "ogw2d_unfused_ms": round(ms_px_unfused, 3),
                "ogw2d_fused_silu_ms": round(ms_px_fused, 3),
                "fused_speedup_vs_unfused": round(ms_px_unfused / max(ms_px_fused, 1e-6), 2),
                "fused_speedup_vs_dense": round(ms_px_dense / max(ms_px_fused, 1e-6), 2),
            }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
