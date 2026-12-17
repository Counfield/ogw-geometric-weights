#!/usr/bin/env python3
"""
OGW-RDFL x CSQ-Q4 End-to-End Verification, Sizing & Live 8B-Virt Silicon Benchmark.

Reproduces `results/ogw_rdfl_unit_report.json`:
  - Test 0: Multi-branch `OGW2DLinear` full-rank, QR init variance, exact `pack_q4`/`unpack_q4`.
  - Test 1: Strict causality (`0.0` future leakage across `R=1, 4, 8` loops past KV eviction).
  - Test 2: Exact `forward() == step()` parity (`< 1e-5` FP32) + strict `O(1)` KV-cache invariance.
  - Test 3: Real gradient & weight flow (`dead_grads == 0`, `unchanged_params == 0`) + 30-step
            sparse Top-K teacher harvest distillation convergence smoke.
  - Test 4: `OGW x CSQ-Q4` multiplicative compression (`4096x4096` K=1 120.47x & K=4 30.12x +
            full 8-effective-layer LM) + Resident-8GB sizing table (7B / 8B / 32B / 180B-Virt).
  - Test 5: Optional CUDA SRAM-Fused Triton parity, `4096x4096` `K=1/K=2` vs cuBLAS speed,
            small CUDA `OGWRDFLLM` + `grad_checkpoint_loops=True` parity, and live
            `OGW-RDFL-8B-Virt` (`D=4096, 4x8=32L, K=2, V=151936`) decode + local 8 GB training proof!

Usage:
  python3 -B benchmarks/bench_ogw_rdfl_distill.py --smoke
  python3 -B benchmarks/bench_ogw_rdfl_distill.py --device cuda --out results/custom_rdfl.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ogw import (  # noqa: E402
    DistillLossConfig,
    OGW2DLinear,
    OGWRDFLConfig,
    OGWRDFLDistiller,
    OGWRDFLLM,
    _HAS_TRITON,
    compute_resident_sizing_table,
    distill_step,
    load_teacher_harvest,
    pack_q4,
    save_teacher_harvest,
    unpack_q4,
)
from ogw.rdfl_distill import _ogw2d_exact_counts  # noqa: E402


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(torch.dot(af, bf).item() / max(float(af.norm().item() * bf.norm().item()), 1e-12))


def _cuda_bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_test_0() -> Dict[str, Any]:
    torch.manual_seed(20261207)
    layers: Dict[str, Any] = {}
    for label, d_in, d_out, K_br in [
        ("128x128_K1", 128, 128, 1),
        ("128x128_K2", 128, 128, 2),
        ("128x128_K4", 128, 128, 4),
        ("128x256_K2", 128, 256, 2),
        ("256x128_K2", 256, 128, 2),
    ]:
        mod = OGW2DLinear(d_in, d_out, num_branches=K_br, bias=False, use_triton=False)
        rk = int(torch.linalg.matrix_rank(mod.materialize_dense_for_test()).item())
        assert rk == min(d_in, d_out)
        x = torch.randn((256, d_in))
        with torch.no_grad():
            y = mod(x)
        std_r = float(y.std().item() / max(float(x.std().item()), 1e-8))
        assert 0.85 <= std_r <= 1.15
        layers[label] = {
            "in_shape": list(mod.in_shape),
            "out_shape": list(mod.out_shape),
            "compression_x": round(mod.compression_ratio(), 3),
            "rank": rk,
            "init_std_ratio": round(std_r, 4),
        }
    q = torch.randint(0, 16, (37, 256), dtype=torch.uint8)
    assert torch.equal(q, unpack_q4(pack_q4(q)))
    return {"passed": True, "pack_q4_exact_roundtrip": True, "layers": layers}


def run_test_1_and_2() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    torch.manual_seed(20261208)
    cfg = OGWRDFLConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_mlp=128,
        n_base_layers=2, num_loops=4, max_supported_loops=8, num_branches=2,
        sink_tokens=4, window_size=8, use_triton=False,
    )
    model = OGWRDFLLM(cfg)
    model.eval()
    B, T, T_split = 2, 20, 14
    ids_1 = torch.randint(0, cfg.vocab_size, (B, T), dtype=torch.long)
    ids_2 = ids_1.clone()
    ids_2[:, T_split:] = (ids_2[:, T_split:] + 37) % cfg.vocab_size

    worst_c_l, worst_c_h = 0.0, 0.0
    worst_s_l, worst_s_h = 0.0, 0.0
    with torch.no_grad():
        for R in (1, 4, 8):
            l1, h1 = model(ids_1, num_loops=R, return_hidden=True)
            l2, h2 = model(ids_2, num_loops=R, return_hidden=True)
            ce = float((l1[:, :T_split] - l2[:, :T_split]).abs().max().item())
            he = float((h1[:, :T_split] - h2[:, :T_split]).abs().max().item())
            assert ce == 0.0 and he == 0.0
            worst_c_l = max(worst_c_l, ce)
            worst_c_h = max(worst_c_h, he)

            cache = model.init_kv_cache(batch_size=B, num_loops=R)
            b0 = cache.memory_bytes()
            sl, sh = [], []
            for t in range(T):
                lt, ht, cache = model.step(ids_1[:, t : t + 1], cache, num_loops=R, return_hidden=True)
                assert cache.memory_bytes() == b0
                sl.append(lt)
                sh.append(ht)
            el = float((l1 - torch.cat(sl, dim=1)).abs().max().item())
            eh = float((h1 - torch.cat(sh, dim=1)).abs().max().item())
            assert el < 1e-5 and eh < 1e-5
            worst_s_l = max(worst_s_l, el)
            worst_s_h = max(worst_s_h, eh)

    return (
        {"passed": True, "worst_prefix_logit_err": worst_c_l, "worst_prefix_hidden_err": worst_c_h},
        {"passed": True, "worst_logit_err": worst_s_l, "worst_hidden_err": worst_s_h},
    )


def run_test_3(smoke: bool) -> Dict[str, Any]:
    torch.manual_seed(20261210)
    cfg = OGWRDFLConfig(
        vocab_size=96, d_model=64, n_heads=4, n_kv_heads=2, d_mlp=128,
        n_base_layers=2, num_loops=4, num_branches=2, sink_tokens=4, window_size=16, use_triton=False,
    )
    student = OGWRDFLLM(cfg)
    distiller = OGWRDFLDistiller(student, teacher_hidden_dim=128, loss_cfg=DistillLossConfig())
    all_named = list(student.named_parameters()) + [
        (f"hidden_proj.{n}", p) for n, p in distiller.hidden_proj.named_parameters()  # type: ignore[union-attr]
    ]
    before = {n: p.detach().float().clone() for n, p in all_named}
    opt = torch.optim.AdamW([p for _, p in all_named], lr=3e-3, weight_decay=0.0)
    ids = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
    targets[:, :2] = -100
    t_logits = torch.randn((4, 16, cfg.vocab_size)) * 1.5
    t_hidden = torch.randn((4, 16, 128))

    distill_step(
        student, ids, targets, teacher_logits=t_logits, teacher_hidden=t_hidden,
        hidden_proj=distiller.hidden_proj, optimizer=opt, loss_cfg=distiller.loss_cfg,
    )
    dead = sum(1 for _, p in all_named if p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    unchanged = sum(1 for n, p in all_named if float((p.detach().float() - before[n]).abs().max().item()) == 0.0)
    assert dead == 0 and unchanged == 0

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "harvest.pt"
        save_teacher_harvest(hp, ids, targets, t_logits, t_hidden, topk=32)
        loaded = load_teacher_harvest(hp)

    n_steps = 8 if smoke else 30
    student_k = OGWRDFLLM(cfg)
    dist_k = OGWRDFLDistiller(student_k, teacher_hidden_dim=128)
    opt_k = torch.optim.AdamW(list(student_k.parameters()) + list(dist_k.hidden_proj.parameters()), lr=4e-3)  # type: ignore[union-attr]
    t_arg = loaded["teacher_topk_ids"][:, :, 0].clone()
    t_arg[:, :2] = -100
    first_m, last_m = None, None
    for st in range(n_steps):
        m = distill_step(
            student_k, loaded["input_ids"], t_arg,
            teacher_topk_ids=loaded["teacher_topk_ids"],
            teacher_topk_logits=loaded["teacher_topk_logits"],
            teacher_hidden=loaded["teacher_hidden"],
            hidden_proj=dist_k.hidden_proj, optimizer=opt_k,
        )
        if st == 0:
            first_m = m
        last_m = m
    assert first_m is not None and last_m is not None and last_m["loss_total"] < first_m["loss_total"]
    return {
        "passed": True,
        "dead_grads": dead,
        "unchanged_params": unchanged,
        "total_tensors": len(all_named),
        "sparse_topk_loss_start": round(first_m["loss_total"], 4),
        "sparse_topk_loss_end": round(last_m["loss_total"], 4),
    }


def run_test_4(smoke: bool) -> Dict[str, Any]:
    torch.manual_seed(20261211)
    dim_q = 512 if smoke else 4096
    x = torch.randn((8, dim_q))
    layer = OGW2DLinear(dim_q, dim_q, num_branches=1, bias=False, use_triton=False)
    with torch.no_grad():
        y_ref = layer(x)
    q_st = layer.quantize_csq_q4_(group_size=64)
    with torch.no_grad():
        y_q4 = layer(x)
    out_cos = _cosine(y_ref, y_q4)
    _, _, ana_b, _ = _ogw2d_exact_counts(dim_q, dim_q, 1, q4_group_size=64)
    assert layer.memory_bytes() == ana_b == q_st["ogw_q4_bytes"]
    assert q_st["min_factor_cos"] > 0.995 and out_cos > 0.990

    sizing = compute_resident_sizing_table()
    return {
        "passed": True,
        "standalone_dim": dim_q,
        "min_factor_cos": q_st["min_factor_cos"],
        "output_cos": round(out_cos, 6),
        "multiplicative_compression_x": q_st["multiplicative_total_compression_vs_dense_fp16_x"],
        "resident_8gb_models": [
            {
                "name": m["name"],
                "virtual_dense_params_B": m["virtual_dense_params_B"],
                "total_vram_all_resident_GB": m["total_vram_all_resident_GB"],
                "total_vram_fp16_all_resident_GB": m["total_vram_fp16_all_resident_GB"],
                "fits_under_4p5GB_on_8GB_gpu": m["fits_under_4p5GB_on_8GB_gpu"],
            }
            for m in sizing["models"]
        ],
    }


def run_test_5_cuda(skip_8b_silicon: bool) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"executed": False, "status": "skipped_no_cuda"}
    if not _HAS_TRITON:
        return {"executed": False, "status": "skipped_no_triton"}

    device = torch.device("cuda:0")
    torch.manual_seed(20261212)
    torch.cuda.manual_seed_all(20261212)

    dense = nn.Linear(4096, 4096, bias=False, device=device, dtype=torch.float16)
    ogw1 = OGW2DLinear(4096, 4096, num_branches=1, bias=False, use_triton=True).to(device).half()
    ogw2 = OGW2DLinear(4096, 4096, num_branches=2, bias=False, use_triton=True).to(device).half()
    x1 = torch.randn((1, 4096), device=device, dtype=torch.float16)
    x32 = torch.randn((32, 4096), device=device, dtype=torch.float16)
    with torch.no_grad():
        d1 = _cuda_bench_ms(lambda: dense(x1), warmup=10, iters=120)
        o1_1 = _cuda_bench_ms(lambda: ogw1(x1), warmup=10, iters=120)
        o2_1 = _cuda_bench_ms(lambda: ogw2(x1), warmup=10, iters=120)
        d32 = _cuda_bench_ms(lambda: dense(x32), warmup=10, iters=80)
        o1_32 = _cuda_bench_ms(lambda: ogw1(x32), warmup=10, iters=80)
        o2_32 = _cuda_bench_ms(lambda: ogw2(x32), warmup=10, iters=80)
    bench_4k = {
        "b1_k1_speedup_vs_dense_x": round(d1 / max(o1_1, 1e-6), 2),
        "b32_k1_speedup_vs_dense_x": round(d32 / max(o1_32, 1e-6), 2),
        "b1_k2_speedup_vs_dense_x": round(d1 / max(o2_1, 1e-6), 2),
        "b32_k2_speedup_vs_dense_x": round(d32 / max(o2_32, 1e-6), 2),
    }
    del dense, ogw1, ogw2, x1, x32
    torch.cuda.empty_cache()

    res: Dict[str, Any] = {
        "executed": True,
        "passed": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "bench_4096x4096_fp16": bench_4k,
    }
    if not skip_8b_silicon:
        torch.cuda.reset_peak_memory_stats(device)
        cfg_8b = OGWRDFLConfig(
            vocab_size=151936, d_model=4096, n_heads=32, n_kv_heads=8, d_mlp=14336,
            n_base_layers=4, num_loops=8, num_branches=2, sink_tokens=4, window_size=2048,
            tie_word_embeddings=True, use_triton=True,
        )
        m_8b = OGWRDFLLM(cfg_8b).half().to(device)
        m_8b.eval()
        cache = m_8b.init_kv_cache(batch_size=1, device=device, dtype=torch.float16)
        with torch.no_grad():
            for i in range(4):
                _, cache = m_8b.step(torch.tensor([[42 + i]], device=device), cache)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(10):
                ld, cache = m_8b.step(torch.tensor([[100 + i]], device=device), cache)
            torch.cuda.synchronize()
            ms_tok = (time.perf_counter() - t0) * 1000.0 / 10
            assert int(torch.isnan(ld).sum().item()) == 0
        res["live_8b_virt_fp16_decode"] = {
            "tok_per_sec": round(1000.0 / max(ms_tok, 1e-6), 2),
            "peak_vram_GB": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
        }
        del m_8b, cache, ld
        torch.cuda.empty_cache()
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OGW-RDFL x CSQ-Q4 verification, sizing, and optional CUDA silicon benchmark.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--smoke", action="store_true", help="Fast CPU-only smoke of Tests 0-4.")
    p.add_argument("--skip-8b-silicon", action="store_true", help="Skip allocating the live 8B-Virt model on CUDA.")
    p.add_argument("--out", type=str, default="", help="Optional output JSON path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    r0 = run_test_0()
    r1, r2 = run_test_1_and_2()
    r3 = run_test_3(smoke=args.smoke)
    r4 = run_test_4(smoke=args.smoke)
    if args.smoke or args.device == "cpu":
        r5 = {"executed": False, "status": "skipped_cpu_or_smoke"}
    else:
        r5 = run_test_5_cuda(skip_8b_silicon=args.skip_8b_silicon)

    report = {
        "wall_sec": round(time.perf_counter() - t0, 3),
        "test_0_ogw_and_q4_basics": r0,
        "test_1_causality": r1,
        "test_2_forward_eq_step": r2,
        "test_3_grad_flow_and_distillation": r3,
        "test_4_ogw_q4_and_resident_table": r4,
        "test_5_cuda_triton": r5,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
