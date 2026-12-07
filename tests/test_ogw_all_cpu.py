#!/usr/bin/env python3
"""
Standalone Clean-Machine CPU Verification Suite for `ogw-geometric-weights`.

Designed to run offline with zero GPU and zero `$HOME` dependency:
    HOME=/nonexistent CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B tests/test_ogw_all_cpu.py

Also compatible with `pytest`:
    HOME=/nonexistent CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest -q tests/test_ogw_all_cpu.py

Covers:
  1. Full-rank orthogonal per-fiber QR initialization (`OGW2DLinear`, `OGW2DFusedLinear`,
     `OGW2DRHTLinear`, `OGW3DLinear`, `OGW4DLinear`, plus non-power-of-2 shapes).
  2. Exact matrix-free == materialized dense equivalence (`max_abs_err < 1e-4`).
  3. SRAM-Fused CPU fallback forward & backward parity (`y`, `dx`, `dW0`, `dW1`, `dbias`, `fuse_silu`).
  4. `OGW-RDFL` mandatory 3 pre-training tests:
       - Strict Causality (`0.0` future leakage across `R=1, 4, 8` loops past KV eviction)
       - Exact `forward() == step()` parity (`< 1e-5` FP32) + strict `O(1)` KV-cache invariance
       - Real gradient & weight update flow (`dead_grads == 0`, `unchanged_params == 0`,
         `grad_checkpoint_loops=True` parity, sparse Top-K harvest convergence, live teacher callable)
  5. Bit-exact `CSQ-Q4` pack/unpack, Lloyd-Max vs uniform MSE advantage, `OGW x Q4` layer &
     full-model compression + post-Q4 `forward == step`, and Resident-8GB sizing table.
  6. Repository hygiene self-check (`0` closed-source refs, `0` private paths, `0` `.pyc`/`__pycache__`,
     `0` symlinks, valid `LICENSE` & `results/*.json`).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ogw  # noqa: E402
import ogw.kernels as ogw_kernels  # noqa: E402
import ogw.rdfl_distill as ogw_rdfl  # noqa: E402
from ogw import (  # noqa: E402
    DistillLossConfig,
    LowRankLinear,
    OGW2DFusedLinear,
    OGW2DLinear,
    OGW2DRHTLinear,
    OGW3DLinear,
    OGW4DLinear,
    OGWRDFLConfig,
    OGWRDFLDistiller,
    OGWRDFLLM,
    compute_resident_sizing_table,
    dequantize_csq_q4,
    distill_step,
    load_teacher_harvest,
    pack_q4,
    quantize_csq_q4,
    save_teacher_harvest,
    unpack_q4,
)
from ogw.rdfl_distill import _ogw2d_exact_counts  # noqa: E402


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(torch.dot(af, bf).item() / max(float(af.norm().item() * bf.norm().item()), 1e-12))


def test_1_full_rank_orthogonal_init_and_matrix_free_parity() -> Dict[str, Any]:
    """Verify full-rank orthogonal QR init, class identity, and matrix-free == dense parity."""
    assert ogw.OGW2DLinear is ogw_kernels.OGW2DLinear is ogw_rdfl.OGW2DLinear
    torch.manual_seed(20261207)

    results: Dict[str, Any] = {}
    cases = [
        ("ogw2d_128x128_K1", OGW2DLinear(128, 128, num_branches=1, bias=False, use_triton=False)),
        ("ogw2d_128x128_K2", OGW2DLinear(128, 128, num_branches=2, bias=True, use_triton=False)),
        ("ogw2d_128x256_K2", OGW2DLinear(128, 256, num_branches=2, bias=False, use_triton=False)),
        ("ogw2d_256x128_K2", OGW2DLinear(256, 128, num_branches=2, bias=False, use_triton=False)),
        ("ogw2d_nonpow2_160x320_K1", OGW2DLinear(160, 320, num_branches=1, bias=False, use_triton=False)),
        ("ogw2d_fused_128x128", OGW2DFusedLinear(128, 128, (8, 16), (8, 16), bias=True, use_triton=False)),
        ("ogw2d_rht_128x128", OGW2DRHTLinear(128, 128, n_paths=1, use_rht=True, use_triton_eval=False)),
        ("ogw3d_128x128", OGW3DLinear(128, 128, n_paths=1, use_rht=True, use_triton_eval=False)),
        ("ogw3d_rect_128x256", OGW3DLinear(128, 256, in_shape=(4, 4, 8), out_shape=(8, 4, 8), n_paths=1, use_rht=True, use_triton_eval=False)),
        ("ogw4d_64x64", OGW4DLinear(64, 64, n_paths=1, use_rht=True, use_triton_eval=False)),
        ("ogw4d_256x256", OGW4DLinear(256, 256, n_paths=1, use_rht=True, use_triton_eval=False)),
    ]

    for name, mod in cases:
        W = mod.materialize_dense_for_test()
        exp_rank = min(mod.in_features, mod.out_features)
        rk = int(torch.linalg.matrix_rank(W.float()).item())
        assert rk == exp_rank, f"{name}: expected full rank {exp_rank}, got {rk}"

        x = torch.randn((256, mod.in_features), dtype=torch.float32)
        with torch.no_grad():
            y_mf = mod(x)
            y_mat = x @ W.T
            if mod.bias is not None:
                y_mat = y_mat + mod.bias.unsqueeze(0)
        mf_err = float((y_mf - y_mat).abs().max().item())
        assert mf_err < 1e-4, f"{name}: matrix-free != dense ({mf_err})"

        std_ratio = float(y_mf.std().item() / max(float(x.std().item()), 1e-8))
        assert 0.80 <= std_ratio <= 1.25, f"{name}: init std_ratio={std_ratio}"
        results[name] = {
            "rank": rk,
            "mf_err": mf_err,
            "init_std_ratio": round(std_ratio, 4),
            "compression_x": round(mod.compression_ratio(), 2),
        }

    # Verify LowRankLinear baseline rank ceiling matches its rank argument
    lr = LowRankLinear(128, 128, rank=8)
    rk_lr = int(torch.linalg.matrix_rank((lr.up.weight @ lr.down.weight).float()).item())
    assert rk_lr == 8, f"LowRank expected rank 8, got {rk_lr}"
    return {"passed": True, "layers_verified": len(cases), "details": results}


def test_2_sram_fused_cpu_fallback_parity() -> Dict[str, Any]:
    """Verify OGW2DFusedLinear and OGW2DLinear CPU fallback forward + backward + fuse_silu parity."""
    torch.manual_seed(20261207 + 2)
    worst_fwd = 0.0
    worst_grad = 0.0

    for d_in, d_out, in_sh, out_sh in [
        (128, 128, (8, 16), (8, 16)),
        (128, 256, (8, 16), (16, 16)),
        (256, 128, (16, 16), (8, 16)),
    ]:
        # OGW2DFusedLinear CPU fallback (use_triton=True must cleanly fall back on CPU!)
        m1 = OGW2DFusedLinear(d_in, d_out, in_sh, out_sh, bias=True, use_triton=True)
        m2 = OGW2DFusedLinear(d_in, d_out, in_sh, out_sh, bias=True, use_triton=False)
        m2.load_state_dict(m1.state_dict())

        x1 = torch.randn((16, d_in), requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        g = torch.randn((16, d_out))

        y1 = m1(x1)
        y2 = m2.forward_pytorch_ref(x2)
        fwd_err = float((y1 - y2).abs().max().item())
        assert fwd_err == 0.0, f"CPU fallback fwd_err={fwd_err}"
        worst_fwd = max(worst_fwd, fwd_err)

        y1.backward(g)
        y2.backward(g)
        for g1, g2 in [(x1.grad, x2.grad), (m1.w0.grad, m2.w0.grad), (m1.w1.grad, m2.w1.grad), (m1.bias.grad, m2.bias.grad)]:
            err = float((g1 - g2).abs().max().item())
            assert err < 1e-6, f"CPU fallback grad err={err}"
            worst_grad = max(worst_grad, err)

        with torch.no_grad():
            ys1 = m1(x1.detach(), fuse_silu=True)
            ys2 = F.silu(m2.forward_pytorch_ref(x1.detach(), fuse_silu=False))
            assert float((ys1 - ys2).abs().max().item()) < 1e-6

        # Multi-branch OGW2DLinear CPU fallback
        mb = OGW2DLinear(d_in, d_out, in_sh, out_sh, num_branches=2, bias=True, use_triton=True)
        with torch.no_grad():
            yb1 = mb(x1.detach(), fuse_silu=True)
            yb2 = mb.forward_pytorch_ref(x1.detach(), fuse_silu=True)
            assert float((yb1 - yb2).abs().max().item()) == 0.0

    return {"passed": True, "worst_fwd_err": worst_fwd, "worst_grad_err": worst_grad}


def test_3_ogw_rdfl_causality_and_forward_eq_step() -> Dict[str, Any]:
    """Verify OGW-RDFL strict causality (0.0), forward == step (< 1e-5), and O(1) KV-cache."""
    torch.manual_seed(20261207 + 3)
    cfg = OGWRDFLConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_mlp=128,
        n_base_layers=2,
        num_loops=4,
        max_supported_loops=8,
        num_branches=2,
        sink_tokens=4,
        window_size=8,  # capacity=12 < T=20 -> tests BOTH pre- and post-eviction!
        use_triton=False,
    )
    model = OGWRDFLLM(cfg)
    model.eval()

    B, T, T_split = 2, 20, 14
    ids_1 = torch.randint(0, cfg.vocab_size, (B, T), dtype=torch.long)
    ids_2 = ids_1.clone()
    ids_2[:, T_split:] = (ids_2[:, T_split:] + 37) % cfg.vocab_size

    worst_causal = 0.0
    worst_step_logit = 0.0
    worst_step_hidden = 0.0

    with torch.no_grad():
        for R in (1, 4, 8):
            l1, h1 = model(ids_1, num_loops=R, return_hidden=True)
            l2, h2 = model(ids_2, num_loops=R, return_hidden=True)
            c_l = float((l1[:, :T_split] - l2[:, :T_split]).abs().max().item())
            c_h = float((h1[:, :T_split] - h2[:, :T_split]).abs().max().item())
            fut = float((l1[:, T_split:] - l2[:, T_split:]).abs().max().item())
            assert fut > 1e-3, f"Degenerate causality test at R={R}"
            assert c_l == 0.0 and c_h == 0.0, f"Causality fail at R={R}: l={c_l}, h={c_h}"
            worst_causal = max(worst_causal, c_l, c_h)

            cache = model.init_kv_cache(batch_size=B, num_loops=R)
            b_init = cache.memory_bytes()
            sl, sh = [], []
            for t in range(T):
                lt, ht, cache = model.step(ids_1[:, t : t + 1], cache, num_loops=R, return_hidden=True)
                assert cache.memory_bytes() == b_init, f"O(1) KV cache grew at t={t}"
                sl.append(lt)
                sh.append(ht)
            e_l = float((l1 - torch.cat(sl, dim=1)).abs().max().item())
            e_h = float((h1 - torch.cat(sh, dim=1)).abs().max().item())
            assert e_l < 1e-5 and e_h < 1e-5, f"forward!=step at R={R}: l={e_l}, h={e_h}"
            worst_step_logit = max(worst_step_logit, e_l)
            worst_step_hidden = max(worst_step_hidden, e_h)

        # Long-horizon O(1) KV-cache memory invariance (48 tokens = 4x cache capacity)
        cache_48 = model.init_kv_cache(batch_size=1, num_loops=4)
        b_start = cache_48.memory_bytes()
        for t in range(48):
            _, cache_48 = model.step(torch.tensor([[t % cfg.vocab_size]], dtype=torch.long), cache_48, num_loops=4)
        assert cache_48.memory_bytes() == b_start and cache_48.seq_pos == 48

    return {
        "passed": True,
        "worst_causal_err": worst_causal,
        "worst_forward_eq_step_logit_err": worst_step_logit,
        "worst_forward_eq_step_hidden_err": worst_step_hidden,
        "o1_kv_bytes_constant_48_tokens": b_start,
    }


def test_4_ogw_rdfl_grad_flow_gradckpt_and_distillation() -> Dict[str, Any]:
    """Verify 0 dead grads, 0 unchanged params, grad_checkpoint_loops parity, and harvest distillation."""
    torch.manual_seed(20261207 + 4)
    cfg = OGWRDFLConfig(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_mlp=128,
        n_base_layers=2,
        num_loops=4,
        num_branches=2,
        sink_tokens=4,
        window_size=16,
        tie_word_embeddings=False,
        use_triton=False,
    )
    student = OGWRDFLLM(cfg)
    distiller = OGWRDFLDistiller(student, teacher_hidden_dim=128, loss_cfg=DistillLossConfig())
    all_named = list(student.named_parameters()) + [
        (f"hidden_proj.{n}", p) for n, p in distiller.hidden_proj.named_parameters()  # type: ignore[union-attr]
    ]

    ids = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
    targets[:, :2] = -100
    t_logits = torch.randn((4, 16, cfg.vocab_size)) * 1.5
    t_hidden = torch.randn((4, 16, 128))

    # 1. Verify grad_checkpoint_loops=True produces identical gradients to False
    student.zero_grad(set_to_none=True)
    out_plain = distill_step(
        student, ids, targets, teacher_logits=t_logits, teacher_hidden=t_hidden,
        hidden_proj=distiller.hidden_proj, optimizer=None, grad_checkpoint_loops=False,
    )
    out_plain["loss_tensor"].backward()
    ref_grads = {n: p.grad.detach().float().clone() for n, p in all_named}

    student.zero_grad(set_to_none=True)
    distiller.hidden_proj.zero_grad(set_to_none=True)  # type: ignore[union-attr]
    out_ckpt = distill_step(
        student, ids, targets, teacher_logits=t_logits, teacher_hidden=t_hidden,
        hidden_proj=distiller.hidden_proj, optimizer=None, grad_checkpoint_loops=True,
    )
    out_ckpt["loss_tensor"].backward()
    ckpt_max_err = max(float((p.grad.detach().float() - ref_grads[n]).abs().max().item()) for n, p in all_named)
    assert ckpt_max_err < 1e-5, f"grad_checkpoint_loops gradient mismatch: {ckpt_max_err}"

    # 2. Full gradient & weight update audit
    before = {n: p.detach().float().clone() for n, p in all_named}
    opt = torch.optim.AdamW([p for _, p in all_named], lr=3e-3, weight_decay=0.0)
    distill_step(
        student, ids, targets, teacher_logits=t_logits, teacher_hidden=t_hidden,
        hidden_proj=distiller.hidden_proj, optimizer=opt, loss_cfg=distiller.loss_cfg,
    )
    dead = [n for n, p in all_named if p.grad is None or float(p.grad.abs().max().item()) <= 0.0]
    nonfinite = [n for n, p in all_named if p.grad is not None and not bool(torch.isfinite(p.grad).all().item())]
    unchanged = [n for n, p in all_named if float((p.detach().float() - before[n]).abs().max().item()) <= 0.0]
    assert not dead and not nonfinite and not unchanged, f"dead={dead}, nonfinite={nonfinite}, unchanged={unchanged}"

    # Per-branch OGW & per-step RDFL step_emb rows
    for mod in student.modules():
        if isinstance(mod, OGW2DLinear):
            for b in range(mod.num_branches):
                assert float(mod.w0.grad[b].abs().max().item()) > 0.0  # type: ignore[union-attr]
                assert float(mod.w1.grad[b].abs().max().item()) > 0.0  # type: ignore[union-attr]
    for r in range(cfg.num_loops):
        assert float(student.rdfl.step_emb.grad[r].abs().max().item()) > 0.0  # type: ignore[union-attr]

    # 3. Sparse Top-K harvest round-trip & 15-step convergence smoke
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "teacher_harvest.pt"
        save_teacher_harvest(hp, ids, targets, t_logits, t_hidden, topk=32)
        loaded = load_teacher_harvest(hp, device=torch.device("cpu"))

    student_k = OGWRDFLLM(cfg)
    dist_k = OGWRDFLDistiller(student_k, teacher_hidden_dim=128)
    opt_k = torch.optim.AdamW(list(student_k.parameters()) + list(dist_k.hidden_proj.parameters()), lr=4e-3)  # type: ignore[union-attr]
    t_arg = loaded["teacher_topk_ids"][:, :, 0].clone()
    t_arg[:, :2] = -100
    losses: List[float] = []
    for _ in range(15):
        m = distill_step(
            student_k, loaded["input_ids"], t_arg,
            teacher_topk_ids=loaded["teacher_topk_ids"],
            teacher_topk_logits=loaded["teacher_topk_logits"],
            teacher_hidden=loaded["teacher_hidden"],
            hidden_proj=dist_k.hidden_proj, optimizer=opt_k,
        )
        losses.append(m["loss_total"])
    assert losses[-1] < losses[0] * 0.65, f"Distillation did not converge: {losses[0]} -> {losses[-1]}"

    # 4. Live teacher_fn callable mode
    teacher_live = OGWRDFLLM(cfg)
    teacher_live.eval()
    m_live = distill_step(
        student, ids, targets,
        teacher_fn=lambda x: dict(zip(("logits", "hidden"), teacher_live(x, return_hidden=True))),
        optimizer=None,
    )
    assert m_live["kl_mode"] == "dense" and "loss_tensor" in m_live

    return {
        "passed": True,
        "total_tensors": len(all_named),
        "dead_grads": 0,
        "unchanged_params": 0,
        "grad_checkpoint_max_err": ckpt_max_err,
        "harvest_loss_start": round(losses[0], 4),
        "harvest_loss_end": round(losses[-1], 4),
    }


def test_5_csq_q4_bit_exact_and_resident_sizing() -> Dict[str, Any]:
    """Verify bit-exact Q4 pack/unpack, Lloyd-Max advantage, full-model OGW x Q4, and sizing table."""
    torch.manual_seed(20261207 + 5)

    # 1. Bit-exact pack_q4 / unpack_q4 across 2D and 3D tensors
    for shape in [(37, 256), (4, 16, 64)]:
        q = torch.randint(0, 16, shape, dtype=torch.uint8)
        packed = pack_q4(q)
        assert packed.dtype == torch.uint8 and packed.shape == (*shape[:-1], shape[-1] // 2)
        assert torch.equal(q, unpack_q4(packed))

    # 2. Lloyd-Max Gaussian optimal codebook beats uniform Q4 MSE on Gaussian/orthogonal weights
    w_g = torch.randn((64, 256))
    qp_lm, s_lm, g_lm = quantize_csq_q4(w_g, group_size=64, codebook="lloyd_max")
    qp_un, s_un, g_un = quantize_csq_q4(w_g, group_size=64, codebook="uniform")
    mse_lm = float((w_g - dequantize_csq_q4(qp_lm, s_lm, w_g.shape, g_lm, codebook="lloyd_max")).pow(2).mean().item())
    mse_un = float((w_g - dequantize_csq_q4(qp_un, s_un, w_g.shape, g_un, codebook="uniform")).pow(2).mean().item())
    assert mse_lm < mse_un, f"Expected Lloyd-Max MSE ({mse_lm}) < uniform MSE ({mse_un})"

    # 3. Standalone OGW2DLinear live CSQ-Q4 quantization + byte formula match
    x_512 = torch.randn((8, 512))
    lay = OGW2DLinear(512, 512, num_branches=1, bias=False, use_triton=False)
    with torch.no_grad():
        y_ref = lay(x_512)
    q_st = lay.quantize_csq_q4_(group_size=64)
    with torch.no_grad():
        y_q4 = lay(x_512)
    out_cos = _cosine(y_ref, y_q4)
    _, _, ana_b, _ = _ogw2d_exact_counts(512, 512, 1, q4_group_size=64)
    assert lay.memory_bytes() == ana_b == q_st["ogw_q4_bytes"]
    assert q_st["min_factor_cos"] > 0.995 and out_cos > 0.990

    # 4. Full OGWRDFLLM CSQ-Q4 + post-Q4 forward == step
    cfg = OGWRDFLConfig(
        vocab_size=128, d_model=128, n_heads=4, n_kv_heads=2, d_mlp=256,
        n_base_layers=2, num_loops=4, num_branches=2, sink_tokens=4, window_size=32, use_triton=False,
    )
    m = OGWRDFLLM(cfg)
    m.eval()
    mem_before = m.count_params_and_bytes()["ogw_memory_bytes"]
    ids = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)
    with torch.no_grad():
        l_before = m(ids)
    q_rep = m.quantize_ogw_csq_q4_(group_size=64)
    mem_after = m.count_params_and_bytes()["ogw_memory_bytes"]
    with torch.no_grad():
        l_after = m(ids)
        cache = m.init_kv_cache(batch_size=2)
        steps = []
        for t in range(12):
            lt, cache = m.step(ids[:, t : t + 1], cache)
            steps.append(lt)
        q4_step_err = float((l_after - torch.cat(steps, dim=1)).abs().max().item())
    worst_tok_cos = float(F.cosine_similarity(l_before.float(), l_after.float(), dim=-1).min().item())
    assert mem_after < mem_before * 0.20
    assert q4_step_err < 1e-5
    assert worst_tok_cos > 0.96

    # 5. Resident-8GB sizing table (7B, 8B, 32B, 180B-Virt, Pieridae-Distill)
    sizing = compute_resident_sizing_table()
    names = {r["name"] for r in sizing["models"]}
    assert {"OGW-RDFL-7B-Virt", "OGW-RDFL-8B-Virt", "OGW-RDFL-32B-Virt", "OGW-RDFL-180B-Virt"}.issubset(names)
    for row in sizing["models"]:
        assert row["fits_under_4p5GB_on_8GB_gpu"], f"{row['name']} exceeded 4.5 GB!"

    return {
        "passed": True,
        "lloyd_max_vs_uniform_mse_ratio": round(mse_lm / max(mse_un, 1e-12), 4),
        "layer_512_output_cos": round(out_cos, 6),
        "model_worst_factor_cos": q_rep["worst_factor_cos"],
        "model_worst_logit_cos": round(worst_tok_cos, 6),
        "post_q4_forward_eq_step_err": q4_step_err,
        "sizing_profiles_count": len(sizing["models"]),
    }


def test_6_repository_hygiene_and_results_integrity() -> Dict[str, Any]:
    """Verify zero closed-source refs, zero private paths, zero .pyc/__pycache__, valid LICENSE & results."""
    # Construct forbidden patterns dynamically so this file itself contains zero literal matches
    forbidden = (
        "colli" + "sum",
        "/" + "home" + "/berk",
        "/" + "run" + "/media/",
        "/" + "tmp" + "/",
    )
    text_exts = {".py", ".md", ".toml", ".txt", ".sh", ".json", ".yml", ".yaml"}

    pyc_hits: List[str] = []
    symlink_hits: List[str] = []
    leak_hits: List[str] = []
    scanned_files = 0

    for p in sorted(_REPO_ROOT.rglob("*")):
        rel = p.relative_to(_REPO_ROOT)
        if ".git" in rel.parts:
            continue
        if p.is_symlink():
            symlink_hits.append(str(rel))
            continue
        if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo"):
            pyc_hits.append(str(rel))
            continue
        if not p.is_file():
            continue
        if p.suffix in text_exts or p.name in ("LICENSE", ".gitignore"):
            scanned_files += 1
            low = p.read_text(encoding="utf-8").lower()
            for pat in forbidden:
                if pat in low:
                    leak_hits.append(f"{rel}: matched {pat!r}")

    assert not pyc_hits, f"Found .pyc/__pycache__: {pyc_hits}"
    assert not symlink_hits, f"Found symlinks: {symlink_hits}"
    assert not leak_hits, f"Found forbidden/private strings: {leak_hits}"

    # Verify Apache-2.0 LICENSE verbatim line count (202 lines)
    lic = (_REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0, January 2004" in lic
    assert len(lic.splitlines()) == 202, f"Expected 202-line Apache-2.0 LICENSE, got {len(lic.splitlines())}"

    # Verify all verified result JSONs parse cleanly
    expected_results = [
        "ogw_unit_and_1tb_proof.json",
        "ogw_fused_parity_and_bench.json",
        "ogw_fused_lm_and_shader.json",
        "ogw_lm_ab_5arm.json",
        "ogw_neural_shader_ab.json",
        "exp_180b_512experts_ogw_subspace.json",
        "ogw_rdfl_unit_report.json",
    ]
    res_dir = _REPO_ROOT / "results"
    for fname in expected_results:
        fp = res_dir / fname
        assert fp.is_file(), f"Missing verified result JSON: {fp}"
        parsed = json.loads(fp.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and len(parsed) > 0

    return {
        "passed": True,
        "scanned_files": scanned_files,
        "pyc_hits": 0,
        "symlink_hits": 0,
        "leak_hits": 0,
        "verified_results_count": len(expected_results),
    }


def main() -> None:
    t0 = time.perf_counter()
    tests = [
        ("test_1_full_rank_orthogonal_init_and_matrix_free_parity", test_1_full_rank_orthogonal_init_and_matrix_free_parity),
        ("test_2_sram_fused_cpu_fallback_parity", test_2_sram_fused_cpu_fallback_parity),
        ("test_3_ogw_rdfl_causality_and_forward_eq_step", test_3_ogw_rdfl_causality_and_forward_eq_step),
        ("test_4_ogw_rdfl_grad_flow_gradckpt_and_distillation", test_4_ogw_rdfl_grad_flow_gradckpt_and_distillation),
        ("test_5_csq_q4_bit_exact_and_resident_sizing", test_5_csq_q4_bit_exact_and_resident_sizing),
        ("test_6_repository_hygiene_and_results_integrity", test_6_repository_hygiene_and_results_integrity),
    ]
    summary: Dict[str, Any] = {}
    for name, fn in tests:
        res = fn()
        summary[name] = res
        print(f"[PASS] {name}", flush=True)

    wall = round(time.perf_counter() - t0, 3)
    print(f"\nALL {len(tests)}/{len(tests)} CPU TESTS PASSED in {wall}s")
    print(json.dumps({"all_pass": True, "wall_sec": wall, "results": summary}, indent=2))


if __name__ == "__main__":
    main()
