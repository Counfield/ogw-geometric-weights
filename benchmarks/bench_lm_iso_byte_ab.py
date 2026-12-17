#!/usr/bin/env python3
"""
Controlled 5-Arm (+ SRAM-Fused) Iso-Byte Language Modeling A/B Benchmark.

Compares matched parameter budgets on byte-level causal language modeling:
  1. `Dense_IsoByte`      (~1.77M real params, D=164) — standard dense at equal byte budget
  2. `LowRank_IsoByte`    (~1.82M real params, D=512) — classical low-rank at equal byte budget
  3. `OGW_2D_MultiDim`    (~1.80M real params, 16.1M virtual, D=512, full rank)
  4. `OGW_3D_Extreme`     (~1.12M real params, 16.1M virtual, D=512, 14.5x compression, full rank)
  5. `Dense_Wide_Ceiling` (~16.1M real params, D=512) — uncompressed dense upper bound
  6. `OGW_2D_Fused_Triton` (~1.78M real params, 16.1M virtual, D=512, SRAM-Fused Triton)

Data protocol:
  - Pass `--data-path <dir-or-file>` to train/evaluate on any local UTF-8 `.py`/`.md`/`.txt`
    corpus with deterministic hash-based file splitting, SHA-256 deduplication, and strict
    0 full-chunk AND 0 64-byte half-chunk overlap between train and validation.
  - When `--data-path` is omitted, automatically generates a deterministic multi-domain
    (structured code + prose + math) synthetic UTF-8 byte corpus with strict train/val
    disjointness so the benchmark runs 100% standalone out-of-the-box.

Usage:
  python3 -B benchmarks/bench_lm_iso_byte_ab.py --smoke
  python3 -B benchmarks/bench_lm_iso_byte_ab.py --data-path ./ogw --device cuda --out results/custom_lm.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ogw import LowRankLinear, OGW2DFusedLinear, OGW2DRHTLinear, OGW3DLinear, RMSNorm  # noqa: E402


# =============================================================================
# 1. Leak-Free Corpus Loader (`--data-path` or Built-In Synthetic Fallback)
# =============================================================================

EXCLUDED_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules", "target", "build", "dist"}


def build_synthetic_disjoint_corpus(
    seq_len: int = 256,
    n_train_chunks: int = 2048,
    n_val_chunks: int = 256,
    seed: int = 20261207,
) -> Dict[str, Any]:
    """Deterministic multi-domain (Python/math/prose) UTF-8 byte corpus with strict 0-overlap."""
    rng = np.random.default_rng(seed)
    chunk_len = seq_len + 1

    def _gen_chunks(count: int, split_tag: str, offset: int) -> List[bytes]:
        out: List[bytes] = []
        buf = bytearray()
        idx = offset
        while len(out) < count:
            a = int(rng.integers(2, 97))
            b = int(rng.integers(3, 89))
            c = a * b + (idx % 17)
            mode = idx % 3
            if mode == 0:
                line = (
                    f"def op_{split_tag}_{idx}(x, k={a}):\n"
                    f"    acc = (x * {a} + {b}) % {c + 7}\n"
                    f"    return acc ^ ({idx} & 255)\n\n"
                )
            elif mode == 1:
                line = (
                    f"# Note {split_tag}-{idx}: rank={a}, fold=({b}, {a}), "
                    f"residual={(c % 1000) / 1000.0:.3f}, converged=True.\n"
                )
            else:
                line = (
                    f"Equation [{split_tag}:{idx}]: {a} * {b} + {idx % 17} = {c}; "
                    f"norm_ratio = {1.0 + ((idx % 9) - 4) * 0.005:.3f}.\n"
                )
            buf.extend(line.encode("utf-8"))
            while len(buf) >= chunk_len and len(out) < count:
                out.append(bytes(buf[:chunk_len]))
                del buf[:chunk_len]
            idx += 1
        return out

    tr_raw = _gen_chunks(n_train_chunks, "tr", offset=0)
    va_raw = _gen_chunks(n_val_chunks, "va", offset=1_000_000)

    tr_set = set(tr_raw)
    va_set = set(va_raw)
    assert len(tr_set & va_set) == 0, "Synthetic train/val overlap detected!"

    train_arr = np.stack([np.frombuffer(c, dtype=np.uint8) for c in tr_raw], axis=0)
    val_arr = np.stack([np.frombuffer(c, dtype=np.uint8) for c in va_raw], axis=0)
    return {
        "train": torch.from_numpy(train_arr.copy()),
        "val": torch.from_numpy(val_arr.copy()),
        "audit": {
            "source": "builtin_synthetic_multidomain_utf8",
            "train_chunks": int(train_arr.shape[0]),
            "val_chunks": int(val_arr.shape[0]),
            "seq_len": seq_len,
            "overlap_count": 0,
        },
    }


def load_disjoint_corpus_from_path(
    data_path: Path,
    seq_len: int = 256,
    max_train_chunks: int = 24000,
    max_val_chunks: int = 1024,
    val_mod: int = 5,
    seed: int = 20261207,
) -> Dict[str, Any]:
    """Load real UTF-8 text/code from a file or directory with SHA-256 dedup & 0-overlap filter."""
    root = data_path.resolve()
    chunk_len = seq_len + 1
    seen_sha: set[str] = set()
    raw_chunks: Dict[str, List[bytes]] = {"train": [], "val": []}
    file_counts = {"train": 0, "val": 0}

    files = [root] if root.is_file() else sorted(root.rglob("*"))
    valid_docs: List[tuple[str, bytes]] = []
    for p in files:
        if p.is_symlink() or not p.is_file():
            continue
        if root.is_dir():
            rel = p.relative_to(root)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            if p.suffix not in (".py", ".md", ".txt", ".rst", ".json"):
                continue
        raw = p.read_bytes()
        if len(raw) < chunk_len:
            continue
        sha = hashlib.sha256(raw).hexdigest()
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        valid_docs.append((sha, raw))

    # Deterministic hash-ordered split guaranteeing both train and val are populated
    valid_docs.sort(key=lambda item: item[0])
    if len(valid_docs) == 1:
        _, raw = valid_docs[0]
        n_ch = len(raw) // chunk_len
        split_cut = max(1, int(n_ch * 0.8))
        file_counts["train"] = 1
        file_counts["val"] = 1
        for i in range(n_ch):
            if i == split_cut:
                continue  # leave 1-chunk buffer between train and val
            sp = "train" if i < split_cut else "val"
            raw_chunks[sp].append(raw[i * chunk_len : (i + 1) * chunk_len])
    else:
        for doc_idx, (_, raw) in enumerate(valid_docs):
            sp = "val" if (doc_idx % val_mod == 0) else "train"
            file_counts[sp] += 1
            n_ch = len(raw) // chunk_len
            for i in range(n_ch):
                raw_chunks[sp].append(raw[i * chunk_len : (i + 1) * chunk_len])

    # Strict 0-overlap filter (full chunk + 64-byte windows when seq_len >= 64)
    train_full = set(raw_chunks["train"])
    sub = min(64, chunk_len // 2)
    train_sub: set[bytes] = set()
    for c in raw_chunks["train"]:
        train_sub.add(c[:sub])
        train_sub.add(c[-sub:])

    val_clean = [
        c for c in raw_chunks["val"]
        if (c not in train_full and c[:sub] not in train_sub and c[-sub:] not in train_sub)
    ]
    if len(raw_chunks["train"]) < 16 or len(val_clean) < 8:
        raise ValueError(
            f"Insufficient disjoint corpus chunks at {data_path}: "
            f"train={len(raw_chunks['train'])}, val={len(val_clean)}"
        )

    rng = np.random.default_rng(seed)
    tr_idx = rng.permutation(len(raw_chunks["train"]))[:max_train_chunks]
    va_idx = rng.permutation(len(val_clean))[:max_val_chunks]

    train_arr = np.stack([np.frombuffer(raw_chunks["train"][i], dtype=np.uint8) for i in tr_idx], axis=0)
    val_arr = np.stack([np.frombuffer(val_clean[i], dtype=np.uint8) for i in va_idx], axis=0)

    val_set = {bytes(row.tobytes()) for row in val_arr}
    tr_set = {bytes(row.tobytes()) for row in train_arr}
    assert len(val_set & tr_set) == 0, "Train/val leakage detected!"

    return {
        "train": torch.from_numpy(train_arr.copy()),
        "val": torch.from_numpy(val_arr.copy()),
        "audit": {
            "source": "user_data_path",
            "train_files": file_counts["train"],
            "val_files": file_counts["val"],
            "train_chunks": int(train_arr.shape[0]),
            "val_chunks": int(val_arr.shape[0]),
            "seq_len": seq_len,
            "overlap_count": 0,
        },
    }


# =============================================================================
# 2. Causal Transformer LM Supporting Dense / LowRank / OGW-2D / OGW-3D / Fused
# =============================================================================

def _make_linear(kind: str, d_in: int, d_out: int, lr_rank_sq: int = 24, lr_rank_mlp: int = 31) -> nn.Module:
    if kind == "dense":
        m = nn.Linear(d_in, d_out, bias=False)
        nn.init.normal_(m.weight, std=0.02)
        return m
    if kind == "lowrank":
        r = lr_rank_sq if d_in == d_out else lr_rank_mlp
        return LowRankLinear(d_in, d_out, rank=r, bias=False)
    if kind == "ogw2d":
        return OGW2DRHTLinear(d_in, d_out, n_paths=1, use_rht=True, use_triton_eval=False)
    if kind == "ogw3d":
        return OGW3DLinear(d_in, d_out, n_paths=1, use_rht=True, use_triton_eval=False)
    if kind == "ogw2d_fused":
        return OGW2DFusedLinear(d_in, d_out, bias=False)
    raise ValueError(f"Unknown linear kind: {kind}")


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, kind: str, lr_rank_sq: int = 24, lr_rank_mlp: int = 31):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.q_proj = _make_linear(kind, d_model, d_model, lr_rank_sq, lr_rank_mlp)
        self.k_proj = _make_linear(kind, d_model, d_model, lr_rank_sq, lr_rank_mlp)
        self.v_proj = _make_linear(kind, d_model, d_model, lr_rank_sq, lr_rank_mlp)
        self.o_proj = _make_linear(kind, d_model, d_model, lr_rank_sq, lr_rank_mlp)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = _make_linear(kind, d_model, d_mlp, lr_rank_sq, lr_rank_mlp)
        self.w_up = _make_linear(kind, d_model, d_mlp, lr_rank_sq, lr_rank_mlp)
        self.w_down = _make_linear(kind, d_mlp, d_model, lr_rank_sq, lr_rank_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class ByteTransformerLM(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_mlp: int,
        kind: str,
        max_seq_len: int = 256,
        vocab_size: int = 256,
        lr_rank_sq: int = 24,
        lr_rank_mlp: int = 31,
    ):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            CausalBlock(d_model, n_heads, d_mlp, kind, lr_rank_sq, lr_rank_mlp) for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def virtual_dense_params(self) -> int:
        emb_head = self.tok_emb.weight.numel() + self.pos_emb.weight.numel() + self.lm_head.weight.numel() + self.norm_f.weight.numel()
        blk_virt = 0
        for blk in self.blocks:
            d = blk.d_model
            dm = blk.w_gate.out_features
            blk_virt += 4 * d * d + 3 * d * dm + 2 * d
        return emb_head + blk_virt


def verify_lm_unit_gates(device: torch.device, d_model: int = 128) -> Dict[str, Any]:
    """Mandatory pre-training 3 unit gates: causality == 0.0, prefix parity, 0 dead grads."""
    torch.manual_seed(1234)
    model = ByteTransformerLM(
        d_model=d_model, n_layers=2, n_heads=4, d_mlp=d_model * 2, kind="ogw2d_fused", max_seq_len=32
    ).to(device)
    model.eval()
    x1 = torch.randint(0, 256, (2, 16), device=device)
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 77) % 256
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
        causal_err = float((y1[:, :8, :] - y2[:, :8, :]).abs().max().item())
        y_pref = model(x1[:, :8])
        prefix_err = float((y1[:, :8, :] - y_pref).abs().max().item())
    assert causal_err == 0.0, f"Causality violation: {causal_err}"
    assert prefix_err < 1e-5, f"Prefix parity violation: {prefix_err}"

    model.train()
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    logits = model(x1[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, 256), x1[:, 1:].reshape(-1))
    loss.backward()
    dead_grads = sum(1 for _, p in model.named_parameters() if p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    opt.step()
    unchanged = sum(1 for k, p in model.named_parameters() if float((p.detach() - before[k]).abs().max().item()) == 0.0)
    assert dead_grads == 0 and unchanged == 0, f"Dead grads={dead_grads}, unchanged={unchanged}"
    return {"causal_err": causal_err, "prefix_err": prefix_err, "dead_grads": dead_grads, "unchanged_params": unchanged, "pass": True}


@torch.no_grad()
def evaluate_val(model: ByteTransformerLM, val_data: torch.Tensor, device: torch.device, batch_size: int = 32) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    use_cuda = device.type == "cuda"
    for i in range(0, val_data.shape[0], batch_size):
        chunk = val_data[i : i + batch_size].to(device, dtype=torch.long)
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    nll = total_loss / max(1, total_toks)
    return {"val_nll": round(nll, 5), "val_bpb": round(nll / math.log(2.0), 5), "val_ppl": round(math.exp(min(20.0, nll)), 4)}


def run_arm(
    name: str,
    model_kwargs: Dict[str, Any],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = ByteTransformerLM(**model_kwargs).to(device)
    tot_p = model.total_params()
    virt_p = model.virtual_dense_params()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    n_train = train_data.shape[0]
    seq_len = train_data.shape[1] - 1
    gen = torch.Generator(device="cpu").manual_seed(seed + 99)
    warmup = max(2, steps // 10)
    eval_steps = sorted({max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps})

    t0 = time.perf_counter()
    eval_hist: List[Dict[str, Any]] = []
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_train, (batch_size,), generator=gen)
        chunk = train_data[idx].to(device, dtype=torch.long)
        x, y = chunk[:, :-1], chunk[:, 1:]

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step in eval_steps:
            ev = evaluate_val(model, val_data, device)
            eval_hist.append({"step": step, **ev})

    if use_cuda:
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if use_cuda else 0.0
    toks_seen = steps * batch_size * seq_len

    res = {
        "name": name,
        "total_params": tot_p,
        "virtual_dense_params": virt_p,
        "virtual_compression_x": round(virt_p / max(1, tot_p), 2),
        "steps": steps,
        "tokens_seen": toks_seen,
        "lr": lr,
        "wall_sec": round(wall_s, 2),
        "train_tok_per_sec": round(toks_seen / max(wall_s, 1e-6), 1),
        "peak_vram_MB": round(peak_mb, 1),
        "final_val": eval_hist[-1],
        "eval_history": eval_hist,
    }
    print(
        f"[{name:20s}] real={tot_p/1e6:5.2f}M (virt={virt_p/1e6:5.2f}M, {virt_p/max(1,tot_p):4.1f}x) | "
        f"val_bpb={eval_hist[-1]['val_bpb']:.4f} val_ppl={eval_hist[-1]['val_ppl']:.3f} | "
        f"{toks_seen/max(wall_s,1e-6):7.0f} tok/s | VRAM={peak_mb:6.1f} MB",
        flush=True,
    )
    del model, opt, scaler
    if use_cuda:
        torch.cuda.empty_cache()
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-Arm (+ SRAM-Fused) iso-byte byte-level LM A/B benchmark.")
    p.add_argument("--data-path", type=str, default="", help="Optional path to text/code directory or file (uses built-in synthetic corpus if omitted).")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--no-fused", action="store_true", help="Skip the SRAM-Fused OGW_2D arm.")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (small models, 8 steps, runs cleanly on CPU/GPU).")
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

    seq_len = 64 if args.smoke else args.seq_len
    steps = 8 if args.smoke else args.steps
    batch_size = 4 if args.smoke else args.batch_size

    print(f"=== OGW Iso-Byte LM A/B (steps={steps}, seq_len={seq_len}) on {device} ===", flush=True)
    unit = verify_lm_unit_gates(device, d_model=64 if args.smoke else 128)
    print(f"[UNIT PASS] {unit}", flush=True)

    if args.data_path:
        corpus = load_disjoint_corpus_from_path(Path(args.data_path), seq_len=seq_len, seed=args.seed)
    else:
        corpus = build_synthetic_disjoint_corpus(
            seq_len=seq_len,
            n_train_chunks=64 if args.smoke else 4096,
            n_val_chunks=16 if args.smoke else 512,
            seed=args.seed,
        )
    print(f"[CORPUS] {corpus['audit']}", flush=True)

    if args.smoke:
        arms = [
            ("Dense_IsoByte", dict(d_model=32, n_layers=2, n_heads=4, d_mlp=64, kind="dense", max_seq_len=seq_len)),
            ("LowRank_IsoByte", dict(d_model=64, n_layers=2, n_heads=4, d_mlp=128, kind="lowrank", lr_rank_sq=6, lr_rank_mlp=8, max_seq_len=seq_len)),
            ("OGW_2D_MultiDim", dict(d_model=64, n_layers=2, n_heads=4, d_mlp=128, kind="ogw2d", max_seq_len=seq_len)),
            ("OGW_3D_Extreme", dict(d_model=64, n_layers=2, n_heads=4, d_mlp=128, kind="ogw3d", max_seq_len=seq_len)),
            ("Dense_Wide_Ceiling", dict(d_model=64, n_layers=2, n_heads=4, d_mlp=128, kind="dense", max_seq_len=seq_len)),
        ]
        if not args.no_fused:
            arms.append(("OGW_2D_Fused_Triton", dict(d_model=64, n_layers=2, n_heads=4, d_mlp=128, kind="ogw2d_fused", max_seq_len=seq_len)))
    else:
        arms = [
            ("Dense_IsoByte", dict(d_model=164, n_layers=6, n_heads=4, d_mlp=336, kind="dense", max_seq_len=seq_len)),
            ("LowRank_IsoByte", dict(d_model=512, n_layers=6, n_heads=8, d_mlp=1024, kind="lowrank", lr_rank_sq=25, lr_rank_mlp=29, max_seq_len=seq_len)),
            ("OGW_2D_MultiDim", dict(d_model=512, n_layers=6, n_heads=8, d_mlp=1024, kind="ogw2d", max_seq_len=seq_len)),
            ("OGW_3D_Extreme", dict(d_model=512, n_layers=6, n_heads=8, d_mlp=1024, kind="ogw3d", max_seq_len=seq_len)),
            ("Dense_Wide_Ceiling", dict(d_model=512, n_layers=6, n_heads=8, d_mlp=1024, kind="dense", max_seq_len=seq_len)),
        ]
        if not args.no_fused:
            arms.append(("OGW_2D_Fused_Triton", dict(d_model=512, n_layers=6, n_heads=8, d_mlp=1024, kind="ogw2d_fused", max_seq_len=seq_len)))

    results: Dict[str, Any] = {}
    for name, kwargs in arms:
        lr = 8e-4 if name == "Dense_Wide_Ceiling" else 1.5e-3
        results[name] = run_arm(name, kwargs, corpus["train"], corpus["val"], device, steps=steps, batch_size=batch_size, lr=lr, seed=args.seed)

    out = {"device": str(device), "smoke_mode": bool(args.smoke), "unit_tests": unit, "corpus": corpus["audit"], "arms": results}
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
