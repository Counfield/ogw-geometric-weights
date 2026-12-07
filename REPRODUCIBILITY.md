# Reproducibility & Engineering Specification

This document records every hardware, software, algorithmic, and experimental detail required to independently reproduce all unit verifications and benchmarks in **`Counfield/ogw-geometric-weights`**.

---

## 1. Recorded Reference Environment

All GPU results archived in [`results/`](results/) were measured on a single consumer workstation with the exact stack below:

| Component | Exact Recorded Value |
|---|---|
| GPU | `NVIDIA GeForce RTX 2060 SUPER` (Turing `SM 7.5`, `34` SMs, `8192 MiB` / `8.16 GB` GDDR6, `448 GB/s` peak BW, `14.4 TFLOPS` FP16 non-sparse) |
| NVIDIA Driver | `580.196.07` |
| OS / Arch | `Linux 7.3.0-11-generic x86_64` |
| Python | `3.14.8` (compatible with Python `>= 3.10`) |
| PyTorch | `2.14.1+cu130` (CUDA runtime `13.0`, cuDNN `92400`) |
| Triton | `3.8.0` (optional; CPU fallback requires PyTorch only) |
| NumPy | `2.5.5` (used in `benchmarks/bench_lm_iso_byte_ab.py` corpus loader) |

Always invoke Python with `PYTHONDONTWRITEBYTECODE=1 python3 -B` to prevent `.pyc` / `__pycache__` clutter.

---

## 2. Critical Algorithmic & Kernel Implementation Details

Missing any of the five details below will materially degrade rank, convergence, throughput, or quantization fidelity:

### 2.1 Batched-QR Orthogonal Per-Fiber Initialization (`init_std_ratio == 1.0000`)
- Naive Gaussian initialization of multi-hop geometric factors causes singular-value collapse across chained hops (empirically observed rank drop `512 → 503` and exploding/vanishing variance in 3D/4D chains).
- Every fiber matrix in `OGW2DLinear`, `OGW2DFusedLinear`, and `OGWMultiDimLinear` is initialized via vectorized batched QR decomposition (`torch.linalg.qr(..., mode="reduced")`) with diagonal-sign correction (`diag_sign = sign(diag(R))`) to sample from the Haar orthogonal distribution. For square fibers ($k_j = n_j$), we enforce $\det(Q) = +1$ (sampling from the Special Orthogonal Group $SO(k_j)$) so multi-branch $K=2$ sums $O_0 + O_1$ never encounter the probability-$1/2$ forced $\lambda = -1$ zero singular value of $\det(O_0^\top O_1) = -1$ in $O(2m)$. Factors are scaled by:
  - Hop gain: $\sqrt{n_j / k_j}$ when $n_j > k_j$, else $1.0$.
  - Multi-branch / multi-path scaling: final hop divided by $\sqrt{K}$ (and residual output projections scaled by $1 / \sqrt{2 L_{\text{eff}}}$ in `OGWRDFLLM`).
- Verified empirical result: exact full rank $\mathrm{rank}(W_{\text{virt}}) = \min(N, K)$ and `init_std_ratio = 1.0000` (`0.9967..1.0176` across multi-branch and rectangular shapes).

### 2.2 Single-Kernel SRAM-Fused `OGW_2D` Triton Tiling (`ogw/triton_fused.py`)
To outperform `cuBLAS` on large projections ($D = 4096$), `_ogw2d_sram_tiled_fwd_kernel` enforces five strict GPU microarchitecture invariants:
1. **Stride-1 coalesced inner axis (`K1`)**: Factor `w0` is stored `[N0, K0, K1]` (not `[K1, K0, N0]`), so loading `x[offs_m, k0, :]` and `w0[n0, k0, :]` is 100% stride-1 coalesced along `K1`.
2. **Output-block register reuse (`TILE_N0` in `{1, 2, 4}`)**: Each `x_sl` load is reused across up to `TILE_N0 = 4` output blocks (`v0..v3`) in FP32 registers, cutting global input traffic by `4×`.
3. **Runtime `for k0 in range(0, K0)` loop**: Avoids compile-time unrolling register spills on Turing (`SM 7.5`) when `K0 = 64`.
4. **Tensor Core `tl.dot` strictly outside the `k0` loop**: Hop 0 accumulates `v0..v3` in registers via elementwise FMA; Hop 1 executes exactly one `tl.dot(v, w1)` per `n0` slice after the loop, optionally fusing bias and `SiLU` (`y * tl.sigmoid(y)`) before writing directly to global memory (`0` global `v` buffer ever allocated).
5. **Recomputing zero-saved-`v` backward (`_OGW2DFusedFn.backward`)**: Backward saves only `(x_2d, w0_c, w1_c)` (never `v`) and recomputes `v` via batched `torch.bmm` on Tensor Cores with zero `tl.atomic_add`.

### 2.3 Bit-Packed `CSQ-Q4` with 16-Level Lloyd-Max Gaussian Optimal Codebook (`ogw/kernels.py`)
- Haar-orthogonal and trained OGW factors closely follow a symmetric near-Gaussian distribution without extreme dense-transformer outlier spikes.
- `quantize_csq_q4(..., group_size=64, codebook="lloyd_max")` quantizes each group of `64` weights using the 16-level symmetric Lloyd-Max centroids for $\mathcal{N}(0, 1)$ (Max, 1960), with a 6-point per-group MSE-optimal FP16 scale grid search (`clip_ratios = (0.86, 0.92, 0.97, 1.00, 1.05, 1.12)`).
- Packing stores two 4-bit nibbles per `uint8` byte (`pack_q4`/`unpack_q4`, bit-exact) plus one FP16 scale per 64 values: **`4.25` bits/parameter** (`0.53125 B/elem`).
- Achieves ~`16%` lower reconstruction MSE than uniform 4-bit quantization at identical storage (`output_cos = 0.992719` at `120.47×` compression on `4096 × 4096` `K=1`).

### 2.4 `RDFL` Looped Depth & Exact $O(1)$ Attention-Sink + Ring KV-Cache (`ogw/rdfl_distill.py`)
- `OGWRDFLLM` iterates `n_base_layers` physical OGW blocks `R` times (`R = 1..8`, `L_eff = n_base_layers * R`).
- Each loop step `r` is conditioned via continuous sinusoidal encodings projected by a 2-layer SiLU MLP (`step_mlp_in/out`) plus learned per-step embeddings (`step_emb[r]`), input-anchor injection (`anchor_gate * x0`), pre-loop `RMSNorm`, and a sigmoid-gated residual merge (`h + gate * (h_out - h_in)`).
- Unit-RMS embedding scaling (`tok_emb * sqrt(d_model)` with `std = 1/sqrt(d_model)`) keeps residual variance matched to orthogonal OGW blocks.
- `O1KVCache` pre-allocates fixed `[B, H_kv, sink_tokens + window_size, head_dim]` buffers per virtual layer (`v = r * n_base_layers + l`) and overwrites oldest non-sink slots modulo `window_size`. `build_sink_window_causal_mask` reproduces the exact same attention visibility in `forward()`, guaranteeing `forward(ids) == step(id_t, cache)` to `< 2e-6` FP32 both pre- and post-eviction.
- `grad_checkpoint_loops=True` wraps each RDFL loop iteration in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, yielding exact `0.0` gradient error while enabling live `OGW-RDFL-8B-Virt` distillation inside `2.366 GB` VRAM.

### 2.5 Mandatory 3 Pre-Training Unit Gates
Before any training or benchmark claim is accepted, all three gates are verified automatically:
1. **Strict Causality**: Corrupting future tokens `[T_split:]` yields exact `0.0` change on all prefix logits and hidden states `[:T_split]` across `R = 1, 4, 8` (including across the KV eviction boundary).
2. **Training == Inference Equivalence (`forward == step`)**: Full-sequence `forward()` matches autoregressive token-by-token `step()` within `< 1e-5` FP32 (verified `<= 1.67e-6` CPU, `1.01e-6` CUDA, `2.03e-6` post-`CSQ-Q4`).
3. **Real Gradient & Weight Flow**: Under real `CE + T^2 * KL + Cos` loss, `dead_grads == 0`, `nonfinite_grads == 0`, and `unchanged_params == 0` across every parameter tensor, every OGW branch, and every RDFL step-embedding row.

---

## 3. Exact Benchmark Seeds, Hyperparameters & Split Protocols

| Experiment | Result Snapshot | Seed(s) | Key Hyperparameters & Split Protocol |
|---|---|---|---|
| Unit + `1.10 TB` Virtual Stack | [`results/ogw_unit_and_1tb_proof.json`](results/ogw_unit_and_1tb_proof.json) | `20261207` | `128` × `OGW-4D` `(16,16,16,16)` FP16 (`use_rht=False`, `use_triton_eval=True`); `4096×4096` `OGW-3D` `(16,16,16)` `iters=60/200` |
| SRAM-Fused Parity & cuBLAS | [`results/ogw_fused_parity_and_bench.json`](results/ogw_fused_parity_and_bench.json) | `20261207` | 5 shapes (`512²`, `512×1024`, `1024×512`, `128×512`, `4096²`) in FP32 & FP16; `4096²` `B=1` (`200` iters) & `B=32` (`100` iters) |
| 5-Arm (+ Fused) Equal-Byte LM A/B | [`results/ogw_lm_ab_5arm.json`](results/ogw_lm_ab_5arm.json), [`results/ogw_fused_lm_and_shader.json`](results/ogw_fused_lm_and_shader.json) | `20261207` (+`99` sampler, `1234` unit) | `6` layers, `seq_len=256`, `batch_size=16`, `steps=1000` (`4.096M` tok), AdamW `betas=(0.9,0.95)`, `wd=0.05`, `clip=1.0`, `10%` linear warmup + cosine to `0.1×`, `lr=1.5e-3` (iso-byte arms) / `8e-4` (16M ceiling). Disjoint directory split, SHA-256 dedup, `0` full-chunk & `0` 64-byte overlap. |
| Neural Shader Iso-Byte A/B | [`results/ogw_neural_shader_ab.json`](results/ogw_neural_shader_ab.json), [`results/ogw_fused_lm_and_shader.json`](results/ogw_fused_lm_and_shader.json) | `20261207`, `777` (batch) | Procedural `1024×1024` multi-scale PBR texture (`B_mat` `[2,64]*18.0` -> 128 Fourier features), strict 50/50 checkerboard pixel split (`(r+c)%2==0` train vs `1` test), `800` steps, `batch_pixels=16384`, AdamW `lr=3e-3` cosine to `0.05×`, `wd=1e-4`. |
| `OGW-RDFL × CSQ-Q4` & `8B-Virt` Silicon | [`results/ogw_rdfl_unit_report.json`](results/ogw_rdfl_unit_report.json) | `20261207`..`+5` | `OGW-RDFL-8B-Virt`: `D=4096, D_ff=14336, H=32, H_kv=8, 4×8=32L, K=2, V=151936` (tied), `O1KVCache` `4+2048=2052`; train `B=1, T=128` AMP FP16 + FP32 AdamW (`52.54M` backbone+RDFL) + `grad_checkpoint_loops=True`. |
| Post-Hoc 180B MoE Negative Study | [`results/exp_180b_512experts_ogw_subspace.json`](results/exp_180b_512experts_ogw_subspace.json) | `20261207` | External 180B 512-expert MoE Layer 00 (`+` Layers 18 & 42 cross-check), exact Van Loan Kronecker SVD + closed-form OGW-2D Monarch & AWQ-weighted OGW (`b=1,2,4,8`) vs Hessian-whitened Low-Rank on disjoint multilingual real-text activations (`cal=737` / `eval=591` tokens). |

---

## 4. One-Command Reproduction

### Fast Clean-Machine CPU Verification (No GPU Required)

```bash
# Run full CPU unit + hygiene suite (strictly offline, no $HOME, no GPU)
HOME=/nonexistent CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B tests/test_ogw_all_cpu.py

# Run CPU unit suite + --smoke mode of all 5 benchmark scripts
./scripts/reproduce_all.sh --smoke
```

### Full NVIDIA CUDA Reproduction (Requires `>= 8 GB` VRAM + Triton)

```bash
# Reproduce all 5 standalone benchmark suites on CUDA
./scripts/reproduce_all.sh --full --out-dir=my_repro_results

# Or run individual benchmarks:
PYTHONDONTWRITEBYTECODE=1 python3 -B benchmarks/bench_1tb_virtual_stack.py --device cuda
PYTHONDONTWRITEBYTECODE=1 python3 -B benchmarks/bench_fused_vs_cublas.py --device cuda
PYTHONDONTWRITEBYTECODE=1 python3 -B benchmarks/bench_neural_shader_ab.py --device cuda
PYTHONDONTWRITEBYTECODE=1 python3 -B benchmarks/bench_lm_iso_byte_ab.py --device cuda --data-path ./ogw
PYTHONDONTWRITEBYTECODE=1 python3 -B benchmarks/bench_ogw_rdfl_distill.py --device cuda
```

*Note on `results/exp_180b_512experts_ogw_subspace.json`:* That negative-result snapshot was measured on external 180B-parameter 512-expert MoE checkpoint weights (`> 90 GB` external dataset not distributed in this repository). The exact Gram spectrum, Van Loan Kronecker, OGW-AWQ, and SwiGLU activation-weighted cosine measurements are archived verbatim in `results/exp_180b_512experts_ogw_subspace.json` for full transparency.

*Note on `benchmarks/bench_lm_iso_byte_ab.py`:* Passing `--data-path <path>` reproduces the real-text disjoint UTF-8 corpus protocol on any local text/code directory; omitting `--data-path` uses the built-in deterministic multi-domain synthetic corpus fallback so the benchmark runs standalone out-of-the-box.
