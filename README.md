# OGW: On-the-Fly Geometric Weight Generator, SRAM-Fused Triton Kernels & OGW-RDFL

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](pyproject.toml)

**OGW (On-the-Fly Geometric Weight Generator)** is an open-source PyTorch and Triton library for matrix-free, strictly full-rank linear operators that synthesize structured transformations on the fly without materializing dense $[N, K]$ weight matrices in GPU memory.

This repository packages three composable components alongside complete, reproducible benchmarks and an honest negative empirical study on pre-trained MoE weights:

1. **Multi-Dimensional Full-Rank Geometric Operators (`ogw.kernels`)**: `OGW2DLinear`, `OGW3DLinear`, `OGW4DLinear`, and `OGWMultiDimLinear` fold input/output spaces into $m$-dimensional hypercubes and contract along each axis using orthogonal batched-QR initialized per-fiber factors ($O(m \cdot D^{1+1/m})$ parameters, $\mathrm{rank}(W_{\text{virt}}) = \min(N, K)$).
2. **SRAM-Fused Triton Kernels (`ogw.triton_fused`)**: Single-kernel, stride-1 coalesced, zero-atomic `OGW_2D` Triton kernels that keep intermediate hop activations strictly inside GPU registers/SRAM and recompute intermediates in backward (zero saved intermediate buffers), with automatic exact PyTorch CPU/non-power-of-2 fallback.
3. **OGW-RDFL × CSQ-Q4 Distillation Engine (`ogw.rdfl_distill`)**: Combines multi-branch `OGW2DLinear`, Recurrent Depth-Factorized Looping (`RDFL`, $R \in \{1..8\}$) with an exact $O(1)$ Attention-Sink + Ring KV-cache (`O1KVCache`), real bit-packed 4-bit Lloyd-Max Gaussian quantization (`CSQ-Q4`, `4.25 bpp` at `g=64`), and Teacher→Student distillation (`distill_step`).

---

## Motivation & Architecture

Standard dense linear layers store $N \cdot K$ parameters and are memory-bandwidth bound during single-token decoding and small-batch prefill. Low-rank factorizations ($U V^\top$) reduce parameter count at the cost of collapsing matrix rank ($\mathrm{rank} \le r \ll \min(N, K)$), which degrades language modeling perplexity and high-frequency neural fields.

OGW instead folds input $x \in \mathbb{R}^{K_0 \cdot K_1}$ into a 2D tensor $[M, K_0, K_1]$ (or $m$-D hypercube) and applies fiber-varying orthogonal local maps sequentially:

```
x [M, K0 * K1]  ──(reshape)──▶  x [M, K0, K1]
                                      │
   Hop 0 (Coalesced Register FMA)     │  W0 [N0, K0, K1]   (orthogonal per k1)
   TILE_N0 = 4, ZERO VRAM write       ▼
                                v [M, N0, K1]   ◀── stays in GPU registers / SRAM!
                                      │
   Hop 1 (Tensor Core tl.dot)         │  W1 [N0, K1, N1]   (orthogonal per n0)
   outside k0 loop (+ optional SiLU)  ▼
                                y [M, N0 * N1]
```

```mermaid
flowchart LR
    X["Input x<br/>[M, K0 * K1]"] --> H0["Hop 0: Register FMA<br/>W0 [K, N0, K0, K1]"]
    H0 -->|"v stays in SRAM"| H1["Hop 1: Tensor Core tl.dot<br/>W1 [K, N0, K1, N1]"]
    H1 --> Y["Output y<br/>[M, N0 * N1]"]
    Q4["CSQ-Q4 Packed Factors<br/>uint8 nibbles + FP16 scale (4.25 bpp)"] -.->|"120.47x vs Dense FP16<br/>(4096x4096 K=1)"| H0
    Q4 -.-> H1
    Y --> RDFL["RDFL Looped Block (R = 1..8)<br/>Sinusoidal + Learned Step Emb<br/>+ O(1) Sink/Ring KV-Cache"]
```

- **Parameter & FLOP scaling (`OGW_2D`, $K=1$, square $D = d_0 \cdot d_1$)**: $2 D^{3/2}$ parameters vs $D^2$ dense ($\frac{1}{2}\sqrt{D}$ reduction: **32.0×** at $D=4096$, **120.47×** with `CSQ-Q4`).
- **Full rank**: Because each fiber carries its own orthogonal matrix, the composed virtual operator $W_{\text{virt}} \in \mathbb{R}^{N \times K}$ is strictly full rank ($\mathrm{rank}(W_{\text{virt}}) = \min(N, K)$) at initialization (`init_std_ratio = 1.0000`) and throughout training.

---

## Quickstart

### Installation

```bash
git clone https://github.com/Counfield/ogw-geometric-weights.git
cd ogw-geometric-weights
pip install -e .

# Optional: CUDA SRAM-Fused Triton kernels (Linux + NVIDIA GPU)
pip install -e ".[triton]"
```

### 10-Line Drop-In Example (`OGW2DLinear` + `CSQ-Q4`)

```python
import torch
from ogw import OGW2DLinear

# Full-rank 4096x4096 virtual operator with 32x fewer params (auto-selects 64x64 folding)
layer = OGW2DLinear(4096, 4096, num_branches=1, bias=False)
x = torch.randn(32, 4096)
y = layer(x)  # Uses SRAM-Fused Triton on CUDA, exact PyTorch fallback on CPU
print(f"Compression: {layer.compression_ratio():.1f}x | Actual params: {layer.actual_params():,}")

# Optional post-training bit-packed 4-bit Lloyd-Max quantization (OGW x CSQ-Q4 -> 120.47x)
stats = layer.quantize_csq_q4_(group_size=64)
print(f"OGW x Q4 total compression: {stats['multiplicative_total_compression_vs_dense_fp16_x']}x | min cos: {stats['min_factor_cos']}")
```

### Clean-Machine CPU Verification

```bash
HOME=/nonexistent CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B tests/test_ogw_all_cpu.py
```

---

## Verified Experimental Results (`NVIDIA GeForce RTX 2060 SUPER 8 GB`)

All numbers below are recorded directly in the sanitized JSON artifacts under [`results/`](results/). See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full environment specifications, seeds, hyperparameters, and exact reproduction commands.

### 1. SRAM-Fused `OGW_2D` Triton vs `cuBLAS` Dense (`4096 × 4096` FP16)

Source: [`results/ogw_fused_parity_and_bench.json`](results/ogw_fused_parity_and_bench.json) & [`results/ogw_rdfl_unit_report.json`](results/ogw_rdfl_unit_report.json).

| Operator (`4096 × 4096` FP16) | Param Compression | `B=1` Latency (ms) | `B=1` vs cuBLAS | `B=32` Latency (ms) | `B=32` vs cuBLAS | FP32 Fwd/Bwd Parity |
|---|---:|---:|---:|---:|---:|---:|
| Dense `nn.Linear` (cuBLAS) | `1.0×` | `0.0821` | `1.00×` | `0.0937` | `1.00×` | — |
| `OGW2DFusedLinear` (`K=1`, SRAM-Fused) | **`32.0×`** | **`0.0616`** | **`1.33×`** | **`0.0606`** | **`1.54×`** | **`0.0` exact** |
| `OGW2DLinear` (`K=1`, SRAM-Fused, separate run) | **`32.0×`** | **`0.0757`** (`0.1018` ref) | **`1.34×`** | **`0.0763`** (`0.1330` ref) | **`1.74×`** | **`0.0` exact** |
| `OGW2DLinear` (`K=2`, unfused 2-launch loop) | `16.0×` | `0.1615` (`0.1018` ref) | `0.63×` | `0.1648` (`0.1330` ref) | `0.81×` | **`0.0` exact** |

*Note on small shapes:* At `512 × 512` (`M=4096` fwd+bwd FP16), fused `OGW_2D` (`1.059 ms`) beats unfused `OGW_2D` (`1.307 ms`, `1.23×`) but remains slower than dense cuBLAS (`0.257 ms`, `0.24×`). OGW beats dense latency once weight-bandwidth dominates ($D \ge 4096$). Multi-branch `K >= 2` currently launches one kernel per branch and awaits a fused multi-branch kernel.

### 2. Live `1.10 TB` (`1.00 TiB`) Structured Virtual Operator Stack Inside `1.116 GB` VRAM

Source: [`results/ogw_unit_and_1tb_proof.json`](results/ogw_unit_and_1tb_proof.json).

| Metric | Value (`128 × OGW-4D 65,536 × 65,536`, FP16) |
|---|---|
| Virtual dense-equivalent FP16 size | **`1.10 TB`** (`1.00 TiB`, `1,099,511,627,776 B`) |
| Actual GPU parameter storage | **`1.091 GB`** (`1,090,519,040 B`, **`1,008.2×`** compression) |
| Peak VRAM allocated (RTX 2060 SUPER 8 GB) | **`1.116 GB`** (`build = 19.46 s`) |
| Full 128-layer sequential forward pass (`B=1`) | **`72.71 ms`** (`0.568 ms/layer`, `15.12 TB/s` virtual, **`0` NaN**, `out_std = 1.1712`) |
| Rank check (`512 × 512` `OGW-3D` vs equal-param LowRank) | **`512 / 512`** full rank vs **`12 / 512`** LowRank (`matrix_free_err = 7.15e-7`) |

*Honest clarification:* `1.10 TB` measures the virtual dense-equivalent FP16 operator footprint of structured geometric parameters, **not** arbitrary incompressible Shannon-random bytes.

### 3. Controlled 5-Arm (+ SRAM-Fused) Equal-Byte Real-Text LM A/B

Source: [`results/ogw_lm_ab_5arm.json`](results/ogw_lm_ab_5arm.json) & [`results/ogw_fused_lm_and_shader.json`](results/ogw_fused_lm_and_shader.json).  
Protocol: Disjoint multilingual code + markdown UTF-8 corpus (`96` train / `31` val files, `13,752` train / `1,024` val chunks, `seq_len = 256`, verified `0` full-chunk and `0` 64-byte overlap), `1,000` AdamW cosine steps (`4.096M` tokens), identical seed and batch order.

| Arm | Real Params | Virtual Params | Compression | Val BPB ↓ | Val PPL ↓ | Δ PPL vs Dense IsoByte | Train tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_IsoByte` (`D=164`) | `1.77M` | `1.77M` | `1.0×` | `2.7034` | `6.513` | `0.0%` | `147,029` | `413.0 MB` |
| `LowRank_IsoByte` (`D=512`) | `1.82M` | `16.13M` | `8.9×` | `2.9582` | `7.772` | `+19.3%` (worse) | `97,034` | `742.4 MB` |
| **`OGW_2D_MultiDim` (`D=512`, RHT)** | **`1.80M`** | **`16.13M`** | **`8.9×`** | **`2.5305`** | **`5.778`** | **`-11.3%`** (`-25.7%` vs LowRank) | `31,330` | `1,211.4 MB` |
| **`OGW_2D_Fused_Triton` (`D=512`)** | **`1.78M`** | **`16.13M`** | **`9.1×`** | **`2.5441`** | **`5.832`** | **`-10.5%`** (`-25.0%` vs LowRank) | `30,194` | `948.7 MB` |
| `OGW_3D_Extreme` (`D=512`) | `1.12M` | `16.13M` | `14.5×` | `2.7297` | `6.633` | `+1.8%` (`-14.6%` vs LowRank) | `15,167` | `1,428.4 MB` |
| `Dense_Wide_Ceiling` (`D=512`, 9× larger) | `16.13M` | `16.13M` | `1.0×` | `2.2303` | `4.692` | `-28.0%` (upper bound) | `78,591` | `933.6 MB` |

`OGW_2D_MultiDim` recovers **`36.5%`** of the validation BPB gap between the `1.77M` dense baseline and the `9×` larger `16.13M` dense ceiling at identical parameter count.

### 4. Procedural Neural Texture Shader (`1024 × 1024`, Strict 50/50 Checkerboard Split)

Source: [`results/ogw_neural_shader_ab.json`](results/ogw_neural_shader_ab.json) & [`results/ogw_fused_lm_and_shader.json`](results/ogw_fused_lm_and_shader.json). Raw RGB8 texture size = `3.00 MiB`.

| Shader Arm | FP16 Model Size | Compression vs RGB8 | Held-Out PSNR ↑ | Worst 128×128 Tile ↑ | `1024×1024` FPS ↑ | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `Dense_INR_IsoByte` (`D=116`) | `109.4 KB` | `28.1×` | `21.268 dB` | `20.169 dB` | **`33.3 FPS`** | `223.8 MB` |
| `LowRank_INR_IsoByte` (`D=512, r=14`) | `108.5 KB` | `28.3×` | `20.763 dB` | `19.948 dB` | `9.5 FPS` | `532.0 MB` |
| `OGW_3D_Shader_IsoByte` (`D=512`, unfused) | `97.0 KB` | `31.7×` | `21.235 dB` | `20.174 dB` | `0.7 FPS` | `934.6 MB` |
| **`OGW_2D_Fused_D256`** | **`63.5 KB`** | **`48.4×`** | `21.201 dB` | `20.156 dB` | **`17.9 FPS`** | `330.0 MB` |
| **`OGW_2D_Fused_D512`** | `171.0 KB` | `18.0×` | **`21.349 dB`** | **`20.273 dB`** | `7.1 FPS` | `532.0 MB` |

SRAM fusion accelerates neural shader rendering **`25.6×`** over unfused `OGW_3D` (`0.7 → 17.9 FPS`) while reaching **`48.4×`** texture compression at nearly matching PSNR. However, for tiny hidden widths (`D=116`), a dense MLP remains faster (`33.3 FPS`).

### 5. `OGW-RDFL × CSQ-Q4` Multiplicative Compression & Resident-8GB Sizing + Live Silicon Proof

Source: [`results/ogw_rdfl_unit_report.json`](results/ogw_rdfl_unit_report.json).

- **Layer-level `OGW × CSQ-Q4` (`4096 × 4096`, `K=1`, Lloyd-Max 4.25 bpp, `g=64`)**: `33.55 MB → 278.5 KB` (**`120.47×`** vs dense FP16), `min_factor_cos = 0.996306`, **`output_cos = 0.992719`**. At `K=4`: **`30.12×`**, `output_cos = 0.992576`.
- **Full 8-effective-layer `OGWRDFLLM` `OGW × CSQ-Q4`**: `mean_factor_cos = 0.996471 / worst = 0.996355`, `mean_logit_cos = 0.994044 / worst = 0.991035`, `post_q4_forward_eq_step_max_err = 2.03e-6`.
- **Mandatory 3 unit tests**: Causality **`0.0`** (`R=1, 4, 8` past eviction), `forward == step` **`<= 1.67e-6`** CPU / **`1.01e-6`** CUDA (`O(1)` KV cache strictly invariant across 48 tokens), **`dead_grads = 0`, `unchanged_params = 0`** across all `47` tensors, `grad_checkpoint_loops=True` gradient diff **`0.0`**.

| Profile | Virtual Dense FP16 | Actual Backbone | Backbone Comp (`OGW×RDFL×Q4`) | ALL-VRAM (`Q4` / `FP16`) | Roofline `B=1` Decode (`Q4` / `FP16`) | Local 8 GB Distillation |
|---|---:|---:|---:|---:|---:|---|
| `OGW-RDFL-7B-Virt` (`7×4=28L, K=4`) | `15.23 GB` (`7.62B`) | `195.8M` | `125.4×` | `1.054 GB` / `2.941 GB` | `141.3` / `72.6 tok/s` | Feasible (`3.04–5.02 GB` w/ ckpt+LoRA) |
| **`OGW-RDFL-8B-Virt`** (`4×8=32L, K=2`) | `16.45 GB` (`8.22B`) | `50.4M` | **`520.8×`** | **`1.211 GB`** / **`3.113 GB`** | `129.6` / `77.6 tok/s` | **Live-verified on RTX 2060 SUPER** |
| `OGW-RDFL-32B-Virt` (`16×4=64L, K=4`) | `65.52 GB` (`32.76B`) | `796.0M` | `147.5×` | `2.093 GB` / `5.547 GB` | `53.3` / `25.8 tok/s` | Needs `16–24 GB` GPU |
| `OGW-RDFL-180B-Virt` (`15×8=120L, K=4`) | `375.90 GB` (`187.95B`) | `1.86B` | `371.8×` | **`4.346 GB`** / `12.568 GB` | `19.1` / `7.3 tok/s` | **Needs datacenter VRAM (`89.7 GB` FP32 AdamW)** |

**Live Silicon Proof (`OGW-RDFL-8B-Virt` on RTX 2060 SUPER 8 GB, `D=4096, 4×8=32L, D_ff=14336, H=32, H_kv=8, K=2, V=151936` tied)**:
- **Live FP16 `step()` decode** (with `2052`-token `O(1)` KV-cache = `268.96 MB`): **`1.644 GB` peak VRAM**, **`10.99 tok/s`** eager Python (`90.97 ms/tok`, `0` NaN).
- **Live local 8 GB distillation step** (`B=1, T=128`, `52.54M` backbone+RDFL params in FP32 AdamW + AMP FP16 + `grad_checkpoint_loops=True`, frozen FP16 tied embed/head): **`2.366 GB` peak VRAM**, **`27.2 tok/s`**, **`dead_grads = 0`**.
- **Live `CSQ-Q4` on 4-block backbone**: `100.66 MB → 26.74 MB` (**`522.04×`** vs `13.96 GB` dense 32-layer FP16 backbone), `mean_factor_cos = 0.996312 / worst = 0.996261`.

---

## Honest Limitations & Scientific Boundaries

We explicitly report negative results and hard physical ceilings alongside our positive benchmarks:

1. **Structured Virtual Operator ≠ Arbitrary Shannon Compression**: The `1.10 TB` virtual stack (`1.091 GB` actual parameters) and `180B`-virtual `OGW-RDFL` profiles represent high-dimensional, full-rank **structured linear operators**. By Shannon's source coding theorem, raw factual memorization capacity scales with *actual* stored parameters, not virtual dense matrix size. Looped depth (`RDFL`) increases effective computational depth per token, not independent memorized bits.
2. **Post-Hoc Compression of Pre-Trained Flat MoE Experts Fails (Empirical Negative Result)**: In [`results/exp_180b_512experts_ogw_subspace.json`](results/exp_180b_512experts_ogw_subspace.json), we measured all `512` real experts of a pre-trained 180B MoE model (Layer 00 + deep Layers 18 & 42). The `512 × 512` cross-expert Gram matrix is nearly orthogonal (`down_proj` Delta effective rank **`509.8 / 512`**, `mean|cos| = 0.00176`; `gate_up` **`509.0 / 512`**; Layer 42 **`510.4 / 512`**) and spectrally isotropic across every 2D fold. Post-hoc `OGW-AWQ` at `4.0×` parameter compression (`b=4`, ~`1.06 bpp` in Q4) collapses end-to-end SwiGLU real-text output cosine to **`0.4906` mean / `0.3764` worst-expert / `0.0918` worst-token**; `b=8` (`2.0×`, `2.13 bpp` in Q4) saves zero bytes over `2.08 bpp` E8P lattice quantization while still dropping E2E cosine to `0.7236` mean / `0.4260` worst-token. **Conclusion**: OGW cannot post-hoc compress arbitrary frozen dense/MoE weights; it **must** be trained natively or learned via teacher→student distillation (`OGW-RDFL`).
3. **Small-Dimension Latency Overhead & Multi-Branch Fusion Gap**: For narrow layers (e.g., `D=116` neural shader MLP `33.3 FPS` vs `OGW_2D_Fused_D256` `17.9 FPS`, or `512×512` training `0.257 ms` vs `1.059 ms`), dense cuBLAS remains faster because OGW introduces two contractions and small-tile overhead. OGW wins wall-clock latency at large widths ($D \ge 4096$, `K=1`: `1.33×–1.74×` faster than cuBLAS). Multi-branch `K >= 2` currently launches separate Triton kernels (`0.63×–0.81×` at `K=2`); fusing `K` branches into one persistent kernel and fusing `CSQ-Q4` dequantization into SRAM remain open engineering work.
4. **Datacenter Training Cost at 180B-Virtual Scale**: Although `OGW-RDFL-180B-Virt` fits inference entirely inside `4.35 GB` VRAM, full FP32 AdamW training of its `5.61B` actual parameters (dominated by untied `151K × 12288` embeddings and LM head) requires ~`89.7 GB` of optimizer state (multi-GPU or 80 GB datacenter GPU). Local 8 GB GPU distillation is verified only for compact backbones such as `OGW-RDFL-8B-Virt` (`2.366 GB` live peak VRAM with loop gradient checkpointing and frozen embeddings).

---

## Repository Layout

```
ogw-geometric-weights/
├── LICENSE                             # Apache License 2.0 (verbatim)
├── pyproject.toml                      # Package metadata & optional Triton extras
├── requirements.txt                    # Minimal runtime dependencies
├── README.md                           # Architecture overview, results, honest boundaries
├── REPRODUCIBILITY.md                  # Exact environment, seeds, formulas, & protocols
├── ogw/
│   ├── __init__.py                     # Top-level public API
│   ├── kernels.py                      # OGW2DLinear, OGW3DLinear, OGW4DLinear, OGWMultiDimLinear, CSQ-Q4
│   ├── triton_fused.py                 # Single-kernel SRAM-Fused OGW_2D Triton kernels + CPU fallback
│   └── rdfl_distill.py                 # OGWRDFLLM, O1KVCache, RDFLStepModulator, OGWRDFLDistiller
├── benchmarks/
│   ├── bench_1tb_virtual_stack.py      # Full-rank proof & 1.10 TB virtual OGW-4D stack
│   ├── bench_fused_vs_cublas.py        # SRAM-Fused OGW_2D parity & cuBLAS speedup
│   ├── bench_neural_shader_ab.py       # 1024x1024 procedural PBR shader iso-byte A/B
│   ├── bench_lm_iso_byte_ab.py         # 5-arm (+ fused) equal-byte causal LM A/B
│   └── bench_ogw_rdfl_distill.py       # OGW-RDFL x CSQ-Q4 + live 8B-Virt silicon suite
├── scripts/
│   └── reproduce_all.sh                # One-command --smoke / --cpu-only / --full runner
├── tests/
│   └── test_ogw_all_cpu.py             # Standalone clean-machine CPU & hygiene test suite
└── results/                            # 7 sanitized, verified RTX 2060 SUPER JSON snapshots
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
