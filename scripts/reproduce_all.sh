#!/usr/bin/env bash
# Reproducibility runner for ogw-geometric-weights.
#
# Modes:
#   ./scripts/reproduce_all.sh --smoke     # Fast CPU-only verification of tests + all benchmarks
#   ./scripts/reproduce_all.sh --cpu-only  # Full CPU unit suite + CPU benchmark smoke checks
#   ./scripts/reproduce_all.sh --full      # Full GPU/CUDA reproduction of all benchmark suites
#
# Always runs Python with PYTHONDONTWRITEBYTECODE=1 and -B to keep the tree free of .pyc files.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="--smoke"
OUT_DIR=""

for arg in "$@"; do
  case "${arg}" in
    --smoke|--cpu-only|--full)
      MODE="${arg}"
      ;;
    --out-dir=*)
      OUT_DIR="${arg#*=}"
      ;;
    -h|--help)
      echo "Usage: $0 [--smoke | --cpu-only | --full] [--out-dir=<dir>]"
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1

echo "=== [1/6] Clean-Machine CPU Unit & Hygiene Suite ==="
HOME=/nonexistent CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -B tests/test_ogw_all_cpu.py

OUT_FLAGS=()
if [[ -n "${OUT_DIR}" ]]; then
  mkdir -p "${OUT_DIR}"
fi

if [[ "${MODE}" == "--smoke" || "${MODE}" == "--cpu-only" ]]; then
  echo "=== [2/6] Benchmark Smoke: Virtual Stack & Full-Rank (CPU) ==="
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -B benchmarks/bench_1tb_virtual_stack.py --device cpu --smoke \
    ${OUT_DIR:+--out "${OUT_DIR}/smoke_1tb.json"}

  echo "=== [3/6] Benchmark Smoke: SRAM-Fused Parity (CPU Fallback) ==="
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -B benchmarks/bench_fused_vs_cublas.py --device cpu --smoke \
    ${OUT_DIR:+--out "${OUT_DIR}/smoke_fused.json"}

  echo "=== [4/6] Benchmark Smoke: Neural Shader Iso-Byte A/B (CPU) ==="
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -B benchmarks/bench_neural_shader_ab.py --device cpu --smoke \
    ${OUT_DIR:+--out "${OUT_DIR}/smoke_shader.json"}

  echo "=== [5/6] Benchmark Smoke: 5-Arm + Fused LM Iso-Byte A/B (CPU) ==="
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -B benchmarks/bench_lm_iso_byte_ab.py --device cpu --smoke \
    ${OUT_DIR:+--out "${OUT_DIR}/smoke_lm.json"}

  echo "=== [6/6] Benchmark Smoke: OGW-RDFL x CSQ-Q4 Suite (CPU) ==="
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -B benchmarks/bench_ogw_rdfl_distill.py --device cpu --smoke \
    ${OUT_DIR:+--out "${OUT_DIR}/smoke_rdfl.json"}

  echo "=== DONE (${MODE}) ==="
  exit 0
fi

echo "=== [2/6] Full CUDA Benchmark: 1.10 TB Virtual Stack ==="
"${PYTHON_BIN}" -B benchmarks/bench_1tb_virtual_stack.py --device cuda \
  ${OUT_DIR:+--out "${OUT_DIR}/ogw_unit_and_1tb_proof.json"}

echo "=== [3/6] Full CUDA Benchmark: SRAM-Fused OGW_2D vs cuBLAS ==="
"${PYTHON_BIN}" -B benchmarks/bench_fused_vs_cublas.py --device cuda \
  ${OUT_DIR:+--out "${OUT_DIR}/ogw_fused_parity_and_bench.json"}

echo "=== [4/6] Full CUDA Benchmark: 1024x1024 Neural Shader Iso-Byte A/B ==="
"${PYTHON_BIN}" -B benchmarks/bench_neural_shader_ab.py --device cuda \
  ${OUT_DIR:+--out "${OUT_DIR}/ogw_neural_shader_ab.json"}

echo "=== [5/6] Full CUDA Benchmark: 5-Arm + Fused LM Iso-Byte A/B ==="
"${PYTHON_BIN}" -B benchmarks/bench_lm_iso_byte_ab.py --device cuda \
  ${OUT_DIR:+--out "${OUT_DIR}/ogw_lm_ab_5arm.json"}

echo "=== [6/6] Full CUDA Benchmark: OGW-RDFL x CSQ-Q4 + Live 8B-Virt Silicon ==="
"${PYTHON_BIN}" -B benchmarks/bench_ogw_rdfl_distill.py --device cuda \
  ${OUT_DIR:+--out "${OUT_DIR}/ogw_rdfl_unit_report.json"}

echo "=== DONE (--full) ==="
