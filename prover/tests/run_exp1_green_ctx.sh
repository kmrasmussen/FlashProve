#!/usr/bin/env bash
# Experiment 1: CUDA Green Contexts Overlap Benchmark Runner
# Auto-detects GPU compute capability (sm_89 / sm_90 / sm_120), compiles
# bench_green_ctx_overlap.cu with nvcc + Driver API (-lcuda), and runs the sweep.
#
# Usage:
#   ./prover/tests/run_exp1_green_ctx.sh [extra benchmark flags, e.g. --weight-mb 4500]
#   CUDA_ARCH=sm_89 ./prover/tests/run_exp1_green_ctx.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROVER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ ":${PATH}:" != *":/usr/local/cuda/bin:"* && -d /usr/local/cuda/bin ]]; then
  export PATH="/usr/local/cuda/bin:${PATH}"
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] nvidia-smi not found. Run this script on a CUDA GPU machine (e.g., RunPod RTX 4090 / H100)." >&2
  exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc not found in PATH or /usr/local/cuda/bin." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | xargs)"
COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | xargs)"
CAP_NUM="${COMPUTE_CAP//./}"
ARCH="${CUDA_ARCH:-sm_${CAP_NUM}}"

echo "================================================================================"
echo "  Experiment 1 Environment Check"
echo "================================================================================"
echo "GPU            : ${GPU_NAME}"
echo "Driver Version : ${DRIVER_VER}"
echo "Compute Cap    : ${COMPUTE_CAP} -> -arch=${ARCH}"
echo "NVCC Version   : $(nvcc --version | tail -n 1)"
echo "================================================================================"

BIN="/tmp/bench_green_ctx_overlap_${ARCH}"
SRC="${SCRIPT_DIR}/bench_green_ctx_overlap.cu"

echo "[1/2] Compiling ${SRC} -> ${BIN} ..."
nvcc -O3 -std=c++17 -arch="${ARCH}" \
  -I"${PROVER_DIR}" \
  -Xcompiler -pthread \
  "${SRC}" -o "${BIN}" -lcuda

echo "[2/2] Running CUDA Green Contexts Overlap Benchmark..."
echo ""
"${BIN}" "$@"
