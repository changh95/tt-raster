#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Build the optional CUDA reference benchmarks (R1: GPU speed comparison on an NVIDIA host):
#   build/core/tools/ttr_cuda_bench            core 1080p test scenes on CUDA
#   build/plugins/gaussian/ttr_gsplat_cuda     3D Gaussian Splatting forward pass on CUDA
#
# Needs a prior host (or device) build (`scripts/build.sh`) and nvcc on PATH or in /usr/local/cuda/bin.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${TT_RASTER_BUILD_DIR:-$root/build}"
nvcc="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
[[ -x "$nvcc" ]] || { echo "build_cuda.sh: nvcc not found (set NVCC)" >&2; exit 2; }
arch="${CUDA_ARCH:-native}"

"$nvcc" -O3 -std=c++20 --expt-relaxed-constexpr -arch="$arch" \
    -I"$root/core/src" \
    "$root/core/tools/ttr_cuda_bench.cu" \
    "$build/core/libttraster_core.a" -lz -lpthread \
    -o "$build/core/tools/ttr_cuda_bench"

"$nvcc" -O3 -std=c++20 -arch="$arch" \
    -I"$root/core/src" -I"$root/plugins/gaussian/src" \
    "$root/plugins/gaussian/tools/ttr_gsplat_cuda.cu" \
    "$build/plugins/gaussian/libttraster_gaussian.a" \
    "$build/core/libttraster_core.a" -lz -lpthread \
    -o "$build/plugins/gaussian/ttr_gsplat_cuda"

echo "CUDA benchmarks built in $build/core/tools/ttr_cuda_bench and $build/plugins/gaussian/ttr_gsplat_cuda"
