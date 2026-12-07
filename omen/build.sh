#!/usr/bin/env bash
# Build the Qwen4-35B-A3B engine: the main `strata` program compiled for the q4_lite model shape.
# The official .strata packs run on strata-q4-lite, which has no session SAVE/RESTORE, so omen keeps the
# main program (that is what the disk tier needs).
set -euo pipefail
ROOT=/opt/strata-omen
mkdir -p "$ROOT/logs"
cmake -S "$ROOT/engine-q4/engine" -B "$ROOT/engine-q4/build-q4lite" -G Ninja \
 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
 -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
 -DSTRATA_GEOMETRY=q4_lite 2>&1 | tee "$ROOT/logs/configure.log"
cmake --build "$ROOT/engine-q4/build-q4lite" --target strata --parallel 16 2>&1 | tee "$ROOT/logs/build.log"
