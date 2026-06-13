#!/usr/bin/env bash
# Convenience launcher: sets up libtorch (incl. forcing the CUDA backend to load,
# which tch otherwise drops via --as-needed) and forwards args to the binary.
#
#   ./run.sh preprocess
#   ./run.sh train --epochs 30
#   ./run.sh stats
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LIBTORCH="$ROOT/libtorch"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
# Preload the CUDA backend so Device::cuda_if_available() actually sees the GPU.
if [[ -f "$LIBTORCH/lib/libtorch_cuda.so" ]]; then
    export LD_PRELOAD="$LIBTORCH/lib/libtorch_cuda.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec cargo run --release -- "$@"
