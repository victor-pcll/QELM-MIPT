#!/usr/bin/env bash
# Overnight batch of issue #413 (about 7 h on 4 cores).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run="uv run python experiments/fisher_anatomy/run.py"
$run --n 4 --circuits 64 --records 8192
$run --n 4 --gates clifford --circuits 32 --records 2048
$run --n 6 --circuits 32 --records 16384 \
    --p 0.16 0.17 0.18 0.12 0.14 0.20 0.22 0.08 0.25 0.30 0.04 0.40
$run --n 8 --circuits 16 --records 2048 --workers 3 \
    --p 0.16 0.18 0.12 0.22 0.08 0.30 0.04 0.40
$run --n 6 --gates clifford --circuits 16 --records 4096 \
    --p 0.04 0.08 0.12 0.16 0.20 0.25 0.30 0.40
