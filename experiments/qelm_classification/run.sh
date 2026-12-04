#!/usr/bin/env bash
# Sweep of issue #426 (about 6 h on 4 cores). Resumable: finished jobs are skipped.
set -euo pipefail
OUT=${OUT:-outputs/qelm_classification}
P_ALL="0.05 0.10 0.13 0.15 0.17 0.19 0.21 0.25 0.30 0.40"
P_12="0.05 0.10 0.17 0.25 0.40"
COMMON="--shots 1 4 16 64 --orders 1 2 --train 1000 --test 500 --out $OUT"
RUN="uv run python experiments/qelm_classification/run.py"
$RUN --task mnist-angle --n 6 8 --p $P_ALL --circuits 24 $COMMON
$RUN --task mnist-angle --n 10 --p $P_ALL --circuits 8 $COMMON
$RUN --task basis --n 6 8 --p $P_ALL --circuits 24 $COMMON
$RUN --task basis --n 10 --p $P_ALL --circuits 6 $COMMON
$RUN --task mnist-amplitude --n 6 8 --p $P_ALL --circuits 16 $COMMON
$RUN --task mnist-amplitude --n 10 --p $P_ALL --circuits 4 $COMMON
$RUN --task mnist-angle --n 12 --p $P_12 --circuits 4 $COMMON
