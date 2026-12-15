#!/bin/sh
# Sweep of issue #430 (about 6 h on 4 cores; resumable: finished circuits are skipped).
set -e
P="0.05 0.10 0.13 0.15 0.17 0.19 0.21 0.25 0.30 0.40"
R="uv run python experiments/parity_decoder/run.py --out outputs/parity_decoder --workers 4"
$R --n 4 6 --p $P --circuits 64 --records 2048
$R --n 8 --p $P --circuits 24 --records 1024
$R --n 6 --p $P --circuits 64 --records 2048 --scramble-factor 0
$R --n 10 --p 0.10 0.13 0.17 0.21 0.25 0.30 --circuits 6 --records 512
$R --n 8 --p $P --circuits 16 --records 1024 --scramble-factor 0
