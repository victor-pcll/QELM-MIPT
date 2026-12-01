#!/usr/bin/env python3
"""Relative contrast of the records, Haar and Clifford, no final readout.

For each circuit (periodic brickwork, ``Z`` measurement of each site with
probability ``p`` after every half-layer, no final readout) and one
Born-drawn record, writes ``Delta`` and the relative contrast ``kappa`` of
the three input ensembles of :mod:`QELM.evaluation.record_contrast`, at
``T = 2N`` and ``T = 4N`` half-layers. The Born mean of ``kappa`` is the mean
over the samples (records are drawn with the Born rule of the maximally
mixed input, which is the input average of every ensemble).

One JSON per ``(model, N)``: ``{"p": [...], "T": [2N, 4N], "samples":
{p: [[[Delta, k_design, k_sphere, k_xz] per T] per sample]}}``.

Run from the repository root:

    OMP_NUM_THREADS=1 uv run python experiments/record_contrast/run.py \
        --model haar --n 8 --samples 600 --out outputs/record_contrast
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from QELM.evaluation.record_contrast import (
    MAX_GROUP_RANK,
    clifford_contrast_sample,
    haar_contrast_sample,
)


def _one(args: tuple[str, int, float, int, int]) -> list[list[float]]:
    model, n, p, seed, max_rank = args
    rng = np.random.default_rng(seed)
    cps = [2 * n, 4 * n]
    if model == "haar":
        dtype = np.complex64 if n >= 12 else np.complex128
        out = haar_contrast_sample(n, p, cps, rng, dtype)
    else:
        out = clifford_contrast_sample(n, p, cps, rng, max_rank)
    return [[float(v) for v in row] for row in out]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["haar", "clifford"], required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--p", type=float, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-rank",
        type=int,
        default=MAX_GROUP_RANK,
        help="Clifford: product contrasts only for groups of rank <= this",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs/record_contrast"))
    args = parser.parse_args()
    ps = args.p if args.p else [round(x, 4) for x in np.arange(0.05, 0.351, 0.025)]
    jobs = [
        (
            args.model,
            args.n,
            p,
            int(args.seed * 10**7 + 10**5 * i + s),
            args.max_rank,
        )
        for i, p in enumerate(ps)
        for s in range(args.samples)
    ]
    with Pool(args.workers) as pool:
        res = pool.map(_one, jobs, chunksize=max(1, len(jobs) // (8 * args.workers)))
    samples: dict[str, list[list[list[float]]]] = {str(p): [] for p in ps}
    for job, r in zip(jobs, res, strict=True):
        samples[str(job[2])].append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}_N{args.n}.json"
    payload = {
        "model": args.model,
        "N": args.n,
        "p": ps,
        "T": [2 * args.n, 4 * args.n],
        "columns": ["delta", "kappa_design", "kappa_sphere", "kappa_xz"],
        "seed": args.seed,
        "samples": samples,
    }
    path.write_text(json.dumps(payload))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
