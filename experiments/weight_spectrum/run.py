#!/usr/bin/env python3
"""Pauli-weight spectrum W_k of the effect without final readout (#392).

For each ``p``, ``--samples`` independent circuits of the periodic brickwork of
:mod:`QELM.evaluation.no_readout` (Haar or Clifford gates, ``Z`` measurement
of each site with probability ``p`` after every half-layer, no final readout),
read after ``T = r N`` half-layers for each ``r`` of ``--ratios``. Each sample
stores ``W_k``, ``k = 0..N`` (:mod:`QELM.evaluation.weight_spectrum`).

Writes ``runs/<model>_N<N>.json`` after each ``p``; a new launch with the same
arguments skips the ``p`` already written.

    uv run python experiments/weight_spectrum/run.py --model clifford --n 16
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from QELM.evaluation.weight_spectrum import (  # noqa: E402
    clifford_weight_sample,
    haar_weight_sample,
)

HERE = Path(__file__).resolve().parent
P_GRID = [0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20,
          0.22, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 0.90]  # fmt: skip
SAMPLES = {
    "haar": {6: 1000, 8: 1000, 10: 300},
    "clifford": {8: 2000, 12: 2000, 16: 2000, 20: 2000, 24: 1000, 28: 200},
}
MODEL_ID = {"haar": 0, "clifford": 1}


def _chunk(args: tuple[str, int, float, tuple[int, ...], int, int, int]) -> np.ndarray:
    """``(count, len(checkpoints), N + 1)``: ``W_k`` of a block of circuits."""
    model, n, p, checkpoints, seed, first, count = args
    out = np.zeros((count, len(checkpoints), n + 1))
    for s in range(count):
        ss = np.random.SeedSequence(
            [seed, MODEL_ID[model], n, round(p * 10_000), first + s]
        )
        rng = np.random.default_rng(ss)
        if model == "haar":
            out[s] = haar_weight_sample(n, p, checkpoints, rng)
        else:
            out[s] = clifford_weight_sample(n, p, checkpoints, rng)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODEL_ID), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--ratios", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--p", type=float, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    args = parser.parse_args(argv)

    samples = args.samples or SAMPLES[args.model][args.n]
    checkpoints = tuple(r * args.n for r in args.ratios)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}_N{args.n}.json"
    result: dict[str, object] = {
        "model": args.model,
        "n": args.n,
        "ratios": args.ratios,
        "seed": args.seed,
        "samples": samples,
        "circuit": f"periodic {args.model} brickwork, Z measurement with "
        "probability p after every half-layer, no final readout, T = ratio * N "
        "half-layers; W_k = sum_{|a| = k} Tr[rho P_a]^2, rho = E / Tr E",
        "per_p": [],
    }
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != result[k] for k in ("model", "n", "ratios", "seed")):
            raise SystemExit(f"{path} holds another configuration; use --out.")
        result["per_p"] = old["per_p"]
    done = {row["p"] for row in result["per_p"]}  # type: ignore[attr-defined]
    chunk = max(1, samples // (4 * args.workers))
    with ProcessPoolExecutor(args.workers) as pool:
        for p in args.p or P_GRID:
            if p in done:
                continue
            t0 = time.time()
            jobs = [
                (
                    args.model,
                    args.n,
                    p,
                    checkpoints,
                    args.seed,
                    f,
                    min(chunk, samples - f),
                )
                for f in range(0, samples, chunk)
            ]
            data = np.concatenate(list(pool.map(_chunk, jobs)))
            row: dict[str, object] = {"p": p}
            for i, r in enumerate(args.ratios):
                row[f"W_T{r}N"] = [[float(f"{v:.7g}") for v in s] for s in data[:, i]]
            result["per_p"].append(row)  # type: ignore[attr-defined]
            result["per_p"].sort(key=lambda d: d["p"])  # type: ignore[attr-defined]
            path.write_text(json.dumps(result))
            print(
                f"{args.model} N={args.n} p={p}: {time.time() - t0:.1f} s", flush=True
            )


if __name__ == "__main__":
    main()
