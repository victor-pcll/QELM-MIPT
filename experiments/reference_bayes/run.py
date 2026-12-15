#!/usr/bin/env python3
"""Sweep of the reference-qubit Bayesian decoder against ``p`` (issue #432).

For each size ``N``, measurement probability ``p`` and circuit index ``c``,
one periodic Haar brickwork is drawn (gates and measured sites fixed,
``t0 + T`` half-layers), ``S`` records are drawn with a uniform hidden bit
``Q`` encoded on the middle site at half-layer ``t0``, and the exact
Bayesian decoder (:mod:`QELM.evaluation.reference_bayes`) reads them. One
JSON file per ``(N, p)`` stores per-circuit summaries:

- ``entropy``: mean von Neumann entropy of ``R`` (bits), the order
  parameter of Gullans & Huse;
- ``r2``: mean ``|r|^2`` (``2 Tr rho_R^2 - 1``, Rényi-2 purity);
- ``r_abs`` and ``acc_axis = mean((1 + |r|) / 2)``: the Bayes accuracy of
  the outcome of ``R`` measured along the axis of its posterior Bloch vector
  (the label of Dehghani et al.), which reaches 1 when ``R`` is purified;
- ``z_abs``, ``z2``: mean ``|<Z_R>|`` and ``<Z_R>^2``;
- ``acc_exact``: ``mean((1 + |z|) / 2)``, the ``K = 1`` Bayes accuracy
  without the noise of ``Q``;
- ``acc_K``: Bayes accuracy from ``K`` records, for each ``K`` of ``--ks``.

Run from the repository root, for instance:

    uv run python experiments/reference_bayes/run.py --sizes 4 6 8 \
        --out /mnt/project-files/reference-bayes-432/runs
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from QELM.evaluation.born_spectrum import draw_circuit
from QELM.evaluation.reference_bayes import (
    k_shot_accuracy,
    reference_entropy_bits,
    sample_reference_records,
)

DEFAULT_P = [
    0.05,
    0.08,
    0.11,
    0.13,
    0.15,
    0.16,
    0.17,
    0.18,
    0.19,
    0.20,
    0.21,
    0.23,
    0.25,
    0.28,
    0.32,
    0.38,
]


def one_circuit(
    n: int,
    p: float,
    c: int,
    t0: int,
    depth: int,
    records: int,
    ks: list[int],
    seed: int,
) -> dict[str, Any]:
    """Summaries of circuit ``c`` of ``(n, p)``; seeded by ``(seed, n, p, c)``."""
    key = [seed, n, int(round(p * 10000)), c]
    circuit = draw_circuit(n, p, t0 + depth, np.random.default_rng(key + [0]))
    rng = np.random.default_rng(key + [1])
    rec = sample_reference_records(circuit, t0, records, rng)
    z = rec.bloch[:, 2]
    r2 = np.sum(rec.bloch**2, axis=1)
    acc = k_shot_accuracy(rec.q, rec.llr, ks, np.random.default_rng(key + [2]))
    return {
        "entropy": float(reference_entropy_bits(rec.bloch).mean()),
        "r2": float(r2.mean()),
        "r_abs": float(np.sqrt(r2).mean()),
        "acc_axis": float(((1 + np.sqrt(r2)) / 2).mean()),
        "z_abs": float(np.abs(z).mean()),
        "z2": float((z**2).mean()),
        "acc_exact": float(((1 + np.abs(z)) / 2).mean()),
        "acc_K": acc.tolist(),
    }


def _job(args: tuple[Any, ...]) -> tuple[int, float, list[dict[str, Any]], float]:
    n, p, circuits, t0, depth, records, ks, seed = args
    start = time.time()
    rows = [one_circuit(n, p, c, t0, depth, records, ks, seed) for c in circuits]
    return n, p, rows, time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--ps", type=float, nargs="+", default=DEFAULT_P)
    parser.add_argument(
        "--circuits",
        type=int,
        nargs="+",
        default=None,
        help="circuits per size (one value per size)",
    )
    parser.add_argument("--records", type=int, default=512)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument(
        "--t0", type=str, default="2N", help="scrambling half-layers, an integer or aN"
    )
    parser.add_argument(
        "--depth",
        type=str,
        default="2N",
        help="half-layers after the encoding, an integer or aN",
    )
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=432)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def steps(spec: str, n: int) -> int:
        return int(float(spec[:-1] or 1) * n) if spec.endswith("N") else int(spec)

    defaults = {4: 400, 6: 240, 8: 120, 10: 60, 12: 30, 14: 16}
    circuits = args.circuits or [defaults.get(n, 16) for n in args.sizes]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n, count in zip(args.sizes, circuits, strict=True):
        t0, depth = steps(args.t0, n), steps(args.depth, n)
        for p in args.ps:
            if (args.out / f"N{n}_p{p:.3f}.json").exists():
                continue  # finished in an earlier run
            for lo in range(0, count, args.chunk):
                cs = list(range(lo, min(count, lo + args.chunk)))
                jobs.append((n, p, cs, t0, depth, args.records, args.ks, args.seed))
    results: dict[tuple[int, float], list[dict[str, Any]]] = {}
    remaining = {(j[0], j[1]): 0 for j in jobs}
    for j in jobs:
        remaining[(j[0], j[1])] += 1
    with ProcessPoolExecutor(args.workers) as pool:
        for n, p, rows, dt in pool.map(_job, jobs):
            results.setdefault((n, p), []).extend(rows)
            remaining[(n, p)] -= 1
            print(f"N={n} p={p:.3f} +{len(rows)} circuits {dt:.1f}s", flush=True)
            if remaining[(n, p)] == 0:
                payload = {
                    "N": n,
                    "p": p,
                    "t0": steps(args.t0, n),
                    "depth": steps(args.depth, n),
                    "records": args.records,
                    "ks": args.ks,
                    "seed": args.seed,
                    "circuits": results[(n, p)],
                }
                path = args.out / f"N{n}_p{p:.3f}.json"
                path.write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
