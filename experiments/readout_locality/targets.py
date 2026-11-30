#!/usr/bin/env python3
"""Local targets in the measurement basis: ``Z_i`` and ``Z_i Z_{i+1}`` (issue #397).

The target is one input string confined in space and diagonal in the
measurement basis. For each circuit, ``p``, record (full or final readout)
and target, store its ``R^2`` for the full record, order 1, order 2 and the
cut-offs ``r`` (singles + pairs at distance ``<= r``), from
:func:`QELM.evaluation.pair_distance.clifford_targets` (exact, 0 or 1) or
:func:`~QELM.evaluation.pair_distance.dense_targets` (Haar, ``[Pi]_aa``).

Families and circuits as in ``distance.py`` (Clifford: those of ``run.py``,
periodic; Haar: those of ``order2.py``, open chain).

Output: ``<out>/targets_<family>_N<N>.npz`` with ``r2`` of shape
``(2 records, n_circuits, n_p, n_targets, 3 + l_max + 1)`` (columns full,
single, order 2, cut 0 .. l_max) and ``support`` ``(n_targets,)``.

Example::

    uv run python experiments/readout_locality/targets.py --family clifford --n 8
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import pair_distance as pd
from QELM.evaluation.clifford_ridge import draw_circuit, with_mask

P_CLIFFORD = [round(0.025 * i, 3) for i in range(13)] + [0.35, 0.4, 0.45, 0.5]
P_HAAR = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def one_clifford(n: int, depth: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 378))  # circuits of run.py
    gates = draw_circuit(n, depth, rng)
    u = rng.random((depth, n))
    keys, _ = pd.z_targets(n, "periodic")
    return np.array(
        [
            [pd.clifford_targets(with_mask(gates, u, p), keys, rec) for p in ps]
            for rec in pd.RECORDS
        ]
    )


def one_haar(n: int, depth: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 3901))  # circuits of order2.py
    base = ff.draw_circuit(n, depth, 0.0, "haar", rng)
    ff.draw_circuit(n, depth, 0.0, "clifford", rng)
    u = rng.random((depth, n))
    keys, _ = pd.z_targets(n, "open")
    return np.array(
        [
            [pd.dense_targets(ff.with_mask(base, u < p), keys, rec) for p in ps]
            for rec in pd.RECORDS
        ]
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=["clifford", "haar"], default="clifford")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--depth", type=int, default=0, help="T (default 2N)")
    ap.add_argument("--circuits", type=int, default=100)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    n, depth, c = args.n, args.depth or 2 * args.n, args.circuits
    ps = args.p or (P_CLIFFORD if args.family == "clifford" else P_HAAR)
    fn = one_clifford if args.family == "clifford" else one_haar
    boundary = "periodic" if args.family == "clifford" else "open"
    t0 = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool is not None else map
    try:
        res = list(
            mapper(fn, [n] * c, [depth] * c, [list(ps)] * c, [args.seed] * c, range(c))
        )
    finally:
        if pool is not None:
            pool.shutdown()
    r2 = np.stack(res, axis=1)
    _, support = pd.z_targets(n, boundary)
    config = {
        "family": args.family,
        "n": n,
        "depth": depth,
        "circuits": c,
        "p": list(ps),
        "seed": args.seed,
        "boundary": boundary,
        "records": list(pd.RECORDS),
        "targets": "Z_i (support 1) then Z_i Z_{i+1} (support 2)",
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"targets_{args.family}_N{n}.npz",
        r2=r2,
        support=support,
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"targets {args.family} N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
