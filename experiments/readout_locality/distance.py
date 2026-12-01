#!/usr/bin/env python3
"""Order-2 readout resolved in the distance of the pairs (issue #396).

For each circuit and ``p``, and for the full record and the final readout
alone, store the flat and iid ``R^2`` of

- ``shell(l)``: single bits + pairs at spatial distance exactly ``l``;
- ``cut(r)``: single bits + pairs at distance at most ``r``;
- the singles alone, every pair (order ``<= 2``) and the full record,

from :mod:`QELM.evaluation.pair_distance`.

Families:

- ``--family clifford``: periodic brickwork of #337 (``T = 2N``), exact
  string counting, periodic distance. The circuits are those of ``run.py``
  (same seed stream), so the full-record term can be read from
  ``locality_N<N>.npz``; ``--no-full`` skips its ``4^N`` dynamic programme.
- ``--family haar``: open brickwork of ``fourier_framework`` (``T = 2N``),
  Haar gates, open distance; the circuits of ``order2.py``.

Output: ``<out>/distance_<family>_N<N>.npz`` with ``shell`` and ``cut`` of
shape ``(2 records, 2 priors, n_circuits, n_p, l_max + 1)`` and ``scalars``
``(2 records, 2 priors, n_circuits, n_p, 3)`` (singles, order 2, full);
records ``full, final``, priors ``flat, iid``.

Example::

    uv run python experiments/readout_locality/distance.py --family clifford --n 8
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


def pack(results: list[list[pd.ShellCut]]) -> tuple[np.ndarray, ...]:
    """``(record, prior, p, l)`` shell and cut, ``(record, prior, p, 3)``."""
    shell = np.array(
        [[[r.shell_flat for r in rec], [r.shell_iid for r in rec]] for rec in results]
    )
    cut = np.array(
        [[[r.cut_flat for r in rec], [r.cut_iid for r in rec]] for rec in results]
    )
    scal = np.array(
        [
            [[(r.single[a], r.order2[a], r.full[a]) for r in rec] for a in (0, 1)]
            for rec in results
        ]
    )
    return shell, cut, scal


def one_clifford(
    n: int, depth: int, ps: list[float], full: bool, seed: int, i: int
) -> tuple[np.ndarray, ...]:
    # Same stream as run.py, so the circuits are those of locality_N<N>.npz.
    rng = np.random.default_rng((seed, n, i, 378))
    gates = draw_circuit(n, depth, rng)
    u = rng.random((depth, n))
    res = [
        [pd.clifford_shell_cut(with_mask(gates, u, p), rec, full) for p in ps]
        for rec in pd.RECORDS
    ]
    return pack(res)


def one_haar(
    n: int, depth: int, ps: list[float], full: bool, seed: int, i: int
) -> tuple[np.ndarray, ...]:
    # Same stream as order2.py (Haar gates, then Clifford gates, then u).
    rng = np.random.default_rng((seed, n, i, 3901))
    base = ff.draw_circuit(n, depth, 0.0, "haar", rng)
    ff.draw_circuit(n, depth, 0.0, "clifford", rng)
    u = rng.random((depth, n))
    res = [
        [pd.dense_shell_cut(ff.with_mask(base, u < p), rec) for p in ps]
        for rec in pd.RECORDS
    ]
    return pack(res)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=["clifford", "haar"], default="clifford")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--depth", type=int, default=0, help="T (default 2N)")
    ap.add_argument("--circuits", type=int, default=100)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--no-full", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    n, depth, c = args.n, args.depth or 2 * args.n, args.circuits
    ps = args.p or (P_CLIFFORD if args.family == "clifford" else P_HAAR)
    fn = one_clifford if args.family == "clifford" else one_haar
    t0 = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool is not None else map
    try:
        res = list(
            mapper(
                fn,
                [n] * c,
                [depth] * c,
                [list(ps)] * c,
                [not args.no_full] * c,
                [args.seed] * c,
                range(c),
            )
        )
    finally:
        if pool is not None:
            pool.shutdown()
    shell, cut, scal = (np.stack([r[k] for r in res], axis=2) for k in range(3))
    config = {
        "family": args.family,
        "n": n,
        "depth": depth,
        "circuits": c,
        "p": list(ps),
        "seed": args.seed,
        "full": not args.no_full,
        "boundary": "periodic" if args.family == "clifford" else "open",
        "records": list(pd.RECORDS),
        "priors": ["flat", "iid"],
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"distance_{args.family}_N{n}.npz",
        shell=shell,
        cut=cut,
        scalars=scal,
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"distance {args.family} N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
