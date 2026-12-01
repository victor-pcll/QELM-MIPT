#!/usr/bin/env python3
"""Flat and iid ``R^2(inf)`` of the mid-circuit record, Haar against Clifford.

Open brickwork of ``fourier_framework`` (``T = 2N``), Haar gates and Clifford
gates on the same nested masks (the circuits of ``order2.py``). The record is
the mid-circuit bits only: the span of its effects is built by the backward
recursion of :func:`QELM.evaluation.r2_budget.effect_basis` with
``final=False``. Over all ``4^N - 1`` Pauli strings,

- flat (weight 1): ``R^2 = (D - 1) / (4^N - 1)``, ``D`` the dimension of
  the effect span (identity included);
- iid (weight ``3^{-|a|}``): the weighted trace of the projector on the
  whitened span over ``sum_a 3^{-|a|} = 2^N - 1``.

In Clifford ``D = |G_mid| <= 2^N`` (commuting effects); Haar effects do not
commute and ``D`` can reach ``4^N``. Cost ``~4^N x D`` per layer: ``N <= 6``.

Output: ``<out>/haar_learnability_N<N>.npz`` with ``r2`` ``(2 families,
n_circuits, n_p, 2 priors)`` (families haar, clifford; priors flat, iid),
``dim`` ``(2, n_circuits, n_p)``, ``p`` and ``config``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import low_order_readout as lo
from QELM.evaluation import r2_budget as rb

P_DEFAULT = [0.02, 0.05, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.4, 0.5]


def weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat and iid weights over ``pauli_codes`` order (site 0 first)."""
    codes = np.array(np.unravel_index(np.arange(4**n), (4,) * n)).T
    support = (codes > 0).sum(axis=1)
    return np.ones(4**n), 3.0**-support


def one(n: int, ps: list[float], seed: int, i: int):
    rng = np.random.default_rng((seed, n, i, 3901))  # circuits of order2.py
    depth = 2 * n
    haar = ff.draw_circuit(n, depth, 0.0, "haar", rng)
    cliff = ff.draw_circuit(n, depth, 0.0, "clifford", rng)
    u = rng.random((depth, n))
    wf, wi = weights(n)
    r2 = np.zeros((2, len(ps), 2))
    dim = np.zeros((2, len(ps)), dtype=int)
    for f, base in enumerate((haar, cliff)):
        for j, p in enumerate(ps):
            rows = rb.effect_basis(ff.with_mask(base, u < p), final=False)
            tf, ti = lo.span_terms(rows, wf), lo.span_terms(rows, wi)
            dim[f, j] = tf.rank + 1
            r2[f, j] = (tf.rank / (4.0**n - 1), ti.wtrace / (2.0**n - 1))
    return r2, dim


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--circuits", type=int, default=100)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    n, c, ps = args.n, args.circuits, args.p or P_DEFAULT
    t0 = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool is not None else map
    try:
        res = list(mapper(one, [n] * c, [list(ps)] * c, [args.seed] * c, range(c)))
    finally:
        if pool is not None:
            pool.shutdown()
    config = {
        "n": n,
        "depth": 2 * n,
        "circuits": c,
        "p": list(ps),
        "seed": args.seed,
        "families": ["haar", "clifford"],
        "priors": ["flat", "iid"],
        "boundary": "open",
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"haar_learnability_N{n}.npz",
        r2=np.stack([r[0] for r in res], axis=1),
        dim=np.stack([r[1] for r in res], axis=1),
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"haar learnability N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
