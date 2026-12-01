#!/usr/bin/env python3
"""Learnability transition of the QELM ``R^2(inf)`` without final readout.

Periodic Clifford brickwork of #337, ``T = 2N``, record = mid-circuit bits
only. The population ``R^2`` of the full record, flat prior on all ``4^N - 1``
Pauli strings, counts the strings of the effect group ``G_mid`` (the strings
``B S`` of the alive sets ``S``):

    R^2_flat(inf) = (|G_mid| - 1) / (4^N - 1),    |G_mid| = 2^(dim G_mid),

and ``dim G_mid = rank [B; A] - rank A`` over GF(2)
(:func:`QELM.evaluation.readout_locality.parity_linear_maps`). The order
parameter is the number of input bits the QELM cannot learn,

    Delta = N - log2(1 + (4^N - 1) R^2_flat(inf)) = N - dim G_mid,

which is the entropy left in the system started from ``I / 2^N``: the
purification order parameter, here read as a learnability of the input.

Output: ``<out>/learnability_N<N>.npz`` with ``delta`` ``(n_circuits, n_p)``
(``uint16``), ``p`` and ``config``.

Example::

    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/learnability.py --n 32
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.clifford_ridge import bit_times, draw_circuit, with_mask
from QELM.evaluation.readout_locality import parity_linear_maps
from QELM.models.circuits.stabilizer import gf2_rank

P_DEFAULT = [round(0.08 + 0.01 * i, 2) for i in range(23)]


def learnable_dim(circuit) -> int:
    """``dim G_mid``: GF(2) dimension of the strings learnable from the
    mid-circuit bits."""
    a_map, b_map = parity_linear_maps(circuit)
    steps, _ = bit_times(circuit)
    mid = steps < circuit.T
    if not mid.any():
        return 0
    a = a_map[:, mid]
    return gf2_rank(np.vstack([b_map[:, mid], a])) - gf2_rank(a)


def one(n: int, depth: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 399))
    gates = draw_circuit(n, depth, rng)
    u = rng.random((depth, n))
    return np.array([n - learnable_dim(with_mask(gates, u, p)) for p in ps])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--depth", type=int, default=0, help="T (default 2N)")
    ap.add_argument("--circuits", type=int, default=200)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    n, c = args.n, args.circuits
    depth = args.depth or 2 * n
    ps = args.p or P_DEFAULT
    t0 = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool is not None else map
    try:
        res = list(
            mapper(one, [n] * c, [depth] * c, [list(ps)] * c, [args.seed] * c, range(c))
        )
    finally:
        if pool is not None:
            pool.shutdown()
    config = {
        "n": n,
        "depth": depth,
        "circuits": c,
        "p": list(ps),
        "seed": args.seed,
        "record": "mid-circuit bits only",
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"learnability_N{n}.npz",
        delta=np.array(res, dtype=np.uint16),
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"learnability N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
