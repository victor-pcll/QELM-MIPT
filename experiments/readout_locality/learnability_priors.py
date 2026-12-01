#!/usr/bin/env python3
"""Flat against iid prior for the learnability of the QELM ``R^2(inf)``.

Same circuits and record as ``learnability.py`` (periodic Clifford brickwork,
``T = 2N``, mid-circuit bits only). The full effect group ``G_mid`` is listed
so that its strings can be weighted, over all ``4^N - 1`` Pauli strings:

- flat: weight 1 per string, ``R^2 = (|G_mid| - 1) / (4^N - 1)``;
- iid: weight ``3^{-|g|}`` (i.i.d. coefficients, each non-identity Pauli of a
  site weighted like the identity), ``R^2 = sum_{g in G_mid, g != I}
  3^{-|g|} / (2^N - 1)``; it favours low-weight strings.

Each is divided by its value for the group of the single-site ``Z`` strings,
``(2^N - 1) / (4^N - 1)`` and ``((4/3)^N - 1) / (2^N - 1)``: the learning
efficiency ``eta``. Listing ``2^{dim G}`` strings limits this to ``N <~ 20``.

Output: ``<out>/priors_N<N>.npz`` with ``eta`` ``(n_circuits, n_p, 2)``
(flat, iid), ``dim`` ``(n_circuits, n_p)``, ``p`` and ``config``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation import pair_distance as pd
from QELM.evaluation import readout_locality as rl
from QELM.evaluation.clifford_ridge import bit_times, draw_circuit, with_mask

P_DEFAULT = [round(0.08 + 0.01 * i, 2) for i in range(23)]


def popcount(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64)
    out = np.zeros(v.shape, dtype=np.int64)
    while np.any(v):
        out += (v & np.uint64(1)).astype(np.int64)
        v >>= np.uint64(1)
    return out


def group_basis(circuit) -> list[int]:
    """Independent generators (string keys) of ``G_mid``."""
    a_map, b_map = rl.parity_linear_maps(circuit)
    steps, _ = bit_times(circuit)
    mid = steps < circuit.T
    if not mid.any():
        return []
    a, keys = a_map[:, mid], pd._keys(b_map)[mid]
    null = rl.nullspace_gf2(a) if a.shape[0] else np.eye(keys.size, dtype=bool)
    gens = [int(np.bitwise_xor.reduce(keys[v])) for v in null if v.any()]
    return list(pd._xor_basis([g for g in gens if g]).values())


def efficiencies(circuit) -> tuple[int, float, float]:
    n = circuit.N
    basis = group_basis(circuit)
    group = np.zeros(1, dtype=np.int64)
    for g in basis:
        group = np.concatenate([group, group ^ g])
    mask = (1 << n) - 1
    support = popcount((group & mask) | (group >> n))
    flat = (group.size - 1) / (2.0**n - 1)
    iid = (float((3.0**-support).sum()) - 1) / ((4.0 / 3.0) ** n - 1)
    return len(basis), float(flat), iid


def one(n: int, depth: int, ps: list[float], seed: int, i: int):
    rng = np.random.default_rng((seed, n, i, 399))  # circuits of learnability.py
    gates = draw_circuit(n, depth, rng)
    u = rng.random((depth, n))
    res = [efficiencies(with_mask(gates, u, p)) for p in ps]
    return np.array([r[0] for r in res]), np.array([r[1:] for r in res])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--circuits", type=int, default=200)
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
        res = list(
            mapper(one, [n] * c, [2 * n] * c, [list(ps)] * c, [args.seed] * c, range(c))
        )
    finally:
        if pool is not None:
            pool.shutdown()
    config = {
        "n": n,
        "depth": 2 * n,
        "circuits": c,
        "p": list(ps),
        "seed": args.seed,
        "priors": ["flat", "iid"],
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"priors_N{n}.npz",
        dim=np.array([r[0] for r in res]),
        eta=np.array([r[1] for r in res]),
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"priors N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
