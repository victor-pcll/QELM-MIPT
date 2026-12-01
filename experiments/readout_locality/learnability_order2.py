#!/usr/bin/env python3
"""Flat ``R^2`` of the mid-circuit record at order 1, 2 and infinity.

Same circuits as ``learnability.py`` (periodic Clifford brickwork, ``T = 2N``,
mid-circuit bits only). With the flat prior on all ``4^N - 1`` Pauli strings,
the order-``k`` readout reads the distinct strings ``B S`` of the alive sets
with ``|S| <= k``, so ``R^2_flat(k) = D_k / (4^N - 1)``:

- ``D_1``: alive single bits (zero column of ``A``);
- ``D_2``: plus alive pairs (equal columns of ``A``), strings ``B_b + B_c``;
- ``D_inf = 2^(dim G_mid) - 1``.

Output: ``<out>/order2_learnability_N<N>.npz`` with ``count`` ``(n_circuits,
n_p, 3)`` (``D_1``, ``D_2``, ``dim G_mid``), ``p`` and ``config``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from learnability import P_DEFAULT  # noqa: E402

from QELM.evaluation import pair_distance as pd  # noqa: E402
from QELM.evaluation.clifford_ridge import (  # noqa: E402
    bit_times,
    draw_circuit,
    with_mask,
)
from QELM.evaluation.readout_locality import parity_linear_maps  # noqa: E402
from QELM.models.circuits.stabilizer import gf2_rank  # noqa: E402


def counts(circuit) -> tuple[int, int, int]:
    """``(D_1, D_2, dim G_mid)`` of the mid-circuit record."""
    a_map, b_map = parity_linear_maps(circuit)
    steps, _ = bit_times(circuit)
    mid = steps < circuit.T
    if not mid.any():
        return 0, 0, 0
    a, keys = a_map[:, mid], pd._keys(b_map)[mid]
    dim = gf2_rank(np.vstack([b_map[:, mid], a])) - gf2_rank(a)
    single = np.unique(keys[~a.any(axis=0)])
    single = single[single != 0]
    col = np.unique(np.packbits(a, axis=0).T, axis=0, return_inverse=True)[1].ravel()
    pairs = []
    for cl in np.unique(col):
        k = keys[col == cl]
        if k.size > 1:
            iu = np.triu_indices(k.size, 1)
            pairs.append(k[iu[0]] ^ k[iu[1]])
    both = np.unique(np.concatenate([single, *pairs])) if pairs else single
    both = both[both != 0]
    return int(single.size), int(both.size), int(dim)


def one(n: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 399))  # circuits of learnability.py
    gates = draw_circuit(n, 2 * n, rng)
    u = rng.random((2 * n, n))
    return np.array([counts(with_mask(gates, u, p)) for p in ps])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=16)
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
        res = list(mapper(one, [n] * c, [list(ps)] * c, [args.seed] * c, range(c)))
    finally:
        if pool is not None:
            pool.shutdown()
    config = {"n": n, "depth": 2 * n, "circuits": c, "p": list(ps),
              "seed": args.seed, "columns": ["D1", "D2", "dim_G_mid"],
              "seconds": time.time() - t0}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"order2_learnability_N{n}.npz",
        count=np.array(res),
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"order-2 learnability N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
