#!/usr/bin/env python3
"""Minimal readout order to learn an injected qubit (issue #398).

Periodic Clifford brickwork of #337. ``t0 = 2N`` monitored layers bring the
system to its steady state; a fresh input qubit then replaces site 0, and the
record is the mid-circuit bits of the whole circuit (``T = t0 + T_after``, no
final readout). For each circuit and ``p``, store the exact minimal order
``k*(Q)`` (fewest record bits whose parity reveals ``Q``) for the Paulis
``Q = X, Z, Y`` of the injected qubit, from
:func:`QELM.evaluation.injected_qubit.min_order` (255 = not learnable).

Output: ``<out>/injection_N<N>.npz`` with ``kstar`` ``(n_circuits, n_p, 3)``
(``uint8``, Paulis ``X, Z, Y``), ``p`` and ``config``.

Example::

    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/injection.py --n 8
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation import injected_qubit as iq
from QELM.evaluation.clifford_ridge import draw_circuit, with_mask

P_DEFAULT = [0.05, 0.1, 0.13, 0.16, 0.19, 0.22, 0.25, 0.3, 0.4]


def one(n: int, t0: int, after: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 398))
    depth = t0 + after
    gates = draw_circuit(n, depth, rng)
    u = rng.random((depth, n))
    out = np.zeros((len(ps), 3), dtype=np.uint8)
    for j, p in enumerate(ps):
        k = iq.min_order(with_mask(gates, u, p), t0)
        out[j] = [k[q] for q in iq.PAULIS]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--t0", type=int, default=0, help="injection layer (default 2N)")
    ap.add_argument("--after", type=int, default=0, help="layers after (default N)")
    ap.add_argument("--circuits", type=int, default=200)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    n, c = args.n, args.circuits
    t0, after = args.t0 or 2 * n, args.after or n
    ps = args.p or P_DEFAULT
    t_start = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool is not None else map
    try:
        res = list(
            mapper(
                one,
                [n] * c,
                [t0] * c,
                [after] * c,
                [list(ps)] * c,
                [args.seed] * c,
                range(c),
            )
        )
    finally:
        if pool is not None:
            pool.shutdown()
    config = {
        "n": n,
        "t0": t0,
        "after": after,
        "circuits": c,
        "p": list(ps),
        "seed": args.seed,
        "paulis": list(iq.PAULIS),
        "site": 0,
        "seconds": time.time() - t_start,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"injection_N{n}.npz",
        kstar=np.array(res),
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"injection N={n}: {c} circuits in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
