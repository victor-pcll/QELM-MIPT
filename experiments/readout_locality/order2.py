#!/usr/bin/env python3
"""Readouts of order 1 and 2 of Haar and Clifford circuits (issue #394).

Open brickwork of :mod:`QELM.evaluation.fourier_framework`, ``T = 2N``,
final ``Z`` readout, XZ inputs. For each circuit the Haar gates, the Clifford
gates and the uniform numbers ``u`` of the mask are drawn once and shared by
every ``p`` (nested masks ``u < p``); Haar and Clifford share the mask.

For each circuit, gate set and ``p``, the script stores the two span terms of
:class:`QELM.evaluation.low_order_readout.SpanTerms` (rank and
``sum_a w_a [Pi]_aa`` of the whitened span on the visible strings) for:

- ``k = 1``: the parities of one bit (the ``N_bits`` single-bit means);
- ``k = 2``: the parities of at most two bits;
- the full record (``Pi_C``, from :func:`r2_budget.effect_basis`), only for
  the first ``--full-circuits`` circuits, because it costs minutes per circuit
  at ``N = 6`` and is out of reach at ``N = 8``.

The mean budget follows from them (``low_order_readout.budget_from_terms``).

Output: ``<out>/order2_N<N>.npz`` with ``rank`` and ``wtr`` of shape
``(2, n_circuits, n_p, 3)`` (kinds ``haar, clifford``; last index ``k = 1,
k = 2, full``; ``-1`` / ``nan`` where the full span was not computed) and
``bits`` ``(n_circuits, n_p)``.

Example::

    uv run python experiments/readout_locality/order2.py --n 4 --circuits 64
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

KINDS = ("haar", "clifford")
P_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def one_circuit(
    n: int, depth: int, ps: list[float], full: bool, seed: int, i: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Span terms of one circuit (Haar and Clifford) at every ``p``."""
    rng = np.random.default_rng((seed, n, i, 3901))
    base = {kind: ff.draw_circuit(n, depth, 0.0, kind, rng) for kind in KINDS}
    u = rng.random((depth, n))
    w = ff.input_weights(n, "xz")
    rank = np.full((2, len(ps), 3), -1, dtype=np.int64)
    wtr = np.full((2, len(ps), 3), np.nan)
    bits = np.zeros(len(ps), dtype=np.int64)
    for j, p in enumerate(ps):
        for a, kind in enumerate(KINDS):
            circ = ff.with_mask(base[kind], u < p)
            nb = ff.n_bits(circ)
            bits[j] = nb
            subsets = ff.parity_subsets(nb, 2)
            rows = lo.parity_rows(circ, subsets)
            single = np.array([len(s) == 1 for s in subsets])
            terms = [lo.span_terms(rows[single], w), lo.span_terms(rows, w)]
            if full:
                terms.append(lo.span_terms(rb.effect_basis(circ), w))
            for c, t in enumerate(terms):
                rank[a, j, c], wtr[a, j, c] = t.rank, t.wtrace
    return rank, wtr, bits


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--depth", type=int, default=0, help="T (default 2N)")
    ap.add_argument("--circuits", type=int, default=64)
    ap.add_argument(
        "--full-circuits",
        type=int,
        default=-1,
        help="circuits with the full span (default all)",
    )
    ap.add_argument("--p", type=float, nargs="+", default=P_GRID)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    n, depth, c = args.n, args.depth or 2 * args.n, args.circuits
    n_full = c if args.full_circuits < 0 else min(args.full_circuits, c)
    t0 = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool is not None else map
    try:
        res = list(
            mapper(
                one_circuit,
                [n] * c,
                [depth] * c,
                [list(args.p)] * c,
                [i < n_full for i in range(c)],
                [args.seed] * c,
                range(c),
            )
        )
    finally:
        if pool is not None:
            pool.shutdown()
    rank = np.stack([r[0] for r in res], axis=1)
    wtr = np.stack([r[1] for r in res], axis=1)
    bits = np.stack([r[2] for r in res])
    config = {
        "n": n,
        "depth": depth,
        "circuits": c,
        "full_circuits": n_full,
        "p": list(args.p),
        "seed": args.seed,
        "geometry": "open brickwork of fourier_framework, nested masks u < p, "
        "final Z readout, XZ inputs; Haar and Clifford share the mask",
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"order2_N{n}{'' if depth == 2 * n else f'_T{depth}'}.npz",
        rank=rank,
        wtr=wtr,
        bits=bits,
        p=np.array(args.p),
        config=json.dumps(config),
    )
    print(f"order2 N={n}: {c} circuits in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
