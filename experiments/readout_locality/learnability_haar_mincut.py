#!/usr/bin/env python3
"""Flat ``R^2(inf)`` of the Haar mid-circuit record at large ``N`` (min-cut).

The exact span of ``learnability_haar.py`` costs ``~4^N x D`` (``N <= 6``).
For Haar gates the dimension of the effect span depends on the mask only and
is bounded by ``2^C``, ``C`` the minimum cut between the input and the
mid-circuit records (:func:`QELM.evaluation.effect_rank.mincut_bits` with
``final=False``; gates with no record in their future are traced out). The
flat readout of order ``inf`` is then

    R^2_flat(inf) = (2^C - 1) / (4^N - 1),   eta = R^2 / R^2_max,
    R^2_max = (2^N - 1) / (4^N - 1)          (a single basis read),

computed by a max-flow on the space-time graph, for any ``N``. Limits:

- ``2^C`` is an upper bound. Against the exact ``D`` at ``N = 3..6`` (same
  masks) it is exact on 99% of the circuits, otherwise ``D >= 0.75 x 2^C``,
  and the mean ``R^2`` is biased up by at most 1.3%;
- the flat prior only: the iid weights need the projector on the span, so
  iid stays exact at ``N <= 6``.

Masks: ``u < p`` with ``u`` drawn after the Haar and Clifford gates of the
stream ``(seed, N, i, 3901)``, the masks of ``learnability_haar.py``.

Output: ``<out>/haar_mincut_N<N>.npz`` with ``cut`` ``(n_circuits, n_p)``
(``C`` in bits), ``p`` and ``config``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation.effect_rank import mincut_bits

P_DEFAULT = [round(0.02 * k, 2) for k in range(1, 31)]


def masks(n: int, seed: int, i: int) -> np.ndarray:
    """The uniforms ``u`` of circuit ``i``: the mask is ``u < p``."""
    rng = np.random.default_rng((seed, n, i, 3901))  # circuits of order2.py
    depth = 2 * n
    ff.draw_circuit(n, depth, 0.0, "haar", rng)
    ff.draw_circuit(n, depth, 0.0, "clifford", rng)
    return rng.random((depth, n))


def one(n: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    u = masks(n, seed, i)
    return np.array([mincut_bits(u < p, final=False) for p in ps])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--circuits", type=int, default=400)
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
        "record": "mid-circuit only",
        "boundary": "open",
        "seconds": time.time() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"haar_mincut_N{n}.npz",
        cut=np.stack(res),
        p=np.array(ps),
        config=json.dumps(config),
    )
    print(f"haar min-cut N={n}: {c} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
