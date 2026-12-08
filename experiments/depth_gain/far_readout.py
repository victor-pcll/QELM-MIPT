#!/usr/bin/env python3
"""Control: source -> detector readout R^2_{A->B} (Clifford, single-site A).

Input on one site ``A``, ridge on the records of the sites at distance
``>= N / 4`` from ``A`` (``far_learnability``), ``T = 4N``, no final readout.
With a Haar input on ``A`` and ``K`` shots, ``R^2_{A->B}(K) = K / (3 (K + 2))
x P(A learnable from B)``, so the probability is the whole ``p``-dependence.

Output: ``<out>/far_readout_N<N>.npz`` with ``k`` ``(n_circuits, n_p, 2, N)``.

    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/far_readout.py --n 16
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.clifford_ridge import draw_circuit, with_mask
from QELM.evaluation.depth_gain import far_learnability

P_DEFAULT = [0.06, 0.1, 0.13, 0.16, 0.19, 0.22, 0.26, 0.3, 0.4, 0.6]


def one(n: int, ps: list[float], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 4243))
    t = 4 * n
    gates, u = draw_circuit(n, t, rng), rng.random((t, n))
    return np.array(
        [far_learnability(with_mask(gates, u, p), n // 4) for p in ps], dtype=np.int8
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--circuits", type=int, default=100)
    ap.add_argument("--p", type=float, nargs="+", default=P_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/depth_gain"))
    a = ap.parse_args()
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, *zip(*[(a.n, a.p, 0, i) for i in range(a.circuits)])))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / f"far_readout_N{a.n}.npz", k=np.array(res), p=np.array(a.p)
    )
    print(f"N = {a.n}: {a.circuits} circuits in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
