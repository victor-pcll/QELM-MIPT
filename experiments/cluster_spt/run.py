#!/usr/bin/env python3
"""Edge ranks ``(k_L, k_R, k_LR)`` of the monitored cluster chain (issue #445).

Open chain, measurement-only cluster model (``X_i`` with probability ``p``,
otherwise ``Z_{i-1} X_i Z_{i+1}``; edges: ``X`` or nothing), edge inputs in
Bell pairs with two references (:mod:`QELM.evaluation.cluster_spt`). One set of
uniforms per sample, shared by all ``p`` (nested masks ``u < p``); the tableau
is read at ``T = r N`` for the ``--ratios`` (prefixes of one run).

Output: ``<out>/edges_<start>_N<N>.npz``, ``k`` of shape
``(samples, n_p, n_depths, 3)``, ``p``, ``depths``.

    OMP_NUM_THREADS=1 uv run python experiments/cluster_spt/run.py --n 32 --samples 1000
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.cluster_spt import STARTS, edge_ranks, with_p

P_GRID = [0.30, 0.34, 0.38, 0.40, 0.42, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49]
P_GRID += [0.50, 0.51, 0.52, 0.54, 0.58, 0.62, 0.70]


def one(n: int, ps: list[float], depths: list[int], start: str, burn: int, i: int):
    rng = np.random.default_rng((n, i, 4450, STARTS.index(start)))
    u = rng.random((burn + max(depths), n))
    out = np.zeros((len(ps), len(depths), 3), dtype=np.int8)
    for j, p in enumerate(ps):
        out[j] = edge_ranks(with_p(u, p), depths, start=start, burn=burn, seed=i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--start", choices=STARTS, default="cluster")
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    ap.add_argument("--burn-ratio", type=int, default=2, help="reset start only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/cluster_spt"))
    a = ap.parse_args()
    ps = a.p or P_GRID
    depths = [r * a.n for r in a.ratios]
    burn = a.burn_ratio * a.n if a.start == "reset" else 0
    t = time.time()
    jobs = [(a.n, ps, depths, a.start, burn, i) for i in range(a.samples)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = np.array(list(ex.map(one, *zip(*jobs, strict=True), chunksize=4)))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / f"edges_{a.start}_N{a.n}.npz",
        k=res,
        p=np.array(ps),
        depths=np.array(depths),
    )
    print(
        f"{a.start} N = {a.n}: {a.samples} samples in {time.time() - t:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
