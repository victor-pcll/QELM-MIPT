#!/usr/bin/env python3
"""Clifford samples of ``Delta(T)`` at several depths for the depth gain.

Output: ``<out>/depth_gain_N<N>.npz`` with ``delta`` ``(n_circuits, n_p,
n_depths)`` (``int16``), ``p``, ``depths`` and ``config``.

Example::

    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/run.py --n 32 --circuits 2000
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.depth_gain import sample

P_DEFAULT = [round(0.06 + 0.01 * i, 2) for i in range(27)]
RATIOS = [1, 2, 3, 4, 6]


def one(n: int, ps: list[float], depths: list[int], seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng((seed, n, i, 4242))
    return sample(n, ps, depths, rng).astype(np.int16)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--circuits", type=int, default=200)
    ap.add_argument("--p", type=float, nargs="+", default=P_DEFAULT)
    ap.add_argument("--ratios", type=float, nargs="+", default=RATIOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/depth_gain"))
    args = ap.parse_args(argv)
    n = args.n
    depths = [int(round(r * n)) for r in args.ratios]
    t = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(
            ex.map(
                one,
                *zip(
                    *[(n, args.p, depths, args.seed, i) for i in range(args.circuits)]
                ),
                chunksize=4,
            )
        )
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "n": n,
        "circuits": args.circuits,
        "seed": args.seed,
        "ratios": args.ratios,
    }
    np.savez_compressed(
        args.out / f"depth_gain_N{n}.npz",
        delta=np.array(res),
        p=np.array(args.p),
        depths=np.array(depths),
        config=json.dumps(config),
    )
    print(f"N = {n}: {args.circuits} circuits in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
