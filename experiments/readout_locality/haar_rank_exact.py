#!/usr/bin/env python3
"""Exact rank of the Haar effect span of the mid-circuit record, one task at a time.

Same circuits and masks as ``learnability_haar.py`` (stream ``(seed, N, i,
3901)``), flat prior only: ``D = len(effect_basis(final=False))`` (identity
included). Each ``(circuit, p)`` is appended to ``<out>/haar_rank_N<N>.jsonl``
as soon as it is done, so a long run (``N = 7``: up to minutes per task and
``~D x 4^N`` complex entries in memory) can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import r2_budget as rb


def task(n: int, seed: int, i: int, p: float) -> dict:
    rng = np.random.default_rng((seed, n, i, 3901))
    depth = 2 * n
    haar = ff.draw_circuit(n, depth, 0.0, "haar", rng)
    ff.draw_circuit(n, depth, 0.0, "clifford", rng)
    u = rng.random((depth, n))
    t0 = time.time()
    rows = rb.effect_basis(ff.with_mask(haar, u < p), final=False)
    return {"i": i, "p": p, "dim": len(rows), "seconds": time.time() - t0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--circuits", type=int, default=24)
    ap.add_argument("--p", type=float, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("outputs/readout_locality"))
    args = ap.parse_args(argv)
    path = args.out / f"haar_rank_N{args.n}.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {(r["i"], r["p"]) for r in map(json.loads, path.read_text().split())}
    todo = [(i, p) for p in args.p for i in range(args.circuits) if (i, p) not in done]
    with ProcessPoolExecutor(args.workers) as pool, path.open("a") as fh:
        futs = [pool.submit(task, args.n, args.seed, i, p) for i, p in todo]
        for fut in as_completed(futs):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
