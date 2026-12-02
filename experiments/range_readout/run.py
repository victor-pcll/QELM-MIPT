#!/usr/bin/env python3
"""Readout of range r against sum_{ell <= r} rho(ell) (#402).

For each ``p`` of ``--p``, ``--samples`` Clifford circuits of the no-readout
brickwork of #392 (``T = 4N``). Each circuit stores ``dim G_r`` (readout of
range r, :mod:`QELM.evaluation.range_readout`), ``dim G^in_r`` and the
prediction ``N (k(r) - k(r - 1))``.

Writes ``runs/clifford_N<N>.json`` after each ``p``; a new launch with the
same arguments skips the ``p`` already written.

    uv run python experiments/range_readout/run.py --n 32 --samples 200
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from QELM.evaluation.range_readout import sample  # noqa: E402

HERE = Path(__file__).resolve().parent
P_GRID = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25,
          0.30, 0.40, 0.50, 0.70, 0.90, 1.0]  # fmt: skip


def ranges_for(n: int) -> list[int]:
    """All ranges up to ``N / 2`` (and ``N``), coarser beyond 16 sites."""
    if n <= 32:
        return [*range(1, n // 2 + 1), n]
    fine = list(range(1, 17))
    return [*fine, *range(18, n // 2 + 1, 2), n]


def _job(args: tuple[int, float, int, list[int], int]) -> list[dict[str, list[float]]]:
    n, p, count, ranges, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        s = sample(n, p, 4 * n, ranges, rng)
        out.append({k: np.asarray(v).tolist() for k, v in s.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--p", type=float, nargs="+", default=P_GRID)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=402)
    ap.add_argument("--out", type=Path, default=HERE / "runs")
    args = ap.parse_args()

    n = args.n
    ranges = ranges_for(n)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"clifford_N{n}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault("meta", {"N": n, "T": 4 * n, "ranges": ranges, "seed": args.seed})
    data.setdefault("runs", {})
    chunks = max(1, args.workers) * 2
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ip, p in enumerate(args.p):
            key = f"{p:.4f}"
            if key in data["runs"] and len(data["runs"][key]) >= args.samples:
                continue
            t0 = time.time()
            sizes = [len(c) for c in np.array_split(np.arange(args.samples), chunks)]
            seeds = np.random.SeedSequence([args.seed, n, ip]).generate_state(chunks)
            jobs = [
                (n, p, c, ranges, int(s))
                for c, s in zip(sizes, seeds, strict=True)
                if c
            ]
            rows = [r for block in pool.map(_job, jobs) for r in block]
            data["runs"][key] = rows
            path.write_text(json.dumps(data))
            ro = np.mean([r["readout"] for r in rows], axis=0) / n
            print(
                f"N={n} p={p:.3f} {len(rows)} circuits {time.time() - t0:.0f}s "
                f"c(1)={ro[0]:.3f} c(N)={ro[-1]:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
