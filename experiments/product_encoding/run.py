#!/usr/bin/env python3
"""Pauli spectrum by weight and span of the effect, for product encodings (#434).

For each ``p``, ``--samples`` independent Haar circuits of the #392/#407
brickwork (``Z`` measurement with probability ``p`` after every half-layer, no
final readout, ``T = 4N``), one Born record each. Each sample stores
:func:`QELM.evaluation.product_encoding.haar_product_sample`: ``ws[k, s]``
(weight ``k``, span ``s`` on the ring) and the ``Y``-free sums ``xz[k]``.
The seeds are those of ``experiments/weight_spectrum/run.py`` (``--seed 0``):
the same circuits and records, so ``sum_s ws[k, s]`` equals its ``W_k``.

Writes ``runs/haar_N<N>.json`` after each ``p``; a new launch with the same
arguments skips (or with ``--extend`` tops up) the ``p`` already written.

    uv run python experiments/product_encoding/run.py --n 8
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

from QELM.evaluation.product_encoding import haar_product_sample  # noqa: E402

HERE = Path(__file__).resolve().parent
P_GRID = [0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20,
          0.22, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 0.90]  # fmt: skip
SAMPLES = {4: 2000, 6: 1000, 8: 1000, 10: 300, 12: 48}
HAAR_ID = 0  # MODEL_ID["haar"] of experiments/weight_spectrum/run.py
RATIO = 4

Job = tuple[int, float, int, int, int]


def _chunk(args: Job) -> np.ndarray:
    """``(count, N + 2, N + 1)``: one block of circuits."""
    n, p, seed, first, count = args
    out = np.zeros((count, n + 2, n + 1))
    for s in range(count):
        ss = np.random.SeedSequence([seed, HAAR_ID, n, round(p * 10_000), first + s])
        out[s] = haar_product_sample(n, p, (RATIO * n,), np.random.default_rng(ss))[0]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--p", type=float, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args(argv)

    samples = args.samples or SAMPLES[args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"haar_N{args.n}.json"
    result: dict[str, object] = {
        "n": args.n,
        "T": RATIO * args.n,
        "seed": args.seed,
        "circuit": "periodic Haar brickwork, Z measurement with probability p "
        "after every half-layer, no final readout, T = 4N half-layers",
        "layout": "per sample (N + 2) x (N + 1): rows k = 0..N are "
        "ws[k, span], row N + 1 is the Y-free sum xz[k]",
        "per_p": [],
    }
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != result[k] for k in ("n", "T", "seed")):
            raise SystemExit(f"{path} holds another configuration; use --out.")
        result["per_p"] = old["per_p"]
    rows = {row["p"]: row for row in result["per_p"]}  # type: ignore[attr-defined]
    chunk = max(1, min(samples // (4 * args.workers), 50))
    with ProcessPoolExecutor(args.workers) as pool:
        for p in args.p or P_GRID:
            have = len(rows[p]["samples"]) if p in rows else 0
            if have >= samples or (have and not args.extend):
                continue
            t0 = time.time()
            jobs = [
                (args.n, p, args.seed, f, min(chunk, samples - f))
                for f in range(have, samples, chunk)
            ]
            data = np.concatenate(list(pool.map(_chunk, jobs)))
            row = rows.get(p, {"p": p, "samples": []})
            row["samples"] = list(row["samples"]) + [
                [[float(f"{v:.7g}") for v in line] for line in s] for s in data
            ]
            if p not in rows:
                rows[p] = row
                result["per_p"].append(row)  # type: ignore[attr-defined]
            result["per_p"].sort(key=lambda d: d["p"])  # type: ignore[attr-defined]
            path.write_text(json.dumps(result))
            print(f"N={args.n} p={p}: {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
