#!/usr/bin/env python3
"""Record purity ``W`` and transpose overlap ``Q`` for the amplitude encoding (#455).

For each ``p``, ``--samples`` independent circuits of the #392/#407/#434
brickwork (``Z`` measurement with probability ``p`` after every half-layer,
no final readout, ``T = 4N``), one Born record each:

- ``haar``: :func:`QELM.evaluation.amplitude_encoding.haar_amplitude_sample`,
  ``(W, Q)`` per record, with the seeds of ``experiments/product_encoding``
  (``--seed 0``): the same circuits and records as #434 and the ``V``-free
  runs of #454;
- ``clifford``: :func:`QELM.evaluation.amplitude_encoding.clifford_amplitude_sample`,
  rank ``r`` and ``Y`` parity of the group per circuit.

Writes ``runs/<model>_N<N>.json`` after each ``p``; a new launch with the same
arguments skips (or with ``--extend`` tops up) the ``p`` already written.

    uv run python experiments/amplitude_encoding/run.py --model haar --n 8
    uv run python experiments/amplitude_encoding/run.py --model clifford --n 64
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

from QELM.evaluation.amplitude_encoding import (  # noqa: E402
    clifford_amplitude_sample,
    haar_amplitude_sample,
)

HERE = Path(__file__).resolve().parent
P_GRID = [0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.22,
          0.25, 0.30, 0.40]  # fmt: skip
SAMPLES = {
    "haar": {4: 2000, 6: 1000, 8: 600, 10: 200},
    "clifford": {16: 2000, 32: 1000, 64: 600, 128: 400, 256: 200},
}
MODEL_ID = {"haar": 0, "clifford": 1}  # as in experiments/weight_spectrum/run.py
RATIO = 4

Job = tuple[str, int, float, int, int, int]


def _chunk(args: Job) -> np.ndarray:
    """``(count, 2)``: one block of circuits."""
    model, n, p, seed, first, count = args
    sampler = haar_amplitude_sample if model == "haar" else clifford_amplitude_sample
    out = np.zeros((count, 2))
    for s in range(count):
        ss = np.random.SeedSequence(
            [seed, MODEL_ID[model], n, round(p * 10_000), first + s]
        )
        out[s] = sampler(n, p, (RATIO * n,), np.random.default_rng(ss))[0]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODEL_ID), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--p", type=float, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args(argv)

    samples = args.samples or SAMPLES[args.model][args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}_N{args.n}.json"
    layout = (
        "per sample [W, Q]"
        if args.model == "haar"
        else "per sample [rank r, 1 if the group is Y-even else 0]"
    )
    result: dict[str, object] = {
        "model": args.model,
        "n": args.n,
        "T": RATIO * args.n,
        "seed": args.seed,
        "circuit": "periodic brickwork, Z measurement with probability p "
        "after every half-layer, no final readout, T = 4N half-layers",
        "layout": layout,
        "per_p": [],
    }
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != result[k] for k in ("model", "n", "T", "seed")):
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
                (args.model, args.n, p, args.seed, f, min(chunk, samples - f))
                for f in range(have, samples, chunk)
            ]
            data = np.concatenate(list(pool.map(_chunk, jobs)))
            row = rows.get(p, {"p": p, "samples": []})
            row["samples"] = list(row["samples"]) + [
                [float(f"{v:.10g}") for v in s] for s in data
            ]
            if p not in rows:
                rows[p] = row
                result["per_p"].append(row)  # type: ignore[attr-defined]
            result["per_p"].sort(key=lambda d: d["p"])  # type: ignore[attr-defined]
            path.write_text(json.dumps(result))
            print(
                f"{args.model} N={args.n} p={p}: {time.time() - t0:.1f} s", flush=True
            )


if __name__ == "__main__":
    main()
