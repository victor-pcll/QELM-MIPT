#!/usr/bin/env python3
"""Product encoding + unmonitored pre-scrambling block V: sweep in p (#453).

Two models (:mod:`QELM.evaluation.prescrambled_encoding`):

- ``haar``: exact effects, Haar monitored circuit of #392/#407 (``T = 4N``,
  no final readout), ``V`` of ``--depth`` half-layers of Haar gates
  (default ``2N``). Per sample: the weight/span spectrum of
  ``V^dagger rho_m V`` (``(N + 2) x (N + 1)``, as in ``product_encoding``).
- ``clifford``: Clifford monitored circuit and Clifford ``V`` on the Choi
  state (``stim``). Per sample: the rank ``r`` of the record group and the
  weight histogram of its elements (exact for ``r <= --exact-rank``, else
  ``--draws`` uniform draws), and the importance-sampled ``t_u`` of
  :func:`~QELM.evaluation.prescrambled_encoding.subset_tail` for the iid
  (``u = 1/9``) and flat (``u = 1/3``) uniform-Bloch targets.

``--v fresh`` draws a new ``V`` for every circuit (annealed average over
``V``); ``--v fixed --v-seed s`` uses one ``V`` for all circuits and all
``p`` (quenched). The monitored circuits use the same seeds in both modes
(and, for ``haar`` with ``--depth 0``, the seeds of
``experiments/product_encoding/run.py``), so the comparison is paired.

Writes ``runs/<model>_<v>_d<depth>_N<N>.json`` after each ``p``; a new launch
skips the ``p`` already written (``--extend`` tops up).

    uv run python experiments/prescrambled_encoding/run.py --model haar --n 8
    uv run python experiments/prescrambled_encoding/run.py --model clifford \\
        --n 64 --v fixed --v-seed 0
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
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from QELM.evaluation.prescrambled_encoding import (  # noqa: E402
    brickwork_gates,
    choi_group,
    draw_clifford_history,
    group_weight_histogram,
    haar_prescrambled_sample,
    subset_tail,
)
from QELM.models.circuits.stabilizer import clifford_gate_programs  # noqa: E402

HERE = Path(__file__).resolve().parent
P_GRID = [0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.22,
          0.25, 0.30, 0.40]  # fmt: skip
SAMPLES = {
    "haar": {4: 2000, 6: 1000, 8: 600, 10: 200, 12: 32},
    "clifford": {16: 2000, 32: 1000, 64: 600, 128: 400},
}
HAAR_ID = 0  # MODEL_ID["haar"] of experiments/weight_spectrum/run.py
CLIFFORD_ID = 7  # any fixed tag distinct from the Haar streams
V_TAG = 4530  # stream of the fixed V
RATIO = 4

Job = tuple[str, int, float, int, int, int, int, str, int, int, int]


def _fixed_v_rng(model: str, n: int, depth: int, v_seed: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([V_TAG, int(model == "clifford"), n, depth, v_seed])
    )


def _chunk(args: Job) -> list[Any]:
    model, n, p, seed, first, count, depth, v_mode, v_seed, draws, exact_rank = args
    out: list[Any] = []
    if model == "haar":
        v_fixed = (
            brickwork_gates(n, depth, _fixed_v_rng(model, n, depth, v_seed))
            if v_mode == "fixed"
            else None
        )
        for s in range(count):
            ss = np.random.SeedSequence(
                [seed, HAAR_ID, n, round(p * 10_000), first + s]
            )
            if v_fixed is None:  # fresh V from its own stream: same circuit
                v_rng = np.random.default_rng(ss.spawn(1)[0])
                v = brickwork_gates(n, depth, v_rng)
            else:
                v = v_fixed
            res = haar_prescrambled_sample(
                n, p, RATIO * n, v, np.random.default_rng(ss)
            )
            out.append([[float(f"{x:.7g}") for x in line] for line in res])
        return out
    v_idx = None
    if v_mode == "fixed":
        v_idx = _fixed_v_rng(model, n, depth, v_seed).integers(
            len(clifford_gate_programs()), size=(depth, n // 2)
        )
    for s in range(count):
        ss = np.random.SeedSequence(
            [seed, CLIFFORD_ID, n, round(p * 10_000), first + s]
        )
        circ_rng, v_rng, born_rng, hist_rng = (
            np.random.default_rng(c) for c in ss.spawn(4)
        )
        if v_idx is None:
            vi = v_rng.integers(len(clifford_gate_programs()), size=(depth, n // 2))
        else:
            vi = v_idx
        gates, measured = draw_clifford_history(
            n, p, RATIO * n, depth, circ_rng, v_indices=vi
        )
        gens, _ = choi_group(gates, measured, seed=int(born_rng.integers(2**63)))
        hist, exact = group_weight_histogram(
            gens, n, hist_rng, samples=draws, exact_rank=exact_rank
        )
        sub = {
            prior: [float(f"{x:.6g}") for x in subset_tail(gens, n, u, hist_rng)]
            for prior, u in (("iid", 1 / 9), ("flat", 1 / 3))
        }
        out.append(
            {
                "r": int(gens.shape[0]),
                "exact": bool(exact),
                "hist": [float(f"{x:.6g}") for x in hist],
                "sub": sub,
            }
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=("haar", "clifford"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--depth", type=int, default=None, help="default 2N")
    parser.add_argument("--v", choices=("fresh", "fixed"), default="fresh")
    parser.add_argument("--v-seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--exact-rank", type=int, default=14)
    parser.add_argument("--p", type=float, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args(argv)

    depth = 2 * args.n if args.depth is None else args.depth
    samples = args.samples or SAMPLES[args.model][args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "fresh" if args.v == "fresh" else f"fixed{args.v_seed}"
    path = args.out / f"{args.model}_{tag}_d{depth}_N{args.n}.json"
    result: dict[str, Any] = {
        "model": args.model,
        "n": args.n,
        "T": RATIO * args.n,
        "depth": depth,
        "v": args.v,
        "v_seed": args.v_seed if args.v == "fixed" else None,
        "seed": args.seed,
        "draws": args.draws,
        "exact_rank": args.exact_rank,
        "per_p": [],
    }
    if path.exists():
        old = json.loads(path.read_text())
        keys = ("model", "n", "T", "depth", "v", "v_seed", "seed")
        if any(old[k] != result[k] for k in keys):
            raise SystemExit(f"{path} holds another configuration; use --out.")
        result["per_p"] = old["per_p"]
    rows = {row["p"]: row for row in result["per_p"]}
    chunk = max(1, min(samples // (4 * args.workers), 50))
    with ProcessPoolExecutor(args.workers) as pool:
        for p in args.p or P_GRID:
            have = len(rows[p]["samples"]) if p in rows else 0
            if have >= samples or (have and not args.extend):
                continue
            t0 = time.time()
            jobs: list[Job] = [
                (
                    args.model,
                    args.n,
                    p,
                    args.seed,
                    f,
                    min(chunk, samples - f),
                    depth,
                    args.v,
                    args.v_seed,
                    args.draws,
                    args.exact_rank,
                )  # fmt: skip
                for f in range(have, samples, chunk)
            ]
            data = [x for part in pool.map(_chunk, jobs) for x in part]
            row = rows.get(p, {"p": p, "samples": []})
            row["samples"] = list(row["samples"]) + data
            if p not in rows:
                rows[p] = row
                result["per_p"].append(row)
            result["per_p"].sort(key=lambda d: d["p"])
            path.write_text(json.dumps(result))
            print(f"{path.name} p={p}: {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
