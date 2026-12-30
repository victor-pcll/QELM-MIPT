"""Eigenvectors of ``J`` in Clifford circuits: read / hidden / destroyed budgets.

Two models, both with one reference per input site (maximally mixed input):

- ``brickwork``: periodic Clifford brickwork of :mod:`clifford_ridge`, a ``Z``
  measurement of each site with probability ``p`` after every step, no final
  readout, ``T = 4N``. Per circuit: ``Delta``, the contiguous distances of the
  hidden code on the input and output sides, the smallest interval holding a
  read string, and the mean budget of intervals of length ``l``.
- ``longtime``: the same circuit at the :data:`POINTS` of the phase diagram,
  depths up to ``64 N``: ``Delta``, charges, hidden ranks of the edges.
- ``cluster``: symmetric ``Z2 x Z2`` cluster circuit of
  :mod:`symmetric_cluster` (open chain) on the cut ``p_u`` fixed, ``p_s``
  scanned, at several depths. Per circuit and depth: ``Delta``, whether each
  charge is read, the hidden ranks and hidden charge ranks of the left and
  right quarters and of the central half, and the distances.

    uv run python experiments/j_structure/run_clifford.py brickwork --n 64 \
        --circuits 60 --out runs/brickwork_N64.json
    uv run python experiments/j_structure/run_clifford.py cluster --n 64 \
        --circuits 60 --pu 0.3 --out runs/cluster_pu0.3_N64.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from QELM.evaluation.clifford_ridge import draw_circuit, with_mask
from QELM.evaluation.j_structure import (
    brickwork_groups,
    budget,
    charge_status,
    contiguous_distance,
    hidden_charge_rank,
    mean_budget,
    read_length,
    symmetric_groups,
)
from QELM.evaluation.symmetric_cluster import draw

P_BRICK = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.30)
P_S = tuple(round(0.05 * k, 3) for k in range(13))  # 0 .. 0.6


def lengths(n: int) -> list[int]:
    out, l_ = [], 1
    while l_ <= n // 2:
        out.append(l_)
        l_ *= 2
    return out


def brick_one(args: tuple[int, int, int]) -> list[dict[str, Any]]:
    n, c, seed = args
    rng = np.random.default_rng([seed, n, c])
    t = 4 * n
    gates = draw_circuit(n, t, rng)
    u = rng.random((t, n))
    starts = range(0, n, max(1, n // 16))
    rows = []
    for p in P_BRICK:
        g = brickwork_groups(with_mask(gates, u, p))
        rows.append(
            {
                "p": p,
                "delta": n - int(g.inputs.shape[0]),
                "d_in": contiguous_distance(g.inputs, n),
                "d_out": contiguous_distance(g.outputs, n),
                "l_read": read_length(g.inputs, n),
                "budget_in": {
                    str(l_): mean_budget(g.inputs, n, l_, True, starts).tolist()
                    for l_ in lengths(n)
                },
                "budget_out": {
                    str(l_): mean_budget(g.outputs, n, l_, True, starts).tolist()
                    for l_ in lengths(n)
                },
            }
        )
    return rows


def cluster_one(
    args: tuple[int, int, int, float, tuple[int, ...]],
) -> list[dict[str, Any]]:
    n, c, seed, pu, mults = args
    rng = np.random.default_rng([seed, n, c])
    depths = [m * n for m in mults]
    q = n // 4
    regions = {
        "L": np.arange(q),
        "R": np.arange(n - q, n),
        "M": np.arange(q, n - q),
    }
    rows = []
    for ps in P_S:
        if pu + ps > 1 + 1e-12:
            continue
        circ = draw(n, max(depths), pu, ps, rng)
        for d, g in zip(depths, symmetric_groups(circ, depths), strict=True):
            row: dict[str, Any] = {
                "ps": ps,
                "T": d,
                "delta": n - int(g.inputs.shape[0]),
                "charges": charge_status(g.inputs, n),
                "d_in": contiguous_distance(g.inputs, n, periodic=False),
                "d_out": contiguous_distance(g.outputs, n, periodic=False),
            }
            for side, grp in (("in", g.inputs), ("out", g.outputs)):
                for name, reg in regions.items():
                    b = budget(grp, n, reg)
                    row[f"{side}_{name}"] = [b.read, b.hidden, b.destroyed]
                    row[f"{side}_{name}_charge"] = hidden_charge_rank(grp, n, reg)
            rows.append(row)
    return rows


POINTS = ((0.1, 0.0), (0.2, 0.0), (0.2, 0.05), (0.5, 0.2))
"""``(p_u, p_s)`` of the long-time runs: deep SPT, SPT, SPT, volume law."""


def longtime_one(args: tuple[int, int, int, tuple[int, ...]]) -> list[dict[str, Any]]:
    n, c, seed, mults = args
    rng = np.random.default_rng([seed, n, c, 7])
    depths = [m * n for m in mults]
    q = n // 4
    left, right = np.arange(q), np.arange(n - q, n)
    rows = []
    for pu, ps in POINTS:
        circ = draw(n, max(depths), pu, ps, rng)
        for d, g in zip(depths, symmetric_groups(circ, depths), strict=True):
            rows.append(
                {
                    "pu": pu,
                    "ps": ps,
                    "T": d,
                    "delta": n - int(g.inputs.shape[0]),
                    "charges": charge_status(g.inputs, n),
                    "hid_L": budget(g.inputs, n, left).hidden,
                    "hid_R": budget(g.inputs, n, right).hidden,
                    "charge_L": hidden_charge_rank(g.inputs, n, left),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("brickwork", "cluster", "longtime"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--circuits", type=int, required=True)
    ap.add_argument("--pu", type=float, default=0.3)
    ap.add_argument("--mults", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.model == "brickwork":
        jobs: list[Any] = [(a.n, c, a.seed) for c in range(a.circuits)]
        fn: Any = brick_one
    elif a.model == "cluster":
        jobs = [(a.n, c, a.seed, a.pu, tuple(a.mults)) for c in range(a.circuits)]
        fn = cluster_one
    else:
        jobs = [(a.n, c, a.seed, tuple(a.mults)) for c in range(a.circuits)]
        fn = longtime_one
    with ProcessPoolExecutor(a.workers) as pool:
        circuits = list(pool.map(fn, jobs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "n": a.n, "seed": a.seed, "pu": a.pu, "mults": a.mults}
    a.out.write_text(json.dumps({**meta, "circuits": circuits}))


if __name__ == "__main__":
    main()
