#!/usr/bin/env python3
"""Edge ranks and bulk Delta of the symmetric cluster circuit (three phases).

Protocol of :mod:`QELM.evaluation.symmetric_cluster` (Lavasani, Alavirad &
Barkeshli 2021, ``X`` basis): updates drawn with probabilities
``(p_u, p_s, p_t)``. For each point and circuit, two runs of the same update
sequence: the edge probe (``k_L, k_R, k_LR``, input in the edge logical
qubits) and the bulk probe (``Delta``, one reference per site), read at
``T = r N`` time steps for the ``--ratios``.

Cuts (``--cut``): ``ps0`` (``p_s = 0``, ``p_u`` varies), ``pt0``
(``p_t = 0``), ``pu03`` (``p_u = 0.3``, ``p_s`` varies), ``grid`` (triangle,
step 0.05); ``ps0f``, ``pt0f``, ``pu03f``: the same cuts on fine windows
(step 0.01) around the transitions, for large ``N``; ``pu01f``, ``pu02f``,
``pu04f``, ``pu05f``: fine windows on horizontal cuts at ``p_u`` = 0.1, 0.2,
0.4, 0.5, to place the phase boundaries across the triangle; ``cut0``,
``cut03``: full cuts at ``p_u`` = 0 and 0.3, step 0.01; ``band``: the
step-0.025 points near the phase boundaries, to refine ``grid``; ``band2``:
the step-0.0125 points within 0.03 of them; ``fill``: the other step-0.025
points, so that ``grid + band + fill`` is the full step-0.025 triangle.

Output, saved after every ``--batch`` circuits and resumed from on restart:
``<out>/<cut>_N<N>.npz`` with ``k`` ``(samples, points, depths, 3)``,
``delta`` ``(samples, points, depths)``, ``p_u``, ``p_s``, ``depths``.

    OMP_NUM_THREADS=1 uv run python experiments/symmetric_cluster/run.py \
        --cut ps0 --n 32 --samples 600
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.symmetric_cluster import bulk_run, draw, edge_run, gate_programs

CUTS = ("ps0", "pt0", "pu03", "grid", "ps0f", "pt0f", "pu03f",
        "pu01f", "pu02f", "pu04f", "pu05f", "cut0", "cut03", "band",
        "band2", "fill")  # fmt: skip

# Phase boundaries (p_s, p_u) found up to N = 256 (README): the ``band`` cut
# adds the step-0.025 points within 0.05 of them to the step-0.05 ``grid``,
# ``band2`` the step-0.0125 points within 0.03.
SPT_VOLUME = [(0.0, 0.342), (0.090, 0.3), (0.264, 0.2), (0.40, 0.1)]
TO_TRIVIAL = [(0.337, 0.663), (0.345, 0.5), (0.350, 0.4), (0.360, 0.3),
              (0.380, 0.2), (0.418, 0.1), (0.5, 0.0)]  # fmt: skip


def _dist(p: tuple[float, float], line: list[tuple[float, float]]) -> float:
    """Distance from ``p`` to a polyline."""
    out = np.inf
    q = np.array(p)
    for a, b in zip(line[:-1], line[1:], strict=True):
        a_, b_ = np.array(a), np.array(b)
        t = np.clip(np.dot(q - a_, b_ - a_) / np.dot(b_ - a_, b_ - a_), 0, 1)
        out = min(out, float(np.linalg.norm(q - a_ - t * (b_ - a_))))
    return out


# Fine windows in ``p_s`` (step 0.01) of the horizontal cuts at fixed ``p_u``,
# placed on the transitions seen in the ``N = 128`` triangle.
ROWS = {
    "pu01f": (0.1, 0.36, 0.50),
    "pu02f": (0.2, 0.10, 0.45),
    "pu04f": (0.4, 0.28, 0.40),
    "pu05f": (0.5, 0.28, 0.40),
}


def points(cut: str) -> list[tuple[float, float]]:
    """``(p_u, p_s)`` of the cut."""
    if cut == "ps0":
        return [(round(u, 4), 0.0) for u in np.arange(0.20, 0.6001, 0.025)]
    if cut == "pt0":
        return [(round(u, 4), round(1 - u, 4)) for u in np.arange(0.50, 0.8501, 0.025)]
    if cut == "pu03":
        return [(0.3, round(s, 4)) for s in np.arange(0.0, 0.7001, 0.025)]
    if cut == "ps0f":
        return [(round(u, 4), 0.0) for u in np.arange(0.30, 0.4201, 0.01)]
    if cut == "pt0f":
        return [(round(u, 4), round(1 - u, 4)) for u in np.arange(0.62, 0.7201, 0.01)]
    if cut == "pu03f":
        ps = np.concatenate(
            [np.arange(0.04, 0.1601, 0.01), np.arange(0.30, 0.4201, 0.01)]
        )
        return [(0.3, round(s, 4)) for s in ps]
    if cut == "cut0":
        return [(0.0, round(s, 4)) for s in np.arange(0.0, 1.0001, 0.01)]
    if cut == "cut03":
        return [(0.3, round(s, 4)) for s in np.arange(0.0, 0.7001, 0.01)]
    if cut == "band":
        g = np.round(np.arange(0.0, 1.0001, 0.025), 4)
        coarse = {round(x, 4) for x in np.arange(0.0, 1.0001, 0.05)}
        return [
            (float(u), float(s))
            for u in g
            for s in g
            if u + s <= 1 + 1e-9
            and not (round(u, 4) in coarse and round(s, 4) in coarse)
            and min(_dist((s, u), SPT_VOLUME), _dist((s, u), TO_TRIVIAL)) <= 0.05
        ]
    if cut == "band2":
        g = np.round(np.arange(0.0, 1.0001, 0.0125), 4)
        mid = {round(x, 4) for x in np.arange(0.0, 1.0001, 0.025)}
        return [
            (float(u), float(s))
            for u in g
            for s in g
            if u + s <= 1 + 1e-9
            and not (round(u, 4) in mid and round(s, 4) in mid)
            and min(_dist((s, u), SPT_VOLUME), _dist((s, u), TO_TRIVIAL)) <= 0.03
        ]
    if cut == "fill":
        done = {(round(u, 4), round(s, 4)) for u, s in points("grid") + points("band")}
        g = np.round(np.arange(0.0, 1.0001, 0.025), 4)
        return [
            (float(u), float(s))
            for u in g
            for s in g
            if u + s <= 1 + 1e-9 and (round(u, 4), round(s, 4)) not in done
        ]
    if cut in ROWS:
        u, lo, hi = ROWS[cut]
        return [(u, round(s, 4)) for s in np.arange(lo, hi + 1e-4, 0.01)]
    grid = np.round(np.arange(0.0, 1.0001, 0.05), 4)
    return [(u, s) for u in grid for s in grid if u + s <= 1 + 1e-9]


def one(n: int, pts: list[tuple[float, float]], depths: list[int], cut: int, i: int):
    gate_programs()
    k = np.zeros((len(pts), len(depths), 3), dtype=np.int8)
    d = np.zeros((len(pts), len(depths)), dtype=np.int16)
    for j, (pu, ps) in enumerate(pts):
        rng = np.random.default_rng((n, i, j, cut, 4460))
        c = draw(n, max(depths), pu, ps, rng)
        k[j] = edge_run(c, depths, seed=i)
        d[j] = bulk_run(c, depths, seed=i)
    return k, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", choices=CUTS, default="ps0")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=20, help="circuits per save")
    ap.add_argument("--out", type=Path, default=Path("outputs/symmetric_cluster"))
    a = ap.parse_args()
    pts = points(a.cut)
    depths = [r * a.n for r in a.ratios]
    t = time.time()
    path = a.out / f"{a.cut}_N{a.n}.npz"
    a.out.mkdir(parents=True, exist_ok=True)
    ks: list[np.ndarray] = []
    ds: list[np.ndarray] = []
    if path.exists():  # resume: the file holds the circuits already done
        old = np.load(path)
        if list(old["depths"]) == depths and len(old["p_u"]) == len(pts):
            ks, ds = list(old["k"]), list(old["delta"])
    cut = CUTS.index(a.cut)
    with ProcessPoolExecutor(a.workers) as ex:
        while len(ks) < a.samples:  # save after every batch of circuits
            idx = range(len(ks), min(len(ks) + a.batch, a.samples))
            jobs = [(a.n, pts, depths, cut, i) for i in idx]
            for k, d in ex.map(one, *zip(*jobs, strict=True)):
                ks.append(k)
                ds.append(d)
            np.savez_compressed(
                path,
                k=np.array(ks),
                delta=np.array(ds),
                p_u=np.array([p[0] for p in pts]),
                p_s=np.array([p[1] for p in pts]),
                depths=np.array(depths),
            )
    print(
        f"{a.cut} N = {a.n}: {a.samples} samples, {time.time() - t:.0f} s", flush=True
    )


if __name__ == "__main__":
    main()
