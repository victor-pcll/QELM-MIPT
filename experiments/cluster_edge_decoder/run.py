#!/usr/bin/env python3
"""Accuracy of empirical decoders of the Z2 x Z2 edge bit (one shot per state).

Protocol of :mod:`QELM.evaluation.cluster_edge_decoder`: for each point
``(p_u, p_s)`` and each fixed circuit (``T = r N`` steps), ``--shots``
trajectories with a random label ``y`` (the ``P_odd`` charge), split 80/20,
and three accuracies on the test set: ``RidgeCV`` on ``vec(M_T)``, the
affine GF(2) decoder on the full record and on ``M_T``; plus the Bayes
ceiling of the circuit (1 or 1/2).

Cuts (``--cut``): ``pu0`` (``p_u = 0``, ``p_s`` 0..1 step 0.05), ``pu0f``
(``p_u = 0``, ``p_s`` 0.36..0.64 step 0.02), ``vol`` (five points: SPT,
volume law, and the volume-law side of the trivial boundary) and ``grid`` (triangle
``p_u + p_s <= 1``, step 0.05). The decoders are trained on the first
``--gf2-circuits`` (GF(2)) and ``--ridge-circuits`` (Ridge) circuits of each
point only; the Bayes ceiling is computed on all ``--circuits``.

Output: ``<out>/<cut>_N<N>.npz`` with ``p_u``, ``p_s`` ``(points,)`` and
``bayes``, ``ridge``, ``ridge_train``, ``gf2``, ``gf2_mt``
``(circuits, points)`` (NaN where not computed).

    OMP_NUM_THREADS=1 uv run python experiments/cluster_edge_decoder/run.py \
        --cut pu0 --n 16 --circuits 40
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.cluster_edge_decoder import (
    bayes_learnable,
    gf2_accuracy,
    mt_bits,
    ridge_accuracy,
    sample_dataset,
    split,
)
from QELM.evaluation.symmetric_cluster import draw

KEYS = ("bayes", "ridge", "ridge_train", "gf2", "gf2_mt")


def points(cut: str) -> list[tuple[float, float]]:
    """``(p_u, p_s)`` of the cut."""
    if cut == "pu0":
        return [(0.0, round(s, 4)) for s in np.arange(0.0, 1.0001, 0.05)]
    if cut == "pu0f":
        return [(0.0, round(s, 4)) for s in np.arange(0.36, 0.6401, 0.02)]
    if cut == "vol":
        return [(0.0, 0.2), (0.2, 0.0), (0.5, 0.0), (0.6, 0.1), (0.3, 0.2)]
    if cut == "grid":
        g = np.round(np.arange(0.0, 1.0001, 0.05), 4)
        return [(float(u), float(s)) for u in g for s in g if u + s <= 1 + 1e-9]
    raise ValueError(cut)


def one(
    args: tuple[int, int, float, float, int, int, bool, bool, int],
) -> dict[str, float]:
    n, ratio, p_u, p_s, shots, seed, do_gf2, do_ridge, j = args
    rng = np.random.default_rng(
        [seed, n, j, int(round(1e4 * p_u)), int(round(1e4 * p_s))]
    )
    c = draw(n, ratio * n, p_u, p_s, rng)
    sample_seed, split_seed = (int(x) for x in rng.integers(2**31, size=2))
    out = {k: float("nan") for k in KEYS}
    out["bayes"] = 1.0 if bayes_learnable(c) else 0.5
    if not (do_gf2 or do_ridge):
        return out
    d = sample_dataset(c, shots, seed=sample_seed)
    train = split(shots, 0.8, seed=split_seed)
    if do_gf2:
        out["gf2"] = gf2_accuracy(d.bits, d.y, train)[1]
        out["gf2_mt"] = gf2_accuracy(mt_bits(d.M), d.y, train)[1]
    if do_ridge:
        out["ridge_train"], out["ridge"] = ridge_accuracy(d.M, d.y, train)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", choices=("pu0", "pu0f", "vol", "grid"), default="pu0")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ratio", type=int, default=2)
    ap.add_argument("--circuits", type=int, default=40)
    ap.add_argument("--gf2-circuits", type=int, default=10**9)
    ap.add_argument("--ridge-circuits", type=int, default=40)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/cluster_edge_decoder/data")
    )
    a = ap.parse_args()
    pts = points(a.cut)
    jobs = [
        (
            a.n,
            a.ratio,
            u,
            s,
            a.shots,
            a.seed,
            j < a.gf2_circuits,
            j < a.ridge_circuits,
            j,
        )
        for j in range(a.circuits)
        for (u, s) in pts
    ]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs, chunksize=2))
    arr = {k: np.array([r[k] for r in res]).reshape(a.circuits, len(pts)) for k in KEYS}
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out / f"{a.cut}_N{a.n}.npz",
        p_u=np.array([u for u, _ in pts]),
        p_s=np.array([s for _, s in pts]),
        shots=a.shots,
        ratio=a.ratio,
        **arr,
    )
    print(f"{a.cut} N={a.n}: {len(jobs)} circuits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
