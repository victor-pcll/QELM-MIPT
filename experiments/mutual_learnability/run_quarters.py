#!/usr/bin/env python3
"""Quarter regions (I_2 of antipodal quarters, I_3): Clifford ranks or Haar weights.

Periodic brickwork, ``Z`` measurement of each site with probability ``p`` after
every half-layer, no final readout, maximally mixed input (Born records).

- ``--model clifford``: ``k_X`` of the regions of
  :data:`QELM.evaluation.mutual_learnability.REGIONS` at ``T = 2N`` and ``4N``
  (prefixes of one circuit, nested masks ``u < p``).
- ``--model haar``: ``W_X(m)`` from the exact Kraus operator
  (:func:`QELM.evaluation.haar_mipt.evolve_kraus`) at the depths ``--ratios``.

Output: ``<out>/quarters_<model>_N<N>.npz``, ``x`` of shape
``(samples, n_p, n_depths, n_starts, 7)`` (``k_X`` or ``W_X``), ``p``,
``depths``, ``starts``.

    OMP_NUM_THREADS=1 uv run python experiments/mutual_learnability/run_quarters.py \
        --model clifford --n 32 --samples 800
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.clifford_ridge import CliffordQELM, draw_circuit, with_mask
from QELM.evaluation.haar_mipt import evolve_kraus
from QELM.evaluation.mutual_learnability import (
    clifford_quarter_ranks,
    haar_quarter_weights,
)
from QELM.evaluation.range_readout import effect_group

P_CLIFFORD = [0.06, 0.08, 0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19]
P_CLIFFORD += [0.20, 0.22, 0.24, 0.27, 0.30, 0.40]
P_HAAR = [0.08, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.30]


def starts_of(n: int, n_starts: int) -> list[int]:
    return sorted({int(round(i * n / n_starts)) % n for i in range(n_starts)})


def clifford_one(n: int, ps: list[float], depths: list[int], starts: list[int], i: int):
    rng = np.random.default_rng((n, i, 4401))
    t_max = max(depths)
    gates, u = draw_circuit(n, t_max, rng), rng.random((t_max, n))
    out = np.zeros((len(ps), len(depths), len(starts), 7), dtype=np.int16)
    for j, p in enumerate(ps):
        c = with_mask(gates, u, p)
        for d, t in enumerate(depths):
            sub = CliffordQELM(gates=c.gates[:t], measured=c.measured[:t])
            out[j, d] = clifford_quarter_ranks(effect_group(sub, seed=i), n, starts)
    return out


def haar_one(n: int, ps: list[float], depths: list[int], starts: list[int], i: int):
    out = np.zeros((len(ps), len(depths), len(starts), 7))
    for j, p in enumerate(ps):
        rng = np.random.default_rng((n, i, j, 4402))
        for d, k, _ in evolve_kraus(n, p, depths, rng, np.complex64):
            out[j, d] = haar_quarter_weights(k.astype(np.complex128), n, starts)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["clifford", "haar"], default="clifford")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--ratios", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("outputs/mutual_learnability"))
    a = ap.parse_args()
    ps = a.p or (P_CLIFFORD if a.model == "clifford" else P_HAAR)
    depths = [r * a.n for r in a.ratios]
    starts = starts_of(a.n, a.starts)
    fn = clifford_one if a.model == "clifford" else haar_one
    t = time.time()
    jobs = [(a.n, ps, depths, starts, i) for i in range(a.samples)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = np.array(list(ex.map(fn, *zip(*jobs, strict=True))))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / f"quarters_{a.model}_N{a.n}.npz",
        x=res,
        p=np.array(ps),
        depths=np.array(depths),
        starts=np.array(starts),
    )
    print(
        f"{a.model} N = {a.n}: {a.samples} samples in {time.time() - t:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
