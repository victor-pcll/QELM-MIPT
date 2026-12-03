#!/usr/bin/env python3
"""Exact small-N check: eta at K = inf (rank) against eta_2 (Born, Renyi-2).

For random open-chain brickworks of ``N = 4`` qubits (Haar or Clifford gates,
``depth`` layers, no final readout), every record is enumerated with
:mod:`QELM.evaluation.fourier_framework`, and two normalised learnabilities
are computed for the 2-design (flat) input ensemble:

- ``eta_inf = (rank span{E_m} - 1) / (2^N - 1)``: ``R^2_flat(K = inf)``
  divided by its value ``(2^N - 1) / (4^N - 1)`` for a projective measurement;
- ``eta_2 = E_m[2^{N - Delta(m)} - 1] / (2^N - 1)``: the same ratio at
  ``K = 1`` shot (:func:`QELM.evaluation.record_contrast.learnability_ratio`).

Writes ``eta_check.json``: ``{"haar": [[p, eta_inf, eta_2], ...], ...}``.

    uv run python experiments/record_contrast/eta_check.py --out outputs/record_contrast
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from QELM.evaluation import fourier_framework as ff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--circuits", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/record_contrast"))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n, dim = args.n, 2**args.n
    out: dict[str, list[list[float]]] = {"haar": [], "clifford": []}
    for kind in out:
        while len(out[kind]) < args.circuits:
            p = float(rng.uniform(0.05, 0.6))
            circuit = ff.draw_circuit(n, args.depth, p, kind, rng)
            if ff.n_bits(circuit, final=False) > 14:
                continue
            effects = ff.enumerate_records(circuit, final=False).effects
            c = ff.feature_matrix(effects)
            keep = c[:, 0] > 1e-12
            c, effects = c[keep], effects[keep]
            rank = ff.span_rank(c)
            tr = np.einsum("mii->m", effects).real
            tr2 = np.einsum("mij,mji->m", effects, effects).real
            w = dim * tr2 / tr**2 - 1.0  # W(m) = 2^{N - Delta(m)} - 1
            eta2 = float(np.sum(c[:, 0] * w) / (dim - 1))
            out[kind].append([p, (rank - 1) / (dim - 1), eta2])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eta_check.json").write_text(json.dumps(out))
    for kind, rows in out.items():
        a = np.array(rows)
        print(kind, "eta_inf range", a[:, 1].min(), a[:, 1].max(),
              "max |eta_inf - eta_2|", np.abs(a[:, 1] - a[:, 2]).max())  # fmt: skip


if __name__ == "__main__":
    main()
