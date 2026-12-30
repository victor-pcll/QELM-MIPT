"""Clifford reference for the symmetric Haar cluster runs at the same small sizes.

Same protocol and points as ``run_eigen.py cluster`` with Clifford gates
(:mod:`symmetric_cluster`): ``Delta``, probability that each charge is read,
and the hidden rank of the two leftmost sites, ``N = 6, 8``.

    uv run python experiments/j_structure/clifford_small.py --out FILE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from QELM.evaluation.j_structure import budget, charge_status, symmetric_groups
from QELM.evaluation.symmetric_cluster import draw

POINTS = (
    (0.2, 0.0, 2), (0.2, 0.6, 2), (0.5, 0.2, 2), (0.1, 0.0, 2), (0.1, 0.2, 2),
    (0.1, 0.3, 2), (0.1, 0.4, 2), (0.1, 0.5, 2), (0.2, 0.0, 8), (0.2, 0.0, 32),
)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = []
    for n in (6, 8):
        for pu, ps, mult in POINTS:
            rng = np.random.default_rng([2026, n, int(1000 * pu), int(1000 * ps), mult])
            rows = []
            for _ in range(a.circuits):
                g = symmetric_groups(draw(n, mult * n, pu, ps, rng), [mult * n])[0]
                ch = charge_status(g.inputs, n)
                b = budget(g.inputs, n, [0, 1])
                rows.append(
                    (
                        n - g.inputs.shape[0],
                        ch["even"],
                        ch["odd"],
                        b.read,
                        b.hidden,
                        (2.0**b.read - 1) / 15,
                        (2.0 ** g.inputs.shape[0] - 1) / (2.0**n - 1),
                    )
                )
            r = np.array(rows, dtype=float).mean(axis=0)
            out.append(
                {
                    "n": n,
                    "pu": pu,
                    "ps": ps,
                    "T": mult * n,
                    "delta": r[0],
                    "P_even_read": r[1],
                    "P_odd_read": r[2],
                    "edge2_read": r[3],
                    "edge2_hidden": r[4],
                    "edge2_mean_diag": r[5],
                    "score_norm": r[6],
                    "circuits": a.circuits,
                }
            )
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
