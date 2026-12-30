"""Black-box GF(2) readout of monitored Clifford brickworks against the Bayes bound.

For each circuit: exact visibility (Bell-pair references), single-site
readout trained on three uniform batches at several budgets, and the
dimension ``k'`` reachable from product-state batches. See README.md.

    uv run python experiments/gf2_readout/run.py --n 16 --p 0.16 --circuits 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from QELM.evaluation import gf2_readout as g

FRACS = (0.25, 0.5, 0.75, 0.9, 1.0, 1.25)
MARGIN = 64


def one_circuit(n: int, p: float, seed: int, n_batches: int) -> dict:
    rng = np.random.default_rng([n, int(round(p * 1e4)), seed])
    c = g.draw_circuit(n, p, 4 * n, rng)
    vis = g.exact_visibility(c, seed=seed)
    tests = []
    for i in range(30):
        bases = "".join(rng.choice(list(g.BASES), n))
        tests.append((bases, *g.sample(c, bases, 20, int(rng.integers(2**31)))))
    s_max = int(max(FRACS) * (c.n_bits + 1)) + MARGIN
    train = {b: g.sample(c, b * n, s_max, int(rng.integers(2**31))) for b in g.BASES}
    single = []
    for f in (*FRACS, None):
        shots = s_max if f is None else int(f * (c.n_bits + 1))
        res = g.train_single_site(train, shots, tests)
        good = res.trained()
        single.append(
            dict(
                frac=f,
                shots=shots,
                rank=res.rank,
                declared=float(res.declared.mean()),
                trained=float(good.mean()),
                false_pos=int((res.declared & ~vis.single).sum()),
                missed=int((vis.single & ~res.declared).sum()),
            )
        )
    batches = [(b * n, *train[b]) for b in g.BASES]
    for _ in range(n_batches):
        bases = "".join(rng.choice(list(g.BASES), n))
        batches.append(
            (
                bases,
                *g.sample(c, bases, c.n_bits + 1 + MARGIN, int(rng.integers(2**31))),
            )
        )
    return dict(
        n=n,
        p=p,
        seed=seed,
        nbits=c.n_bits,
        k=vis.k,
        exact_single=float(vis.single.mean()),
        single=single,
        kprime=g.reachable_dimension(batches),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--circuits", type=int, default=8)
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("outputs/gf2_readout/runs"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [one_circuit(a.n, a.p, s, a.batches) for s in range(a.circuits)]
    (a.out / f"N{a.n}_p{a.p:.3f}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
