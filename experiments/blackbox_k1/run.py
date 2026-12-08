#!/usr/bin/env python3
"""Black-box one-shot training of the QELM decoder against the exact R^2(K=1) (#442).

For each ``p`` and each circuit (gates and measured sites drawn once):

1. ``2^s_max`` input states of a 2-design, **one shot each** (one Born record
   per state, state-vector simulation, depth ``4N``), records read at
   ``T = 2N`` and ``4N``.
2. For every prefix of ``S = 2^s`` states and both depths, leave-one-out
   pooled ``R^2`` (all ``4^N - 1`` Pauli targets) of
   - the one-hot readout of the record (state-prior online training of
     Romancino et al. for ``lambda = 0``, ridge-shrunk for ``lambda > 0``),
   - the ridge on the parities of at most ``k`` record bits, for each ``k``
     of ``--parity``;
   plus the pair estimate and the share of records seen once.
3. The exact ``R^2(K=1) = E[W] / ((d + 1)^2 (d - 1))`` of the same circuit,
   from its Kraus operator along ``--records`` Born records (analysis only).

Output: ``<out>/<gate>_<inputs>_N<N>.json``, one entry per ``p`` and circuit.

Example::

    OMP_NUM_THREADS=1 uv run python experiments/blackbox_k1/run.py --n 4 \\
        --circuits 16 --s-max 21 --parity 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from QELM.evaluation import blackbox_k1 as bb

LAMBDA_UNITS = [0.0, *np.logspace(-2, 2, 9).tolist()]  # times d^2


def one_circuit(task: dict) -> dict:
    """Train and score every decoder on one circuit."""
    n, p, seed = task["n"], task["p"], task["seed"]
    d = 2**n
    rng = np.random.default_rng(seed)
    t1, t2 = 2 * n, 4 * n
    c = bb.draw_circuit(n, p, t2, rng, gate=task["gate"])
    t0 = time.time()
    ref = bb.exact_reference(c, [t1, t2], task["records"], rng)
    psi = bb.sample_inputs(n, 2 ** task["s_max"], rng, task["inputs"])
    rec = bb.run_shots(c, psi, rng, [t1, t2])
    lams = [u * d * d for u in LAMBDA_UNITS]
    sizes = [2**s for s in range(task["s_min"], task["s_max"] + 1)]
    out: dict = {
        "p": p,
        "seed": seed,
        "bits": [c.n_measured(t1), c.n_measured(t2)],
        "exact_r2": ref.r2.tolist(),
        "exact_weight": ref.weight.tolist(),
        "exact_weight_se": ref.weight_se.tolist(),
        "entropy": ref.entropy.tolist(),
        "collision": ref.collision.tolist(),
        "onehot": [],
        "pair": [],
        "singletons": [],
        "distinct": [],
        "parity": {str(k): [] for k in task["parity"]},
    }
    for size in sizes:
        row_oh, row_pair, row_single, row_dist = [], [], [], []
        rows_par: dict[str, list] = {str(k): [] for k in task["parity"]}
        for t in (t1, t2):
            bits = rec[t][:size]
            (ids,) = bb.record_ids(bits)
            g = bb.group_states(psi[:size], ids)
            row_oh.append(bb.onehot_loo(g, lams).tolist())
            row_pair.append(bb.pair_estimate(g))
            row_single.append(bb.singleton_fraction(g))
            row_dist.append(int(g.count.size))
            for k in task["parity"]:
                feats = bb.parity_features(bits, k)
                rows_par[str(k)].append(bb.parity_loo(psi[:size], feats, lams).tolist())
        out["onehot"].append(row_oh)
        out["pair"].append(row_pair)
        out["singletons"].append(row_single)
        out["distinct"].append(row_dist)
        for k in task["parity"]:
            out["parity"][str(k)].append(rows_par[str(k)])
    out["seconds"] = time.time() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--p", type=float, nargs="+", default=None)
    ap.add_argument("--circuits", type=int, default=8)
    ap.add_argument("--s-min", type=int, default=8)
    ap.add_argument("--s-max", type=int, default=18)
    ap.add_argument("--parity", type=int, nargs="*", default=[1])
    ap.add_argument("--records", type=int, default=1000)
    ap.add_argument("--gate", choices=bb.GATES, default="haar")
    ap.add_argument("--inputs", choices=bb.INPUTS, default="haar")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/blackbox_k1"))
    args = ap.parse_args()
    ps = args.p or np.round(np.arange(0.04, 0.401, 0.04), 2).tolist()
    tasks = [
        {
            "n": args.n,
            "p": p,
            "seed": args.seed * 1_000_003 + 1000 * i + j,
            "gate": args.gate,
            "inputs": args.inputs,
            "records": args.records,
            "s_min": args.s_min,
            "s_max": args.s_max,
            "parity": args.parity,
        }
        for i, p in enumerate(ps)
        for j in range(args.circuits)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.gate}_{args.inputs}_N{args.n}.json"
    done: list[dict] = []
    if path.exists():
        done = json.loads(path.read_text())["runs"]
    have = {(r["p"], r["seed"]) for r in done}
    tasks = [t for t in tasks if (t["p"], t["seed"]) not in have]
    config = {k: v for k, v in vars(args).items() if k != "out"}
    config["lambda_units_d2"] = LAMBDA_UNITS
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(one_circuit, tasks):
            done.append(res)
            print(
                f"p={res['p']:.2f} seed={res['seed']} {res['seconds']:.0f}s", flush=True
            )
            path.write_text(json.dumps({"config": config, "runs": done}))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
