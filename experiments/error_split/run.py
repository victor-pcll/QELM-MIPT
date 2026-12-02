"""Samples of E_circuit and E_stat(K, lambda) against p, Haar and Clifford.

For each ``p`` and gate set, draws circuits (periodic brickwork, ``T = 4N``,
no final readout, fixed gates and measured sites), estimates the Fisher frame
``J`` on ``S`` Born records, and for random target directions computes

    E_circuit = 1 - R^2(inf),   E_stat(lambda) = R^2(inf) - R^2(K, lambda)

on a grid of ``lambda`` (``lambda = 1 / (K sigma^2)``). See
``QELM.evaluation.error_split``. The same circuit index uses the same
measured sites for Haar and Clifford (the mask is drawn from its own stream).

    uv run python experiments/error_split/run.py --n 4 --circuits 100

Writes ``<out>/split_N<N>.npz`` (one file per ``N``, both gate sets).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.evaluation.error_split import (
    GATES,
    draw_targets,
    error_split,
    frame_matrix,
    spectrum,
)
from QELM.models.circuits.stabilizer import periodic_bonds

P_GRID = (0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
LAMBDAS = tuple(float(x) for x in np.logspace(-5, 1, 25))
KINDS = ("isotropic", "local")


def one_circuit(args: tuple[int, float, str, int, int, int, int]) -> dict[str, Any]:
    """Split of every target of one circuit."""
    n, p, gate, records, targets, seed, index = args
    key = [seed, n, round(p * 10_000), index]
    mask = np.random.default_rng(key + [0]).random((4 * n, n)) < p
    rng_gate = np.random.default_rng(key + [1 + list(GATES).index(gate)])
    gates = tuple(
        tuple(GATES[gate](rng_gate) for _ in periodic_bonds(n, t)) for t in range(4 * n)
    )
    circuit = HaarCircuit(n=n, gates=gates, mask=mask)
    j, j_half = frame_matrix(circuit, records, rng_gate, batch=128)
    spec, spec_half = spectrum(j), spectrum(j_half)
    rng_t = np.random.default_rng(key + [9])  # same targets for both gate sets
    out: dict[str, Any] = {
        "rank": spec.rank,
        "rank_half": spec_half.rank,
        "tr_j": float(np.trace(j)),
        "mu": spec.values,
        "measured": int(mask.sum()),
    }
    for kind in KINDS:
        t = draw_targets(n, targets, kind, rng_t)
        ec, es = error_split(spec, t, LAMBDAS)
        _, es_half = error_split(spec_half, t, LAMBDAS)
        out[f"{kind}_circuit"] = ec
        out[f"{kind}_stat"] = es
        out[f"{kind}_stat_half"] = es_half
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--circuits", type=int, default=100)
    parser.add_argument("--records", type=int, default=16384)
    parser.add_argument("--targets", type=int, default=40)
    parser.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    parser.add_argument("--gates", nargs="*", default=list(GATES))
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs/error_split"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for gate in args.gates:
            for ip, p in enumerate(args.p):
                jobs = [
                    (args.n, p, gate, args.records, args.targets, args.seed, i)
                    for i in range(args.circuits)
                ]
                res = list(pool.map(one_circuit, jobs))
                pre = f"{gate}_{ip}"
                for name in ("rank", "rank_half", "tr_j", "measured"):
                    arrays[f"{pre}_{name}"] = np.array([r[name] for r in res])
                for kind in KINDS:
                    for term in ("circuit", "stat", "stat_half"):
                        arrays[f"{pre}_{kind}_{term}"] = np.stack(
                            [r[f"{kind}_{term}"] for r in res], axis=-1
                        ).astype(np.float32)
                mu = np.zeros((len(res), max(1, max(r["rank"] for r in res))))
                for i, r in enumerate(res):
                    mu[i, : r["rank"]] = r["mu"]
                arrays[f"{pre}_mu"] = mu
                print(f"N={args.n} {gate} p={p:.2f} done", flush=True)
    meta = {
        "n": args.n,
        "depth": 4 * args.n,
        "records": args.records,
        "circuits": args.circuits,
        "targets": args.targets,
        "p": list(args.p),
        "gates": list(args.gates),
        "lambdas": list(LAMBDAS),
        "kinds": list(KINDS),
        "seed": args.seed,
    }
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(args.out / f"split_N{args.n}.npz", **arrays)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
