#!/usr/bin/env python3
"""Learnability of the global parity in a monitored Z2 circuit (issue #433).

For each ``N`` and seed, one fixed circuit of parity-conserving gates
(:mod:`QELM.evaluation.z2_parity`), ``T = 4N`` half-layer steps, and for
each ``p``: ``--n-traj`` Born trajectories, the exact posterior of the
parity after every step (the Bayes decoder that knows ``U``), the
half-chain entropy of the final state, and a ridge on ``vec(M)``.

Run from the repository root:

    uv run python experiments/z2_parity/run.py --N 4 6 8 10 --seeds 8 \
        --n-traj 1000 --out outputs/z2_parity

One ``N<N>_seed<seed>.json`` per circuit lands in ``--out`` (existing files
are skipped, so a run can be resumed), with ``rows``, one per ``p``:
``S_t`` (mean ``h(q_t)`` in bits for ``t = 0..T``), the
:func:`~QELM.evaluation.z2_parity.bayes_statistics` of the final posterior,
``S_half`` (mean half-chain entropy, bits), ``I3`` (mean tripartite
mutual information of quarters, bits) and ``ridge`` (test accuracy of
the ridge on ``vec(M)``, 70/30 split). ``analyse.py`` draws the figures.
"""

from __future__ import annotations

import os

# One BLAS thread per worker: the workers already fill the cores, and the
# batched SVDs of the entropies are many times slower when threads compete.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from QELM.evaluation.z2_parity import (  # noqa: E402
    bayes_statistics,
    binary_entropy,
    draw_circuit,
    initial_state,
    ridge_accuracy,
    simulate,
)

P_VALUES = (
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.28,
    0.3,
    0.32,
    0.34,
    0.36,
    0.38,
    0.4,
    0.45,
    0.5,
    0.6,
)


def run_circuit(
    N: int, seed: int, p_values: tuple[float, ...], n_traj: int, t_factor: int
) -> dict:
    """Every ``p`` of the fixed circuit of ``N`` sites drawn from ``seed``."""
    rng = np.random.default_rng([seed, N])
    T = t_factor * N
    circuit = draw_circuit(N, T, rng)
    psi0 = initial_state(N, rng)
    rows = []
    for p in p_values:
        t0 = time.time()
        tr = simulate(circuit, psi0, p, n_traj, rng)
        stats = bayes_statistics(tr.q[:, -1])
        rows.append(
            {
                "p": p,
                "n_traj": n_traj,
                "S_t": binary_entropy(tr.q).mean(axis=0).tolist(),
                **stats,
                "S_half": float(tr.S_half.mean()),
                "I3": float(tr.I3.mean()),
                "ridge": ridge_accuracy(tr.M, tr.label, seed=seed),
            }
        )
        print(
            f"N={N} seed={seed} p={p:.2f} S={stats['S']:.3f} acc={stats['acc']:.3f} "
            f"ridge={rows[-1]['ridge']:.3f} S_half={rows[-1]['S_half']:.2f} "
            f"I3={rows[-1]['I3']:.2f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    return {"N": N, "seed": seed, "T": T, "rows": rows}


def main() -> None:
    """Parse the options and run every ``(N, seed)`` in parallel."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--N", type=int, nargs="+", default=[4, 6, 8, 10])
    parser.add_argument("--seeds", type=int, default=8, help="circuits per N")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--p", type=float, nargs="+", default=list(P_VALUES))
    parser.add_argument("--n-traj", type=int, default=1000)
    parser.add_argument("--t-factor", type=int, default=4, help="T = t_factor * N")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs/z2_parity"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (N, s)
        for N in args.N
        for s in range(args.first_seed, args.first_seed + args.seeds)
        if not (args.out / f"N{N}_seed{s}.json").exists()
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(run_circuit, N, s, tuple(args.p), args.n_traj, args.t_factor): (
                N,
                s,
            )
            for N, s in jobs
        }
        for fut, (N, s) in futures.items():
            (args.out / f"N{N}_seed{s}.json").write_text(json.dumps(fut.result()))


if __name__ == "__main__":
    main()
