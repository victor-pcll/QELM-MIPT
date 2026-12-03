"""Monte Carlo of synthetic flat tasks decoded by a fixed-lambda ridge (issue #418).

For each ``p``, draws circuits (fixed gates and measured sites, periodic
brickwork, ``T = 4N``, no final readout). For each circuit:

1. ``S`` calibration records of the maximally mixed input give the frame
   ``J_S`` (spectrum stored, also for the first ``S / 2`` records);
2. ``M`` Haar-random pure input states receive ``K_max`` Born shots each;
3. the ridge decoder ``g_hat = (J_S + lambda)^-1 phi / K`` is applied with the
   first ``K`` shots, for every ``K`` of ``SHOTS`` and every ``lambda`` of the
   grid, and the per-state ``s = 2 g_hat . g - |g_hat|^2`` is averaged over
   the states (``R^2 = E[s] / (2^N - 1)`` for flat Gaussian targets).

    uv run python experiments/synthetic_tasks/run.py --n 6 --circuits 96 --states 32

Each ``p`` is appended to ``runs/haar_N<N>.json``; a ``p`` with fewer circuits
than ``--circuits`` is completed with the next circuit indices.
"""

from __future__ import annotations

import argparse
import json
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per worker process

from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from QELM.evaluation.born_spectrum import (  # noqa: E402
    draw_circuit,
    gram,
    gram_spectrum,
    sample_effects,
)
from QELM.evaluation.synthetic_tasks import (  # noqa: E402
    calibrate,
    cross_gram,
    decoder_terms,
    haar_state,
    sample_effects_for_state,
    state_scores,
)

P_GRID = (0.06, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.30)
SHOTS = (1, 2, 4, 8, 16, 32, 64)


def lambda_grid(n: int) -> np.ndarray:
    """A log grid and the two prior values ``1/K`` and ``(2^N + 1)/K``."""
    k = np.asarray(SHOTS, dtype=float)
    lam = np.concatenate([np.logspace(-2, 3.5, 23), 1 / k, (2.0**n + 1) / k])
    return np.unique(np.round(lam, 12))


def one_circuit(args: tuple[int, float, int, int, int, int, int]) -> dict[str, Any]:
    """Calibration spectrum and state-averaged decoder terms of one circuit."""
    n, p, depth, records, states, seed, index = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    circuit = draw_circuit(n, p, depth, rng)
    dtype = np.complex64 if n >= 8 else np.complex128
    batch = 16 if n >= 8 else 64
    cal_e = sample_effects(circuit, records, rng, batch=batch, dtype=dtype)
    g = gram(cal_e)
    cal = calibrate(g)
    lam = lambda_grid(n)
    k_max = max(SHOTS)
    s_sum = np.zeros((len(SHOTS), len(lam)))
    s_sq = np.zeros_like(s_sum)
    for _ in range(states):
        psi = haar_state(n, rng)
        shot_e = sample_effects_for_state(
            circuit, psi, k_max, rng, batch=batch, dtype=dtype
        )
        gg, hh = decoder_terms(
            cal,
            cross_gram(cal_e, shot_e),
            gram(shot_e),
            state_scores(cal_e, psi),
            state_scores(shot_e, psi),
            SHOTS,
            lam,
        )
        s = 2 * gg - hh
        s_sum += s
        s_sq += s**2
    return {
        "mu": np.sort(cal.mu)[::-1].tolist(),
        "mu_half": gram_spectrum(g[: records // 2, : records // 2]).tolist(),
        "s_mean": (s_sum / states).tolist(),
        "s_sq": (s_sq / states).tolist(),
        "measured": int(circuit.mask.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--circuits", type=int, default=32)
    parser.add_argument("--states", type=int, default=32)
    parser.add_argument("--records", type=int, default=1024)
    parser.add_argument("--depth-factor", type=int, default=4)
    parser.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    parser.add_argument("--seed", type=int, default=418)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "runs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"haar_N{args.n}.json"
    data = json.loads(path.read_text()) if path.exists() else {"runs": {}}
    data.update(
        n=args.n,
        depth=args.depth_factor * args.n,
        records=args.records,
        states=args.states,
        seed=args.seed,
        shots=list(SHOTS),
        lambdas=lambda_grid(args.n).tolist(),
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for p in args.p:
            key = f"{p:.4f}"
            done = len(data["runs"].get(key, []))
            if done >= args.circuits:
                continue
            jobs = [
                (
                    args.n,
                    p,
                    args.depth_factor * args.n,
                    args.records,
                    args.states,
                    args.seed,
                    i,
                )
                for i in range(done, args.circuits)
            ]
            data["runs"][key] = data["runs"].get(key, []) + list(
                pool.map(one_circuit, jobs)
            )
            path.write_text(json.dumps(data))
            print(f"N={args.n} p={p:.3f} done ({args.circuits} circuits)", flush=True)


if __name__ == "__main__":
    main()
