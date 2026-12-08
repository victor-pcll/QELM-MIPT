"""Monte Carlo of isotropic tomography with Pauli probes ``(I ± P_a) / 2^N`` (#435).

Same pipeline as ``experiments/synthetic_tasks/run.py`` (#418), with the Haar
pure inputs replaced by the probe ensemble of
:mod:`QELM.evaluation.pauli_probes`. For each ``p``, draws circuits (periodic
Haar brickwork, ``T = 4N``, no final readout). For each circuit:

1. ``S`` calibration records of the maximally mixed input give ``J_S``
   (spectrum stored, also for the first ``S / 2`` records);
2. ``M`` probes ``(a, s)`` (uniform non-identity Pauli string, uniform sign)
   receive ``K_max`` Born shots each, drawn exactly by rejection from the
   maximally mixed input;
3. the ridge ``g_hat = (J_S + lambda)^-1 phi / K`` is applied with the first
   ``K`` shots for each ``K`` of ``SHOTS`` and each ``lambda`` of the grid;
   the per-probe ``s = 2 g_hat . g - |g_hat|^2`` is averaged over probes
   (``R^2 = E[s]`` for flat Gaussian targets, since ``|g|^2 = 1``).

    uv run python experiments/pauli_probes/run.py --n 6 --circuits 24 --probes 32

Each ``p`` is appended to ``outputs/pauli_probes/runs/pauli_N<N>.json``; a
``p`` with fewer circuits than ``--circuits`` is completed with the next
circuit indices.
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
from QELM.evaluation.pauli_probes import (  # noqa: E402
    draw_probe,
    probe_scores,
    sample_effects_for_probe,
)
from QELM.evaluation.synthetic_tasks import (  # noqa: E402
    calibrate,
    cross_gram,
    decoder_terms,
)

P_GRID = (0.06, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.30)
SHOTS = (1, 4, 16, 64, 256)


def lambda_grid(n: int, shots: tuple[int, ...]) -> np.ndarray:
    """Matched ``(4^N - 1)/K`` and Haar-matched ``(2^N + 1)/K`` values."""
    k = np.asarray(shots, dtype=float)
    lam = np.concatenate([(4.0**n - 1) / k, (2.0**n + 1) / k])
    return np.unique(np.round(lam, 12))


def one_circuit(
    args: tuple[int, float, int, int, int, int, int, tuple[int, ...]],
) -> dict[str, Any]:
    """Calibration spectrum and probe-averaged decoder terms of one circuit."""
    n, p, depth, records, probes, seed, index, shots = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    circuit = draw_circuit(n, p, depth, rng)
    dtype = np.complex64 if n >= 8 else np.complex128
    batch = 16 if n >= 8 else 64
    cal_e = sample_effects(circuit, records, rng, batch=batch, dtype=dtype)
    g = gram(cal_e)
    cal = calibrate(g)
    lam = lambda_grid(n, shots)
    k_max = max(shots)
    s_sum = np.zeros((len(shots), len(lam)))
    s_sq = np.zeros_like(s_sum)
    for _ in range(probes):
        labels, sign = draw_probe(n, rng)
        shot_e = sample_effects_for_probe(
            circuit, labels, sign, k_max, rng, batch=4 * batch, dtype=dtype
        )
        gg, hh = decoder_terms(
            cal,
            cross_gram(cal_e, shot_e),
            gram(shot_e),
            probe_scores(cal_e, labels, sign),
            probe_scores(shot_e, labels, sign),
            shots,
            lam,
        )
        s = 2 * gg - hh
        s_sum += s
        s_sq += s**2
    return {
        "mu": np.sort(cal.mu)[::-1].tolist(),
        "mu_half": gram_spectrum(g[: records // 2, : records // 2]).tolist(),
        "s_mean": (s_sum / probes).tolist(),
        "s_sq": (s_sq / probes).tolist(),
        "measured": int(circuit.mask.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--circuits", type=int, default=32)
    parser.add_argument("--probes", type=int, default=64)
    parser.add_argument("--records", type=int, default=1024)
    parser.add_argument("--depth-factor", type=int, default=4)
    parser.add_argument("--shots", type=int, nargs="*", default=list(SHOTS))
    parser.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    parser.add_argument("--seed", type=int, default=435)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs/pauli_probes/runs"))
    args = parser.parse_args()
    shots = tuple(sorted(args.shots))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"pauli_N{args.n}.json"
    data = json.loads(path.read_text()) if path.exists() else {"runs": {}}
    if data.get("shots", list(shots)) != list(shots):
        raise ValueError(f"{path} was run with shots {data['shots']}.")
    data.update(
        n=args.n,
        depth=args.depth_factor * args.n,
        records=args.records,
        probes=args.probes,
        seed=args.seed,
        shots=list(shots),
        lambdas=lambda_grid(args.n, shots).tolist(),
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
                    args.probes,
                    args.seed,
                    i,
                    shots,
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
