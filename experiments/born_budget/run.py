"""Spectrum of the Born-weighted Fisher frame J of Haar circuits (issue #407).

For each ``p``, draws circuits (fixed gates and measured sites, periodic
brickwork, ``T = 4N`` half-layers, no final readout), samples ``S`` Born
records of each and stores the spectrum of the estimated frame ``J_S`` (and of
the frame of the first half of the records, to check the convergence in
``S``). ``d_eff(lambda)`` for any ``lambda`` is computed later from these
spectra by ``analyse.py``.

    uv run python experiments/born_budget/run.py --n 6 --circuits 32 --records 1024

Each ``p`` is appended to ``runs/haar_N<N>.json``. A ``p`` that already has
``--circuits`` circuits is skipped; one with fewer is completed with the next
circuit indices (same seeds as a single run with more circuits).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from QELM.evaluation.born_spectrum import (
    draw_circuit,
    frame_moments,
    gram,
    gram_spectrum,
    sample_effects,
)

P_GRID = (0.04, 0.08, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40)


def one_circuit(args: tuple[int, float, int, int, int, int]) -> dict[str, Any]:
    """Spectra (all ``S`` records and first half) of one circuit."""
    n, p, depth, records, seed, index = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    circuit = draw_circuit(n, p, depth, rng)
    dtype = np.complex64 if n >= 8 else np.complex128
    e = sample_effects(circuit, records, rng, batch=16, dtype=dtype)
    if n < 8:  # larger effects stay in single precision; gram() is blockwise double
        e = e.astype(np.complex128)
    g = gram(e)
    del e
    mu = gram_spectrum(g)
    mu_half = gram_spectrum(g[: records // 2, : records // 2])
    weight = np.diag(g).copy()
    tr_j, tr_j2 = frame_moments(g)
    return {
        "mu": mu.tolist(),
        "mu_half": mu_half.tolist(),
        "weight": weight.tolist(),
        "tr_j": tr_j,
        "tr_j2": tr_j2,
        "measured": int(circuit.mask.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--circuits", type=int, default=32)
    parser.add_argument("--records", type=int, default=1024)
    parser.add_argument("--depth-factor", type=int, default=4)
    parser.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    parser.add_argument("--seed", type=int, default=402)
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
        seed=args.seed,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for p in args.p:
            key = f"{p:.4f}"
            done = len(data["runs"].get(key, []))
            if done >= args.circuits:
                continue
            jobs = [
                (args.n, p, args.depth_factor * args.n, args.records, args.seed, i)
                for i in range(done, args.circuits)
            ]
            data["runs"][key] = data["runs"].get(key, []) + list(
                pool.map(one_circuit, jobs)
            )
            path.write_text(json.dumps(data))
            print(f"N={args.n} p={p:.3f} done", flush=True)


if __name__ == "__main__":
    main()
