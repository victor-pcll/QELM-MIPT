"""Monte Carlo of the pure-versus-mixed recognition task (state phases).

For each ``p``, draws circuits (fixed gates and measured sites, periodic Haar
brickwork, ``T = 4N``, no final readout, as in #407 and #418). For each circuit:

1. ``S`` calibration records of the maximally mixed input give unbiased
   ``Tr J`` and ``Tr J^2`` (:func:`born_spectrum.frame_moments`);
2. ``M`` Haar-random pure inputs and ``M`` maximally mixed inputs each receive
   ``K_max`` Born shots; the shot Gram ``2^N Tr[e_i e_j] - 1`` of each input
   gives the pair statistic ``S_K`` of its first ``K`` shots, for every ``K``
   of ``SHOTS`` (:func:`purity_test.pair_statistic`).

    uv run python experiments/purity_recognition/run.py --n 6 --circuits 32 --inputs 32

Each ``p`` is written to ``<out>/haar_N<N>.json`` (a ``p`` already present is
skipped).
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
    frame_moments,
    gram,
    sample_effects,
)
from QELM.evaluation.purity_test import pair_statistic  # noqa: E402
from QELM.evaluation.synthetic_tasks import (  # noqa: E402
    haar_state,
    sample_effects_for_state,
)

P_GRID = (0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.30, 0.40)
SHOTS = (2, 4, 8, 16, 32, 64, 128)


def one_circuit(
    args: tuple[int, float, int, int, int, int, int, int],
) -> dict[str, Any]:
    """Frame moments and the pair statistics of both classes for one circuit."""
    n, p, depth, records, inputs, k_max, seed, index = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    circuit = draw_circuit(n, p, depth, rng)
    dtype = np.complex64 if n >= 8 else np.complex128
    batch = 16 if n >= 8 else 64
    tr_j, tr_j2 = frame_moments(
        gram(sample_effects(circuit, records, rng, batch, dtype))
    )
    shots = [k for k in SHOTS if k <= k_max]
    s_pure = np.empty((inputs, len(shots)))
    s_mixed = np.empty_like(s_pure)
    for i in range(inputs):
        e = sample_effects_for_state(
            circuit, haar_state(n, rng), k_max, rng, batch, dtype
        )
        s_pure[i] = pair_statistic(gram(e), shots)
        e = sample_effects(circuit, k_max, rng, batch, dtype)
        s_mixed[i] = pair_statistic(gram(e), shots)
    return {
        "index": index,
        "measured": int(circuit.mask.sum()),
        "tr_j": tr_j,
        "tr_j2": tr_j2,
        "s_pure": s_pure.tolist(),
        "s_mixed": s_mixed.tolist(),
    }


def main() -> None:
    """Run the requested ``p`` values and append them to the output file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    parser.add_argument("--circuits", type=int, default=16)
    parser.add_argument("--inputs", type=int, default=16, help="inputs per class")
    parser.add_argument("--records", type=int, default=256, help="calibration records")
    parser.add_argument("--k-max", type=int, default=max(SHOTS))
    parser.add_argument("--depth-factor", type=int, default=4, help="T = factor * N")
    parser.add_argument("--seed", type=int, default=424)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=Path("outputs/purity_recognition"))
    a = parser.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"haar_N{a.n}.json"
    data: dict[str, Any] = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "n": a.n,
            "depth": a.depth_factor * a.n,
            "records": a.records,
            "seed": a.seed,
            "k_max": a.k_max,
            "runs": {},
        }
    )
    data["shots"] = [k for k in SHOTS if k <= a.k_max]
    for p in a.p:
        key = f"{p:.4f}"
        if key in data["runs"]:
            print(f"N={a.n} p={key}: already done", flush=True)
            continue
        jobs = [
            (a.n, p, a.depth_factor * a.n, a.records, a.inputs, a.k_max, a.seed, c)
            for c in range(a.circuits)
        ]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            data["runs"][key] = list(pool.map(one_circuit, jobs))
        path.write_text(json.dumps(data))
        print(f"N={a.n} p={key}: {a.circuits} circuits", flush=True)


if __name__ == "__main__":
    main()
