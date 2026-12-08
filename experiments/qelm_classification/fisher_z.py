"""Per-shot Fisher information of the ``Z``-string labels of the basis task (#426).

For a basis-state input with a uniformly random ``b`` and the label ``z_a(b)``
(the eigenvalue of a ``Z`` string ``Z_a``), the two class means are
``(I +- Z_a) / 2^N``. One record ``m`` (Born rule of the maximally mixed
input) shifts the log-likelihood ratio of the classes by about
``c_a(m) = Tr[e_m Z_a]``, so the per-shot signal-to-noise of the ideal
linear readout of the whole record is the diagonal entry

    J_aa = E_m[c_a(m)^2]  (0 <= J_aa <= 1)

of the Fisher frame of #407/#413, and with ``K`` shots the ideal accuracy is
about ``Phi(sqrt(K J_aa))`` while ``K J_aa << 1``. This script estimates
``J_aa`` for every ``Z`` string on ``S`` records per circuit (unbiased,
:func:`QELM.evaluation.qelm_classification.z_coordinates`) and stores, per
circuit, its mean over the strings of each label kind of ``run.py --task
basis`` and over the ``Z`` strings of each weight. One JSON line per circuit
in ``<out>/fisher_z_N<N>.jsonl``; finished circuits are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from QELM.evaluation.born_spectrum import draw_circuit  # noqa: E402
from QELM.evaluation.qelm_classification import (  # noqa: E402
    z_coordinates,
    z_string_mask,
)


def kinds(n: int) -> dict[str, list[int]]:
    """Column indices of the ``Z`` strings of each label kind."""
    h = n // 2
    return {
        "local": [z_string_mask(n, [q]) for q in range(n)],
        "pair": [z_string_mask(n, [q, q + h]) for q in range(h)],
        "half": [z_string_mask(n, [q + j for j in range(h)]) for q in range(n)],
        "parity": [2**n - 1],
    }


def run_job(a: dict) -> dict:
    n, p, c = a["n"], a["p"], a["circuit"]
    rng = np.random.default_rng(
        zlib.crc32(f"fisher_z|{n}|{p:.4f}|{c}|{a['seed']}".encode())
    )
    circuit = draw_circuit(n, p, a["depth_factor"] * n, rng)
    z = z_coordinates(circuit, a["records"], rng)
    j = (z**2).mean(axis=0)
    weight = np.array([bin(x).count("1") for x in range(2**n)])
    return {
        "n": n,
        "p": p,
        "circuit": c,
        "records": a["records"],
        "depth": a["depth_factor"] * n,
        "kinds": {k: float(j[idx].mean()) for k, idx in kinds(n).items()},
        "by_weight": [float(j[weight == w].mean()) for w in range(1, n + 1)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--p", type=float, nargs="+", required=True)
    ap.add_argument("--circuits", type=int, default=16)
    ap.add_argument("--records", type=int, default=512)
    ap.add_argument("--depth-factor", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="outputs/qelm_classification")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in a.n:
        path = out / f"fisher_z_N{n}.jsonl"
        done = set()
        if path.exists():
            done = {
                (r["circuit"], f"{r['p']:.4f}")
                for r in map(json.loads, path.read_text().splitlines())
            }
        jobs += [
            {
                "n": n,
                "p": p,
                "circuit": c,
                "records": a.records,
                "depth_factor": a.depth_factor,
                "seed": a.seed,
            }
            for c in range(a.circuits)
            for p in a.p
            if (c, f"{p:.4f}") not in done
        ]
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            with open(out / f"fisher_z_N{r['n']}.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(
                f"[{i + 1}/{len(jobs)}] N={r['n']} p={r['p']:.2f} "
                f"parity={r['kinds']['parity']:.2e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
