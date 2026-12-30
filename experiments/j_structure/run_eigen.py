"""Eigenvectors of ``J`` in Haar circuits and in the symmetric Haar cluster circuit.

Two parts, each result appended as one JSON line per circuit to
``<out>/<part>_N<N>.jsonl`` (a circuit already present is skipped, so the run
resumes after a cut):

- ``brickwork``: periodic brickwork of :mod:`born_spectrum` (Haar or Clifford
  gates), ``T = 4N``, no final readout. Per circuit: the spectrum of ``J_S``,
  the anatomy (:func:`eigen_anatomy`) of the ``K`` leading eigenvectors, and
  the commutator matrix of the ``K_c`` leading ones.
- ``cluster``: symmetric cluster circuit with Haar gates
  (:func:`draw_symmetric_haar`), open chain, at points ``(p_u, p_s)`` and
  depths ``T``. Per circuit: ``Tr J``, ``Tr J^2``, the weight of ``J`` on
  charged strings, the diagonal entries of ``J`` on the charges and on the
  strings of the edge pairs, and the anatomy and commutators of the leading
  eigenvectors.

    uv run python experiments/j_structure/run_eigen.py brickwork --n 6 \
        --circuits 12 --records 8192 --out runs_eigen
    uv run python experiments/j_structure/run_eigen.py cluster --n 6 \
        --circuits 16 --records 4096 --out runs_eigen
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from QELM.evaluation.born_spectrum import draw_circuit, frame_moments, sample_effects
from QELM.evaluation.fisher_anatomy import (
    draw_clifford_circuit,
    pauli_coordinates,
    unshadowed_measurements,
)
from QELM.evaluation.j_eigen import (
    commutator_matrix,
    draw_symmetric_haar,
    eigen_anatomy,
    symmetric_effects,
    top_eigenvectors,
)
from QELM.evaluation.j_structure import charged_strings, cluster_charges

P_BRICK = (0.17, 0.08, 0.30, 0.12, 0.22, 0.04, 0.40)
POINTS = (
    (0.2, 0.0, 2),  # SPT
    (0.2, 0.6, 2),  # trivial
    (0.5, 0.2, 2),  # volume law
    (0.1, 0.0, 2),
    (0.1, 0.2, 2),
    (0.1, 0.3, 2),
    (0.1, 0.4, 2),
    (0.1, 0.5, 2),
    (0.2, 0.0, 8),  # long times
    (0.2, 0.0, 32),
)
"""``(p_u, p_s, T / N)`` of the cluster part."""

K_ANATOMY = 512
K_COMM = 24


def _r(x: Any, digits: int = 5) -> Any:
    return np.round(np.asarray(x, dtype=float), digits).tolist()


def _coords(effects: np.ndarray, chunk: int = 256) -> np.ndarray:
    out = []
    for i in range(0, effects.shape[0], chunk):
        out.append(pauli_coordinates(effects[i : i + chunk])[:, 1:].astype(np.float32))
    return np.concatenate(out)


def _eigen_block(c: np.ndarray, n: int) -> dict[str, Any]:
    s = c.shape[0]
    tr, tr2 = frame_moments(c.astype(np.float64) @ c.T.astype(np.float64))
    k = min(K_ANATOMY, s)
    mu, u = top_eigenvectors(c.astype(np.float64), k)
    a = eigen_anatomy(u, n)
    kappa = commutator_matrix(u[:K_COMM], n)
    return {
        "tr_j": tr,
        "tr_j2": tr2,
        "mu": _r(mu, 7),
        "mean_weight": _r(a.mean_weight, 4),
        "ipr": _r(a.ipr_strings, 3),
        "local": _r(a.local, 4),
        "xz": _r(a.xz, 4),
        "weight_top": _r(a.weight[:K_COMM], 4),
        "sites_top": _r(a.sites[:K_COMM], 4),
        "kappa": _r(kappa[np.triu_indices(kappa.shape[0], 1)], 4),
    }


def brick_one(args: tuple[str, int, float, int, int, int]) -> dict[str, Any]:
    gates, n, p, idx, records, seed = args
    rng = np.random.default_rng([seed, n, int(round(1000 * p)), idx])
    draw = draw_circuit if gates == "haar" else draw_clifford_circuit
    circuit = draw(n, p, 4 * n, rng)
    e = sample_effects(circuit, records, rng, batch=128)
    c = _coords(e)
    del e
    out = {"gates": gates, "n": n, "p": p, "idx": idx, "records": records}
    out["unshadowed"] = int(unshadowed_measurements(circuit.mask))
    out.update(_eigen_block(c, n))
    return out


def cluster_one(args: tuple[int, float, float, int, int, int, int]) -> dict[str, Any]:
    n, pu, ps, mult, idx, records, seed = args
    rng = np.random.default_rng([seed, n, int(1000 * pu), int(1000 * ps), mult, idx])
    circuit = draw_symmetric_haar(n, mult * n, pu, ps, rng)
    e = symmetric_effects(circuit, records, rng)
    c = _coords(e)
    del e
    ch = cluster_charges(n)
    odd = charged_strings(n, ch["even"]) | charged_strings(n, ch["odd"])
    col2 = (c.astype(np.float64) ** 2).mean(axis=0)  # diagonal of J_S

    # Diagonal entries of J on the charges P_even, P_odd, P_even P_odd.
    def index(bits: np.ndarray) -> int:
        digits = [(1 if bits[q] else 0) for q in range(n)]  # X strings only
        return int(sum(d * 4 ** (n - 1 - q) for q, d in enumerate(digits))) - 1

    charges = {k: float(col2[index(v)]) for k, v in ch.items()}
    # Strings supported on the two leftmost / rightmost sites.
    dig = (np.arange(1, 4**n)[:, None] // 4 ** np.arange(n - 1, -1, -1)) % 4
    left = ~(dig[:, 2:] != 0).any(axis=1)
    right = ~(dig[:, :-2] != 0).any(axis=1)
    out = {
        "n": n,
        "pu": pu,
        "ps": ps,
        "T": mult * n,
        "idx": idx,
        "records": records,
        "charged_diag": float(col2[odd].sum()),
        "charges": charges,
        "edge_left_diag": float(col2[left].sum()),
        "edge_right_diag": float(col2[right].sum()),
    }
    out.update(_eigen_block(c, n))
    return out


def _done(path: Path) -> set[tuple[Any, ...]]:
    seen: set[tuple[Any, ...]] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen.add(tuple(r.get(k) for k in ("gates", "pu", "ps", "T", "p", "idx")))
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("brickwork", "cluster"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--circuits", type=int, required=True)
    ap.add_argument("--records", type=int, required=True)
    ap.add_argument("--gates", default="haar", choices=("haar", "clifford"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-mult", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.part}_N{a.n}.jsonl"
    seen = _done(path)
    jobs: list[Any] = []
    if a.part == "brickwork":
        for p in P_BRICK:
            for i in range(a.circuits):
                if (a.gates, None, None, None, p, i) not in seen:
                    jobs.append((a.gates, a.n, p, i, a.records, a.seed))
        fn: Any = brick_one
    else:
        for pu, ps, mult in POINTS:
            if mult > a.max_mult:
                continue
            for i in range(a.circuits):
                if (None, pu, ps, mult * a.n, None, i) not in seen:
                    jobs.append((a.n, pu, ps, mult, i, a.records, a.seed))
        fn = cluster_one
    with ProcessPoolExecutor(a.workers) as pool, path.open("a") as fh:
        for res in pool.map(fn, jobs):
            fh.write(json.dumps(res) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
