"""Anatomy of the Fisher frame J against p, Haar and Clifford (issue #413).

For each ``p``, draws circuits (periodic brickwork, ``T = 4N`` half-layers,
no final readout, gates and measured sites fixed), samples ``S`` Born records
of each, and stores everything :func:`frame_statistics` gives: the spectrum
of ``J_S`` (all records and first half), the unbiased ``Tr J``, ``Tr J^2``,
diagonal mass, the traces and Frobenius norms of the Pauli-weight blocks,
the traces per pair support, the weight content of the eigenvectors, the
distribution of ``Delta`` over records and, for ``N <= 6``, the exact span
dimension ``D`` (``rank J = D - 1``). For ``N <= 6`` the circuit average
``E[J]`` is accumulated as a dense matrix (its spectrum, diagonal and
off-diagonal weight are stored per ``p``).

The Haar circuits use the seeds of ``experiments/born_budget`` (seed 402, same
draw order): the first ``S'`` records of a circuit here are the records of the
``S'``-record run there.

    uv run python experiments/fisher_anatomy/run.py --n 6 --circuits 32 \
        --records 16384

Each ``p`` is written to ``runs/<gates>_N<N>.json`` as soon as it is done; a
``p`` already present is skipped.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from QELM.evaluation.born_spectrum import draw_circuit, sample_effects
from QELM.evaluation.fisher_anatomy import (
    Labels,
    draw_clifford_circuit,
    frame_statistics,
    pauli_coordinates,
    span_dimension,
    summary_scalars,
)

P_GRID = (
    0.16, 0.17, 0.18, 0.12, 0.14, 0.20, 0.22, 0.08,
    0.25, 0.30, 0.04, 0.35, 0.40, 0.50,
)  # fmt: skip
"""Most informative values first, so that a cut run still has p_c."""

DELTA_BINS = 48
CHUNK = 256


def _round(x: np.ndarray | list[float], digits: int = 6) -> list[float]:
    return [float(f"{v:.{digits}g}") for v in np.asarray(x, dtype=float).ravel()]


def one_circuit(args: tuple[str, int, float, int, int, int, int]) -> dict[str, Any]:
    """All the statistics of one circuit (and its dense ``J_S`` if ``N <= 6``)."""
    gates, n, p, depth, records, seed, index = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    if gates == "haar":
        circuit = draw_circuit(n, p, depth, rng)
    else:
        circuit = draw_clifford_circuit(n, p, depth, rng)
    dtype = np.complex64 if n >= 8 else np.complex128
    c = np.empty((records, 4**n - 1))
    for start in range(0, records, CHUNK):
        b = min(CHUNK, records - start)
        e = sample_effects(circuit, b, rng, batch=16, dtype=dtype)
        c[start : start + b] = pauli_coordinates(e)[:, 1:]
        del e
    dense = n <= 6
    st = frame_statistics(c, Labels.of(n), dense=dense)
    sc = summary_scalars(st, n)
    w = np.asarray(st["weight_rec"])
    delta = n - np.log2(1.0 + w)
    hist, _ = np.histogram(delta, bins=DELTA_BINS, range=(0.0, float(n)))
    out: dict[str, Any] = {
        "measured": int(circuit.mask.sum()),
        **sc,
        "mu": _round(st["mu"][: min(records, 4**n - 1)]),
        "mu_half": _round(st["mu_half"][: min(records // 2, 4**n - 1)]),
        "block_trace": _round(st["block_trace"], 10),
        "block_frob": [_round(row, 10) for row in st["block_frob"]],
        "pair_trace": _round(st["pair_trace"], 10),
        "eig_mean_weight": _round(st["eig_mean_weight"][: min(records, 4**n - 1)], 4),
        "eig_weight_content": [_round(r, 4) for r in st["eig_weight_content"]],
        "delta_hist": hist.tolist(),
        "w_quantiles": _round(np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])),
        "diag_j": (c**2).mean(axis=0).astype(np.float32),
    }
    if dense:
        out["span_dim"] = span_dimension(circuit)
        out["j_s"] = ((c.T @ c) / records).astype(np.float32)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--gates", choices=("haar", "clifford"), default="haar")
    parser.add_argument("--circuits", type=int, default=32)
    parser.add_argument("--records", type=int, default=4096)
    parser.add_argument("--depth-factor", type=int, default=4)
    parser.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    parser.add_argument("--seed", type=int, default=402)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "runs")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.gates}_N{args.n}.json"
    data = json.loads(path.read_text()) if path.exists() else {"runs": {}}
    seed = args.seed if args.gates == "haar" else args.seed + 1000
    data.update(
        n=args.n,
        gates=args.gates,
        depth=args.depth_factor * args.n,
        records=args.records,
        seed=seed,
        annealed=data.get("annealed", {}),
        diag_mean=data.get("diag_mean", {}),
    )
    n = args.n
    with ProcessPoolExecutor(args.workers) as pool:
        for p in args.p:
            key = f"{p:.4f}"
            if key in data["runs"]:
                continue
            jobs = [
                (args.gates, n, p, args.depth_factor * n, args.records, seed, i)
                for i in range(args.circuits)
            ]
            runs = []
            diag_sum = np.zeros(4**n - 1)
            j_sum = np.zeros((4**n - 1, 4**n - 1)) if n <= 6 else None
            for res in pool.map(one_circuit, jobs):
                diag_sum += res.pop("diag_j")
                if j_sum is not None:
                    j_sum += res.pop("j_s")
                runs.append(res)
            diag_mean = diag_sum / len(runs)
            data["diag_mean"][key] = _round(diag_mean, 6)
            if j_sum is not None:
                j_mean = j_sum / len(runs)
                off = j_mean - np.diag(np.diag(j_mean))
                data["annealed"][key] = {
                    "mu": _round(np.linalg.eigvalsh(j_mean)[::-1]),
                    "off_frob2": float(np.sum(off**2)),
                    "diag_frob2": float(np.sum(np.diag(j_mean) ** 2)),
                }
            data["runs"][key] = runs
            path.write_text(json.dumps(data))
            print(f"{args.gates} N={n} p={p:.3f} done", flush=True)


if __name__ == "__main__":
    main()
