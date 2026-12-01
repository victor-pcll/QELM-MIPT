#!/usr/bin/env python3
"""k*: fewest record bits whose parity reads one input qubit (Clifford).

Circuit of #386 (periodic brickwork of #337, ``T = 2N`` steps, ``Z``
measurement with probability ``p`` after every step, final ``Z`` readout).
For an input Pauli ``P_i`` on site ``i`` (``X``, ``Z`` or ``Y``), the exact
minimal parity weight ``w(P_i) = min{|S| : the parity of the bits S reads
P_i}`` (:func:`QELM.evaluation.readout_locality.min_parity_weights`, ``N <=
12``), or "not readable" when ``P_i`` is not in the effect group. Gates and
mask numbers are drawn once per circuit and shared by every ``p`` (nested
masks ``u < p``), with the seeds of ``readout_locality/run.py``.

With ``--no-final`` the record holds only the mid-circuit bits (no final
readout), file ``runs/kstar_N<N>[_T<T>]_nofinal.json``.

Writes ``runs/kstar_N<N>.json``: ``w[c][j][s][i]`` for circuit ``c``,
``p_j``, Pauli ``s`` (0 X, 1 Z, 2 Y) and site ``i``; ``-1`` = not readable.

    uv run python experiments/weight_spectrum/kstar.py --n 8 --circuits 400
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from QELM.evaluation import readout_locality as rl  # noqa: E402
from QELM.evaluation.clifford_ridge import draw_circuit, with_mask  # noqa: E402

HERE = Path(__file__).resolve().parent
P_GRID = [0.0, 0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5,
          0.7, 0.9]  # fmt: skip
CODES = (1, 2, 3)  # X, Z, Y in the (4,) * N grid of min_parity_weights


def single_site(w: np.ndarray, n: int) -> np.ndarray:
    """``(3, N)`` weights of ``X_i, Z_i, Y_i``; ``-1`` where not readable."""
    out = np.full((len(CODES), n), -1, dtype=np.int64)
    for s, code in enumerate(CODES):
        for i in range(n):
            idx = [0] * n
            idx[i] = code
            v = int(w[tuple(idx)])
            if v < rl.INF:
                out[s, i] = v
    return out


def one_circuit(args: tuple[int, int, list[float], int, int, bool]) -> list:
    n, depth, ps, seed, index, final = args
    rng = np.random.default_rng((seed, n, index, 378))
    gates = draw_circuit(n, depth, rng)
    u = rng.random((depth, n))
    return [
        single_site(rl.min_parity_weights(with_mask(gates, u, p), final), n).tolist()
        for p in ps
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--depth", type=int, default=0, help="T (default 2N)")
    ap.add_argument("--circuits", type=int, default=200)
    ap.add_argument("--p", type=float, nargs="+", default=P_GRID)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=HERE / "runs")
    ap.add_argument(
        "--no-final",
        action="store_true",
        help="mid-circuit bits only (no final Z readout in the record)",
    )
    args = ap.parse_args(argv)
    n, depth = args.n, args.depth or 2 * args.n
    t0 = time.time()
    final = not args.no_final
    jobs = [(n, depth, list(args.p), args.seed, c, final) for c in range(args.circuits)]
    with ProcessPoolExecutor(args.workers) as pool:
        w = list(pool.map(one_circuit, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    tag = ("" if depth == 2 * n else f"_T{depth}") + ("" if final else "_nofinal")
    (args.out / f"kstar_N{n}{tag}.json").write_text(
        json.dumps(
            {
                "n": n,
                "depth": depth,
                "circuits": args.circuits,
                "p": list(args.p),
                "seed": args.seed,
                "final_readout": final,
                "circuit": "periodic Clifford brickwork of #337, Z measurement "
                "with probability p after every step (nested masks u < p), "
                "final Z readout unless final_readout is false; w = fewest "
                "record bits whose parity reads X_i, Z_i, Y_i (-1: not readable)",
                "w": w,
            }
        )
    )
    print(f"N={n} T={depth}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
