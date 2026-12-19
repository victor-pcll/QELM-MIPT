"""Shot / task / circuit cost of reconstructing ``Tr J`` (issue #465).

Haar (``born_spectrum`` brickwork, ``T = 4N``, no final readout): for each
circuit, ``--tasks`` Haar inputs x ``--shots`` records of each (``Born(psi)``),
and ``--mixed`` records of ``Born(I / d)`` (an independent reference for
``Tr J_C``). Stores ``W`` and ``X`` of every record.

Clifford (``clifford_ridge`` brickwork, ``T = 4N``): one Bell-pair run per
circuit gives ``Delta`` (so ``Tr J_C = 2^(N - Delta) - 1`` exactly) and
``r_0``; ``--tasks`` random stabilizer inputs give ``r_psi``. Neither depends
on the outcomes (checked by the tests), so no shot loop is needed.

    uv run python experiments/trace_cost/run.py haar --n 6 --circuits 64 --out DIR
    uv run python experiments/trace_cost/run.py clifford --n 16 --circuits 128 --out DIR

``haar-long`` (``--tasks 4 --shots 1024``): per circuit, a few tasks of
many shots, as many one-shot tasks and as many mixed records, independent,
to see the floor of the one-task design directly.

Each ``(family, N)`` goes to ``DIR/<family>_N<N>.npz``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation import trace_cost as tc
from QELM.evaluation.born_spectrum import draw_circuit as draw_haar
from QELM.evaluation.clifford_ridge import draw_circuit as draw_clifford
from QELM.evaluation.clifford_ridge import with_mask

P_GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)


def haar_one(args: tuple[int, float, int, int, int, int, int]) -> np.ndarray:
    """``(2, tasks * shots + mixed)``: ``W`` and ``X``, task records first."""
    n, p, tasks, shots, mixed, seed, index = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    circuit = draw_haar(n, p, 4 * n, rng)
    w, x = tc.haar_task_grid(circuit, tasks, shots, rng)
    psi = tc.haar_states(n, mixed, rng)
    wm, xm = tc.haar_records(circuit, psi, rng, born="mixed")
    return np.stack([np.concatenate([w.ravel(), wm]), np.concatenate([x.ravel(), xm])])


def haar_long_one(
    args: tuple[int, float, int, int, int, int, int, int | None],
) -> np.ndarray:
    """``W`` of: ``tasks`` x ``shots`` (one task, many shots), ``shots`` fresh
    tasks x 1 shot, and ``shots`` mixed records, all independent.

    Returns ``(tasks + 2, shots)``: rows ``0 .. tasks - 1`` the long tasks,
    then the one-shot tasks, then the mixed reference.
    """
    n, p, tasks, shots, _, seed, index, batch = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index, 1])
    circuit = draw_haar(n, p, 4 * n, rng)
    w_long, _ = tc.haar_task_grid(circuit, tasks, shots, rng, batch=batch)
    psi = tc.haar_states(n, shots, rng)
    w_one, _ = tc.haar_records(circuit, psi, rng, batch=batch)
    psi = tc.haar_states(n, shots, rng)
    w_mix, _ = tc.haar_records(circuit, psi, rng, "mixed", batch=batch)
    return np.vstack([w_long, w_one[None], w_mix[None]])


def clifford_one(args: tuple[int, float, int, int, int]) -> np.ndarray:
    """``[Delta, r_0, r_psi(task 1), ..., r_psi(task n)]``."""
    n, p, tasks, seed, index = args
    rng = np.random.default_rng([seed, n, round(p * 10_000), index])
    t = 4 * n
    circuit = with_mask(draw_clifford(n, t, rng), rng.random((t, n)), p)
    ref = tc.clifford_trace(circuit, seed=index)
    rs = [
        tc.clifford_task_r(circuit, tc.stabilizer_input_program(n, rng), seed=j)[0]
        for j in range(tasks)
    ]
    return np.array([ref.delta, ref.r0, *rs], dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=("haar", "haar-long", "clifford"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--circuits", type=int, required=True)
    ap.add_argument("--tasks", type=int, default=32)
    ap.add_argument("--shots", type=int, default=16)
    ap.add_argument("--mixed", type=int, default=512)
    ap.add_argument("--p", type=float, nargs="*", default=list(P_GRID))
    ap.add_argument("--seed", type=int, default=465)
    ap.add_argument(
        "--batch", type=int, default=None, help="haar-long: records per batch"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for p in a.p:
            if a.family in ("haar", "haar-long"):
                if a.family == "haar":
                    jobs = [
                        (a.n, p, a.tasks, a.shots, a.mixed, a.seed, i)
                        for i in range(a.circuits)
                    ]
                    data[f"p{p:.2f}"] = np.stack(list(pool.map(haar_one, jobs)))
                else:
                    ljobs = [
                        (a.n, p, a.tasks, a.shots, a.mixed, a.seed, i, a.batch)
                        for i in range(a.circuits)
                    ]
                    data[f"p{p:.2f}"] = np.stack(list(pool.map(haar_long_one, ljobs)))
            else:
                cjobs = [(a.n, p, a.tasks, a.seed, i) for i in range(a.circuits)]
                data[f"p{p:.2f}"] = np.stack(list(pool.map(clifford_one, cjobs)))
            print(f"{a.family} N={a.n} p={p:.2f} done", flush=True)
    meta = {"tasks": a.tasks, "shots": a.shots, "mixed": a.mixed, "seed": a.seed}
    np.savez_compressed(
        a.out / f"{a.family}_N{a.n}.npz",
        p=np.array(a.p),
        meta=np.array(str(meta)),
        **data,
    )


if __name__ == "__main__":
    main()
