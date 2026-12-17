"""Circuits per point needed for ``p_c`` and ``nu``, Clifford (issue #465).

Literature circuit (periodic brickwork, ``Z`` on each site with probability
``p`` after every half-layer, ``2N`` half-layers): ``Delta = S_2`` of one
record per circuit (:func:`~QELM.evaluation.effect_mipt.dense_weight_bits`,
exact, outcome independent), ``p = 0.12 .. 0.20``. Then, for ``C`` circuits
per point drawn with replacement, the crossing of the ``E[S_2]`` curves and
the collapse ``(p_c, nu)`` of :func:`~QELM.evaluation.finite_size.fit_collapse`.

    uv run python experiments/trace_cost/fss_budget.py run --out DIR/fss.json
    uv run python experiments/trace_cost/fss_budget.py analyse --data DIR/fss.json \
        --out DIR/fss_budget.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from QELM.evaluation.effect_mipt import dense_weight_bits, draw_periodic_half_layers
from QELM.evaluation.finite_size import fit_collapse

P_GRID = [round(0.12 + 0.01 * i, 2) for i in range(9)]
SIZES = {16: 600, 32: 600, 64: 400, 128: 400}
SETS = ((16, 32, 64), (32, 64, 128), (16, 32, 64, 128))
BUDGETS = (20, 50, 100, 200, 400)


def one(args: tuple[int, float, int]) -> int:
    """``S_2 = N - k`` of one circuit."""
    n, p, i = args
    rng = np.random.default_rng((n, int(p * 1000), i))
    circuit = draw_periodic_half_layers(n, p, 2 * n, rng)
    return n - int(dense_weight_bits(circuit, [2 * n])[0])


def crossing(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """First crossing of two curves, linear interpolation."""
    f = a - b
    for i in range(len(f) - 1):
        if f[i] * f[i + 1] <= 0 and f[i] != f[i + 1]:
            return float(p[i] + (p[i + 1] - p[i]) * f[i] / (f[i] - f[i + 1]))
    return float("nan")


def analyse(data: dict, boots: int, seed: int) -> dict:
    """Spread of ``p_c`` (crossing and collapse) and ``nu`` against ``C``."""
    p = np.array(data["p"])
    delta = {int(k): np.array(v, float) for k, v in data["delta"].items()}
    rng = np.random.default_rng(seed)
    out: dict = {}

    def draw(sizes: tuple[int, ...], c: int) -> dict[int, np.ndarray]:
        return {
            n: np.take_along_axis(
                delta[n], rng.integers(delta[n].shape[1], size=(len(p), c)), 1
            ).mean(1)
            for n in sizes
        }

    for sizes in SETS:
        means = {n: delta[n].mean(1) for n in sizes}
        full = fit_collapse({n: np.array([p, m]) for n, m in means.items()},
                            (0.13, 0.19), (0.6, 3.0))  # fmt: skip
        rows = {}
        for c in BUDGETS:
            pcs, nus, cross = [], [], []
            for _ in range(boots):
                m = draw(sizes, c)
                f = fit_collapse({n: np.array([p, y]) for n, y in m.items()},
                                 (0.13, 0.19), (0.6, 3.0),
                                 start=(full["p_c"], full["nu"]))  # fmt: skip
                pcs.append(f["p_c"])
                nus.append(f["nu"])
                cross.append(crossing(p, m[sizes[-2]], m[sizes[-1]]))
            rows[c] = {
                "p_c": float(np.mean(pcs)), "p_c_sd": float(np.std(pcs)),
                "nu": float(np.mean(nus)), "nu_sd": float(np.std(nus)),
                "cross": float(np.nanmean(cross)), "cross_sd": float(np.nanstd(cross)),
            }  # fmt: skip
            print(sizes, c, rows[c], flush=True)
        out[",".join(map(str, sizes))] = {"full": full, "budgets": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("run", "analyse"))
    ap.add_argument("--data", type=Path)
    ap.add_argument("--boots", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.mode == "run":
        delta = {}
        with ProcessPoolExecutor(a.workers) as pool:
            for n, m in SIZES.items():
                delta[str(n)] = [
                    list(pool.map(one, [(n, q, i) for i in range(m)], chunksize=10))
                    for q in P_GRID
                ]
                print(n, flush=True)
        a.out.write_text(json.dumps({"p": P_GRID, "delta": delta}))
    else:
        assert a.data is not None, "--data is required"
        a.out.write_text(json.dumps(analyse(json.loads(a.data.read_text()),
                                            a.boots, a.seed), indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
