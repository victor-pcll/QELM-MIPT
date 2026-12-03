"""Target ``y`` and reconstruction ``y_hat`` of one flat synthetic task (issue #418).

``N = 4``, one circuit per ``p`` (``T = 4N``), one target ``y = o . g`` with
Gaussian Pauli coefficients ``o ~ N(0, I)``, the ridge decoder
``g_hat = (J_S + lambda)^-1 phi / K`` (``J_S`` from 4096 calibration records)
and ``y_hat = o . g_hat`` on test inputs, for each prior:

- i.i.d.: Haar-random pure input states and real Born shots,
  ``lambda = (2^N + 1)/K``;
- flat: ``sigma^2 = 1`` is no ensemble of states, so the inputs are
  ``g ~ N(0, I)`` and the summed score is drawn from the Gaussian model
  ``phi ~ N(K J_S g, K J_S)`` (the covariance at ``g = 0``), ``lambda = 1/K``.

Each panel shows the test inputs sorted by ``y``: ``y`` (line) and ``y_hat``
(points), with the measured test ``R^2`` and the exact flat-target mean
``R^2`` of :func:`QELM.evaluation.synthetic_tasks.task_r2` for this circuit
(one target scatters around it). A few minutes.

    uv run python experiments/synthetic_tasks/reconstruction.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.born_spectrum import draw_circuit, sample_effects  # noqa: E402
from QELM.evaluation.fisher_anatomy import pauli_coordinates  # noqa: E402
from QELM.evaluation.synthetic_tasks import (  # noqa: E402
    haar_state,
    sample_effects_for_state,
    task_r2,
)

HERE = Path(__file__).resolve().parent
N = 4
PS = (0.06, 0.16, 0.30)
SHOTS = (1, 4096)


def pauli_vector(psi: np.ndarray) -> np.ndarray:
    """Non-identity Pauli coefficients ``g_a = <psi|P_a|psi>``."""
    return np.asarray(pauli_coordinates(np.outer(psi, psi.conj())[None])[0, 1:])


def one_panel(
    prior: str, j: np.ndarray, circuit: Any, o: np.ndarray, k: int, m: int, seed: int
) -> dict[str, Any]:
    """``y`` and ``y_hat`` on ``m`` test inputs."""
    rng = np.random.default_rng(seed)
    d = len(o)
    s2 = 1.0 / (2**N + 1) if prior == "iid" else 1.0
    lam = 1.0 / (k * s2)
    a = np.linalg.inv(j + lam * np.eye(d)) / k
    w, v = np.linalg.eigh(j)
    j_half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    y, yh = [], []
    for _ in range(m):
        if prior == "iid":
            psi = haar_state(N, rng)
            g = pauli_vector(psi)
            e = sample_effects_for_state(circuit, psi, k, rng, batch=min(k, 512))
            phi = pauli_coordinates(e)[:, 1:].sum(axis=0)
        else:
            g = rng.normal(size=d)
            phi = k * j @ g + np.sqrt(k) * j_half @ rng.normal(size=d)
        y.append(float(o @ g))
        yh.append(float(o @ (a @ phi)))
    ya, yha = np.array(y), np.array(yh)
    r2 = 1 - np.mean((ya - yha) ** 2) / (s2 * float(o @ o))
    theory = float(task_r2(w, lam, k, s2, d))
    return {"y": y, "y_hat": yh, "r2": float(r2), "r2_theory": theory, "lambda": lam}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", type=int, default=300)
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    o = np.random.default_rng(418).normal(size=4**N - 1)
    rows = [(prior, k) for prior in ("iid", "flat") for k in SHOTS]
    fig, axes = plt.subplots(len(rows), len(PS), figsize=(14, 12), sharex=True)
    data: dict[str, Any] = {}
    for col, p in enumerate(PS):
        circuit = draw_circuit(
            N, p, 4 * N, np.random.default_rng([418, round(p * 1e4)])
        )
        cal = pauli_coordinates(sample_effects(circuit, 4096, np.random.default_rng(1)))
        c = cal[:, 1:]
        j = c.T @ c / len(c)
        for row, (prior, k) in enumerate(rows):
            res = one_panel(prior, j, circuit, o, k, a.inputs, seed=10 * row + col)
            data[f"{prior}_K{k}_p{p}"] = res
            y, yh = np.array(res["y"]), np.array(res["y_hat"])
            order = np.argsort(y)
            ax = axes[row, col]
            ax.plot(np.arange(len(y)), y[order], "-", color="k", lw=1.2, label="y")
            ax.plot(np.arange(len(y)), yh[order], "o", color="#2171b5", ms=2.2,
                    alpha=0.8, label=r"$\hat y$")  # fmt: skip
            ax.set_title(
                f"{prior}, K = {k}, p = {p}, λ = {res['lambda']:.3g}\n"
                f"test $R^2$ = {res['r2']:.3f}, "
                f"exact mean $R^2$ = {res['r2_theory']:.3f}",
                fontsize=9,
            )
            ax.tick_params(labelsize=8)
            if col == 0:
                ax.set_ylabel("y and $\\hat y$")
            print(prior, k, p, res["r2"], res["r2_theory"], flush=True)
    for ax in axes[-1]:
        ax.set_xlabel("test inputs, sorted by y")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(
        "One flat Gaussian Pauli target y = Σ o_a ⟨P_a⟩ and its ridge reconstruction, "
        "N = 4, T = 4N (i.i.d.: Haar states and Born shots; flat: Gaussian shot model)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(a.out / "reconstruction_N4.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary = {
        k: {x: v[x] for x in ("r2", "r2_theory", "lambda")} for k, v in data.items()
    }
    (a.out / "reconstruction_N4.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
