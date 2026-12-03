"""Target ``y`` and ridge reconstruction ``y_hat`` of one linear task (issue #418).

``N = 4``, one circuit at ``p = 0.30`` (``T = 4N``, rank ``J = 63`` of 255),
the ridge decoder ``g_hat = (J_S + lambda)^-1 phi / K`` (``J_S`` from 4096
calibration records) and ``y_hat = o . g_hat`` on test inputs. Two targets
``y = o . g``: a flat one (``o ~ N(0, I)`` on all strings, whose ``R^2`` is
capped by ``rank J / D``) and one drawn in the span of the effects (fully
learnable once ``lambda << mu_min``). Two priors:

- i.i.d.: Haar-random pure input states and real Born shots,
  ``lambda = (2^N + 1)/K``;
- flat: ``sigma^2 = 1`` is no ensemble of states, so the inputs are
  ``g ~ N(0, I)`` and the summed score is drawn from the Gaussian model
  ``phi ~ N(K J_S g, K J_S)`` (the covariance at ``g = 0``), ``lambda = 1/K``.

Each panel shows the test inputs sorted by ``y``: ``y`` (line) and ``y_hat``
(points), with the test ``R^2`` of this target and the exact mean ``R^2`` of
:func:`QELM.evaluation.synthetic_tasks.task_r2` over targets of the same kind.
About 5 minutes.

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
P = 0.30
CIRCUIT_SEED = (418, 3000, 2)  # one circuit of rank 63 at p = 0.30
# (title, target, shots): a flat target is capped by rank(J) / D; a target in
# the span of the effects is fully learnable once lambda << mu_min.
PANELS = (
    ("flat target", "flat", 10_000),
    ("target in the span of the effects", "span", 100),
    ("target in the span of the effects", "span", 10_000),
)


def pauli_vector(psi: np.ndarray) -> np.ndarray:
    """Non-identity Pauli coefficients ``g_a = <psi|P_a|psi>``."""
    return np.asarray(pauli_coordinates(np.outer(psi, psi.conj())[None])[0, 1:])


def one_panel(
    prior: str,
    j: np.ndarray,
    circuit: Any,
    o: np.ndarray,
    k: int,
    m: int,
    seed: int,
    span: np.ndarray | None = None,
) -> dict[str, Any]:
    """``y`` and ``y_hat`` on ``m`` test inputs.

    ``span`` (orthonormal columns) restricts the exact mean ``R^2`` to targets
    drawn in that subspace; ``None`` is the flat average over all strings.
    """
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
    if span is None:
        theory = float(task_r2(w, lam, k, s2, d))
    else:
        mu_span = np.einsum("ak,ab,bk->k", span, j, span)
        theory = float(task_r2(mu_span, lam, k, s2, span.shape[1]))
    return {"y": y, "y_hat": yh, "r2": float(r2), "r2_theory": theory, "lambda": lam}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", type=int, default=150)
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    circuit = draw_circuit(N, P, 4 * N, np.random.default_rng(list(CIRCUIT_SEED)))
    cal = pauli_coordinates(sample_effects(circuit, 4096, np.random.default_rng(1)))
    c = cal[:, 1:]
    j = c.T @ c / len(c)
    w, v = np.linalg.eigh(j)
    span = v[:, w > 1e-8]
    rng = np.random.default_rng(418)
    targets = {
        "flat": rng.normal(size=4**N - 1),
        "span": span @ rng.normal(size=span.shape[1]),
    }
    rows = ("iid", "flat")
    fig, axes = plt.subplots(len(rows), len(PANELS), figsize=(13, 7.2), sharex=True)
    data: dict[str, Any] = {"rank": int(span.shape[1]), "p": P, "N": N}
    for row, prior in enumerate(rows):
        for col, (title, kind, k) in enumerate(PANELS):
            res = one_panel(prior, j, circuit, targets[kind], k, a.inputs,
                            seed=10 * row + col,
                            span=span if kind == "span" else None)  # fmt: skip
            data[f"{prior}_{kind}_K{k}"] = {
                x: res[x] for x in ("r2", "r2_theory", "lambda")
            }
            y, yh = np.array(res["y"]), np.array(res["y_hat"])
            order = np.argsort(y)
            ax = axes[row, col]
            ax.plot(
                np.arange(len(y)), y[order], "-", color="k", lw=1.3, label="target y"
            )
            ax.plot(np.arange(len(y)), yh[order], "o", color="#2171b5", ms=2.6,
                    alpha=0.85, label=r"reconstruction $\hat y$")  # fmt: skip
            name = "i.i.d. Haar states" if prior == "iid" else "flat prior"
            ax.set_title(
                f"{name}: {title}\nK = {k}, λ = {res['lambda']:.2g}, "
                f"$R^2$ = {res['r2']:.2f} (exact mean {res['r2_theory']:.2f})",
                fontsize=9.5,
            )
            ax.tick_params(labelsize=8)
            print(prior, kind, k, res["r2"], res["r2_theory"], flush=True)
        axes[row, 0].set_ylabel("y and $\\hat y$")
    for ax in axes[-1]:
        ax.set_xlabel("test inputs, sorted by y")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(
        f"Ridge reconstruction of one linear target, N = 4, p = {P}, T = 4N, "
        f"rank J = {span.shape[1]} of 255 (i.i.d.: Haar states and Born shots; "
        "flat: Gaussian shot model)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(a.out / "reconstruction_N4.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (a.out / "reconstruction_N4.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
