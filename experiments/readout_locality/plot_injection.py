#!/usr/bin/env python3
"""Figures of the minimal readout order of an injected qubit (issue #398).

Reads ``injection_N<N>.npz`` (``injection.py``). ``k*`` is the minimal order
over the three Paulis of the injected qubit: a QELM of order ``k`` learns one
of them iff ``k* <= k``. Writes:

- ``injection_orders.png``: ``P(k* <= k)`` against ``p`` for
  ``k = 1, 2, 3, 4, 6`` and ``k = inf`` (full mid-circuit record), one colour
  per ``N``;
- ``injection_kstar.png``: left, the cumulative ``P(k* <= k)`` against ``k``
  at a few ``p``; right, the mean order of the learnable cases
  against ``p``.

``summary_injection.json`` holds every curve drawn.

Usage::

    uv run python experiments/readout_locality/plot_injection.py \
        --data outputs/readout_locality --out experiments/readout_locality/figures
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e1e0d9"
SIZE_COLORS = {6: "#2a78d6", 8: "#1baf7a", 10: "#eda100", 12: "#eb6834"}
P_C = 0.161
INF = 255
ORDERS = [1, 2, 3, 4, 6, INF]


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def load(data: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """``N -> (p, k*)`` with ``k*`` ``(circuits, p)``, min over the Paulis."""
    out = {}
    for f in sorted(data.glob("injection_N*.npz")):
        n = int(re.findall(r"N(\d+)", f.name)[0])
        d = np.load(f)
        out[n] = (d["p"], d["kstar"].min(axis=2).astype(int))
    return dict(sorted(out.items()))


def cdf(k: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    hit = (k <= order) & (k < INF) if order < INF else k < INF
    m = hit.mean(0)
    return m, np.sqrt(m * (1 - m) / k.shape[0])


def mean_order(k: np.ndarray) -> np.ndarray:
    """Mean ``k*`` over the circuits where the qubit is learnable."""
    out = np.full(k.shape[1], np.nan)
    for j in range(k.shape[1]):
        ok = k[:, j][k[:, j] < INF]
        if ok.size >= 10:
            out[j] = ok.mean()
    return out


def fig_orders(runs: dict, out: Path, summary: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), constrained_layout=True)
    for ax, order in zip(axes.ravel(), ORDERS, strict=True):
        for n, (p, k) in runs.items():
            m, e = cdf(k, order)
            ax.errorbar(
                p,
                m,
                e,
                color=SIZE_COLORS.get(n, INK),
                marker="o",
                ms=2.5,
                lw=1.2,
                capsize=1.5,
                label=f"N = {n}",
            )
            key = "inf" if order == INF else str(order)
            summary.setdefault(f"N{n}", {"p": [float(x) for x in p]})[
                f"P(k*<={key})"
            ] = [float(x) for x in m]
        style(ax)
        ax.axvline(P_C, color=MUTED, ls=":", lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"$p$", fontsize=8, color=INK)
        name = r"record complet ($k = \infty$)" if order == INF else f"ordre ≤ {order}"
        ax.set_title(f"QELM {name}", fontsize=9, color=INK)
    axes[0, 0].set_ylabel(r"$P(k^* \leq k)$", fontsize=9, color=INK)
    axes[1, 0].set_ylabel(r"$P(k^* \leq k)$", fontsize=9, color=INK)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        "Qubit injecté après 2N couches, record de mi-circuit des N couches "
        "suivantes : un QELM d'ordre k apprend-il une de ses Pauli ?",
        fontsize=9.5,
        color=INK,
    )
    fig.savefig(out / "injection_orders.png", dpi=200)
    plt.close(fig)


def fig_kstar(runs: dict, out: Path, summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    picks = [0.1, 0.25]
    for ax, pv in zip(axes[:2], picks, strict=True):
        for n, (p, k) in runs.items():
            j = int(np.argmin(np.abs(p - pv)))
            ks = np.arange(1, 2 * max(runs) + 1)
            ys = [((k[:, j] <= q) & (k[:, j] < INF)).mean() for q in ks]
            ax.plot(
                ks,
                ys,
                color=SIZE_COLORS.get(n, INK),
                lw=1.2,
                marker="o",
                ms=2.5,
                label=f"N = {n}",
            )
            summary.setdefault(f"N{n}", {})[f"cdf_p{pv:g}"] = [float(y) for y in ys]
        style(ax)
        ax.set_xlabel(r"ordre $k$", fontsize=8, color=INK)
        ax.set_ylabel(r"$P(k^* \leq k)$", fontsize=8, color=INK)
        ax.set_title(f"p = {pv:g}", fontsize=9, color=INK)
        ax.set_ylim(0, 1)
    axes[0].legend(fontsize=7, frameon=False)
    ax = axes[2]
    for n, (p, k) in runs.items():
        m = mean_order(k)
        ax.plot(
            p,
            m,
            marker="o",
            ms=3,
            lw=1.2,
            color=SIZE_COLORS.get(n, INK),
            label=f"N = {n}",
        )
        summary.setdefault(f"N{n}", {})["mean_kstar_learnable"] = [
            None if not np.isfinite(y) else float(y) for y in m
        ]
    style(ax)
    ax.axvline(P_C, color=MUTED, ls=":", lw=0.8)
    ax.set_xlabel(r"$p$", fontsize=8, color=INK)
    ax.set_ylabel(r"$\langle k^* \rangle$ (cas appris)", fontsize=8, color=INK)
    ax.set_title("ordre moyen nécessaire", fontsize=9, color=INK)
    fig.savefig(out / "injection_kstar.png", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = load(args.data)
    summary: dict = {"circuits": {n: int(k.shape[0]) for n, (_, k) in runs.items()}}
    fig_orders(runs, args.out, summary)
    fig_kstar(runs, args.out, summary)
    (args.out / "summary_injection.json").write_text(json.dumps(summary, indent=1))
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
