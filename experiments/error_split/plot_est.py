#!/usr/bin/env python3
"""E_stat (= e_est at k = inf) against p for N = 4 and N = 6, Haar.

Three panels, linear axes, mean over circuits x isotropic targets:

(a) ``E_stat = R²(inf) - R²(K, 1/K)`` for ``K = 10, 100, 1000``;
(b) ``E_stat / R²(inf)``: share of the learnable part lost to the shots;
(c) ``lambda (2^N + 1) R²(K, lambda)`` for ``lambda = 1, 10``: the rescaled
    learned part, which tends to ``E[W] / (2^N - 1)`` for large ``lambda``
    (the variable of #407).

    uv run python experiments/error_split/plot_est.py \
        --n4 outputs/error_split --n6 outputs/error_split/N6_haar2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

K_COLORS = {10: "#1baf7a", 100: "#eda100", 1000: "#e34948"}
LAM_COLORS = {1.0: "#2a78d6", 10.0: "#6250d6"}
STYLE = {4: "-", 6: "--"}


def curves(folder: Path, n: int) -> dict:
    raw = dict(np.load(folder / f"split_N{n}.npz"))
    meta = json.loads(str(raw.pop("meta")))
    lams = np.array(meta["lambdas"])
    ps = np.array(meta["p"])
    r2_inf, stat = [], []
    for ip in range(len(ps)):
        ec = raw[f"haar_{ip}_isotropic_circuit"].astype(float)
        st = raw[f"haar_{ip}_isotropic_stat"].astype(float)
        r2_inf.append((1.0 - ec).mean())
        stat.append(st.mean(axis=(1, 2)))
    return {
        "n": n,
        "p": ps,
        "lambdas": lams,
        "r2_inf": np.array(r2_inf),
        "stat": np.array(stat),  # (P, L)
    }


def lam_index(lams: np.ndarray, lam: float) -> int:
    return int(np.argmin(np.abs(np.log(lams / lam))))


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("p", fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n4", type=Path, default=Path("outputs/error_split"))
    parser.add_argument("--n6", type=Path, default=Path("outputs/error_split/N6_haar2"))
    parser.add_argument("--fig", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    data = [curves(args.n4, 4), curves(args.n6, 6)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.patch.set_facecolor("white")
    summary: dict = {}
    for d in data:
        n, ps, lams = d["n"], d["p"], d["lambdas"]
        entry: dict = {"p": ps.tolist(), "r2_inf": d["r2_inf"].tolist()}
        for k, color in K_COLORS.items():
            st = d["stat"][:, lam_index(lams, 1.0 / k)]
            axes[0].plot(
                ps,
                st,
                STYLE[n],
                marker="o",
                ms=3,
                color=color,
                label=f"N = {n}, K = {k}",
            )
            axes[1].plot(
                ps,
                st / np.maximum(d["r2_inf"], 1e-12),
                STYLE[n],
                marker="o",
                ms=3,
                color=color,
            )
            entry[f"E_stat_K{k}"] = st.tolist()
        for lam, color in LAM_COLORS.items():
            il = lam_index(lams, lam)
            r2 = d["r2_inf"] - d["stat"][:, il]
            y = lam * (2**n + 1) * r2
            axes[2].plot(
                ps,
                y,
                STYLE[n],
                marker="o",
                ms=3,
                color=color,
                label=f"N = {n}, λ = {lam:g}",
            )
            entry[f"lambda_eta_lam{lam:g}"] = y.tolist()
        summary[f"N{n}"] = entry
    axes[0].set_ylabel(r"$E_{\rm stat} = R^2(\infty) - R^2(K, 1/K)$", fontsize=9)
    axes[0].set_title("(a) shot / ridge term", fontsize=10)
    axes[1].set_ylabel(r"$E_{\rm stat} / R^2(\infty)$", fontsize=9)
    axes[1].set_title("(b) share of the learnable part lost", fontsize=10)
    axes[1].set_ylim(0, 1)
    axes[2].set_ylabel(r"$\lambda\,(2^N+1)\,R^2(K,\lambda)$", fontsize=9)
    axes[2].set_title("(c) rescaled learned part (variable of #407)", fontsize=10)
    for ax in axes:
        style(ax)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    axes[2].legend(frameon=False, fontsize=7)
    fig.suptitle(
        "Haar, T = 4N, no final readout, isotropic targets, σ² = 1 (λ = 1/K); "
        "solid N = 4 (100 circuits), dashed N = 6 (12 circuits)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.fig.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig / "estat_vs_p.png", dpi=150, facecolor="white")
    (args.fig / "estat_vs_p.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
