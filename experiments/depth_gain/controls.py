#!/usr/bin/env python3
"""Controls of the depth gain: the candidates that do not peak at p_c (Clifford).

(a) R^2(K = 1) itself, ~ E[2^-Delta(T)], at T = 2N and 4N: monotone in p.
(b) Its susceptibility dE[2^-Delta(4N)]/dp (finite differences).
(c) Var[Delta(4N)] over circuits.
(d) Source -> detector readout R^2_{A->B}: P(single-site input A learnable from
    the records at distance >= N/4), other inputs unknown (mixed) or |0> (pure).

    uv run python experiments/depth_gain/controls.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/depth_gain")
MARKERS = "osD^vph"
P_C = 0.1586


def main() -> None:
    files = sorted(
        OUT.glob("depth_gain_N*.npz"), key=lambda s: int(s.stem.split("N")[1])
    )
    data = {int(json.loads(str(np.load(f)["config"]))["n"]): np.load(f) for f in files}
    sizes = sorted(data)
    blues = plt.cm.Blues(np.linspace(0.4, 0.95, len(sizes)))
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    summary: dict = {}
    for k, n in enumerate(sizes):
        d = data[n]
        p, delta = d["p"], d["delta"].astype(float)
        m = delta.shape[0]
        for i, (ls, mfc, lab) in {
            1: ("--", "white", "T = 2N"),
            3: ("-", None, "T = 4N"),
        }.items():
            y = (2.0 ** -delta[..., i]).mean(0)
            e = (2.0 ** -delta[..., i]).std(0, ddof=1) / np.sqrt(m)
            ax[0].errorbar(
                p,
                y,
                e,
                color=blues[k],
                marker=MARKERS[k],
                ms=3.5,
                lw=0.8,
                ls=ls,
                mfc=mfc,
                label=f"N = {n}, {lab}",
            )
        y4 = (2.0 ** -delta[..., 3]).mean(0)
        chi = np.gradient(y4, p)
        ax[1].plot(
            p, chi, color=blues[k], marker=MARKERS[k], ms=3.5, lw=0.8, label=f"N = {n}"
        )
        var = delta[..., 3].var(0, ddof=1)
        ax[2].plot(
            p, var, color=blues[k], marker=MARKERS[k], ms=3.5, lw=0.8, label=f"N = {n}"
        )
        summary[str(n)] = {
            "chi_argmax": float(p[np.argmax(chi)]),
            "chi_max": float(chi.max()),
            "var_argmax": float(p[np.argmax(var)]),
            "var_max": float(var.max()),
        }
    far_sizes = [16, 32]
    for k, n in enumerate(far_sizes):
        f = OUT / f"far_readout_N{n}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        kk = d["k"].astype(float)  # (circuits, p, 2, N)
        for j, (lab, mfc) in enumerate(
            [("mixed rest", "white"), ("pure rest |0>", None)]
        ):
            y = kk[:, :, j].mean(axis=(0, 2))
            e = kk[:, :, j].mean(axis=2).std(0, ddof=1) / np.sqrt(kk.shape[0])
            ax[3].errorbar(
                d["p"],
                y,
                e,
                color=blues[1 + 2 * k],
                marker=MARKERS[k],
                ms=3.5,
                lw=0.8,
                mfc=mfc,
                ls="--" if j == 0 else "-",
                label=f"N = {n}, {lab}",
            )
            summary[f"far_N{n}_{lab}"] = dict(zip(map(float, d["p"]), map(float, y)))
    titles = [
        "(a) R²(K = 1) ~ E[2$^{-Δ(T)}$]: monotone",
        "(b) susceptibility dE[2$^{-Δ(4N)}$]/dp",
        "(c) Var[Δ(4N)] over circuits",
        "(d) source→detector: P(A read from B), d ≥ N/4",
    ]
    ylabels = [
        "E[2$^{-Δ(T)}$]",
        "dE[2$^{-Δ(4N)}$]/dp",
        "Var[Δ(4N)]",
        "P(A learnable from B)",
    ]
    for a, t, yl in zip(ax, titles, ylabels):
        a.axvline(P_C, color="0.6", ls=":", lw=1)
        a.set_title(t, loc="left", fontsize=10.5)
        a.set_xlabel("p")
        a.set_ylabel(yl)
        a.legend(fontsize=7, frameon=False)
    fig.text(
        0.01,
        -0.02,
        "Clifford periodic brickwork, no final readout, T = 4N unless stated; Δ = N −"
        " log2(1 + W(m)). "
        "(a)–(c): N = 16, 32, 64, 128 (4000, 2000, 1000, 300 circuits). (d): T = 4N, "
        "B = sites at distance ≥ N/4 from A, "
        "N = 16 (300 circuits), 32 (100). Dotted line: p_c = 0.1586 of the depth gain.",
        fontsize=8,
        va="top",
    )
    fig.tight_layout()
    fig.savefig(
        HERE / "figures" / "controls_clifford.png", dpi=150, bbox_inches="tight"
    )
    json.dump(summary, open(HERE / "figures" / "controls_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=0)[:3000])


if __name__ == "__main__":
    main()
