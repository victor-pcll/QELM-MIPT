#!/usr/bin/env python3
"""Learning efficiency of the QELM ``R^2(inf)``: flat against iid prior.

Reads ``priors_N<N>.npz`` (``learnability_priors.py``) and writes
``learning_efficiency_priors.png``: (a) ``eta_flat`` against ``p``, (b)
``eta_iid`` (log axis), (c) the rate ``-log2(eta_iid) / N``. One shade of
blue per ``N``; dashed line at ``p_c = 0.1616`` (``learnability_transition``).

Usage::

    uv run python experiments/readout_locality/plot_priors.py \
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

P_C, DP_C = 0.1616, 0.0012
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    args = ap.parse_args(argv)
    files = sorted(
        args.data.glob("priors_N*.npz"),
        key=lambda f: int(re.findall(r"N(\d+)", f.name)[0]),
    )
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, len(files))]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    summary: dict = {}
    for col, f in zip(cols, files, strict=True):
        d = np.load(f)
        n = int(json.loads(str(d["config"]))["n"])
        p, eta = d["p"], d["eta"]
        c = eta.shape[0]
        with np.errstate(divide="ignore"):
            rate = -np.log2(np.maximum(eta[:, :, 1], 1e-300)) / n
        curves = [
            (eta[:, :, 0].mean(0), eta[:, :, 0].std(0, ddof=1) / np.sqrt(c)),
            (eta[:, :, 1].mean(0), eta[:, :, 1].std(0, ddof=1) / np.sqrt(c)),
            (rate.mean(0), rate.std(0, ddof=1) / np.sqrt(c)),
        ]
        for ax, (m, e) in zip(axes, curves, strict=True):
            ax.errorbar(p, m, e, fmt="o-", color=col, label=f"N = {n}", **STYLE)
        summary[f"N{n}"] = {
            "circuits": c,
            "p": [float(x) for x in p],
            "eta_flat": [float(x) for x in curves[0][0]],
            "eta_iid": [float(x) for x in curves[1][0]],
            "rate_iid": [float(x) for x in curves[2][0]],
        }
    titles = [
        r"(a) flat prior: $\eta_{\rm flat}$, the sizes cross at $p_c$",
        r"(b) iid prior: $\eta_{\rm iid}$ falls with $N$ at every $p$",
        r"(c) iid rate $-\log_2(\eta_{\rm iid})/N$: smooth, no crossing",
    ]
    ylabels = [
        r"$\eta_{\rm flat} = R^2_{\rm flat}(\infty)\,/\,R^2_{\rm flat,\max}$",
        r"$\eta_{\rm iid} = R^2_{\rm iid}(\infty)\,/\,R^2_{\rm iid,\max}$",
        r"$-\log_2(\eta_{\rm iid})\,/\,N$",
    ]
    for ax, t, yl in zip(axes, titles, ylabels, strict=True):
        ax.axvspan(P_C - DP_C, P_C + DP_C, color="0.6", alpha=0.35, lw=0)
        ax.axvline(P_C, color="0.35", lw=0.8, ls="--")
        ax.set_xlabel("$p$")
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=10.5)
        ax.tick_params(labelsize=9)
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8.8, loc="lower right")
    fig.suptitle(
        "QELM R²(∞), mid-circuit record only, periodic Clifford brickwork, T = 2N: "
        "flat weights against iid weights 3^(−|g|) on the Pauli strings",
        fontsize=11.5,
    )
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.out / "learning_efficiency_priors.png", dpi=200, bbox_inches="tight"
    )
    (args.out / "learning_efficiency_priors.json").write_text(
        json.dumps(summary, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
