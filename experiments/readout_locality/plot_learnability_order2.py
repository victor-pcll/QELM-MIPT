#!/usr/bin/env python3
"""Clifford, flat prior: learnability at order infinity against order 2.

Reads ``order2_learnability_N<N>.npz`` (``learnability_order2.py``) and
writes ``learnability_order2.png``:

(a) ``eta(inf) = R^2_flat(inf) / R^2_max = (2^dim - 1)/(2^N - 1)``;
(b) ``eta(2) = R^2_flat(2) / R^2_max = D_2 / (2^N - 1)`` (log axis);
(c) the learnable bits per site ``log2(1 + D_k) / N`` for ``k = 2`` (dashed)
    and ``k = inf`` (solid).

``R^2_max = (2^N - 1)/(4^N - 1)``; dashed line at ``p_c = 0.1616``.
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


def mean_sem(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(x.shape[0])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    args = ap.parse_args(argv)
    files = sorted(
        args.data.glob("order2_learnability_N*.npz"),
        key=lambda f: int(re.findall(r"N(\d+)", f.name)[0]),
    )
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, len(files))]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    summary: dict = {}
    for col, f in zip(cols, files, strict=True):
        d = np.load(f)
        n = int(json.loads(str(d["config"]))["n"])
        p, cnt = d["p"], d["count"].astype(float)
        d2, dim = cnt[:, :, 1], cnt[:, :, 2]
        eta_inf = (2.0**dim - 1) / (2.0**n - 1)
        eta_2 = d2 / (2.0**n - 1)
        bits_inf, bits_2 = dim / n, np.log2(1 + d2) / n
        for ax, x in ((axes[0], eta_inf), (axes[1], eta_2)):
            m, e = mean_sem(x)
            ax.errorbar(p, m, e, fmt="o-", color=col, label=f"N = {n}", **STYLE)
        m, e = mean_sem(bits_inf)
        axes[2].errorbar(p, m, e, fmt="o-", color=col, label=f"N = {n}", **STYLE)
        m2, e2 = mean_sem(bits_2)
        axes[2].errorbar(p, m2, e2, fmt="s--", color=col, **STYLE)
        summary[f"N{n}"] = {
            "circuits": int(cnt.shape[0]),
            "p": [float(x) for x in p],
            "eta_inf": [float(x) for x in eta_inf.mean(0)],
            "eta_2": [float(x) for x in eta_2.mean(0)],
            "bits_per_site_inf": [float(x) for x in m],
            "bits_per_site_2": [float(x) for x in m2],
        }
    titles = [
        r"(a) $k = \infty$: $\eta(\infty)$, the sizes cross at $p_c$",
        r"(b) $k = 2$: $\eta(2)$ falls as $2^{-N}$ at every $p$",
        r"(c) learnable bits per site, $k = \infty$ (solid), $k = 2$ (dashed)",
    ]
    ylabels = [
        r"$\eta(\infty) = R^2_{\rm flat}(\infty)\,/\,R^2_{\max}$",
        r"$\eta(2) = R^2_{\rm flat}(2)\,/\,R^2_{\max}$",
        r"$\log_2[1 + (4^N - 1) R^2_{\rm flat}(k)]\,/\,N$",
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
    axes[2].set_ylim(-0.03, 1.03)
    axes[0].legend(frameon=False, fontsize=8.8, loc="lower right")
    fig.suptitle(
        "QELM R²_flat of the mid-circuit record, periodic Clifford brickwork, "
        "T = 2N: decoder of unbounded order against order ≤ 2",
        fontsize=11.5,
    )
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "learnability_order2.png", dpi=200, bbox_inches="tight")
    (args.out / "learnability_order2.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
