#!/usr/bin/env python3
"""Report figure: the sample cost of the one-shot bound (issue #471).

One column, two panels, from the runs of ``run.py`` (#442):

(a) Haar, ``p = 0.16``, ``T = 4N``: score of the one-hot readout trained from
    ``S`` pairs (input state, one record), as a fraction of the Bayes-optimal
    ``R^2(K=1)`` of the same circuits, for ``N = 4`` and ``6`` (measured), and
    the cost extrapolated with the master curve of panel (b) (dashed).
(b) The same fraction for every ``p`` and both depths ``T = 2N, 4N``, against
    ``x = S / (d^2 2^{H_2(m)})``: all runs fall on one curve. The logistic fit
    ``x^a / (x^a + x_0^a)`` of the ``N = 4`` points is the master curve.

The cost ``S_90`` (90 % of the bound) of panel (a) is ``x_90 d^2 2^{H_2}``,
with ``H_2`` the Renyi-2 entropy of the records measured on the same circuits
and ``x_90`` read on the fit: derived, not measured, beyond ``S = 2^20``.

Example::

    uv run python experiments/blackbox_k1/report_figure.py \
        --runs /path/to/blackbox-k1-442/runs --out figures/report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from analyse import load  # noqa: E402

from QELM.utils.plots.report import SMALL_FONT_SIZE_PT as FSS  # noqa: E402
from QELM.utils.plots.report import (  # noqa: E402
    apply_report_style,
    figsize,
    save_report_figure,
)

P_SHOW = 0.16
T_SHOW = 1  # index of T = 4N
COL = dict(zip([4, 6], plt.get_cmap("Blues")([0.55, 0.9])))
C_BOUND, C_CLIFF, C_TRAIN = "#1f6fb2", "#d35400", "#b03a2e"
P_TRACE = "0.15"  # closest p of the trace-cost runs (#465)
PREC = 0.1  # relative precision on Tr J_C, and 1 - fraction of the bound
MK = {4: "o", 6: "s"}


def master(logx: np.ndarray, log_x0: float, a: float) -> np.ndarray:
    """Logistic master curve in ``log10 x``: ``x^a / (x^a + x_0^a)``."""
    return 1.0 / (1.0 + 10.0 ** (a * (log_x0 - logx)))


def ratios(data: dict) -> list[dict]:
    """Fraction of the bound against ``S`` for every ``p`` and depth."""
    d, sizes = data["d"], data["sizes"]
    rows = []
    for p in data["ps"]:
        b = data["by_p"][p]
        for ti in (0, 1):
            ex = b["exact_r2"][:, ti].mean()
            got = b["onehot_r2"][:, :, ti]  # (C, S)
            h2 = float(b["collision"][:, ti].mean())
            rows.append(
                {
                    "p": float(p),
                    "T": f"{2 * (ti + 1)}N",
                    "circuits": int(b["circuits"]),
                    "H2": h2,
                    "S": sizes.astype(float),
                    "x": sizes / (d * d * 2.0**h2),
                    "frac": got.mean(0) / ex,
                    "frac_se": got.std(0, ddof=1) / np.sqrt(got.shape[0]) / ex,
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument(
        "--trace-summary",
        type=Path,
        required=True,
        help="summary.json of the trace-cost runs (#465)",
    )
    ap.add_argument("--out", type=Path, default=Path("figures/report"))
    args = ap.parse_args()

    data = {n: load(args.runs / f"haar_haar_N{n}.json") for n in (4, 6)}
    rows = {n: ratios(data[n]) for n in data}

    # Master curve: fit of every N = 4 point (all p, both depths).
    lx = np.concatenate([np.log10(r["x"]) for r in rows[4]])
    fy = np.concatenate([r["frac"] for r in rows[4]])
    (log_x0, a), cov = curve_fit(master, lx, fy, p0=(0.5, 1.0))
    x90 = 10 ** (log_x0 + np.log10(9.0) / a)

    apply_report_style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=figsize("column", 1.32))

    # (a) samples per circuit against N: bound evaluated from the effects
    # (#465) against a readout trained from (input, record) pairs (#442).
    summary: dict = {"p": P_SHOW, "T": "4N", "fit": {}, "sizes": {}, "bound": {}}
    tc = json.loads(args.trace_summary.read_text())
    hn = sorted(int(n) for n in tc["haar"])
    cn = sorted(int(n) for n in tc["clifford"])
    hrec = [max(tc["haar"][str(n)][P_TRACE]["rel_shot"] / PREC**2, 1.0) for n in hn]
    ax.plot(hn, hrec, "o-", color=C_BOUND, ms=2.6, lw=0.8, label=r"bound, Haar")
    ax.plot(
        cn,
        [1.0] * len(cn),
        "D-",
        color=C_CLIFF,
        ms=2.4,
        lw=0.8,
        label=r"bound, Clifford",
    )
    summary["bound"] = {
        "p_trace": float(P_TRACE),
        "precision": PREC,
        "haar_records": dict(zip(hn, hrec)),
        "clifford_records": dict.fromkeys(cn, 1.0),
    }
    s90s = []
    for n in (4, 6):
        r = next(r for r in rows[n] if r["p"] == P_SHOW and r["T"] == "4N")
        d = 2**n
        s90 = x90 * d * d * 2.0 ** r["H2"]
        s90s.append(s90)
        # measured: largest S and the fraction of the bound it reaches
        ax.plot(
            [n],
            [r["S"][-1]],
            marker=MK[n],
            ms=3.2,
            color=C_TRAIN,
            mfc="white",
            mew=0.7,
            ls="none",
            zorder=5,
        )
        ax.annotate(
            f"{100 * max(r['frac'][-1], 0):.0f}\\%",
            (n, r["S"][-1]),
            xytext=(4, -2),
            textcoords="offset points",
            fontsize=FSS,
            color=C_TRAIN,
            va="top",
        )
        summary["sizes"][n] = {
            "circuits": r["circuits"],
            "H2_bits": r["H2"],
            "S_max_measured": float(r["S"][-1]),
            "frac_at_S_max": float(r["frac"][-1]),
            "frac_se_at_S_max": float(r["frac_se"][-1]),
            "S90_derived": float(s90),
        }
    ax.plot(
        (4, 6),
        s90s,
        "*-",
        color=C_TRAIN,
        ms=6,
        lw=0.8,
        mec="k",
        mew=0.3,
        label=r"trained, $S_{90}$ (derived)",
    )
    ax.plot(
        [],
        [],
        "o",
        color=C_TRAIN,
        mfc="white",
        mew=0.7,
        ms=3.2,
        label=r"trained, largest $S$ run",
    )
    for n in (4, 6):
        ax.plot(
            [n, n],
            [summary["sizes"][n]["S_max_measured"], summary["sizes"][n]["S90_derived"]],
            ":",
            color=C_TRAIN,
            lw=0.6,
        )
    nn = np.array([4, 64])
    ax.plot(nn, 4.0**nn, "--", color="0.55", lw=0.6)
    ax.text(7.4, 4.0**6.4, r"$4^N$", color="0.45", fontsize=FSS)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(3.4, 75)
    ax.set_ylim(0.3, 1e13)
    ax.set_xticks(cn)
    ax.set_xticklabels([str(n) for n in cn])
    ax.minorticks_off()
    ax.set_yticks([1, 1e4, 1e8, 1e12])
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"samples per circuit")
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 0.09), fontsize=FSS, handlelength=1.3
    )
    ax.text(0.03, 0.96, "(a)", transform=ax.transAxes, ha="left", va="top")

    # (b) collapse of every p and depth on S / (d^2 2^{H_2}).
    for n in (4, 6):
        for i, r in enumerate(rows[n]):
            keep = r["x"] >= 1e-3
            bx.plot(
                r["x"][keep],
                r["frac"][keep],
                marker=MK[n],
                ms=1.6,
                lw=0.4,
                color=COL[n],
                alpha=0.75 if n == 4 else 0.95,
                mfc=COL[n] if r["T"] == "4N" else "white",
                mew=0.4,
                label=f"$N={n}$" if i == 0 else None,
            )
    xg = np.logspace(-3, 4, 300)
    bx.plot(xg, master(np.log10(xg), log_x0, a), "k--", lw=0.7, label="fit")
    bx.axhline(0.9, color="0.5", lw=0.6, ls=":")
    bx.set_xscale("log")
    bx.set_xlim(1e-3, 1e4)
    bx.set_xticks([1e-2, 1, 1e2, 1e4])
    bx.set_ylim(-0.05, 1.08)
    bx.set_xlabel(r"$S\,/\,\big(d^2\,2^{H_2(m)}\big)$")
    bx.set_ylabel(r"$R^2_{\rm trained}/R^2(K{=}1)$")
    bx.legend(loc="upper left", title=r"all $p$, $T=2N,4N$", alignment="left")
    bx.text(0.985, 0.04, "(b)", transform=bx.transAxes, ha="right", va="bottom")

    summary["fit"] = {
        "log10_x0": float(log_x0),
        "a": float(a),
        "cov": np.asarray(cov).tolist(),
        "x50": float(10**log_x0),
        "x90": float(x90),
        "points": int(lx.size),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    save_report_figure(fig, args.out / "fig_bound_cost.pdf", png=True)
    (args.out / "fig_bound_cost.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
