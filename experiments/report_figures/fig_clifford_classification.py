"""Clifford one-shot sign classification: normalised advantage A(4N) = E
sqrt(W)/sqrt(2^N-1) vs p, N = 16-512, from the samples of Delta_2 in pc-nu-no-
readout/runs, first 1000 circuits of every point (same circuits as fig_clifford_i3).
Inset: collapse of G_acc = A(4N) - A(2N) (paired over circuits) on N = 64-512 over
0.14 <= p <= 0.18."""

import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt

from QELM.utils.plots.report import SMALL_FONT_SIZE_PT as FSS
from QELM.utils.plots.report import apply_report_style, figsize, save_report_figure

apply_report_style()
sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    N_CIRCUITS,
    fit,
    fmt,
    load,
    load_paired,
    out_dir,
    window,
)

OUT = out_dir(sys.argv)
SIZES = [16, 32, 64, 128, 256, 512]
FITN, FITW = (64, 128, 256, 512), (0.14, 0.18)
STY = dict(ms=2.4, lw=0.8, elinewidth=0.7, capsize=0)
ISTY = dict(ms=1.6, lw=0.6, elinewidth=0.5, capsize=0)
MK = dict(zip(SIZES, "osD^v<"))
COL = dict(zip(SIZES, plt.get_cmap("Blues")(np.linspace(0.35, 0.97, 6))))


def A(n, d):
    d = np.asarray(d, float)
    return np.sqrt(np.clip((2.0 ** (n - d) - 1) / (2.0**n - 1), 0, None))


def A_score(d, n):
    return A(n, d)


def curves(kind, lo=0.0, hi=1.0, sizes=SIZES):
    """A(4N) or G_acc = A(4N) - A(2N) (paired) on the homogeneous set."""
    cur = (
        load("clifford", "delta", A_score, sizes=sizes)
        if kind == "A"
        else load_paired("clifford", "delta", A_score, sizes=sizes)
    )
    out = {}
    for n, (p, y, e) in window(cur, sizes, lo, hi).items():
        k = np.ones_like(p, bool) if kind == "A" else e > 0
        out[n] = (p[k], y[k], e[k])
    return out


allc = curves("A")
gc = curves("G", *FITW, FITN)
fr = json.load(open(os.environ["FITJSON"])) if os.environ.get("FITJSON") else fit(gc)
print(json.dumps(fr))
YTOP = float(os.environ.get("YTOP", "1.45"))
BANDTOP = 1.08
fig, ax = plt.subplots(figsize=figsize("column", 0.750))
for n, (p, y, e) in allc.items():
    ax.errorbar(p, y, e, fmt=MK[n] + "-", color=COL[n], label=f"$N={n}$", **STY)
pc, dpc = fr["p_c"], fr["p_c_err"]
YB = -0.04
bt = (BANDTOP - YB) / (YTOP - YB)
ax.axvspan(pc - dpc, pc + dpc, ymax=bt, color="0.6", alpha=0.35, lw=0)
ax.axvline(pc, ymax=bt, color="0.35", lw=0.7, ls="--")
ax.set_xlabel("$p$")
ax.set_ylabel(r"$\tilde A=\pi(2^N{+}1)\,[\mathrm{Acc}-\tfrac12]$")
ax.set_xlim(0.095, 0.245)
ax.set_ylim(YB, YTOP)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(
    loc="upper center",
    ncol=3,
    frameon=False,
    handlelength=1.4,
    labelspacing=0.25,
    columnspacing=0.9,
)
INSET = [float(v) for v in os.environ.get("INSET", "0.6,0.17,0.37,0.34").split(",")]
ins = ax.inset_axes(INSET)
ins.set_zorder(5)
for n, (p, y, e) in gc.items():
    ins.errorbar(
        (p - pc) * n ** (1 / fr["nu"]), y, e, fmt=MK[n] + "-", color=COL[n], **ISTY
    )
ins.axvline(0, color="0.35", lw=0.6, ls="--")
ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=FSS, labelpad=1.5)
ins.set_ylabel(r"$G_{\mathrm{acc}}$", fontsize=FSS, labelpad=1.5)
ins.tick_params(labelsize=FSS, pad=2, length=2.5)
ins.set_xlim(-3.2, 2.2)
ins.set_xticks([-2, 0, 2])
ins.locator_params(axis="y", nbins=3)
TX = [float(v) for v in os.environ.get("TXT", "0.04,0.72").split(",")]
ax.text(
    TX[0],
    TX[1],
    rf"$p_c={fmt(pc, dpc)}$" + "\n" + rf"$\nu={fmt(fr['nu'], fr['nu_err'])}$",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=FSS,
)
from overlap import check  # noqa: E402

print("ISSUES", check(fig))
save_report_figure(fig, OUT / "fig_clifford_classification.pdf", png=True)
json.dump(
    dict(
        fr,
        sizes=list(FITN),
        p_window=list(FITW),
        observable="G_acc = A(4N) - A(2N)",
        source="pc-nu-no-readout/runs, T=2N,4N",
        circuits_per_point=N_CIRCUITS,
    ),
    open(OUT / "fig_clifford_classification.json", "w"),
    indent=1,
)
