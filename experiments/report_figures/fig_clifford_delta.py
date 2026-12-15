"""Clifford Delta_2 vs p on the homogeneous set (N = 16-512, 18 values of p, the first
1000 circuits of every point, T = 4N); collapse inset on N = 64-512 over p <= 0.18.
Same style as fig_haar_delta / fig_haar_i3."""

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
from common import N_CIRCUITS, fmt, load, out_dir, window  # noqa: E402
from common import fit_hh as fit  # noqa: E402

OUT = out_dir(sys.argv)
STY = dict(ms=2.6, lw=0.8, elinewidth=0.7, capsize=0)
ISTY = dict(ms=1.6, lw=0.6, elinewidth=0.5, capsize=0)
SIZES = [16, 32, 64, 128, 256, 512]
MK = dict(zip(SIZES, "osD^v<"))
COL = dict(zip(SIZES, plt.get_cmap("Blues")(np.linspace(0.35, 0.97, 6))))
FITN, FITW = (64, 128, 256, 512), (0.0, 0.18)


def load_delta(lo=0.0, hi=1.0, sizes=SIZES):
    """Delta_2 on the homogeneous set (1000 circuits per point, same 18 p)."""
    out = {}
    for n, (p, y, e) in window(load("clifford", "delta"), sizes, lo, hi).items():
        k = (e > 0) & (y > 0)
        out[n] = (p[k], y[k], e[k])
    return out


allc = load_delta()
fitc = load_delta(*FITW, sizes=FITN)

fr = json.load(open(os.environ["FITJSON"])) if os.environ.get("FITJSON") else fit(fitc)
print(json.dumps(fr))
fig, ax = plt.subplots(figsize=figsize("column", 0.750))
for n, (p, y, e) in allc.items():
    ax.errorbar(p, y, e, fmt=MK[n] + "-", color=COL[n], label=f"$N={n}$", **STY)
pc, dpc = fr["p_c"], fr["p_c_err"]
ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
ax.axvline(pc, color="0.35", lw=0.7, ls="--")
ax.set_xlabel("$p$")
ax.set_ylabel(r"$\overline{\Delta}_2$")
ax.set_xlim(0.095, 0.245)
ax.set_xticks([0.125, 0.15, 0.175, 0.2, 0.225])
ax.set_yscale("log")
ax.set_ylim(*[float(v) for v in os.environ.get("YLIM", "1e-4,3e3").split(",")])
ax.legend(
    loc=os.environ.get("LEG", "upper right"),
    ncol=int(os.environ.get("NCOL", "1")),
    frameon=False,
    handlelength=1.4,
    labelspacing=0.25,
)
import os  # noqa: E402

INSET = [float(v) for v in os.environ.get("INSET", "0.13,0.17,0.28,0.18").split(",")]
ins = ax.inset_axes(INSET)
ins.set_zorder(5)
for n, (p, y, e) in fitc.items():
    ins.errorbar(
        (p - pc) * n ** (1 / fr["nu"]), y, e, fmt=MK[n] + "-", color=COL[n], **ISTY
    )
ins.set_yscale("log")
ins.axvline(0, color="0.35", lw=0.6, ls="--")
ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=FSS, labelpad=1.5)
ins.tick_params(labelsize=FSS, pad=2, length=2.5)
ins.locator_params(axis="x", nbins=3)
TX = [float(v) for v in os.environ.get("TXT", "0.04,0.96").split(",")]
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
save_report_figure(fig, OUT / "fig_clifford_delta.pdf", png=True)
json.dump(
    dict(
        fr,
        sizes=list(FITN),
        p_window=list(FITW),
        source="pc-nu-no-readout/runs, T=4N",
        circuits_per_point=N_CIRCUITS,
    ),
    open(OUT / "fig_clifford_delta.json", "w"),
    indent=1,
)
