"""Clifford I3 vs p, collapse inset (same style as fig_haar_delta)."""

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from common import REPORT, fmt, load, out_dir, window  # noqa: E402

from QELM.utils.plots.report import FONT_SIZE_PT as FS  # noqa: F401
from QELM.utils.plots.report import SMALL_FONT_SIZE_PT as FSS  # noqa: F401
from QELM.utils.plots.report import apply_report_style, figsize, save_report_figure

apply_report_style()
sys.path.insert(0, str(Path(__file__).parent))
OUT = out_dir(sys.argv)
MK = ["o", "s", "^", "D", "v", "p", "h", "<", ">"]
STY = dict(ms=2.6, lw=0.8, elinewidth=0.7, capsize=0)
h = json.load(open(REPORT / "fig_pc_nu_all.json"))["clifford"][
    "i3"
]  # current fit, full runs
pc, nu = h["p_c"], h["nu"]


def load_i3(lo, hi, sizes=None):
    """I_3 on the homogeneous set (1000 circuits per point, same grid of p)."""
    sz = sizes if sizes is not None else None
    cur = load("clifford", "i3", sizes=sz)
    return window(cur, sz or cur.keys(), lo, hi)


allc = load_i3(0, 1)
fitc = window(allc, h["sizes"], *h["p_window"])
cols = dict(
    zip([16, 32, 64, 128, 256, 512], plt.get_cmap("Blues")(np.linspace(0.35, 0.97, 6)))
)  # as fig_clifford_delta
import os  # noqa: E402

INSET = [float(v) for v in os.environ.get("INSET", "0.12,0.66,0.28,0.3").split(",")]
YTOP = float(os.environ.get("YTOP", "1.2"))
fig, ax = plt.subplots(figsize=figsize("column", 0.750))
mk = dict(zip([16, 32, 64, 128, 256, 512], "osD^v<"))
for n, (p, y, e) in allc.items():
    ax.errorbar(p, y, e, fmt=mk[n] + "-", color=cols[n], label=f"$N={n}$", **STY)
ax.axvspan(pc - h["p_c_err"], pc + h["p_c_err"], color="0.6", alpha=0.35, lw=0)
ax.axvline(pc, color="0.35", lw=0.7, ls="--")
ax.set_xlabel("$p$")
ax.set_ylabel(r"$\overline{I}_3$")
ax.set_xlim(0.095, 0.245)
ax.set_xticks([0.125, 0.15, 0.175, 0.2, 0.225])
ax.set_ylim(-1.95, YTOP)
ax.set_yticks([-1.5, -1, -0.5, 0])
ax.legend(loc="lower right", frameon=False, handlelength=1.4, labelspacing=0.25)
ins = ax.inset_axes(INSET)
ins.set_zorder(5)
for n, (p, y, e) in fitc.items():
    ins.errorbar(
        (p - pc) * n ** (1 / nu),
        y,
        e,
        fmt=mk[n] + "-",
        color=cols[n],
        ms=1.6,
        lw=0.6,
        elinewidth=0.5,
        capsize=0,
    )
ins.axvline(0, color="0.35", lw=0.6, ls="--")
ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=FSS, labelpad=1.5)
ins.tick_params(labelsize=FSS, pad=1.5, length=2.5)
ins.set_xticks([-1, 0, 1, 2])
ins.set_xlim(-2.3, 2.4)
ins.set_yticks([-1.5, -0.5])
ins.set_yticklabels(["$-1.5$", "$-0.5$"])
ax.text(
    0.97,
    0.95,
    rf"$p_c={fmt(pc, h['p_c_err'])}$" + "\n" + rf"$\nu={fmt(nu, h['nu_err'])}$",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=FSS,
)
from overlap import check  # noqa: E402

print("ISSUES", check(fig))
save_report_figure(fig, OUT / "fig_clifford_i3.pdf", png=True)
print(list(allc), list(fitc), h["p_window"])
