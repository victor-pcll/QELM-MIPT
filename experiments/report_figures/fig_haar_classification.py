"""Haar one-shot sign classification: A(4N) = pi(2^N+1)(Acc-1/2) =
E sqrt(W)/sqrt(2^N-1) vs p on the homogeneous set (N = 4-12, 13 values of p,
1000 circuits per point, T = 4N); collapse inset on N = 8, 10, 12 over p <= 0.22."""

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import N_CIRCUITS, fit, fmt, load, out_dir, window  # noqa: E402
from overlap import check  # noqa: E402

from QELM.utils.plots.report import SMALL_FONT_SIZE_PT as FSS  # noqa: E402
from QELM.utils.plots.report import (  # noqa: E402
    apply_report_style,
    figsize,
    save_report_figure,
)

apply_report_style()
OUT = out_dir(sys.argv)
STY = dict(ms=2.6, lw=0.8, elinewidth=0.7, capsize=0)
ISTY = dict(ms=1.6, lw=0.6, elinewidth=0.5, capsize=0)
MK = {4: "o", 6: "s", 8: "^", 10: "D", 12: "v"}
COL = dict(zip([4, 6, 8, 10, 12], plt.get_cmap("Blues")(np.linspace(0.38, 0.95, 5))))
FITN, FITW = (8, 10, 12), (0.0, 0.22)


def score(delta, n):
    """Normalised one-shot advantage of one record, from Delta_2."""
    w = np.clip((2.0 ** (n - delta) - 1) / (2.0**n - 1), 0, None)
    return np.sqrt(w)


allc = load("haar", "delta", score)
fitc = window(allc, FITN, *FITW)
fr = json.load(open(os.environ["FITJSON"])) if os.environ.get("FITJSON") else fit(fitc)
print(json.dumps(fr))
fig, ax = plt.subplots(figsize=figsize("column", 0.750))
for n, (p, y, e) in allc.items():
    ax.errorbar(p, y, e, fmt=MK[n] + "-", color=COL[n], label=f"$N={n}$", **STY)
pc, dpc = fr["p_c"], fr["p_c_err"]
ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
ax.axvline(pc, color="0.35", lw=0.7, ls="--")
ax.set_yticks([0.6, 0.8, 1.0])
ax.set_xlabel("$p$")
ax.set_ylabel(r"$\tilde A$")
ax.set_xlim(0.095, 0.305)
ax.set_ylim(float(os.environ.get("YBOT", "0.45")), float(os.environ.get("YTOP", "1.3")))
ax.legend(
    loc=os.environ.get("LEG", "upper left"),
    ncol=int(os.environ.get("NCOL", "1")),
    columnspacing=0.8,
    frameon=False,
    handlelength=1.4,
    labelspacing=0.25,
)
INSET = [float(v) for v in os.environ.get("INSET", "0.55,0.2,0.42,0.27").split(",")]
ins = ax.inset_axes(INSET)
ins.set_zorder(5)
for n, (p, y, e) in fitc.items():
    x = (p - pc) * n ** (1 / fr["nu"])
    ins.errorbar(x, y, e, fmt=MK[n] + "-", color=COL[n], **ISTY)
ins.axvline(0, color="0.35", lw=0.6, ls="--")
ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=FSS, labelpad=1.5)
ins.tick_params(labelsize=FSS, pad=2, length=2.5)
ins.set_xticks([-0.2, 0, 0.2])
TX = [float(v) for v in os.environ.get("TXT", "0.96,0.96").split(",")]
txt = rf"$p_c={fmt(pc, dpc)}$" + "\n" + rf"$\nu={fmt(fr['nu'], fr['nu_err'])}$"
ax.text(*TX, txt, transform=ax.transAxes, ha="right", va="top", fontsize=FSS)
print("ISSUES", check(fig))
save_report_figure(fig, OUT / "fig_haar_classification.pdf", png=True)
meta = dict(
    fr,
    sizes=list(FITN),
    p_window=list(FITW),
    source="pc-nu-no-readout/i2, T=4N",
    circuits_per_point=N_CIRCUITS,
    plotted_sizes=list(allc),
)
json.dump(meta, open(OUT / "fig_haar_classification.json", "w"), indent=1)
