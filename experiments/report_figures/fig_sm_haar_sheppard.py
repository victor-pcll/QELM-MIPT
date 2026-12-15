"""Haar, T = 4N: ratio of the exact one-shot accuracy to Sheppard's formula on the mean
R^2(K=1), E_m[sqrt W] / sqrt(E_m[W]) (O-averaged), N = 4-12, from the Born samples
of Delta_2 on the homogeneous Haar set (i2, 13 values of p, 1000 circuits per
point)."""

import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt

from QELM.utils.plots.report import apply_report_style, figsize, save_report_figure

apply_report_style()
sys.path.insert(0, str(Path(__file__).parent))
from common import REPORT, out_dir, samples  # noqa: E402

OUT = out_dir(sys.argv)
SIZES = [4, 6, 8, 10, 12]
MK = dict(zip(SIZES, "os^Dv"))
COL = dict(zip(SIZES, plt.get_cmap("Blues")(np.linspace(0.38, 0.95, 5))))
STY = dict(ms=2.6, lw=0.8, elinewidth=0.7, capsize=0)
rng = np.random.default_rng(0)
cur = {}
for n, smp in samples("haar", "delta").items():
    rows = []
    for p, d in zip(smp.p, smp.values):
        W = np.clip(2.0 ** (n - d) - 1, 0, None)
        a = np.sqrt(W)
        r = a.mean() / np.sqrt(W.mean())
        bs = [
            (lambda i: a[i].mean() / np.sqrt(W[i].mean()))(
                rng.integers(0, len(W), len(W))
            )
            for _ in range(300)
        ]
        rows.append((p, r, np.std(bs)))
    cur[n] = np.array(rows)
fig, ax = plt.subplots(figsize=figsize("column", 0.62))
for n, r in cur.items():
    ax.errorbar(
        r[:, 0],
        r[:, 1],
        r[:, 2],
        fmt=MK[n] + "-",
        color=COL[n],
        label=f"$N={n}$",
        **STY,
    )
_fr = json.load(open(REPORT / "fig_haar_delta.json"))
pc, dpc = _fr["p_c"], _fr["p_c_err"]  # p_c of fig_haar_delta
ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
ax.axvline(pc, color="0.35", lw=0.7, ls="--")
ax.set_xlabel("$p$")
ax.set_ylabel(r"$\mathbb{E}_m[\sqrt{W}]\,/\sqrt{\mathbb{E}_m[W]}$")
ax.set_xlim(0.095, 0.305)
ax.set_ylim(
    float(os.environ.get("YBOT", "0.966")), float(os.environ.get("YTOP", "1.02"))
)
ax.set_yticks([0.98, 0.99, 1.0])
ax.legend(
    loc=os.environ.get("LEG", "lower right"),
    ncol=int(os.environ.get("NCOL", "2")),
    frameon=False,
    handlelength=1.4,
    labelspacing=0.25,
    columnspacing=0.8,
)
from overlap import check  # noqa: E402

print("ISSUES", check(fig))
print({n: [round(float(v), 3) for v in r[:, 1]] for n, r in cur.items()}, cur[4][:, 0])
save_report_figure(fig, OUT / "fig_sm_haar_sheppard.pdf", png=True)
json.dump(
    {str(n): r.tolist() for n, r in cur.items()},
    open(OUT / "fig_sm_haar_sheppard.json", "w"),
)
