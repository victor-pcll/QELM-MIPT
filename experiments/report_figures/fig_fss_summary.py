"""FSS summaries for the SM, one column-width PDF per circuit, no titles (titles in the
LaTeX subcaptions). fig_pcnu_{haar,clifford}: (p_c, nu) of Delta_2 and I_3 with the
1.3 Q_min half-widths (fig_pc_nu_all.json). fig_qmap_{haar,clifford}: Houdayer-
Hartmann Q/Q_min of Delta_2 around the optimum, contour Q = 1.3 Q_min."""

import json
import math
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).parent))
from QELM.utils.plots.report import SMALL_FONT_SIZE_PT as FSS
from QELM.utils.plots.report import apply_report_style, figsize, save_report_figure

apply_report_style()
from common import REPORT, load, window  # noqa: E402
from overlap import check  # noqa: E402

from QELM.evaluation.finite_size_scaling import hh_quality  # noqa: E402

HERE = REPORT
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
RES = json.load(open(HERE / "fig_pc_nu_all.json"))
DARK = "#08306b"
BL = plt.get_cmap("Blues")
STYLE = {
    "delta": dict(marker="o", color=BL(0.85), label=r"$\Delta_2$"),
    "i3": dict(marker="v", color=BL(0.55), label=r"$I_3$"),
}


def fmt(v, e):
    k = max(0, -int(math.floor(math.log10(e))))
    k += 1 if round(e * 10**k) < 3 else 0
    return f"{v:.{k}f}({round(e * 10**k)})"


OUT.mkdir(parents=True, exist_ok=True)
# ---- (p_c, nu) maps
for m in ["haar", "clifford"]:
    fig, ax = plt.subplots(figsize=figsize("column", 0.75))
    for k in ["delta", "i3"]:
        f = RES[m][k]
        st = STYLE[k]
        ax.errorbar(
            f["p_c"],
            f["nu"],
            xerr=f["p_c_err"],
            yerr=f["nu_err"],
            fmt=st["marker"],
            color=st["color"],
            mec="k",
            mew=0.6,
            ms=5,
            ecolor=st["color"],
            elinewidth=1.0,
            capsize=2.5,
            label=st["label"] + f", $N={f['sizes'][0]}$–${f['sizes'][-1]}$"
            if k == "delta"
            else st["label"] + f", $N={','.join(map(str, f['sizes']))}$"
            if m == "haar"
            else st["label"] + f", $N={f['sizes'][0]}$–${f['sizes'][-1]}$",
        )
    ax.set_xlabel("$p_c$")
    ax.set_ylabel(r"$\nu$")
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.locator_params(axis="x", nbins=4)
    ax.margins(x=0.25, y=0.25)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    ax.legend(
        loc="upper center", ncol=1, frameon=False, handletextpad=0.4, labelspacing=0.3
    )
    print(m, "pcnu ISSUES", check(fig))
    save_report_figure(fig, OUT / f"fig_pcnu_{m}.pdf", png=True)
    plt.close(fig)


# ---- Q maps of Delta_2
def load_delta(model, lo, hi, sizes):
    """Delta_2 on the homogeneous set (1000 circuits per point, same grid of p)."""
    out = {}
    for n, (p, y, e) in window(
        load(model, "delta", sizes=sizes), sizes, lo, hi
    ).items():
        k = (e > 0) & (y > 0)
        out[n] = (p[k], y[k], e[k])
    return out


norm = LogNorm(vmin=1.0, vmax=10.0)
for m in ["haar", "clifford"]:
    r = RES[m]["delta"]
    c = load_delta(m, *r["p_window"], r["sizes"])
    pc, nu, q0 = r["p_c"], r["nu"], r["Q_min"]
    pcs = np.linspace(pc - 3.5 * r["p_c_err"], pc + 3.5 * r["p_c_err"], 101)
    nus = np.linspace(nu - 3.5 * r["nu_err"], nu + 3.5 * r["nu_err"], 101)
    Q = np.array([[hh_quality(c, a, b, False) for a in pcs] for b in nus])
    fig, ax = plt.subplots(figsize=figsize("column", 0.75))
    mm = ax.pcolormesh(
        pcs, nus, Q / q0, cmap="Reds", norm=norm, shading="auto", rasterized=True
    )
    ax.contour(pcs, nus, Q / q0, levels=[1.3], colors="k", linewidths=0.9)
    ax.errorbar(
        pc,
        nu,
        xerr=r["p_c_err"],
        yerr=r["nu_err"],
        fmt="o",
        color=DARK,
        mec="white",
        mew=0.6,
        ms=4,
        elinewidth=0.9,
        capsize=1.5,
    )
    ax.text(
        0.04,
        0.96,
        rf"$p_c={fmt(pc, r['p_c_err'])}$"
        + "\n"
        + rf"$\nu={fmt(nu, r['nu_err'])}$, $Q_{{\min}}={q0:.1f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FSS,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85),
    )
    ax.set_xlim(pcs[0], pcs[-1])
    ax.set_ylim(nus[0], nus[-1])
    ax.set_xlabel("$p_c$")
    ax.set_ylabel(r"$\nu$")
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.locator_params(axis="x", nbins=4)
    cb = fig.colorbar(mm, ax=ax, extend="max", pad=0.03, fraction=0.06, aspect=20)
    cb.set_label(r"$Q/Q_{\min}$")
    cb.set_ticks([1, 1.3, 2, 3, 5, 10])
    cb.set_ticklabels(["1", "1.3", "2", "3", "5", "10"])
    cb.minorticks_off()
    cb.ax.axhline(1.3, color="k", lw=0.9)
    print(m, "qmap ISSUES", check(fig))
    save_report_figure(fig, OUT / f"fig_qmap_{m}.pdf", png=True)
    plt.close(fig)
