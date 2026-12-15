"""(p_c, nu) of every observable on one map per circuit, Haar (left) and Clifford
(right).

Homogeneous set (#461): 1000 circuits per point, Haar N = 4-12 (i2, 13 p), Clifford
N = 16-512 (18 p). Same runs, same depth T = 4N and same five observables in both
panels (pc-nu-no-readout, #378): Delta_2, R^2(K=1)/R^2_max = (E 2^{N-Delta_2} -
1)/(2^N - 1), G(p) = R^2(4N) - R^2(2N) (paired), S_2(N/2) (subtracted at p_c, Li-
Chen-Fisher form) and I_3 of quarters. Each point: optimum of the exact Houdayer-
Hartmann quality, error bars = projected half-widths of Q <= 1.3 Q_min. Marker fill
colour = Q_min (one shared red log colorbar). No literature values. Run with --plot-
only to redraw from fig_pc_nu_all.json."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from QELM.utils.plots.report import FONT_SIZE_PT as FS  # noqa: F401
from QELM.utils.plots.report import SMALL_FONT_SIZE_PT as FSS  # noqa: F401
from QELM.utils.plots.report import apply_report_style, figsize, save_report_figure

apply_report_style()
sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    N_CIRCUITS,
    fit_hh,
    fmt,
    load,
    load_paired,
    out_dir,
    window,
)

OUT = out_dir(sys.argv[:1])
OBS = ["delta", "r2", "gain", "s_half", "i3"]
LAB = {
    "delta": r"$\Delta_2$",
    "r2": r"$R^2(K{=}1)$",
    "gain": r"$G(p)$",
    "s_half": r"$S_2(N/2)$",
    "i3": r"$I_3$",
}
MK = {"delta": "o", "r2": "s", "gain": "D", "s_half": "^", "i3": "v"}
SZ = {
    "delta": 42,
    "r2": 70,
    "gain": 26,
    "s_half": 46,
    "i3": 46,
}  # G drawn smaller on top of R^2 (they coincide for Clifford)
SUB = {"delta": False, "r2": False, "gain": False, "s_half": True, "i3": False}
# fit sizes and p windows (unchanged from the previous analysis);
# R^2 uses the Delta_2 window, G(p) all p
SET = {
    ("haar", "delta"): ((8, 10, 12), (0.0, 0.22)),
    ("haar", "s_half"): ((8, 10, 12), (0.0, 0.22)),
    ("haar", "i3"): ((8, 12), (0.0, 0.22)),
    ("clifford", "delta"): ((64, 128, 256, 512), (0.0, 0.18)),
    ("clifford", "s_half"): ((64, 128, 256, 512), (0.1, 0.18)),
    ("clifford", "i3"): ((64, 128, 256, 512), (0.15, 0.18)),
}
for m in ["haar", "clifford"]:
    SET[m, "r2"] = SET[m, "delta"]
    SET[m, "gain"] = (SET[m, "delta"][0], (0.0, 1.0))


def r2(d, n):
    return (2.0**-d - 2.0**-n) / (1 - 2.0**-n)


def curves(model, key):
    """Homogeneous set: 1000 circuits per point, same grid at every size."""
    sizes, (lo, hi) = SET[model, key]
    if key == "r2":
        cur = load(model, "delta", r2, sizes=sizes)
    elif key == "gain":
        cur = load_paired(model, "delta", r2, sizes=sizes)
    else:
        cur = load(model, key, sizes=sizes)
    cur = window(cur, sizes, lo, hi)
    out = {}
    for n, (p, y, e) in cur.items():
        k = e > 0
        if key == "delta":
            k &= y > 0
        out[n] = (p[k], y[k], e[k])
    return out


fit = fit_hh

if "--plot-only" in sys.argv:
    RES = json.load(open(OUT / "fig_pc_nu_all.json"))
else:
    RES = {}
    for m in ["haar", "clifford"]:
        RES[m] = {}
        for k in OBS:
            cur = curves(m, k)
            f = fit(cur, SUB[k])
            f.update(
                sizes=sorted(cur),
                p_window=list(SET[m, k][1]),
                T="4N",
                circuits_per_point=N_CIRCUITS,
            )
            RES[m][k] = f
            print(
                m,
                k,
                fmt(f["p_c"], f["p_c_err"]),
                fmt(f["nu"], f["nu_err"]),
                round(f["Q_min"], 2),
                f["sizes"],
                flush=True,
            )
    json.dump(RES, open(OUT / "fig_pc_nu_all.json", "w"), indent=1)

qs = [RES[m][k]["Q_min"] for m in RES for k in OBS]
norm = LogNorm(vmin=min(qs) / 1.3, vmax=max(qs) * 1.3)
cmap = plt.get_cmap("Reds")
fig, axs = plt.subplots(1, 2, figsize=figsize("full", 0.429))
for ax, m, tag in zip(axs, ["haar", "clifford"], ["(a) Haar", "(b) Clifford"]):
    for k in OBS:
        f = RES[m][k]
        ax.errorbar(
            f["p_c"],
            f["nu"],
            xerr=f["p_c_err"],
            yerr=f["nu_err"],
            fmt="none",
            ecolor="0.25",
            elinewidth=0.8,
            capsize=1.8,
            zorder=2,
        )
        ax.scatter(
            f["p_c"],
            f["nu"],
            marker=MK[k],
            s=SZ[k],
            c=[f["Q_min"]],
            cmap=cmap,
            norm=norm,
            edgecolors="k",
            linewidths=0.7,
            zorder=3,
        )
    sz = sorted({n for k in OBS for n in RES[m][k]["sizes"]})
    ax.set_title(tag + rf", $N={sz[0]}$–${sz[-1]}$, $T=4N$", fontsize=FS, loc="left")
    ax.set_xlabel("$p_c$")
    ax.set_ylabel(r"$\nu$")
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.margins(0.12)
h = [
    Line2D([], [], marker=MK[k], ls="", mfc="white", mec="k", ms=5.5, label=LAB[k])
    for k in OBS
]
axs[0].legend(
    handles=h,
    loc="best",
    frameon=True,
    framealpha=0.9,
    edgecolor="none",
    handletextpad=0.3,
    labelspacing=0.3,
)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=list(axs), pad=0.02, fraction=0.035, aspect=25)
cb.set_label(r"$Q_{\min}$ (log scale)")
t = [x for x in [0.5, 1, 2, 5, 10, 20] if norm.vmin <= x <= norm.vmax]
cb.set_ticks(t)
cb.set_ticklabels([f"{x:g}" for x in t])
cb.minorticks_off()
save_report_figure(fig, OUT / "fig_pc_nu_all.pdf", png=True)
