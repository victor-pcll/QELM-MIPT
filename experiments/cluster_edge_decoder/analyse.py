#!/usr/bin/env python3
"""Figures of the empirical edge-bit decoding task (issue #459).

Reads ``data/<cut>_N<N>.npz`` written by ``run.py`` and draws

- ``figures/pu0_accuracy.png``: test accuracy on the cut ``p_u = 0`` for
  every ``N``. (a) Ridge on ``vec(M_T)`` against the GF(2) decoder on the
  full record (and the Bayes ceiling); (b) the GF(2) decoder on ``M_T``
  against the full record (what the ``T x N`` grid loses);
- ``figures/pu0_collapse.png``: crossing, collapse and Houdayer-Hartmann
  map of the accuracy reached by an exact decoder on the fine window
  ``p_s`` 0.36-0.64 (the Bayes ceiling, 400 circuits per point; the GF(2)
  decoder lies on it within error), reference ``(1/2, 4/3)``;
- ``figures/vol_accuracy.png``: Bayes accuracy against ``N`` at five points
  of the SPT and volume-law phases;
- ``figures/grid_accuracy.png``: the triangle ``(p_s, p_u)`` for the Ridge,
  the GF(2) decoder and the Bayes ceiling;
- ``figures/summary.json``: every number shown.

    uv run python experiments/cluster_edge_decoder/analyse.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    fit_collapse,
    hh_quality,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG = HERE / "figures"
DARK = "#08306b"
NU = r"$\nu$"
FACTOR = 1.3
LIT = ("self-duality + percolation", 0.5, 0.0, 4 / 3, 0.0)
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}


def blues(n: int) -> list[Any]:
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load(cut: str) -> dict[int, Any]:
    out = {}
    for f in sorted(DATA.glob(f"{cut}_N*.npz")):
        out[int(f.stem.split("_N")[1])] = dict(np.load(f))
    return dict(sorted(out.items()))


def mean_err(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over circuits, its standard error, number of circuits (NaN skipped)."""
    n = np.sum(np.isfinite(a), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(a, axis=0)
        e = np.nanstd(a, axis=0, ddof=1) / np.sqrt(n)
    return m, e, n


def accuracy_figure(runs: dict[int, Any]) -> dict[str, Any]:
    sizes = list(runs)
    cols = blues(len(sizes))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    out: dict[str, Any] = {}
    for col, n in zip(cols, sizes, strict=True):
        d = runs[n]
        p = d["p_s"]
        g, ge, gn = mean_err(d["gf2"])
        r, re, rn = mean_err(d["ridge"])
        m, me, _ = mean_err(d["gf2_mt"])
        bay, _, _ = mean_err(d["bayes"])
        a.plot(p, bay, color=col, lw=2.5, alpha=0.35)
        a.errorbar(p, g, yerr=ge, fmt="o-", color=col, **STYLE)
        a.errorbar(p, r, yerr=re, fmt="s--", color=col, mfc="white", **STYLE)
        b.errorbar(p, g, yerr=ge, fmt="o-", color=col, **STYLE)
        b.errorbar(p, m, yerr=me, fmt="d:", color=col, mfc="white", **STYLE)
        out[str(n)] = {
            "p_s": p.tolist(), "bayes": bay.tolist(), "gf2": g.tolist(),
            "gf2_err": ge.tolist(), "gf2_mt": m.tolist(), "ridge": r.tolist(),
            "ridge_err": re.tolist(),
            "ridge_train": mean_err(d["ridge_train"])[0].tolist(),
            "circuits_gf2": int(gn.max()), "circuits_ridge": int(rn.max()),
            "shots": int(d["shots"]),
        }  # fmt: skip
    for ax in (a, b):
        ax.axhline(0.5, color="0.5", lw=0.7, ls=":")
        ax.axvline(0.5, color="0.35", lw=0.8, ls="--")
        ax.set_xlabel("$p_s$  ($p_u = 0$, $p_t = 1 - p_s$)")
        ax.tick_params(labelsize=9)
    a.set_ylabel("test accuracy (80/20 split, one shot per state)")
    a.set_title("(a) Ridge on vec($M_T$) vs linear decoder over GF(2)", fontsize=10.5)
    b.set_title("(b) GF(2) decoder: full record vs the $T\\times N$ grid $M_T$",
                fontsize=10.5)  # fmt: skip
    handles: list[Any] = [Line2D([], [], color=c, marker="o", ms=3.2, lw=0.9)
                          for c in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    k = "0.3"
    handles += [
        Line2D([], [], color=k, lw=2.5, alpha=0.35),
        Line2D([], [], color=k, marker="o", ms=3.2, lw=0.9),
        Line2D([], [], color=k, marker="s", mfc="white", ms=3.2, lw=0.9, ls="--"),
        Line2D([], [], color=k, marker="d", mfc="white", ms=3.2, lw=0.9, ls=":"),
    ]
    labels += ["Bayes ceiling (exact, per circuit)", "GF(2) decoder, full record",
               "Ridge on vec($M_T$)", "GF(2) decoder on $M_T$"]  # fmt: skip
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle("Edge bit $y = P_{odd}$ of the $Z_2\\times Z_2$ cluster circuit, "
                 "measurement-only cut $p_u = 0$, T = 2N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "pu0_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


Region = tuple[np.ndarray, np.ndarray, np.ndarray, float, float]


def region(
    curves: dict[int, Curve], pc: float, nu: float, qmin: float, n: int = 81
) -> Region:
    hp, hn = 0.05, 0.9
    for _ in range(4):
        pcs = np.linspace(pc - hp, pc + hp, n)
        nus = np.linspace(max(nu - hn, 0.3), nu + hn, n)
        q = np.array([[hh_quality(curves, x, v) for x in pcs] for v in nus])
        qmin = min(qmin, float(np.nanmin(q)))
        inside = q <= FACTOR * qmin
        wp = float(np.ptp(pcs[inside.any(axis=0)])) / 2
        wn = float(np.ptp(nus[inside.any(axis=1)])) / 2
        if wp < 0.8 * hp and wn < 0.8 * hn:
            break
        hp, hn = 1.6 * hp, 1.6 * hn
    return pcs, nus, q, wp, wn


def collapse_figure(runs: dict[int, Any]) -> dict[str, Any]:
    curves: dict[int, Curve] = {}
    gf2: dict[int, Curve] = {}
    for n, d in runs.items():
        m, e, _ = mean_err(d["bayes"])
        curves[n] = (d["p_s"], m, np.maximum(e, 1e-3))
        g, ge, gn = mean_err(d["gf2"])
        if gn.max() > 0:
            gf2[n] = (d["p_s"], g, ge)
    best = fit_collapse(curves, 0.5, 4 / 3, n_boot=0)
    pcs, nus, q, dpc, dnu = region(curves, best.p_c, best.nu, best.quality)
    qmin = float(np.nanmin(q))
    iq = np.unravel_index(np.nanargmin(q), q.shape)
    pc, nu = (best.p_c, best.nu) if best.quality <= qmin else (pcs[iq[1]], nus[iq[0]])
    qmin = min(qmin, best.quality)
    sizes = sorted(curves)
    cols = blues(len(sizes))
    ratios = {"width_ratios": [1, 1, 1.12]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw=ratios)
    ins = a.inset_axes([0.57, 0.08, 0.4, 0.4])
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        if n in gf2:
            gp, gy, ge = gf2[n]
            a.errorbar(gp, gy, yerr=ge, fmt="x", color=col, ms=4, lw=0, elinewidth=0.6)
        mm = np.abs(p - pc) <= 0.035
        ins.errorbar(p[mm], y[mm], yerr=e[mm], fmt="o-", color=col, **STYLE)
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    ins.set_xlim(pc - 0.035, pc + 0.035)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.set_xlabel("$p_s$  ($p_u = 0$)")
    a.set_ylabel("test accuracy of an exact decoder")
    a.set_title("(a) accuracy vs $p_s$: the sizes cross at $p_c$", fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p_s - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel("test accuracy of an exact decoder")
    b.set_title(
        rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})", fontsize=10.5
    )
    vmax = float(np.percentile(q[np.isfinite(q)], 98))
    im = c.pcolormesh(pcs, nus, q, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=vmax), rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    c.plot(LIT[1], LIT[3], "^", ms=6, color="k", mfc="white", zorder=4)
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    q_lit = hh_quality(curves, LIT[1], LIT[3])
    handles: list[Any] = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9)
                          for col in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Line2D([], [], color="0.3", marker="x", ms=4, ls="none"),
        Patch(color="0.6", alpha=0.35),
        Line2D([], [], color=DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        "GF(2) decoder (empirical)",
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.1f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"{LIT[0]}\n$p_c$ = 1/2, {NU} = 4/3 ($Q$ = {q_lit:.1f})",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(
        "Decoding the edge bit $P_{odd}$ of the $Z_2\\times Z_2$ cluster circuit "
        "from one shot: measurement-only cut $p_u = 0$, T = 2N",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(FIG / "pu0_collapse.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    p_all = curves[sizes[0]][0]
    gap = {
        str(n): float(
            np.nanmax(np.abs(np.nanmean(runs[n]["gf2"] - runs[n]["bayes"], axis=0)))
        )
        for n in gf2
    }
    return {
        "observable": "Bayes accuracy (= GF(2) test accuracy)",
        "sizes": sizes,
        "p_range": [float(p_all.min()), float(p_all.max())],
        "circuits": {str(n): int(runs[n]["bayes"].shape[0]) for n in sizes},
        "p_c": float(pc),
        "p_c_err": dpc,
        "nu": float(nu),
        "nu_err": dnu,
        "Q_min": qmin,
        "Q_at_1/2_4/3": q_lit,
        "gf2_minus_bayes_same_circuits_max": gap,
    }


def grid_figure(runs: dict[int, Any]) -> dict[str, Any]:
    keys = [("ridge", "Ridge on vec($M_T$)"), ("gf2", "GF(2) decoder, full record"),
            ("bayes", "Bayes ceiling")]  # fmt: skip
    sizes = list(runs)
    fig, axes = plt.subplots(len(sizes), 3, figsize=(13, 3.9 * len(sizes)),
                             squeeze=False)  # fmt: skip
    out: dict[str, Any] = {}
    for i, n in enumerate(sizes):
        d = runs[n]
        tri = mtri.Triangulation(d["p_s"], d["p_u"])
        out[str(n)] = {"p_s": d["p_s"].tolist(), "p_u": d["p_u"].tolist()}
        for j, (k, name) in enumerate(keys):
            m = mean_err(d[k])[0]
            out[str(n)][k] = m.tolist()
            ax = axes[i, j]
            im = ax.tricontourf(
                tri, m, levels=np.linspace(0.45, 1.0001, 12), cmap="viridis"
            )
            ax.scatter(d["p_s"], d["p_u"], c=m, cmap="viridis", vmin=0.45, vmax=1.0,
                       s=14, edgecolor="w", linewidth=0.3)  # fmt: skip
            ax.set_title(f"{name}, N = {n}", fontsize=10.5)
            ax.set_xlabel("$p_s$")
            ax.set_ylabel("$p_u$")
            ax.set_aspect("equal")
            fig.colorbar(im, ax=ax, label="test accuracy", fraction=0.046)
    fig.suptitle("Edge bit $P_{odd}$ over the triangle $(p_s, p_u)$, T = 2N",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "grid_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


VOL_NAMES = {(0.0, 0.2): "SPT", (0.2, 0.0): "SPT, near volume law",
             (0.5, 0.0): "volume law", (0.6, 0.1): "volume law",
             (0.3, 0.2): "volume law, near trivial"}  # fmt: skip


def vol_figure(runs: dict[int, Any]) -> dict[str, Any]:
    """Bayes accuracy against ``N`` at five points away from ``p_u = 0``."""
    sizes = np.array(list(runs))
    d0 = runs[int(sizes[0])]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    cols = plt.get_cmap("tab10")(np.arange(len(d0["p_u"])))
    out: dict[str, Any] = {"N": sizes.tolist()}
    for i, (u, s) in enumerate(zip(d0["p_u"], d0["p_s"], strict=True)):
        m = np.array([mean_err(runs[int(n)]["bayes"])[0][i] for n in sizes])
        e = np.array([mean_err(runs[int(n)]["bayes"])[1][i] for n in sizes])
        name = VOL_NAMES.get((round(float(u), 2), round(float(s), 2)), "")
        ax.errorbar(sizes, m, yerr=e, fmt="o-", color=cols[i], **STYLE,
                    label=f"$p_u$ = {u:.1f}, $p_s$ = {s:.1f} ({name})")  # fmt: skip
        out[f"pu{u:.1f}_ps{s:.1f}"] = {
            "phase": name,
            "acc": m.tolist(),
            "err": e.tolist(),
        }
    ax.axhline(0.5, color="0.5", lw=0.7, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N")
    ax.set_ylabel("Bayes accuracy of the edge bit (T = 2N)")
    ax.set_title("Edge bit away from $p_u = 0$: accuracy vs N", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "vol_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG.mkdir(exist_ok=True)
    summary: dict[str, Any] = {}
    if runs := load("pu0"):
        summary["pu0"] = accuracy_figure(runs)
    if runs := load("pu0f"):
        summary["pu0f_collapse"] = collapse_figure(runs)
    if runs := load("vol"):
        summary["vol"] = vol_figure(runs)
    if runs := load("grid"):
        summary["grid"] = grid_figure(runs)
    (FIG / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary.get("pu0f_collapse", {}), indent=1))


if __name__ == "__main__":
    main()
