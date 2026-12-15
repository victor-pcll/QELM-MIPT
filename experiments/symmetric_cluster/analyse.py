#!/usr/bin/env python3
"""Analysis of the three-phase symmetric cluster circuit (SPT, volume law, trivial).

Reads ``outputs/symmetric_cluster/<cut>_N<N>.npz`` (``run.py``) and writes, in
``figures/``:

- ``ps0_delta_collapse.png``: ``p_s = 0``, ``Delta`` at ``T = 2N`` against
  ``p_u`` (SPT -> volume law), crossing, collapse, ``Q`` map;
- ``pt0_delta_collapse.png``, ``pt0_i2_collapse.png``: ``p_t = 0``,
  ``Delta`` and ``I_2(L:R)`` against ``p_u`` (trivial -> volume law);
- ``cuts.png``: the three cuts side by side, ``Delta / N`` and ``I_2(L:R)``;
- ``triangle.png``: ``Delta / N`` and ``I_2(L:R)`` on the triangle
  ``(p_u, p_s, p_t)`` and the phase read from both;
- ``summary.json``: every number quoted in the README.

Errors: standard error over circuits; points with a zero error bar are left
out of the collapses.

    uv run python experiments/symmetric_cluster/analyse.py
"""

from __future__ import annotations

import argparse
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
from scipy.optimize import minimize  # noqa: E402

from QELM.evaluation.finite_size_scaling import Curve, hh_quality  # noqa: E402

HERE = Path(__file__).resolve().parent
DARK = "#08306b"
NU = r"$\nu$"
FACTOR = 1.3
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
CUT_TITLES = {
    "ps0": r"$p_s = 0$ (SPT $\to$ volume law)",
    "pt0": r"$p_t = 0$ (trivial $\to$ volume law)",
    "pu03": r"$p_u = 0.3$",
}


def blues(n: int) -> list[Any]:
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load(folder: Path, cut: str) -> dict[int, dict[str, np.ndarray]]:
    out = {}
    for f in folder.glob(f"{cut}_N*.npz"):
        d = np.load(f)
        out[int(f.stem.split("_N")[1])] = {x: d[x] for x in d.files}
    return dict(sorted(out.items()))


def at_depth(d: dict[str, np.ndarray], n: int, ratio: int) -> int:
    return int(np.flatnonzero(d["depths"] == ratio * n)[0])


def mean_sem(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])


def observable(d: dict[str, np.ndarray], n: int, what: str, ratio: int = 2):
    j = at_depth(d, n, ratio)
    if what == "delta":
        return mean_sem(d["delta"][:, :, j])
    if what == "delta_n":
        return mean_sem(d["delta"][:, :, j] / n)
    if what == "r2_bulk":
        return mean_sem(2.0 ** -d["delta"][:, :, j].astype(float))
    k = d["k"][:, :, j].astype(float)
    return mean_sem(k[..., 2] - k[..., 0] - k[..., 1])


def curves_of(
    data: dict[int, dict[str, np.ndarray]], what: str, axis: str, ratio: int = 2
) -> dict[int, Curve]:
    out: dict[int, Curve] = {}
    for n, d in data.items():
        y, e = observable(d, n, what, ratio)
        out[n] = (d[axis].astype(float), y, e)
    return out


def drop_exact(curves: dict[int, Curve]) -> dict[int, Curve]:
    return {n: (p[e > 0], y[e > 0], e[e > 0]) for n, (p, y, e) in curves.items()}


def window(curves: dict[int, Curve], lo: float, hi: float) -> dict[int, Curve]:
    out = {}
    for n, (p, y, e) in curves.items():
        m = (p >= lo - 1e-9) & (p <= hi + 1e-9)
        out[n] = (p[m], y[m], e[m])
    return out


def fit(
    curves: dict[int, Curve], box: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    pcs, nus = np.linspace(box[0], box[1], 41), np.linspace(box[2], box[3], 35)
    q = np.array([[hh_quality(curves, a, b) for b in nus] for a in pcs])
    i, j = np.unravel_index(int(np.argmin(q)), q.shape)
    res = minimize(
        lambda v: hh_quality(curves, float(v[0]), float(v[1])),
        [pcs[i], nus[j]],
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-6},
    )
    return float(res.x[0]), float(res.x[1]), float(res.fun)


def region(
    curves: dict[int, Curve], best: tuple[float, float, float]
) -> tuple[float, float, bool]:
    """Projected half-widths of ``Q <= 1.3 Q_min`` (grid refined)."""
    half, n = (0.03, 0.6), 51
    wp = wn = 0.0
    touches = False
    for _ in range(4):
        pcs = np.linspace(best[0] - half[0], best[0] + half[0], n)
        nus = np.linspace(max(best[1] - half[1], 0.2), best[1] + half[1], n)
        q = np.array([[hh_quality(curves, a, b) for b in nus] for a in pcs])
        ii, jj = np.nonzero(q <= FACTOR * best[2])
        wp = float(np.ptp(pcs[ii]) / 2) if len(ii) else 0.0
        wn = float(np.ptp(nus[jj]) / 2) if len(jj) else 0.0
        touches = bool(
            len(ii) and (ii.min() == 0 or ii.max() == n - 1 or jj.max() == n - 1)
        )
        if touches:
            half = (half[0] * 2, half[1] * 2)
        elif wp < half[0] / 6 or wn < half[1] / 6:
            half = (max(3 * wp, 4 * half[0] / n), max(3 * wn, 4 * half[1] / n))
        else:
            break
    return wp, wn, touches


def collapse_figure(
    all_curves: dict[int, Curve],
    xname: str,
    ylabel: str,
    title_a: str,
    suptitle: str,
    name: str,
    out: Path,
    box: tuple[float, float, float, float],
    lit: tuple[str, float, float] | None = None,
    fit_window: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Crossing, collapse and ``Q(p_c, nu)`` map (qelm-collapse-figure-style)."""
    curves = drop_exact(all_curves)
    if fit_window is not None:
        curves = window(curves, *fit_window)
    best = fit(curves, box)
    pc, nu, qmin = best
    dpc, dnu, touches = region(curves, best)
    q_lit = hh_quality(curves, lit[1], lit[2]) if lit else None
    sizes = sorted(all_curves)
    cols = blues(len(sizes))
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = all_curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    a.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
    a.axvline(pc, color="0.35", lw=0.8, ls="--")
    if lit:
        a.axvline(lit[1], color="k", lw=0.6, ls=":")
    a.set_xlabel(f"${xname}$" + ("  (dotted: literature)" if lit else ""))
    a.set_ylabel(ylabel)
    a.set_title(title_a, fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(
        rf"$x = ({xname} - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}"
    )
    b.set_ylabel(ylabel)
    b.set_title(rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})",
                fontsize=10.5)  # fmt: skip
    hp = max(4 * dpc, 1.3 * abs(lit[1] - pc) if lit else 0.0, 0.006)
    hn = max(4 * dnu, 1.3 * abs(lit[2] - nu) if lit else 0.0, 0.2)
    pcs = np.linspace(pc - hp, pc + hp, 81)
    nus = np.linspace(max(nu - hn, 0.3), nu + hn, 81)
    q = np.array([[hh_quality(curves, x, v) for x in pcs] for v in nus])
    vmax = float(np.percentile(q[np.isfinite(q)], 98))
    im = c.pcolormesh(pcs, nus, q, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=max(vmax, 1.01 * qmin)),
                      rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    if lit:
        c.plot(lit[1], lit[2], "^", ms=6, color="k", mfc="white", zorder=4)
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    handles: list[Any] = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9)
                          for col in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Patch(color="0.6", alpha=0.35),
        Line2D([], [], color=DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.1f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
    ]
    if lit:
        handles.append(
            Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none")
        )
        labels.append(f"{lit[0]}\n$p_c$ = {lit[1]}, {NU} = {lit[2]:.2f}"
                      f" ($Q$ = {q_lit:.1f})")  # fmt: skip
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"file": f"{name}.png", "sizes": sizes, "p_c": pc, "p_c_err": dpc,
            "nu": nu, "nu_err": dnu, "Q_min": qmin, "Q_literature": q_lit,
            "region_touches_grid_edge": touches, "fit_window": fit_window,
            "points_per_N": {n: int(len(c[0])) for n, c in curves.items()}}  # fmt: skip


def peaks(curves: dict[int, Curve]) -> dict[int, list[float]]:
    """Position and height of the maximum (parabola through the 5 top points)."""
    out = {}
    for n, (p, y, _) in curves.items():
        i = int(np.argmax(y))
        sl = slice(max(i - 2, 0), min(i + 3, len(p)))
        a2, a1, a0 = np.polyfit(p[sl], y[sl], 2)
        pm = float(-a1 / (2 * a2)) if a2 < 0 else float(p[i])
        if not p[sl].min() <= pm <= p[sl].max():
            pm = float(p[i])  # vertex outside the fitted points: keep the maximum
        out[n] = [pm, float(np.polyval([a2, a1, a0], pm))]
    return out


def score_gain(d: dict[str, np.ndarray], n: int, what: str):
    """``R^2(K = 1)`` at ``T = 2N`` or the depth gain ``G`` between 2N and 4N.

    Edge: ``R^2_LR ∝ E[W_LR] / 15``, ``G = E[2^{k_LR - 2}](4N) - (2N)``.
    Bulk: ``R^2 ∝ E[2^{-Delta}]`` (#407, #438), ``G = E[2^{-Delta}](4N) - (2N)``.
    """
    j2 = at_depth(d, n, 2)
    k = d["k"].astype(float)
    if what == "r2_edge":
        return mean_sem((2.0 ** k[:, :, j2, 2] - 1.0) / 15.0)
    if what == "r2_bulk":
        return mean_sem(2.0 ** -d["delta"][:, :, j2].astype(float))
    j4 = at_depth(d, n, 4)
    if what == "g_edge":
        return mean_sem(2.0 ** (k[:, :, j4, 2] - 2) - 2.0 ** (k[:, :, j2, 2] - 2))
    dl = d["delta"].astype(float)
    return mean_sem(2.0 ** -dl[:, :, j4] - 2.0 ** -dl[:, :, j2])


def scores_figure(
    data: dict[str, dict[int, dict[str, np.ndarray]]], out: Path
) -> dict[str, Any]:
    """R^2(K = 1) and G, edge and bulk, along the three cuts."""
    rows = [
        ("r2_edge", r"edge $R^2_{LR}(K{=}1) \propto E[W_{LR}]/15$, $T = 2N$"),
        ("r2_bulk", r"bulk $R^2(K{=}1) \propto E[2^{-\Delta}]$, $T = 2N$"),
        ("g_edge", r"edge $G = E[2^{k_{LR}-2}]_{4N} - E[\cdot]_{2N}$"),
        ("g_bulk", r"bulk $G = E[2^{-\Delta}]_{4N} - E[\cdot]_{2N}$"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(16, 14), sharey="row")
    summary: dict[str, Any] = {}
    for ci, cut in enumerate(("ps0", "pt0", "pu03")):
        dd = data[cut]
        if not dd:
            continue
        axis = "p_s" if cut == "pu03" else "p_u"
        cols = blues(len(dd))
        for ri, (what, label) in enumerate(rows):
            ax = axes[ri, ci]
            for col, (n, d) in zip(cols, dd.items(), strict=True):
                y, e = score_gain(d, n, what)
                ax.errorbar(d[axis], y, yerr=e, fmt="o-", color=col,
                            label=f"N = {n}", **STYLE)  # fmt: skip
                if what.startswith("g_"):
                    i = int(np.argmax(y))
                    summary.setdefault(f"{cut}_{what}_max", {})[n] = [
                        float(d[axis][i]), float(y[i])]  # fmt: skip
            if ci == 0:
                ax.set_ylabel(label, fontsize=9.5)
        axes[0, ci].set_title(CUT_TITLES[cut], fontsize=10.5)
        axes[-1, ci].set_xlabel(f"${axis}$")
    for ax, x in zip(axes[:, 0], [0.355] * 4, strict=True):
        ax.axvline(x, color="k", lw=0.6, ls=":")
    for ax in axes[:, 1]:
        ax.axvline(0.663, color="k", lw=0.6, ls=":")
    for ax in axes[:, 2]:
        ax.axvline(0.102, color="k", lw=0.6, ls=":")
        ax.axvline(0.366, color="k", lw=0.6, ls=":")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("Symmetric cluster circuit: one-shot scores $R^2(K = 1)$ and depth "
                 "gains $G$, edge and bulk (dotted: Lavasani et al.)",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "scores_gains.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary


def cuts_figure(
    data: dict[str, dict[int, dict[str, np.ndarray]]],
    out: Path,
    name: str = "cuts.png",
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), sharey="row")
    for col_i, cut in enumerate(("ps0", "pt0", "pu03")):
        dd = data[cut]
        if not dd:
            continue
        axis = "p_s" if cut == "pu03" else "p_u"
        cols = blues(len(dd))
        for col, (n, d) in zip(cols, dd.items(), strict=True):
            for row, what in enumerate(("delta_n", "i2")):
                y, e = observable(d, n, what)
                axes[row, col_i].errorbar(d[axis], y, yerr=e, fmt="o-", color=col,
                                          label=f"N = {n}", **STYLE)  # fmt: skip
        axes[0, col_i].set_title(CUT_TITLES[cut], fontsize=10.5)
        axes[1, col_i].set_xlabel(f"${axis}$")
    axes[0, 0].set_ylabel(r"bulk $\Delta / N$ at $T = 2N$")
    axes[1, 0].set_ylabel(r"edge $I_2(L:R)$ at $T = 2N$ (bits)")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("Symmetric cluster circuit: bulk and edge probes along three cuts",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def triangle_figure(
    grid: dict[int, dict[str, np.ndarray]], out: Path
) -> dict[str, Any]:
    """Maps on the right triangle ``p_s`` (horizontal), ``p_u`` (vertical).

    Phase read from the two largest sizes ``N_1 < N_2``: volume law where
    ``Delta`` grows with ``N`` (``Delta(N_2) / Delta(N_1) > 1.4`` and
    ``Delta(N_2) > 3`` bits); otherwise trivial where ``I_2(L:R) > 1`` and SPT
    where ``I_2 <= 1``.
    """
    if not grid:
        return {}
    sizes = sorted(grid)
    n = sizes[-1]
    d = grid[n]
    pu, ps = d["p_u"], d["p_s"]
    x, y = ps, pu
    dn, _ = observable(d, n, "delta_n")
    i2, _ = observable(d, n, "i2")
    delta = dn * n
    if len(sizes) > 1:
        d1, _ = observable(grid[sizes[-2]], sizes[-2], "delta")
        ratio = delta / np.maximum(d1, 1e-9)
        vol = (ratio > 1.4) & (delta > 3)
    else:
        ratio = np.full_like(delta, np.nan)
        vol = delta > 0.1 * n
    phase = np.where(vol, 1, np.where(i2 > 1.0, 2, 0))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    specs = [
        (dn, "viridis", rf"bulk $\Delta / N$ (N = {n}, T = 2N)"),
        (i2, "magma", rf"edge $I_2(L:R)$ (N = {n}, T = 2N)"),
        (phase, plt.get_cmap("Set2", 3), "phase: 0 SPT, 1 volume law, 2 trivial"),
    ]
    for ax, (val, cmap, title) in zip(axes, specs, strict=True):
        sc = ax.scatter(x, y, c=val, cmap=cmap, s=70, marker="s")
        fig.colorbar(sc, ax=ax, shrink=0.8)
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=0.6)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_aspect("equal")
        ax.set_xlabel("$p_s$")
        ax.set_ylabel("$p_u$")
        ax.text(0.97, 0.9, "$p_t = 1 - p_u - p_s$", ha="right", fontsize=9)
        ax.set_title(title, fontsize=10.5)
    fig.suptitle("Phase diagram of the symmetric cluster circuit from the QELM "
                 f"probes (N = {sizes[-2] if len(sizes) > 1 else n} and {n})",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "triangle.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"N": sizes, "p_u": pu.tolist(), "p_s": ps.tolist(),
            "delta_n": dn.tolist(), "delta_ratio": ratio.tolist(),
            "i2": i2.tolist(), "phase": phase.tolist()}  # fmt: skip


def learnability_triangle(
    grid: dict[int, dict[str, np.ndarray]],
    grid_g: dict[int, dict[str, np.ndarray]],
    out: Path,
    bounds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Triangle maps from the learnability scores only, at the largest ``N``.

    ``R^2(K = 1)`` at ``T = 2N``: edge ``R^2_LR ∝ E[W_LR] / 15`` and bulk
    ``R^2 ∝ E[2^{-Delta}]``. The bulk score has three plateaus: 1 (trivial,
    nothing hidden), 1/4 (SPT, the two edge bits hidden) and 0 (volume law).
    Phase: trivial where ``R^2 > 1/2``, volume law where ``R^2 < 1/8``, SPT
    in between (the geometric midpoints between the plateaus). With 4N runs
    (``grid_g``) a second figure maps the depth gains ``G`` (2N to 4N).
    """
    res: dict[str, Any] = {}
    if not grid:
        return res
    n = max(grid)
    d = grid[n]
    ps, pu = d["p_s"], d["p_u"]
    r2e, _ = score_gain(d, n, "r2_edge")
    r2b, _ = score_gain(d, n, "r2_bulk")
    phase = np.where(r2b > 0.5, 2, np.where(r2b < 0.125, 1, 0))
    res = {"N": n, "p_u": pu.tolist(), "p_s": ps.tolist(),
           "r2_edge": r2e.tolist(), "r2_bulk": r2b.tolist(),
           "phase": phase.tolist()}  # fmt: skip

    def panel(
        ax: Any,
        x: Any,
        y: Any,
        val: Any,
        cmap: Any,
        title: str,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        sc = ax.scatter(x, y, c=val, cmap=cmap, s=70, marker="s", vmin=vmin,
                        vmax=vmax)  # fmt: skip
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        if "phase" in title:
            cb.set_ticks([1 / 3, 1, 5 / 3])
            cb.set_ticklabels(["SPT", "volume law", "trivial"])
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=0.6)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_aspect("equal")
        ax.set_xlabel("$p_s$")
        ax.set_ylabel("$p_u$")
        ax.text(0.97, 0.9, "$p_t = 1 - p_u - p_s$", ha="right", fontsize=9)
        ax.set_title(title, fontsize=10.5)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    panel(axes[0], ps, pu, r2e, "magma",
          rf"edge $R^2_{{LR}}(K{{=}}1)$ (N = {n}, T = 2N)", 0, 0.2)  # fmt: skip
    panel(axes[1], ps, pu, r2b, "viridis",
          rf"bulk $R^2(K{{=}}1)$ (N = {n}, T = 2N)", 0, 1)  # fmt: skip
    panel(axes[2], ps, pu, phase, plt.get_cmap("Set2", 3),
          "phase from bulk $R^2$ (> 1/2 trivial, < 1/8 volume law)")  # fmt: skip
    fig.suptitle("Phase diagram of the symmetric cluster circuit from the "
                 f"one-shot scores R²(K=1), N = {n}", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "triangle_r2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    if grid_g:
        ng = max(grid_g)
        dg = grid_g[ng]
        ge, _ = score_gain(dg, ng, "g_edge")
        gb, _ = score_gain(dg, ng, "g_bulk")
        res["G"] = {"N": ng, "p_u": dg["p_u"].tolist(), "p_s": dg["p_s"].tolist(),
                    "g_edge": ge.tolist(), "g_bulk": gb.tolist()}  # fmt: skip
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
        x, y = dg["p_s"], dg["p_u"]
        panel(axes[0], x, y, ge, "magma", rf"edge $G$ (N = {ng}, 2N $\to$ 4N)")
        panel(axes[1], x, y, gb, "magma", rf"bulk $G$ (N = {ng}, 2N $\to$ 4N)")
        panel(axes[2], x, y, np.maximum(ge, gb), "magma",
              r"max(edge, bulk) $G$ with the bulk $R^2$ boundaries")  # fmt: skip
        for key, col in [("spt_volume", "#5aae61"), ("to_trivial", "#9ecae1")]:
            a = np.array((bounds or {}).get(key, []))
            if len(a):
                axes[2].plot(a[:, 0], a[:, 1], "o-", color=col, ms=3.5, lw=1.2)
        fig.suptitle("Depth gains G of the symmetric cluster circuit, "
                     f"N = {ng}", fontsize=12)  # fmt: skip
        fig.tight_layout()
        fig.savefig(out / "triangle_gain.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return res


def phase_map_figure(
    grid: dict[int, dict[str, np.ndarray]],
    grid_g: dict[int, dict[str, np.ndarray]],
    bounds: dict[str, Any],
    out: Path,
) -> dict[str, Any]:
    """One figure, boundaries and phases, from learnability objects only.

    Phases (largest ``N`` of the triangle, ``T = 2N``): trivial where the
    edge score ``R^2_LR > 0.1`` (half its trivial value 0.2: both edge bits
    read); otherwise volume law where the bulk score ``R^2 < 1/8`` and SPT
    where it is finite (1/4 plateau: the bulk is read, the edges are not).
    Contours: depth gain ``max(G_edge, G_bulk)`` (largest ``N`` of the 4N
    grid), zero inside every phase, large on the critical lines. Points: the
    boundaries from the bulk ``R^2`` on the fine cuts.
    """
    if not grid:
        return {}
    n = max(grid)
    d = grid[n]
    ps, pu = d["p_s"], d["p_u"]
    r2e, _ = score_gain(d, n, "r2_edge")
    r2b, _ = score_gain(d, n, "r2_bulk")
    phase = np.where(r2e > 0.1, 2, np.where(r2b < 0.125, 1, 0))
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    cols = np.array(["#c7e9c0", "#fdd0a2", "#d9d9d9"])
    ax.scatter(ps, pu, c=cols[phase], s=150, marker="s", lw=0, zorder=0)
    res: dict[str, Any] = {"N": n, "phase": phase.tolist()}
    handles: list[Any] = [
        Patch(color=cols[0], label=r"SPT: bulk read, edges hidden"),
        Patch(color=cols[1], label=r"volume law: bulk $R^2 < 1/8$"),
        Patch(color=cols[2], label=r"trivial: edges read, $R^2_{LR} > 0.1$"),
    ]
    if grid_g:
        ng = max(grid_g)
        dg = grid_g[ng]
        ge, _ = score_gain(dg, ng, "g_edge")
        gb, _ = score_gain(dg, ng, "g_bulk")
        g = np.maximum(ge, gb)
        tri = mtri.Triangulation(dg["p_s"], dg["p_u"])
        levels = [0.05, 0.15, 0.25]
        ax.tricontour(tri, g, levels=levels, colors=["#d6604d", "#b2182b", "#67001f"],
                      linewidths=[0.8, 1.1, 1.4], zorder=2)  # fmt: skip
        glab = rf"gain $G$ = 0.05, 0.15, 0.25 (N = {ng})"
        handles.append(Line2D([], [], color="#b2182b", lw=1.1, label=glab))
        res["G_N"] = ng
    for key, col, name in [
        ("spt_volume", "#1b7837", "SPT / volume law (bulk $R^2$ peak)"),
        ("to_trivial", DARK, r"$\to$ trivial (bulk $R^2$ step, collapse)"),
    ]:
        a = np.array(bounds.get(key, []))
        if not len(a):
            continue
        ax.plot(a[:, 0], a[:, 1], "-", color=col, lw=1.0, zorder=3)
        h = ax.errorbar(a[:, 0], a[:, 1], xerr=a[:, 2], yerr=a[:, 3], fmt="o",
                        color=col, ms=4.5, capsize=2, zorder=4, label=name)  # fmt: skip
        handles.append(h)
    pp = np.array(PAPER)
    handles.append(ax.plot(pp[:, 0], pp[:, 1], "^", mfc="white", mec="k", ms=6,
                           zorder=5, label="Lavasani et al. 2021")[0])  # fmt: skip
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=0.7)
    ax.text(0.97, 0.95, "$p_t = 1 - p_u - p_s$", ha="right", fontsize=9)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.set_xlabel("$p_s$")
    ax.set_ylabel("$p_u$")
    ax.legend(handles=handles, fontsize=8, loc="upper right",
              bbox_to_anchor=(1.0, 0.92), frameon=False)  # fmt: skip
    ax.set_title("Symmetric cluster circuit: phases and boundaries from "
                 f"learnability only\nphases: $R^2(K{{=}}1)$ at N = {n}, T = 2N; "
                 "points: fine cuts, N up to 256", fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "phase_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return res


def fine_analysis(
    data: dict[str, dict[int, dict[str, np.ndarray]]], out: Path, sup: str
) -> dict[str, Any]:
    """Fine windows (step 0.01, N = 64 to 256): collapses and peak drift."""
    res: dict[str, Any] = {}
    lit_pt0 = ("Lavasani et al. 2021", 0.663, 4 / 3)
    if len(data.get("pt0f", {})) >= 2:
        for what, lab in [("i2", r"edge $I_2(L:R)$"), ("delta", r"bulk $\Delta$")]:
            res[f"pt0f_{what}"] = collapse_figure(
                curves_of(data["pt0f"], what, "p_u"), "p_u", lab + " at $T = 2N$",
                lab + r" vs $p_u$, $p_t = 0$ (fine window)",
                sup + r"$p_t = 0$, fine window, T = 2N", f"fine_pt0_{what}_collapse",
                out, (0.63, 0.71, 0.5, 3.5), lit_pt0)  # fmt: skip
    if len(data.get("pu03f", {})) >= 2:
        i2u = curves_of(data["pu03f"], "i2", "p_s")
        res["pu03f_i2_high"] = collapse_figure(
            window(i2u, 0.30, 0.42), "p_s", r"edge $I_2(L:R)$ at $T = 2N$",
            r"$I_2(L:R)$ vs $p_s$, $p_u = 0.3$ (fine window)",
            sup + r"$p_u = 0.3$: volume law $\to$ trivial, fine window, T = 2N",
            "fine_pu03_i2_collapse", out, (0.31, 0.41, 0.5, 3.5),
            ("Lavasani et al. 2021 (interpolated)", 0.366, 4 / 3))  # fmt: skip
    # Peak drift: I_2 and bulk R^2 on p_s = 0, I_2 on p_u = 0.3 (low window)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    specs = [
        ("ps0f", "i2", "p_u", None, 0.355, 0.003, r"$I_2(L:R)$ peak, $p_s = 0$"),
        ("ps0f", "r2_bulk", "p_u", None, 0.355, 0.003,
         r"bulk $R^2(K{=}1)$ peak, $p_s = 0$"),
        ("pu03f", "i2", "p_s", (0.04, 0.16), 0.102, 0.003,
         r"$I_2(L:R)$ peak, $p_u = 0.3$"),
    ]  # fmt: skip
    for ax, (cut, what, axis, win, ref, dref, title) in zip(axes, specs, strict=True):
        dd = data.get(cut, {})
        if not dd:
            continue
        ns, pm, pe, ph = [], [], [], []
        for n, d in dd.items():
            pos, err, height = peak_bootstrap(d, n, what, axis, win)
            ns.append(n)
            pm.append(pos)
            pe.append(err)
            ph.append(height)
        ax.errorbar(1 / np.array(ns), pm, yerr=pe, fmt="o-", color=DARK, capsize=2)
        for n, x, yv in zip(ns, pm, pm, strict=True):
            ax.annotate(f"N={n}", (1 / n, yv), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")  # fmt: skip
        ax.axhspan(ref - dref, ref + dref, color="0.6", alpha=0.4, lw=0,
                   label=f"Lavasani et al.: {ref}({int(dref * 1000)})")  # fmt: skip
        ax.set_xlim(left=0)
        ax.set_xlabel("$1/N$")
        ax.set_ylabel(f"peak position ${axis}$")
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=8)
        res[f"peak_{cut}_{what}"] = {"N": ns, "position": pm, "error": pe,
                                     "height": ph}  # fmt: skip
    fig.suptitle("Peak positions against 1/N (fine windows, parabola through the "
                 "5 top points)", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "fine_peaks.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    cuts_fine = {"ps0": data.get("ps0f", {}), "pt0": data.get("pt0f", {}),
                 "pu03": data.get("pu03f", {})}  # fmt: skip
    if all(cuts_fine.values()):
        cuts_figure(cuts_fine, out, name="fine_cuts.png")
    return res


# Horizontal cuts at fixed p_u: (cut, p_u, step window, low window or None)
ROW_CUTS = [
    ("pu01f", 0.1, (0.36, 0.50), None),
    ("pu02f", 0.2, (0.32, 0.45), (0.10, 0.30)),
    ("pu04f", 0.4, (0.28, 0.40), None),
    ("pu05f", 0.5, (0.28, 0.40), None),
]
# Lavasani, Alavirad & Barkeshli 2021: (p_s, p_u) of the critical points used here
PAPER = [(0.0, 0.355), (0.337, 0.663), (0.102, 0.3), (0.5, 0.0)]
OBS = {
    "i2": r"edge $I_2(L:R)$",
    "r2_bulk": r"bulk $R^2(K{=}1)$",
}


def boundaries(
    data: dict[str, dict[int, dict[str, np.ndarray]]],
    out: Path,
    sup: str,
    what: str = "i2",
) -> dict[str, Any]:
    """Phase boundaries with error bars, from every fine cut, on the triangle.

        ``what`` is ``i2`` (edge ``I_2(L:R)``) or ``r2_bulk`` (bulk
        ``R^2(K = 1) ∝ E[2^{-Delta}]``). Both step up at the transition to the
        trivial phase (``I_2`` to 2 bits, ``R^2`` to 1): ``p_c`` from the
        Houdayer-Hartmann collapse of the step. Both peak at the SPT -> volume law
        transition: position of the peak at the largest ``N``, bootstrap error. At
        ``p_u = 0.2`` ``I_2`` rises to a plateau instead of a peak: the half-rise
        point is used there; ``R^2`` has no peak there (a shoulder above 1/4, so
    no volume law at ``N <= 256``) and gives no point.
    """
    lab = OBS[what]
    res: dict[str, Any] = {}
    spt_vl: list[tuple[float, float, float, float]] = []  # p_s, p_u, dp_s, dp_u
    to_triv: list[tuple[float, float, float, float]] = []

    def step(cut: str, axis: str, win: tuple[float, float], title: str) -> Any:
        r = collapse_figure(
            window(curves_of(data[cut], what, axis), *win), axis,
            lab + " at $T = 2N$", lab + rf" vs ${axis}$, {title} (fine window)",
            sup + rf"{title}, step to the trivial phase, T = 2N",
            f"bound_{what}_{cut}_collapse", out,
            (win[0] + 0.01, win[1] - 0.01, 0.5, 3.5))  # fmt: skip
        res[f"{cut}_step"] = r
        return r

    def peak(cut: str, axis: str, win: tuple[float, float] | None) -> Any:
        dd = data[cut]
        n = max(dd)
        pos, err, height = peak_bootstrap(dd[n], n, what, axis, win)
        res[f"{cut}_peak"] = {"N": n, "position": pos, "error": err,
                              "height": height}  # fmt: skip
        return pos, err

    for cut, pu, win, low in ROW_CUTS:
        if len(data.get(cut, {})) < 2:
            continue
        r = step(cut, "p_s", win, rf"$p_u = {pu}$")
        to_triv.append((r["p_c"], pu, r["p_c_err"], 0.0))
        if low is not None:
            if what == "i2":
                rise = {n: half_rise(d, n, low) for n, d in sorted(data[cut].items())}
                res[f"{cut}_half_rise"] = rise
                pos, err = rise[max(rise)]
            else:
                pos, err = peak(cut, "p_s", low)
            if low[0] + 0.01 < pos < low[1] - 0.01:  # a maximum on the window edge
                spt_vl.append((pos, pu, err, 0.0))  # is a shoulder, not a peak
    if len(data.get("pu03f", {})) >= 2:
        r = step("pu03f", "p_s", (0.30, 0.42), r"$p_u = 0.3$")
        to_triv.append((r["p_c"], 0.3, r["p_c_err"], 0.0))
        pos, err = peak("pu03f", "p_s", (0.04, 0.16))
        spt_vl.append((pos, 0.3, err, 0.0))
    if len(data.get("pt0f", {})) >= 2:  # p_s = 1 - p_u: error along the edge
        r = step("pt0f", "p_u", (0.62, 0.72), r"$p_t = 0$")
        to_triv.append((1 - r["p_c"], r["p_c"], r["p_c_err"], r["p_c_err"]))
    if data.get("ps0f"):
        pos, err = peak("ps0f", "p_u", None)
        spt_vl.append((0.0, pos, 0.0, err))
    to_triv.append((0.5, 0.0, 0.0, 0.0))  # p_u = 0: exact, self-dual point
    spt_vl.sort(key=lambda t: -t[1])
    to_triv.sort(key=lambda t: -t[1])
    res["spt_volume"] = spt_vl
    res["to_trivial"] = to_triv
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    grid = data.get("grid", {})
    if grid:
        nmax = max(grid)
        d = grid[nmax]
        r2b, _ = score_gain(d, nmax, "r2_bulk")
        ph = np.where(r2b > 0.5, 2, np.where(r2b < 0.125, 1, 0))
        cols = np.array(["#cfe3c6", "#f3d3b8", "#d9d9d9"])
        ax.scatter(d["p_s"], d["p_u"], c=cols[ph], s=95, marker="s", lw=0,
                   zorder=0)  # fmt: skip
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=0.7)
    for pts, col, name in [
        (spt_vl, "#1b7837", "SPT / volume law (peak)"),
        (to_triv, DARK, r"$\to$ trivial (step, collapse)"),
    ]:
        a = np.array(pts)
        if not len(a):
            continue
        ax.plot(a[:, 0], a[:, 1], "-", color=col, lw=1.0)
        ax.errorbar(a[:, 0], a[:, 1], xerr=a[:, 2], yerr=a[:, 3], fmt="o",
                    color=col, ms=4.5, capsize=2, label=name)  # fmt: skip
    pp = np.array(PAPER)
    ax.plot(pp[:, 0], pp[:, 1], "^", mfc="white", mec="k", ms=6,
            label="Lavasani et al. 2021")  # fmt: skip
    ax.text(0.07, 0.15, "SPT", fontsize=12)
    ax.text(0.06, 0.62, "volume law", fontsize=12)
    ax.text(0.55, 0.18, "trivial", fontsize=12)
    ax.text(0.97, 0.92, "$p_t = 1 - p_u - p_s$", ha="right", fontsize=9)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.set_xlabel("$p_s$")
    ax.set_ylabel("$p_u$")
    ax.legend(fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    bg = max(grid) if grid else "-"
    sizes = sorted({n for c in data if c.endswith("f") for n in data[c]})
    ax.set_title(f"Phase boundaries from {lab} on the fine cuts (T = 2N)\n"
                 f"N = {sizes[0] if sizes else '-'} to {sizes[-1] if sizes else '-'}"
                 f"; background: bulk $R^2$ phases at N = {bg}",
                 fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / f"phase_boundaries_{what}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return res


def half_rise(
    d: dict[str, np.ndarray], n: int, win: tuple[float, float], n_boot: int = 200
) -> tuple[float, float]:
    """``p_s`` where ``I_2`` first reaches half its maximum in ``win``.

    Linear interpolation of the mean curve; error from the bootstrap over
    circuits (half 16-84 % range).
    """
    p = d["p_s"].astype(float)
    m = (p >= win[0] - 1e-9) & (p <= win[1] + 1e-9)
    j2 = at_depth(d, n, 2)
    k = d["k"][:, :, j2].astype(float)
    x = (k[..., 2] - k[..., 0] - k[..., 1])[:, m]
    pm = p[m]

    def one(y: np.ndarray) -> float:
        half = y.max() / 2
        i = int(np.argmax(y >= half))
        if i == 0:
            return float(pm[0])
        return float(np.interp(half, y[i - 1 : i + 1], pm[i - 1 : i + 1]))

    pos = one(x.mean(axis=0))
    rng = np.random.default_rng(n)
    boot = [one(x[rng.integers(len(x), size=len(x))].mean(axis=0))
            for _ in range(n_boot)]  # fmt: skip
    lo, hi = np.percentile(boot, [16, 84])
    return pos, float((hi - lo) / 2)


def peak_bootstrap(
    d: dict[str, np.ndarray],
    n: int,
    what: str,
    axis: str,
    win: tuple[float, float] | None,
    n_boot: int = 200,
) -> tuple[float, float, float]:
    """Peak position, its bootstrap error (half 16–84 % range), peak height."""
    p = d[axis].astype(float)
    m = np.ones_like(p, dtype=bool) if win is None else (
        (p >= win[0] - 1e-9) & (p <= win[1] + 1e-9))  # fmt: skip
    j2 = at_depth(d, n, 2)
    if what == "r2_bulk":
        x = 2.0 ** -d["delta"][:, :, j2].astype(float)
    else:
        k = d["k"][:, :, j2].astype(float)
        x = k[..., 2] - k[..., 0] - k[..., 1]
    x = x[:, m]
    pm = p[m]

    def one(y: np.ndarray) -> tuple[float, float]:
        return tuple(peaks({n: (pm, y, np.ones_like(y))})[n])  # type: ignore[return-value]

    pos, height = one(x.mean(axis=0))
    rng = np.random.default_rng(n)
    boot = [one(x[rng.integers(len(x), size=len(x))].mean(axis=0))[0]
            for _ in range(n_boot)]  # fmt: skip
    lo, hi = np.percentile(boot, [16, 84])
    return pos, float((hi - lo) / 2), height


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/symmetric_cluster"))
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {
        c: load(a.data, c)
        for c in ("ps0", "pt0", "pu03", "grid", "ps0f", "pt0f", "pu03f")
        + tuple(r[0] for r in ROW_CUTS)
    }
    big = load(a.data.parent / "symmetric_cluster_grid128", "grid")
    if big:
        data["grid"] = {**data["grid"], **big}
    grid_g = load(a.data.parent / "symmetric_cluster_gridG", "grid")
    sup = "Symmetric cluster circuit (Z2×Z2, open chain), "
    summary: dict[str, Any] = {}
    if data["ps0"]:
        summary["ps0_delta"] = collapse_figure(
            curves_of(data["ps0"], "delta", "p_u"),
            "p_u",
            r"bulk $\Delta$ at $T = 2N$ (bits)",
            r"(a) $\Delta$ vs $p_u$, $p_s = 0$",
            sup + r"$p_s = 0$: SPT $\to$ volume law, T = 2N",
            "ps0_delta_collapse",
            a.out,
            (0.25, 0.55, 0.5, 3.5),
            ("Lavasani et al. 2021", 0.355, 4 / 3),
        )
    if data["ps0"]:
        i2c = curves_of(data["ps0"], "i2", "p_u")
        summary["ps0_i2"] = collapse_figure(
            i2c,
            "p_u",
            r"edge $I_2(L:R)$ at $T = 2N$ (bits)",
            r"(a) $I_2(L:R)$ vs $p_u$, $p_s = 0$: a peak",
            sup + r"$p_s = 0$: SPT $\to$ volume law, T = 2N",
            "ps0_i2_collapse",
            a.out,
            (0.25, 0.50, 0.5, 3.5),
            ("Lavasani et al. 2021", 0.355, 4 / 3),
        )
        summary["ps0_i2"]["peaks"] = peaks(i2c)
    if data["pt0"]:
        summary["pt0_delta"] = collapse_figure(
            curves_of(data["pt0"], "delta", "p_u"),
            "p_u",
            r"bulk $\Delta$ at $T = 2N$ (bits)",
            r"(a) $\Delta$ vs $p_u$, $p_t = 0$",
            sup + r"$p_t = 0$: trivial $\to$ volume law, T = 2N",
            "pt0_delta_collapse",
            a.out,
            (0.55, 0.80, 0.5, 3.5),
            ("Lavasani et al. 2021", 0.663, 4 / 3),
        )
        summary["pt0_i2"] = collapse_figure(
            curves_of(data["pt0"], "i2", "p_u"),
            "p_u",
            r"edge $I_2(L:R)$ at $T = 2N$ (bits)",
            r"(a) $I_2(L:R)$ vs $p_u$, $p_t = 0$",
            sup + r"$p_t = 0$: trivial $\to$ volume law, T = 2N",
            "pt0_i2_collapse",
            a.out,
            (0.55, 0.80, 0.5, 3.5),
            ("Lavasani et al. 2021", 0.663, 4 / 3),
        )
    if data["pu03"]:
        i2u = curves_of(data["pu03"], "i2", "p_s")
        summary["pu03_i2_peak"] = peaks(window(i2u, 0.0, 0.25))
        summary["pu03_i2"] = collapse_figure(
            i2u,
            "p_s",
            r"edge $I_2(L:R)$ at $T = 2N$ (bits)",
            r"(a) $I_2(L:R)$ vs $p_s$, $p_u = 0.3$",
            sup + r"$p_u = 0.3$: volume law $\to$ trivial, T = 2N",
            "pu03_i2_collapse",
            a.out,
            (0.28, 0.45, 0.5, 3.5),
            ("Lavasani et al. 2021 (interpolated)", 0.366, 4 / 3),
            fit_window=(0.25, 0.5),
        )
    cuts_figure(data, a.out)
    summary["gain_maxima"] = scores_figure(data, a.out)
    summary["fine"] = fine_analysis(data, a.out, sup)
    summary["boundaries"] = {
        w: boundaries(data, a.out, sup, w) for w in ("r2_bulk", "i2")
    }
    summary["triangle"] = triangle_figure(data["grid"], a.out)
    summary["triangle_learnability"] = learnability_triangle(
        data["grid"], grid_g, a.out, summary["boundaries"]["r2_bulk"]
    )
    summary["phase_map"] = phase_map_figure(
        data["grid"], grid_g, summary["boundaries"]["r2_bulk"], a.out
    )
    summary["samples"] = {c: {n: int(d["k"].shape[0]) for n, d in v.items()}
                          for c, v in data.items()}  # fmt: skip
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    short = {k: v for k, v in summary.items()
             if k not in ("triangle", "triangle_learnability")}  # fmt: skip
    print(json.dumps(short, indent=1, default=str))


if __name__ == "__main__":
    main()
