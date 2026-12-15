#!/usr/bin/env python3
"""Analysis of the edge probes of the cluster (Z2 x Z2) MIPT (issue #445).

Reads ``outputs/cluster_spt/edges_<start>_N<N>.npz`` (``run.py``) and writes,
in ``figures/``:

- ``edge_score_collapse.png``: the edge score ``R^2_LR = E[W_LR] / 15`` at
  ``T = 4N`` (cluster start), crossing, collapse and ``Q(p_c, nu)`` map;
- ``edge_gain_collapse.png``: the depth gain
  ``G_edge = E[2^{k_LR - 2}](4N) - E[2^{k_LR - 2}](2N)``, same three panels;
- ``edge_memory.png``: (a) single-edge and two-edge scores, (b) quenched and
  annealed ``I_2(L:R)``, (c) the score in the SPT phase against ``N`` (memory
  time), (d) the controls ``plus`` and ``reset``;
- ``summary.json``: every number quoted in the README.

The collapse leaves out the points with a zero error bar (exactly saturated,
``k_LR = 2`` or ``0`` in every circuit). Errors: standard error over circuits.

    uv run python experiments/cluster_spt/analyse.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from QELM.evaluation.cluster_spt import (  # noqa: E402
    D_EDGE,
    i2_annealed,
    i2_quenched,
    learnable_fraction,
)
from QELM.evaluation.finite_size_scaling import Curve, hh_quality  # noqa: E402

HERE = Path(__file__).resolve().parent
DARK = "#08306b"
NU = r"$\nu$"
FACTOR = 1.3
# Kramers-Wannier self-duality (p_c = 1/2) and bond percolation (nu = 4/3)
LIT = ("self-duality, percolation\n(Lavasani et al., Nat. Phys. 2021)",
       0.5, 0.0, 4 / 3, 0.0)  # fmt: skip
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}


def blues(n: int) -> list[Any]:
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load(folder: Path, start: str) -> dict[int, dict[str, np.ndarray]]:
    out = {}
    for f in folder.glob(f"edges_{start}_N*.npz"):
        d = np.load(f)
        out[int(f.stem.split("_N")[1])] = {x: d[x] for x in ("k", "p", "depths")}
    return dict(sorted(out.items()))


def depth_index(d: dict[str, np.ndarray], n: int, ratio: int) -> int:
    return int(np.flatnonzero(d["depths"] == ratio * n)[0])


def score(k: np.ndarray, region: int) -> tuple[np.ndarray, np.ndarray]:
    """``E[W_X] / D_X`` and its standard error over the first axis."""
    w = (2.0 ** k[..., region].astype(float) - 1.0) / D_EDGE[region]
    return w.mean(axis=0), w.std(axis=0, ddof=1) / np.sqrt(w.shape[0])


def gain(k_late: np.ndarray, k_early: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = learnable_fraction(k_late) - learnable_fraction(k_early)
    return d.mean(axis=0), d.std(axis=0, ddof=1) / np.sqrt(d.shape[0])


def curves_of(
    data: dict[int, dict[str, np.ndarray]],
    what: str,
    window: tuple[int, int] = (2, 4),
) -> dict[int, Curve]:
    """``{N: (p, O, err)}`` of the score at ``T = 4N`` or the gain on ``window``."""
    out: dict[int, Curve] = {}
    for n, d in data.items():
        k = d["k"]
        late = k[:, :, depth_index(d, n, window[1])]
        if what == "score":
            y, e = score(late, 2)
        else:
            y, e = gain(late[..., 2], k[:, :, depth_index(d, n, window[0]), 2])
        out[n] = (d["p"].astype(float), y, e)
    return out


def drop_exact(curves: dict[int, Curve]) -> dict[int, Curve]:
    return {n: (p[e > 0], y[e > 0], e[e > 0]) for n, (p, y, e) in curves.items()}


def fit(curves: dict[int, Curve]) -> tuple[float, float, float]:
    pcs, nus = np.linspace(0.40, 0.56, 33), np.linspace(0.6, 4.0, 35)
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
    """Projected half-widths of ``Q <= 1.3 Q_min`` (grid refined three times)."""
    half, n = (0.02, 0.6), 51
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
    ylabel: str,
    title_a: str,
    name: str,
    out: Path,
    inset: tuple[float, float] = (0.05, 0.50),
) -> dict[str, Any]:
    curves = drop_exact(all_curves)
    best = fit(curves)
    pc, nu, qmin = best
    dpc, dnu, touches = region(curves, best)
    q_lit = hh_quality(curves, LIT[1], LIT[3])
    sizes = sorted(all_curves)
    cols = blues(len(sizes))
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    ins = a.inset_axes([inset[0], inset[1], 0.4, 0.4])
    lo, hi = 0.46, 0.52
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = all_curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        m = (p >= lo) & (p <= hi)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
        ax.axvline(0.5, color="k", lw=0.6, ls=":")
    ins.set_xlim(lo, hi)
    ins.set_title("zoom near $p = 1/2$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    ins.yaxis.tick_right()
    a.set_xlabel("$p$  (dotted: $p = 1/2$)")
    a.set_ylabel(ylabel)
    a.set_title(title_a, fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylabel)
    b.set_title(rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})",
                fontsize=10.5)  # fmt: skip
    hp = max(4 * dpc, 1.3 * abs(LIT[1] - pc), 0.004)
    hn = max(4 * dnu, 1.3 * abs(LIT[3] - nu), 0.15)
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
    c.plot(LIT[1], LIT[3], "^", ms=6, color="k", mfc="white", zorder=4)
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
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.1f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"{LIT[0]}\n$p_c$ = 1/2, {NU} = 4/3 ($Q$ = {q_lit:.1f})",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle("Cluster (Z2×Z2) measurement-only chain, open edges, input in the "
                 "edge logical qubits, T = 4N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"file": f"{name}.png", "sizes": sizes, "T": "4N", "p_c": pc,
            "p_c_err": dpc, "nu": nu, "nu_err": dnu, "Q_min": qmin,
            "region_touches_grid_edge": touches, "Q_at_1/2_4/3": q_lit,
            "points_per_N": {n: int(len(c[0])) for n, c in curves.items()}}  # fmt: skip


def peaks(curves: dict[int, Curve]) -> dict[int, list[float]]:
    """Position and height of the maximum (parabola through the 5 top points)."""
    out = {}
    for n, (p, y, _) in curves.items():
        i = int(np.argmax(y))
        sl = slice(max(i - 2, 0), min(i + 3, len(p)))
        a2, a1, a0 = np.polyfit(p[sl], y[sl], 2)
        pm = float(-a1 / (2 * a2)) if a2 < 0 else float(p[i])
        out[n] = [pm, float(np.polyval([a2, a1, a0], pm))]
    return out


def memory_figure(
    data: dict[str, dict[int, dict[str, np.ndarray]]], out: Path
) -> dict[str, Any]:
    clu = data["cluster"]
    sizes = list(clu)
    cols = blues(len(sizes))
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    a, b, c, d = axes
    summary: dict[str, Any] = {}
    max_single = 0.0
    for col, n in zip(cols, sizes, strict=True):
        dd = clu[n]
        k = dd["k"][:, :, depth_index(dd, n, 4)]
        p = dd["p"]
        y, e = score(k, 2)
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        yl, _ = score(k, 0)
        yr, _ = score(k, 1)
        max_single = max(max_single, float(yl.max()), float(yr.max()))
        iq = i2_quenched(k)
        b.errorbar(p, iq.mean(0), yerr=iq.std(0, ddof=1) / np.sqrt(len(iq)),
                   fmt="o-", color=col, **STYLE)  # fmt: skip
        b.plot(p, i2_annealed(k), "--", color=col, lw=0.8)
    a.plot([], [], "k-", lw=0.9, label=r"two edges $R^2_{LR}$")
    a.axhline(0, color="tab:red", lw=1.2, label=r"one edge $R^2_L$, $R^2_R$ (all $N$)")
    a.legend(fontsize=8, loc="center right")
    a.set_xlabel("$p$")
    a.set_ylabel(r"edge score $E[W_X] / (4^{|X|} - 1)$")
    a.set_title("(a) only the two edges together are read", fontsize=10.5)
    b.set_xlabel("$p$")
    b.set_ylabel(r"$I_2(L:R) = k_{LR} - k_L - k_R$ (bits)")
    b.set_title("(b) $I_2$: quenched (solid), annealed (dashed)", fontsize=10.5)
    summary["max_single_edge_score_cluster"] = max_single
    # (c) memory: score against N at fixed p in the SPT phase
    mem = {}
    p_list = [0.38, 0.42, 0.44, 0.46, 0.48]
    pcol = [plt.get_cmap("Oranges")(v) for v in np.linspace(0.4, 0.95, len(p_list))]
    for pv, col in zip(p_list, pcol, strict=True):
        ns, ys, es = [], [], []
        for n in sizes:
            dd = clu[n]
            j = int(np.argmin(abs(dd["p"] - pv)))
            y, e = score(dd["k"][:, j, depth_index(dd, n, 4)], 2)
            ns.append(n)
            ys.append(float(y))
            es.append(float(e))
        ya, ea = np.array(ys), np.array(es)
        c.errorbar(ns, np.where(ya > 0, ya, np.nan), yerr=ea, fmt="o-", color=col,
                   label=f"p = {pv}", **STYLE)  # fmt: skip
        mem[pv] = {"N": ns, "score": ys, "err": es}
    c.set_yscale("log")
    c.set_xlabel("$N$")
    c.set_ylabel(r"$R^2_{LR}$ at $T = 4N$")
    c.set_title("(c) SPT phase: hidden for times growing with $N$", fontsize=10.5)
    c.legend(fontsize=8)
    summary["memory"] = mem
    # (d) controls
    ctrl: dict[str, Any] = {}
    styles = {"plus": "s--", "reset": "^:"}
    for start in ("plus", "reset"):
        sd = data.get(start, {})
        if not sd:
            continue
        cs = blues(len(sd))
        ctrl[start] = {}
        for col, (n, dd) in zip(cs, sd.items(), strict=True):
            k = dd["k"][:, :, depth_index(dd, n, 4)]
            y, e = score(k, 0)
            d.errorbar(dd["p"], y, yerr=e, fmt=styles[start], color=col, **STYLE)
            iq = i2_quenched(k).mean(0)
            ctrl[start][n] = {"p": dd["p"].tolist(), "score_L": y.tolist(),
                              "I2": iq.tolist()}  # fmt: skip
        d.plot([], [], styles[start], color="0.3", label=f"start '{start}'")
    d.axvline(0.5, color="k", lw=0.6, ls=":")
    d.set_xlabel("$p$")
    d.set_ylabel(r"one-edge score $R^2_L$")
    d.set_title("(d) controls: input on the physical edge qubit", fontsize=10.5)
    d.legend(fontsize=8)
    summary["controls"] = ctrl
    for ax in axes:
        ax.tick_params(labelsize=9)
    handles = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols]
    fig.legend(handles, [f"N = {n}" for n in sizes], loc="center left",
               bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8.8)  # fmt: skip
    fig.suptitle("Cluster chain: what the record reads of the edge inputs (T = 4N)",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "edge_memory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/cluster_spt"))
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {s: load(a.data, s) for s in ("cluster", "plus", "reset")}
    sc = curves_of(data["cluster"], "score")
    gc = curves_of(data["cluster"], "gain")
    summary: dict[str, Any] = {
        "edge_score": collapse_figure(
            sc, r"$R^2_{LR} = E[W_{LR}] / 15$",
            r"(a) edge score: a step that drifts to $p = 1/2$, no crossing",
            "edge_score_collapse", a.out, inset=(0.57, 0.08)),
        "edge_gain": collapse_figure(
            gc, r"$G_{edge} = E[2^{k_{LR}-2}](4N) - E[2^{k_{LR}-2}](2N)$",
            r"(a) depth gain $G_{edge}$ vs $p$", "edge_gain_collapse", a.out,
            inset=(0.57, 0.50)),
    }  # fmt: skip
    windows = {}
    for w in [(1, 2), (2, 3), (3, 4), (1, 4)]:
        cw = drop_exact(curves_of(data["cluster"], "gain", w))
        best = fit(cw)
        dpc, dnu, _ = region(cw, best)
        windows[f"{w[0]}N-{w[1]}N"] = {"p_c": best[0], "p_c_err": dpc, "nu": best[1],
                                       "nu_err": dnu, "Q_min": best[2]}  # fmt: skip
    summary["edge_gain_windows"] = windows
    summary["edge_gain"]["peaks"] = peaks(gc)
    summary["curves"] = {
        "score": {n: [c[0].tolist(), c[1].tolist(), c[2].tolist()]
                  for n, c in sc.items()},
        "gain": {n: [c[0].tolist(), c[1].tolist(), c[2].tolist()]
                 for n, c in gc.items()},
    }  # fmt: skip
    summary["memory_figure"] = memory_figure(data, a.out)
    summary["samples"] = {s: {n: int(d["k"].shape[0]) for n, d in v.items()}
                          for s, v in data.items()}  # fmt: skip
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    short = {k: v for k, v in summary.items() if k not in ("curves", "memory_figure")}
    print(json.dumps(short, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
