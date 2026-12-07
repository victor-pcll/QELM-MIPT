#!/usr/bin/env python3
"""Crossings, collapses and figures of the reference-qubit Bayes runs (#432).

Reads the ``N*_p*.json`` files of ``run.py`` and, for each observable
(entropy of ``R``, ``|r|^2``, Bayes accuracy from ``K`` records), builds the
curves ``O(p, N)`` (mean over circuits, standard error), the crossings of
neighbouring sizes (errors from a bootstrap over circuits) and the
Houdayer-Hartmann collapse ``(p_c, nu)`` with the projected half-widths of
the region ``Q <= 1.3 Q_min``. Figures:

- ``methodology_<obs>.png``: crossing, collapse and ``Q`` map (style of
  ``experiments/collapse_error_budget/clifford_methodology.py``);
- ``accuracy_vs_p.png``: Bayes accuracy against ``p`` for every ``K`` and ``N``;
- ``crossings.png``: crossings of neighbouring sizes against ``1 / N_mean``
  for every observable, with the literature ``p_c`` of the Haar circuit.

Run from the repository root:

    uv run python experiments/reference_bayes/analyse.py \
        --runs /mnt/project-files/reference-bayes-432/runs \
        --out experiments/reference_bayes/figures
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

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    crossing,
    hh_quality,
)

DARK = "#08306b"
NU = r"$\nu$"
FACTOR = 1.3
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
# Zabalo et al., PRB 101, 060301(R) (2020): Haar brickwork, qubits
LIT = (
    "Zabalo et al., PRB 2020\n(Haar, tripartite mutual information)",
    0.168,
    0.005,
    1.24,
    0.07,
)
GRID = (np.linspace(0.08, 0.30, 45), np.linspace(0.5, 3.5, 61))


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load(runs: Path) -> tuple[dict[int, dict[float, dict[str, np.ndarray]]], list[int]]:
    """``data[N][p][obs]``: per-circuit values; and the shot budgets ``K``."""
    data: dict[int, dict[float, dict[str, np.ndarray]]] = {}
    ks: list[int] = []
    for path in sorted(runs.glob("N*_p*.json")):
        d = json.loads(path.read_text())
        ks = d["ks"]
        rows = d["circuits"]
        obs = {
            key: np.array([r[key] for r in rows])
            for key in (
                "entropy",
                "r2",
                "r_abs",
                "acc_axis",
                "z_abs",
                "z2",
                "acc_exact",
            )
        }
        acc = np.array([r["acc_K"] for r in rows])
        for i, k in enumerate(ks):
            obs[f"acc_K{k}"] = acc[:, i]
        data.setdefault(int(d["N"]), {})[round(float(d["p"]), 4)] = obs
    return data, ks


def curves_of(
    data: dict[int, dict[float, dict[str, np.ndarray]]], obs: str
) -> dict[int, Curve]:
    out: dict[int, Curve] = {}
    for n, by_p in sorted(data.items()):
        ps = np.array(sorted(by_p))
        vals = [by_p[p][obs] for p in ps]
        y = np.array([v.mean() for v in vals])
        e = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in vals])
        out[n] = (ps, y, e)
    return out


def neighbour_crossings(
    data: dict[int, dict[float, dict[str, np.ndarray]]],
    obs: str,
    rng: np.random.Generator,
    n_boot: int = 300,
) -> list[dict[str, Any]]:
    """Crossing of each pair of neighbouring sizes on their shared ``p``."""
    sizes = sorted(data)
    out = []
    for a, b in zip(sizes, sizes[1:], strict=False):
        ps = np.array(sorted(set(data[a]) & set(data[b])))
        va = [data[a][p][obs] for p in ps]
        vb = [data[b][p][obs] for p in ps]
        best = crossing(
            ps, np.array([v.mean() for v in va]), np.array([v.mean() for v in vb])
        )
        boot = []
        for _ in range(n_boot):
            ya = np.array([rng.choice(v, v.size).mean() for v in va])
            yb = np.array([rng.choice(v, v.size).mean() for v in vb])
            c = crossing(ps, ya, yb)
            if c is not None:
                boot.append(c)
        out.append(
            {
                "pair": [a, b],
                "p_cross": best,
                "err": float(np.std(boot)) if len(boot) > 1 else None,
                "found_fraction": len(boot) / n_boot,
            }
        )
    return out


def fit(curves: dict[int, Curve]) -> tuple[float, float, float]:
    """Minimum ``(p_c, nu, Q_min)`` of the exact HH quality: grid, then Nelder-Mead."""
    pcs, nus = GRID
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
    curves: dict[int, Curve], best: tuple[float, float, float], n: int = 41
) -> tuple[float, float]:
    """Projected half-widths of ``Q <= 1.3 Q_min`` (grid refined to its extent)."""
    half = (0.03, 0.8)
    wp = wn = 0.0
    for _ in range(4):
        pcs = np.linspace(best[0] - half[0], best[0] + half[0], n)
        nus = np.linspace(max(best[1] - half[1], 0.2), best[1] + half[1], n)
        q = np.array([[hh_quality(curves, a, b) for b in nus] for a in pcs])
        ii, jj = np.nonzero(q <= FACTOR * best[2])
        wp = float(np.ptp(pcs[ii]) / 2) if len(ii) else 0.0
        wn = float(np.ptp(nus[jj]) / 2) if len(jj) else 0.0
        e = n - 1
        if len(ii) and (
            ii.min() == 0 or ii.max() == e or jj.min() == 0 or jj.max() == e
        ):
            half = (half[0] * 2, half[1] * 2)
        elif wp < half[0] / 6 or wn < half[1] / 6:
            half = (max(3 * wp, 4 * half[0] / n), max(3 * wn, 4 * half[1] / n))
        else:
            break
    return wp, wn


def methodology(
    curves: dict[int, Curve],
    row: dict[str, Any],
    ylabel: str,
    title: str,
    path: Path,
    log: bool = False,
) -> None:
    """Three panels: crossing with zoom, collapse, HH quality map."""
    pc, dpc, nu, dnu, qmin = (
        row[k] for k in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")
    )
    sizes = sorted(curves)
    cols = blues(len(sizes))
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    ins = a.inset_axes([0.57, 0.56, 0.4, 0.4])
    lo, hi = pc - 0.02, pc + 0.02
    zoom = []
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        m = (p >= lo) & (p <= hi)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
        zoom.append(y[m])
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    ys = np.concatenate(zoom)
    if ys.size:
        pad = 0.08 * max(float(np.ptp(ys)), 1e-3)
        ins.set_ylim(ys.min() - pad, ys.max() + pad)
    ins.set_xlim(lo, hi)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    if log:
        a.set_yscale("log")
        b.set_yscale("log")
    a.set_xlabel("$p$")
    a.set_ylabel(ylabel)
    a.set_title(f"(a) {title} vs $p$: the sizes cross at $p_c$", fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylabel)
    b.set_title(
        rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.2f})", fontsize=10.5
    )

    hp = max(4 * dpc, 1.6 * abs(LIT[1] - pc) + LIT[2], 0.004)
    hn = max(4 * dnu, 1.6 * abs(LIT[3] - nu) + LIT[4], 0.1)
    pcs = np.linspace(pc - hp, pc + hp, 81)
    nus = np.linspace(max(nu - hn, 0.3), nu + hn, 81)
    q = np.array([[hh_quality(curves, x, v) for x in pcs] for v in nus])
    vmax = float(np.percentile(q[np.isfinite(q)], 98))
    im = c.pcolormesh(
        pcs,
        nus,
        q,
        cmap="Reds",
        shading="auto",
        norm=LogNorm(vmin=qmin, vmax=max(vmax, 1.01 * qmin)),
        rasterized=True,
    )
    fig.colorbar(im, ax=c, pad=0.02).set_label(
        "Houdayer-Hartmann quality $Q$ (log scale)"
    )
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(
        pc,
        nu,
        xerr=dpc,
        yerr=dnu,
        fmt="o",
        ms=5,
        color=DARK,
        mec="white",
        mew=0.8,
        capsize=3,
        lw=1.3,
        zorder=4,
    )
    c.errorbar(
        LIT[1],
        LIT[3],
        xerr=LIT[2],
        yerr=LIT[4],
        fmt="^",
        ms=5,
        color="k",
        mfc="white",
        capsize=3,
        lw=1.0,
        zorder=4,
    )
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    handles: list[Any] = [
        Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols
    ]
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Patch(color="0.6", alpha=0.35),
        Line2D([], [], color=DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.2f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"{LIT[0]}\n$p_c$ = {LIT[1]} ± {LIT[2]}\n{NU} = {LIT[3]:.2f} ± {LIT[4]}",
    ]
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.8,
        labelspacing=0.9,
    )
    fig.suptitle(row["suptitle"], fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def accuracy_figure(
    data: dict[int, dict[float, dict[str, np.ndarray]]], ks: list[int], path: Path
) -> None:
    """Bayes accuracy against ``p``: one panel per ``K``, one curve per ``N``."""
    keys = ["acc_exact"] + [f"acc_K{k}" for k in ks if k > 1]
    names = ["K = 1 (exact average)"] + [f"K = {k}" for k in ks if k > 1]
    fig, axes = plt.subplots(
        2,
        (len(keys) + 1) // 2,
        figsize=(4.0 * ((len(keys) + 1) // 2), 7.2),
        sharex=True,
        squeeze=False,
    )
    sizes = sorted(data)
    cols = blues(len(sizes))
    for ax, key, name in zip(axes.flat, keys, names, strict=False):
        for col, (n, (p, y, e)) in zip(cols, curves_of(data, key).items(), strict=True):
            ax.errorbar(p, y, yerr=e, fmt="o-", color=col, label=f"N = {n}", **STYLE)
        ax.axvspan(LIT[1] - LIT[2], LIT[1] + LIT[2], color="0.6", alpha=0.35, lw=0)
        ax.set_title(name, fontsize=10.5)
        ax.set_xlabel("$p$")
        ax.set_ylabel("Bayes accuracy")
    for ax in list(axes.flat)[len(keys) :]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Bayes decoder that knows the circuit: accuracy on the reference "
        "bit from K records (grey: Haar $p_c$ of Zabalo et al.)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def crossings_figure(summary: dict[str, Any], path: Path) -> None:
    """Crossings of neighbouring sizes against ``1 / N_mean``, per observable."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    cmap = plt.get_cmap("viridis")
    names = list(summary["observables"])
    for i, name in enumerate(names):
        rows = summary["observables"][name]["crossings"]
        x = [2 / sum(r["pair"]) for r in rows if r["p_cross"] is not None]
        y = [r["p_cross"] for r in rows if r["p_cross"] is not None]
        e = [r["err"] or 0.0 for r in rows if r["p_cross"] is not None]
        off = (i - len(names) / 2) * 0.0006
        ax.errorbar(
            np.array(x) + off,
            y,
            yerr=e,
            fmt="o-",
            ms=4,
            lw=0.9,
            capsize=2,
            color=cmap(i / max(len(names) - 1, 1)),
            label=name,
        )
    ax.axhspan(
        LIT[1] - LIT[2],
        LIT[1] + LIT[2],
        color="0.6",
        alpha=0.35,
        lw=0,
        label="Zabalo et al. 2020, $p_c$ = 0.168 ± 0.005",
    )
    ax.set_xlabel(r"$1 / \bar N$ of the pair")
    ax.set_ylabel(r"crossing $p^*$ of neighbouring sizes")
    ax.set_title("Crossings of the reference-qubit observables", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


LABELS = {
    "entropy": (r"$\overline{S_R}$ (bits)", r"$\overline{S_R}$"),
    "r2": (r"$\overline{|r|^2}$", r"$\overline{|r|^2}$"),
    "acc_exact": ("Bayes accuracy, K = 1", "accuracy (K = 1)"),
    "acc_axis": (r"$\overline{(1 + |r|)/2}$", "accuracy along the posterior axis"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-size", type=int, default=4)
    ap.add_argument(
        "--methodology",
        nargs="+",
        default=["entropy", "acc_K4"],
        help="observables that get a three-panel figure",
    )
    ap.add_argument("--protocol", default="t0 = 2N scrambling, then T = 2N")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data, ks = load(a.runs)
    data = {n: v for n, v in data.items() if n >= a.min_size}
    rng = np.random.default_rng(0)
    obs_list = ["entropy", "r2", "acc_axis", "acc_exact"] + [
        f"acc_K{k}" for k in ks if k > 1
    ]
    summary: dict[str, Any] = {
        "sizes": sorted(data),
        "circuits": {
            n: int(len(next(iter(v.values()))["entropy"])) for n, v in data.items()
        },
        "protocol": a.protocol,
        "observables": {},
    }
    for obs in obs_list:
        curves = curves_of(data, obs)
        best = fit(curves)
        wp, wn = region(curves, best)
        summary["observables"][obs] = {
            "crossings": neighbour_crossings(data, obs, rng),
            "p_c": best[0],
            "nu": best[1],
            "Q_min": best[2],
            "p_c_err": wp,
            "nu_err": wn,
        }
        print(obs, json.dumps(summary["observables"][obs]))
    for obs in a.methodology:
        row = dict(summary["observables"][obs])
        ylabel, title = LABELS.get(
            obs, (f"Bayes accuracy, K = {obs[5:]}", f"accuracy (K = {obs[5:]})")
        )
        row["suptitle"] = (
            "Reference qubit, Bayes decoder that knows U: periodic Haar "
            f"brickwork, Z measurements, {a.protocol}"
        )
        methodology(
            curves_of(data, obs), row, ylabel, title, a.out / f"methodology_{obs}.png"
        )
    accuracy_figure(data, ks, a.out / "accuracy_vs_p.png")
    crossings_figure(summary, a.out / "crossings.png")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
