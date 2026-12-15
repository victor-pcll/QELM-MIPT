#!/usr/bin/env python3
"""Figures and fits of the Z2 parity experiment (issue #433).

Reads the ``N<N>_seed<seed>.json`` files of ``run.py`` and writes to
``--fig``:

- ``parity_collapse_T4N.png`` (and ``_T2N``, ``_TN``): the methodology
  figure (crossing, collapse, Houdayer-Hartmann map) of the entropy
  ``S = E[h(q_T)]`` of the parity posterior, at ``T = 4N`` (and at the
  earlier times ``2N``, ``N`` read from the same trajectories);
- ``parity_overview.png``: Bayes accuracy against the ridge on ``vec(M)``,
  the crossing of successive sizes against ``T/N``, the half-chain
  entropy of the same circuits, and ``S(t)`` at a few ``p``;
- ``summary.json``: every curve and fit.

Error bars: standard deviation of the per-circuit means over the circuits,
divided by the square root of their number (it holds the trajectory noise
and the circuit-to-circuit spread). The optimum of the collapse is a grid
search refined by Nelder-Mead on the exact Houdayer-Hartmann quality; its
error bars are the projected half-widths of ``Q <= 1.3 Q_min``.

    uv run python experiments/z2_parity/analyse.py --runs outputs/z2_parity
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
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
    quality_region,
)

HERE = Path(__file__).resolve().parent
DARK = "#08306b"
NU = r"$\nu$"
FACTOR = 1.3
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load(runs: Path) -> dict[int, list[dict]]:
    """``{N: [run, ...]}`` from the JSON files of ``run.py``."""
    out: dict[int, list[dict]] = defaultdict(list)
    for f in sorted(runs.glob("N*_seed*.json")):
        d = json.loads(f.read_text())
        out[int(d["N"])].append(d)
    return dict(sorted(out.items()))


def curve(runs: list[dict], key: str, t_ratio: int | None = None) -> Curve:
    """``(p, mean, err)`` of ``key`` (or of ``S_t`` at ``t = t_ratio N``)."""
    p = np.array([r["p"] for r in runs[0]["rows"]])
    vals = []
    for run in runs:
        N = run["N"]
        if t_ratio is None:
            vals.append([r[key] for r in run["rows"]])
        else:
            vals.append([r["S_t"][t_ratio * N] for r in run["rows"]])
    v = np.array(vals, dtype=float)
    err = v.std(axis=0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0 * v[0]
    return p, v.mean(axis=0), np.maximum(err, 1e-4)


def fit(
    curves: dict[int, Curve], p_window: tuple[float, float], subtract: bool = False
) -> dict[str, Any]:
    """Grid then Nelder-Mead minimum of ``Q``, error bars from ``1.3 Q_min``.

    ``subtract`` collapses ``O(p, N) - O(p_c, N)``, for the half-chain entropy.
    """
    pcs = np.linspace(*p_window, 61)
    nus = np.linspace(0.4, 4.0, 61)
    q = np.array([[hh_quality(curves, a, b, subtract) for b in nus] for a in pcs])
    i, j = np.unravel_index(np.nanargmin(q), q.shape)
    res = minimize(
        lambda v: hh_quality(curves, float(v[0]), float(v[1]), subtract),
        [pcs[i], nus[j]],
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-6},
    )
    pc, nu, qmin = float(res.x[0]), float(res.x[1]), float(res.fun)
    inside = p_window[0] <= pc <= p_window[1] and nus[0] <= nu <= nus[-1]
    if qmin > q[i, j] or not inside:
        pc, nu, qmin = float(pcs[i]), float(nus[j]), float(q[i, j])
    reg = quality_region(pcs, nus, q, qmin, FACTOR)
    return {
        "p_c": pc,
        "nu": nu,
        "Q_min": qmin,
        "p_c_err": reg.p_c_half,
        "nu_err": reg.nu_half,
        "touches_edge": reg.touches_edge,
        "islands": reg.islands,
    }


def pair_crossings(curves: dict[int, Curve]) -> dict[str, float | None]:
    """Crossing of each pair of successive sizes."""
    sizes = sorted(curves)
    return {
        f"{a}-{b}": crossing(
            curves[a][0], curves[a][1] - curves[b][1], 0 * curves[a][1]
        )
        for a, b in zip(sizes, sizes[1:], strict=False)
    }


def methodology(
    curves: dict[int, Curve],
    row: dict[str, Any],
    path: Path,
    title: str,
    ylabel: str,
    symbol: str = "S",
) -> None:
    """Crossing, collapse and quality map in the project style."""
    pc, dpc, nu, dnu, qmin = (
        row[k] for k in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")
    )
    sizes = sorted(curves)
    cols = blues(len(sizes))
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    ins = a.inset_axes([0.57, 0.56, 0.4, 0.4])
    lo, hi = pc - 0.04, pc + 0.04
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
    ins.set_xlim(lo, hi)
    if ys.size > 1:
        pad = 0.08 * np.ptp(ys)
        ins.set_ylim(ys.min() - pad, ys.max() + pad)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.set_xlabel("$p$")
    a.set_ylabel(ylabel)
    a.set_title(rf"(a) ${symbol}$ vs $p$: the sizes cross at $p_c$", fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.3f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylabel)
    b.set_title(
        rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})", fontsize=10.5
    )

    hp, hn = max(4 * dpc, 0.03), max(4 * dnu, 0.6)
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
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(
        pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
        mew=0.8, capsize=3, lw=1.3, zorder=4,
    )  # fmt: skip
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
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.1f}"
        f"\n$p_c$ = {pc:.3f} ± {dpc:.3f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
    ]
    fig.legend(
        handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
        frameon=False, fontsize=8.8, labelspacing=0.9,
    )  # fmt: skip
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def half_times(data: dict[int, list[dict]]) -> dict[int, dict[float, float | None]]:
    """``t_1/2(N, p)``: first step (interpolated) where the mean ``S(t) <= 1/2``.

    ``None`` when ``S`` stays above 1/2 up to ``T = 4N``.
    """
    out: dict[int, dict[float, float | None]] = {}
    for n, runs in data.items():
        out[n] = {}
        for i, row in enumerate(runs[0]["rows"]):
            St = np.mean([np.array(r["rows"][i]["S_t"]) for r in runs], axis=0)
            below = np.flatnonzero(St <= 0.5)
            if not below.size:
                out[n][row["p"]] = None
                continue
            t = int(below[0])
            out[n][row["p"]] = float(
                t - 1 + (St[t - 1] - 0.5) / (St[t - 1] - St[t]) if t > 0 else 0.0
            )
    return out


def overview(data: dict[int, list[dict]], cross: dict[int, dict], out: Path) -> None:
    """Accuracy vs ridge, crossings vs T/N, I3, S(t), learning time vs N."""
    sizes = list(data)
    cols = blues(len(sizes))
    fig, axs = plt.subplots(1, 5, figsize=(25, 4.4))
    a, b, c, d, e5 = axs
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curve(data[n], "acc")
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, label=f"N = {n}", **STYLE)
        p, y, e = curve(data[n], "ridge")
        a.errorbar(p, y, yerr=e, fmt="s--", color=col, mfc="white", **STYLE)
        p, y, e = curve(data[n], "I3")
        c.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
    a.axhline(0.5, color="0.6", lw=0.7)
    a.set_xlabel("$p$")
    a.set_ylabel("accuracy on the parity")
    a.set_title("(a) Bayes decoder (o) vs ridge on vec(M) (□), T = 4N", fontsize=10)
    a.legend(fontsize=7.5, frameon=False)
    for k, (r, pairs) in enumerate(sorted(cross.items())):
        xs, ys = [], []
        for pair, v in pairs.items():
            if v is not None:
                xs.append(np.mean([int(s) for s in pair.split("-")]))
                ys.append(v)
        green = plt.get_cmap("Greens")(0.4 + 0.25 * k)
        label = f"T = {r}N" if r > 1 else "T = N"
        b.plot(xs, ys, "o-", color=green, label=label, ms=4, lw=1)
    b.set_xlabel("mean size of the pair $(N + N')/2$")
    b.set_ylabel("crossing $p$ of $S(p, N)$ and $S(p, N')$")
    b.set_title("(b) crossings of successive sizes", fontsize=10)
    b.legend(fontsize=8, frameon=False)
    c.set_xlabel("$p$")
    c.axhline(0, color="0.6", lw=0.7)
    c.set_ylabel(r"$I_3(A:B:C)$ of quarters (bits)")
    c.set_title("(c) entanglement of the final state (same circuits)", fontsize=10)
    n = sizes[-1]
    run = data[n]
    ps = [r["p"] for r in run[0]["rows"]]
    for k, pv in enumerate((0.1, 0.25, 0.34, 0.45)):
        if pv not in ps:
            continue
        i = ps.index(pv)
        St = np.mean([np.array(r["rows"][i]["S_t"]) for r in run], axis=0)
        d.plot(np.arange(St.size) / n, St, color=plt.get_cmap("viridis")(k / 3),
               label=f"p = {pv}")  # fmt: skip
    d.set_xlabel("$t / N$ (half-layer steps)")
    d.set_ylabel(r"$S(t) = E[h(q_t)]$ (bits)")
    d.set_title(f"(d) learning of the parity in time, N = {n}", fontsize=10)
    d.legend(fontsize=8, frameon=False)
    halves = half_times(data)
    pv_show = (0.25, 0.3, 0.34, 0.36, 0.4, 0.5)
    for k, pv in enumerate(pv_show):
        ns = [n for n in sizes if halves[n].get(pv) is not None]
        e5.plot(ns, [halves[n][pv] / n for n in ns], "o-", ms=4, lw=1,
                color=plt.get_cmap("viridis")(k / (len(pv_show) - 1)),
                label=f"p = {pv}")  # fmt: skip
    e5.set_yscale("log")
    e5.axhline(1.0, color="0.6", lw=0.7)
    e5.set_xlabel("$N$")
    e5.set_ylabel(r"$t_{1/2} / N$ ($t_{1/2}$: first step with $S \leq 1/2$)")
    e5.set_title("(e) learning time of the parity (none if > 4N)", fontsize=10)
    e5.legend(fontsize=8, frameon=False)
    for ax in axs:
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(out / "parity_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load the runs, fit, draw."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("outputs/z2_parity"))
    ap.add_argument("--fig", type=Path, default=HERE / "figures")
    ap.add_argument("--N-min", type=int, default=4, help="smallest size in the fits")
    ap.add_argument("--p-min", type=float, default=0.0)
    ap.add_argument("--p-max", type=float, default=1.0)
    args = ap.parse_args()
    args.fig.mkdir(parents=True, exist_ok=True)
    data = load(args.runs)
    summary: dict[str, Any] = {
        "circuits": {n: len(r) for n, r in data.items()},
        "n_traj": {n: r[0]["rows"][0]["n_traj"] for n, r in data.items()},
        "fits": {},
        "crossings": {},
        "curves": {},
    }
    cross: dict[int, dict] = {}
    for ratio in (1, 2, 4):
        curves = {}
        for n, runs in data.items():
            p, y, e = curve(runs, "S_t", ratio)
            m = (p >= args.p_min - 1e-9) & (p <= args.p_max + 1e-9)
            curves[n] = (p[m], y[m], e[m])
        cross[ratio] = pair_crossings(curves)
        fit_curves = {n: c for n, c in curves.items() if n >= args.N_min}
        row = fit(fit_curves, (0.15, 0.5))
        tag = "T = N" if ratio == 1 else f"T = {ratio}N"
        summary["fits"][tag] = {**row, "sizes": sorted(fit_curves)}
        summary["crossings"][tag] = cross[ratio]
        summary["curves"][tag] = {
            n: {"p": c[0].tolist(), "S": c[1].tolist(), "err": c[2].tolist()}
            for n, c in curves.items()
        }
        methodology(
            fit_curves,
            row,
            args.fig / f"parity_collapse_T{ratio if ratio > 1 else ''}N.png",
            "Parity learnability, Bayes decoder that knows U: periodic brickwork "
            f"of Z2-symmetric gates, Z measurements, {tag}",
            r"$S = E[h(q_T)]$ (bits)",
        )
        print(tag, json.dumps(row), json.dumps(cross[ratio]))
    i3 = {
        n: curve(r, "I3")
        for n, r in data.items()
        if n % 4 == 0 and n >= 8 and "I3" in r[0]["rows"][0]
    }
    if len(i3) >= 2:
        row = fit(i3, (0.15, 0.45))
        summary["fits"]["I3"] = {**row, "sizes": sorted(i3)}
        summary["crossings"]["I3"] = pair_crossings(i3)
        print("I3", json.dumps(row), json.dumps(summary["crossings"]["I3"]))
        methodology(
            i3,
            row,
            args.fig / "entanglement_I3_collapse.png",
            "Entanglement transition of the same Z2 circuits: tripartite mutual "
            "information of quarters, T = 4N",
            r"$I_3(A:B:C)$ (bits)",
            symbol="I_3",
        )
    for key in ("acc", "ridge", "S_half", "I3"):
        summary["curves"][key] = {
            n: dict(zip(("p", "mean", "err"), (x.tolist() for x in curve(r, key)),
                        strict=True))
            for n, r in data.items()
            if key in r[0]["rows"][0]
        }  # fmt: skip
    half = {n: curve(r, "S_half") for n, r in data.items() if n >= max(args.N_min, 6)}
    summary["fits"]["S_half (subtracted)"] = {
        **fit(half, (0.05, 0.5), subtract=True),
        "sizes": sorted(half),
    }
    print("S_half", json.dumps(summary["fits"]["S_half (subtracted)"]))
    summary["t_half"] = half_times(data)
    overview(data, cross, args.fig)
    (args.fig / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
