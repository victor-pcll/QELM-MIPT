#!/usr/bin/env python3
"""I_2(A:C) and I_3(A:B:C) of quarters from R^2(K = 1): FSS and figures (#443).

Annealed (the main one, read off the scores): ``k~_X = log2(1 + E[W_X])``, with
``E[W_X] ∝ R^2_X(K = 1)`` (flat targets on ``X``, Haar inputs, #418), the mean
taken over circuits, records and positions; then ``I_2``, ``I_3`` from
:func:`QELM.evaluation.mutual_learnability.informations`. Quenched: the same
combination of ``log2(1 + W_X)`` sample by sample, then averaged.

    uv run python experiments/mutual_learnability/analyse_quarters.py [--plot-only]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from QELM.evaluation.finite_size_scaling import fit_collapse, quality_map
from QELM.evaluation.mutual_learnability import informations

HERE = Path(__file__).resolve().parent
MARKERS = "osD^vph<>"
LIT = {"label": "Gullans & Huse 2020 (Δ)", "p_c": 0.1598, "nu": 1.3}
NAMES = {0: "I_2(A:C)", 1: "-I_3(A:B:C)"}


def load(out: Path, model: str) -> dict:
    res = {}
    for f in sorted(out.glob(f"quarters_{model}_N*.npz")):
        d = np.load(f)
        res[int(f.stem.split("N")[1])] = d
    return dict(sorted(res.items()))


def observables(x: np.ndarray, model: str, depth: int, rng, n_boot: int = 200):
    """Annealed and quenched (I_2, -I_3): means and errors, each ``(n_p,)``."""
    x = x[:, :, depth].astype(float)  # (samples, p, starts, 7)
    w = 2.0**x - 1.0 if model == "clifford" else x
    s = w.shape[0]

    def annealed(ww: np.ndarray) -> np.ndarray:
        i2, i3 = informations(np.log2(1.0 + ww.mean(axis=(0, 2))))
        return np.stack([i2, -i3])

    ann = annealed(w)
    boot = np.array([annealed(w[rng.integers(0, s, s)]) for _ in range(n_boot)])
    ann_err = boot.std(axis=0)
    i2, i3 = informations(np.log2(1.0 + w))  # (samples, p, starts)
    q = np.stack([i2.mean(axis=2), -i3.mean(axis=2)])  # (2, samples, p)
    return ann, ann_err, q.mean(axis=1), q.std(axis=1, ddof=1) / np.sqrt(s)


def peak(p: np.ndarray, y: np.ndarray) -> float:
    j = int(np.argmax(y))
    sl = slice(max(j - 2, 0), min(j + 3, len(p)))
    a = np.polyfit(p[sl], y[sl], 2)
    return float(-a[1] / (2 * a[0])) if a[0] < 0 else float(p[j])


def fit(curves: dict, rng) -> dict:
    cc = {n: (p[e > 0], y[e > 0], e[e > 0]) for n, (p, y, e) in curves.items()}
    col = fit_collapse(cc, 0.16, 1.3, n_boot=30, rng=rng)
    g1, g2 = np.linspace(0.13, 0.20, 57), np.linspace(0.5, 2.6, 57)
    q = quality_map(cc, g1, g2)
    qmin = float(np.nanmin(q))
    ii, jj = np.nonzero(q <= 1.3 * qmin)
    return {
        "p_c": col.p_c,
        "nu": col.nu,
        "Q_min": col.quality,
        "p_c_range_13": [float(g1[ii].min()), float(g1[ii].max())],
        "nu_range_13": [float(g2[jj].min()), float(g2[jj].max())],
        "map": np.where(np.isfinite(q), q, np.nan).tolist(),
        "pc_grid": g1.tolist(),
        "nu_grid": g2.tolist(),
    }


def methodology(
    curves: dict, r: dict, ylab: str, title: str, path: Path, note: str, inset: bool
) -> None:
    sizes = sorted(curves)
    blues = plt.cm.Blues(np.linspace(0.4, 0.95, len(sizes)))
    fig, ax = plt.subplots(
        1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.15, 1, 1.05]}
    )
    pc, nu = r["p_c"], r["nu"]
    lo, hi = r["p_c_range_13"]
    a = ax[0]
    a.axvspan(lo, hi, color="0.85", lw=0, label="$p_c$ (Q ≤ 1.3 Q$_{min}$)")
    for k, n in enumerate(sizes):
        p, y, e = curves[n]
        a.errorbar(
            p,
            y,
            e,
            color=blues[k],
            marker=MARKERS[k],
            ms=4,
            lw=0.8,
            capsize=1.5,
            label=f"N = {n}",
        )
    a.set_xlabel("p")
    a.set_ylabel(ylab)
    a.set_title("(a) " + title, loc="left", fontsize=11)
    a.legend(
        fontsize=7.5,
        loc="upper right",
        title="This work",
        title_fontsize=8,
        frameon=False,
    )
    if inset:
        ins = a.inset_axes([0.1, 0.08, 0.32, 0.32])
        for k, n in enumerate(sizes):
            p, y, e = curves[n]
            m = (p > pc - 0.035) & (p < pc + 0.035)
            ins.errorbar(
                p[m], y[m], e[m], color=blues[k], marker=MARKERS[k], ms=2.5, lw=0.6
            )
        ins.axvspan(lo, hi, color="0.85", lw=0)
        ins.tick_params(labelsize=7)
    b = ax[1]
    for k, n in enumerate(sizes):
        p, y, e = curves[n]
        b.errorbar(
            (p - pc) * n ** (1 / nu),
            y,
            e,
            color=blues[k],
            marker=MARKERS[k],
            ms=4,
            lw=0.8,
            capsize=1.5,
        )
    b.set_xlabel(r"$(p - p_c)\,N^{1/\nu}$")
    b.set_ylabel(ylab)
    b.set_title(
        f"(b) collapse, $p_c$ = {pc:.4f}, ν = {nu:.2f}", loc="left", fontsize=11
    )
    c = ax[2]
    q = np.array(r["map"], dtype=float)
    g1, g2 = np.array(r["pc_grid"]), np.array(r["nu_grid"])
    qmin = np.nanmin(q)
    im = c.pcolormesh(
        g1,
        g2,
        q.T,
        cmap="Reds",
        shading="auto",
        norm=LogNorm(vmin=qmin, vmax=min(np.nanmax(q), 1e3 * qmin)),
    )
    c.contour(
        g1,
        g2,
        q.T,
        levels=[qmin * 1.0001, 1.3 * qmin],
        colors="k",
        linestyles=["-", "--"],
        linewidths=0.9,
    )
    nlo, nhi = r["nu_range_13"]
    c.errorbar(
        [pc],
        [nu],
        xerr=[[pc - lo], [hi - pc]],
        yerr=[[nu - nlo], [nhi - nu]],
        fmt="o",
        color="tab:blue",
        ms=5,
        capsize=2,
        label=f"This work ({ylab.split(' ')[0]}): {pc:.4f}, {nu:.2f}",
    )
    c.plot(
        [LIT["p_c"]],
        [LIT["nu"]],
        "s",
        color="tab:orange",
        ms=5,
        label=f"{LIT['label']}: {LIT['p_c']}, {LIT['nu']}",
    )
    c.set_xlabel("$p_c$")
    c.set_ylabel("ν")
    c.set_title(
        "(c) Q($p_c$, ν), contours Q$_{min}$ and 1.3 Q$_{min}$", loc="left", fontsize=11
    )
    fig.colorbar(im, ax=c, label="Q")
    c.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.28, 1.0), frameon=False)
    fig.text(0.01, -0.02, note, fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def haar_figure(hc: dict, cl2: dict, path: Path, note: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sizes = sorted(hc)
    blues = plt.cm.Blues(np.linspace(0.5, 0.95, len(sizes)))
    for o, a in enumerate(ax):
        for k, n in enumerate(sizes):
            p, y, e = hc[n][o]
            a.errorbar(
                p,
                y,
                e,
                color=blues[k],
                marker=MARKERS[k],
                ms=4,
                lw=0.9,
                capsize=1.5,
                label=f"Haar, N = {n}",
            )
        for k, n in enumerate([m for m in sorted(cl2) if m <= 32]):
            p, y, e = cl2[n][o]
            a.plot(
                p,
                y,
                color="0.6",
                ls=":",
                marker=MARKERS[k],
                ms=3,
                mfc="white",
                lw=0.8,
                label=f"Clifford, N = {n}",
            )
        a.set_xlabel("p")
        a.set_ylabel(NAMES[o] + " (annealed, bits)")
        a.set_title(
            f"({'ab'[o]}) {NAMES[o]} from R²(K = 1), T = 2N", loc="left", fontsize=11
        )
        a.legend(fontsize=7.5, frameon=False)
    fig.text(0.01, -0.02, note, fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/mutual_learnability"))
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)
    spath = figs / "summary_quarters.json"
    rng = np.random.default_rng(0)
    cl, ha = load(a.out, "clifford"), load(a.out, "haar")
    # curves[(model, depth_ratio, kind)][obs][N] = (p, y, e)
    curves: dict = {}
    for model, data in (("clifford", cl), ("haar", ha)):
        for n, d in data.items():
            for di, t in enumerate(d["depths"]):
                ann, ae, qu, qe = observables(d["x"], model, di, rng)
                for kind, y, e in (("annealed", ann, ae), ("quenched", qu, qe)):
                    key = (model, int(t // n), kind)
                    curves.setdefault(key, {0: {}, 1: {}})
                    for o in (0, 1):
                        curves[key][o][n] = (d["p"], y[o], e[o])
    if a.plot_only:
        summary = json.load(open(spath))
    else:
        summary = {}
        for (model, r, kind), obs in curves.items():
            for o in (0, 1):
                c = obs[o]
                tag = f"{model}_T{r}N_{kind}_{'I2' if o == 0 else 'mI3'}"
                entry = {
                    "peak": {str(n): peak(p, y) for n, (p, y, e) in c.items()},
                    "max": {str(n): float(y.max()) for n, (p, y, e) in c.items()},
                    "curves": {
                        str(n): [p.tolist(), y.tolist(), e.tolist()]
                        for n, (p, y, e) in c.items()
                    },
                }
                if model == "clifford" and len(c) >= 3:
                    entry["fit"] = fit(c, rng)
                summary[tag] = entry
        json.dump(summary, open(spath, "w"), indent=1)
    base = (
        "Clifford periodic brickwork, Z measurement with probability p after every "
        "half-layer, no final readout, maximally mixed input. Quarters A, B, C "
        "consecutive (A, C antipodal). Annealed: k~_X = log2(1 + E[W_X]), E[W_X] "
        "∝ R²_X(K = 1); errors: bootstrap over circuits (annealed) or standard "
        "error (quenched). N = " + ", ".join(map(str, sorted(cl))) + "."
    )
    for kind in ("annealed", "quenched"):
        how = (
            "log2(1 + E[W_X]) over circuits, from R²_X(K = 1) averaged"
            if kind == "annealed"
            else "log2(1 + W_X) circuit by circuit, then averaged"
        )
        for o, ylab, ttl, ins in (
            (0, "I_2(A:C) (bits)", f"I_2 of antipodal quarters, {kind}, T = 4N", False),
            (1, "-I_3(A:B:C) (bits)", f"-I_3 of quarters, {kind}, T = 4N", True),
        ):
            tag = f"clifford_T4N_{kind}_{'I2' if o == 0 else 'mI3'}"
            if tag in summary and "fit" in summary[tag]:
                c = {
                    int(n): tuple(np.array(v) for v in vals)
                    for n, vals in summary[tag]["curves"].items()
                }
                name = f"quarters_clifford_{'I2' if o == 0 else 'I3'}_{kind}.png"
                methodology(
                    c,
                    summary[tag]["fit"],
                    ylab,
                    ttl,
                    figs / name,
                    base.replace(
                        "Annealed: k~_X = log2(1 + E[W_X]), E[W_X] ∝ R²_X(K = 1)",
                        f"{kind.capitalize()}: k_X = {how}",
                    ),
                    ins,
                )
    if ("haar", 2, "annealed") in curves and ("clifford", 2, "annealed") in curves:
        hc = {
            n: [curves[("haar", 2, "annealed")][o][n] for o in (0, 1)]
            for n in curves[("haar", 2, "annealed")][0]
        }
        c2 = {
            n: [curves[("clifford", 2, "annealed")][o][n] for o in (0, 1)]
            for n in curves[("clifford", 2, "annealed")][0]
        }
        haar_figure(
            hc,
            c2,
            figs / "quarters_haar.png",
            "Haar periodic brickwork, exact Kraus operator, T = 2N, no final "
            "readout; W_X(m) = 2^|X| Tr[e_X²] − 1. Haar N = "
            + ", ".join(map(str, sorted(hc)))
            + "; grey dotted: Clifford at the same T. Errors: bootstrap.",
        )
    for tag, e in summary.items():
        fitpart = ""
        if "fit" in e:
            f = e["fit"]
            fitpart = (
                f" | p_c={f['p_c']:.4f} {f['p_c_range_13']} nu={f['nu']:.2f} "
                f"{f['nu_range_13']} Q={f['Q_min']:.2f}"
            )
        print(
            tag,
            {k: round(v, 4) for k, v in e["peak"].items()},
            {k: round(v, 3) for k, v in e["max"].items()},
            fitpart,
        )


if __name__ == "__main__":
    main()
