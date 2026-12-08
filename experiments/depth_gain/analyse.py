#!/usr/bin/env python3
"""Depth gain of the shot-limited R^2: FSS and figures.

Clifford: ``outputs/depth_gain/depth_gain_N<N>.npz`` from ``run.py``.
Haar: the runs of #348 (``experiments/haar_collapse_map/runs``), which store
``E[W(m)]`` at ``T = N, 2N, 4N``; ``E[2^-Delta]`` is ``(1 + E[W]) / 2^N``.

    uv run python experiments/depth_gain/analyse.py            # fit + figures
    uv run python experiments/depth_gain/analyse.py --plot-only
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

from QELM.evaluation.depth_gain import depth_gain
from QELM.evaluation.finite_size_scaling import (
    fit_collapse,
    quality_map,
)

HERE = Path(__file__).resolve().parent
LIT_CLIFFORD = {
    "label": "Gullans & Huse 2020 (Δ)",
    "p_c": 0.1598,
    "nu": 1.3,
    "p_c_err": 0.0,
    "nu_err": 0.0,
}
LIT_HAAR = {"label": "Δ collapse, same circuit (#378)", "p_c": 0.1685, "nu": 1.59}
MARKERS = "osD^vph"


def clifford_curves(out: Path, i1: int, i2: int, p_max: float) -> dict:
    curves = {}
    for f in sorted(
        out.glob("depth_gain_N*.npz"), key=lambda s: int(s.stem.split("N")[1])
    ):
        d = np.load(f)
        n = int(
            d["depths"][0] // (d["depths"][0] / int(json.loads(str(d["config"]))["n"]))
        )
        n = int(json.loads(str(d["config"]))["n"])
        m, s = depth_gain(d["delta"], i1, i2)
        keep = d["p"] <= p_max + 1e-9
        curves[n] = (d["p"][keep], m[keep], s[keep])
    return curves


def haar_curves(r1: int, r2: int, sizes: list[int]) -> dict:
    curves = {}
    for n in sizes:
        d = json.load(
            open(HERE.parent / "haar_collapse_map" / "runs" / f"haar_N{n}.json")
        )
        ps = np.array([q["p"] for q in d["per_p"]])

        def y(r: int) -> tuple[np.ndarray, np.ndarray]:
            w = np.array([q[f"weight_T{r}N"] for q in d["per_p"]])
            return (1 + w[:, 0]) / 2**n, w[:, 1] / 2**n

        (a, ea), (b, eb) = y(r1), y(r2)
        # Same samples at both depths: the errors are correlated; the sum of
        # the variances is an upper bound on the error of the difference.
        curves[n] = (ps, b - a, np.sqrt(ea**2 + eb**2))
    return curves


def fit(curves: dict, p0: float, nu0: float, pc_grid, nu_grid, rng) -> dict:
    c = fit_collapse(curves, p0, nu0, n_boot=40, rng=rng)
    q = quality_map(curves, pc_grid, nu_grid)
    qmin = float(np.nanmin(q))
    region = q <= 1.3 * qmin
    ii, jj = np.nonzero(region)
    return {
        "p_c": c.p_c,
        "nu": c.nu,
        "Q_min": c.quality,
        "p_c_boot_err": c.p_c_err,
        "nu_boot_err": c.nu_err,
        "p_c_range_13": [float(pc_grid[ii].min()), float(pc_grid[ii].max())],
        "nu_range_13": [float(nu_grid[jj].min()), float(nu_grid[jj].max())],
        "map": q.tolist(),
        "pc_grid": list(map(float, pc_grid)),
        "nu_grid": list(map(float, nu_grid)),
        "peak": {
            str(n): [float(p[np.argmax(y)]), float(np.max(y))]
            for n, (p, y, e) in curves.items()
        },
    }


def figure(
    curves: dict,
    res: dict,
    title: str,
    ylabel: str,
    path: Path,
    lit: dict | None,
    caption_note: str,
) -> None:
    sizes = sorted(curves)
    blues = plt.cm.Blues(np.linspace(0.4, 0.95, len(sizes)))
    fig, ax = plt.subplots(
        1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.15, 1, 1.05]}
    )
    pc, nu = res["p_c"], res["nu"]
    lo, hi = res["p_c_range_13"]
    # (a) observable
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
    a.set_ylabel(ylabel)
    a.set_title("(a) " + title, loc="left", fontsize=11)
    ins = a.inset_axes([0.62, 0.62, 0.35, 0.33])
    for k, n in enumerate(sizes):
        p, y, e = curves[n]
        m = (p > pc - 0.04) & (p < pc + 0.04)
        ins.errorbar(
            p[m], y[m], e[m], color=blues[k], marker=MARKERS[k], ms=2.5, lw=0.6
        )
    ins.axvspan(lo, hi, color="0.85", lw=0)
    ins.tick_params(labelsize=7)
    a.legend(
        fontsize=8, loc="upper left", title="This work", title_fontsize=8, frameon=False
    )
    # (b) collapse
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
            label=f"N = {n}",
        )
    b.set_xlabel(r"$(p - p_c)\,N^{1/\nu}$")
    b.set_ylabel(ylabel)
    b.set_title(
        f"(b) collapse, $p_c$ = {pc:.4f}, ν = {nu:.2f}", loc="left", fontsize=11
    )
    # (c) Q map
    c = ax[2]
    q = np.array(res["map"], dtype=float)
    g1, g2 = np.array(res["pc_grid"]), np.array(res["nu_grid"])
    qmin = np.nanmin(q)
    im = c.pcolormesh(
        g1,
        g2,
        q.T,
        cmap="Reds",
        norm=LogNorm(vmin=qmin, vmax=min(np.nanmax(q), 1e3 * qmin)),
        shading="auto",
    )
    c.contour(
        g1,
        g2,
        q.T,
        levels=[qmin * 1.0001, 1.3 * qmin],
        colors=["k", "k"],
        linestyles=["-", "--"],
        linewidths=0.9,
    )
    nlo, nhi = res["nu_range_13"]
    c.errorbar(
        [pc],
        [nu],
        xerr=[[pc - lo], [hi - pc]],
        yerr=[[nu - nlo], [nhi - nu]],
        fmt="o",
        color="tab:blue",
        ms=5,
        capsize=2,
        label=f"This work (depth gain): {pc:.4f}, {nu:.2f}",
    )
    if lit is not None:
        c.plot(
            [lit["p_c"]],
            [lit["nu"]],
            "s",
            color="tab:orange",
            ms=5,
            label=f"{lit['label']}: {lit['p_c']}, {lit['nu']}",
        )
    c.set_xlabel("$p_c$")
    c.set_ylabel("ν")
    c.set_title(
        "(c) Q($p_c$, ν), contours Q$_{min}$ and 1.3 Q$_{min}$", loc="left", fontsize=11
    )
    fig.colorbar(im, ax=c, label="Q")
    c.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.28, 1.0), frameon=False)
    fig.text(0.01, -0.02, caption_note, fontsize=8, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/depth_gain"))
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    fig_dir = HERE / "figures"
    fig_dir.mkdir(exist_ok=True)
    summary_path = fig_dir / "summary.json"
    rng = np.random.default_rng(0)
    # Clifford: depths [N, 2N, 3N, 4N, 6N] -> T1 = 2N (index 1), T2 = 4N (index 3)
    cl = clifford_curves(args.out, 1, 3, p_max=0.32)
    ha = haar_curves(2, 4, [6, 8, 10])
    if args.plot_only:
        summary = json.load(open(summary_path))
    else:
        summary = {
            "clifford_2N_4N": fit(
                cl,
                0.16,
                1.3,
                np.linspace(0.13, 0.19, 61),
                np.linspace(0.6, 2.4, 61),
                rng,
            ),
            "haar_2N_4N": fit(
                ha,
                0.165,
                1.3,
                np.linspace(0.12, 0.21, 61),
                np.linspace(0.4, 3.0, 61),
                rng,
            ),
        }
        json.dump(summary, open(summary_path, "w"), indent=1)
    note_c = (
        "Clifford periodic brickwork, Z measurement with probability p after every "
        "half-layer, no final readout. "
        "Depth gain G = E[2^-Δ(4N)] − E[2^-Δ(2N)], Δ = N − log2(1 + W(m)) from the "
        "Fourier weight W of the effect; "
        f"R²(K) ∝ E[2^-Δ] for K ≪ 2^N. N = {', '.join(map(str, sorted(cl)))}; p from "
        f"0.06 to 0.32 (step 0.01); "
        "error bars: standard error over circuits."
    )
    figure(
        cl,
        summary["clifford_2N_4N"],
        "Clifford: depth gain of R²(K = 1)",
        "G = E[2$^{-Δ(4N)}$] − E[2$^{-Δ(2N)}$]",
        fig_dir / "depth_gain_clifford.png",
        LIT_CLIFFORD,
        note_c,
    )
    note_h = (
        "Haar periodic brickwork (runs of #348), same protocol. G = E[2^-Δ(4N)] − "
        "E[2^-Δ(2N)] with E[2^-Δ] = (1 + E[W]) / 2^N. "
        "N = 6, 8, 10; p from 0.04 to 0.36 (N = 10: 0.06 to 0.32). Error bars: sum in"
        " quadrature of the two errors (upper bound)."
    )
    figure(
        ha,
        summary["haar_2N_4N"],
        "Haar: depth gain of R²(K = 1)",
        "G = E[2$^{-Δ(4N)}$] − E[2$^{-Δ(2N)}$]",
        fig_dir / "depth_gain_haar.png",
        LIT_HAAR,
        note_h,
    )
    for k in ("clifford_2N_4N", "haar_2N_4N"):
        s = summary[k]
        print(
            k,
            f"p_c={s['p_c']:.4f} "
            f"[{s['p_c_range_13'][0]:.4f},{s['p_c_range_13'][1]:.4f}]  "
            f"nu={s['nu']:.2f} [{s['nu_range_13'][0]:.2f},{s['nu_range_13'][1]:.2f}] "
            f"Q={s['Q_min']:.2f}",
            s["peak"],
        )


if __name__ == "__main__":
    main()
