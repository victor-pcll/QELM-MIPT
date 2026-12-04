"""Report figure of issue #422: the Haar MIPT read off the ridge learnability R^2.

Observable: the normalised flat-task learnability ``Y = R^2 / R^2_pure`` of
the ridge ``(J + lambda)^-1 phi / K`` with the matched i.i.d. prior,
``lambda = (2^N + 1) / K`` (#418, exact formula
:func:`QELM.evaluation.synthetic_tasks.task_r2`, validated in #420).

(a) Clean case, ``K = 1``: ``Y = E_0[W] / (2^N - 1)`` up to a relative bias
    ``<= mu_bar / lambda^2`` (:func:`one_shot_y`), measured from the Born
    samples of ``Delta_2`` of ``pc_nu_no_readout`` (``W = 2^(N - Delta_2) - 1``,
    ``N = 4-12``, ``T = 4N``). Crossing and Houdayer-Hartmann collapse of
    ``N = 6-12`` give ``p_c`` and ``nu``.
(b) Failing case, ``K = 128``: ``task_r2`` on the spectra of #407
    (``N = 4, 6, 8``, Richardson ``2 f(S) - f(S/2)``); no pair crosses.
(c) Phase diagram in ``(p, K)``: ``Y_8 - Y_6`` from a weighted cubic fit in
    ``p`` of each size at each ``K``; its zero line is the crossing ``p*(K)``.

    uv run python experiments/r2_transition/figure.py \\
        --pc-runs /path/to/pc-nu-no-readout/runs \\
        --born-runs /path/to/born-budget-407/runs
    uv run python experiments/r2_transition/figure.py --plot-only
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from QELM.evaluation.finite_size_scaling import Curve, crossings  # noqa: E402
from QELM.evaluation.mincut_graph import periodic_mincut  # noqa: E402
from QELM.evaluation.synthetic_tasks import (  # noqa: E402
    one_shot_bias_bound,
    one_shot_y,
    pure_r2,
    task_r2,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
SIZES_A = (4, 6, 8, 10, 12)  # stored; the fit uses FIT_SIZES
FIT_SIZES = (6, 8, 10, 12)
FIT_WINDOW = (0.12, 0.22)
K_FAIL = 128  # top of the (p, K) grid, stored in the summary
MASKS = 4000  # measurement patterns per p for the K = infinity panel
SIZES_B = (4, 6, 8)
SHOTS = np.unique(
    np.concatenate([np.logspace(0, np.log10(K_FAIL), 57), 2.0 ** np.arange(8)])
)
CUBIC_WINDOW = (0.08, 0.30)  # fit range of the cubic in p (panel c)
HEAT_P = np.linspace(0.10, 0.24, 141)
MARK_K = (1, 2, 4, 8, 16, 32, 64)
DELTA2 = (0.1705, 0.0030, 1.59, 0.14)  # Delta_2, same circuit, N = 8-12 (report)
DARK = "#08306b"
MARKERS = {4: "v", 6: "o", 8: "s", 10: "^", 12: "D"}
STY = {"ms": 2.6, "lw": 0.8, "elinewidth": 0.7, "capsize": 0}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
    }
)


def pc_nu_module() -> Any:
    """``pc_nu_no_readout/figures.py`` (HH optimum and 1.3 Q_min region)."""
    name = "pc_nu_figures"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE.parent / "pc_nu_no_readout" / "figures.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def blues(sizes: tuple[int, ...]) -> dict[int, Any]:
    """Blue gradient, light = small N, dark = large N (over N = 4-12)."""
    cmap = plt.get_cmap("Blues")
    vals = np.linspace(0.38, 0.95, len(SIZES_A))
    return {n: cmap(vals[SIZES_A.index(n)]) for n in sizes}


def fmt(v: float, e: float) -> str:
    """``v(e)`` with one or two significant digits on the error."""
    k = max(0, -int(math.floor(math.log10(e))))
    k += 1 if round(e * 10**k) < 3 else 0
    return f"{v:.{k}f}({round(e * 10**k)})"


def window(c: Curve, lo: float, hi: float) -> Curve:
    m = (c[0] >= lo - 1e-9) & (c[0] <= hi + 1e-9)
    return (c[0][m], c[1][m], c[2][m])


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def one_shot_curves(pc_runs: Path) -> dict[int, Curve]:
    """``Y(p)`` at ``K = 1`` from the Born samples of ``Delta_2`` (T = 4N)."""
    out: dict[int, Curve] = {}
    for n in SIZES_A:
        run = json.loads((pc_runs / f"haar_N{n}.json").read_text())
        p, y, e = [], [], []
        for row in run["per_p"]:
            if "samples_delta_T4N" not in row:
                continue
            delta = np.array(row["samples_delta_T4N"], dtype=float)
            mean, err = one_shot_y(2.0 ** (n - delta) - 1, n)
            p.append(row["p"])
            y.append(mean)
            e.append(err)
        order = np.argsort(p)
        out[n] = (np.array(p)[order], np.array(y)[order], np.array(e)[order])
    return out


def theory_grid(born_runs: Path) -> dict[str, Any]:
    """``Y(p, K)`` of ``task_r2`` on the #407 spectra (mean, error over circuits)."""
    grid: dict[str, Any] = {"K": SHOTS.tolist(), "N": {}}
    for n in SIZES_B:
        f = born_runs / f"haar_N{n}.json"
        if f.exists():
            run = json.loads(f.read_text())
        else:
            with gzip.open(born_runs / f"haar_N{n}.json.gz", "rt") as fh:
                run = json.load(fh)
        s2 = 1.0 / (2.0**n + 1)
        lam = 1.0 / (SHOTS * s2)
        norm = pure_r2(n, SHOTS, s2)
        ps = sorted(run["runs"], key=float)
        mean, err = [], []
        for key in ps:
            v = []
            for r in run["runs"][key]:
                full = task_r2(np.array(r["mu"]), lam, SHOTS, s2, 4**n - 1)
                half = task_r2(np.array(r["mu_half"]), lam, SHOTS, s2, 4**n - 1)
                v.append((2 * full - half) / norm)
            arr = np.array(v)
            mean.append(arr.mean(axis=0).tolist())
            err.append((arr.std(axis=0, ddof=1) / np.sqrt(len(arr))).tolist())
        grid["N"][str(n)] = {"p": [float(x) for x in ps], "mean": mean, "err": err}
        del run
        print(f"spectra N={n} done", flush=True)
    return grid


def grid_curve(grid: dict[str, Any], n: int, k: float) -> Curve:
    ki = int(np.argmin(np.abs(np.array(grid["K"]) - k)))
    per = grid["N"][str(n)]
    return (
        np.array(per["p"]),
        np.array(per["mean"])[:, ki],
        np.array(per["err"])[:, ki],
    )


def cubic(c: Curve, rng: np.random.Generator | None = None) -> np.ndarray:
    """Weighted cubic fit of ``Y(p)`` in ``CUBIC_WINDOW``, evaluated on HEAT_P.

    With ``rng``, the points are first redrawn within their error bars.
    """
    p, y, e = window(c, *CUBIC_WINDOW)
    if rng is not None:
        y = y + rng.normal(size=y.shape) * e
    return np.polyval(np.polyfit(p, y, 3, w=1 / e), HEAT_P)


def chi2_cubic(c: Curve) -> float:
    p, y, e = window(c, *CUBIC_WINDOW)
    coef = np.polyfit(p, y, 3, w=1 / e)
    return float(np.sum(((y - np.polyval(coef, p)) / e) ** 2) / (len(p) - 4))


def zero_crossing(d: np.ndarray) -> float | None:
    """Largest ``p`` where ``d`` goes from negative to positive."""
    idx = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    if len(idx) == 0:
        return None
    i = int(idx[-1])
    return float(HEAT_P[i] - d[i] * (HEAT_P[i + 1] - HEAT_P[i]) / (d[i + 1] - d[i]))


def rank_curves(ps: np.ndarray) -> dict[int, Curve]:
    """``K Y`` for ``K -> infinity`` from the exact Haar rank ``2^C - 1``.

    Once ``lambda = (2^N + 1) / K`` is far below every non-zero eigenvalue of
    ``J``, the formula of :func:`task_r2` at the matched ``lambda`` gives
    ``R^2 = (1 + 1/K) rank J / D``, so
    ``Y = R^2 / R^2_pure = (1 + 1/K) (2^C - 1) (2^N + 1) / (K (2^N - 1))`` and
    ``K Y -> (2^C - 1) (2^N + 1) / (2^N - 1)``, independent of ``K``. Mean and
    standard error over ``MASKS`` measurement patterns per ``p``.
    """
    out: dict[int, Curve] = {}
    for n in FIT_SIZES:
        rng = np.random.default_rng([422, n])
        y, e = [], []
        for p in ps:
            cut = np.array(
                [periodic_mincut(rng.random((4 * n, n)) < p) for _ in range(MASKS)]
            )
            v = (2.0**cut - 1) * (2.0**n + 1) / (2.0**n - 1)
            y.append(v.mean())
            e.append(v.std(ddof=1) / np.sqrt(len(v)))
        out[n] = (np.asarray(ps, dtype=float), np.array(y), np.array(e))
        print(f"min cut N={n} done", flush=True)
    return out


def analyse(pc_runs: Path, born_runs: Path) -> dict[str, Any]:
    mod = pc_nu_module()
    a = one_shot_curves(pc_runs)
    fit_c = {n: window(a[n], *FIT_WINDOW) for n in FIT_SIZES}
    best = mod.fit(fit_c, False)
    wp, wn = mod.region(fit_c, False, best)
    cr_a = crossings(fit_c)
    grid = theory_grid(born_runs)
    fail = {n: window(grid_curve(grid, n, K_FAIL), 0.10, 0.24) for n in SIZES_B}
    fbest = mod.fit(fail, False)
    k1 = {n: window(grid_curve(grid, n, 1), 0.10, 0.24) for n in SIZES_B}
    inf_c = rank_curves(window(a[FIT_SIZES[0]], 0.10, 0.30)[0])
    # Best collapse of log10(K Y), the same Houdayer-Hartmann fit as (a).
    log_c = {
        n: (c[0], np.log10(c[1]), c[2] / (c[1] * np.log(10))) for n, c in inf_c.items()
    }
    ibest = mod.fit(log_c, False)
    # Phase diagram: Y_8 - Y_6 from cubic fits, and bootstrapped zero line.
    heat = []
    chi2 = {n: [] for n in (6, 8)}
    for k in grid["K"]:
        c6, c8 = grid_curve(grid, 6, k), grid_curve(grid, 8, k)
        heat.append((cubic(c8) - cubic(c6)).tolist())
        chi2[6].append(chi2_cubic(c6))
        chi2[8].append(chi2_cubic(c8))
    rng = np.random.default_rng(422)
    marks = []
    for k in MARK_K:
        c6, c8 = grid_curve(grid, 6, k), grid_curve(grid, 8, k)
        p0 = zero_crossing(cubic(c8) - cubic(c6))
        boot = [zero_crossing(cubic(c8, rng) - cubic(c6, rng)) for _ in range(400)]
        ok = np.array([b for b in boot if b is not None])
        marks.append(
            {
                "K": k,
                "p_star": p0,
                "p_star_err": float(ok.std()) if len(ok) > 10 else None,
                "found_fraction": len(ok) / len(boot),
            }
        )
    # mu_bar <= 1 since 0 <= J <= 1: a bound valid at every p.
    bias = {str(n): one_shot_bias_bound(1.0, n) for n in SIZES_A}
    return {
        "observable": "Y = R^2 / R^2_pure, ridge (J + lambda)^-1 phi / K, "
        "lambda = (2^N + 1) / K (matched i.i.d. Haar prior), flat targets",
        "circuit": "periodic Haar brickwork, Z measurement with probability p "
        "after every half-layer, T = 4N, no final readout",
        "clean": {
            "K": 1,
            "source": "Born samples of Delta_2 (pc-nu-no-readout runs), "
            "Y = mean(2^(N - Delta_2) - 1) / (2^N - 1)",
            "curves": {str(n): [c.tolist() for c in a[n]] for n in SIZES_A},
            "fit_sizes": list(FIT_SIZES),
            "p_window": list(FIT_WINDOW),
            "p_c": best[0],
            "nu": best[1],
            "Q_min": best[2],
            "p_c_err": wp,
            "nu_err": wn,
            "crossings": {f"{x}/{y}": v for (x, y), v in cr_a.items()},
            "relative_bias_bound": bias,
            "delta2_report": dict(zip(("p_c", "p_c_err", "nu", "nu_err"), DELTA2)),
            "spectra_K1_check": {str(n): [c.tolist() for c in k1[n]] for n in SIZES_B},
        },
        "infinite": {
            "K": "infinity (lambda -> 0+)",
            "source": "exact Haar rank 2^C of the span of the effects, C the "
            f"periodic min cut, {MASKS} measurement patterns per p",
            "observable": "K Y = (2^C - 1) (2^N + 1) / (2^N - 1), the K -> infinity "
            "limit of K R^2 / R^2_pure (lambda far below the spectrum of J)",
            "curves": {str(n): [c.tolist() for c in inf_c[n]] for n in FIT_SIZES},
            "crossings": {f"{x}/{y}": v for (x, y), v in crossings(inf_c).items()},
            "collapse_of_log10": {"p_c": ibest[0], "nu": ibest[1], "Q_min": ibest[2]},
        },
        "k128": {
            "K": K_FAIL,
            "source": "task_r2 on the #407 spectra, Richardson 2 f(S) - f(S/2)",
            "curves": {str(n): [c.tolist() for c in fail[n]] for n in SIZES_B},
            "crossings": {f"{x}/{y}": v for (x, y), v in crossings(fail).items()},
            "p_c": fbest[0],
            "nu": fbest[1],
            "Q_min": fbest[2],
        },
        "heatmap": {
            "K": grid["K"],
            "p": HEAT_P.tolist(),
            "y8_minus_y6": heat,
            "cubic_window": list(CUBIC_WINDOW),
            "chi2_dof_cubic": {str(n): v for n, v in chi2.items()},
            "zero_line": marks,
        },
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def as_curve(raw: list[list[float]]) -> Curve:
    return (np.array(raw[0]), np.array(raw[1]), np.array(raw[2]))


def figure(s: dict[str, Any], out: Path) -> None:
    cl, fl, hm = s["clean"], s["infinite"], s["heatmap"]
    pc, nu, dpc, dnu = cl["p_c"], cl["nu"], cl["p_c_err"], cl["nu_err"]
    fig, axs = plt.subplots(
        1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.18]}
    )

    # (a) clean case
    ax = axs[0]
    cols = blues(tuple(cl["fit_sizes"]))
    for n in cl["fit_sizes"]:
        p, y, e = window(as_curve(cl["curves"][str(n)]), 0.10, 0.30)
        ax.errorbar(p, y, e, fmt=MARKERS[n] + "-", color=cols[n], label=f"$N={n}$",
                    **STY)  # fmt: skip
    ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
    ax.axvline(pc, color="0.35", lw=0.7, ls="--")
    ax.set_xlim(0.095, 0.305)
    ax.set_ylim(0.2, 1.02)
    ax.set_xlabel("$p$")
    ax.set_ylabel(r"$Y=R^2/R^2_{\rm pure}$")
    ax.set_title(r"(a) $K=1$: transition", fontsize=8, loc="left")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, labelspacing=0.2)
    ins = ax.inset_axes([0.56, 0.2, 0.41, 0.33])
    for n in cl["fit_sizes"]:
        p, y, e = as_curve(cl["curves"][str(n)])
        x = (p - pc) * n ** (1 / nu)
        k = np.abs(x) <= 1.6
        ins.errorbar(x[k], y[k], e[k], fmt=MARKERS[n] + "-", color=cols[n], ms=1.5,
                     lw=0.5, elinewidth=0.5, capsize=0)  # fmt: skip
    ins.axvline(0, color="0.35", lw=0.6, ls="--")
    ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=6, labelpad=1)
    ins.tick_params(labelsize=5.5, pad=1.5)
    ins.locator_params(axis="both", nbins=3)
    ax.text(0.56, 0.57, rf"$p_c={fmt(pc, dpc)}$" + "\n" + rf"$\nu={fmt(nu, dnu)}$"
            + "\n" + rf"$Q_{{\min}}={cl['Q_min']:.1f}$", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.5)  # fmt: skip

    # (b) failing case, same layout as (a)
    ax = axs[1]
    for key, raw in fl["curves"].items():
        n = int(key)
        p, y, e = as_curve(raw)
        ax.errorbar(p, y, e, fmt=MARKERS[n] + "-", color=cols[n], label=f"$N={n}$",
                    **STY)  # fmt: skip
    ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
    ax.axvline(pc, color="0.35", lw=0.7, ls="--")
    ax.set_yscale("log")
    ax.set_xlim(0.095, 0.305)
    ally = np.concatenate([as_curve(r)[1] for r in fl["curves"].values()])
    ax.set_ylim(ally.min() / 3e4, ally.max() * 30)  # room for legend and inset
    ax.set_xlabel("$p$")
    ax.set_ylabel(r"$K\,Y$ ($K\to\infty$)")
    ax.set_title(r"(b) $K\to\infty$: no crossing", fontsize=8, loc="left")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, labelspacing=0.2,
              ncol=2, columnspacing=0.8)  # fmt: skip
    fb = fl["collapse_of_log10"]
    ins = ax.inset_axes([0.56, 0.15, 0.41, 0.22])
    for key, raw in fl["curves"].items():
        n = int(key)
        p, y, e = as_curve(raw)
        x = (p - fb["p_c"]) * n ** (1 / fb["nu"])
        ins.errorbar(x, y, e, fmt=MARKERS[n] + "-", color=cols[n], ms=1.5, lw=0.5,
                     elinewidth=0.5, capsize=0)  # fmt: skip
    ins.set_yscale("log")
    ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=6, labelpad=1)
    ins.tick_params(labelsize=5.5, pad=1.5)
    ins.locator_params(axis="x", nbins=3)
    q_exp = int(np.floor(np.log10(fb["Q_min"])))
    q_txt = rf"{fb['Q_min'] / 10**q_exp:.1f}\times10^{{{q_exp}}}"
    ins.set_title(rf"best collapse, $Q_{{\min}}={q_txt}$", fontsize=5.5, loc="right",
                  pad=2)  # fmt: skip

    # (c) phase diagram
    ax = axs[2]
    kk, pp = np.array(hm["K"]), np.array(hm["p"])
    z = np.array(hm["y8_minus_y6"])
    vmax = float(np.nanpercentile(np.abs(z), 97))
    m = ax.pcolormesh(pp, kk, z, cmap="RdBu", shading="nearest", rasterized=True,
                      norm=TwoSlopeNorm(0.0, vmin=-vmax, vmax=vmax))  # fmt: skip
    ax.contour(pp, kk, z, levels=[0.0], colors="k", linewidths=1.0)
    pts = [r for r in hm["zero_line"] if r["p_star"] is not None and r["p_star_err"]]
    ax.errorbar([r["p_star"] for r in pts], [r["K"] for r in pts],
                xerr=[r["p_star_err"] for r in pts], fmt="o", color="k", mfc="white",
                ms=2.8, mew=0.6, elinewidth=0.7, capsize=0)  # fmt: skip
    ax.errorbar(pc, 1.0, xerr=dpc, fmt="o", color=DARK, mec="white", mew=0.5,
                ms=4, elinewidth=0.9, capsize=1.5, zorder=5, clip_on=False)  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(kk.min() * 0.92, kk.max() * 1.09)
    ax.set_xlim(pp.min(), pp.max())
    ax.set_xlabel("$p$")
    ax.set_ylabel("shots per input $K$")
    ax.set_title("(c) phase diagram", fontsize=8, loc="left")
    ax.text(
        0.104,
        2.0,
        "mixed\nno inference",
        fontsize=6.5,
        color="#67001f",
        linespacing=1.0,
    )
    ax.text(
        0.19, 2.0, "pure\ninference", fontsize=6.5, color="#053061", linespacing=1.0
    )
    ax.text(0.235, 1.12, "(a)", fontsize=6.5, ha="right", va="bottom")
    cb = fig.colorbar(m, ax=ax, pad=0.02)
    cb.set_label(r"$Y(N{=}8)-Y(N{=}6)$", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    fig.tight_layout(pad=0.3, w_pad=0.9)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_r2_transition.pdf", dpi=300)
    fig.savefig(out / "fig_r2_transition.png", dpi=250)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pc-runs", type=Path)
    parser.add_argument("--born-runs", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    path = args.out / "summary.json"
    if args.plot_only:
        summary = json.loads(path.read_text())
    else:
        if args.pc_runs is None or args.born_runs is None:
            parser.error("--pc-runs and --born-runs are needed without --plot-only")
        summary = analyse(args.pc_runs, args.born_runs)
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1))
    figure(summary, args.out)
    cl = summary["clean"]
    print(
        f"K=1: p_c = {cl['p_c']:.4f} +- {cl['p_c_err']:.4f}, "
        f"nu = {cl['nu']:.3f} +- {cl['nu_err']:.3f}, Q_min = {cl['Q_min']:.2f}"
    )
    print(f"K=inf: crossings {summary['infinite']['crossings']}")


if __name__ == "__main__":
    main()
