"""Figures of issue #407: ridge lambda > 0 and shot budget K in Haar circuits.

Figure 1 (``figures/deff_crossover.png``), from the spectra of ``run.py``
(``N = 4, 6, 8``, ``T = 4N``): ``eta(lambda) = d_eff(lambda) / (2^N - 1)``
against ``p`` at a small and a large ``lambda``, and the crossing of
neighbouring sizes against ``lambda``.

Figure 2 (``figures/haar_anneal_T4N.png``), from the runs of
``experiments/pc_nu_no_readout`` (``N = 4`` to 12, ``T = 4N``): finite-size
scaling of the limit ``lambda >> mu_max``, ``lambda d_eff -> Tr J = E[W]``,
i.e. of ``E[2^-Delta] = (1 + E[W]) / 2^N`` (crossing, collapse and
Houdayer-Hartmann map, style of ``pc_nu_no_readout/figures.py``).

    uv run python experiments/born_budget/analyse.py \
        --runs experiments/born_budget/runs \
        --pc-nu-runs experiments/pc_nu_no_readout/runs
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.born_spectrum import effective_dimension  # noqa: E402
from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    crossing_errors,
    crossings,
)

HERE = Path(__file__).resolve().parent
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
LAMBDAS = np.logspace(-2, 2, 33)
SMALL = 0.03  # lambda of panel (a) of figure 1
LAM_B = 3.0  # lambda of panel (b) of figure 1
LAM_C = (0.25, 100.0)  # lambda range of panel (c)
INF_X = 300.0  # where lambda = inf is drawn in panel (c)
P_WINDOW = (0.10, 0.24)  # p of the crossings and collapses
P_ZOOM = (0.095, 0.245)
P_DELTA = (0.1685, 0.0022)  # p_c of Delta, T = 4N, N = 4-12 (pc_nu_no_readout)
NU_DELTA = (1.59, 0.09)  # nu of Delta, same runs
CONVERGED = 0.9  # d_eff of S/2 records over that of S, min over p


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load_spectra(runs: Path) -> dict[int, dict[str, Any]]:
    """``{N: run}`` of the ``run.py`` outputs."""
    out = {}
    for path in sorted(runs.glob("haar_N*.json")):
        run = json.loads(path.read_text())
        out[int(run["n"])] = run
    return dict(sorted(out.items()))


def eta_curves(
    run: dict[str, Any], lambdas: np.ndarray, key: str = "mu"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``p``, mean and error over circuits of ``d_eff(lambda) / (2^N - 1)``.

    ``key`` is ``"mu"`` (all ``S`` records), ``"mu_half"`` (first ``S / 2``)
    or ``"richardson"``: ``2 d_eff(S) - d_eff(S / 2)`` per circuit, which
    removes the ``1 / S`` part of the finite-``S`` bias (the bias of
    ``d_eff(J_S)`` halves when ``S`` doubles, checked with ``S = 4096``).

    Returns arrays of shape ``(P,)``, ``(P, L)``, ``(P, L)``.
    """
    n = int(run["n"])
    ps = sorted(run["runs"], key=float)

    def one(r: dict[str, Any]) -> np.ndarray:
        if key == "richardson":
            full = effective_dimension(np.array(r["mu"]), lambdas)
            return 2 * full - effective_dimension(np.array(r["mu_half"]), lambdas)
        return effective_dimension(np.array(r[key]), lambdas)

    mean, err = [], []
    for k in ps:
        v = np.array([one(r) for r in run["runs"][k]]) / (2**n - 1)
        mean.append(v.mean(axis=0))
        err.append(v.std(axis=0, ddof=1) / np.sqrt(len(v)))
    return np.array([float(k) for k in ps]), np.array(mean), np.array(err)


def anneal_curve(run: dict[str, Any]) -> Curve:
    """``E[2^-Delta] = (1 + E[W]) / 2^N`` of the ``run.py`` records, per ``p``."""
    n = int(run["n"])
    ps = sorted(run["runs"], key=float)
    per = [
        np.array([np.mean(1 + np.array(r["weight"])) / 2**n for r in run["runs"][k]])
        for k in ps
    ]
    return (
        np.array([float(k) for k in ps]),
        np.array([v.mean() for v in per]),
        np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in per]),
    )


def limit_curve(run: dict[str, Any]) -> Curve:
    """``f = E[W] / (2^N - 1)``: the exact ``lambda -> inf`` limit of ``lambda eta``.

    ``lambda d_eff(lambda) -> Tr J_S = mean W`` record by record, so this is
    the limit of the plotted ``lambda eta`` with the same normalisation.
    """
    n = int(run["n"])
    ps = sorted(run["runs"], key=float)
    per = [
        np.array([np.mean(r["weight"]) / (2**n - 1) for r in run["runs"][k]])
        for k in ps
    ]
    return (
        np.array([float(k) for k in ps]),
        np.array([v.mean() for v in per]),
        np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in per]),
    )


def window(curve: Curve, lo: float = P_WINDOW[0], hi: float = P_WINDOW[1]) -> Curve:
    """Points of a curve with ``lo <= p <= hi``."""
    keep = (curve[0] >= lo - 1e-9) & (curve[0] <= hi + 1e-9)
    return (curve[0][keep], curve[1][keep], curve[2][keep])


def pc_nu_module() -> Any:
    """The ``pc_nu_no_readout/figures.py`` module (HH fit, region, figure style)."""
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


def hh_collapse(curves: dict[int, Curve]) -> dict[str, float]:
    """Houdayer-Hartmann collapse: ``p_c``, ``nu``, ``Q_min``, 1.3 ``Q_min`` widths."""
    mod = pc_nu_module()
    best = mod.fit(curves, False)
    wp, wn = mod.region(curves, False, best)
    return {"p_c": best[0], "nu": best[1], "Q_min": best[2],
            "p_c_err": wp, "nu_err": wn}  # fmt: skip


def figure_crossover(
    spectra: dict[int, dict[str, Any]], pc_nu_runs: Path, out: Path
) -> dict[str, Any]:
    """Figure 1 and its summary.

    (a) ``eta`` at a small ``lambda``; (b) ``lambda eta`` at ``LAM_B`` with its
    exact ``lambda -> inf`` limit ``E[W] / (2^N - 1)``; (c) the crossing
    ``p*`` of neighbouring sizes and the Houdayer-Hartmann collapse ``p_c`` of
    all sizes against ``lambda``, with the ``lambda = inf`` values of the same
    records and the collapse of ``N = 4`` to 12 (``pc_nu_no_readout``).
    """
    sizes = list(spectra)
    cols = blues(len(sizes))
    lam_all = np.unique(np.concatenate([LAMBDAS, [SMALL, LAM_B]]))
    raw = {n: eta_curves(spectra[n], lam_all) for n in sizes}
    half = {n: eta_curves(spectra[n], lam_all, "mu_half") for n in sizes}
    conv = {n: (half[n][1] / np.maximum(raw[n][1], 1e-300)).min(axis=0) for n in sizes}
    # Panels (b) to (d): S -> inf by Richardson, 2 d_eff(S) - d_eff(S / 2).
    data = {n: eta_curves(spectra[n], lam_all, "richardson") for n in sizes}
    limit = {n: limit_curve(spectra[n]) for n in sizes}
    fig, axes = plt.subplots(
        1, 4, figsize=(21.5, 4.9), gridspec_kw={"width_ratios": [1, 1.1, 1.35, 0.8]}
    )

    # (a) small lambda: rank-dominated.
    ax = axes[0]
    j = int(np.argmin(abs(lam_all - SMALL)))
    for col, n in zip(cols, sizes, strict=True):
        p, m, e = raw[n]
        ok = conv[n][j] >= CONVERGED
        ax.errorbar(p, m[:, j], yerr=e[:, j], fmt="o", color=col,
                    mfc=col if ok else "white", ls="-" if ok else "--",
                    label=f"N = {n}", **STYLE)  # fmt: skip
    ax.set_xlabel("$p$")
    ax.set_ylabel(r"$\eta(\lambda) = d_{eff}(\lambda) / (2^N - 1)$")
    ax.set_title(rf"(a) $\lambda$ = {SMALL}: rank-dominated, larger N above",
                 fontsize=10.5)  # fmt: skip

    # (b) lambda eta at LAM_B and its lambda -> inf limit, near p_c.
    ax = axes[1]
    j = int(np.argmin(abs(lam_all - LAM_B)))
    for col, n in zip(cols, sizes, strict=True):
        p, m, e = window((data[n][0], LAM_B * data[n][1][:, j],
                          LAM_B * data[n][2][:, j]), *P_ZOOM)  # fmt: skip
        ax.errorbar(p, m, yerr=e, fmt="o-", color=col, label=f"N = {n}", **STYLE)
        pl, yl, el = window(limit[n], *P_ZOOM)
        ax.fill_between(pl, yl - el, yl + el, color=col, alpha=0.25, lw=0)
        ax.plot(pl, yl, ":", color=col, lw=1.0)
    ax.axvline(P_DELTA[0], color="0.25", lw=0.8)
    ax.set_xlim(*P_ZOOM)
    ax.set_xlabel("$p$")
    ax.set_ylabel(r"$\lambda\, \eta(\lambda) = \lambda\, d_{eff}(\lambda) / (2^N - 1)$")
    ax.set_title(
        rf"(b) $\lambda$ = {LAM_B:g}; dotted: $\lambda \to \infty$, $E[W]/(2^N-1)$",
        fontsize=10.5,
    )

    # (c) p*(lambda) of neighbouring sizes and HH collapse p_c(lambda).
    ax = axes[2]
    summary: dict[str, Any] = {"lambda": lam_all.tolist(), "crossings": {},
                               "collapse": {}, "s_check": {}}  # fmt: skip
    lam_inf = INF_X
    for i, (na, nb) in enumerate(zip(sizes, sizes[1:], strict=False)):
        ok = np.minimum(conv[na], conv[nb]) >= CONVERGED
        xs, es = np.full(len(lam_all), np.nan), np.full(len(lam_all), np.nan)
        for jj in np.flatnonzero(lam_all >= LAM_C[0]).tolist():
            curves: dict[int, Curve] = {
                n: window((data[n][0], data[n][1][:, jj], data[n][2][:, jj]))
                for n in (na, nb)
            }
            c = crossings(curves)[(na, nb)]
            if c is not None:
                xs[jj] = c
                es[jj] = crossing_errors(curves, n_boot=200)[(na, nb)]
        # Resolved lambda: filled, solid; S-limited (biased low): open, dashed.
        bad = np.where(ok, np.nan, xs)
        last = np.flatnonzero(~ok)
        if last.size and last[-1] + 1 < len(xs):
            bad[last[-1] + 1] = xs[last[-1] + 1]  # join the two pieces
        ax.errorbar(lam_all, bad, yerr=np.where(ok, np.nan, es), fmt="o--",
                    color=cols[i + 1], mfc="white", **STYLE)  # fmt: skip
        ax.errorbar(lam_all, np.where(ok, xs, np.nan), yerr=np.where(ok, es, np.nan),
                    fmt="o-", color=cols[i + 1], label=f"$p^*$, N = {na} / {nb}",
                    **STYLE)  # fmt: skip
        lim = {n: window(limit[n]) for n in (na, nb)}
        ci = crossings(lim)[(na, nb)]
        ei = crossing_errors(lim, n_boot=200)[(na, nb)] if ci is not None else None
        if ci is not None:
            ax.errorbar([lam_inf], [ci], yerr=[ei], fmt="o", color=cols[i + 1],
                        **STYLE)  # fmt: skip
        summary["crossings"][f"{na}/{nb}"] = {
            "p_cross": [None if np.isnan(v) else float(v) for v in xs],
            "err": [None if np.isnan(v) else float(v) for v in es],
            "converged": ok.tolist(),
            "lambda_inf": [ci, ei],
        }
    # Collapse of all sizes where every size is resolved.
    ok_all = np.min([conv[n] for n in sizes], axis=0) >= CONVERGED
    rows = []
    for jj in range(len(lam_all)):
        if not ok_all[jj] or lam_all[jj] < LAM_C[0]:
            rows.append((np.nan,) * 4)
            continue
        r = hh_collapse({n: window((data[n][0], data[n][1][:, jj], data[n][2][:, jj]))
                         for n in sizes})  # fmt: skip
        rows.append((r["p_c"], r["p_c_err"], r["nu"], r["nu_err"]))
    pcs, pes, nus, nes = (list(v) for v in zip(*rows, strict=True))
    r_inf = hh_collapse({n: window(limit[n]) for n in sizes})
    ax.errorbar(lam_all, pcs, yerr=pes, fmt="s-", color="k", ms=4, lw=1.1,
                elinewidth=1.0, capsize=2, mfc="white",
                label=f"$p_c$, collapse N = {sizes[0]}-{sizes[-1]}")  # fmt: skip
    ax.errorbar([lam_inf], [r_inf["p_c"]], yerr=[r_inf["p_c_err"]], fmt="s", color="k",
                ms=4, elinewidth=1.0, capsize=2, mfc="white")  # fmt: skip
    summary["collapse"] = {
        "sizes": sizes, "p_c": pcs, "p_c_err": pes, "nu": nus, "nu_err": nes,
        "lambda_inf": r_inf,
    }  # fmt: skip
    big = {n: window(c) for n, c in anneal_f(pc_nu_runs).items()}
    if len(big) >= 2:
        r_big = hh_collapse(big)
        ax.axhspan(r_big["p_c"] - r_big["p_c_err"], r_big["p_c"] + r_big["p_c_err"],
                   color="#fdae6b", alpha=0.45, lw=0)  # fmt: skip
        summary["collapse_lambda_inf_large_N"] = {"sizes": sorted(big), **r_big}
        # Crossings of all neighbouring sizes at lambda = inf (N up to 12):
        # where the crossing of the left part of the panel goes as N grows.
        nb_big = sorted(big)
        cr_big = crossings(big)
        er_big = crossing_errors(big, n_boot=200)
        pairs = {}
        for k, (na, nb) in enumerate(zip(nb_big, nb_big[1:], strict=False)):
            v = cr_big.get((na, nb))
            if v is None:
                continue
            ev = er_big[(na, nb)]
            x = INF_X * 1.13 ** (k + 1)
            ax.errorbar([x], [v], yerr=[ev], fmt="D", color="#e6550d",
                        ms=3.5, elinewidth=0.8, mfc="white")  # fmt: skip
            ax.annotate(f"{na}/{nb}", (x, v), xytext=(3, 0), fontsize=6.5,
                        textcoords="offset points", color="#e6550d",
                        rotation=90, va="bottom")  # fmt: skip
            pairs[f"{na}/{nb}"] = [v, ev]
        summary["collapse_lambda_inf_large_N"]["crossings"] = pairs
    ax.axhline(P_DELTA[0], color="0.25", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(LAM_C[0], INF_X * 2.2)
    ticks = [0.3, 1, 3, 10, 30, 100]
    ax.set_xticks(ticks + [INF_X])
    ax.set_xticklabels([f"{t:g}" for t in ticks] + [r"$\infty$"])
    ax.minorticks_off()
    ax.axvline(np.sqrt(LAMBDAS[-1] * INF_X), color="0.6", lw=0.6, ls=(0, (2, 2)))
    ax.set_ylim(*P_ZOOM)
    ax.set_xlabel(r"$\lambda$ (Fisher units); $K$ shots of 2-design inputs: "
                  r"$\lambda = (2^N + 1)/K$")  # fmt: skip
    ax.set_ylabel("$p^*$, $p_c$")
    ax.set_title(r"(c) crossing and collapse vs $\lambda$", fontsize=10.5)
    # (d) nu(lambda) of the collapse.
    ax = axes[3]
    ax.errorbar(lam_all, nus, yerr=nes, fmt="s-", color="k", ms=4, lw=1.1,
                elinewidth=1.0, capsize=2, mfc="white")  # fmt: skip
    ax.errorbar([lam_inf], [r_inf["nu"]], yerr=[r_inf["nu_err"]], fmt="s", color="k",
                ms=4, elinewidth=1.0, capsize=2, mfc="white")  # fmt: skip
    if band_inf := summary.get("collapse_lambda_inf_large_N"):
        ax.axhspan(band_inf["nu"] - band_inf["nu_err"],
                   band_inf["nu"] + band_inf["nu_err"], color="#fdae6b", alpha=0.45,
                   lw=0)  # fmt: skip
    ax.axhline(NU_DELTA[0], color="0.25", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(LAM_C[0], INF_X * 1.6)
    ax.set_xticks(ticks + [INF_X])
    ax.set_xticklabels([f"{t:g}" for t in ticks] + [r"$\infty$"])
    ax.minorticks_off()
    ax.axvline(np.sqrt(LAMBDAS[-1] * INF_X), color="0.6", lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$\nu$")
    ax.set_title(r"(d) $\nu$ of the collapse vs $\lambda$", fontsize=10.5)
    for n in sizes:
        ratio = half[n][1] / np.maximum(raw[n][1], 1e-300)
        summary["s_check"][str(n)] = {
            "min_ratio_half_over_full": [float(v) for v in ratio.min(axis=0)]
        }
    for a in axes:
        a.tick_params(labelsize=9)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    extra = [
        plt.Line2D([], [], color="0.3", ls=":", lw=1.0),
        plt.Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=3.2),
        matplotlib.patches.Patch(color="#fdae6b", alpha=0.45),
        plt.Line2D([], [], color="#e6550d", marker="D", mfc="white", ms=3.5, ls="none"),
        plt.Line2D([], [], color="0.25", lw=0.8),
    ]
    band = summary.get("collapse_lambda_inf_large_N", {})
    band_label = (
        rf"$\lambda = \infty$ collapse, N = {band['sizes'][0]}-{band['sizes'][-1]}"
        "\n"
        rf"($p_c$ = {band['p_c']:.4f} ± {band['p_c_err']:.4f}, "
        rf"$\nu$ = {band['nu']:.2f} ± {band['nu_err']:.2f})"
        if band
        else r"$\lambda = \infty$ collapse, larger N"
    )
    fig.legend(
        h1 + h2 + extra,
        l1 + l2 + [
            r"dotted (b): $\lambda \to \infty$ limit $E[W]/(2^N-1)$" "\n"
            "(same records), ± 1 s.e.",
            "open markers, dashed (a, c): S-limited\n"
            "(d_eff of S/2 records < 0.9 x S; biased low)",
            band_label,
            r"$\lambda = \infty$ crossings of neighbouring sizes," "\n"
            "N = 4 to 12 (E[W]/(2^N-1), pc_nu_no_readout)",
            rf"$\Delta$, T = 4N, N = 4-12: $p_c$ = {P_DELTA[0]} ± {P_DELTA[1]}"
            "\n" rf"$\nu$ = {NU_DELTA[0]} ± {NU_DELTA[1]}",
        ],
        loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8.8,
        labelspacing=0.9,
    )  # fmt: skip
    # Circuits per p in the window of the crossings (fewest of them).
    nc = {
        n: min(len(v) for k, v in spectra[n]["runs"].items()
               if P_WINDOW[0] - 1e-9 <= float(k) <= P_WINDOW[1] + 1e-9)
        for n in sizes
    }  # fmt: skip
    fig.suptitle(
        "Haar, periodic brickwork, Z measurements, no final readout, T = 4N: "
        r"Born-weighted Fisher frame $J$, $d_{eff}(\lambda) = Tr[J(J+\lambda)^{-1}]$"
        "\n" + ", ".join(f"N = {n}: ≥ {nc[n]} circuits x {spectra[n]['records']} rec."
                          for n in sizes)
        + "; (b-d): $d_{eff}$ extrapolated to $S \\to \\infty$, "
        r"$2 d_{eff}(S) - d_{eff}(S/2)$; error bars: 1 s.e. over circuits, "
        r"collapse: 1.3 $Q_{min}$",
        fontsize=11.5,
    )  # fmt: skip
    fig.tight_layout()
    path = out / "deff_crossover.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary["sizes"] = sizes
    summary["circuits_min_in_window"] = {str(n): v for n, v in nc.items()}
    summary["records"] = {str(n): spectra[n]["records"] for n in sizes}
    summary["p_window"] = list(P_WINDOW)
    return summary


def figure_anneal(pc_nu_runs: Path, out: Path) -> dict[str, Any]:
    """Figure 2: FSS of ``E[2^-Delta]`` with the style of ``pc_nu_no_readout``."""
    mod = pc_nu_module()
    mod.LABELS["anneal"] = (
        r"$E[2^{-\Delta}] = (1 + E[W]) / 2^N$",
        r"$E[2^{-\Delta}]$",
    )
    curves: dict[int, Curve] = {}
    for path in sorted(pc_nu_runs.glob("haar_N*.json")):
        run = json.loads(path.read_text())
        rows = [r for r in run["per_p"]
                if "samples_delta_T4N" in r
                and 0.1 - 1e-9 <= r["p"] <= 0.3 + 1e-9]  # fmt: skip
        if len(rows) < 3:
            continue
        v = [2.0 ** -np.array(r["samples_delta_T4N"]) for r in rows]
        curves[int(run["n"])] = (
            np.array([r["p"] for r in rows]),
            np.array([x.mean() for x in v]),
            np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in v]),
        )
    curves = dict(sorted(curves.items()))
    case = mod.Case("haar", "anneal", inset=(0.55, 0.08, 0.4, 0.4))
    best = mod.fit(curves, False)
    wp, wn = mod.region(curves, False, best)
    row = {"p_c": best[0], "nu": best[1], "Q_min": best[2], "p_c_err": wp, "nu_err": wn}
    path = mod.figure(case, curves, row, out)
    cr = crossings(curves)
    ce = crossing_errors(curves)
    summary = {
        "file": path.name,
        "observable": "E[2^-Delta] = (1 + E[W]) / 2^N, "
        "mean over circuits and Born records",
        "T": "4N",
        "sizes": sorted(curves),
        "p_range": [0.1, 0.3],
        **row,
        "Q_contour": mod.FACTOR * best[2],
        "crossings": {f"{a}/{b}": [v, ce[(a, b)]] for (a, b), v in cr.items() if v},
        "literature": list(mod.ZABALO),
    }
    path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


P_C = 0.17  # where the scales of figure 3 are read (p_c of Delta and E[2^-Delta])
P_ALPHA = 0.16  # grid value of panel (a) of figure 3


def moments(run: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``p``, ``mu_bar = E[Tr J^2] / E[Tr J]`` and its bootstrap error over circuits.

    ``Tr J^2`` is the unbiased U-statistic of
    :func:`~QELM.evaluation.born_spectrum.frame_moments`; for runs written
    before it was stored, it is rebuilt from the spectrum and the diagonal:
    ``S^2 sum mu^2 = sum_st G_st^2``.
    """
    s = int(run["records"])
    ps = sorted(run["runs"], key=float)
    gen = np.random.default_rng(0)
    mean, err = [], []
    for k in ps:
        tr, tr2 = [], []
        for r in run["runs"][k]:
            if "tr_j2" in r:
                tr.append(r["tr_j"])
                tr2.append(r["tr_j2"])
            else:
                mu, w = np.array(r["mu"]), np.array(r["weight"])
                tr.append(w.mean())
                tr2.append((s**2 * np.sum(mu**2) - np.sum(w**2)) / (s * (s - 1)))
        a, b = np.array(tr), np.array(tr2)
        mean.append(b.mean() / a.mean())
        idx = gen.integers(0, len(a), (200, len(a)))
        err.append(float(np.std(b[idx].mean(1) / a[idx].mean(1))))
    return np.array([float(k) for k in ps]), np.array(mean), np.array(err)


def alpha_curves(
    run: dict[str, Any], lambdas: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``p``, ``alpha(lambda) = -d ln E[d_eff] / d ln lambda`` and S-convergence.

    ``alpha = E[sum lambda mu / (mu + lambda)^2] / E[d_eff]``, 0 when ``d_eff``
    counts the rank, 1 when ``lambda d_eff = Tr J``. The last array is the
    ratio ``d_eff(S/2) / d_eff(S)`` at each ``(p, lambda)``.
    """
    ps = sorted(run["runs"], key=float)
    lam = lambdas[None, :]
    al, conv = [], []
    for k in ps:
        num = den = den_half = 0.0
        for r in run["runs"][k]:
            mu = np.array(r["mu"])[:, None]
            num = num + np.sum(lam * mu / (mu + lam) ** 2, axis=0)
            den = den + np.sum(mu / (mu + lam), axis=0)
            mh = np.array(r["mu_half"])[:, None]
            den_half = den_half + np.sum(mh / (mh + lam), axis=0)
        al.append(num / den)
        conv.append(den_half / den)
    return np.array([float(k) for k in ps]), np.array(al), np.array(conv)


def log_cross(x: np.ndarray, y: np.ndarray, level: float) -> float | None:
    """First ``x`` (log-interpolated) where ``y`` reaches ``level`` from below."""
    for i in range(len(x) - 1):
        if y[i] < level <= y[i + 1]:
            t = (level - y[i]) / (y[i + 1] - y[i])
            return float(np.exp(np.log(x[i]) + t * np.log(x[i + 1] / x[i])))
    return None


def sufficient_lambda(
    fa: Curve, fb: Curve, mua: Curve, mub: Curve, p_x: float
) -> float | None:
    """Smallest ``lambda`` that forces ``lambda eta`` of the two sizes to cross.

    With ``f = E[W] / (2^N - 1)`` and ``mu_bar = E[Tr J^2] / E[Tr J]``, the exact
    bound ``Tr J - Tr J^2 / lambda <= lambda d_eff <= Tr J`` gives
    ``f (1 - mu_bar / lambda) <= lambda eta <= f``. Below the crossing ``p_x`` of
    ``f`` (``f_a > f_b``), ``lambda eta_a > lambda eta_b`` is sure once
    ``lambda >= mu_bar_a / (1 - f_b / f_a)``; above it, the same with ``a`` and
    ``b`` swapped. Both ends together force a crossing in between. ``f`` is
    lowered by two error bars on the side that must stay above.
    """
    p = fa[0]
    ya, ea = fa[1], fa[2]
    yb = np.interp(p, fb[0], fb[1])
    eb = np.interp(p, fb[0], fb[2])
    ma = np.interp(p, mua[0], mua[1])
    mb = np.interp(p, mub[0], mub[1])
    gap = np.sqrt(ea**2 + eb**2)
    lo = (p < p_x) & (ya - yb > 2 * gap)
    hi = (p > p_x) & (yb - ya > 2 * gap)
    if not lo.any() or not hi.any():
        return None
    req_lo = ma[lo] / (1 - yb[lo] / (ya[lo] - 2 * gap[lo]))
    req_hi = mb[hi] / (1 - ya[hi] / (yb[hi] - 2 * gap[hi]))
    return float(max(req_lo.min(), req_hi.min()))


def anneal_f(pc_nu_runs: Path) -> dict[int, Curve]:
    """``f = E[W] / (2^N - 1)`` from the ``pc_nu_no_readout`` runs (``T = 4N``)."""
    out: dict[int, Curve] = {}
    for path in sorted(pc_nu_runs.glob("haar_N*.json")):
        run = json.loads(path.read_text())
        n = int(run["n"])
        rows = [r for r in run["per_p"] if "samples_delta_T4N" in r]
        v = [(2.0 ** (n - np.array(r["samples_delta_T4N"])) - 1) / (2**n - 1)
             for r in rows]  # fmt: skip
        out[n] = (
            np.array([r["p"] for r in rows]),
            np.array([x.mean() for x in v]),
            np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in v]),
        )
    return dict(sorted(out.items()))


def figure_scale(
    spectra: dict[int, dict[str, Any]],
    crossover: dict[str, Any],
    pc_nu_runs: Path,
    out: Path,
) -> dict[str, Any]:
    """Figure 3: when does the crossing appear, and at which ``lambda`` for each N."""
    sizes = list(spectra)
    cols = dict(zip(sizes, blues(len(sizes)), strict=True))
    lam = np.logspace(-3, 2, 101)
    mom = {n: moments(spectra[n]) for n in sizes}
    resolved = [n for n in sizes if spectra[n]["records"] >= 1024]
    alph = {n: alpha_curves(spectra[n], lam) for n in resolved}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6))
    summary: dict[str, Any] = {"p_c": P_C, "mu_bar": {}, "lambda_alpha": {}}

    # (a) alpha(lambda) at p = P_ALPHA.
    for n in resolved:
        p, al, conv = alph[n]
        i = int(np.argmin(abs(p - P_ALPHA)))
        ok = conv[i] >= CONVERGED
        a.plot(lam[ok], al[i, ok], "-", color=cols[n], lw=1.2, label=f"N = {n}")
        a.plot(lam[~ok], al[i, ~ok], "--", color=cols[n], lw=1.0)
        m = float(np.interp(p[i], mom[n][0], mom[n][1]))
        a.axvline(m, color=cols[n], ls=":", lw=0.9)
    a.axhline(0.5, color="0.35", lw=0.8, ls="--")
    a.set_xscale("log")
    a.set_xlabel(r"$\lambda$")
    a.set_ylabel(r"$\alpha(\lambda) = -\,d\ln d_{eff} / d\ln\lambda$")
    a.set_ylim(0, 1)
    a.set_title(
        rf"(a) rank ($\alpha = 0$) to trace ($\alpha = 1$), $p$ = {P_ALPHA}; "
        r"dotted: $\bar\mu$",
        fontsize=10.5,
    )

    # (b) mu_bar(N, p) for every N, lambda_alpha(N, p) where resolved.
    for n in sizes:
        p, m, e = mom[n]
        b.errorbar(p, m, yerr=e, fmt="o-", color=cols[n], **STYLE)
        summary["mu_bar"][str(n)] = {
            "p": p.tolist(),
            "mean": m.tolist(),
            "err": e.tolist(),
        }
    for n in resolved:
        p, al, conv = alph[n]
        xs = []
        for i in range(len(p)):
            x = log_cross(lam, al[i], 0.5)
            ok = (
                x is not None
                and np.interp(np.log(x), np.log(lam), conv[i]) >= CONVERGED
            )
            xs.append(x if ok else np.nan)
        b.plot(p, xs, "s--", color=cols[n], ms=3.5, mfc="white", lw=0.8)
        summary["lambda_alpha"][str(n)] = {"p": p.tolist(), "value": [
            None if np.isnan(v) else v for v in np.array(xs, dtype=float)]}  # fmt: skip
    b.set_yscale("log")
    b.set_xlabel("$p$")
    b.set_ylabel("spectral scale")
    b.set_title(
        r"(b) $\bar\mu = E[Tr J^2]/E[Tr J]$ (dots), $\lambda_\alpha$: "
        r"$\alpha = 1/2$ (open squares)",
        fontsize=10.5,
    )

    # (c) against N: scales at p_c, measured onset and sufficient lambda.
    ns = np.array(sizes)
    mbar = np.array([np.interp(P_C, mom[n][0], mom[n][1]) for n in sizes])
    merr = np.array([np.interp(P_C, mom[n][0], mom[n][2]) for n in sizes])
    c.errorbar(ns, mbar, yerr=merr, fmt="o-", color="#08306b", ms=5, lw=1.2,
               capsize=2, label=r"$\bar\mu(N, p_c)$")  # fmt: skip
    slope, icpt = np.polyfit(ns, np.log2(mbar), 1)
    c.plot(ns, 2 ** (icpt + slope * ns), ":", color="#08306b", lw=0.9,
           label=rf"fit $\bar\mu \propto 2^{{{slope:.2f} N}}$")  # fmt: skip
    summary["mu_bar_slope_log2_per_qubit"] = float(slope)
    la = []
    for n in resolved:
        v = summary["lambda_alpha"][str(n)]
        pv = np.array(v["p"])
        yv = np.array([np.nan if x is None else x for x in v["value"]], dtype=float)
        good = np.isfinite(yv)
        k = int(np.searchsorted(pv, P_C))  # pv[k - 1] < P_C <= pv[k]
        bracket = 0 < k < len(pv) and good[k - 1] and good[k]
        la.append(float(np.interp(P_C, pv[k - 1 : k + 1], yv[k - 1 : k + 1]))
                  if bracket else np.nan)  # fmt: skip
    c.plot(resolved, la, "s--", color="#4292c6", mfc="white", ms=5, lw=1.0,
           label=r"$\lambda_\alpha(N, p_c)$ (resolved N)")  # fmt: skip
    f_big = anneal_f(pc_nu_runs)
    onsets, suff = {}, {}
    for na, nb in zip(sizes, sizes[1:], strict=False):
        key = f"{na}/{nb}"
        x_mid = 0.5 * (na + nb)
        if key in crossover["crossings"]:
            cr = crossover["crossings"][key]
            lam_g = np.array(crossover["lambda"])
            okc = np.array(cr["converged"])
            has = np.array([v is not None for v in cr["p_cross"]])
            first = np.flatnonzero(okc & has)
            if first.size:
                j = first[0]
                below = np.flatnonzero(okc[:j] & ~has[:j])
                lo = (
                    float(lam_g[below[-1]])
                    if below.size and below[-1] == j - 1
                    else None
                )
                onsets[key] = [lo, float(lam_g[j])]
                if lo is None:
                    c.plot(x_mid, lam_g[j], "v", color="#e6550d", ms=7)
                else:
                    c.plot([x_mid, x_mid], [lo, lam_g[j]], "-", color="#e6550d", lw=3)
        if na in f_big and nb in f_big:
            p_x = crossings({na: f_big[na], nb: f_big[nb]})[(na, nb)]
            if p_x is not None:
                v = sufficient_lambda(f_big[na], f_big[nb], mom[na], mom[nb], p_x)
                if v is not None:
                    suff[key] = v
                    c.plot(x_mid, v, "D", color="k", mfc="white", ms=5.5)
    c.set_yscale("log")
    c.set_xlabel("$N$")
    c.set_ylabel(r"$\lambda$")
    c.set_xticks(ns)
    c.set_title(r"(c) when the crossing appears, against $N$", fontsize=10.5)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    handles: list[Any] = [
        plt.Line2D([], [], color=cols[n], marker="o", ms=3.2, lw=1.0) for n in sizes
    ]
    names = [f"N = {n}" for n in sizes]
    handles += [
        plt.Line2D([], [], color="0.3", ls="--", lw=1.0),
        plt.Line2D([], [], color="#08306b", marker="o", ms=5, lw=1.2),
        plt.Line2D([], [], color="#08306b", ls=":", lw=0.9),
        plt.Line2D([], [], color="#4292c6", marker="s", mfc="white", ms=5, ls="--"),
        plt.Line2D([], [], color="#e6550d", lw=3),
        plt.Line2D([], [], color="#e6550d", marker="v", ms=7, ls="none"),
        plt.Line2D([], [], color="k", marker="D", mfc="white", ms=5.5, ls="none"),
    ]
    names += [
        "dashed: S-limited (biased)",
        r"$\bar\mu(N, p_c)$, unbiased"
        "\n"
        r"($\lambda d_{eff} \geq Tr J\,(1 - \bar\mu/\lambda)$)",
        rf"fit: $\bar\mu(N, p_c) \propto 2^{{{slope:.2f}\,N}}$",
        r"$\lambda_\alpha(N, p_c)$: $\alpha = 1/2$",
        "measured onset of the crossing\n(N, N + 2), last no / first yes",
        "onset: upper bound only\n(smaller lambda S-limited)",
        "sufficient lambda (exact bound,\n" r"$f = E[W]/(2^N-1)$ at ±2$\sigma$)",
    ]
    fig.legend(handles, names, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(
        "Haar, periodic brickwork, no final readout, T = 4N: crossover of "
        r"$d_{eff}(\lambda)$ from the min-cut rank to $Tr J = E[W]$",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "lambda_scale.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary.update(
        sizes=sizes,
        mu_bar_at_pc=dict(zip(map(str, sizes), mbar.tolist(), strict=True)),
        lambda_alpha_at_pc=dict(zip(map(str, resolved), la, strict=True)),
        onset=onsets,
        sufficient=suff,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument(
        "--pc-nu-runs", type=Path, default=HERE.parent / "pc_nu_no_readout" / "runs"
    )
    ap.add_argument(
        "--runs-hi",
        type=Path,
        default=None,
        help="runs with more records per circuit, replacing those of --runs",
    )
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    spectra = load_spectra(a.runs)
    if a.runs_hi is not None:
        for n, run in load_spectra(a.runs_hi).items():
            spectra[n] = run  # more records per circuit: resolved to smaller lambda
    # Figure 1 uses the S = 1024 runs (more circuits); figure 3 the high-S ones.
    dense = {n: r for n, r in load_spectra(a.runs).items() if r["records"] >= 1024}
    s1 = figure_crossover(dense, a.pc_nu_runs, a.out)
    (a.out / "deff_crossover.json").write_text(json.dumps(s1, indent=2) + "\n")
    s3 = figure_scale(spectra, s1, a.pc_nu_runs, a.out)
    (a.out / "lambda_scale.json").write_text(json.dumps(s3, indent=2) + "\n")
    s2 = figure_anneal(a.pc_nu_runs, a.out)
    print(
        json.dumps(
            {k: s2[k] for k in ("sizes", "p_c", "p_c_err", "nu", "nu_err", "Q_min")}
        )
    )


if __name__ == "__main__":
    main()
