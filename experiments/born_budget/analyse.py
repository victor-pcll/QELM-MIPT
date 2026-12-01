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
LAMBDAS = np.logspace(-2, 2, 25)
SHOWN = (0.03, 5.0)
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

    Returns arrays of shape ``(P,)``, ``(P, L)``, ``(P, L)``.
    """
    n = int(run["n"])
    ps = sorted(run["runs"], key=float)
    mean, err = [], []
    for k in ps:
        v = np.array(
            [effective_dimension(np.array(r[key]), lambdas) for r in run["runs"][k]]
        ) / (2**n - 1)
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


def figure_crossover(spectra: dict[int, dict[str, Any]], out: Path) -> dict[str, Any]:
    """Figure 1 and its summary."""
    sizes = list(spectra)
    cols = blues(len(sizes))
    lam_all = np.unique(np.concatenate([LAMBDAS, SHOWN]))
    data = {n: eta_curves(spectra[n], lam_all) for n in sizes}
    half = {n: eta_curves(spectra[n], lam_all, "mu_half") for n in sizes}
    conv = {n: (half[n][1] / np.maximum(data[n][1], 1e-300)).min(axis=0) for n in sizes}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for k, (ax, lam) in enumerate(zip(axes[:2], SHOWN, strict=True)):
        j = int(np.argmin(abs(lam_all - lam)))
        scale = 1.0 if k == 0 else lam
        for col, n in zip(cols, sizes, strict=True):
            p, m, e = data[n]
            ok = conv[n][j] >= CONVERGED
            ax.errorbar(p, scale * m[:, j], yerr=scale * e[:, j], fmt="o", color=col,
                        mfc=col if ok else "white", ls="-" if ok else "--",
                        label=f"N = {n}", **STYLE)  # fmt: skip
            if k == 1:
                pa, ya, _ = anneal_curve(spectra[n])
                ax.plot(pa, ya - 2.0**-n, ":", color=col, lw=0.9)
        ax.set_xlabel("$p$")
    axes[0].set_ylabel(r"$\eta(\lambda) = d_{eff}(\lambda) / (2^N - 1)$")
    axes[1].set_ylabel(r"$\lambda\, \eta(\lambda)$")
    axes[0].set_title(
        rf"(a) $\lambda$ = {SHOWN[0]}: rank-dominated, N = 6 above N = 4",
        fontsize=10.5,
    )
    axes[1].set_title(
        rf"(b) $\lambda$ = {SHOWN[1]}: crossing, near the $\lambda \to \infty$ limit",
        fontsize=10.5,
    )
    # Crossings of neighbouring sizes against lambda.
    ax = axes[2]
    summary: dict[str, Any] = {
        "lambda": lam_all.tolist(),
        "crossings": {},
        "s_check": {},
    }
    for i, (na, nb) in enumerate(zip(sizes, sizes[1:], strict=False)):
        xs, es = [], []
        for j in range(len(lam_all)):
            curves: dict[int, Curve] = {
                n: (data[n][0], data[n][1][:, j], data[n][2][:, j]) for n in (na, nb)
            }
            c = crossings(curves)[(na, nb)]
            xs.append(np.nan if c is None else c)
            es.append(crossing_errors(curves, n_boot=100)[(na, nb)] if c else np.nan)
        xs_a, es_a = np.array(xs), np.array(es)
        ok = np.minimum(conv[na], conv[nb]) >= CONVERGED
        ax.errorbar(lam_all[ok], xs_a[ok], yerr=es_a[ok], fmt="o-",
                    color=cols[i + 1], label=f"N = {na} / {nb}", **STYLE)  # fmt: skip
        if np.any(~ok):
            edge = float(lam_all[~ok].max())
            ax.axvspan(lam_all[0] / 1.2, edge, ymin=0.0 if i == 0 else 0.5,
                       ymax=0.5 if i == 0 else 1.0, color=cols[i + 1], alpha=0.12,
                       lw=0)  # fmt: skip
            ax.text(lam_all[0], 0.02 if i == 0 else 0.28, f"N = {nb}: S-limited",
                    fontsize=8, color=cols[i + 1], va="center")  # fmt: skip
        ca = crossings({n: anneal_curve(spectra[n]) for n in (na, nb)})[(na, nb)]
        if ca is not None:
            ax.axhline(ca, color=cols[i + 1], ls=":", lw=0.9)
        summary["crossings"][f"{na}/{nb}"] = {
            "p_cross": [None if np.isnan(v) else float(v) for v in xs_a],
            "err": [None if np.isnan(v) else float(v) for v in es_a],
            "anneal_limit": ca,
            "converged": ok.tolist(),
        }
    for n in sizes:
        ratio = half[n][1] / np.maximum(data[n][1], 1e-300)
        summary["s_check"][str(n)] = {
            "min_ratio_half_over_full": [float(v) for v in ratio.min(axis=0)]
        }
    ax.set_xscale("log")
    ax.axhspan(0.1685 - 0.0022, 0.1685 + 0.0022, color="0.6", alpha=0.35, lw=0)
    ax.set_xlabel(
        r"$\lambda$ (units of the Fisher frame $J$); "
        r"$K$ shots: $\lambda = 1/(K\sigma^2)$"
    )
    ax.set_ylabel("crossing $p^*$")
    ax.set_title(r"(c) crossing of neighbouring sizes vs $\lambda$", fontsize=10.5)
    ax.set_ylim(0.0, 0.3)
    for a in axes:
        a.tick_params(labelsize=9)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    extra = [
        plt.Line2D([], [], color="0.3", ls=":", lw=0.9),
        plt.Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=3.2),
        matplotlib.patches.Patch(color="0.6", alpha=0.35),
    ]
    fig.legend(
        h1 + h2 + extra,
        l1 + l2 + [
            r"dotted: $\lambda \to \infty$ limit, $E[W]/(2^N-1)$" "\nand its crossing",
            "open markers, dashed: S-limited\n"
            "(d_eff of S/2 records < 0.9 x S;\nbiased low)",
            r"$p_c$ of $\Delta$, T = 4N, N = 4-12" "\n(0.1685 ± 0.0022)",
        ],
        loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8.8,
        labelspacing=0.9,
    )  # fmt: skip
    fig.suptitle(
        "Haar, periodic brickwork, Z measurements, no final readout, T = 4N: "
        r"Born-weighted Fisher frame $J$, $d_{eff}(\lambda) = Tr[J(J+\lambda)^{-1}]$",
        fontsize=12,
    )
    fig.tight_layout()
    path = out / "deff_crossover.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary["sizes"] = sizes
    summary["circuits"] = {
        str(n): len(next(iter(spectra[n]["runs"].values()))) for n in sizes
    }
    summary["records"] = {str(n): spectra[n]["records"] for n in sizes}
    return summary


def figure_anneal(pc_nu_runs: Path, out: Path) -> dict[str, Any]:
    """Figure 2: FSS of ``E[2^-Delta]`` with the style of ``pc_nu_no_readout``."""
    spec = importlib.util.spec_from_file_location(
        "pc_nu_figures", HERE.parent / "pc_nu_no_readout" / "figures.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument(
        "--pc-nu-runs", type=Path, default=HERE.parent / "pc_nu_no_readout" / "runs"
    )
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s1 = figure_crossover(load_spectra(a.runs), a.out)
    (a.out / "deff_crossover.json").write_text(json.dumps(s1, indent=2) + "\n")
    s2 = figure_anneal(a.pc_nu_runs, a.out)
    print(
        json.dumps(
            {k: s2[k] for k in ("sizes", "p_c", "p_c_err", "nu", "nu_err", "Q_min")}
        )
    )


if __name__ == "__main__":
    main()
