"""Map of where the Haar learnability transition is visible, flat vs i.i.d. prior.

Same circuits and spectra as ``experiments/born_budget`` (issue #407): Haar
brickwork, ``Z`` measurements with probability ``p``, no final readout,
``T = 4N``. The learnability with ``K`` shots is ``lambda d_eff(lambda)`` with
``lambda = 1 / (K sigma^2)``; the prior fixes ``sigma^2``
(:mod:`QELM.evaluation.transition_map`): ``lambda = 1 / K`` (flat) or
``lambda = (2^N + 1) / K`` (i.i.d. Haar inputs).

Figure 1 (``figures/fss_vs_shots.png``): at **fixed K** (so, for the i.i.d.
prior, a different ``lambda`` for each size), the crossings of ``N = 4/6`` and
``6/8`` and the Houdayer-Hartmann collapse of ``N = 4, 6, 8`` of
``Y = lambda d_eff / (2^N - 1)``, against ``K``, for the two priors.

Figure 2 (``figures/transition_map.png``): in the plane ``(N, K)``, the trace
deficit ``eps = 1 - lambda d_eff / Tr J`` at ``p = 0.17`` (measured for
``N = 4, 6, 8``, exact bounds for ``N = 10``, model ``mu_bar / (lambda +
mu_bar)`` with the fit ``mu_bar(N)`` beyond), the two levels of ``eps`` that the
measured FSS calibrates (crossing appears / ``p_c`` of ``Delta`` recovered),
the line ``lambda = mu_bar`` and the measured status of each pair of sizes.

    uv run python experiments/transition_map/analyse.py \
        --born-runs /path/to/born-budget-407/runs \
        --lambda-scale experiments/born_budget/figures/lambda_scale.json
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
from QELM.evaluation.transition_map import (  # noqa: E402
    PRIORS,
    Prior,
    deficit_bounds,
    deficit_estimate,
    fit_log2_mu_bar,
    mu_bar_model,
    ridge_lambda,
)

HERE = Path(__file__).resolve().parent
SIZES = (4, 6, 8)
LAM_GRID = np.logspace(-2, 4, 121)  # cache grid; values in between: log interp.
P_WINDOW = (0.10, 0.24)
P_MAP = "0.1700"  # p of the deficit map (p_c of Delta, T = 4N)
CONVERGED = 0.9  # E[d_eff(S/2)] / E[d_eff(S)], min over p: resolved
K_GRID: dict[str, np.ndarray] = {
    "flat": np.logspace(-2.5, 1.5, 33),
    "iid": np.logspace(-1.5, 4.0, 45),
}
EPS_ON = 0.1  # nominal deficit at which a crossing appears (calibrated below)
EPS_CONV = 0.01  # nominal deficit at which p_c is that of lambda = inf
Q_MAX = 3.0  # collapses with a larger Q_min are not drawn (no collapse)
P_DELTA = (0.1685, 0.0022)  # p_c of Delta, T = 4N, N = 4-12 (#378)
PRIOR_LABEL = {
    "flat": r"flat prior: $\sigma^2 = 1$, $\lambda = 1/K$",
    "iid": r"i.i.d. Haar inputs: $\sigma^2 = 1/(2^N+1)$, $\lambda = (2^N+1)/K$",
}
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def born_budget_module() -> Any:
    """``experiments/born_budget/analyse.py`` (Houdayer-Hartmann helper)."""
    name = "born_budget_analyse"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE.parent / "born_budget" / "analyse.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- data


def build_cache(runs: Path, n: int, cache: Path) -> Path:
    """Per-circuit ``d_eff`` of ``S`` and ``S/2`` records on ``LAM_GRID``, ``E[W]``."""
    path = cache / f"deff_N{n}.npz"
    if path.exists():
        return path
    run = json.loads((runs / f"haar_N{n}.json").read_text())
    arrays: dict[str, np.ndarray] = {"lam": LAM_GRID}
    for p, rs in run["runs"].items():
        arrays[f"full_{p}"] = np.array(
            [effective_dimension(np.array(r["mu"]), LAM_GRID) for r in rs]
        )
        arrays[f"half_{p}"] = np.array(
            [effective_dimension(np.array(r["mu_half"]), LAM_GRID) for r in rs]
        )
        arrays[f"w_{p}"] = np.array([np.mean(r["weight"]) for r in rs])
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ps=np.array(sorted(run["runs"], key=float)), **arrays)
    return path


class Spectra:
    """Cached ``d_eff(lambda)`` of every circuit of one size, per ``p``."""

    def __init__(self, n: int, path: Path) -> None:
        z = np.load(path)
        self.n = n
        self.lam = z["lam"]
        self.data = {
            str(p): (z[f"full_{p}"], z[f"half_{p}"], z[f"w_{p}"]) for p in z["ps"]
        }

    def _at(self, arr: np.ndarray, lam: float) -> np.ndarray:
        x = np.log(self.lam)
        return np.array([np.interp(np.log(lam), x, r) for r in arr])

    def curve(self, lam: float) -> tuple[Curve, float]:
        """``Y = lambda d_eff / (2^N - 1)`` (Richardson) vs ``p`` in the window.

        Returns the curve and the resolution ratio
        ``min_p E[d_eff(S/2)] / E[d_eff(S)]``.
        """
        ps = [
            p
            for p in sorted(self.data, key=float)
            if P_WINDOW[0] - 1e-9 <= float(p) <= P_WINDOW[1] + 1e-9
        ]
        mean, err, conv = [], [], 1.0
        for p in ps:
            full, half, _ = self.data[p]
            f, h = self._at(full, lam), self._at(half, lam)
            y = lam * (2 * f - h) / (2**self.n - 1)
            mean.append(y.mean())
            err.append(y.std(ddof=1) / np.sqrt(len(y)))
            conv = min(conv, float(h.mean() / f.mean()))
        return (np.array([float(p) for p in ps]), np.array(mean), np.array(err)), conv

    def limit(self) -> Curve:
        """``E[W] / (2^N - 1)``: the ``lambda -> inf`` limit of ``Y``."""
        ps = [
            p
            for p in sorted(self.data, key=float)
            if P_WINDOW[0] - 1e-9 <= float(p) <= P_WINDOW[1] + 1e-9
        ]
        v = [self.data[p][2] / (2**self.n - 1) for p in ps]
        return (
            np.array([float(p) for p in ps]),
            np.array([x.mean() for x in v]),
            np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in v]),
        )

    def deficit(self, lam: np.ndarray, p: str = P_MAP) -> tuple[np.ndarray, np.ndarray]:
        """``eps(lambda)`` at ``p`` (Richardson ``d_eff``) and its resolution ratio."""
        full, half, w = self.data[p]
        f = np.array([self._at(full, x) for x in lam])  # (L, C)
        h = np.array([self._at(half, x) for x in lam])
        d = (2 * f - h).mean(axis=1)
        return 1 - lam * d / w.mean(), h.mean(axis=1) / f.mean(axis=1)


# ---------------------------------------------------------------- analysis


def fss_vs_shots(spec: dict[int, Spectra], prior: Prior) -> dict[str, Any]:
    """Crossings and collapse of ``Y`` at fixed ``K`` for one prior."""
    bb = born_budget_module()
    ks = K_GRID[prior]
    pairs = list(zip(SIZES, SIZES[1:], strict=False))
    out: dict[str, Any] = {
        "K": ks.tolist(),
        "lambda": {},
        "resolved": {},
        "crossings": {},
        "collapse": {},
    }
    rows: list[dict[str, Any]] = []
    for k in ks:
        curves, ok = {}, {}
        for n in SIZES:
            curves[n], conv = spec[n].curve(float(ridge_lambda(k, n, prior)))
            ok[n] = conv >= CONVERGED
        cr = crossings(curves)
        er = crossing_errors(curves, n_boot=200)
        row: dict[str, Any] = {"ok": ok, "cross": {}, "collapse": None}
        for a, b in pairs:
            c = cr[(a, b)]
            row["cross"][(a, b)] = (c, er[(a, b)] if c is not None else None)
        if all(ok.values()):
            row["collapse"] = bb.hh_collapse(curves)
        rows.append(row)
    for n in SIZES:
        out["lambda"][str(n)] = [float(ridge_lambda(k, n, prior)) for k in ks]
        out["resolved"][str(n)] = [bool(r["ok"][n]) for r in rows]
    for a, b in pairs:
        out["crossings"][f"{a}/{b}"] = {
            "p_cross": [r["cross"][(a, b)][0] for r in rows],
            "err": [r["cross"][(a, b)][1] for r in rows],
            "resolved": [bool(r["ok"][a] and r["ok"][b]) for r in rows],
        }
    for key in ("p_c", "p_c_err", "nu", "nu_err", "Q_min"):
        out["collapse"][key] = [
            None if r["collapse"] is None else float(r["collapse"][key]) for r in rows
        ]
    return out


def lambda_inf(spec: dict[int, Spectra]) -> dict[str, Any]:
    """Crossings and collapse of ``E[W] / (2^N - 1)`` (``lambda = inf``)."""
    bb = born_budget_module()
    lim = {n: spec[n].limit() for n in SIZES}
    cr = crossings(lim)
    er = crossing_errors(lim, n_boot=200)
    out: dict[str, Any] = {"collapse": bb.hh_collapse(lim), "crossings": {}}
    for a, b in zip(SIZES, SIZES[1:], strict=False):
        out["crossings"][f"{a}/{b}"] = [cr[(a, b)], er[(a, b)]]
    return out


def calibrate(
    fss: dict[str, dict[str, Any]], inf: dict[str, Any], spec: dict[int, Spectra]
) -> dict[str, Any]:
    """Deficits of the smallest size where the crossing appears and ``p_c`` converges.

    For each prior and ``K``: ``eps(N, lambda_N)`` at ``P_MAP`` for ``N = 4, 6, 8``.
    Onset: bracket of ``eps(N = 4)`` between the largest ``K`` with a 4/6
    crossing and the next ``K``. Converged: the largest ``eps(N = 4)`` with
    ``|p_c(K) - p_c(inf)| <=`` the ``p_c`` error of the collapse.
    """
    pc_inf = inf["collapse"]["p_c"]
    out: dict[str, Any] = {
        "points": {},
        "onset": {},
        "converged": {},
        "eps_on": EPS_ON,
        "eps_conv": EPS_CONV,
    }
    for prior in PRIORS:
        f = fss[prior]
        pts = []
        for i, k in enumerate(f["K"]):
            eps = {
                str(n): float(spec[n].deficit(np.array([f["lambda"][str(n)][i]]))[0][0])
                for n in SIZES
            }
            pts.append(
                {
                    "K": k,
                    "eps": eps,
                    "p_c": f["collapse"]["p_c"][i],
                    "p_c_err": f["collapse"]["p_c_err"][i],
                    "Q_min": f["collapse"]["Q_min"][i],
                }
            )
        out["points"][prior] = pts
        c = f["crossings"]["4/6"]
        idx = [
            i for i, v in enumerate(c["p_cross"]) if v is not None and c["resolved"][i]
        ]
        i_on = max(idx)
        out["onset"][prior] = {
            "K": [f["K"][i_on], f["K"][i_on + 1]],
            "eps_4": [pts[i_on]["eps"]["4"], pts[i_on + 1]["eps"]["4"]],
            "eps_6": [pts[i_on]["eps"]["6"], pts[i_on + 1]["eps"]["6"]],
        }
        ok = [
            q["eps"]["4"]
            for q in pts
            if q["p_c"] is not None and abs(q["p_c"] - pc_inf) <= q["p_c_err"]
        ]
        out["converged"][prior] = max(ok)
    return out


# ---------------------------------------------------------------- figures


def figure_fss(fss: dict[str, dict[str, Any]], inf: dict[str, Any], out: Path) -> None:
    """``p^*``, ``p_c``, ``nu`` and ``Q_min`` of the collapse at fixed ``K``."""
    fig, axes = plt.subplots(
        1, 3, figsize=(17.5, 4.7), gridspec_kw={"width_ratios": [1, 1, 1]}
    )
    cols = blues(len(SIZES))
    pc_inf = inf["collapse"]
    for ax, prior in zip(axes[:2], PRIORS, strict=True):
        f = fss[prior]
        ks = np.array(f["K"])
        for i, (pair, c) in enumerate(f["crossings"].items()):
            x = np.array([np.nan if v is None else v for v in c["p_cross"]], float)
            e = np.array([np.nan if v is None else v for v in c["err"]], float)
            ok = np.array(c["resolved"])
            ax.errorbar(
                ks,
                np.where(ok, x, np.nan),
                yerr=np.where(ok, e, np.nan),
                fmt="o-",
                color=cols[i + 1],
                label=f"$p^*$, N = {pair}",
                **STYLE,
            )
            ax.errorbar(
                ks,
                np.where(ok, np.nan, x),
                fmt="o--",
                color=cols[i + 1],
                mfc="white",
                **STYLE,
            )
            ci = inf["crossings"][pair]
            ax.axhline(ci[0], color=cols[i + 1], lw=0.7, ls=":")
        qm = np.array([np.inf if v is None else v for v in f["collapse"]["Q_min"]])
        pc = np.array([np.nan if v is None else v for v in f["collapse"]["p_c"]], float)
        pe = np.array(
            [np.nan if v is None else v for v in f["collapse"]["p_c_err"]], float
        )
        pc[qm > Q_MAX], pe[qm > Q_MAX] = np.nan, np.nan
        ax.errorbar(
            ks,
            pc,
            yerr=pe,
            fmt="s-",
            color="k",
            ms=4,
            lw=1.1,
            elinewidth=1.0,
            capsize=2,
            mfc="white",
            label="$p_c$, collapse N = 4, 6, 8",
        )
        ax.axhspan(
            pc_inf["p_c"] - pc_inf["p_c_err"],
            pc_inf["p_c"] + pc_inf["p_c_err"],
            color="0.6",
            alpha=0.35,
            lw=0,
        )
        ax.axhline(P_DELTA[0], color="0.35", lw=0.8, ls="--")
        if prior == "flat":
            ax.axvspan(1.0, ks.max() * 1.2, color="#fdd0a2", alpha=0.45, lw=0)
            ax.text(
                1.15,
                0.103,
                "K ≥ 1 shot: no crossing\nof N = 4/6",
                fontsize=8.5,
                color="#a63603",
            )
        ax.set_xscale("log")
        ax.set_xlim(ks.min(), ks.max())
        ax.set_ylim(0.095, 0.185)
        ax.set_xlabel("shots $K$ per input")
        ax.set_ylabel("$p^*$, $p_c$")
        ax.set_title(
            f"({'ab'[PRIORS.index(prior)]}) {PRIOR_LABEL[prior]}", fontsize=10.5
        )
    ax = axes[2]
    tw = ax.twinx()
    colors = {"flat": "#d94801", "iid": "#08519c"}
    for prior in PRIORS:
        f = fss[prior]
        ks = np.array(f["K"])
        nu = np.array([np.nan if v is None else v for v in f["collapse"]["nu"]], float)
        ne = np.array(
            [np.nan if v is None else v for v in f["collapse"]["nu_err"]], float
        )
        q = np.array(
            [np.nan if v is None else v for v in f["collapse"]["Q_min"]], float
        )
        nu[q > Q_MAX], ne[q > Q_MAX] = np.nan, np.nan
        ax.errorbar(
            ks,
            nu,
            yerr=ne,
            fmt="s-",
            color=colors[prior],
            ms=3.5,
            lw=1.0,
            elinewidth=0.8,
            capsize=1.5,
            mfc="white",
            label=rf"$\nu$, {prior}",
        )
        tw.plot(ks, q, ":", color=colors[prior], lw=1.2, label=rf"$Q_{{min}}$, {prior}")
    ax.axhspan(
        pc_inf["nu"] - pc_inf["nu_err"],
        pc_inf["nu"] + pc_inf["nu_err"],
        color="0.6",
        alpha=0.35,
        lw=0,
    )
    ax.axvline(1.0, color="0.5", lw=0.6)
    ax.set_xscale("log")
    tw.set_yscale("log")
    ax.set_ylim(0.3, 2.2)
    ax.set_xlabel("shots $K$ per input")
    ax.set_ylabel(r"$\nu$ (squares)")
    tw.set_ylabel(r"Houdayer-Hartmann $Q_{min}$ (dotted)")
    ax.set_title(r"(c) $\nu$ and collapse quality at fixed $K$", fontsize=10.5)
    h1, l1 = axes[0].get_legend_handles_labels()
    h3, l3 = ax.get_legend_handles_labels()
    h4, l4 = tw.get_legend_handles_labels()
    extra = [
        matplotlib.patches.Patch(color="0.6", alpha=0.35),
        plt.Line2D([], [], color="0.35", lw=0.8, ls="--"),
        plt.Line2D([], [], color="0.4", lw=0.7, ls=":"),
        plt.Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=3.2),
        plt.Line2D([], [], color="none"),
    ]
    fig.legend(
        h1 + h3 + h4 + extra,
        l1
        + l3
        + l4
        + [
            r"$\lambda = \infty$ ($E[W]/(2^N-1)$), collapse N = 4, 6, 8:"
            "\n"
            rf"$p_c$ = {pc_inf['p_c']:.3f} ± {pc_inf['p_c_err']:.3f}, "
            rf"$\nu$ = {pc_inf['nu']:.2f} ± {pc_inf['nu_err']:.2f}",
            rf"$\Delta$, N = 4-12: $p_c$ = {P_DELTA[0]} ± {P_DELTA[1]}",
            r"$\lambda = \infty$ crossing of the same pair",
            "open, dashed: S-limited (one size\nnot resolved, $d_{eff}$ biased low)",
            rf"$p_c$, $\nu$ drawn only where $Q_{{min}} \leq$ {Q_MAX:g}",
        ],
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.8,
        labelspacing=0.9,
    )
    fig.suptitle(
        "Haar brickwork, Z measurements, no final readout, T = 4N: crossing and "
        r"collapse of $Y = \lambda\, d_{eff}(\lambda)/(2^N-1)$ at a fixed shot budget "
        r"$K$, $\lambda = 1/(K\sigma^2)$ ($N$-dependent for i.i.d. inputs)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out / "fss_vs_shots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ratio_from_deficit(eps: np.ndarray) -> np.ndarray:
    """``(1 - eps) / eps``: the ``lambda / mu_bar`` that gives ``eps`` in the model.

    Inverse of :func:`deficit_estimate`; used to put the measured deficits on
    the colour scale of the map.
    """
    e = np.clip(np.asarray(eps, dtype=float), 1e-6, 1.0)
    return np.asarray((1 - e) / e)


R_ON = (1 - EPS_ON) / EPS_ON  # lambda / mu_bar at eps = EPS_ON (= 9)
R_CONV = (1 - EPS_CONV) / EPS_CONV  # lambda / mu_bar at eps = EPS_CONV (= 99)


def figure_map(
    spec: dict[int, Spectra],
    mu_bar: dict[int, tuple[float, float]],
    fss: dict[str, dict[str, Any]],
    inf: dict[str, Any],
    cal: dict[str, Any],
    out: Path,
) -> dict[str, Any]:
    """Map of ``log10(lambda / mu_bar)`` in ``(N, K)`` for both priors + calibration.

    ``mu_bar(N, p = 0.17)`` is measured for ``N = 4`` to 10 and extrapolated
    with the fit ``2^(a + b N)`` beyond. The measured deficits (``N = 4, 6, 8``)
    and the bounds of ``N = 10`` are drawn on the same scale through
    ``(1 - eps) / eps``.
    """
    a, b = fit_log2_mu_bar(list(mu_bar), [v[0] for v in mu_bar.values()])
    measured = sorted(mu_bar)

    def mb_of(n: np.ndarray) -> np.ndarray:
        """Measured ``mu_bar`` (log-interpolated) up to N = 10, fit beyond."""
        n = np.asarray(n, dtype=float)
        logm = np.interp(n, measured, np.log2([mu_bar[k][0] for k in measured]))
        return np.where(n <= measured[-1], 2.0**logm, mu_bar_model(n, a, b))

    n_axis = np.linspace(4.0, 30.0, 261)
    logk = np.linspace(-2.5, 10.5, 261)
    vmax = 4.0
    cmap = plt.get_cmap("RdBu")
    fig, axes = plt.subplots(
        1, 3, figsize=(18.5, 5.4), gridspec_kw={"width_ratios": [1, 1, 0.95]}
    )
    summary: dict[str, Any] = {
        "mu_bar_fit": {"a": a, "b": b},
        "boundaries": {},
        "R_on": R_ON,
        "R_conv": R_CONV,
    }
    mesh = None
    for ax, prior in zip(axes[:2], PRIORS, strict=True):
        nn, ll = np.meshgrid(n_axis, logk)
        scale = np.ones_like(nn) if prior == "flat" else 2.0**nn + 1
        r = np.log10(scale / 10.0**ll / mb_of(nn))
        mesh = ax.pcolormesh(
            nn,
            ll,
            np.clip(r, -vmax, vmax),
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            shading="auto",
            rasterized=True,
        )
        ax.contour(nn, ll, r, levels=[0.0], colors="k", linewidths=1.4)
        ax.contour(
            nn, ll, r, levels=[-1.0, 1.0], colors="k", linewidths=0.8, linestyles=":"
        )
        ax.contour(
            nn,
            ll,
            r,
            levels=[np.log10(R_ON)],
            colors="#fed976",
            linewidths=1.5,
            linestyles="--",
        )
        ax.contour(
            nn, ll, r, levels=[np.log10(R_CONV)], colors="#fed976", linewidths=1.8
        )
        s1 = 1.0 if prior == "flat" else 2.0**n_axis + 1
        k_star = s1 / mb_of(n_axis)
        summary["boundaries"][prior] = {
            "N": n_axis[::10].tolist(),
            "log10_K_lambda_eq_mu_bar": np.log10(k_star[::10]).tolist(),
            "log10_K_crossing_appears": np.log10(k_star[::10] / R_ON).tolist(),
            "log10_K_pc_of_lambda_inf": np.log10(k_star[::10] / R_CONV).tolist(),
        }
        # Measured deficits on the same scale (resolved points only).
        ks_meas = 10.0 ** np.arange(-2.0, 10.01, 1.0)
        for n in SIZES:
            lam_n = np.array([float(ridge_lambda(k, n, prior)) for k in ks_meas])
            keep = (lam_n >= LAM_GRID[0]) & (lam_n <= LAM_GRID[-1])
            e, conv = spec[n].deficit(lam_n[keep])
            good = conv >= CONVERGED
            ax.scatter(
                np.full(good.sum(), n),
                np.log10(ks_meas[keep][good]),
                c=np.clip(np.log10(ratio_from_deficit(e[good])), -vmax, vmax),
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
                s=46,
                edgecolors="k",
                linewidths=0.6,
                zorder=5,
            )
        lam10 = np.array([float(ridge_lambda(k, 10, prior)) for k in ks_meas])
        tight = lam10 >= 1.0  # bounds within a factor 2
        lo, hi = deficit_bounds(mu_bar[10][0], lam10[tight])
        ax.scatter(
            np.full(tight.sum(), 10),
            np.log10(ks_meas[tight]),
            c=np.clip(np.log10(ratio_from_deficit(np.sqrt(lo * hi))), -vmax, vmax),
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            s=46,
            marker="D",
            edgecolors="k",
            linewidths=0.6,
            zorder=5,
        )
        # Measured FSS status of each pair (x = N + 1).
        f = fss[prior]
        for (pair, c), x in zip(f["crossings"].items(), (5.0, 7.0), strict=True):
            p_inf, e_inf = inf["crossings"][pair]
            for j in range(0, len(f["K"]), 4):
                v, ev, ok = c["p_cross"][j], c["err"][j], c["resolved"][j]
                if not ok:
                    continue
                if v is None:
                    mk: dict[str, Any] = {"marker": "x", "c": "k"}
                elif abs(v - p_inf) <= np.hypot(ev, e_inf):
                    mk = {"marker": "*", "c": "white", "edgecolors": "k"}
                else:
                    mk = {"marker": "^", "c": "#fdae6b", "edgecolors": "k"}
                ax.scatter(
                    [x], [np.log10(f["K"][j])], s=40, linewidths=0.6, zorder=6, **mk
                )
        ax.axhline(0.0, color="0.3", lw=0.6)
        for kk in (2, 4, 6):
            ax.axhline(kk, color="0.3", lw=0.5, ls=(0, (1, 2)))
            ax.text(
                29.6, kk + 0.1, f"K = $10^{kk}$", color="0.2", fontsize=7.5, ha="right"
            )
        ax.text(29.6, 0.1, "K = 1", color="0.2", fontsize=7.5, ha="right")
        ax.axvline(10.5, color="0.3", lw=0.6, ls=(0, (3, 2)))
        ax.text(
            11.0, 10.0, r"extrapolated (fit of $\bar\mu(N)$)", color="white", fontsize=8
        )
        txt = {"flat": ((21, 7.0), (25, -1.6)), "iid": ((8, 8.0), (22, 2.5))}[prior]
        ax.text(
            *txt[0],
            "rank / min-cut regime:\nno crossing",
            color="white",
            fontsize=9.5,
            ha="center",
        )
        ax.text(
            *txt[1],
            "$\\Delta$ (Rényi-2) transition",
            color="white",
            fontsize=9.5,
            ha="center",
        )
        ax.set_xlim(n_axis[0], n_axis[-1])
        ax.set_ylim(logk[0], logk[-1])
        ax.set_xlabel("$N$ (qubits)")
        ax.set_ylabel(r"$\log_{10} K$ (shots per input)")
        ax.set_title(
            f"({'ab'[PRIORS.index(prior)]}) {PRIOR_LABEL[prior]}", fontsize=10.5
        )
    assert mesh is not None
    cb = fig.colorbar(mesh, ax=axes[1], pad=0.015)
    cb.set_label(
        r"$\log_{10}(\lambda / \bar\mu(N, p=0.17))$;"
        r" markers: $\log_{10}[(1-\epsilon)/\epsilon]$ measured"
    )

    # (c) calibration: p_c shift of the collapse vs lambda / mu_bar of N = 4.
    ax = axes[2]
    pc_inf = inf["collapse"]["p_c"]
    colors = {"flat": "#d94801", "iid": "#08519c"}
    m4 = mu_bar[4][0]
    for prior in PRIORS:
        f = fss[prior]
        pts = [
            (f["lambda"]["4"][i] / m4, q)
            for i, q in enumerate(cal["points"][prior])
            if q["p_c"] is not None and q["Q_min"] <= Q_MAX
        ]
        x = np.array([v for v, _ in pts])
        y = np.array([pc_inf - q["p_c"] for _, q in pts])
        e = np.array([q["p_c_err"] for _, q in pts])
        ax.errorbar(
            x,
            y,
            yerr=e,
            fmt="o",
            color=colors[prior],
            mfc="white",
            label=f"{prior} prior: collapse shift",
            **STYLE,
        )
        ko = cal["onset"][prior]["K"]
        lo_on = sorted(float(ridge_lambda(k, 4, prior)) / m4 for k in ko)
        ax.axvspan(
            lo_on[0],
            lo_on[1],
            color=colors[prior],
            alpha=0.18,
            lw=0,
            label=f"{prior}: 4/6 crossing appears (bracket)",
        )
    ax.axhspan(
        -inf["collapse"]["p_c_err"],
        inf["collapse"]["p_c_err"],
        color="0.6",
        alpha=0.35,
        lw=0,
    )
    ax.axvline(1.0, color="k", lw=1.4)
    ax.axvline(R_ON, color="#d4a017", lw=1.5, ls="--")
    ax.axvline(R_CONV, color="#d4a017", lw=1.8)
    ax.set_xscale("log")
    ax.set_xlabel(
        r"$\lambda / \bar\mu$ of the smallest size (N = 4) at its $\lambda_N$"
    )
    ax.set_ylabel(r"$p_c(\lambda=\infty) - p_c(K)$, collapse N = 4, 6, 8")
    ax.set_title(
        r"(c) what $\lambda \gg \bar\mu$ means on the measured FSS", fontsize=10.5
    )
    conv = cal["converged"]
    r_conv = {}
    for pr, v in conv.items():
        i = next(i for i, q in enumerate(cal["points"][pr]) if q["eps"]["4"] == v)
        r_conv[pr] = fss[pr]["lambda"]["4"][i] / m4
    summary["measured_lambda_over_mu4"] = {"p_c_converged": r_conv}
    handles = [
        plt.Line2D([], [], color="k", lw=1.4),
        plt.Line2D([], [], color="k", lw=0.8, ls=":"),
        plt.Line2D([], [], color="#d4a017", lw=1.5, ls="--"),
        plt.Line2D([], [], color="#d4a017", lw=1.8),
        plt.Line2D([], [], marker="o", color="0.6", mec="k", ls="none", ms=7),
        plt.Line2D([], [], marker="D", color="0.6", mec="k", ls="none", ms=6),
        plt.Line2D([], [], marker="*", color="white", mec="k", ls="none", ms=9),
        plt.Line2D([], [], marker="^", color="#fdae6b", mec="k", ls="none", ms=7),
        plt.Line2D([], [], marker="x", color="k", ls="none", ms=7),
    ]
    labels = [
        r"$\lambda = \bar\mu$: $K^* = 1/\bar\mu$ (flat), $(2^N+1)/\bar\mu$ (i.i.d.)",
        r"$\lambda = 0.1\,\bar\mu$ and $10\,\bar\mu$",
        rf"$\lambda = {R_ON:.0f}\,\bar\mu$ ($\epsilon$ = {EPS_ON}): crossing appears"
        "\n"
        r"(measured on N = 4/6: $\lambda/\bar\mu_4$ in the brackets of c)",
        rf"$\lambda = {R_CONV:.0f}\,\bar\mu$ ($\epsilon$ = {EPS_CONV}): $p_c$ = "
        r"$p_c(\lambda=\infty)$"
        "\n"
        rf"within errors (measured: {r_conv['flat']:.0f} flat, "
        rf"{r_conv['iid']:.0f} i.i.d.)",
        r"measured $\epsilon$ at p = 0.17, N = 4, 6, 8 (resolved)",
        r"N = 10: exact bounds on $\epsilon$ ($\lambda \geq 1$)",
        r"pair N/N+2 at x = N+1: $p^*$ = $p^*(\lambda=\infty)$ within errors",
        r"crossing, shifted from $p^*(\lambda=\infty)$",
        "no crossing in 0.10 ≤ p ≤ 0.24",
    ]
    h3, l3 = ax.get_legend_handles_labels()
    extra_l = [rf"$\bar\mu$: measured N = 4-10, beyond $2^{{{a:.2f} {b:+.3f} N}}$"]
    fig.legend(
        handles + h3 + [plt.Line2D([], [], color="none")],
        labels + l3 + extra_l,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.6,
        labelspacing=0.85,
    )
    fig.suptitle(
        "Where the Haar learnability transition is visible (Z measurements, no final "
        r"readout, T = 4N): $\lambda/\bar\mu$ in the plane (N, K), "
        r"$\lambda = 1/(K\sigma^2)$, measured FSS and deficits on top",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out / "transition_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--born-runs",
        type=Path,
        required=True,
        help="runs of experiments/born_budget (haar_N4/6/8.json)",
    )
    ap.add_argument(
        "--lambda-scale",
        type=Path,
        default=HERE.parent / "born_budget" / "figures" / "lambda_scale.json",
    )
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    ap.add_argument(
        "--reuse",
        action="store_true",
        help="reuse the FSS of an existing summary.json (figures only)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = {n: Spectra(n, build_cache(args.born_runs, n, args.cache)) for n in SIZES}
    ls = json.loads(args.lambda_scale.read_text())
    mu_bar: dict[int, tuple[float, float]] = {}
    for n_str, d in ls["mu_bar"].items():
        i = int(np.argmin(abs(np.array(d["p"]) - float(P_MAP))))
        mu_bar[int(n_str)] = (d["mean"][i], d["err"][i])
    old = args.out / "summary.json"
    if args.reuse and old.exists():
        prev = json.loads(old.read_text())
        fss, inf = prev["fss"], prev["lambda_inf"]
    else:
        fss = {prior: fss_vs_shots(spec, prior) for prior in PRIORS}
        inf = lambda_inf(spec)
    cal = calibrate(fss, inf, spec)
    figure_fss(fss, inf, args.out)
    mp = figure_map(spec, mu_bar, fss, inf, cal, args.out)
    lam_chk = np.logspace(0, 3, 13)
    check = {}
    for n in SIZES:
        e, conv = spec[n].deficit(lam_chk)
        keep = (conv >= CONVERGED) & (e > 1e-3)
        est = deficit_estimate(mu_bar[n][0], lam_chk)
        check[str(n)] = float(np.max(np.abs(est[keep] / e[keep] - 1)))
    mp["model_check_max_rel_dev_lambda_ge_1"] = check
    summary = {
        "p_map": float(P_MAP),
        "p_window": list(P_WINDOW),
        "sizes": list(SIZES),
        "mu_bar_p017": {str(k): v for k, v in mu_bar.items()},
        "fss": fss,
        "lambda_inf": inf,
        "calibration": cal,
        "map": mp,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(
        json.dumps(
            {
                "onset": cal["onset"],
                "converged": cal["converged"],
                "mu_bar_fit": mp["mu_bar_fit"],
                "lambda_inf": inf,
            },
            indent=1,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
