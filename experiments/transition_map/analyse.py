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
import matplotlib.patheffects as pe  # noqa: E402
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
    deficit_estimate,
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
        1, 3, figsize=(17.0, 4.7), gridspec_kw={"width_ratios": [1, 1, 0.8]}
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
        else:
            k_fail = min(k for k, q in zip(ks, qm, strict=True) if q > Q_MAX)
            ax.axvspan(k_fail, 300.0, color="#fdd0a2", alpha=0.45, lw=0)
            ax.text(
                k_fail * 1.15,
                0.176,
                "collapse fails:\nN = 4 in the rank\nregime, N = 8 not",
                fontsize=8.5,
                color="#a63603",
                va="top",
            )
        ax.set_xscale("log")
        ax.set_xlim(ks.min(), ks.max() if prior == "flat" else 300.0)
        ax.set_ylim(0.095, 0.185)
        ax.set_xlabel("shots $K$ per input")
        ax.set_ylabel("$p^*$, $p_c$")
        ax.set_title(
            f"({'ab'[PRIORS.index(prior)]}) {PRIOR_LABEL[prior]}", fontsize=10.5
        )
    ax = axes[2]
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
    ax.axhspan(
        pc_inf["nu"] - pc_inf["nu_err"],
        pc_inf["nu"] + pc_inf["nu_err"],
        color="0.6",
        alpha=0.35,
        lw=0,
    )
    ax.axvline(1.0, color="0.5", lw=0.6)
    ax.set_xscale("log")
    ax.set_ylim(0.3, 2.2)
    ax.set_xlabel("shots $K$ per input")
    ax.set_ylabel(r"$\nu$, collapse N = 4, 6, 8")
    ax.set_title(r"(c) $\nu$ at fixed $K$", fontsize=10.5)
    h1, l1 = axes[0].get_legend_handles_labels()
    h3, l3 = ax.get_legend_handles_labels()
    extra = [
        matplotlib.patches.Patch(color="0.6", alpha=0.35),
        plt.Line2D([], [], color="0.35", lw=0.8, ls="--"),
        plt.Line2D([], [], color="0.4", lw=0.7, ls=":"),
        plt.Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=3.2),
        plt.Line2D([], [], color="none"),
    ]
    fig.legend(
        h1 + h3 + extra,
        l1
        + l3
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


R_ON = (1 - EPS_ON) / EPS_ON  # lambda / mu_bar at eps = EPS_ON (= 9)
R_CONV = (1 - EPS_CONV) / EPS_CONV  # lambda / mu_bar at eps = EPS_CONV (= 99)


def mu_bar_from_runs(path: Path, p: str = P_MAP) -> tuple[float, float, int]:
    """``E[Tr J^2] / E[Tr J]`` at ``p`` from the moments of ``run.py``.

    Returns the ratio of the circuit means, its jackknife error and the number
    of circuits.
    """
    run = json.loads(path.read_text())
    rs = run["runs"][p]
    t1 = np.array([r["tr_j"] for r in rs])
    t2 = np.array([r["tr_j2"] for r in rs])
    c = len(rs)
    ratio = float(t2.mean() / t1.mean())
    jack = np.array([(t2.sum() - t2[i]) / (t1.sum() - t1[i]) for i in range(c)])
    err = float(np.sqrt((c - 1) / c * np.sum((jack - jack.mean()) ** 2)))
    return ratio, err, c


def figure_map(
    mu_bar: dict[int, tuple[float, float]],
    fss: dict[str, dict[str, Any]],
    inf: dict[str, Any],
    cal: dict[str, Any],
    out: Path,
) -> dict[str, Any]:
    """Map of ``log10(lambda / mu_bar)`` in ``(N, K)`` for both priors.

    (a, b) the map, with the line ``lambda = mu_bar`` and the two levels of
    ``lambda / mu_bar`` calibrated on the measured FSS, and the measured status
    of the pairs 4/6 and 6/8. (c) ``mu_bar(N)`` measured and its fit. (d) the
    calibration: shift of ``p_c`` against ``lambda / mu_bar`` of ``N = 4``.
    """
    measured = sorted(mu_bar)
    a, b, _, _ = weighted_log2_fit(
        measured, [mu_bar[k][0] for k in measured], [mu_bar[k][1] for k in measured]
    )
    n_last = measured[-1]

    def mb_of(n: np.ndarray) -> np.ndarray:
        """Measured ``mu_bar`` (log-interpolated) up to the last N, fit beyond."""
        n = np.asarray(n, dtype=float)
        logm = np.interp(n, measured, np.log2([mu_bar[k][0] for k in measured]))
        m_last = mu_bar[n_last][0]
        return np.where(n <= n_last, 2.0**logm, m_last * 2.0 ** (b * (n - n_last)))

    n_axis = np.linspace(4.0, 30.0, 261)
    logk = np.linspace(-2.0, 10.0, 241)
    vmax = 3.0
    cmap = plt.get_cmap("RdBu")
    fig = plt.figure(figsize=(16.0, 10.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.045], hspace=0.40, wspace=0.18)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    cax = fig.add_subplot(gs[0, 2])
    summary: dict[str, Any] = {
        "mu_bar_fit": {"a": a, "b": b},
        "boundaries": {},
        "R_on": R_ON,
        "R_conv": R_CONV,
    }
    mesh = None
    halo = [pe.withStroke(linewidth=2.2, foreground="k")]
    line_kw: dict[str, Any] = {
        "fontsize": 9,
        "rotation_mode": "anchor",
        "ha": "left",
        "path_effects": halo,
        "fontweight": "bold",
    }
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
        s1 = 1.0 if prior == "flat" else 2.0**n_axis + 1
        k_star = s1 / mb_of(n_axis)
        curves = (
            (k_star, "white", "-", 1.3, r"$\lambda = \bar\mu$  ($K^*$)"),
            (
                k_star / R_ON,
                "#fed976",
                "--",
                1.8,
                rf"$\lambda = {R_ON:.0f}\bar\mu$: crossing appears",
            ),
            (
                k_star / R_CONV,
                "#fed976",
                "-",
                2.0,
                rf"$\lambda = {R_CONV:.0f}\bar\mu$: $p_c$ of $\Delta$",
            ),
        )
        for kk, col, ls, lw, lab in curves:
            y = np.log10(kk)
            ax.plot(
                n_axis,
                y,
                color=col,
                ls=ls,
                lw=lw,
                path_effects=[pe.withStroke(linewidth=lw + 1.2, foreground="k")],
            )
            # Label along the line, near N = 21 (or where it is inside the axes).
            i = int(np.argmin(abs(n_axis - (21 if prior == "flat" else 13))))
            if logk[0] + 0.3 < y[i] < logk[-1] - 0.5:
                d = (y[i + 5] - y[i - 5]) / (n_axis[i + 5] - n_axis[i - 5])
                ang = np.degrees(np.arctan(d * ax.get_data_ratio() * 26 / 12 * 0.62))
                ax.text(n_axis[i], y[i] + 0.25, lab, color=col, rotation=ang, **line_kw)
        summary["boundaries"][prior] = {
            "N": n_axis[::10].tolist(),
            "log10_K_lambda_eq_mu_bar": np.log10(k_star[::10]).tolist(),
            "log10_K_crossing_appears": np.log10(k_star[::10] / R_ON).tolist(),
            "log10_K_pc_of_lambda_inf": np.log10(k_star[::10] / R_CONV).tolist(),
        }
        # Measured FSS status of each pair (x = N + 1).
        f = fss[prior]
        for (pair, c), x in zip(f["crossings"].items(), (5.0, 7.0), strict=True):
            p_inf, e_inf = inf["crossings"][pair]
            for j in range(0, len(f["K"]), 2):
                v, ev, ok = c["p_cross"][j], c["err"][j], c["resolved"][j]
                if not ok:
                    continue
                if v is None:
                    mk: dict[str, Any] = {"marker": "x", "c": "k", "s": 26}
                elif abs(v - p_inf) <= np.hypot(ev, e_inf):
                    mk = {"marker": "*", "c": "white", "edgecolors": "k", "s": 70}
                else:
                    mk = {"marker": "^", "c": "#fdae6b", "edgecolors": "k", "s": 34}
                ax.scatter([x], [np.log10(f["K"][j])], linewidths=0.6, zorder=6, **mk)
        for kk in (0, 2, 4, 6):
            ax.axhline(kk, color="0.25", lw=0.5, ls=(0, (1, 2)))
        ax.axvline(n_last + 0.5, color="0.25", lw=0.7, ls=(0, (4, 2)))
        ax.text(
            n_last + 0.8,
            logk[-1] - 0.4,
            r"$\bar\mu$ extrapolated $\rightarrow$",
            color="white",
            fontsize=8.5,
            va="top",
        )
        ax.text(
            5.0,
            logk[-1] - 0.4,
            "pairs 4/6, 6/8\n(measured)",
            fontsize=8,
            color="white",
            va="top",
        )
        ax.set_xlim(n_axis[0], n_axis[-1])
        ax.set_ylim(logk[0], logk[-1])
        ax.set_xlabel("$N$ (qubits)")
        ax.set_ylabel(r"$\log_{10} K$ (shots per input)")
        ax.set_title(
            f"({'ab'[PRIORS.index(prior)]}) {PRIOR_LABEL[prior]}", fontsize=10.5
        )
    assert mesh is not None
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(
        r"$\log_{10}(\lambda/\bar\mu)$  (blue: transition of $\Delta$, "
        "red: rank / min cut)"
    )

    # (c) mu_bar(N) measured and fit.
    ax = axes[2]
    ns = np.array(measured)
    ax.errorbar(
        ns,
        [mu_bar[k][0] for k in measured],
        yerr=[mu_bar[k][1] for k in measured],
        fmt="o",
        color="#08306b",
        ms=5,
        capsize=2,
        label=r"measured, $p$ = 0.17",
    )
    xx = np.linspace(3.5, 30, 100)
    ax.plot(
        xx,
        mu_bar_model(xx, a, b),
        color="#08306b",
        lw=0.9,
        ls="--",
        label=rf"fit $2^{{{a:.2f} {b:+.3f} N}}$",
    )
    ax.set_yscale("log")
    ax.set_xlabel("$N$ (qubits)")
    ax.set_ylabel(r"$\bar\mu = E[\mathrm{Tr}\,J^2]/E[\mathrm{Tr}\,J]$")
    ax.set_title(
        r"(c) $\bar\mu(N)$ at $p$ = 0.17: measured to N = "
        f"{n_last}, extrapolated beyond",
        fontsize=10.5,
    )
    ax.legend(frameon=False, fontsize=9)

    # (d) calibration: p_c shift of the collapse vs lambda / mu_bar of N = 4.
    ax = axes[3]
    pc_inf = inf["collapse"]["p_c"]
    colors = {"flat": "#d94801", "iid": "#08519c"}
    m4 = mu_bar[4][0]
    r_conv = {}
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
            label={"flat": "flat prior", "iid": "i.i.d. prior"}[prior],
            **STYLE,
        )
        ko = cal["onset"][prior]["K"]
        lo_on = sorted(float(ridge_lambda(k, 4, prior)) / m4 for k in ko)
        ax.axvspan(lo_on[0], lo_on[1], color=colors[prior], alpha=0.18, lw=0)
        v = cal["converged"][prior]
        i = next(i for i, q in enumerate(cal["points"][prior]) if q["eps"]["4"] == v)
        r_conv[prior] = f["lambda"]["4"][i] / m4
    summary["measured_lambda_over_mu4"] = {"p_c_converged": r_conv}
    ax.axhspan(
        -inf["collapse"]["p_c_err"],
        inf["collapse"]["p_c_err"],
        color="0.6",
        alpha=0.35,
        lw=0,
    )
    ax.axvline(1.0, color="k", lw=1.3)
    ax.axvline(R_ON, color="#d4a017", lw=1.8, ls="--")
    ax.axvline(R_CONV, color="#d4a017", lw=2.0)
    ax.text(1.08, 0.047, r"$\lambda = \bar\mu$", fontsize=8.5)
    ax.text(R_ON * 1.08, 0.047, "crossing\nappears", fontsize=8.5, va="top")
    ax.text(R_CONV * 1.08, 0.047, r"$p_c$ of $\Delta$", fontsize=8.5, va="top")
    ax.text(
        0.03,
        0.06,
        "shaded: K where the 4/6 crossing appears\n"
        "grey: error of $p_c(\lambda = \infty)$",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax.set_xscale("log")
    ax.set_ylim(-0.008, 0.05)
    ax.set_xlabel(r"$\lambda/\bar\mu$ of the smallest size (N = 4)")
    ax.set_ylabel(r"$p_c(\lambda=\infty) - p_c(K)$, collapse N = 4, 6, 8")
    ax.set_title(
        r"(d) calibration on the measured collapse: what $\lambda \gg "
        r"\bar\mu$ means",
        fontsize=10.5,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    handles = [
        plt.Line2D([], [], marker="*", color="white", mec="k", ls="none", ms=10),
        plt.Line2D([], [], marker="^", color="#fdae6b", mec="k", ls="none", ms=7),
        plt.Line2D([], [], marker="x", color="k", ls="none", ms=6),
    ]
    labels = [
        r"pair N/N+2 (drawn at N+1): $p^*$ = $p^*(\lambda=\infty)$",
        r"crossing, shifted to lower $p$",
        "no crossing",
    ]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.45, 0.505),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Where the Haar learnability transition is visible (Z measurements, no "
        r"final readout, T = 4N), $\lambda = 1/(K\sigma^2)$",
        fontsize=12.5,
        y=0.955,
    )
    fig.savefig(out / "transition_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary


def weighted_log2_fit(
    sizes: Any, mean: Any, err: Any
) -> tuple[float, float, float, float]:
    """Weighted fit ``log2 mu_bar = a + b N``: ``(a, b, sigma_a, sigma_b)``.

    Weights ``1 / sigma^2`` with ``sigma = err / (mean ln 2)``; the errors are
    from the covariance, scaled by ``sqrt(chi^2 / dof)`` when it exceeds 1.
    """
    x = np.asarray(sizes, float)
    y = np.log2(np.asarray(mean, float))
    sig = np.asarray(err, float) / (np.asarray(mean, float) * np.log(2))
    w = 1 / sig**2
    design = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    coef = cov @ design.T @ (w * y)
    dof = len(x) - 2
    if dof > 0:
        chi2 = float(np.sum(w * (y - design @ coef) ** 2))
        cov = cov * max(1.0, chi2 / dof)
    return (
        float(coef[0]),
        float(coef[1]),
        float(np.sqrt(cov[0, 0])),
        float(np.sqrt(cov[1, 1])),
    )


def figure_mu_bar(
    ls: dict[str, Any], mu_bar: dict[int, tuple[float, float]], out: Path
) -> dict[str, Any]:
    """Fit of ``mu_bar(N) = 2^(a + b N)``: at ``p = 0.17`` and against ``p``."""
    cols = blues(len(ls["mu_bar"]) + 1)
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1, 1]}
    )
    # (a) mu_bar(N, p) against p for each N (#407 runs).
    ax = axes[0]
    for col, (n_str, d) in zip(
        cols, sorted(ls["mu_bar"].items(), key=lambda kv: int(kv[0])), strict=False
    ):
        ax.errorbar(
            d["p"],
            d["mean"],
            yerr=d["err"],
            fmt="o-",
            color=col,
            label=f"N = {n_str}",
            **STYLE,
        )
    for n, (m, e) in mu_bar.items():
        if str(n) not in ls["mu_bar"] or n >= 10:
            ax.errorbar(
                [float(P_MAP)],
                [m],
                yerr=[e],
                fmt="D",
                color="#08306b",
                ms=5,
                capsize=2,
                mfc="white",
            )
    ax.axvline(float(P_MAP), color="0.35", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("$p$")
    ax.set_ylabel(r"$\bar\mu = E[\mathrm{Tr}\,J^2] / E[\mathrm{Tr}\,J]$")
    ax.set_title(
        r"(a) $\bar\mu(N, p)$; diamonds: new runs at $p$ = 0.17", fontsize=10.5
    )
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    # (b) fit at p = 0.17.
    ax = axes[1]
    ns = np.array(sorted(mu_bar))
    m = np.array([mu_bar[k][0] for k in ns])
    e = np.array([mu_bar[k][1] for k in ns])
    a, b, sa, sb = weighted_log2_fit(ns, m, e)
    ax.errorbar(
        ns,
        m,
        yerr=e,
        fmt="o",
        color="#08306b",
        ms=5,
        capsize=2,
        label=r"measured, $p$ = 0.17",
    )
    xx = np.linspace(3.5, max(ns) + 2.5, 100)
    ax.plot(
        xx,
        2.0 ** (a + b * xx),
        color="#08306b",
        lw=1.1,
        label=rf"fit $2^{{{a:.2f} - {abs(b):.3f} N}}$"
        "\n"
        rf"slope $b$ = {b:.3f} ± {sb:.3f}",
    )
    ax.plot(
        xx,
        0.44 * 2.0 ** (-0.43 * (xx - 4)),
        color="#e31a1c",
        lw=0.9,
        ls=":",
        label=r"$0.44 \cdot 2^{-0.43 (N-4)}$ (#407)",
    )
    ax.set_yscale("log", base=2)
    ax.set_xlabel("$N$ (qubits)")
    ax.set_ylabel(r"$\bar\mu(N, p = 0.17)$ (log$_2$ scale)")
    ax.set_title(r"(b) fit $\log_2 \bar\mu = a + bN$ at $p$ = 0.17", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.8)
    # (c) slope b against p, from the sizes measured at that p.
    ax = axes[2]
    p_common = [0.10, 0.14, 0.17, 0.20, 0.24]
    rows = []
    for pp in p_common:
        xs, ms, es = [], [], []
        for n_str, d in ls["mu_bar"].items():
            pg = np.array(d["p"])
            if pg.min() - 1e-9 <= pp <= pg.max() + 1e-9:
                xs.append(int(n_str))
                ms.append(float(np.interp(pp, pg, d["mean"])))
                es.append(float(np.interp(pp, pg, d["err"])))
        if abs(pp - float(P_MAP)) < 1e-9:
            xs, ms, es = list(ns), list(m), list(e)
        if len(xs) >= 3:
            fa, fb, _, fsb = weighted_log2_fit(xs, ms, es)
            rows.append((pp, fb, fsb, max(xs)))
    pr = np.array([r[0] for r in rows])
    ax.errorbar(
        pr,
        [r[1] for r in rows],
        yerr=[r[2] for r in rows],
        fmt="s-",
        color="k",
        ms=4.5,
        capsize=2,
        mfc="white",
        lw=1.0,
    )
    for pp, fb, _, nmax in rows:
        ax.annotate(
            f"N ≤ {nmax}",
            (pp, fb),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=7.5,
        )
    ax.axhline(-0.43, color="#e31a1c", lw=0.9, ls=":")
    ax.axvline(float(P_MAP), color="0.35", lw=0.8, ls="--")
    ax.set_xlabel("$p$")
    ax.set_ylabel(r"slope $b$ of $\log_2 \bar\mu(N)$")
    ax.set_title(r"(c) slope $b(p)$ of the fit", fontsize=10.5)
    fig.suptitle(
        "Typical eigenvalue of the Fisher frame, Haar, Z measurements, "
        r"no final readout, T = 4N: $\bar\mu(N) \approx 2^{a + bN}$",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "mu_bar_fit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {
        "p": float(P_MAP),
        "a": a,
        "b": b,
        "sigma_a": sa,
        "sigma_b": sb,
        "sizes": ns.tolist(),
        "slope_vs_p": [
            {"p": r[0], "b": r[1], "sigma_b": r[2], "N_max": r[3]} for r in rows
        ],
    }


REGIME_COLORS = ("#f4a582", "#fee391", "#92c5de")  # no crossing, shifted, Delta


def boundary_band(
    mu_bar: dict[int, tuple[float, float]], n_axis: np.ndarray, n_boot: int = 2000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``mu_bar(N)``: central curve and 16/84 % band from a bootstrap of the fit.

    Measured sizes are log-interpolated; beyond the last one, ``mu_bar`` decays
    with the slope ``b`` of the fit ``2^(a + b N)`` from the last measured
    point; the band redraws the fit with each ``mu_bar`` resampled within its
    error.
    """
    measured = sorted(mu_bar)
    m = np.array([mu_bar[k][0] for k in measured])
    e = np.array([mu_bar[k][1] for k in measured])
    a, b, _, _ = weighted_log2_fit(measured, m, e)
    logm = np.interp(n_axis, measured, np.log2(m))
    inside = n_axis <= measured[-1]
    n_last = measured[-1]
    # Beyond the last size: slope of the fit, anchored on the last measured point.
    central = np.where(inside, 2.0**logm, m[-1] * 2.0 ** (b * (n_axis - n_last)))
    rng = np.random.default_rng(416)
    draws = []
    for _ in range(n_boot):
        mm = np.maximum(m + e * rng.normal(size=len(m)), 1e-6)
        _, bb, _, _ = weighted_log2_fit(measured, mm, e)
        draws.append(
            np.where(inside, central, mm[-1] * 2.0 ** (bb * (n_axis - n_last)))
        )
    lo, hi = np.percentile(np.array(draws), [16, 84], axis=0)
    return central, lo, hi


def figure_heatmap(
    mu_bar: dict[int, tuple[float, float]],
    fss: dict[str, dict[str, Any]],
    inf: dict[str, Any],
    out: Path,
) -> dict[str, Any]:
    """Phase diagram in ``(N, K)``: the three regimes set by ``lambda / mu_bar``.

    Regimes from the levels calibrated on the measured FSS: no crossing
    (``lambda < 9 mu_bar``), crossing with a shifted ``p_c`` (9 to 99), and
    the transition of ``Delta`` (``lambda > 99 mu_bar``). Thin labelled lines:
    ``log10(lambda / mu_bar)``. Bands: 16-84 % of the extrapolated boundary.
    """
    n_last = max(mu_bar)
    n_axis = np.linspace(4.0, 30.0, 521)
    logk = np.linspace(-2.0, 10.0, 481)
    central, mb_lo, mb_hi = boundary_band(mu_bar, n_axis)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True)
    plt.subplots_adjust(wspace=0.06)
    summary: dict[str, Any] = {}
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for ax, prior in zip(axes, PRIORS, strict=True):
        nn, ll = np.meshgrid(n_axis, logk)
        scale = np.ones_like(nn) if prior == "flat" else 2.0**nn + 1
        mb = np.broadcast_to(central, nn.shape)
        r = np.log10(scale / 10.0**ll / mb)
        ax.contourf(
            nn,
            ll,
            r,
            levels=[-99, np.log10(R_ON), np.log10(R_CONV), 99],
            colors=REGIME_COLORS,
        )
        s1 = 1.0 if prior == "flat" else 2.0**n_axis + 1
        out_p: dict[str, Any] = {"N": n_axis[::20].tolist()}
        for ratio, col, ls, lw, key in (
            (1.0, "k", "-", 1.4, "lambda_eq_mu_bar"),
            (R_ON, "#b35806", "--", 1.8, "crossing_appears"),
            (R_CONV, "#08306b", "-", 2.0, "pc_of_Delta"),
        ):
            y = np.log10(s1 / (ratio * central))
            ax.plot(n_axis, y, color=col, ls=ls, lw=lw, zorder=4)
            ext = n_axis >= n_last
            ylo = np.log10(s1 / (ratio * mb_hi))
            yhi = np.log10(s1 / (ratio * mb_lo))
            ax.fill_between(
                n_axis[ext], ylo[ext], yhi[ext], color=col, alpha=0.18, lw=0, zorder=3
            )
            out_p[f"log10_K_{key}"] = y[::20].tolist()
            out_p[f"log10_K_{key}_band"] = [ylo[::20].tolist(), yhi[::20].tolist()]
        summary[prior] = out_p
        # Line labels.
        xl = 22.0 if prior == "flat" else 11.5
        i = int(np.argmin(abs(n_axis - xl)))
        for ratio, col, lab in (
            (1.0, "k", r"$\lambda = \bar\mu$ ($K^*$)"),
            (R_ON, "#b35806", rf"$\lambda = {R_ON:.0f}\bar\mu$"),
            (R_CONV, "#08306b", rf"$\lambda = {R_CONV:.0f}\bar\mu$"),
        ):
            y = np.log10(s1 / (ratio * central))
            d = (y[i + 10] - y[i - 10]) / (n_axis[i + 10] - n_axis[i - 10])
            ang = float(np.degrees(np.arctan(d * (26 / 12) * (6.6 / 7.3))))
            ax.text(
                n_axis[i],
                y[i] + 0.22,
                lab,
                color=col,
                rotation=ang,
                rotation_mode="anchor",
                fontsize=9.5,
                path_effects=halo,
                zorder=7,
            )
        # Measured FSS status of the pairs (x = N + 1).
        f = fss[prior]
        for (pair, c), x in zip(f["crossings"].items(), (5.0, 7.0), strict=True):
            p_inf, e_inf = inf["crossings"][pair]
            for j in range(0, len(f["K"]), 2):
                v, ev, ok = c["p_cross"][j], c["err"][j], c["resolved"][j]
                if not ok:
                    continue
                if v is None:
                    mk: dict[str, Any] = {"marker": "x", "c": "k", "s": 24}
                elif abs(v - p_inf) <= np.hypot(ev, e_inf):
                    mk = {"marker": "*", "c": "white", "edgecolors": "k", "s": 64}
                else:
                    mk = {"marker": "^", "c": "#fdae6b", "edgecolors": "k", "s": 30}
                ax.scatter([x], [np.log10(f["K"][j])], linewidths=0.6, zorder=6, **mk)
        # Typical shot budgets and where they reach each regime.
        for kk in (2, 4, 6):
            ax.axhline(kk, color="0.2", lw=0.6, ls=(0, (5, 3)), zorder=2)
            ax.text(
                29.7,
                kk + 0.1,
                f"K = $10^{kk}$",
                ha="right",
                fontsize=8.5,
                color="0.15",
                path_effects=halo,
            )
        ax.axvline(n_last + 0.5, color="0.3", lw=0.7, ls=(0, (2, 2)))
        ax.text(
            n_last + 0.8,
            9.75,
            r"measured $\bar\mu$ | extrapolated",
            fontsize=8,
            color="0.25",
            ha="right",
            va="top",
            path_effects=halo,
        )
        ax.set_xlim(n_axis[0], n_axis[-1])
        ax.set_ylim(logk[0], logk[-1])
        ax.set_xlabel("$N$ (qubits)")
        ax.set_title(f"({'ab'[PRIORS.index(prior)]}) {PRIOR_LABEL[prior]}", fontsize=11)
    axes[0].set_ylabel(r"$\log_{10} K$  (shots per input state)")
    # Regime names.
    axes[0].text(
        18,
        7.5,
        "no crossing\n(rank / min cut)",
        ha="center",
        fontsize=11,
        color="#67001f",
    )
    axes[0].text(
        26.5, -1.3, r"transition of $\Delta$", ha="center", fontsize=11, color="#08306b"
    )
    axes[1].text(
        6.6,
        8.5,
        "no crossing\n(rank / min cut)",
        ha="center",
        fontsize=11,
        color="#67001f",
    )
    axes[1].text(
        22,
        3.0,
        r"transition of $\Delta$" "\n" r"($p_c \approx 0.16$-$0.17$)",
        ha="center",
        fontsize=11,
        color="#08306b",
    )
    handles = [
        matplotlib.patches.Patch(color=REGIME_COLORS[0]),
        matplotlib.patches.Patch(color=REGIME_COLORS[1]),
        matplotlib.patches.Patch(color=REGIME_COLORS[2]),
        matplotlib.patches.Patch(color="0.4", alpha=0.25),
        plt.Line2D([], [], marker="*", color="white", mec="k", ls="none", ms=10),
        plt.Line2D([], [], marker="^", color="#fdae6b", mec="k", ls="none", ms=7),
        plt.Line2D([], [], marker="x", color="k", ls="none", ms=6),
    ]
    labels = [
        rf"$\lambda < {R_ON:.0f}\bar\mu$: no crossing",
        rf"${R_ON:.0f}\bar\mu < \lambda < {R_CONV:.0f}\bar\mu$: crossing, "
        r"$p_c$ shifted down",
        rf"$\lambda > {R_CONV:.0f}\bar\mu$: $p_c$ of $\Delta$",
        r"16-84 % band of the extrapolated $\bar\mu(N)$",
        r"measured pair N/N+2 (at N+1): $p^* = p^*(\lambda=\infty)$",
        "measured: crossing, shifted",
        "measured: no crossing",
    ]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Where the learnability transition of Haar circuits is visible "
        r"(Z measurements, no final readout, T = 4N): $\lambda = 1/(K\sigma^2)$ "
        r"against $\bar\mu(N, p = 0.17)$",
        fontsize=12.5,
    )
    fig.savefig(out / "heatmap_lambda_mu_K_N.png", dpi=200, bbox_inches="tight")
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
    ap.add_argument(
        "--moments-runs",
        type=Path,
        default=None,
        help="run.py outputs whose moments replace mu_bar (e.g. N = 10, 12)",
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
        pg = np.array(d["p"])
        mu_bar[int(n_str)] = (
            float(np.interp(float(P_MAP), pg, d["mean"])),
            float(np.interp(float(P_MAP), pg, d["err"])),
        )
    n_circuits: dict[str, int] = {}
    if args.moments_runs is not None:
        for path in sorted(args.moments_runs.glob("haar_N*.json")):
            n = int(path.stem.split("N")[1])
            m, e, c = mu_bar_from_runs(path)
            mu_bar[n] = (m, e)
            n_circuits[str(n)] = c
    mu_bar = dict(sorted(mu_bar.items()))
    old = args.out / "summary.json"
    if args.reuse and old.exists():
        prev = json.loads(old.read_text())
        fss, inf = prev["fss"], prev["lambda_inf"]
    else:
        fss = {prior: fss_vs_shots(spec, prior) for prior in PRIORS}
        inf = lambda_inf(spec)
    cal = calibrate(fss, inf, spec)
    figure_fss(fss, inf, args.out)
    mp = figure_map(mu_bar, fss, inf, cal, args.out)
    mp["mu_bar_circuits_from_moments"] = n_circuits
    mp["heatmap"] = figure_heatmap(mu_bar, fss, inf, args.out)
    mp["mu_bar_weighted_fit"] = figure_mu_bar(ls, mu_bar, args.out)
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
