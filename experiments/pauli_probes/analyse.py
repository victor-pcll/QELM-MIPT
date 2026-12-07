"""Figures of issue #435: isotropic tomography with single-Pauli probes.

Inputs ``rho = (I + s P_a) / 2^N`` (uniform non-identity Pauli string ``a``,
uniform sign ``s``) instead of Haar-random pure states (#418). Same flat
Gaussian targets and ridge ``(J_S + lambda)^-1 phi / K``, now with the matched
``lambda = (4^N - 1) / K`` (``sigma^2 = 1 / (4^N - 1)``). Observable:
``Y = R^2 / R^2_pure``, ``R^2_pure = K sigma^2 (2^N - 1) / (4^N - 1)``.

- Monte Carlo (``run.py``): real probe states, ``K`` exact Born shots, test
  ``R^2`` averaged over flat targets.
- Theory (:func:`QELM.evaluation.synthetic_tasks.task_r2`): exact formula on
  the spectra of ``experiments/born_budget`` (``N = 4, 6, 8``, Richardson
  ``2 f(S) - f(S/2)``) and, for ``N = 10``, its expansion
  ``R^2 = [Tr J / lambda - (1 - 1/K) Tr J^2 / lambda^2] / D`` on the unbiased
  moments of ``experiments/transition_map`` (``lambda / mu_max > 10^3`` there).

Figure 1 (``probe_learnability.png``): ``Y`` against ``p`` at fixed ``K``.
Figure 2 (``fss_vs_shots.png``): ``p_c``, ``nu``, ``Q_min`` against ``K``,
probes and Haar inputs, and the raw ``R^2`` at ``p = 0.16``.
Figure 3 (``methodology_probes_K1.png``): crossing, collapse and quality map of
the exact formula at ``K = 1``, ``N = 4-10``.

    uv run python experiments/pauli_probes/analyse.py \
        --born-runs /path/to/born-budget-407/runs \
        --moments /path/to/transition-map-416/moments
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from QELM.evaluation.finite_size_scaling import Curve  # noqa: E402
from QELM.evaluation.synthetic_tasks import pure_r2, task_r2  # noqa: E402

HERE = Path(__file__).resolve().parent
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
DARK = "#08306b"
ORANGE = "#d94801"
NU = r"$\nu$"
SHOTS_TH = 2 ** np.arange(0, 17)  # 1 .. 65536
SHOTS_MC = (1, 4, 16, 64, 256)
PANEL_K = (1, 16, 256)
P_DELTA = (0.1685, 0.0022)  # p_c of Delta, T = 4N, N = 4-12 (#378, #407)
NU_DELTA = (1.59, 0.09)
P_INF = (0.160, 0.005)  # lambda = inf collapse of N = 4, 6, 8 (#407)
LIT = ("Delta, same circuit, N = 4-12 (#378)", P_DELTA[0], P_DELTA[1],
       NU_DELTA[0], NU_DELTA[1])  # fmt: skip
ENSEMBLES = ("probe", "haar")


def sigma2(n: int, ens: str) -> float:
    """Per-coefficient variance: ``1/(4^N - 1)`` (probes), ``1/(2^N + 1)`` (Haar)."""
    return 1.0 / (4.0**n - 1) if ens == "probe" else 1.0 / (2.0**n + 1)


def lam_of(n: int, k: float, ens: str) -> float:
    """Matched ``lambda = 1 / (K sigma^2)``."""
    return 1.0 / (k * sigma2(n, ens))


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def synthetic_module() -> Any:
    """``synthetic_tasks/analyse.py``: windowing, crossings and HH collapse."""
    name = "synthetic_tasks_analyse"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE.parent / "synthetic_tasks" / "analyse.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def r2_moments(
    tr_j: float, tr_j2: float, lam: np.ndarray, k: np.ndarray, dim: int
) -> np.ndarray:
    """Second-order expansion of the matched ``R^2`` in ``mu / lambda``."""
    return np.asarray((tr_j / lam - (1 - 1 / k) * tr_j2 / lam**2) / dim)


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------


def _load(path: Path) -> dict[str, Any]:
    if path.exists():
        return dict(json.loads(path.read_text()))
    with gzip.open(path.with_suffix(".json.gz"), "rt") as fh:
        return dict(json.load(fh))


def theory_cache(born_runs: Path, moments: Path, cache: Path) -> dict[str, Any]:
    """Per-``p`` mean and error of ``Y`` for both ensembles, ``K`` in ``SHOTS_TH``."""
    path = cache / "theory.json"
    shots = SHOTS_TH.astype(float)
    if path.exists():
        data = json.loads(path.read_text())
        if data["shots"] == shots.tolist():
            return dict(data)
    out: dict[str, Any] = {"shots": shots.tolist(), "N": {}, "check": {}}
    for n in (4, 6, 8):
        run = _load(born_runs / f"haar_N{n}.json")
        dim = 4**n - 1
        ps = sorted(run["runs"], key=float)
        per: dict[str, Any] = {"p": [float(x) for x in ps], "source": "spectra"}
        for ens in ENSEMBLES:
            s2 = sigma2(n, ens)
            lam = 1.0 / (shots * s2)
            norm = pure_r2(n, shots, s2)
            mean, err = [], []
            for key in ps:
                v = []
                for r in run["runs"][key]:
                    full = task_r2(np.array(r["mu"]), lam, shots, s2, dim)
                    half = task_r2(np.array(r["mu_half"]), lam, shots, s2, dim)
                    v.append((2 * full - half) / norm)
                arr = np.array(v)
                mean.append(arr.mean(axis=0).tolist())
                err.append((arr.std(axis=0, ddof=1) / np.sqrt(len(arr))).tolist())
            per[ens] = {"mean": mean, "err": err}
        # Accuracy of the moment expansion used for N = 10 (probes, K <= 2^N).
        rel = []
        for key in ps:
            for r in run["runs"][key][:16]:
                mu = np.array(r["mu"])
                kk = shots[shots <= 2**n]
                lam = 1.0 / (kk * sigma2(n, "probe"))
                ex = task_r2(mu, lam, kk, sigma2(n, "probe"), dim)
                ap = r2_moments(mu.sum(), (mu**2).sum(), lam, kk, dim)
                rel.append(float(np.max(np.abs(ap / ex - 1))))
        out["check"][str(n)] = {"max_rel_err_moment_expansion_K_le_2^N": max(rel)}
        out["N"][str(n)] = per
        del run
        print(f"theory N={n} done", flush=True)
    mom = json.loads((moments / "haar_N10.json").read_text())
    n, dim = 10, 4**10 - 1
    ps = sorted(mom["runs"], key=float)
    per = {"p": [float(x) for x in ps], "source": "moments"}
    for ens in ENSEMBLES:
        s2 = sigma2(n, ens)
        lam = 1.0 / (shots * s2)
        norm = pure_r2(n, shots, s2)
        mean, err = [], []
        for key in ps:
            arr = np.array(
                [
                    r2_moments(r["tr_j"], r["tr_j2"], lam, shots, dim) / norm
                    for r in mom["runs"][key]
                ]
            )
            mean.append(arr.mean(axis=0).tolist())
            err.append((arr.std(axis=0, ddof=1) / np.sqrt(len(arr))).tolist())
        per[ens] = {"mean": mean, "err": err}
    out["N"]["10"] = per
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def theory_curve(th: dict[str, Any], n: int, ens: str, k: float) -> Curve:
    """``Y`` of the theory at shot count ``k`` (on the grid)."""
    ki = int(np.argmin(np.abs(np.array(th["shots"]) - k)))
    per = th["N"][str(n)]
    return (
        np.array(per["p"]),
        np.array(per[ens]["mean"])[:, ki],
        np.array(per[ens]["err"])[:, ki],
    )


def theory_valid(n: int, ens: str, k: float) -> bool:
    """``N = 10`` uses the expansion: only where ``lambda >= 1000 mu_max``."""
    return n < 10 or lam_of(n, k, ens) >= 1.2e4  # mu_max ~ 12 at N = 10


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def load_mc(runs: Path) -> dict[int, dict[str, Any]]:
    """``{N: run}`` of the ``run.py`` outputs."""
    out = {}
    for path in sorted(runs.glob("pauli_N*.json")):
        run = json.loads(path.read_text())
        out[int(run["n"])] = run
    return dict(sorted(out.items()))


def mc_curve(run: dict[str, Any], k: int) -> Curve:
    """``Y`` of the Monte Carlo at the matched ``lambda`` (mean, s.e. over circuits)."""
    n = int(run["n"])
    ki = list(run["shots"]).index(k)
    lams = np.array(run["lambdas"])
    lam = lam_of(n, k, "probe")
    li = int(np.argmin(np.abs(np.log(lams / lam))))
    assert abs(lams[li] / lam - 1) < 1e-6
    norm = float(pure_r2(n, k, sigma2(n, "probe")))
    ps = sorted(run["runs"], key=float)
    mean, err = [], []
    for key in ps:
        v = np.array([r["s_mean"][ki][li] for r in run["runs"][key]]) / norm
        mean.append(v.mean())
        err.append(v.std(ddof=1) / np.sqrt(len(v)))
    return np.array([float(x) for x in ps]), np.array(mean), np.array(err)


def mc_plugin_curve(run: dict[str, Any], k: int) -> Curve:
    """Exact ``Y`` of the same circuits with ``J = J_S``."""
    n = int(run["n"])
    s2 = sigma2(n, "probe")
    lam = lam_of(n, k, "probe")
    norm = float(pure_r2(n, k, s2))
    ps = sorted(run["runs"], key=float)
    mean, err = [], []
    for key in ps:
        v = np.array([float(task_r2(np.array(r["mu"]), lam, k, s2, 4**n - 1))
                      for r in run["runs"][key]]) / norm  # fmt: skip
        mean.append(v.mean())
        err.append(v.std(ddof=1) / np.sqrt(len(v)))
    return np.array([float(x) for x in ps]), np.array(mean), np.array(err)


def mc_noise(run: dict[str, Any], k: int) -> float:
    """Median over circuits of (s.d. over probes of ``s``) / ``R^2_exact``."""
    n = int(run["n"])
    ki = list(run["shots"]).index(k)
    lams = np.array(run["lambdas"])
    lam = lam_of(n, k, "probe")
    li = int(np.argmin(np.abs(np.log(lams / lam))))
    s2 = sigma2(n, "probe")
    ratios = []
    for rows in run["runs"].values():
        for r in rows:
            sd = np.sqrt(max(r["s_sq"][ki][li] - r["s_mean"][ki][li] ** 2, 0.0))
            ex = float(task_r2(np.array(r["mu"]), lam, k, s2, 4**n - 1))
            if ex > 0:
                ratios.append(sd / ex)
    return float(np.median(ratios))


def agreement(mc: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Monte Carlo against the exact formula on the same circuits (``J = J_S``)."""
    out: dict[str, Any] = {}
    for n, run in mc.items():
        pulls = []
        for k in run["shots"]:
            _, y, e = mc_curve(run, k)
            _, t, te = mc_plugin_curve(run, k)
            pulls.append(((y - t) / np.sqrt(e**2 + te**2)).tolist())
        arr = np.array(pulls)
        out[str(n)] = {
            "pull_mean": float(arr.mean()),
            "pull_rms": float(np.sqrt(np.mean(arr**2))),
            "points": int(arr.size),
            "noise_per_probe": {str(k): mc_noise(run, k) for k in run["shots"]},
        }
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def figure_curves(
    mc: dict[int, dict[str, Any]], th: dict[str, Any], out: Path
) -> dict[str, Any]:
    """Figure 1: ``Y`` against ``p`` at fixed ``K`` (probes), and Haar for reference."""
    sizes = sorted(th["N"], key=int)
    cols = dict(zip(sizes, blues(len(sizes)), strict=True))
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.4))
    summary: dict[str, Any] = {}
    for ax, k in zip(axes[:3], PANEL_K, strict=True):
        for s in sizes:
            n = int(s)
            if not theory_valid(n, "probe", k):
                continue
            tp, ty, te = theory_curve(th, n, "probe", k)
            ax.plot(tp, ty, "-", color=cols[s], lw=0.9)
            ax.fill_between(tp, ty - te, ty + te, color=cols[s], alpha=0.2, lw=0)
            if n in mc and k in mc[n]["shots"]:
                p, y, e = mc_curve(mc[n], k)
                ax.errorbar(p, y, yerr=e, fmt="o", color=cols[s], **STYLE)
                summary[f"probe_K{k}_N{n}"] = {"p": p.tolist(), "Y": y.tolist(),
                                               "err": e.tolist()}  # fmt: skip
        lams = ", ".join(
            f"{lam_of(int(s), k, 'probe'):.3g}"
            for s in sizes
            if theory_valid(int(s), "probe", k)
        )
        ax.set_title(f"probes $(I \\pm P_a)/2^N$, K = {k}\n"
                     rf"$\lambda = (4^N - 1)/K$ = {lams}", fontsize=10)  # fmt: skip
        ax.set_xlabel("$p$")
    axes[0].set_ylabel(r"$Y = R^2 / R^2_{pure}$ (flat Gaussian targets)")
    ax = axes[3]
    for s in sizes:
        if theory_valid(int(s), "haar", 1):
            tp, ty, _ = theory_curve(th, int(s), "haar", 1)
            ax.plot(tp, ty, "-", color=cols[s], lw=1.0)
        tp, ty, _ = theory_curve(th, int(s), "probe", 1)
        ax.plot(tp, ty, "--", color=cols[s], lw=1.0)
    ax.set_title("K = 1: Haar inputs (solid, $\\lambda = 2^N+1$)\n"
                 "and probes (dashed, $\\lambda = 4^N - 1$), formula",
                 fontsize=10)  # fmt: skip
    ax.set_xlabel("$p$")
    for a in axes:
        a.axvspan(P_DELTA[0] - P_DELTA[1], P_DELTA[0] + P_DELTA[1], color="0.6",
                  alpha=0.35, lw=0)  # fmt: skip
        a.tick_params(labelsize=9)
        a.set_xlim(0.04, 0.32)
    handles: list[Any] = [
        Line2D([], [], color=cols[s], marker="o", ms=3.2, lw=0.9) for s in sizes
    ]
    labels = [f"N = {s}" for s in sizes]
    handles += [
        Line2D([], [], color="k", marker="o", ms=3.2, ls="none"),
        Line2D([], [], color="k", lw=0.9),
        Patch(color="0.6", alpha=0.35),
    ]
    labels += [
        "Monte Carlo: probe states,\nK exact Born shots, ridge",
        "exact formula, #407 spectra\n(N = 10: moments, #416)",
        rf"$p_c$ of $\Delta$ = {P_DELTA[0]} ± {P_DELTA[1]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle("Isotropic tomography with single-Pauli probes "
                 r"$(I \pm P_a)/2^N$: Haar brickwork, Z measurements, T = 4N, "
                 "no final readout", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "probe_learnability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary


def figure_fss(rows: dict[str, Any], raw: dict[str, Any], out: Path) -> None:
    """Figure 2: ``p_c``, ``nu``, ``Q_min`` and raw ``R^2`` against ``K``."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.3))
    a, b, c, d = axes
    styles = {
        "probe": (DARK, "o", "probes, formula N = 4-10"),
        "probe_mc": ("#6baed6", "s", "probes, Monte Carlo N = 4-8"),
        "haar": (ORANGE, "D", "Haar inputs, formula N = 4-10"),
    }
    for src, (col, mk, lab) in styles.items():
        r = rows[src]
        if not r:
            continue
        ks = np.array([float(k) for k in r])
        pc = np.array([x["p_c"] for x in r.values()])
        dpc = np.array([x.get("p_c_err", np.nan) for x in r.values()])
        nu = np.array([x["nu"] for x in r.values()])
        dnu = np.array([x.get("nu_err", np.nan) for x in r.values()])
        bad = ~np.array([bool(x["valid"]) for x in r.values()], dtype=bool)
        for arr in (pc, dpc, nu, dnu):
            arr[bad] = np.nan
        a.errorbar(ks, pc, yerr=dpc, fmt=mk + "-", color=col, label=lab, **STYLE)
        b.errorbar(ks, nu, yerr=dnu, fmt=mk + "-", color=col, label=lab, **STYLE)
        c.plot(ks, [x["Q_min"] for x in r.values()], mk + "-", color=col, ms=3.2,
               lw=0.9, label=lab)  # fmt: skip
    for ax, ref in ((a, P_DELTA), (b, NU_DELTA)):
        ax.axhspan(ref[0] - ref[1], ref[0] + ref[1], color="0.6", alpha=0.35, lw=0)
    a.axhline(P_INF[0], color="0.35", ls="--", lw=0.8)
    a.set_ylabel("$p_c$ (collapse, only where every pair crosses)")
    a.set_title(r"(a) $p_c$ against K; band: $\Delta$, dashed: $\lambda=\infty$",
                fontsize=10)  # fmt: skip
    b.set_ylabel(NU)
    b.set_title(rf"(b) {NU} of the collapse", fontsize=10)
    c.set_yscale("log")
    c.set_ylabel("$Q_{min}$")
    c.set_title("(c) quality of the collapse", fontsize=10)
    cols = blues(len(raw["probe"]))
    for col, (n, v) in zip(cols, raw["probe"].items(), strict=True):
        ks = np.array(raw["shots"], float)
        for ens, ls in (("probe", "--"), ("haar", "-")):
            ok = np.array([theory_valid(int(n), ens, k) for k in ks])
            y = np.where(ok, np.array(raw[ens][n]), np.nan)
            lab = f"N = {n}" if ens == "haar" else "_nolegend_"
            d.plot(ks, y, ls, color=col, lw=1.0, label=lab)
    d.set_yscale("log")
    d.set_ylabel(r"raw $R^2$ at $p = 0.16$ (formula)")
    d.set_title(
        "(d) raw $R^2$: Haar (solid), probes (dashed)\n"
        "(N = 10 only where the moment expansion holds)",
        fontsize=10,
    )
    d.legend(fontsize=7.5, frameon=False)
    a.legend(fontsize=7.5, frameon=False)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("shots per input K")
        ax.tick_params(labelsize=9)
    fig.suptitle("Finite-size scaling of the flat-task learnability against the "
                 "shot budget: single-Pauli probes vs Haar inputs, matched "
                 r"$\lambda = 1/(K\sigma^2)$, $0.10 \leq p \leq 0.24$",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "fss_vs_shots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_method(curves: dict[int, Curve], row: dict[str, Any], out: Path) -> str:
    """Figure 3: crossing, collapse and quality map (style of #418)."""
    syn = synthetic_module()
    pc, dpc, nu, dnu, qmin = (
        row[x] for x in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")
    )
    sizes = sorted(curves)
    cols = blues(len(sizes))
    ratios = {"width_ratios": [1, 1, 1.12]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw=ratios)
    ylab = r"$Y = R^2 / R^2_{pure}$"
    ins = a.inset_axes([0.57, 0.07, 0.4, 0.4])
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
        pad = 0.1 * max(np.ptp(ys), 1e-3)
        ins.set_ylim(ys.min() - pad, ys.max() + pad)
    ins.set_xlim(lo, hi)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.set_yscale("log")
    a.set_xlabel("$p$")
    a.set_ylabel(ylab)
    a.set_title(r"(a) $Y$ vs $p$: the sizes cross at $p_c$", fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_yscale("log")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylab)
    b.set_title(
        rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})", fontsize=10.5
    )
    pcs, nus, q = syn.q_map(curves, row)
    vmax = float(np.percentile(q[np.isfinite(q)], 98))
    im = c.pcolormesh(pcs, nus, q, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=vmax), rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[1.3 * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    c.errorbar(LIT[1], LIT[3], xerr=LIT[2], yerr=LIT[4], fmt="^", ms=5, color="k",
               mfc="white", capsize=3, lw=1.0, zorder=4)  # fmt: skip
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    handles: list[Any] = [Line2D([], [], color=x, marker="o", ms=3.2, lw=0.9)
                          for x in cols]  # fmt: skip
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
        "$Q$ = 1.3 $Q_{min}$\n(defines the error bars)",
        f"{LIT[0]}\n$p_c$ = {LIT[1]} ± {LIT[2]}\n{NU} = {LIT[3]:.2f} ± {LIT[4]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle("Flat-task learnability with single-Pauli probes, exact formula, "
                 r"K = 1, $\lambda = 4^N - 1$: Haar brickwork, Z measurements, "
                 "T = 4N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    name = "methodology_probes_K1.png"
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--born-runs", type=Path, required=True)
    ap.add_argument("--moments", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    ap.add_argument("--cache", type=Path, default=Path("outputs/pauli_probes/cache"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    syn = synthetic_module()
    mc = load_mc(a.runs)
    th = theory_cache(a.born_runs, a.moments, a.cache)
    summary: dict[str, Any] = {"check": th["check"]}
    summary["curves"] = figure_curves(mc, th, a.out)
    rows: dict[str, Any] = {"probe": {}, "haar": {}, "probe_mc": {}, "probe_N4-8": {}}
    for k in SHOTS_TH.tolist():
        row = syn.fss_row({n: theory_curve(th, n, "probe", k) for n in (4, 6, 8)})
        rows["probe_N4-8"][str(k)] = {**row, "sizes": [4, 6, 8]}
        for ens in ENSEMBLES:
            sizes = [int(s) for s in th["N"] if theory_valid(int(s), ens, k)]
            if len(sizes) < 3:
                continue
            row = syn.fss_row({n: theory_curve(th, n, ens, k) for n in sizes})
            row["sizes"] = sizes
            rows[ens][str(k)] = row
        if mc and all(k in run["shots"] for run in mc.values()):
            row = syn.fss_row({n: mc_curve(run, k) for n, run in mc.items()})
            row["sizes"] = sorted(mc)
            rows["probe_mc"][str(k)] = row
    for src in rows:
        for k, row in rows[src].items():
            print(src, k, {x: row.get(x) for x in ("p_c", "nu", "Q_min", "valid")})
    summary["fss"] = rows
    raw: dict[str, Any] = {"shots": SHOTS_TH.tolist(), "probe": {}, "haar": {}}
    for s in th["N"]:
        per = th["N"][s]
        pi = int(np.argmin(np.abs(np.array(per["p"]) - 0.16)))
        for ens in ENSEMBLES:
            y = np.array(per[ens]["mean"])[pi]
            raw[ens][s] = (y * pure_r2(int(s), SHOTS_TH, sigma2(int(s), ens))).tolist()
    summary["raw_r2_p016"] = raw
    figure_fss(rows, raw, a.out)
    k1 = "1"
    sizes = rows["probe"][k1]["sizes"]
    curves = {n: syn.window(theory_curve(th, n, "probe", 1)) for n in sizes}
    name = figure_method(curves, rows["probe"][k1], a.out)
    summary["methodology"] = {"file": name, "K": 1, **rows["probe"][k1]}
    if mc:
        summary["agreement"] = agreement(mc)
        summary["circuits"] = {str(n): {p: len(v) for p, v in run["runs"].items()}
                               for n, run in mc.items()}  # fmt: skip
        print(json.dumps(summary["agreement"]))
    (a.out / "summary.json").write_text(
        json.dumps(summary, indent=1, default=float) + "\n"
    )


if __name__ == "__main__":
    main()
