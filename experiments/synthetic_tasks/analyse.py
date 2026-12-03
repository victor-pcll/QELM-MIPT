"""Figures of issue #418: the transition as a learnability transition of flat tasks.

Observable: the normalised learnability ``Y = R^2 / R^2_pure`` of flat
Gaussian Pauli targets decoded by the ridge ``(J_S + lambda)^-1 phi / K`` with
``lambda`` fixed by the prior (``1/K`` flat, ``(2^N + 1)/K`` i.i.d. Haar);
``R^2_pure = K sigma^2 (2^N - 1) / (4^N - 1)``.

- Monte Carlo (``run.py``): real Haar input states, ``K`` Born shots, test
  ``R^2`` averaged over flat targets; i.i.d. prior (and the flat ``lambda``
  applied to the same real states, a mismatched decoder).
- Theory (:func:`QELM.evaluation.synthetic_tasks.task_r2`): exact
  second-moment ``R^2`` from the spectra of ``experiments/born_budget``
  (``N = 4, 6, 8``, Richardson ``2 f(S) - f(S/2)``), for both priors.

Figure 1 (``task_learnability.png``): ``Y`` against ``p`` at fixed ``K``.
Figure 2 (``fss_vs_shots.png``): crossings and Houdayer-Hartmann collapse of
``N = 4, 6, 8`` against ``K``.
Figure 3 (``methodology_iid_K1.png``): crossing, collapse and quality map of
the Monte Carlo at ``K = 1`` (style of ``collapse_error_budget``).

    uv run python experiments/synthetic_tasks/analyse.py \
        --born-runs /path/to/born-budget-407/runs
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

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    crossing_errors,
    crossings,
    hh_quality,
)
from QELM.evaluation.synthetic_tasks import pure_r2, task_r2  # noqa: E402

HERE = Path(__file__).resolve().parent
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
DARK = "#08306b"
NU = r"$\nu$"
P_WINDOW = (0.10, 0.24)
SHOTS = (1, 2, 4, 8, 16, 32, 64)
PANEL_K = (1, 8, 64)
P_DELTA = (0.1685, 0.0022)  # p_c of Delta, T = 4N, N = 4-12 (#378, #407)
NU_DELTA = (1.59, 0.09)
P_INF = (0.160, 0.005)  # lambda = inf collapse of N = 4, 6, 8 (#407)
LIT = ("Delta, same circuit, N = 4-12 (#378)", P_DELTA[0], P_DELTA[1],
       NU_DELTA[0], NU_DELTA[1])  # fmt: skip
PRIORS = ("iid", "flat")


def sigma2(n: int, prior: str) -> float:
    """Prior variance per Pauli coefficient."""
    return 1.0 / (2.0**n + 1) if prior == "iid" else 1.0


def lam_of(n: int, k: float, prior: str) -> float:
    """``lambda = 1 / (K sigma^2)``."""
    return 1.0 / (k * sigma2(n, prior))


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def pc_nu_module() -> Any:
    """``pc_nu_no_readout/figures.py`` (HH fit and 1.3 Q_min region)."""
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


def hh(curves: dict[int, Curve]) -> dict[str, float]:
    """Houdayer-Hartmann optimum and 1.3 ``Q_min`` half-widths."""
    mod = pc_nu_module()
    best = mod.fit(curves, False)
    wp, wn = mod.region(curves, False, best)
    return {"p_c": best[0], "nu": best[1], "Q_min": best[2],
            "p_c_err": wp, "nu_err": wn}  # fmt: skip


def window(c: Curve) -> Curve:
    """Points with ``P_WINDOW[0] <= p <= P_WINDOW[1]``."""
    m = (c[0] >= P_WINDOW[0] - 1e-9) & (c[0] <= P_WINDOW[1] + 1e-9)
    return (c[0][m], c[1][m], c[2][m])


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def load_mc(runs: Path) -> dict[int, dict[str, Any]]:
    """``{N: run}`` of the ``run.py`` outputs."""
    out = {}
    for path in sorted(runs.glob("haar_N*.json")):
        run = json.loads(path.read_text())
        out[int(run["n"])] = run
    return dict(sorted(out.items()))


def mc_curve(run: dict[str, Any], k: int, lam: float) -> Curve:
    """``Y`` of the Monte Carlo against ``p`` (mean and error over circuits).

    The real inputs are Haar states, so ``R^2 = E[s] / (2^N - 1)`` and it is
    normalised by ``R^2_pure`` of the i.i.d. prior for both decoders.
    """
    n = int(run["n"])
    ki = list(run["shots"]).index(k)
    lams = np.array(run["lambdas"])
    li = int(np.argmin(np.abs(np.log(lams / lam))))
    if abs(lams[li] / lam - 1) > 1e-6:
        raise ValueError(f"lambda {lam} not on the grid of N = {n}.")
    norm = (2**n - 1) * float(pure_r2(n, k, sigma2(n, "iid")))
    ps = sorted(run["runs"], key=float)
    mean, err = [], []
    for key in ps:
        v = np.array([r["s_mean"][ki][li] for r in run["runs"][key]]) / norm
        mean.append(v.mean())
        err.append(v.std(ddof=1) / np.sqrt(len(v)))
    return np.array([float(x) for x in ps]), np.array(mean), np.array(err)


def mc_plugin_curve(run: dict[str, Any], k: int) -> Curve:
    """Exact ``Y`` of the same circuits with ``J = J_S`` (i.i.d. prior)."""
    n = int(run["n"])
    s2 = sigma2(n, "iid")
    lam = lam_of(n, k, "iid")
    norm = float(pure_r2(n, k, s2))
    ps = sorted(run["runs"], key=float)
    mean, err = [], []
    for key in ps:
        v = np.array([float(task_r2(np.array(r["mu"]), lam, k, s2, 4**n - 1))
                      for r in run["runs"][key]]) / norm  # fmt: skip
        mean.append(v.mean())
        err.append(v.std(ddof=1) / np.sqrt(len(v)))
    return np.array([float(x) for x in ps]), np.array(mean), np.array(err)


# ---------------------------------------------------------------------------
# Theory from the #407 spectra
# ---------------------------------------------------------------------------


def theory_cache(born_runs: Path, cache: Path, shots: np.ndarray) -> dict[str, Any]:
    """Per-``p`` mean and error of ``Y`` (Richardson) for both priors."""
    path = cache / "theory.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data["shots"] == shots.tolist():
            return data
    out: dict[str, Any] = {"shots": shots.tolist(), "N": {}}
    for n in (4, 6, 8):
        f = born_runs / f"haar_N{n}.json"
        if f.exists():
            run = json.loads(f.read_text())
        else:
            with gzip.open(born_runs / f"haar_N{n}.json.gz", "rt") as fh:
                run = json.load(fh)
        ps = sorted(run["runs"], key=float)
        per: dict[str, Any] = {"p": [float(x) for x in ps]}
        for prior in PRIORS:
            s2 = sigma2(n, prior)
            lam = 1.0 / (shots * s2)
            norm = pure_r2(n, shots, s2)
            mean, err = [], []
            for key in ps:
                v = []
                for r in run["runs"][key]:
                    full = task_r2(np.array(r["mu"]), lam, shots, s2, 4**n - 1)
                    half = task_r2(np.array(r["mu_half"]), lam, shots, s2, 4**n - 1)
                    v.append((2 * full - half) / norm)
                arr = np.array(v)
                mean.append(arr.mean(axis=0).tolist())
                err.append((arr.std(axis=0, ddof=1) / np.sqrt(len(arr))).tolist())
            per[prior] = {"mean": mean, "err": err}
        out["N"][str(n)] = per
        del run
        print(f"theory N={n} done", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def theory_curve(th: dict[str, Any], n: int, prior: str, k: float) -> Curve:
    """``Y`` of the theory at shot count ``k`` (must be on the grid)."""
    ki = int(np.argmin(np.abs(np.array(th["shots"]) - k)))
    per = th["N"][str(n)]
    return (
        np.array(per["p"]),
        np.array(per[prior]["mean"])[:, ki],
        np.array(per[prior]["err"])[:, ki],
    )


# ---------------------------------------------------------------------------
# Finite-size scaling against K
# ---------------------------------------------------------------------------


def fss_row(curves: dict[int, Curve]) -> dict[str, Any]:
    """Crossings of neighbouring sizes and the HH collapse in the window."""
    w = {n: window(c) for n, c in curves.items()}
    cr = crossings(w)
    ce = crossing_errors(w, n_boot=200, rng=np.random.default_rng(0))
    row: dict[str, Any] = {
        "crossings": {f"{a}/{b}": cr[(a, b)] for a, b in cr},
        "crossing_err": {f"{a}/{b}": ce.get((a, b)) for a, b in cr},
    }
    try:
        row.update(hh(w))
    except (ValueError, RuntimeError):
        row.update(p_c=float("nan"), nu=float("nan"), Q_min=float("nan"))
    sizes = sorted(w)
    # A collapse is meaningful only if every pair of neighbouring sizes crosses.
    row["valid"] = all(cr.get((a, b)) is not None for a, b in zip(sizes, sizes[1:]))
    return row


def figure_curves(
    mc: dict[int, dict[str, Any]], th: dict[str, Any], out: Path
) -> dict[str, Any]:
    """Figure 1: ``Y`` against ``p`` at fixed ``K``."""
    sizes = sorted(mc)
    cols = blues(len(sizes))
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.4))
    summary: dict[str, Any] = {}
    for ax, k in zip(axes[:3], PANEL_K, strict=True):
        for col, n in zip(cols, sizes, strict=True):
            p, y, e = mc_curve(mc[n], k, lam_of(n, k, "iid"))
            ax.errorbar(p, y, yerr=e, fmt="o", color=col, **STYLE)
            tp, ty, te = theory_curve(th, n, "iid", k)
            ax.plot(tp, ty, "-", color=col, lw=0.9)
            ax.fill_between(tp, ty - te, ty + te, color=col, alpha=0.2, lw=0)
            summary[f"iid_K{k}_N{n}"] = {"p": p.tolist(), "Y": y.tolist(),
                                         "err": e.tolist()}  # fmt: skip
        lams = ", ".join(f"{lam_of(n, k, 'iid'):.3g}" for n in sizes)
        ax.set_title(f"i.i.d. Haar inputs, K = {k}\n"
                     rf"$\lambda = (2^N + 1)/K$ = {lams}", fontsize=10)  # fmt: skip
        ax.axvspan(P_DELTA[0] - P_DELTA[1], P_DELTA[0] + P_DELTA[1], color="0.6",
                   alpha=0.35, lw=0)  # fmt: skip
        ax.set_xlabel("$p$")
    axes[0].set_ylabel(r"$Y = R^2 / R^2_{pure}$ (flat Gaussian targets)")
    ax = axes[3]
    for col, n in zip(cols, sizes, strict=True):
        for k, ls in ((1, "-"), (64, ":")):
            tp, ty, te = theory_curve(th, n, "flat", k)
            ax.plot(tp, ty, ls, color=col, lw=1.0)
    ax.set_title("flat prior (formal, exact formula)\n"
                 r"$\lambda = 1/K$: K = 1 (solid), 64 (dotted)",
                 fontsize=10)  # fmt: skip
    ax.set_xlabel("$p$")
    ax.set_yscale("log")
    for a in axes:
        a.tick_params(labelsize=9)
        a.set_xlim(0.04, 0.32)
    handles: list[Any] = [Line2D([], [], color=c, marker="o", ms=3.2, lw=0.9)
                          for c in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Line2D([], [], color="k", marker="o", ms=3.2, ls="none"),
        Line2D([], [], color="k", lw=0.9),
        Patch(color="0.6", alpha=0.35),
    ]
    labels += [
        "Monte Carlo: Haar states,\nK Born shots, ridge decoder",
        "exact formula on the\n#407 spectra (±1 s.e.)",
        rf"$p_c$ of $\Delta$ = {P_DELTA[0]} ± {P_DELTA[1]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle("Learnability of flat synthetic tasks with a fixed-λ ridge: Haar "
                 "brickwork, Z measurements, T = 4N, no final readout",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "task_learnability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary


def figure_fss(rows: dict[str, Any], out: Path) -> None:
    """Figure 2: crossings and collapse of ``N = 4, 6, 8`` against ``K``."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 4.3))
    for src, col, mk, lab in (("mc", DARK, "o", "Monte Carlo (i.i.d.)"),
                              ("theory", "#6baed6", "s",
                               "exact formula (i.i.d.)"),
                              ("theory_flat", "#d94801", "D",
                               "exact formula (flat, formal)")):  # fmt: skip
        ks = np.array(SHOTS, float)
        r = [rows[src][str(k)] for k in SHOTS]
        shift = {"mc": 1.0, "theory": 1.06, "theory_flat": 0.94}[src]
        pc = np.array([x["p_c"] for x in r])
        dpc = np.array([x.get("p_c_err", np.nan) for x in r])
        nu = np.array([x["nu"] for x in r])
        dnu = np.array([x.get("nu_err", np.nan) for x in r])
        bad = ~np.array([x["valid"] for x in r])
        for arr in (pc, dpc, nu, dnu):
            arr[bad] = np.nan  # no crossing: the collapse is not a transition
        a.errorbar(
            ks * shift, pc, yerr=dpc, fmt=mk + "-", color=col, label=lab, **STYLE
        )
        b.errorbar(
            ks * shift, nu, yerr=dnu, fmt=mk + "-", color=col, label=lab, **STYLE
        )
        c.plot(ks * shift, [x["Q_min"] for x in r], mk + "-", color=col, ms=3.2,
               lw=0.9, label=lab)  # fmt: skip
        for pair, m2 in (("4/6", "v"), ("6/8", "^")):
            v = np.array([x["crossings"].get(pair) or np.nan for x in r], float)
            a.plot(ks * shift, v, m2, color=col, mfc="white", ms=4,
                   label=f"crossing {pair} ({src})")  # fmt: skip
    for ax, ref in ((a, P_DELTA), (b, NU_DELTA)):
        ax.axhspan(ref[0] - ref[1], ref[0] + ref[1], color="0.6", alpha=0.35, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("shots per input K")
    a.axhline(P_INF[0], color="0.35", ls="--", lw=0.8)
    a.set_ylabel("$p_c$ (collapse) and crossings")
    a.set_title(r"(a) $p_c$ against K; band: $\Delta$, dashed: $\lambda = \infty$, "
                "N = 4-8", fontsize=10)  # fmt: skip
    b.set_ylabel(NU)
    b.set_title(rf"(b) {NU} of the collapse; band: $\Delta$", fontsize=10)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel("shots per input K")
    c.set_ylabel("$Q_{min}$")
    c.set_title("(c) quality of the collapse", fontsize=10)
    a.legend(fontsize=7.5, frameon=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
        ax.set_xticks(SHOTS, [str(k) for k in SHOTS])
        ax.minorticks_off()
    fig.suptitle("Finite-size scaling of the flat-task learnability, "
                 "i.i.d. inputs and flat prior, "
                 r"$\lambda = (2^N+1)/K$ or $1/K$, N = 4, 6, 8, "
                 r"$0.10 \leq p \leq 0.24$",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "fss_vs_shots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def q_map(
    curves: dict[int, Curve], row: dict[str, Any], n: int = 81
) -> tuple[Any, ...]:
    """``Q`` on a grid holding the 1.3 Q_min region and the reference point."""
    pc, nu = row["p_c"], row["nu"]
    hp = max(4 * row["p_c_err"], 1.6 * abs(LIT[1] - pc) + LIT[2], 0.002)
    hn = max(4 * row["nu_err"], 1.6 * abs(LIT[3] - nu) + LIT[4], 0.08)
    pcs = np.linspace(pc - hp, pc + hp, n)
    nus = np.linspace(max(nu - hn, 0.3), nu + hn, n)
    q = np.array([[hh_quality(curves, x, y) for x in pcs] for y in nus])
    return pcs, nus, q


def figure_method(
    curves: dict[int, Curve], row: dict[str, Any], k: int, out: Path
) -> str:
    """Figure 3: crossing, collapse and quality map (collapse_error_budget style)."""
    pc, dpc, nu, dnu, qmin = (
        row[x] for x in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")
    )
    sizes = sorted(curves)
    cols = blues(len(sizes))
    ratios = {"width_ratios": [1, 1, 1.12]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw=ratios)
    ylab = r"$Y = R^2 / R^2_{pure}$"
    ins = a.inset_axes([0.57, 0.07, 0.4, 0.4])  # rising curves: bottom right is empty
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
    pcs, nus, q = q_map(curves, row)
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
    fig.suptitle(f"Flat-task learnability, Monte Carlo with Haar inputs, "
                 f"K = {k} shot(s), "
                 r"$\lambda = (2^N+1)/K$: Haar brickwork, Z measurements, T = 4N",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    name = f"methodology_iid_K{k}.png"
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return name


def agreement(mc: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Monte Carlo against the exact formula on the same circuits (``J = J_S``)."""
    out: dict[str, Any] = {}
    for n, run in mc.items():
        pulls = []
        for k in SHOTS:
            p, y, e = mc_curve(run, k, lam_of(n, k, "iid"))
            _, t, te = mc_plugin_curve(run, k)
            pulls.append(((y - t) / np.sqrt(e**2 + te**2)).tolist())
        arr = np.array(pulls)
        out[str(n)] = {"pull_mean": float(arr.mean()),
                       "pull_rms": float(np.sqrt(np.mean(arr**2))),
                       "points": int(arr.size)}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--born-runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mc = load_mc(a.runs)
    th = theory_cache(a.born_runs, HERE / "cache", np.array(SHOTS, float))
    summary: dict[str, Any] = {"curves": figure_curves(mc, th, a.out)}
    rows: dict[str, Any] = {
        "mc": {},
        "theory": {},
        "theory_flat": {},
        "mc_flat_lambda": {},
    }
    for k in SHOTS:
        rows["mc"][str(k)] = fss_row(
            {n: mc_curve(mc[n], k, lam_of(n, k, "iid")) for n in mc}
        )
        rows["theory"][str(k)] = fss_row({n: theory_curve(th, n, "iid", k) for n in mc})
        rows["theory_flat"][str(k)] = fss_row(
            {n: theory_curve(th, n, "flat", k) for n in mc}
        )
        mis = {n: mc_curve(mc[n], k, lam_of(n, k, "flat")) for n in mc}
        rows["mc_flat_lambda"][str(k)] = {
            str(n): {"Y_min": float(c[1].min()), "Y_max": float(c[1].max())}
            for n, c in mis.items()
        }
        print(k, rows["mc"][str(k)], flush=True)
    summary["fss"] = rows
    figure_fss(rows, a.out)
    k_m = 1
    curves = {n: window(mc_curve(mc[n], k_m, lam_of(n, k_m, "iid"))) for n in mc}
    name = figure_method(curves, rows["mc"][str(k_m)], k_m, a.out)
    summary["methodology"] = {"file": name,
                              "K": k_m, **rows["mc"][str(k_m)]}  # fmt: skip
    summary["agreement"] = agreement(mc)
    summary["circuits"] = {str(n): {p: len(v) for p, v in run["runs"].items()}
                           for n, run in mc.items()}  # fmt: skip
    (a.out / "summary.json").write_text(
        json.dumps(summary, indent=1, default=float) + "\n"
    )
    print(json.dumps(summary["agreement"]))


if __name__ == "__main__":
    main()
