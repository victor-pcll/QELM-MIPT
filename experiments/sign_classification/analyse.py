#!/usr/bin/env python3
"""One-shot sign classification (#451): Sheppard test, depth gain and FSS.

Inputs (``outputs/sign_classification`` by default):

- ``exact_<gate>_N<N>.npz`` and ``direct_clifford_<inputs>_N4.npz`` from ``run.py``;
- ``stim/depth_gain_N<N>.npz``, Clifford samples of ``Delta(2N)``,
  ``Delta(4N)`` from ``experiments/depth_gain/run.py --ratios 2 4``.

Outputs in ``figures/``: ``sheppard_<gate>.png`` (step 1),
``gacc_collapse_clifford.png`` (step 2), ``gacc_scale_clifford.png``,
``summary_clifford.png`` (one figure: normalised accuracy, collapse inset) and
``summary.json``.

    uv run python experiments/sign_classification/analyse.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from QELM.evaluation import sign_classification as sc  # noqa: E402
from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    fit_collapse,
    hh_quality,
    quality_region,
)

HERE = Path(__file__).resolve().parent
DARK = "#08306b"
NU = r"$\nu$"
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
P_C = 0.16
# Depth gain of R^2 on the same circuit (#438): p_c 0.1570-0.1600, nu 1.32-1.41.
LIT = ("depth gain G(p) of $R^2$, same circuit (#438)", 0.1586, 0.0015, 1.36, 0.045)
FACTOR = 1.3


def blues(n: int) -> list[Any]:
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


# ---------------------------------------------------------------------------
# Step 1: exact accuracy against Sheppard, N = 4-8
# ---------------------------------------------------------------------------

KEYS = ("lmmse", "bayes", "gaussian", "sheppard", "purity", "sheppard_iso")


def exact_table(path: Path) -> dict[str, Any]:
    """Accuracies per ``p`` and depth, and paired depth gains."""
    z = np.load(path)
    n = int(z["depths"][0]) // 2
    d = 2**n
    s2 = float(z["sigma2"])
    sig = np.sqrt(s2)
    norm = np.pi * (d + 1)
    out: dict[str, Any] = {"n": n, "p": z["p"].tolist(), "norm": norm}
    for k in KEYS + ("r2", "r2_iso"):
        out[k] = np.zeros((len(z["p"]), 2, 2))
    gain = {k: np.zeros((len(z["p"]), 2)) for k in ("lmmse", "gaussian", "purity")}
    for ip in range(len(z["p"])):
        f = sc.zero_ties(z["fhat"][ip], s2)
        q, w = z["q"][ip], z["weight"][ip]
        for t in range(2):
            a = sc.accuracies(f[:, t], q[:, t], w[:, t], s2, d)
            for k, v in a.items():
                out[k][ip, t] = v
        # Paired per-record differences T = 4N minus T = 2N.
        per = {
            "lmmse": np.sign(f) * q / 2,
            "gaussian": np.abs(f) / (np.sqrt(2 * np.pi) * sig),
            "purity": np.sqrt(np.maximum(w, 0)) / (np.pi * (d + 1) * np.sqrt(d - 1)),
        }
        for k, x in per.items():
            g = x[:, 1] - x[:, 0]
            gain[k][ip] = g.mean(), g.std(ddof=1) / np.sqrt(g.size)
    for k in ("sheppard", "sheppard_iso"):
        v = out[k]
        gain[k] = np.stack(
            [v[:, 1, 0] - v[:, 0, 0], np.hypot(v[:, 1, 1], v[:, 0, 1])], axis=1
        )
    out["gain"] = gain
    out["records"] = int(z["fhat"].shape[1])
    return out


def direct_table(path: Path) -> dict[str, Any]:
    z = np.load(path)
    hit = sc.direct_hits(z["y"], sc.zero_ties(z["fhat"], float(z["sigma2"])))
    m = hit.mean(axis=1)
    s = hit.std(axis=1) / np.sqrt(hit.shape[1])
    return {"p": z["p"].tolist(), "acc": m, "se": s, "states": int(hit.shape[1])}


def step1_figure(
    tables: dict[int, dict], direct: dict[str, dict], gate: str, path: Path
) -> None:
    sizes = sorted(tables)
    fig, axes = plt.subplots(3, len(sizes), figsize=(5.2 * len(sizes), 11.5))
    axes = np.atleast_2d(axes).reshape(3, len(sizes))
    for j, n in enumerate(sizes):
        tb = tables[n]
        p = np.array(tb["p"])
        nm = tb["norm"]
        a = axes[0, j]
        for t, (mk, lab) in enumerate((("o", "2N"), ("s", "4N"))):
            mfc = "white" if t == 0 else None
            v = tb["lmmse"][:, t]
            a.errorbar(p, (v[:, 0] - 0.5) * nm, v[:, 1] * nm, fmt=mk + "-",
                       color=DARK, mfc=mfc, label=f"exact, LMMSE sign, T = {lab}",
                       **STYLE)  # fmt: skip
            v = tb["sheppard"][:, t]
            a.plot(p, (v[:, 0] - 0.5) * nm, ls="-", marker=mk, mfc=mfc, ms=3,
                   color="tab:orange", lw=1.0,
                   label=f"Sheppard on $R^2(K=1)$, T = {lab}")  # fmt: skip
            v = tb["purity"][:, t]
            a.plot(p, (v[:, 0] - 0.5) * nm, ls="--", color="tab:green", lw=1.0,
                   label=r"$E\sqrt{W}$ formula" if t else None)  # fmt: skip
        if gate == "clifford" and n == 4:
            for name, col, mk in (("haar", "k", "D"), ("stabilizer", "0.5", "^")):
                if name in direct:
                    dt = direct[name]
                    dp = np.array(dt["p"])
                    a.errorbar(dp, (dt["acc"][:, 1] - 0.5) * nm, dt["se"][:, 1] * nm,
                               fmt=mk, color=col, ms=4.5, capsize=2, lw=0.8,
                               label=f"direct experiment, {name} inputs, T = 4N",
                               zorder=5)  # fmt: skip
        a.axvline(P_C, color="0.6", lw=0.7, ls=":")
        a.set_ylabel(r"$\pi(2^N+1)\,(\mathrm{Acc} - 1/2)$")
        a.set_title(f"N = {n}: Acc − 1/2 = value / {nm:.0f}", fontsize=10.5)
        a.legend(fontsize=7, frameon=False, loc="lower right")
        b = axes[1, j]
        for t, (mk, lab) in enumerate((("o", "2N"), ("s", "4N"))):
            mfc = "white" if t == 0 else None
            ex = tb["lmmse"][:, t]
            sh = tb["sheppard"][:, t, 0] - 0.5
            b.errorbar(p, (ex[:, 0] - 0.5) / sh, ex[:, 1] / sh, fmt=mk + "-",
                       color=DARK, mfc=mfc, label=f"exact / Sheppard, T = {lab}",
                       **STYLE)  # fmt: skip
            jr = (tb["purity"][:, t, 0] - 0.5) / (tb["sheppard_iso"][:, t, 0] - 0.5)
            b.plot(p, jr, ls="--", marker=mk, mfc=mfc, ms=3, color="tab:green",
                   lw=1.0, label=rf"$E\sqrt{{W}}/\sqrt{{E W}}$, T = {lab}")  # fmt: skip
        b.axhline(1, color="0.4", lw=0.8)
        b.axvline(P_C, color="0.6", lw=0.7, ls=":")
        b.set_ylabel("(Acc − 1/2) / (Sheppard − 1/2)")
        b.set_ylim(0.4, 1.15)
        b.legend(fontsize=7, frameon=False, loc="lower right")
        c = axes[2, j]
        for k, col, ls, lab in (
            ("lmmse", DARK, "-", "exact (paired)"),
            ("sheppard", "tab:orange", "-", "Sheppard on $R^2(K=1)$"),
            ("purity", "tab:green", "--", r"$E\sqrt{W}$ formula"),
        ):
            g = tb["gain"][k]
            c.errorbar(p, g[:, 0] * nm, g[:, 1] * nm, fmt="o" + ls, color=col,
                       label=lab, **STYLE)  # fmt: skip
        c.axvline(P_C, color="0.6", lw=0.7, ls=":")
        c.set_xlabel("$p$")
        c.set_ylabel(r"$\pi(2^N+1)\,G_\mathrm{acc}$")
        c.legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"One-shot sign classification of an isotropic observable, {gate.capitalize()} "
        "brickwork, Haar inputs: exact accuracy vs Sheppard",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 2: Clifford G_acc(p) at large N, FSS
# ---------------------------------------------------------------------------


def stim_curves(folder: Path) -> dict[str, dict[int, Curve]]:
    """Normalised depth gains from Clifford ``Delta`` samples.

    - ``acc``: ``a(4N) - a(2N)``, ``a = E sqrt((2^{N-Delta} - 1) / (2^N - 1))``
      (O-averaged exact accuracy, normalised by ``pi (2^N + 1)``);
    - ``sheppard``: the same from Sheppard on the mean ``R^2``,
      ``sqrt(E[2^{N-Delta} - 1] / (2^N - 1))``;
    - ``r2``: the depth gain of ``E[2^-Delta]`` of #438.
    """
    out: dict[str, dict[int, Curve]] = {
        "acc": {},
        "sheppard": {},
        "r2": {},
        "ratio_2N": {},
        "ratio_4N": {},
    }
    files = sorted(folder.glob("depth_gain_N*.npz"), key=lambda f: int(f.stem[12:]))
    for f in files:
        z = np.load(f)
        n = int(json.loads(str(z["config"]))["n"])
        delta = z["delta"].astype(float)
        ps = z["p"]
        m, s = sc.accuracy_gain(delta, n, 0, 1)
        out["acc"][n] = (ps, m, s)
        # Sheppard: sqrt of the mean, errors by the delta method.
        x = 2.0 ** (-delta) * (1 - 2.0 ** (delta - n)) / (1 - 2.0**-n)
        mean = x.mean(axis=0)
        se = x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])
        root = np.sqrt(mean)
        g = root[:, 1] - root[:, 0]
        cov = (
            np.array([np.cov(x[:, i, 0], x[:, i, 1])[0, 1] for i in range(len(ps))])
            / x.shape[0]
        )
        var = (
            se[:, 1] ** 2 / (4 * mean[:, 1])
            + se[:, 0] ** 2 / (4 * mean[:, 0])
            - 2 * cov / (4 * root[:, 0] * root[:, 1])
        )
        out["sheppard"][n] = (ps, g, np.sqrt(np.maximum(var, 0)))
        # Exact / Sheppard (O-averaged, small R^2): E sqrt(W) / sqrt(E W).
        a = sc.clifford_advantage(delta, n)
        for i, t in enumerate(("2N", "4N")):
            num, den = a[..., i].mean(axis=0), (a[..., i] ** 2).mean(axis=0)
            # Error from the bootstrap-free delta method, num and den correlated.
            u = a[..., i] / np.sqrt(den) - num * a[..., i] ** 2 / (2 * den**1.5)
            out[f"ratio_{t}"][n] = (
                ps,
                num / np.sqrt(den),
                u.std(axis=0, ddof=1) / np.sqrt(u.shape[0]),
            )
        r = 2.0 ** (-delta[..., 1]) - 2.0 ** (-delta[..., 0])
        out["r2"][n] = (ps, r.mean(axis=0), r.std(axis=0, ddof=1) / np.sqrt(len(r)))
    return out


def fss(curves: dict[int, Curve], rng: np.random.Generator) -> dict[str, Any]:
    # Points with a zero error (every circuit already pure at T = 2N, so the
    # gain is exactly 0) carry no information and break the quality's weights.
    curves = {n: (p[e > 0], y[e > 0], e[e > 0]) for n, (p, y, e) in curves.items()}
    c = fit_collapse(curves, 0.16, 1.3, n_boot=20, rng=rng)
    pcs = np.linspace(c.p_c - 0.012, c.p_c + 0.012, 81)
    nus = np.linspace(max(c.nu - 0.6, 0.3), c.nu + 0.6, 81)
    q = np.array([[hh_quality(curves, a, b) for b in nus] for a in pcs])
    qmin = min(float(np.nanmin(q)), c.quality)
    reg = quality_region(pcs, nus, q, qmin, FACTOR)
    return {
        "p_c": c.p_c,
        "nu": c.nu,
        "Q_min": qmin,
        "p_c_err": max(reg.p_c_half, 1e-4),
        "nu_err": max(reg.nu_half, 1e-3),
        "boot_err": [c.p_c_err, c.nu_err],
        "touches_edge": reg.touches_edge,
        "islands": reg.islands,
        "sizes": sorted(curves),
        "peak": {
            str(n): [float(p[np.argmax(y)]), float(np.max(y))]
            for n, (p, y, _) in curves.items()
        },
        "_map": (pcs, nus, q),
    }


def collapse_figure(curves: dict[int, Curve], res: dict[str, Any], path: Path) -> None:
    pc, dpc, nu, dnu, qmin = (res[k] for k in ("p_c", "p_c_err", "nu", "nu_err",
                                               "Q_min"))  # fmt: skip
    sizes = sorted(curves)
    cols = blues(len(sizes))
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    ins = a.inset_axes([0.6, 0.56, 0.37, 0.4])
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        m = (p >= pc - 0.02) & (p <= pc + 0.02)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    ins.set_xlim(pc - 0.02, pc + 0.02)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    ylab = r"$\pi(2^N+1)\,G_\mathrm{acc} = a(4N) - a(2N)$"
    a.set_xlabel("$p$")
    a.set_ylabel(ylab)
    a.set_title(r"(a) depth gain of the accuracy: a peak that narrows at $p_c$",
                fontsize=10.5)  # fmt: skip
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylab)
    b.set_title(rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})",
                fontsize=10.5)  # fmt: skip
    pcs, nus, q = res["_map"]
    qt = q.T
    vmax = float(np.percentile(qt[np.isfinite(qt)], 98))
    im = c.pcolormesh(pcs, nus, qt, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=vmax), rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, qt, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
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
    handles: list[Any] = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9)
                          for col in cols]  # fmt: skip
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
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"{LIT[0]}\n$p_c$ = {LIT[1]} ± {LIT[2]}\n{NU} = {LIT[3]:.2f} ± {LIT[4]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle("One-shot sign classification, Clifford periodic brickwork, Z "
                 "measurements: normalised accuracy gain between T = 2N and 4N",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scale_figure(st: dict[str, dict[int, Curve]], path: Path) -> None:
    sizes = sorted(st["acc"])
    cols = blues(len(sizes))
    fig, (a, c, b) = plt.subplots(1, 3, figsize=(16.5, 4.3))
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = st["acc"][n]
        a.errorbar(p, y, e, fmt="o-", color=col, label=f"N = {n}, exact", **STYLE)
        p, y, e = st["sheppard"][n]
        a.plot(p, y, ls="--", color=col, lw=1.0)
    a.plot([], [], ls="--", color="0.4", label="Sheppard on the mean $R^2$")
    a.axvline(P_C, color="0.6", lw=0.7, ls=":")
    a.set_xlabel("$p$")
    a.set_ylabel(r"$\pi(2^N+1)\,G_\mathrm{acc}$")
    a.set_title("(a) exact (O-averaged) vs Sheppard, normalised", fontsize=10.5)
    a.legend(fontsize=7.5, frameon=False)
    for col, n in zip(cols, sizes, strict=True):
        for t, mfc in (("2N", "white"), ("4N", None)):
            p, y, e = st[f"ratio_{t}"][n]
            c.errorbar(p, y, e, fmt="o-", color=col, mfc=mfc, **STYLE)
    c.plot([], [], "o-", color="0.4", mfc="white", ms=3.2, label="T = 2N")
    c.plot([], [], "o-", color="0.4", ms=3.2, label="T = 4N")
    c.axhline(1, color="0.4", lw=0.8)
    c.axvline(P_C, color="0.6", lw=0.7, ls=":")
    c.set_xlabel("$p$")
    c.set_ylabel(r"exact / Sheppard $= E\sqrt{W}\,/\sqrt{E W}$")
    c.set_title("(b) Sheppard fails in the volume-law phase", fontsize=10.5)
    c.legend(fontsize=8, frameon=False, loc="lower right")
    peaks = [float(np.max(st["acc"][n][1])) / (np.pi * (2**n + 1)) for n in sizes]
    b.semilogy(sizes, peaks, "o-", color=DARK, label=r"max$_p\,G_\mathrm{acc}$")
    nn = np.array(sizes, dtype=float)
    b.semilogy(nn, 1 / (np.pi * (2**nn + 1)), "--", color="0.4",
               label=r"$1/(\pi(2^N+1))$, bound on Acc − 1/2")  # fmt: skip
    b.set_xlabel("N")
    b.set_ylabel("raw accuracy gain")
    b.set_title("(c) the raw gain is exponentially small in N", fontsize=10.5)
    b.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary_figure(
    folder: Path,
    small: dict[str, Any] | None,
    direct: dict[str, dict],
    gacc: dict[int, Curve],
    res: dict[str, Any],
    path: Path,
    i_t: int = 1,
) -> None:
    """One figure: normalised accuracy ``A(p)`` for all ``N``, collapse in an inset.

    ``A = pi (2^N + 1) (Acc - 1/2)`` at ``T = 4N`` (``i_t = 1``): exact LMMSE at
    ``N = 4`` (fixed ``O``) with Sheppard and the direct experiment, and the
    ``O``-averaged Clifford value ``E sqrt(W) / sqrt(2^N - 1)`` for ``N >= 16``.
    """
    label_t = ("2N", "4N")[i_t]
    files = sorted(folder.glob("depth_gain_N*.npz"), key=lambda f: int(f.stem[12:]))
    large = {}
    for f in files:
        z = np.load(f)
        n = int(json.loads(str(z["config"]))["n"])
        a = sc.clifford_advantage(z["delta"].astype(float), n)[..., i_t]
        large[n] = (z["p"], a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(len(a)))
    sizes = ([4] if small is not None else []) + sorted(large)
    cols = dict(zip(sizes, blues(len(sizes)), strict=True))
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    if small is not None:
        p = np.array(small["p"])
        nm = small["norm"]
        v = small["lmmse"][:, i_t]
        ax.errorbar(p, (v[:, 0] - 0.5) * nm, v[:, 1] * nm, fmt="o-", color=cols[4],
                    label="N = 4, exact (LMMSE sign)", **STYLE)  # fmt: skip
        sh = small["sheppard"][:, i_t, 0]
        ax.plot(p, (sh - 0.5) * nm, ls="--", color="tab:orange", lw=1.1,
                label="N = 4, Sheppard on $R^2(K=1)$")  # fmt: skip
        for name, mk, mfc in (("haar", "D", "k"), ("stabilizer", "^", "white")):
            if name in direct:
                dt = direct[name]
                ax.errorbar(np.array(dt["p"]), (dt["acc"][:, i_t] - 0.5) * nm,
                            dt["se"][:, i_t] * nm, fmt=mk, color="k", mfc=mfc,
                            ms=5, capsize=2, lw=0.8, zorder=5,
                            label="N = 4, direct experiment\n"
                            f"({name.capitalize()} inputs)",
                            )  # fmt: skip
    for n in sorted(large):
        p, y, e = large[n]
        ax.errorbar(p, y, e, fmt="o-", color=cols[n], label=f"N = {n}", **STYLE)
    pc, dpc = res["p_c"], res["p_c_err"]
    ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
    ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    ax.set_xlim(0.02, 0.40)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("$p$")
    ax.set_ylabel(
        r"$\tilde A = \pi(2^N+1)\,[\mathrm{Acc}(K=1) - 1/2]"
        r" = E\sqrt{W(m)}\,/\sqrt{2^N-1}$"
    )
    ax.set_title(
        f"One-shot sign classification, Clifford brickwork, T = {label_t}",
        fontsize=11,
    )
    ax.legend(fontsize=8, frameon=False, loc="center left",
              bbox_to_anchor=(1.01, 0.5), labelspacing=0.8)  # fmt: skip
    ins = ax.inset_axes([0.56, 0.15, 0.41, 0.36])
    nu = res["nu"]
    for n in sorted(gacc):
        p, y, e = gacc[n]
        ins.errorbar((p - pc) * n ** (1 / nu), y, e, fmt="o-", color=cols[n],
                     ms=2.2, lw=0.7, elinewidth=0.6, capsize=0)  # fmt: skip
    ins.axvline(0, color="0.35", lw=0.7, ls="--")
    ins.set_xlim(-2.5, 2.5)
    ins.set_xlabel(r"$(p - p_c)\,N^{1/\nu}$", fontsize=8, labelpad=1)
    ins.set_ylabel(r"$G_\mathrm{acc} = \tilde A(4N) - \tilde A(2N)$", fontsize=8)
    ins.tick_params(labelsize=7)
    ins.set_title(
        rf"collapse, $N$ = 16-128: $p_c$ = {pc:.4f} ± {dpc:.4f},"
        "\n"
        rf"$\nu$ = {nu:.2f} ± {res['nu_err']:.2f}, $Q_{{min}}$ = {res['Q_min']:.1f}",
        fontsize=7.5,
        pad=2,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {
            str(k): _jsonable(v) for k, v in x.items() if not str(k).startswith("_")
        }
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/sign_classification"))
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"step1": {}, "direct": {}, "step2": {}}
    direct = {}
    for name in ("haar", "stabilizer"):
        f = args.data / f"direct_clifford_{name}_N4.npz"
        if f.exists():
            direct[name] = direct_table(f)
            summary["direct"][name] = direct[name]
    for gate in ("clifford", "haar"):
        tables = {}
        for f in sorted(args.data.glob(f"exact_{gate}_N*.npz")):
            tb = exact_table(f)
            tables[tb["n"]] = tb
        if tables:
            step1_figure(tables, direct, gate, args.out / f"sheppard_{gate}.png")
            summary["step1"][gate] = tables
    st = stim_curves(args.data / "stim")
    if len(st["acc"]) >= 2:
        rng = np.random.default_rng(0)
        res = {k: fss(st[k], rng) for k in ("acc", "sheppard", "r2")}
        collapse_figure(st["acc"], res["acc"], args.out / "gacc_collapse_clifford.png")
        scale_figure(st, args.out / "gacc_scale_clifford.png")
        summary_figure(
            args.data / "stim",
            summary["step1"].get("clifford", {}).get(4),
            direct,
            st["acc"],
            res["acc"],
            args.out / "summary_clifford.png",
        )
        summary["step2"] = res
        summary["step2"]["curves"] = st
    (args.out / "summary.json").write_text(
        json.dumps(_jsonable(summary), indent=1) + "\n"
    )
    for k, r in summary["step2"].items():
        if k != "curves":
            print(k, {x: r[x] for x in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")})


if __name__ == "__main__":
    main()
