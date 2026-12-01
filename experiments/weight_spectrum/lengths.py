#!/usr/bin/env python3
"""Readable figures of the operator-length density rho(ell), Clifford (#392).

``rho(ell)`` is the number of generators of length ``ell`` per site of the
group of the effect, in the clipped gauge (``weight_spectrum.length_density``
of the interval ranks ``k(ell)``, read from ``runs/intervals_clifford_N*.json``).
Consecutive lengths are averaged in pairs ``(ell, ell + 1)``: the brickwork
makes even lengths more frequent than odd ones, and the pairs remove this
zigzag without changing the decay.

Writes ``figures/lengths_rho.png`` (what rho looks like in each phase, the
``ell^-2`` test at ``p_c``, the cumulative share) and
``figures/lengths_xi.png`` (``xi(p)`` from ``rho ~ ell^-2 exp(-ell / xi)``
above ``p_c``, and the exponent ``nu``), ``figures/lengths_heatmap.png``
(``rho(ell, p)`` and ``ell^2 rho(ell, p)`` at N = 256), with
``figures/lengths.json``.

    uv run python experiments/weight_spectrum/lengths.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402

from QELM.evaluation.weight_spectrum import length_density  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "figures"
P_C = 0.1606  # Delta, T = 4N (#385)
NU_DELTA = 1.31  # nu of Delta, T = 4N (#385)
RATIO = 4
STYLE = {"ms": 3.5, "lw": 1.1, "elinewidth": 0.8, "capsize": 0}
PHASES = {0.05: ("tab:blue", "volume law"), 0.16: ("k", "critical"),
          0.25: ("tab:red", "area law")}  # fmt: skip
XI_P = [0.18, 0.20, 0.22, 0.25, 0.30, 0.35]
XI_SHOW = {0.18: "#fcae91", 0.22: "#fb6a4a", 0.30: "#a50f15"}
N_BOOT = 200


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.45, 0.95, n)]


def load() -> dict[int, dict[float, np.ndarray]]:
    """``{N: {p: rho}}``, ``rho`` per circuit, shape ``(samples, N // 2)``."""
    out: dict[int, dict[float, np.ndarray]] = {}
    for path in RUNS.glob("intervals_clifford_N*.json"):
        d = json.loads(path.read_text())
        n = d["n"]
        out[n] = {
            row["p"]: length_density(np.array(row[f"K_T{RATIO}N"]))[:, 1 : n // 2 + 1]
            for row in d["per_p"]
        }
    return dict(sorted(out.items()))


def pairs(rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``rho`` over ``(ell, ell + 1)``, per circuit; centres ``ell + 1/2``."""
    m = rho.shape[-1] // 2
    r = 0.5 * (rho[..., 0 : 2 * m : 2] + rho[..., 1 : 2 * m : 2])
    return np.arange(m) * 2 + 1.5, r


def mean_err(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over circuits (first axis)."""
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(len(x))


def xi_window(
    ell: np.ndarray, r: np.ndarray, e: np.ndarray, ell_min: float = 4
) -> np.ndarray:
    """Indices of the fit: from ``ell >= ell_min`` while the signal is above 3 sigma."""
    ok = (r > 3 * e) & (ell >= ell_min)
    idx = np.flatnonzero(ok)
    if len(idx) < 3:
        return idx[:0]
    stop = idx[0]
    while stop + 1 < len(ok) and ok[stop + 1]:
        stop += 1
    return np.arange(idx[0], stop + 1)


def fit_xi(ell: np.ndarray, r: np.ndarray, e: np.ndarray, sel: np.ndarray) -> tuple:
    """Weighted fit of ``log(ell^2 rho) = c - ell / xi``: ``(xi, c)``."""
    y = np.log(ell[sel] ** 2 * r[sel])
    slope, c = np.polyfit(ell[sel], y, 1, w=r[sel] / e[sel])
    return -1.0 / slope, c


def xi_with_error(rho: np.ndarray, ell_min: float = 4) -> dict[str, Any] | None:
    """``xi`` on the pair-averaged mean, error from a bootstrap over circuits.

    The fit needs at least three classes above 3 sigma from ``ell_min`` on.
    """
    ell, rp = pairs(rho)
    r, e = mean_err(rp)
    sel = xi_window(ell, r, e, ell_min)
    if len(sel) < 3:
        return None
    xi, c = fit_xi(ell, r, e, sel)
    gen = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        rb = rp[gen.integers(len(rp), size=len(rp))].mean(axis=0)
        if np.all(rb[sel] > 0):
            boot.append(fit_xi(ell, rb, e, sel)[0])
    return {"xi": float(xi), "xi_err": float(np.std(boot)), "c": float(c),
            "window": [float(ell[sel][0]), float(ell[sel][-1])]}  # fmt: skip


def rho_figure(data: dict[int, dict[float, np.ndarray]]) -> dict[str, Any]:
    """``lengths_rho.png``: three panels, three curves each."""
    out: dict[str, Any] = {}
    n = max(data)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (a) rho(ell) in each phase, N = 256
    for p, (col, phase) in PHASES.items():
        ell, rp = pairs(data[n][p])
        r, e = mean_err(rp)
        m = r > 2 * e
        a.errorbar(ell[m], r[m], yerr=e[m], fmt="o-", color=col, **STYLE,
                   label=f"p = {p:g}  ({phase})")  # fmt: skip
        out[f"a_p{p:g}"] = {"ell": ell.tolist(), "rho": r.tolist()}
    g = np.array([2.0, n / 2])
    a.plot(g, 0.5 * g**-2.0, ":", color="0.4", lw=1.3, label=r"$\ell^{-2}$")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel(r"generator length $\ell$ (sites)")
    a.set_ylabel(r"$\rho(\ell)$ = generators of length $\ell$ per site")
    a.set_title(f"(a) one curve per phase (N = {n})", fontsize=11)
    a.legend(fontsize=9, frameon=False, loc="lower left")
    a.text(0.97, 0.97, "area law: cut off after a few sites\n"
           "critical: straight line, slope -2\nvolume law: above, long tail",
           transform=a.transAxes, ha="right", va="top", fontsize=8.5,
           color="0.25")  # fmt: skip

    # (b) ell^2 rho at p_c, three sizes: flat if rho ~ ell^-2
    sizes = [s for s in (64, 128, 256) if s in data]
    out["b_fits"] = {}
    for col, s in zip(blues(len(sizes)), sizes, strict=True):
        rho = data[s][0.16]
        ell, rp = pairs(rho)
        keep = ell <= s // 4  # beyond N/4 the ring bends the curve up
        ell, rp = ell[keep], rp[:, keep]
        y = rp * ell**2
        r, e = mean_err(y)
        # exponent on the unpaired lengths 4 <= ell <= N/4 (same fit as before)
        full = np.arange(1, s // 2 + 1)
        sel = (full >= 4) & (full <= s // 4)
        mr = rho.mean(axis=0)
        slope = np.polyfit(np.log(full[sel]), np.log(mr[sel]), 1)[0]
        gen = np.random.default_rng(0)
        boot = [np.polyfit(np.log(full[sel]),
                           np.log(rho[gen.integers(len(rho), size=len(rho))]
                                  .mean(axis=0)[sel]), 1)[0]
                for _ in range(N_BOOT)]  # fmt: skip
        a_exp, a_err = -slope, float(np.std(boot))
        out["b_fits"][str(s)] = {"a": float(a_exp), "a_err": a_err}
        b.errorbar(ell, r, yerr=e, fmt="o-", color=col, **STYLE,
                   label=f"N = {s}:  a = {a_exp:.2f} ± {a_err:.2f}")  # fmt: skip
    b.set_xscale("log")
    b.set_ylim(bottom=0)
    b.set_ylabel(r"$\ell^2\,\rho(\ell)$ at $p$ = 0.16 $\approx p_c$")
    b.set_title(r"(b) at $p_c$: $\ell^2 \rho$ is flat, so $\rho \propto \ell^{-a}$, "
                r"$a \approx 2$", fontsize=11)  # fmt: skip
    b.set_xlabel(r"generator length $\ell \leq N/4$")
    b.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xticks([2, 5, 10, 20, 50])
    b.legend(fontsize=9, frameon=False, loc="lower right",
             title=r"fit of $\rho \propto \ell^{-a}$ on $4 \leq \ell \leq N/4$",
             title_fontsize=8.5)  # fmt: skip

    # (c) cumulative share of the generators shorter than r
    for p, (col, phase) in PHASES.items():
        rho = data[n][p].mean(axis=0)
        cum = np.cumsum(rho)
        r_ax = np.arange(1, len(rho) + 1)
        c.plot(r_ax, cum, "o-", color=col, ms=2.5, lw=1.1,
               label=f"p = {p:g} ({phase}): total {cum[-1]:.2f}")  # fmt: skip
        out[f"c_p{p:g}"] = cum.tolist()
    c.set_xscale("log")
    c.set_xlabel("largest length $r$")
    c.set_ylabel(
        r"$\sum_{\ell \leq r} \rho(\ell)$ = generators per site of length $\leq r$"
    )
    c.set_title(r"(c) cumulative: total = purified fraction $1 - \Delta/N$",
                fontsize=11)  # fmt: skip
    c.legend(fontsize=9, frameon=False, loc="lower right")
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    fig.suptitle("Clifford, no final readout, T = 4N: length of the operators of "
                 r"the effect, $\rho(\ell) = k(\ell) - 2k(\ell-1) + k(\ell-2)$, "
                 r"$k(\ell) = \ell - S_2(\ell)$", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "lengths_rho.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def xi_figure(data: dict[int, dict[float, np.ndarray]]) -> dict[str, Any]:
    """``lengths_xi.png``: ``xi(p)`` and ``nu`` from the exponential cutoff."""
    out: dict[str, Any] = {"xi": {}}
    n = max(data)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (a) ell^2 rho, semilog, three p above p_c
    for p, col in XI_SHOW.items():
        ell, rp = pairs(data[n][p])
        r, e = mean_err(rp * ell[None, :] ** 2)
        m = r > 2 * e
        fit = xi_with_error(data[n][p])
        assert fit is not None
        lab = rf"p = {p:g}:  $\xi$ = {fit['xi']:.1f} ± {fit['xi_err']:.1f}"
        a.errorbar(ell[m], r[m], yerr=e[m], fmt="o", color=col, **STYLE, label=lab)
        x = np.linspace(*fit["window"], 50)
        a.plot(x, np.exp(fit["c"] - x / fit["xi"]), "-", color=col, lw=1.4)
    a.set_yscale("log")
    a.set_xlim(0, 80)
    a.set_xlabel(r"generator length $\ell$")
    a.set_ylabel(r"$\ell^2\,\rho(\ell)$")
    a.set_title(rf"(a) above $p_c$: $\rho \approx \ell^{{-2}} e^{{-\ell/\xi}}$ "
                f"(N = {n})", fontsize=11)  # fmt: skip
    a.legend(fontsize=9, frameon=False, loc="upper right",
             title="lines: fit, slope $-1/\\xi$", title_fontsize=8.5)  # fmt: skip

    # (b) xi(p) for three sizes
    sizes = [s for s in (64, 128, 256) if s in data]
    for col, s in zip(blues(len(sizes)), sizes, strict=True):
        rows = []
        for p in XI_P:
            fit = xi_with_error(data[s][p]) if p in data[s] else None
            if fit is not None:
                rows.append((p, fit["xi"], fit["xi_err"]))
                out["xi"].setdefault(str(s), {})[f"{p:g}"] = fit
        ps, xs, es = (np.array(v) for v in zip(*rows, strict=True))
        b.errorbar(ps, xs, yerr=es, fmt="o-", color=col, **STYLE, label=f"N = {s}")
    b.axvline(P_C, color="0.35", lw=0.8, ls="--", label=f"$p_c$ = {P_C}")
    b.set_yscale("log")
    b.set_xlabel("$p$")
    b.set_ylabel(r"$\xi(p)$ (sites)")
    b.set_title(r"(b) $\xi$ does not depend on N: a real length", fontsize=11)
    b.legend(fontsize=9, frameon=False, loc="upper right")

    # (c) xi vs p - p_c, log-log, N = 256, fit of nu
    big = out["xi"][str(n)]
    ps = np.array([float(p) for p in big])
    xs = np.array([v["xi"] for v in big.values()])
    es = np.array([v["xi_err"] for v in big.values()])
    dp = ps - P_C
    (slope, icpt), cov = np.polyfit(np.log(dp), np.log(xs), 1, w=xs / es, cov=True)
    nu_err = float(np.sqrt(cov[0, 0]))
    near = dp < 0.07  # the three points closest to p_c
    s2, i2 = np.polyfit(np.log(dp[near]), np.log(xs[near]), 1, w=xs[near] / es[near])
    c.errorbar(dp, xs, yerr=es, fmt="o", color="#08306b", **STYLE,
               label=f"N = {n}")  # fmt: skip
    x = np.linspace(dp.min() * 0.9, dp.max() * 1.1, 50)
    c.plot(x, np.exp(icpt) * x**slope, "-", color="tab:orange", lw=1.3,
           label=rf"fit, all points: $\nu$ = {-slope:.2f} ± {nu_err:.2f}")  # fmt: skip
    c.plot(x, np.exp(i2) * x**s2, "--", color="tab:green", lw=1.3,
           label=rf"fit, $p \leq$ 0.22: $\nu$ = {-s2:.2f}")  # fmt: skip
    ref = xs[0] * (x / dp[0]) ** -NU_DELTA
    c.plot(x, ref, ":", color="0.3", lw=1.3,
           label=rf"$\nu$ = {NU_DELTA} (collapse of $\Delta$, #385)")  # fmt: skip
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel("$p - p_c$")
    c.set_ylabel(r"$\xi$ (sites)")
    c.set_title(r"(c) $\xi \propto (p - p_c)^{-\nu}$ (only $\xi \leq 29$ reached)",
                fontsize=11)  # fmt: skip
    c.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    c.xaxis.set_minor_formatter(NullFormatter())
    c.set_xticks([0.02, 0.05, 0.1, 0.2])
    c.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    c.yaxis.set_minor_formatter(NullFormatter())
    c.set_yticks([2, 5, 10, 20])
    b.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([2, 5, 10, 20, 40])
    c.legend(fontsize=9, frameon=False, loc="lower left")
    out["nu_all"] = float(-slope)
    out["nu_all_err"] = nu_err
    out["nu_near"] = float(-s2)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    fig.suptitle(r"Clifford, no final readout, T = 4N: correlation length "
                 r"$\xi(p)$ from the cutoff of $\rho(\ell)$ above $p_c$",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "lengths_xi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def log_bins(n_half: int, per_decade: int = 20) -> list[np.ndarray]:
    """Lengths ``1..n_half`` grouped in classes of geometric width.

    Every class holds an even number of consecutive lengths (as many even as
    odd ones), so the even/odd zigzag of the brickwork averages out; the last
    class takes what is left.
    """
    targets = np.logspace(0, np.log10(n_half + 1), int(per_decade * np.log10(n_half)))
    out, start = [], 1
    for t in targets[1:]:
        width = max(2, int(round(t)) - start)
        width += width % 2
        if start + width > n_half + 1:
            break
        if int(round(t)) >= start + 2 or width == 2:
            if start + width <= n_half + 1 and t >= start + 1:
                out.append(np.arange(start, start + width))
                start += width
    if start <= n_half:
        out.append(np.arange(start, n_half + 1))
    return out


def binned(rho: np.ndarray, bins: list[np.ndarray]) -> np.ndarray:
    """Mean of ``rho`` (per circuit, lengths ``1..``) over each class."""
    return np.stack([rho[:, b - 1].mean(axis=1) for b in bins], axis=1)


def heatmap_figure(
    data: dict[int, dict[float, np.ndarray]], xi: dict[str, Any]
) -> dict[str, Any]:
    """``lengths_heatmap.png``: ``rho(ell, p)`` at N = 256, linear ``p`` axis.

    Lengths in classes of geometric width (:func:`log_bins`), every ``p`` of
    the run as a column; cells whose mean is below three standard errors are
    grey. ``xi`` is not drawn (``lengths_xi.png`` has it).
    """
    from matplotlib.colors import LogNorm

    del xi
    n = max(data)
    ps = np.array(sorted(data[n]))
    bins = log_bins(n // 2)
    lo = np.array([b[0] for b in bins], dtype=float)
    hi = np.array([b[-1] for b in bins], dtype=float)
    rows, errs = [], []
    for p in ps:
        r, e = mean_err(binned(data[n][p], bins))
        rows.append(r)
        errs.append(e)
    r = np.array(rows).T  # (classes, p)
    e = np.array(errs).T
    noise = r <= 3 * e  # 3 sigma: few false cells among ~1000
    mid = 0.5 * (ps[1:] + ps[:-1])
    pe = np.concatenate([[ps[0] - (mid[0] - ps[0])], mid,
                         [ps[-1] + (ps[-1] - mid[-1])]])  # fmt: skip
    pe = np.clip(pe, 0.0, 1.0)  # p = 0 and p = 1 are the ends of the axis
    le = np.concatenate([lo - 0.5, [hi[-1] + 0.5]])
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.set_facecolor("0.82")
    im = ax.pcolormesh(pe, le, np.ma.masked_where(noise, r),
                       norm=LogNorm(vmin=1e-5, vmax=0.5), cmap="magma",
                       shading="flat", edgecolors="none", rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=ax, pad=0.015)
    cb.set_label(r"$\rho(\ell, p)$: generators of length $\ell$ per site "
                 "(log scale)", fontsize=10)  # fmt: skip
    cb.ax.tick_params(labelsize=9)
    ax.axvline(P_C, color="w", lw=1.0, ls="--")
    ax.text(P_C + 0.008, 1.1, f"$p_c$ = {P_C}", color="w", fontsize=10)
    ax.set_yscale("log")
    ax.set_xlim(pe[0], pe[-1])
    ax.set_ylim(1, n / 2)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xlabel("measurement rate $p$", fontsize=11)
    ax.set_ylabel(r"generator length $\ell$ (sites)", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.set_title(f"Clifford, N = {n}, no final readout, T = 4N: "
                 r"length density $\rho(\ell, p)$", fontsize=12)  # fmt: skip
    fig.text(0.5, -0.01, f"{len(ps)} values of p, lengths in {len(bins)} "
             "classes of geometric width; grey: below 3 standard errors "
             "(no generator of that length detected)", ha="center", fontsize=9,
             color="0.3")  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "lengths_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"N": n, "p": ps.tolist(), "ell_lo": lo.tolist(), "ell_hi": hi.tolist(),
            "rho": np.where(noise, np.nan, r).tolist(),
            "rho_err": e.tolist()}  # fmt: skip


def xi_curve_figure(data: dict[int, dict[float, np.ndarray]]) -> dict[str, Any]:
    """``lengths_xi_curve.png``: how ``xi`` is computed, and ``xi(p)`` on [0, 1].

    Main fit: classes from ``ell = 5`` on (``ell_min = 4``), at least three
    above 3 sigma. Short fit, where the tail is too short for the main one:
    classes from ``ell = 3`` on (``ell_min = 3``).
    """
    n = max(data)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 5.2),
                               gridspec_kw={"width_ratios": [1, 1.25]})  # fmt: skip
    # (a) the method, three p
    for p, col in XI_SHOW.items():
        ell, rp = pairs(data[n][p])
        r, e = mean_err(rp * ell[None, :] ** 2)
        m = r > 2 * e
        fit = xi_with_error(data[n][p])
        assert fit is not None
        lab = rf"p = {p:g}:  $\xi$ = {fit['xi']:.1f} ± {fit['xi_err']:.1f}"
        a.errorbar(ell[m], r[m], yerr=e[m], fmt="o", color=col, **STYLE, label=lab)
        x = np.linspace(*fit["window"], 50)
        a.plot(x, np.exp(fit["c"] - x / fit["xi"]), "-", color=col, lw=1.4)
    a.set_yscale("log")
    a.set_xlim(0, 70)
    a.set_xlabel(r"generator length $\ell$")
    a.set_ylabel(r"$\ell^2\,\rho(\ell)$")
    a.set_title(r"(a) how: $\ln(\ell^2\rho)$ is a line of slope $-1/\xi$",
                fontsize=11)  # fmt: skip
    a.legend(fontsize=9, frameon=False, loc="upper right",
             title=f"N = {n}; lines: weighted fit", title_fontsize=8.5)  # fmt: skip

    # (b) xi(p) for three sizes, main fit; short fit at N = 256
    out: dict[str, Any] = {"main": {}, "short": {}}
    sizes = [s for s in (64, 128, 256) if s in data]
    for col, s in zip(blues(len(sizes)), sizes, strict=True):
        rows = []
        for p in sorted(data[s]):
            if p <= P_C:
                continue
            fit = xi_with_error(data[s][p])
            if fit is not None and fit["xi"] < s / 2:
                rows.append((p, fit["xi"], fit["xi_err"]))
                out["main"].setdefault(str(s), {})[f"{p:g}"] = fit
        ps, xs, es = (np.array(v) for v in zip(*rows, strict=True))
        b.errorbar(ps, xs, yerr=es, fmt="o-", color=col, ms=3.5 if s == n else 4,
                   lw=1.0, elinewidth=0.8, capsize=0,
                   label=f"N = {s}, fit from $\\ell$ = 5")  # fmt: skip
    rows = []
    main_ps = {float(p) for p in out["main"][str(n)]}
    for p in sorted(data[n]):
        if p <= 0.3 or p in main_ps:  # short fit only where the main one fails
            continue
        fit = xi_with_error(data[n][p], ell_min=3)
        if fit is not None:
            rows.append((p, fit["xi"], fit["xi_err"]))
            out["short"][f"{p:g}"] = fit
    if rows:
        ps, xs, es = (np.array(v) for v in zip(*rows, strict=True))
        b.errorbar(ps, xs, yerr=es, fmt="s", color="#08306b", mfc="white", ms=3.5,
                   elinewidth=0.8, capsize=0, lw=0,
                   label=f"N = {n}, short tail: fit from $\\ell$ = 3")  # fmt: skip
    b.axvspan(0, P_C, color="0.9", lw=0)
    b.text(P_C / 2, 0.75, "no cutoff\n" r"($\xi \geq N/2$)", ha="center",
           fontsize=9.5, color="0.3", transform=b.get_xaxis_transform())  # fmt: skip
    b.axvline(P_C, color="0.35", lw=0.8, ls="--")
    b.text(P_C + 0.01, 0.03, f"$p_c$ = {P_C}", fontsize=9.5, color="0.3",
           transform=b.get_xaxis_transform())  # fmt: skip
    if rows:
        b.text(0.82, 0.62, "beyond: $\\xi$ < 1 site,\nno tail left to fit",
               ha="center", fontsize=9.5, color="0.3")  # fmt: skip
    b.axhline(1, color="0.5", lw=0.8, ls=":")
    b.text(0.985, 1.08, "1 site", ha="right", fontsize=8.5, color="0.4",
           transform=b.get_yaxis_transform())  # fmt: skip
    b.set_xlim(0, 1)
    b.set_yscale("log")
    b.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    b.set_xticks(np.linspace(0, 1, 11))
    b.set_xlabel("measurement rate $p$")
    b.set_ylabel(r"$\xi(p)$ (sites)")
    b.set_title(r"(b) $\xi(p)$: only above $p_c$, while the tail has 3 points",
                fontsize=11)  # fmt: skip
    b.legend(fontsize=9, frameon=False, loc="upper right")
    for ax in (a, b):
        ax.tick_params(labelsize=9)
    fig.suptitle(r"Clifford, no final readout, T = 4N: correlation length from "
                 r"$\rho(\ell) \approx C\,\ell^{-2} e^{-\ell/\xi}$",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "lengths_xi_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load()
    summary = {"sizes": list(data), "p_c": P_C, "T": f"{RATIO}N",
               "rho": rho_figure(data), "xi": xi_figure(data)}  # fmt: skip
    summary["heatmap"] = heatmap_figure(data, summary["xi"]["xi"])
    summary["xi_curve"] = xi_curve_figure(data)
    (OUT / "lengths.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"b_fits": summary["rho"]["b_fits"],
                      "nu_all": summary["xi"]["nu_all"],
                      "nu_near": summary["xi"]["nu_near"]}))  # fmt: skip


if __name__ == "__main__":
    main()
