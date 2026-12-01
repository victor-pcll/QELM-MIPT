#!/usr/bin/env python3
"""Figures of the Pauli-weight spectrum T(k, p) of the effect (#392).

Reads ``runs/<model>_N<N>.json`` (written by ``run.py``) and writes, in
``figures/``:

- ``spectrum_<model>.png``: (a) ``T(k)`` vs ``k`` for several ``p`` at the
  largest ``N``; (b) the distribution ``P(k) = E[W_k] / E[W]``; (c) ``T(k)``
  at ``p_c`` in log-log for every ``N``, with power-law and exponential fits;
- ``fss_<model>.png``: ``T(1)``, ``<k> / N`` and ``T(2) / T(1)`` vs ``p``
  for every ``N`` (do the sizes cross at ``p_c``?);
- ``purification_<model>.png``: ``Delta_K = N - log2(1 + sum_{k <= K} W_k)``
  vs ``K`` (which orders purify);
- ``summary_<model>.json``: every number shown, and the fits.

    uv run python experiments/weight_spectrum/figures.py
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    crossing_errors,
    crossings,
)
from QELM.evaluation.weight_spectrum import length_density, pauli_counts  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "figures"
#: p_c of Delta without readout at T = 4N (#378, #385).
P_C = {"clifford": 0.1606, "haar": 0.168}
P_SHOW = [0.05, 0.10, 0.16, 0.25, 0.35, 0.50, 0.90]
RATIO = 4
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
NAME = {"clifford": "Clifford", "haar": "Haar"}


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def p_color(p: float, pc: float) -> Any:
    """Blue below ``p_c`` (volume law), black at ``p_c``, red above (area law)."""
    if abs(p - pc) < 0.005:
        return "k"
    if p < pc:
        return plt.get_cmap("Blues")(0.95 - 0.5 * p / pc)
    return plt.get_cmap("Reds")(0.4 + 0.55 * min((p - pc) / (0.9 - pc), 1.0))


def load(model: str, key: str = "W") -> dict[int, dict[float, np.ndarray]]:
    """``{N: {p: X}}``, ``X`` of shape ``(samples, N + 1)`` at ``T = 4N``.

    ``key``: ``"W"`` for ``W_k`` (``runs/<model>_N*.json``), ``"K"`` for
    ``k(ell)`` (``runs/intervals_<model>_N*.json``).
    """
    out: dict[int, dict[float, np.ndarray]] = {}
    pattern = f"{model}_N*.json" if key == "W" else f"intervals_{model}_N*.json"
    for path in sorted(RUNS.glob(pattern)):
        d = json.loads(path.read_text())
        rows = {row["p"]: np.array(row[f"{key}_T{RATIO}N"]) for row in d["per_p"]}
        if rows:
            out[d["n"]] = rows
    return dict(sorted(out.items()))


def mean_sem(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over the first axis."""
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(len(x))


def transfer_stats(w: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``T(k) = E[W_k] / d_k`` and its error."""
    m, e = mean_sem(w)
    d = pauli_counts(n)
    return m / d, e / d


def mean_weight_stats(w: np.ndarray, n: int) -> tuple[float, float]:
    """``<k> / N``, ratio of means ``E[sum k W_k] / E[W]``, delta-method error."""
    k = np.arange(n + 1)
    num = (w * k).sum(axis=1)
    den = w[:, 1:].sum(axis=1)
    r = num.mean() / den.mean()
    resid = (num - r * den) / den.mean()
    return float(r / n), float(resid.std(ddof=1) / np.sqrt(len(w)) / n)


def ratio_stats(w: np.ndarray, n: int) -> tuple[float, float]:
    """``T(2) / T(1)`` (ratio of means) and its delta-method error."""
    d = pauli_counts(n)
    a, b = w[:, 2] / d[2], w[:, 1] / d[1]
    r = a.mean() / b.mean()
    resid = (a - r * b) / b.mean()
    return float(r), float(resid.std(ddof=1) / np.sqrt(len(w)))


def fit_tail(k: np.ndarray, t: np.ndarray) -> dict[str, float]:
    """Least squares of ``log T`` on ``log k`` (power law) and on ``k`` (exp)."""
    y = np.log(t)
    out: dict[str, float] = {}
    for name, x in (("power", np.log(k)), ("exp", k.astype(float))):
        a = np.vstack([x, np.ones_like(x)]).T
        coef, res, *_ = np.linalg.lstsq(a, y, rcond=None)
        rms = float(np.sqrt(np.mean((a @ coef - y) ** 2)))
        out[f"{name}_slope"] = float(coef[0])
        out[f"{name}_intercept"] = float(coef[1])
        out[f"{name}_rms_log"] = rms
    out["eta"] = -out["power_slope"]
    out["xi"] = -1.0 / out["exp_slope"]
    return out


def nearest(rows: dict[float, np.ndarray], p: float) -> float:
    """The ``p`` of ``rows`` closest to ``p``."""
    return min(rows, key=lambda q: abs(q - p))


def spectrum_figure(model: str, data: dict[int, dict[float, np.ndarray]]) -> dict:
    """``spectrum_<model>.png``; returns the numbers shown."""
    pc = P_C[model]
    n = max(data)
    rows = data[n]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6))
    k = np.arange(n + 1)
    summary: dict[str, Any] = {"N": n, "p_c": pc, "T_k": {}, "P_k": {}}
    handles, labels = [], []
    for p in P_SHOW:
        q = nearest(rows, p)
        w = rows[q]
        t, e = transfer_stats(w, n)
        col = p_color(q, pc)
        delta = float(np.mean(n - np.log2(w.sum(axis=1))))
        a.errorbar(k[1:], t[1:], yerr=e[1:], fmt="o-", color=col, **STYLE)
        pk = w.mean(axis=0)[1:] / w.mean(axis=0)[1:].sum()
        b.plot(k[1:] / n, pk, "o-", color=col, ms=3.2, lw=0.9)
        summary["T_k"][f"{q:g}"] = t.tolist()
        summary["P_k"][f"{q:g}"] = pk.tolist()
        handles.append(Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9))
        tag = r" ($p_c$)" if col == "k" else ""
        labels.append(rf"$p$ = {q:g}{tag}, $\Delta$ = {delta:.2f}")
    # references: product state and uniform (scrambled) pure state
    d = pauli_counts(n)
    a.plot(k[1:], 3.0 ** -k[1:], ":", color="0.4", lw=1.1)
    a.plot(k[1:], np.full(n, (2.0**n - 1) / (4.0**n - 1)), "--", color="0.4", lw=1.1)
    a.axhline(1 / 3, color="0.6", lw=0.8)
    a.text(1.0, 1 / 3 * 1.25, r"pure-state ceiling $T(1) \leq 1/3$", fontsize=7.5)
    prod = np.array([comb(n, j) for j in k[1:]]) / (2.0**n - 1)
    unif = d[1:] / (4.0**n - 1)
    b.plot(k[1:] / n, prod, ":", color="0.4", lw=1.1)
    b.plot(k[1:] / n, unif, "--", color="0.4", lw=1.1)
    handles += [Line2D([], [], color="0.4", ls=":", lw=1.1),
                Line2D([], [], color="0.4", ls="--", lw=1.1)]  # fmt: skip
    labels += [r"product state: $T = 3^{-k}$, $P \propto \binom{N}{k}$",
               r"uniform pure state: $T = 2^{-N}$, $P \propto d_k$"]  # fmt: skip
    a.set_yscale("log")
    a.set_xlabel("Pauli weight $k = |a|$")
    a.set_ylabel(r"$T(k) = \mathbb{E}_m[W_k] / d_k$")
    a.set_title(f"(a) mean $c_a^2$ per weight, N = {n}", fontsize=10.5)
    b.set_xlabel("$k / N$")
    b.set_ylabel(r"$P(k) = \mathbb{E}[W_k] / \mathbb{E}[W]$")
    b.set_title("(b) where the Fourier weight sits", fontsize=10.5)

    # (c) log-log at p_c, every N, and the fits on 1 <= k <= N / 2
    fits = {}
    cols = blues(len(data))
    for col, (nn, rr) in zip(cols, data.items(), strict=True):
        q = nearest(rr, pc)
        t, e = transfer_stats(rr[q], nn)
        kk = np.arange(1, nn + 1)
        c.errorbar(kk, t[1:], yerr=e[1:], fmt="o-", color=col, **STYLE)
        sel = kk <= nn // 2
        fits[nn] = {"p": q, **fit_tail(kk[sel], t[1:][sel])}
    big = fits[n]
    kk = np.arange(1, n // 2 + 1)
    c.plot(kk, np.exp(big["power_intercept"]) * kk ** big["power_slope"], "-",
           color="tab:orange", lw=1.2)  # fmt: skip
    c.plot(kk, np.exp(big["exp_intercept"] + big["exp_slope"] * kk), "--",
           color="tab:green", lw=1.2)  # fmt: skip
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel("Pauli weight $k$")
    c.set_ylabel("$T(k)$ at $p_c$")
    c.set_title(rf"(c) $T(k)$ at $p$ = {nearest(rows, pc):g} $\approx p_c$, log-log",
                fontsize=10.5)  # fmt: skip
    handles += [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols]
    labels += [f"N = {nn} (panel c)" for nn in data]
    handles += [Line2D([], [], color="tab:orange", lw=1.2),
                Line2D([], [], color="tab:green", ls="--", lw=1.2)]  # fmt: skip
    labels += [
        rf"$k^{{-\eta}}$, $\eta$ = {big['eta']:.2f}"
        f" (rms log {big['power_rms_log']:.2f})",
        rf"$e^{{-k/\xi}}$, $\xi$ = {big['xi']:.2f}"
        f" (rms log {big['exp_rms_log']:.2f})",
    ]
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(f"{NAME[model]}: Pauli-weight spectrum of the effect, periodic "
                 "brickwork, Z measurements, no final readout, T = 4N",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / f"spectrum_{model}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary["fits_at_pc"] = {str(nn): v for nn, v in fits.items()}
    return summary


def fss_figure(model: str, data: dict[int, dict[float, np.ndarray]]) -> dict:
    """``fss_<model>.png``: three candidate order parameters vs ``p``."""
    pc = P_C[model]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    cols = blues(len(data))
    out: dict[str, Any] = {}
    for col, (n, rows) in zip(cols, data.items(), strict=True):
        ps = np.array(sorted(rows))
        t1 = np.array([transfer_stats(rows[p], n) for p in ps])[:, :, 1]
        mk = np.array([mean_weight_stats(rows[p], n) for p in ps])
        rt = np.array([ratio_stats(rows[p], n) for p in ps])
        for ax, (y, e) in zip(axes, (t1.T, mk.T, rt.T), strict=True):
            ax.errorbar(ps, y, yerr=e, fmt="o-", color=col, **STYLE)
        out[str(n)] = {"p": ps.tolist(), "T1": t1[:, 0].tolist(),
                       "T1_err": t1[:, 1].tolist(), "mean_k_over_N": mk[:, 0].tolist(),
                       "mean_k_over_N_err": mk[:, 1].tolist(),
                       "T2_over_T1": rt[:, 0].tolist(),
                       "T2_over_T1_err": rt[:, 1].tolist()}  # fmt: skip
    # crossings of <k>/N between consecutive sizes, and a linear zoom
    curves = {
        int(n): tuple(np.array(v[key]) for key in ("p", "mean_k_over_N",
                                                   "mean_k_over_N_err"))
        for n, v in out.items()
    }  # fmt: skip
    pairs = list(zip(sorted(curves), sorted(curves)[1:], strict=False))
    cross = crossings({n: curves[n] for n in curves})
    errs = crossing_errors(curves, n_boot=400)
    out["mean_k_crossings"] = {
        f"{a}-{b}": [cross[(a, b)], errs[(a, b)]] for a, b in pairs
    }
    ins = axes[1].inset_axes([0.08, 0.08, 0.42, 0.42])
    for col, n in zip(cols, sorted(curves), strict=True):
        p, y, e = curves[n]
        m = (p >= 0.2) & (p <= 0.5)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
    ins.set_title("zoom $0.2 \\leq p \\leq 0.5$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    titles = [r"(a) $T(1)$: mean $\langle P\rangle^2$ on one site",
              r"(b) mean weight $\langle k\rangle / N$",
              r"(c) $T(2) / T(1)$: only neighbouring pairs survive"]  # fmt: skip
    ylabels = ["$T(1)$", r"$\langle k\rangle / N$", "$T(2) / T(1)$"]
    for ax, tt, yl in zip(axes, titles, ylabels, strict=True):
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("$p$")
        ax.set_ylabel(yl)
        ax.set_title(tt, fontsize=10.5)
        ax.tick_params(labelsize=9)
    axes[0].axhline(1 / 3, color="0.6", lw=0.8)
    axes[1].axhline(0.75, color="0.4", lw=1.0, ls="--")
    axes[1].axhline(0.5, color="0.4", lw=1.0, ls=":")
    handles = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols]
    labels = [f"N = {n}" for n in data]
    handles += [Line2D([], [], color="0.35", ls="--", lw=0.8),
                Line2D([], [], color="0.6", lw=0.8),
                Line2D([], [], color="0.4", ls="--", lw=1.0),
                Line2D([], [], color="0.4", ls=":", lw=1.0)]  # fmt: skip
    labels += [rf"$p_c$ = {pc} ($\Delta$, T = 4N)",
               "pure-state ceiling 1/3 (a)",
               r"uniform pure state, $\langle k\rangle/N \to 3/4$ (b)",
               r"product state, $\langle k\rangle/N \to 1/2$ (b)"]  # fmt: skip
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(f"{NAME[model]}: do the weight-resolved quantities cross at $p_c$? "
                 "No final readout, T = 4N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / f"fss_{model}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def purification_figure(model: str, data: dict[int, dict[float, np.ndarray]]) -> dict:
    """``purification_<model>.png``: ``Delta_K`` vs ``K``, per ``p`` and per ``N``."""
    pc = P_C[model]
    n = max(data)
    rows = data[n]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6))
    out: dict[str, Any] = {}
    handles, labels = [], []
    kk = np.arange(n + 1)
    for p in P_SHOW:
        q = nearest(rows, p)
        w = rows[q]
        dk = n - np.log2(np.cumsum(w, axis=1)).mean(axis=0)  # per circuit, then mean
        col = p_color(q, pc)
        a.plot(kk, dk, "o-", color=col, ms=3.2, lw=0.9)
        frac = (dk[0] - dk) / max(dk[0] - dk[-1], 1e-12)
        b.plot(kk / n, frac, "o-", color=col, ms=3.2, lw=0.9)
        out[f"{q:g}"] = dk.tolist()
        handles.append(Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9))
        labels.append(f"$p$ = {q:g}" + (r" ($p_c$)" if col == "k" else ""))
    prod = n - np.log2(np.cumsum([comb(n, j) for j in kk]))
    a.plot(kk, prod, ":", color="0.4", lw=1.1)
    b.plot(kk / n, (n - prod) / n, ":", color="0.4", lw=1.1)
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.1))
    labels.append("product state")
    a.set_xlabel("largest order kept $K$")
    a.set_ylabel(r"$\Delta_K = N - \log_2(1 + \sum_{k \leq K} W_k)$")
    a.set_title(f"(a) entropy left with the orders $k \\leq K$, N = {n}", fontsize=10.5)
    b.set_xlabel("$K / N$")
    b.set_ylabel(r"$(\Delta_0 - \Delta_K) / (\Delta_0 - \Delta)$")
    b.set_title("(b) share of the purification carried by $k \\leq K$", fontsize=10.5)
    # (c) at p_c, every N: share carried by k <= 2
    cols = blues(len(data))
    for col, (nn, rr) in zip(cols, data.items(), strict=True):
        ps = np.array(sorted(rr))
        share = []
        for p in ps:
            dk = nn - np.log2(np.cumsum(rr[p], axis=1)).mean(axis=0)
            share.append((dk[0] - dk[2]) / max(dk[0] - dk[-1], 1e-12))
        c.plot(ps, share, "o-", color=col, ms=3.2, lw=0.9)
    c.axvline(pc, color="0.35", lw=0.8, ls="--")
    c.set_xscale("log")
    c.set_xlabel("$p$")
    c.set_ylabel(r"$(\Delta_0 - \Delta_2) / (\Delta_0 - \Delta)$")
    c.set_title("(c) share of the purification carried by $k \\leq 2$", fontsize=10.5)
    handles += [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols]
    labels += [f"N = {nn} (panel c)" for nn in data]
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(f"{NAME[model]}: which Pauli orders purify the references? "
                 "No final readout, T = 4N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / f"purification_{model}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def locality_figure(
    model: str,
    weights: dict[int, dict[float, np.ndarray]],
    ranks: dict[int, dict[float, np.ndarray]],
) -> dict:
    """``locality_<model>.png``: Pauli weight against operator length."""
    pc = P_C[model]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6))
    out: dict[str, Any] = {}
    # (a) same N, same p: where the weight sits vs how long the generators are
    common = sorted(set(weights) & set(ranks))
    n = common[-1]
    handles, labels = [], []
    out["a_N"] = n
    for p in (0.05, 0.16, 0.90):
        q = nearest(weights[n], p)
        col = p_color(q, pc)
        w = weights[n][q].mean(axis=0)
        pk = w[1:] / w[1:].sum()
        rho = length_density(ranks[n][nearest(ranks[n], p)].mean(axis=0))[1:]
        x = np.arange(1, n + 1) / n
        h = n // 2  # ring: lengths beyond N / 2 mix with the complement
        a.plot(x, pk, "--", color=col, lw=1.0)
        a.plot(x[:h], rho[:h] / rho[:h].sum(), "o-", color=col, ms=3.2, lw=0.9)
        out[f"a_p{q:g}"] = {"P_k": pk.tolist(), "rho_ell": rho.tolist()}
        handles.append(Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9))
        labels.append(f"$p$ = {q:g}" + (r" ($p_c$)" if col == "k" else ""))
    handles += [Line2D([], [], color="0.3", ls="--", lw=1.0),
                Line2D([], [], color="0.3", marker="o", ms=3.2, lw=0.9)]  # fmt: skip
    labels += [r"(a) Pauli weight: $P(k) = W_k / W$",
               r"(a) generator length: $\rho(\ell) / \sum \rho$"]  # fmt: skip
    a.set_yscale("log")
    a.set_ylim(1e-4, 1.2)
    a.set_xlabel(r"$k / N$ (dashed)  or  $\ell / N \leq 1/2$ (solid)")
    a.set_ylabel("distribution")
    a.set_title(f"(a) weight is extensive, length is not (N = {n})", fontsize=10.5)

    # (b) rho(ell) at the largest N, several p
    nb = max(ranks)
    for p in P_SHOW:
        q = nearest(ranks[nb], p)
        rho = length_density(ranks[nb][q].mean(axis=0))[1 : nb // 2 + 1]
        ell = np.arange(1, nb // 2 + 1)
        m = rho > 1e-7
        b.plot(ell[m], rho[m], "o-", color=p_color(q, pc), ms=2.4, lw=0.8)
        out[f"b_p{q:g}"] = rho.tolist()
    ell = np.arange(1, nb // 2 + 1)
    b.plot(ell, 0.3 * ell**-2.0, ":", color="0.3", lw=1.2)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel(r"generator length $\ell$")
    b.set_ylabel(r"$\rho(\ell)$ per site")
    b.set_title(f"(b) length density, N = {nb}", fontsize=10.5)

    # (c) at p_c, every N, fit on 4 <= ell <= N / 4
    cols = blues(len(ranks))
    fits = {}
    for col, (nn, rr) in zip(cols, ranks.items(), strict=True):
        q = nearest(rr, pc)
        ks = rr[q]
        rho_s = length_density(ks)[:, 1 : nn // 2 + 1]
        rho = rho_s.mean(axis=0)
        err = rho_s.std(axis=0, ddof=1) / np.sqrt(len(ks))
        ell = np.arange(1, nn // 2 + 1)
        m = rho > 0
        c.errorbar(ell[m], rho[m], yerr=err[m], fmt="o-", color=col, **STYLE)
        sel = (ell >= 4) & (ell <= nn // 4) & (rho > 0)
        if sel.sum() >= 4:
            slope, icpt = np.polyfit(np.log(ell[sel]), np.log(rho[sel]), 1)
            gen = np.random.default_rng(0)  # bootstrap over circuits
            boot = []
            for _ in range(200):
                rb = rho_s[gen.integers(len(rho_s), size=len(rho_s))].mean(axis=0)
                if np.all(rb[sel] > 0):
                    boot.append(np.polyfit(np.log(ell[sel]), np.log(rb[sel]), 1)[0])
            fits[str(nn)] = {"p": q, "exponent": float(-slope),
                             "exponent_err": float(np.std(boot)),
                             "range": [4, nn // 4]}  # fmt: skip
    ell = np.arange(1, max(ranks) // 2 + 1)
    c.plot(ell, 0.3 * ell**-2.0, ":", color="0.3", lw=1.2)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel(r"generator length $\ell$")
    c.set_ylabel(r"$\rho(\ell)$ at $p_c$")
    big = fits.get(str(max(ranks)))
    if big is None:  # too few lengths for a fit (Haar, N <= 10)
        c.set_title(r"(c) $\rho(\ell)$ at $p_c$ (too short for a fit)", fontsize=10.5)
    else:
        c.set_title(rf"(c) at $p$ = {big['p']:g}: $\rho \sim \ell^{{-a}}$, "
                    rf"$a$ = {big['exponent']:.2f} ± {big['exponent_err']:.2f}"
                    f" (N = {max(ranks)}, $4 \\leq \\ell \\leq N/4$)",
                    fontsize=10.5)  # fmt: skip
    out["fits_at_pc"] = fits
    handles += [Line2D([], [], color=p_color(nearest(ranks[nb], p), pc), marker="o",
                       ms=2.4, lw=0.8) for p in P_SHOW]  # fmt: skip
    labels += [f"(b) $p$ = {nearest(ranks[nb], p):g}" for p in P_SHOW]
    handles += [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols]
    labels += [f"(c) N = {nn}" for nn in ranks]
    handles.append(Line2D([], [], color="0.3", ls=":", lw=1.2))
    labels.append(r"$\ell^{-2}$ (Li, Chen & Fisher 2019)")
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.4, labelspacing=0.6)  # fmt: skip
    fig.suptitle(f"{NAME[model]}: Pauli weight vs spatial length of the operators "
                 "of the effect, no final readout, T = 4N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / f"locality_{model}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for model in ("clifford", "haar"):
        data = load(model)
        if not data:
            continue
        summary = {
            "model": model,
            "sizes": list(data),
            "T": f"{RATIO}N",
            "spectrum": spectrum_figure(model, data),
            "fss": fss_figure(model, data),
            "purification_Delta_K": purification_figure(model, data),
        }
        ranks = load(model, "K")
        if ranks and set(ranks) & set(data):
            summary["locality"] = locality_figure(model, data, ranks)
        (OUT / f"summary_{model}.json").write_text(json.dumps(summary, indent=1))
        print(f"{model}: sizes {list(data)}")


if __name__ == "__main__":
    main()
