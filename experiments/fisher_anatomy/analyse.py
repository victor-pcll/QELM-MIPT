"""Figures and summary of issue #413: anatomy of the Fisher frame J against p.

Reads the runs of ``run.py`` (``runs/<gates>_N<N>.json``) and, for the moments
at ``N = 10``, the runs of ``experiments/born_budget`` (``--born-runs``).

- ``figures/scalars.png``: rank, trace, participation ratio, ``mu_bar``
  against ``p``; Haar and Clifford.
- ``figures/hierarchy.png``: the chain rank >= PR, ``Tr J``, ``2^(N - E Delta)``
  at each ``N``.
- ``figures/spectra.png``: eigenvalues of ``J``, ordered and as a density.
- ``figures/pauli_weight.png``: Pauli-weight structure (block traces,
  block Frobenius norms, eigenvector weights, diagonal fraction).
- ``figures/annealed.png``: circuit average ``E[J]`` against one circuit.
- ``figures/fluctuations.png``: circuit-to-circuit spread, ``Delta`` over
  records.
- ``figures/deff_lambda.png``: ``d_eff(lambda)``, ``alpha(lambda)``,
  ``lambda_1/2`` against ``mu_bar``.
- ``summary.json``: means and errors of every scalar per ``(gates, N, p)``.

    uv run python experiments/fisher_anatomy/analyse.py \
        --born-runs experiments/born_budget/runs
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.born_spectrum import (  # noqa: E402
    draw_circuit,
    effective_dimension,
)
from QELM.evaluation.fisher_anatomy import (  # noqa: E402
    draw_clifford_circuit,
    unshadowed_measurements,
)

HERE = Path(__file__).resolve().parent
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
PC = 0.17
LAMBDAS = np.logspace(-3, 2, 41)
SCALARS = (
    "tr_j",
    "tr_j2",
    "mu_bar",
    "pr",
    "diag_fraction",
    "rank_s",
    "mu_max",
    "delta_mean",
    "two_minus_delta",
    "measured",
)


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.4, 0.95, n)]


def reds(n: int) -> list[Any]:
    """``n`` shades of red for Clifford."""
    return [plt.get_cmap("Reds")(v) for v in np.linspace(0.45, 0.9, n)]


def pcolors(ps: list[float]) -> list[Any]:
    """Colour of each ``p`` (viridis, small ``p`` dark)."""
    return [plt.get_cmap("viridis")(v) for v in np.linspace(0.05, 0.9, len(ps))]


def load(runs: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """``{(gates, N): run}``."""
    out = {}
    for path in sorted(runs.glob("*_N*.json")):
        run = json.loads(path.read_text())
        out[(run["gates"], int(run["n"]))] = run
    return dict(sorted(out.items()))


def ps_of(run: dict[str, Any]) -> list[str]:
    """Keys of ``p``, increasing."""
    return sorted(run["runs"], key=float)


def mean_err(values: list[float] | np.ndarray) -> tuple[float, float]:
    """Mean and standard error over circuits."""
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def scalar(run: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``p``, mean and error over circuits of a per-circuit scalar."""
    ps = ps_of(run)
    m = np.array([mean_err([r[key] for r in run["runs"][k]]) for k in ps])
    return np.array([float(k) for k in ps]), m[:, 0], m[:, 1]


def ratio_of_means(
    run: dict[str, Any], num: str, den: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``E[num] / E[den]`` over circuits, error by the delta method."""
    ps = ps_of(run)
    out = []
    for k in ps:
        a = np.array([r[num] for r in run["runs"][k]], dtype=float)
        b = np.array([r[den] for r in run["runs"][k]], dtype=float)
        q = a.mean() / b.mean()
        d = (a - q * b) / b.mean()
        out.append((q, d.std(ddof=1) / np.sqrt(len(a))))
    o = np.array(out)
    return np.array([float(k) for k in ps]), o[:, 0], o[:, 1]


def span_rank(run: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ``rank J = D - 1`` (``N <= 6``)."""
    ps = ps_of(run)
    m = np.array([mean_err([r["span_dim"] - 1 for r in run["runs"][k]]) for k in ps])
    return np.array([float(k) for k in ps]), m[:, 0], m[:, 1]


def strings_per_weight(n: int) -> np.ndarray:
    """Number of strings of each weight ``w = 0..N`` (``C(N, w) 3^w``)."""
    return np.array([comb(n, w) * 3**w for w in range(n + 1)], dtype=float)


# ---------------------------------------------------------------------------
# Figure: scalars against p
# ---------------------------------------------------------------------------


def figure_scalars(
    data: dict[tuple[str, int], dict[str, Any]],
    born: dict[int, dict[str, Any]],
    out: Path,
) -> None:
    """Rank, trace, PR and ``mu_bar`` against ``p``, Haar and Clifford."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    cliff = {n: r for (g, n), r in data.items() if g == "clifford"}
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.4))
    hb, cr = blues(len(haar) + 1), reds(max(len(cliff), 1))
    for i, (n, run) in enumerate(haar.items()):
        dim = 4**n - 1
        col = hb[i]
        if "span_dim" in run["runs"][ps_of(run)[0]][0]:
            p, m, e = span_rank(run)
            ax[0, 0].errorbar(
                p, m / dim, e / dim, fmt="o-", color=col, label=f"Haar N={n}", **STYLE
            )
        p, m, e = scalar(run, "rank_s")
        ax[0, 0].errorbar(
            p,
            m / dim,
            e / dim,
            fmt="s--",
            color=col,
            mfc="none",
            label=f"rank $J_S$ N={n} (S={run['records']})",
            **STYLE,
        )
        p, m, e = scalar(run, "tr_j")
        ax[0, 1].errorbar(
            p,
            m / (2**n - 1),
            e / (2**n - 1),
            fmt="o-",
            color=col,
            label=f"N={n}",
            **STYLE,
        )
        p, m, e = ratio_of_means(run, "tr_j2", "tr_j")
        ax[1, 1].errorbar(p, m, e, fmt="o-", color=col, label=f"N={n}", **STYLE)
        p, m, e = scalar(run, "pr")
        ax[1, 0].errorbar(
            p, m / dim, e / dim, fmt="o-", color=col, label=f"N={n}", **STYLE
        )
    if 10 in born:
        run = born[10]
        ps = ps_of(run)
        tr = np.array([np.mean([r["tr_j"] for r in run["runs"][k]]) for k in ps])
        tr2 = np.array([np.mean([r["tr_j2"] for r in run["runs"][k]]) for k in ps])
        pr = np.array(
            [np.mean([r["tr_j"] ** 2 / r["tr_j2"] for r in run["runs"][k]]) for k in ps]
        )
        pv = [float(k) for k in ps]
        col = hb[-1]
        lab = "N=10 (#407, S=128)"
        ax[0, 1].plot(pv, tr / (2**10 - 1), "^:", color=col, label=lab, ms=3.5, lw=0.9)
        ax[1, 1].plot(pv, tr2 / tr, "^:", color=col, label=lab, ms=3.5, lw=0.9)
        ax[1, 0].plot(pv, pr / (4**10 - 1), "^:", color=col, label=lab, ms=3.5, lw=0.9)
    for i, (n, run) in enumerate(cliff.items()):
        col = cr[i]
        p, m, e = span_rank(run)
        ax[0, 0].errorbar(
            p,
            m / (4**n - 1),
            e / (4**n - 1),
            fmt="d-",
            color=col,
            label=f"Clifford N={n}",
            **STYLE,
        )
        p, m, e = scalar(run, "tr_j")
        ax[0, 1].errorbar(
            p,
            m / (2**n - 1),
            e / (2**n - 1),
            fmt="d-",
            color=col,
            label=f"Clifford N={n}",
            **STYLE,
        )
        p, m, e = ratio_of_means(run, "tr_j2", "tr_j")
        ax[1, 1].errorbar(
            p, m, e, fmt="d-", color=col, label=f"Clifford N={n}", **STYLE
        )
    ax[0, 0].set(yscale="log", ylabel=r"rank $J$ / $(4^N-1)$", title="(a) rank")
    ax[0, 1].set(ylabel=r"Tr $J$ / $(2^N-1)$ = E[W] / $(2^N-1)$", title="(b) trace")
    ax[1, 0].set(
        yscale="log",
        ylabel=r"PR / $(4^N-1)$,  PR = (Tr $J$)$^2$ / Tr $J^2$",
        title="(c) participation ratio",
    )
    ax[1, 1].set(
        yscale="log",
        ylabel=r"$\bar\mu$ = E[Tr $J^2$] / E[Tr $J$]",
        title=r"(d) typical eigenvalue $\bar\mu$",
    )
    for a in ax.ravel():
        a.axvline(PC, color="0.6", lw=0.7, ls=":")
        a.set_xlabel("p")
        a.legend(fontsize=6.5, frameon=False)
    fig.suptitle(
        "Fisher frame J of one record: Haar (blue) and Clifford (red), T = 4N, "
        "no final readout",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "scalars.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_hierarchy(data: dict[tuple[str, int], dict[str, Any]], out: Path) -> None:
    """Counts of directions: rank, PR, ``Tr J / mu_max``, ``2^(N - E Delta) - 1``."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    fig, ax = plt.subplots(1, len(haar), figsize=(3.6 * len(haar), 3.4), squeeze=False)
    for a, (n, run) in zip(ax[0], haar.items(), strict=True):
        if "span_dim" in run["runs"][ps_of(run)[0]][0]:
            p, m, e = span_rank(run)
            a.errorbar(
                p, m, e, fmt="o-", color="k", label="rank J = D - 1 (exact)", **STYLE
            )
        p, m, e = scalar(run, "rank_s")
        a.errorbar(
            p, m, e, fmt="s--", color="0.5", mfc="none", label="rank $J_S$", **STYLE
        )
        p, m, e = scalar(run, "pr")
        a.errorbar(p, m, e, fmt="o-", color="C0", label="PR", **STYLE)
        p, m, e = scalar(run, "tr_j")
        a.errorbar(p, m, e, fmt="o-", color="C2", label="Tr J = E[W]", **STYLE)
        p, d, _ = scalar(run, "delta_mean")
        a.plot(
            p,
            2 ** (n - d) - 1,
            "v:",
            color="C3",
            ms=3.5,
            lw=0.9,
            label=r"$2^{N-E[\Delta]}-1$",
        )
        a.axhline(2**n - 1, color="0.7", lw=0.7, ls="--")
        a.axhline(4**n - 1, color="0.7", lw=0.7, ls="-.")
        a.axvline(PC, color="0.6", lw=0.7, ls=":")
        a.set(yscale="log", xlabel="p", title=f"Haar N={n}")
        a.legend(fontsize=6.5, frameon=False)
    ax[0, 0].set_ylabel("number of directions")
    fig.suptitle(
        r"rank $\geq$ PR $\geq$ Tr J (dashed: $2^N-1$, dash-dot: $4^N-1$); "
        r"Clifford: all four equal",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "hierarchy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------


def mean_spectrum(run: dict[str, Any], key: str) -> np.ndarray:
    """Rank-ordered spectrum averaged over circuits (``mu_k`` at fixed ``k``)."""
    rows = [np.array(r["mu"]) for r in run["runs"][key]]
    size = min(len(x) for x in rows)
    return np.mean([x[:size] for x in rows], axis=0)


def figure_spectra(data: dict[tuple[str, int], dict[str, Any]], out: Path) -> None:
    """Ordered spectra, eigenvalue densities, sizes at ``p_c``, Clifford."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    n_main = 6 if 6 in haar else max(haar)
    run = haar[n_main]
    ps = ps_of(run)
    shown = [k for k in ps if float(k) in (0.04, 0.08, 0.12, 0.17, 0.22, 0.30, 0.40)]
    cols = pcolors(shown)
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.4))
    for col, k in zip(cols, shown, strict=True):
        mu = mean_spectrum(run, k)
        mu = mu[mu > 1e-12]
        ax[0, 0].plot(
            np.arange(1, mu.size + 1), mu, color=col, lw=1.0, label=f"p={float(k):.2f}"
        )
        allmu = np.concatenate([np.array(r["mu"]) for r in run["runs"][k]])
        allmu = allmu[allmu > 1e-10]
        bins = np.linspace(-6, 0.5, 66)
        h, edges = np.histogram(np.log10(allmu), bins=bins)
        h = h / len(run["runs"][k])
        ax[0, 1].step(edges[1:], h, color=col, lw=1.0, label=f"p={float(k):.2f}")
    for j in range(1, 2 * n_main):
        ax[0, 0].axvline(2**j, color="0.85", lw=0.6, zorder=0)
    ax[0, 0].set(
        xscale="log",
        yscale="log",
        xlabel="k (rank order)",
        ylabel=r"$\mu_k$ (mean over circuits)",
        title=f"(a) ordered spectrum of $J_S$, Haar N={n_main} (grey: k = $2^j$)",
    )
    ax[0, 1].set(
        xlabel=r"$\log_{10}\mu$",
        ylabel="eigenvalues per circuit and bin",
        title=f"(b) density of eigenvalues, Haar N={n_main}",
    )
    hb = blues(len(haar))
    for col, (n, r) in zip(hb, haar.items(), strict=True):
        key = min(ps_of(r), key=lambda x: abs(float(x) - PC))
        mu = mean_spectrum(r, key)
        mu = mu[mu > 1e-12]
        x = np.arange(1, mu.size + 1) / (2**n)
        ax[1, 0].plot(
            x,
            mu,
            color=col,
            lw=1.1,
            label=f"N={n}, p={float(key):.2f}, S={r['records']}",
        )
    ax[1, 0].set(
        xscale="log",
        yscale="log",
        xlabel=r"k / $2^N$",
        ylabel=r"$\mu_k$",
        title=r"(c) sizes near $p_c$",
    )
    cl = data.get(("clifford", 6)) or data.get(("clifford", 4))
    if cl is not None:
        key = min(ps_of(cl), key=lambda x: abs(float(x) - PC))
        r0 = cl["runs"][key][0]
        mu = np.array(r0["mu"])
        ax[1, 1].plot(
            np.arange(1, mu.size + 1),
            mu,
            "-",
            color="C3",
            lw=1.0,
            label=f"Clifford N={cl['n']}, one circuit (S={cl['records']})",
        )
        ax[1, 1].axvline(r0["span_dim"] - 1, color="C3", lw=0.7, ls=":")
        hk = min(ps_of(haar[cl["n"]]), key=lambda x: abs(float(x) - PC))
        h0 = haar[cl["n"]]["runs"][hk][0]
        mu = np.array(h0["mu"])
        ax[1, 1].plot(
            np.arange(1, mu.size + 1),
            mu,
            "-",
            color="C0",
            lw=1.0,
            label=f"Haar N={cl['n']}, one circuit",
        )
        ax[1, 1].axvline(h0["span_dim"] - 1, color="C0", lw=0.7, ls=":")
        ax[1, 1].set(
            xscale="log",
            yscale="log",
            ylim=(1e-5, 3),
            xlabel="k",
            ylabel=r"$\mu_k$",
            title=f"(d) Clifford projector vs Haar, p={float(key):.2f} (dotted: D-1)",
        )
    for a in ax.ravel():
        a.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "spectra.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pauli-weight structure
# ---------------------------------------------------------------------------


def block_fractions(run: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean over circuits of ``block_trace / Tr J`` and ``block_frob / Tr J^2``."""
    bt = np.mean(
        [np.array(r["block_trace"]) / r["tr_j"] for r in run["runs"][key]], axis=0
    )
    bf = np.mean(
        [np.array(r["block_frob"]) / r["tr_j2"] for r in run["runs"][key]], axis=0
    )
    return bt, bf


def figure_pauli_weight(data: dict[tuple[str, int], dict[str, Any]], out: Path) -> None:
    """Block traces by weight, block Frobenius map, eigenvector weights."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    n_main = 6 if 6 in haar else max(haar)
    run = haar[n_main]
    ps = ps_of(run)
    n = n_main
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6))
    frac = np.array([block_fractions(run, k)[0] for k in ps])
    pv = [float(k) for k in ps]
    wc = [plt.get_cmap("plasma")(v) for v in np.linspace(0.05, 0.85, n)]
    ref = strings_per_weight(n)[1:] / (4**n - 1)
    for w in range(1, n + 1):
        ax[0, 0].plot(
            pv, frac[:, w], "o-", color=wc[w - 1], ms=3, lw=0.9, label=f"|a|={w}"
        )
        ax[0, 0].axhline(ref[w - 1], color=wc[w - 1], lw=0.6, ls=":")
    ax[0, 0].set(
        yscale="log",
        xlabel="p",
        ylabel=r"$\sum_{|a|=w} J_{aa}$ / Tr J",
        title=f"(a) trace by Pauli weight, N={n} (dotted: share of strings)",
    )
    for j, kp in enumerate((0.04, PC, 0.40)):
        key = min(ps, key=lambda x: abs(float(x) - kp))
        _, bf = block_fractions(run, key)
        a = ax[0, 1] if j == 1 else None
        if a is None:
            continue
        im = a.imshow(
            np.log10(np.clip(bf[1:, 1:], 1e-6, None)),
            cmap="magma",
            vmin=-4,
            vmax=0,
            origin="lower",
            extent=(0.5, n + 0.5, 0.5, n + 0.5),
        )
        a.set(
            xlabel="|b|",
            ylabel="|a|",
            title=rf"(b) $\log_{{10}}\|J_{{ww'}}\|_F^2$/Tr$J^2$, p={float(key):.2f}",
        )
        fig.colorbar(im, ax=a, shrink=0.8)
    # Diagonal-block share and diagonal fraction against p, every N.
    hb = blues(len(haar))
    for col, (nn, r) in zip(hb, haar.items(), strict=True):
        pk = ps_of(r)
        diag_blocks = [
            np.mean(
                [np.trace(np.array(x["block_frob"])) / x["tr_j2"] for x in r["runs"][k]]
            )
            for k in pk
        ]
        p, m, e = scalar(r, "diag_fraction")
        ax[0, 2].errorbar(
            p,
            m,
            e,
            fmt="o-",
            color=col,
            label=rf"$\sum_a J_{{aa}}^2$/Tr$J^2$, N={nn}",
            **STYLE,
        )
        ax[0, 2].plot(
            [float(k) for k in pk],
            diag_blocks,
            "s--",
            color=col,
            mfc="none",
            ms=3,
            lw=0.8,
            label=rf"$\sum_w\|J_{{ww}}\|^2$/Tr$J^2$, N={nn}",
        )
    ax[0, 2].set(
        yscale="log",
        xlabel="p",
        ylabel="fraction of Tr $J^2$",
        title="(c) how diagonal is J (Pauli basis)",
    )
    # Eigenvector weights.
    shown = [k for k in ps if float(k) in (0.04, 0.12, 0.17, 0.25, 0.40)]
    for col, k in zip(pcolors(shown), shown, strict=True):
        rows = [np.array(r["eig_mean_weight"]) for r in run["runs"][k]]
        ranks = [int(r["rank_s"]) for r in run["runs"][k]]
        size = int(np.median(ranks))  # k kept while half the circuits have it
        pad = np.full((len(rows), size), np.nan)
        for i, (x, rk) in enumerate(zip(rows, ranks, strict=True)):
            pad[i, : min(rk, size)] = x[: min(rk, size)]
        mw = np.nanmean(pad, axis=0)
        ax[1, 0].plot(
            np.arange(1, size + 1), mw, color=col, lw=1.0, label=f"p={float(k):.2f}"
        )
    ax[1, 0].axhline(0.75 * n, color="0.5", lw=0.7, ls=":")
    ax[1, 0].set(
        xscale="log",
        xlabel="k (rank order)",
        ylabel=r"mean Pauli weight of $v_k$",
        title=f"(d) eigenvectors: weight vs rank, N={n} (dotted: 3N/4)",
    )
    key = min(ps, key=lambda x: abs(float(x) - PC))
    content = np.mean(
        [np.array(r["eig_weight_content"]) for r in run["runs"][key]], axis=0
    )
    im = ax[1, 1].imshow(
        content[:, 1:].T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        extent=(0.5, content.shape[0] + 0.5, 0.5, n + 0.5),
    )
    ax[1, 1].set(
        xlabel="k (leading eigenvectors)",
        ylabel="Pauli weight w",
        title=f"(e) weight content of the top eigenvectors, p={float(key):.2f}",
    )
    fig.colorbar(im, ax=ax[1, 1], shrink=0.8)
    # Mean weight of the trace against p, every N, normalised by N.
    for col, (nn, r) in zip(hb, haar.items(), strict=True):
        pk = ps_of(r)
        mw = [
            np.mean(
                [
                    np.dot(np.arange(nn + 1), x["block_trace"]) / x["tr_j"]
                    for x in r["runs"][k]
                ]
            )
            for k in pk
        ]
        ax[1, 2].plot(
            [float(k) for k in pk],
            np.array(mw) / nn,
            "o-",
            color=col,
            ms=3,
            lw=0.9,
            label=f"Haar N={nn}",
        )
    for (g, nn), r in data.items():
        if g != "clifford":
            continue
        pk = ps_of(r)
        mw = [
            np.mean(
                [
                    np.dot(np.arange(nn + 1), x["block_trace"]) / x["tr_j"]
                    for x in r["runs"][k]
                ]
            )
            for k in pk
        ]
        ax[1, 2].plot(
            [float(k) for k in pk],
            np.array(mw) / nn,
            "d--",
            color="C3",
            alpha=0.5 + 0.08 * nn,
            ms=3,
            lw=0.9,
            label=f"Clifford N={nn}",
        )
    ax[1, 2].axhline(0.75, color="0.5", lw=0.7, ls=":")
    ax[1, 2].set(
        xlabel="p",
        ylabel=r"$\langle |a| \rangle_J$ / N",
        title="(f) mean weight carried by Tr J (dotted: uniform 3/4)",
    )
    for a in (ax[0, 0], ax[0, 2], ax[1, 0], ax[1, 2]):
        a.legend(fontsize=6, frameon=False)
    for a in (ax[0, 0], ax[0, 2], ax[1, 2]):
        a.axvline(PC, color="0.6", lw=0.7, ls=":")
    fig.tight_layout()
    fig.savefig(out / "pauli_weight.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Annealed against quenched
# ---------------------------------------------------------------------------


def figure_annealed(
    data: dict[tuple[str, int], dict[str, Any]], out: Path
) -> dict[str, Any]:
    """``E[J]`` (diagonal) against one circuit's ``J`` (not diagonal)."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    hb = blues(len(haar))
    res: dict[str, Any] = {}
    for col, (n, run) in zip(hb, haar.items(), strict=True):
        ps = ps_of(run)
        pv = [float(k) for k in ps]
        if run.get("annealed"):
            off = [
                run["annealed"][k]["off_frob2"]
                / (run["annealed"][k]["off_frob2"] + run["annealed"][k]["diag_frob2"])
                for k in ps
            ]
            # Pure averaging noise: the off-diagonal part of one circuit,
            # divided by the number of circuits (independent circuits).
            noise = []
            for k in ps:
                rs = run["runs"][k]
                q = np.mean([(1 - r["diag_fraction"]) * r["tr_j2"] for r in rs])
                q /= len(rs)
                noise.append(q / (q + run["annealed"][k]["diag_frob2"]))
            ax[0].plot(pv, noise, ":", color=col, lw=1.2, label=f"noise 1/C, N={n}")
            ax[0].plot(
                pv,
                off,
                "o-",
                color=col,
                ms=3,
                lw=0.9,
                label=f"E[J], N={n} ({len(run['runs'][ps[0]])} circuits)",
            )
            # PR of E[J] (its diagonal: E[J] is diagonal) against one circuit.
            pr_ann = []
            for k in ps:
                d = np.array(run["diag_mean"][k])
                pr_ann.append(d.sum() ** 2 / np.sum(d**2))
            p, m, e = scalar(run, "pr")
            ax[2].errorbar(
                p,
                m / (4**n - 1),
                e / (4**n - 1),
                fmt="o-",
                color=col,
                label=f"one circuit, N={n}",
                **STYLE,
            )
            ax[2].plot(
                pv,
                np.array(pr_ann) / (4**n - 1),
                "s--",
                color=col,
                mfc="none",
                ms=3,
                lw=0.8,
                label=f"E[J] (diagonal), N={n}",
            )
            res[f"N{n}"] = {
                "p": pv,
                "off_fraction_annealed": off,
                "pr_annealed": pr_ann,
            }
        p, m, e = scalar(run, "diag_fraction")
        ax[0].errorbar(
            p,
            1 - m,
            e,
            fmt="s--",
            color=col,
            mfc="none",
            label=f"one circuit, N={n}",
            **STYLE,
        )
    ax[0].set(
        yscale="log",
        xlabel="p",
        ylabel=r"off-diagonal share of $\|J\|_F^2$",
        title="(a) E[J] is diagonal, one circuit is not",
    )
    # Diagonal of E[J] against the number of first-layer pairs touched.
    n_main = 6 if 6 in haar else max(haar)
    run = haar[n_main]
    ps = ps_of(run)
    pairs = _pair_count(n_main)
    shown = [k for k in ps if float(k) in (0.04, 0.12, 0.17, 0.25, 0.40)]
    for col, k in zip(pcolors(shown), shown, strict=True):
        d = np.array(run["diag_mean"][k])
        ks = np.arange(1, n_main // 2 + 1)
        m = [d[pairs == q].mean() for q in ks]
        s = [d[pairs == q].std() for q in ks]
        ax[1].errorbar(
            ks, m, s, fmt="o-", color=col, label=f"p={float(k):.2f}", **STYLE
        )
    ax[1].set(
        yscale="log",
        xlabel="first-layer pairs touched by a",
        ylabel=r"$E[J]_{aa}$ (bar: spread within the class)",
        title=f"(b) diagonal of E[J], N={n_main}",
    )
    ax[2].set(
        yscale="log",
        xlabel="p",
        ylabel=r"PR / $(4^N-1)$",
        title="(c) participation ratio: E[J] vs one circuit",
    )
    for a in ax:
        a.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "annealed.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return res


def _pair_count(n: int) -> np.ndarray:
    digits = np.indices((4,) * n).reshape(n, -1) != 0
    k = np.zeros(4**n, dtype=int)
    for q in range(n // 2):
        k += (digits[2 * q] | digits[2 * q + 1]).astype(int)
    return k[1:]


# ---------------------------------------------------------------------------
# Fluctuations
# ---------------------------------------------------------------------------


def figure_fluctuations(data: dict[tuple[str, int], dict[str, Any]], out: Path) -> None:
    """Spread over circuits of the scalars and of ``Delta`` over records."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.2))
    hb = blues(len(haar))
    for col, (n, run) in zip(hb, haar.items(), strict=True):
        ps = ps_of(run)
        pv = [float(k) for k in ps]
        for key, mk in (("tr_j", "o-"), ("tr_j2", "s--"), ("pr", "^:")):
            cv = [
                np.std([r[key] for r in run["runs"][k]], ddof=1)
                / np.mean([r[key] for r in run["runs"][k]])
                for k in ps
            ]
            ax[0, 0].plot(
                pv,
                cv,
                mk,
                color=col,
                ms=3,
                lw=0.9,
                label=f"{key}, N={n}" if True else None,
            )
        if "span_dim" in run["runs"][ps[0]][0]:
            cv = [
                np.std(np.log2([r["span_dim"] for r in run["runs"][k]]), ddof=1)
                for k in ps
            ]
            ax[0, 1].plot(
                pv, cv, "o-", color=col, ms=3, lw=0.9, label=rf"std $\log_2 D$, N={n}"
            )
    ax[0, 0].set(
        yscale="log",
        xlabel="p",
        ylabel="std / mean over circuits",
        title="(a) circuit-to-circuit spread",
    )
    ax[0, 1].set(
        xlabel="p",
        ylabel=r"std over circuits of $\log_2 D$ (bits)",
        title="(b) spread of the exact rank",
    )
    n_main = 6 if 6 in haar else max(haar)
    run = haar[n_main]
    key = min(ps_of(run), key=lambda x: abs(float(x) - PC))
    rs = run["runs"][key]
    ax[1, 0].scatter(
        [r["measured"] for r in rs],
        [r["tr_j"] for r in rs],
        s=12,
        c=[np.log2(r.get("span_dim", 1)) for r in rs],
        cmap="viridis",
    )
    ax[1, 0].set(
        xlabel="number of measurements in the circuit",
        ylabel="Tr J = E[W]",
        title=rf"(c) N={n_main}, p={float(key):.2f} (colour: $\log_2 D$)",
    )
    ps = ps_of(run)
    shown = [k for k in ps if float(k) in (0.04, 0.12, 0.17, 0.25, 0.40)]
    for col, k in zip(pcolors(shown), shown, strict=True):
        h = np.sum([r["delta_hist"] for r in run["runs"][k]], axis=0).astype(float)
        edges = np.linspace(0, n_main, len(h) + 1)
        ax[1, 1].step(
            edges[1:], h / h.sum(), color=col, lw=1.0, label=f"p={float(k):.2f}"
        )
    ax[1, 1].set(
        xlabel=r"$\Delta(m) = N - \log_2(1 + W(m))$",
        ylabel="share of records",
        yscale="log",
        title=rf"(d) $\Delta$ over Born records, N={n_main}",
    )
    for a in ax.ravel():
        a.legend(fontsize=6, frameon=False)
    for a in (ax[0, 0], ax[0, 1]):
        a.axvline(PC, color="0.6", lw=0.7, ls=":")
    fig.tight_layout()
    fig.savefig(out / "fluctuations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# d_eff(lambda) and alpha(lambda)
# ---------------------------------------------------------------------------


def deff_stats(run: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean ``d_eff(lambda)`` over circuits and ``alpha = -dln d / dln lambda``."""
    d = np.mean(
        [effective_dimension(np.array(r["mu"]), LAMBDAS) for r in run["runs"][key]],
        axis=0,
    )
    alpha = -np.gradient(np.log(d), np.log(LAMBDAS))
    return d, alpha


def half_lambda(alpha: np.ndarray) -> float | None:
    """``lambda`` where ``alpha`` crosses 1/2 (log interpolation)."""
    idx = np.flatnonzero((alpha[:-1] < 0.5) & (alpha[1:] >= 0.5))
    if idx.size == 0:
        return None
    i = int(idx[0])
    t = (0.5 - alpha[i]) / (alpha[i + 1] - alpha[i])
    return float(np.exp(np.log(LAMBDAS[i]) + t * np.log(LAMBDAS[i + 1] / LAMBDAS[i])))


def figure_deff(
    data: dict[tuple[str, int], dict[str, Any]], out: Path
) -> dict[str, Any]:
    """``d_eff(lambda)``, ``alpha(lambda)``, ``lambda_1/2`` against ``mu_bar``."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    n_main = 6 if 6 in haar else max(haar)
    run = haar[n_main]
    ps = ps_of(run)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    shown = [k for k in ps if float(k) in (0.04, 0.08, 0.12, 0.17, 0.22, 0.30, 0.40)]
    for col, k in zip(pcolors(shown), shown, strict=True):
        d, alpha = deff_stats(run, k)
        ax[0].plot(
            LAMBDAS, d / (4**n_main - 1), color=col, lw=1.0, label=f"p={float(k):.2f}"
        )
        ax[1].plot(LAMBDAS, alpha, color=col, lw=1.0, label=f"p={float(k):.2f}")
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel=r"$\lambda$",
        ylabel=r"E[$d_{\rm eff}(\lambda)$] / $(4^N-1)$",
        title=f"(a) Haar N={n_main}, S={run['records']}",
    )
    ax[1].axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax[1].set(
        xscale="log",
        xlabel=r"$\lambda$",
        ylabel=r"$\alpha = -d\ln d_{\rm eff}/d\ln\lambda$",
        title="(b) rank (0) to trace (1) crossover",
    )
    res: dict[str, Any] = {}
    hb = blues(len(haar))
    for col, (n, r) in zip(hb, haar.items(), strict=True):
        pk = ps_of(r)
        lam_half, mubar = [], []
        for k in pk:
            _, alpha = deff_stats(r, k)
            lam_half.append(half_lambda(alpha))
            tr = np.mean([x["tr_j"] for x in r["runs"][k]])
            tr2 = np.mean([x["tr_j2"] for x in r["runs"][k]])
            mubar.append(tr2 / tr)
        pv = np.array([float(k) for k in pk])
        ok = np.array([v is not None for v in lam_half])
        ax[2].plot(pv, mubar, "o-", color=col, ms=3, lw=0.9, label=rf"$\bar\mu$, N={n}")
        ax[2].plot(
            pv[ok],
            [v for v in lam_half if v is not None],
            "s--",
            color=col,
            mfc="none",
            ms=3.5,
            lw=0.8,
            label=rf"$\lambda_{{1/2}}$, N={n}",
        )
        res[f"N{n}"] = {"p": pv.tolist(), "mu_bar": mubar, "lambda_half": lam_half}
    ax[2].axvline(PC, color="0.6", lw=0.7, ls=":")
    ax[2].set(
        yscale="log",
        xlabel="p",
        ylabel=r"$\lambda$",
        title=r"(c) $\lambda_{1/2}$ ($\alpha$ = 1/2) and $\bar\mu$",
    )
    for a in ax:
        a.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "deff_lambda.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# Exactly learned core (eigenvalues at 1)
# ---------------------------------------------------------------------------


def core_counts(run: dict[str, Any]) -> dict[str, list[tuple[int, int, float]]]:
    """Per circuit: ``k`` unshadowed, eigenvalues above 0.9, ``Tr J``.

    The masks are drawn again from the seeds of ``run.py`` (same draw order).
    """
    n, depth, seed = int(run["n"]), int(run["depth"]), int(run["seed"])
    draw = draw_circuit if run["gates"] == "haar" else draw_clifford_circuit
    out = {}
    for k in ps_of(run):
        rows = []
        for i, r in enumerate(run["runs"][k]):
            rng = np.random.default_rng([seed, n, round(float(k) * 10_000), i])
            mask = draw(n, float(k), depth, rng).mask
            assert int(mask.sum()) == r["measured"]
            mu = np.array(r["mu"])
            rows.append(
                (unshadowed_measurements(mask), int(np.sum(mu > 0.9)), r["tr_j"])
            )
        out[k] = rows
    return out


def figure_core(
    data: dict[tuple[str, int], dict[str, Any]], out: Path
) -> dict[str, Any]:
    """Eigenvalues at 1: ``2^k - 1`` from the unshadowed measurements."""
    haar = {n: r for (g, n), r in data.items() if g == "haar"}
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
    res: dict[str, Any] = {}
    for col, (n, run) in zip(blues(len(haar)), haar.items(), strict=True):
        cc = core_counts(run)
        pv = [float(k) for k in cc]
        n09 = [np.mean([r[1] for r in cc[k]]) for k in cc]
        pred = [np.mean([2 ** r[0] - 1 for r in cc[k]]) for k in cc]
        share = [np.mean([r[1] / r[2] for r in cc[k]]) for k in cc]
        match = [np.mean([r[1] == 2 ** r[0] - 1 for r in cc[k]]) for k in cc]
        ax[0].plot(pv, n09, "o-", color=col, ms=3, lw=0.9, label=rf"#$\mu>0.9$, N={n}")
        ax[0].plot(
            pv,
            pred,
            "s--",
            color=col,
            mfc="none",
            ms=3.5,
            lw=0.8,
            label=rf"$2^k-1$, N={n}",
        )
        ax[1].plot(pv, share, "o-", color=col, ms=3, lw=0.9, label=f"N={n}")
        res[f"N{n}"] = {
            "p": pv,
            "n_above_09": n09,
            "two_k_minus_1": pred,
            "share_of_trace": share,
            "exact_match_fraction": match,
        }
    ax[0].set(
        yscale="log",
        xlabel="p",
        ylabel="eigenvalues of J at 1",
        title="(a) exactly learned core vs unshadowed measurements",
    )
    ax[1].set(
        xlabel="p",
        ylabel=r"#$\mu>0.9$ / Tr J",
        title="(b) share of Tr J carried by the core",
    )
    for a in ax:
        a.axvline(PC, color="0.6", lw=0.7, ls=":")
        a.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "core.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summary(data: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """Means and errors of every scalar per ``(gates, N, p)``."""
    out: dict[str, Any] = {}
    for (g, n), run in data.items():
        rows = {}
        for k in ps_of(run):
            rs = run["runs"][k]
            row: dict[str, Any] = {"circuits": len(rs)}
            for key in SCALARS:
                row[key] = mean_err([r[key] for r in rs])
            if "span_dim" in rs[0]:
                row["rank_exact"] = mean_err([r["span_dim"] - 1 for r in rs])
                row["log2_span"] = mean_err([np.log2(r["span_dim"]) for r in rs])
                row["rank_s_over_exact"] = float(
                    np.mean([r["rank_s"] / max(r["span_dim"] - 1, 1) for r in rs])
                )
            tr = np.array([r["tr_j"] for r in rs])
            tr2 = np.array([r["tr_j2"] for r in rs])
            row["mu_bar_of_means"] = float(tr2.mean() / tr.mean())
            row["block_trace_fraction"] = np.mean(
                [np.array(r["block_trace"]) / r["tr_j"] for r in rs], axis=0
            ).tolist()
            row["s_limited"] = bool(
                np.mean([r["rank_s"] for r in rs])
                >= 0.9 * min(run["records"], 4**n - 1)
            )
            if run.get("annealed", {}).get(k):
                a = run["annealed"][k]
                row["annealed_off_fraction"] = a["off_frob2"] / (
                    a["off_frob2"] + a["diag_frob2"]
                )
            rows[k] = row
        out[f"{g}_N{n}"] = {"records": run["records"], "depth": run["depth"], "p": rows}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--born-runs", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.runs)
    born: dict[int, dict[str, Any]] = {}
    if args.born_runs is not None:
        path = args.born_runs / "haar_N10.json"
        if path.exists():
            born[10] = json.loads(path.read_text())
    figure_scalars(data, born, args.out)
    figure_hierarchy(data, args.out)
    figure_spectra(data, args.out)
    figure_pauli_weight(data, args.out)
    extra = {
        "annealed": figure_annealed(data, args.out),
        "deff": figure_deff(data, args.out),
        "core": figure_core(data, args.out),
    }
    figure_fluctuations(data, args.out)
    res = {"summary": summary(data), **extra}
    (HERE / "summary.json").write_text(json.dumps(res, indent=1))
    print("done")


if __name__ == "__main__":
    main()
