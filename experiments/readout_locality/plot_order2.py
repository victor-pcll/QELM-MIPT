#!/usr/bin/env python3
"""Figures of the order-1 vs order-2 readout study (issue #394).

Reads the exact Clifford histograms ``locality_N<N>.npz`` (``run.py``,
periodic brickwork of #337) and the span terms ``order2_N<N>.npz``
(``order2.py``, open brickwork, Haar and Clifford on the same masks), and
writes:

- ``order2_budget_clifford.png``: the population budget against ``p``,
  stacked (``R^2(1)``, order-2 gain ``R^2(2) - R^2(1)``, ``E_readout(2)``,
  ``E_circuit``), Clifford ``N = 6 .. 12``, flat and iid priors;
- ``order2_budget_haar.png``: the same for Haar and Clifford at ``N = 4, 6``
  on the same masks;
- ``order2_vs_p.png``: ``E_readout(1)`` and ``E_readout(2)`` against ``p``
  (absolute, relative to ``1 - E_circuit``), and the share of the
  transmitted information that only order 2 reads;
- ``order2_local.png``: the same budget for single-string targets of support
  1 and 2 (Clifford, exact);
- ``r2_priors.png``: ``R^2_flat`` and ``R^2_iid`` of the full record and of
  order 2 against ``p``;
- ``order2_single_strings.png``: distribution over single-string targets of
  the order-2 ``R^2`` and of the share of the transmitted part it reads,
  Haar against Clifford at ``N = 4`` (computed here, a few seconds).

``summary_order2.json`` holds every curve drawn.

Usage::

    uv run python experiments/readout_locality/plot_order2.py \
        --data outputs/readout_locality --out experiments/readout_locality/figures
"""

from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation import fourier_framework as ff  # noqa: E402
from QELM.evaluation import low_order_readout as lo  # noqa: E402
from QELM.evaluation import r2_budget as rb  # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e1e0d9"
SIZE_COLORS = {
    4: "#6250d6",
    6: "#2a78d6",
    8: "#1baf7a",
    10: "#eda100",
    12: "#eb6834",
}
BAND_COLORS = ["#2a78d6", "#1baf7a", "#eda100"]
BAND_NAMES = ["R²(1) / R²(∞)", "(R²(2) − R²(1)) / R²(∞)", "E_readout(2) / R²(∞)"]
P_C = {"clifford": 0.161, "haar": 0.168}  # #346 (Delta) and #348


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def mark_pc(ax: plt.Axes, kind: str = "clifford") -> None:
    ax.axvline(P_C[kind], color=MUTED, lw=0.7, ls=":", zorder=0)


def mean_sem(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.nanmean(x, axis=0)
    n = np.sum(np.isfinite(x), axis=0)
    return m, np.nanstd(x, axis=0) / np.sqrt(np.maximum(n - 1, 1))


# ---------------------------------------------------------------------------
# Budgets: per-circuit arrays (c, p) of R^2(1), R^2(2), R^2(full)
# ---------------------------------------------------------------------------


class Terms:
    """Per-circuit ``R^2(1)``, ``R^2(2)``, ``R^2(inf)`` of one data set."""

    def __init__(
        self, p: np.ndarray, n: int, r1: np.ndarray, r2: np.ndarray, rf: np.ndarray
    ) -> None:
        self.p, self.n = p, n
        self.r1, self.r2, self.rf = r1, r2, rf

    def mean(self) -> dict[str, np.ndarray]:
        """Ratio of means over circuits (the trace formulas)."""
        r1, r2, rf = (np.nanmean(x, axis=0) for x in (self.r1, self.r2, self.rf))
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                "r2_1": r1,
                "r2_2": r2,
                "r2_full": rf,
                "circuit": 1 - rf,
                "readout_1": rf - r1,
                "readout_2": rf - r2,
                "eps_1": (rf - r1) / rf,
                "eps_2": (rf - r2) / rf,
                "gain_2": (r2 - r1) / rf,
            }

    def sem(self, key: str) -> np.ndarray:
        """Standard error over circuits of a per-circuit version of ``key``."""
        with np.errstate(invalid="ignore", divide="ignore"):
            per = {
                "readout_1": self.rf - self.r1,
                "readout_2": self.rf - self.r2,
                "eps_1": (self.rf - self.r1) / self.rf,
                "eps_2": (self.rf - self.r2) / self.rf,
                "gain_2": (self.r2 - self.r1) / self.rf,
                "r2_full": self.rf,
                "r2_2": self.r2,
            }[key]
        return mean_sem(per)[1]


def clifford_terms(path: Path, prior: str, support: int | None = None) -> Terms:
    """Exact Clifford terms from the ``w(g)`` histograms of ``run.py``.

    A visible string ``g`` of ``G`` is read at order ``k`` iff ``w(g) <= k``.
    Flat prior: every visible string counts 1 (``3^N - 1`` in all); iid
    prior: ``2^{-|g|}`` (``2^N - 1`` in all). ``support = s`` keeps the
    strings of support ``s`` only (``C(N, s) 2^s`` of them).
    """
    d = np.load(path)
    hist = d["hist"].astype(float)  # (c, p, w, s)
    n = int(json.loads(str(d["config"]))["n"])
    s = np.arange(hist.shape[3])
    if support is not None:
        q = (s == support).astype(float)
        total = comb(n, support) * 2.0**support
    elif prior == "flat":
        q, total = np.ones(s.size), 3.0**n - 1
    else:
        q, total = 0.5**s, 2.0**n - 1
    h = (hist * q).sum(axis=3)  # (c, p, w)
    cum = np.cumsum(h, axis=2) / total
    return Terms(d["p"], n, cum[:, :, 1], cum[:, :, 2], cum[:, :, -1])


def order2_terms(path: Path, kind: str, prior: str) -> Terms:
    """Haar or Clifford terms from ``order2.py`` (circuits with a full span)."""
    d = np.load(path)
    n = int(json.loads(str(d["config"]))["n"])
    a = ("haar", "clifford").index(kind)
    count, total = lo.visible_total(n)
    x = d["rank"][a].astype(float) / count if prior == "flat" else d["wtr"][a] / total
    full = d["rank"][a, :, 0, 2] >= 0
    if prior == "flat":
        x = np.where(d["rank"][a] >= 0, x, np.nan)
    x = x[full]
    return Terms(d["p"], n, x[..., 0], x[..., 1], x[..., 2])


def load(data: Path) -> tuple[dict[int, Path], dict[int, Path]]:
    cliff, o2 = {}, {}
    for f in sorted(data.glob("locality_N*.npz")):
        m = re.fullmatch(r"locality_N(\d+)\.npz", f.name)
        if m:
            cliff[int(m.group(1))] = f
    for f in sorted(data.glob("order2_N*.npz")):
        m = re.fullmatch(r"order2_N(\d+)\.npz", f.name)
        if m:
            o2[int(m.group(1))] = f
    return dict(sorted(cliff.items())), dict(sorted(o2.items()))


def tolist(x: np.ndarray) -> list[float | None]:
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x)]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def stacked(ax: plt.Axes, t: Terms) -> None:
    """Budget of the transmitted part ``R^2(inf) = 1 - E_circuit``, stacked.

    ``R^2(inf)`` itself is printed on a twin axis (black line, log scale).
    """
    m = t.mean()
    rf = m["r2_full"]
    bands = [m["r2_1"] / rf, (m["r2_2"] - m["r2_1"]) / rf, m["readout_2"] / rf]
    ax.stackplot(t.p, *bands, colors=BAND_COLORS, lw=0)
    ax.set_ylim(0, 1)
    ax.set_xlim(t.p[0], t.p[-1])
    tw = ax.twinx()
    tw.plot(t.p, rf, color=INK, lw=1.0)
    tw.set_ylim(0, 1.08 * float(np.nanmax(rf)))
    tw.tick_params(colors=INK, labelsize=6)
    for side in ("top", "left", "bottom"):
        tw.spines[side].set_visible(False)


def fig_budget(
    panels: list[list[tuple[str, Terms | None, str]]], out: Path, name: str
) -> None:
    rows, cols = len(panels), max(len(r) for r in panels)
    fig, axes = plt.subplots(
        rows, cols, figsize=(2.35 * cols, 2.2 * rows + 0.4), squeeze=False
    )
    for i, row in enumerate(panels):
        for j in range(cols):
            ax = axes[i, j]
            if j >= len(row) or row[j][1] is None:
                ax.axis("off")
                continue
            title, t, kind = row[j]
            assert t is not None
            stacked(ax, t)
            style(ax)
            mark_pc(ax, kind)
            ax.set_title(title, fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel("part de l'info transmise", fontsize=8, color=INK)
            if i == rows - 1:
                ax.set_xlabel("p", fontsize=8, color=INK)
    handles: list = [plt.Rectangle((0, 0), 1, 1, color=c) for c in BAND_COLORS]
    handles.append(plt.Line2D([], [], color=INK, lw=1.0))
    names = [*BAND_NAMES, "R²(∞) = 1 − E_circuit (axe de droite)"]
    fig.legend(
        handles, names, fontsize=7, frameon=False, ncol=4 if cols > 2 else 2,
        loc="lower center",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.06 if cols > 2 else 0.1, 1, 1))
    fig.savefig(out / name, dpi=200)
    plt.close(fig)


def curve(ax: plt.Axes, t: Terms, key: str, color: str, ls: str, label: str | None):
    m = t.mean()[key]
    ax.errorbar(
        t.p, m, yerr=t.sem(key), color=color, ls=ls, lw=1.1, ms=2.5,
        marker="o" if ls == "-" else "s", mfc="white" if ls != "-" else color,
        capsize=0, elinewidth=0.6, label=label,
    )  # fmt: skip


def fig_vs_p(
    cols: list[tuple[str, dict[int, Terms], str]], out: Path, summary: dict
) -> None:
    rows = [
        ("readout", "E_readout(k)"),
        ("eps", "E_readout(k) / (1 − E_circuit)"),
        ("gain_2", "(R²(2) − R²(1)) / R²(∞)"),
    ]
    fig, axes = plt.subplots(
        len(rows), len(cols), figsize=(2.6 * len(cols), 2.2 * len(rows) + 0.3),
        sharex=True, squeeze=False,
    )  # fmt: skip
    summary["vs_p"] = {}
    for j, (title, by_n, kind) in enumerate(cols):
        for i, (key, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for n, t in by_n.items():
                col = SIZE_COLORS.get(n, MUTED)
                if key == "gain_2":
                    curve(ax, t, "gain_2", col, "-", f"N = {n}")
                    summary["vs_p"][f"{title}|gain_2|N{n}"] = tolist(t.mean()["gain_2"])
                    continue
                for k, ls in ((1, "-"), (2, "--")):
                    kk = f"{key}_{k}"
                    curve(ax, t, kk, col, ls, f"N = {n}" if k == 1 else None)
                    summary["vs_p"][f"{title}|{kk}|N{n}"] = tolist(t.mean()[kk])
            style(ax)
            mark_pc(ax, kind)
            if i == 0:
                ax.set_title(title, fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("p", fontsize=8, color=INK)
        axes[0, j].legend(fontsize=6, frameon=False)
    axes[1, 0].plot([], [], color=MUTED, ls="-", label="k = 1")
    axes[1, 0].plot([], [], color=MUTED, ls="--", label="k = 2")
    axes[1, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "order2_vs_p.png", dpi=200)
    plt.close(fig)


def fig_local(cliff: dict[int, Path], out: Path, summary: dict) -> None:
    keys = [
        ("circuit", "E_circuit"),
        ("readout_1", "E_readout(1)"),
        ("readout_2", "E_readout(2)"),
        ("eps_2", "E_readout(2) / (1 − E_circuit)"),
    ]
    fig, axes = plt.subplots(2, len(keys), figsize=(2.4 * len(keys), 4.6), sharex=True)
    summary["local"] = {}
    for i, s in enumerate((1, 2)):
        for n, path in cliff.items():
            t = clifford_terms(path, "flat", support=s)
            m = t.mean()
            for j, (key, name) in enumerate(keys):
                ax = axes[i, j]
                col = SIZE_COLORS.get(n, MUTED)
                ax.plot(t.p, m[key], "-o", color=col, lw=1.1, ms=2.5, label=f"N = {n}")
                summary["local"][f"s{s}|{key}|N{n}"] = tolist(m[key])
        for j, (_, name) in enumerate(keys):
            ax = axes[i, j]
            style(ax)
            mark_pc(ax)
            ax.set_title(f"{name}, cible |a| = {s}", fontsize=7.5, color=INK)
            if i == 1:
                ax.set_xlabel("p", fontsize=8, color=INK)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "order2_local.png", dpi=200)
    plt.close(fig)


def fig_priors(
    cols: list[tuple[str, dict[int, dict[str, Terms]], str]],
    out: Path,
    summary: dict,
) -> None:
    rows = [("r2_full", "R²(∞) (record complet)"), ("r2_2", "R²(2) (ordre ≤ 2)")]
    fig, axes = plt.subplots(
        2, len(cols), figsize=(2.7 * len(cols), 4.7), sharex=True, squeeze=False
    )
    summary["priors"] = {}
    for j, (title, by_n, kind) in enumerate(cols):
        for i, (key, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for n, pri in by_n.items():
                col = SIZE_COLORS.get(n, MUTED)
                for prior, ls in (("flat", "-"), ("iid", "--")):
                    t = pri[prior]
                    curve(ax, t, key, col, ls, f"N = {n}" if prior == "flat" else None)
                    summary["priors"][f"{title}|{key}|{prior}|N{n}"] = tolist(
                        t.mean()[key]
                    )
            ax.set_yscale("log")
            style(ax)
            mark_pc(ax, kind)
            if i == 0:
                ax.set_title(title, fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
            if i == 1:
                ax.set_xlabel("p", fontsize=8, color=INK)
        axes[0, j].legend(fontsize=6, frameon=False)
    axes[1, 0].plot([], [], color=MUTED, ls="-", label="flat")
    axes[1, 0].plot([], [], color=MUTED, ls="--", label="iid")
    axes[1, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "r2_priors.png", dpi=200)
    plt.close(fig)


def single_string_stats(
    n: int, ps: list[float], circuits: int, seed: int = 0
) -> dict[str, dict[float, np.ndarray]]:
    """Per-string ``[Pi_2]_aa`` and ``[Pi_2]_aa / [Pi]_aa``, Haar and Clifford."""
    w = ff.input_weights(n, "xz")
    out: dict[str, dict[float, list[np.ndarray]]] = {}
    for kind in ("haar", "clifford"):
        out[kind] = {p: [] for p in ps}
        out[kind + "_share"] = {p: [] for p in ps}
    for i in range(circuits):
        rng = np.random.default_rng((seed, n, i, 3942))
        base = {
            kind: ff.draw_circuit(n, 2 * n, 0.0, kind, rng)
            for kind in ("haar", "clifford")
        }  # noqa: E501
        u = rng.random((2 * n, n))
        for kind, c0 in base.items():
            for p in ps:
                circ = ff.with_mask(c0, u < p)
                rows = lo.parity_rows(circ, ff.parity_subsets(ff.n_bits(circ), 2))
                d2 = lo.projector_diagonal(rows, w)
                df = lo.projector_diagonal(rb.effect_basis(circ), w)
                out[kind][p].append(d2)
                seen = df > 1e-6
                out[kind + "_share"][p].append(d2[seen] / df[seen])
    return {k: {p: np.concatenate(v) for p, v in d.items()} for k, d in out.items()}


def fig_single(out: Path, summary: dict, circuits: int) -> None:
    ps = [0.05, 0.15, 0.3, 0.5]
    st = single_string_stats(4, ps, circuits)
    fig, axes = plt.subplots(2, len(ps), figsize=(2.4 * len(ps), 4.4), sharey="row")
    bins = np.linspace(0, 1, 21)
    summary["single_strings"] = {}
    for j, p in enumerate(ps):
        for i, suffix in enumerate(("", "_share")):
            ax = axes[i, j]
            for kind, col in (("haar", "#2a78d6"), ("clifford", "#eb6834")):
                x = np.clip(st[kind + suffix][p], 0, 1)
                hist, _ = np.histogram(x, bins=bins)
                frac = hist / max(x.size, 1)
                ax.stairs(frac, bins, color=col, lw=1.2, label=kind.capitalize())
                inner = float(np.mean((x > 0.02) & (x < 0.98))) if x.size else 0.0
                summary["single_strings"][f"{kind}{suffix}|p{p}"] = {
                    "mean": float(np.mean(x)) if x.size else None,
                    "fraction_strictly_between": inner,
                    "count": int(x.size),
                }
            ax.set_yscale("log")
            style(ax)
            if i == 0:
                ax.set_title(f"N = 4, p = {p}", fontsize=8, color=INK)
                ax.set_xlabel("[Π₂]_aa (R² d'ordre 2 de la cible a)", fontsize=7)
            else:
                ax.set_xlabel("[Π₂]_aa / [Π]_aa", fontsize=7)
            if j == 0:
                ax.set_ylabel("fraction des chaînes", fontsize=7.5, color=INK)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "order2_single_strings.png", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    ap.add_argument("--single-circuits", type=int, default=24)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cliff, o2 = load(args.data)
    summary: dict = {}

    cl = {
        prior: {n: clifford_terms(f, prior) for n, f in cliff.items()}
        for prior in ("flat", "iid")
    }
    hr = {
        (kind, prior): {n: order2_terms(f, kind, prior) for n, f in o2.items()}
        for kind in ("haar", "clifford")
        for prior in ("flat", "iid")
    }
    if cliff:
        fig_budget(
            [
                [
                    (f"Clifford, flat, N = {n}", t, "clifford")
                    for n, t in cl["flat"].items()
                ],  # noqa: E501
                [
                    (f"Clifford, iid, N = {n}", t, "clifford")
                    for n, t in cl["iid"].items()
                ],  # noqa: E501
            ],
            args.out,
            "order2_budget_clifford.png",
        )
        fig_local(cliff, args.out, summary)
    if o2:
        panels = []
        for prior in ("flat", "iid"):
            row = []
            for kind in ("haar", "clifford"):
                for n, t in hr[(kind, prior)].items():
                    row.append((f"{kind.capitalize()}, {prior}, N = {n}", t, kind))
            panels.append(row)
        fig_budget(panels, args.out, "order2_budget_haar.png")
    cols = []
    if cliff:
        cols += [("Clifford (périodique), flat", cl["flat"], "clifford")]
        cols += [("Clifford (périodique), iid", cl["iid"], "clifford")]
    if o2:
        cols += [("Haar (ouvert), flat", hr[("haar", "flat")], "haar")]
        cols += [("Haar (ouvert), iid", hr[("haar", "iid")], "haar")]
    fig_vs_p(cols, args.out, summary)
    pcols = []
    if cliff:
        pcols.append(
            (
                "Clifford (périodique)",
                {n: {pr: cl[pr][n] for pr in ("flat", "iid")} for n in cliff},
                "clifford",
            )
        )
    if o2:
        for kind in ("haar", "clifford"):
            pcols.append(
                (
                    f"{kind.capitalize()} (ouvert)",
                    {n: {pr: hr[(kind, pr)][n] for pr in ("flat", "iid")} for n in o2},
                    kind,
                )
            )
    fig_priors(pcols, args.out, summary)
    if args.single_circuits > 0:
        fig_single(args.out, summary, args.single_circuits)
    summary["p_clifford"] = tolist(next(iter(cl["flat"].values())).p) if cliff else []
    summary["p_order2"] = (
        tolist(next(iter(o2.values())) and np.load(next(iter(o2.values())))["p"])
        if o2
        else []
    )  # noqa: E501
    (args.out / "summary_order2.json").write_text(json.dumps(summary, indent=1))
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
