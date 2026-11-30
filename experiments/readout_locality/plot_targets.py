#!/usr/bin/env python3
"""Figures of the confined targets in the measurement basis (issue #397).

Reads ``targets_<family>_N<N>.npz`` (``targets.py``). The target is one input
string, ``Z_i`` (support 1) or ``Z_i Z_{i+1}`` (support 2), so its ``R^2`` is
the diagonal element ``[Pi]_aa`` of the readout projector; it does not
depend on the prior. Means over circuits and over the positions ``i``.
Writes:

- ``targets_clifford.png`` and ``targets_haar.png``: rows ``Z_i`` and
  ``Z_i Z_{i+1}``; columns ``R^2(inf)`` (full record), ``R^2(1)``,
  ``R^2(2)`` and ``R^2(2) / R^2(inf)``, the share of the transmitted target
  that the order-2 Ridge reads; one colour per ``N``;
- ``targets_cut.png``: ``R^2(cut(r)) / R^2(2)`` against the cut-off ``r``
  (singles + pairs at distance ``<= r``), at a few ``p``;
- ``targets_final.png``: the same ``R^2(inf)`` and ``R^2(2)`` with the final
  readout alone as record.

``summary_targets.json`` holds every curve drawn (mean and standard error).

Usage::

    uv run python experiments/readout_locality/plot_targets.py \
        --data outputs/readout_locality --out experiments/readout_locality/figures
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e1e0d9"
SIZE_COLORS = {
    4: "#6250d6",
    6: "#2a78d6",
    8: "#1baf7a",
    10: "#eda100",
    12: "#eb6834",
    14: "#c2185b",
    16: "#7a3e9d",
    20: "#3d3d3a",
}
P_C = {"clifford": 0.161, "haar": 0.168}
TARGET_NAMES = {1: r"$Z_i$", 2: r"$Z_i Z_{i+1}$"}
FAMILY_NAMES = {"clifford": "Clifford périodique", "haar": "Haar ouvert"}
COLUMNS = ["full", "single", "order2"]


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def tolist(x: np.ndarray) -> list:
    a = np.asarray(x, dtype=float)
    if a.ndim > 1:
        return [tolist(r) for r in a]
    return [None if not np.isfinite(v) else float(v) for v in a]


class Targets:
    """One ``targets_<family>_N<N>.npz``: per-circuit means over positions."""

    def __init__(self, path: Path) -> None:
        d = np.load(path)
        cfg = json.loads(str(d["config"]))
        self.family, self.n = str(cfg["family"]), int(cfg["n"])
        self.p = d["p"]
        self.circuits = int(cfg["circuits"])
        r2, support = d["r2"], d["support"]  # (record, c, p, target, col)
        # (record, support, c, p, col): mean over the positions.
        self.r2 = np.stack([r2[:, :, :, support == s].mean(axis=3) for s in (1, 2)], 1)

    def mean(self, rec: int, s: int, col: int) -> tuple[np.ndarray, np.ndarray]:
        x = self.r2[rec, s - 1, :, :, col]
        return x.mean(0), x.std(0, ddof=1) / np.sqrt(x.shape[0])

    def ratio(self, rec: int, s: int, num: int, den: int) -> tuple[np.ndarray, ...]:
        """Ratio of means, with a delta-method standard error."""
        a, b = self.r2[rec, s - 1, :, :, num], self.r2[rec, s - 1, :, :, den]
        ma, mb = a.mean(0), b.mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(mb > 0, ma / mb, np.nan)
            res = (a - r * b) / np.where(mb > 0, mb, np.nan)
        return r, res.std(0, ddof=1) / np.sqrt(a.shape[0])


def load(data: Path, family: str) -> list[Targets]:
    files = sorted(
        data.glob(f"targets_{family}_N*.npz"),
        key=lambda f: int(re.findall(r"N(\d+)", f.name)[0]),
    )
    return [Targets(f) for f in files]


def curve(ax: plt.Axes, t: Targets, y: np.ndarray, e: np.ndarray, **kw) -> None:
    c = SIZE_COLORS.get(t.n, INK)
    ax.errorbar(t.p, y, e, color=c, lw=1.2, ms=2.5, marker="o", capsize=1.5, **kw)


def vline(ax: plt.Axes, family: str) -> None:
    ax.axvline(P_C[family], color=MUTED, ls=":", lw=0.8)


def fig_family(runs: list[Targets], family: str, out: Path, summary: dict) -> None:
    titles = [
        r"$R^2(\infty)$ (record complet)",
        r"$R^2(1)$",
        r"$R^2(2)$",
        r"$R^2(2) / R^2(\infty)$",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), constrained_layout=True)
    for row, s in enumerate((1, 2)):
        for t in runs:
            entry = summary.setdefault(f"{family}_N{t.n}", {"p": tolist(t.p)})
            for col, name in enumerate(COLUMNS):
                m, e = t.mean(0, s, col)
                curve(axes[row, col], t, m, e, label=f"N = {t.n}")
                entry[f"support{s}_{name}"] = {"mean": tolist(m), "sem": tolist(e)}
            r, e = t.ratio(0, s, 2, 0)
            curve(axes[row, 3], t, r, e)
            entry[f"support{s}_order2_over_full"] = {
                "mean": tolist(r),
                "sem": tolist(e),
            }
        for col in range(4):
            ax = axes[row, col]
            style(ax)
            vline(ax, family)
            ax.set_xlabel(r"$p$", fontsize=8, color=INK)
            if row == 0:
                ax.set_title(titles[col], fontsize=9, color=INK)
        axes[row, 0].set_ylabel(f"cible {TARGET_NAMES[s]}", fontsize=9, color=INK)
        axes[row, 3].set_ylim(-0.03, 1.03)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"{FAMILY_NAMES[family]} : cible confinée dans la base de mesure",
        fontsize=10,
        color=INK,
    )
    fig.savefig(out / f"targets_{family}.png", dpi=200)
    plt.close(fig)


def fig_cut(groups: dict[str, list[Targets]], out: Path, summary: dict) -> None:
    picks = {"clifford": [0.05, 0.15, 0.3, 0.5], "haar": [0.05, 0.15, 0.3, 0.5]}
    fams = [f for f in ("clifford", "haar") if groups[f]]
    fig, axes = plt.subplots(
        2, 2 * len(fams), figsize=(5.5 * len(fams), 5), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    for k, fam in enumerate(fams):
        t = groups[fam][-1]
        cmap = plt.get_cmap("viridis")
        for row, s in enumerate((1, 2)):
            for j, (ax, ref) in enumerate(
                ((axes[row, 2 * k], 2), (axes[row, 2 * k + 1], 0))
            ):
                for q, pv in enumerate(picks[fam]):
                    ip = int(np.argmin(np.abs(t.p - pv)))
                    ncut = t.r2.shape[-1] - 3
                    ys = [t.ratio(0, s, 3 + r, ref)[0][ip] for r in range(ncut)]
                    ax.plot(
                        range(ncut),
                        ys,
                        marker="o",
                        ms=3,
                        lw=1.2,
                        color=cmap(q / max(len(picks[fam]) - 1, 1)),
                        label=f"p = {t.p[ip]:g}",
                    )
                    key = f"cut_{fam}_N{t.n}_support{s}_over_{COLUMNS[ref]}"
                    summary.setdefault(key, {})[f"{t.p[ip]:g}"] = tolist(np.array(ys))
                style(ax)
                ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
                ax.set_ylim(-0.03, 1.03)
                ax.set_xlabel(
                    r"distance maximale des paires $r$", fontsize=8, color=INK
                )
                den = r"R^2(2)" if ref == 2 else r"R^2(\infty)"
                ax.set_ylabel(rf"$R^2(r) / {den}$", fontsize=8, color=INK)
                if row == 0:
                    ax.set_title(
                        f"{FAMILY_NAMES[fam]}, N = {t.n}", fontsize=9, color=INK
                    )
                ax.text(
                    0.97,
                    0.05,
                    f"cible {TARGET_NAMES[s]}",
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=8,
                    color=MUTED,
                )
        axes[0, 2 * k].legend(fontsize=7, frameon=False)
    fig.savefig(out / "targets_cut.png", dpi=200)
    plt.close(fig)


def fig_final(groups: dict[str, list[Targets]], out: Path, summary: dict) -> None:
    fams = [f for f in ("clifford", "haar") if groups[f]]
    fig, axes = plt.subplots(
        2, 2 * len(fams), figsize=(5.5 * len(fams), 5), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    for k, fam in enumerate(fams):
        for row, s in enumerate((1, 2)):
            for j, col in enumerate((0, 2)):
                ax = axes[row, 2 * k + j]
                for t in groups[fam]:
                    m, e = t.mean(1, s, col)
                    curve(ax, t, m, e, label=f"N = {t.n}")
                    entry = summary.setdefault(f"{fam}_N{t.n}", {})
                    entry[f"final_support{s}_{COLUMNS[col]}"] = {
                        "mean": tolist(m),
                        "sem": tolist(e),
                    }
                style(ax)
                vline(ax, fam)
                ax.set_xlabel(r"$p$", fontsize=8, color=INK)
                if row == 0:
                    lab = r"$R^2(\infty)$" if col == 0 else r"$R^2(2)$"
                    ax.set_title(f"{FAMILY_NAMES[fam]}, {lab}", fontsize=9, color=INK)
                if j == 0:
                    ax.set_ylabel(f"cible {TARGET_NAMES[s]}", fontsize=9, color=INK)
        axes[0, 2 * k].legend(fontsize=7, frameon=False)
    fig.suptitle("Lecture finale seule comme record", fontsize=10, color=INK)
    fig.savefig(out / "targets_final.png", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {f: load(args.data, f) for f in ("clifford", "haar")}
    summary: dict = {
        f: {"circuits": {t.n: t.circuits for t in groups[f]}} for f in groups
    }
    for fam, runs in groups.items():
        if runs:
            fig_family(runs, fam, args.out, summary)
    fig_cut(groups, args.out, summary)
    fig_final(groups, args.out, summary)
    (args.out / "summary_targets.json").write_text(json.dumps(summary, indent=1))
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
