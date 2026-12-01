#!/usr/bin/env python3
"""Figures of the distance-resolved order-2 readout (issue #396).

Reads ``distance_<family>_N<N>.npz`` (``distance.py``) and, for the Clifford
full-record term at ``N = 12`` (run with ``--no-full``), the matching
``locality_N<N>.npz`` of ``run.py`` (same circuits). Writes:

- ``distance_shells.png`` (method A): ``C(l, p) = [R^2(shell(l)) -
  R^2(singles)] / R^2(inf)``, the share of the transmitted information that
  the pairs at distance ``l`` add to the single bits, against ``l`` (log
  scale), one colour per ``p``;
- ``distance_cut.png`` (method B): ``R^2(cut(r)) / R^2(inf)`` against the
  cut-off ``r``;
- ``distance_scales.png``: the decay length ``xi(p)`` of an exponential fit
  of ``C(l, p)`` over ``l >= 1``, the goodness of the exponential and
  power-law fits, and the saturation radius ``r_90(p)`` of the cut-off
  curve (the ``r`` where 90 % of the gain of all pairs is reached).

Ratios are ratios of means over circuits; a ``p`` where fewer than 25 % of
the circuits transmit anything (``R^2(inf) = 0``) is dropped.
``summary_distance.json`` holds every curve drawn and every fit.

Usage::

    uv run python experiments/readout_locality/plot_distance.py \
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
}
P_C = {"clifford": 0.161, "haar": 0.168}
MIN_INFORMED = 0.25
RECORD_NAMES = {"full": "record complet", "final": "lecture finale seule"}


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


class Dist:
    """Means over circuits of one ``distance_<family>_N<N>.npz``."""

    def __init__(self, path: Path, data: Path) -> None:
        d = np.load(path)
        cfg = json.loads(str(d["config"]))
        self.family, self.n = str(cfg["family"]), int(cfg["n"])
        self.p = d["p"]
        self.shell = d["shell"]  # (record, prior, c, p, l)
        self.cut = d["cut"]
        self.scal = d["scalars"].copy()  # (record, prior, c, p, 3)
        if not cfg["full"]:
            self._fill_full(data / f"locality_N{self.n}.npz", int(cfg["circuits"]))

    def _fill_full(self, path: Path, circuits: int) -> None:
        """Full-record term from the ``w(g)`` histograms (same circuits)."""
        h = np.load(path)["hist"].astype(float)[:circuits]  # (c, p, w, s)
        s = np.arange(h.shape[3])
        flat = h.sum(axis=(2, 3)) / (3.0**self.n - 1)
        iid = (h.sum(axis=2) * 0.5**s).sum(axis=2) / (2.0**self.n - 1)
        self.scal[0, 0, :, :, 2] = flat
        self.scal[0, 1, :, :, 2] = iid

    def means(self, record: str, prior: str) -> dict[str, np.ndarray]:
        r = ("full", "final").index(record)
        a = ("flat", "iid").index(prior)
        shell = self.shell[r, a].mean(axis=0)  # (p, l)
        cut = self.cut[r, a].mean(axis=0)
        single, order2, full = (self.scal[r, a, :, :, k].mean(axis=0) for k in range(3))
        # Below MIN_INFORMED of circuits with any transmitted string, the ratio
        # rests on a handful of circuits: drop it.
        informed = np.mean(self.scal[r, a, :, :, 2] > 0, axis=0)
        full = np.where(informed >= MIN_INFORMED, full, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                "C": (shell - single[:, None]) / full[:, None],
                "cut": cut / full[:, None],
                "single": single / full,
                "order2": order2 / full,
                "full": full,
                "gain_frac": (cut - single[:, None]) / (order2 - single)[:, None],
            }


def load(data: Path) -> dict[str, dict[int, Dist]]:
    out: dict[str, dict[int, Dist]] = {"clifford": {}, "haar": {}}
    for f in sorted(data.glob("distance_*_N*.npz")):
        m = re.fullmatch(r"distance_(clifford|haar)_N(\d+)\.npz", f.name)
        if m:
            out[m.group(1)][int(m.group(2))] = Dist(f, data)
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def rows_of(dists: dict[str, dict[int, Dist]]) -> list[tuple[str, str]]:
    return [
        (fam, rec)
        for fam in ("clifford", "haar")
        if dists[fam]
        for rec in ("full", "final")
    ]


def p_colors(p: np.ndarray) -> list:
    cmap = plt.get_cmap("viridis")
    return [cmap(i / max(len(p) - 1, 1)) for i in range(len(p))]


def p_subset(p: np.ndarray) -> list[int]:
    want = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    return sorted({int(np.argmin(np.abs(p - w))) for w in want})


def fig_profiles(
    dists: dict[str, dict[int, Dist]],
    out: Path,
    summary: dict,
    key: str,
    prior: str,
    name: str,
) -> None:
    rows = rows_of(dists)
    cols = max(len(dists[f]) for f, _ in rows)
    fig, axes = plt.subplots(
        len(rows), cols, figsize=(2.5 * cols, 2.25 * len(rows) + 0.3),
        squeeze=False,
    )  # fmt: skip
    summary[name] = {}
    for i, (fam, rec) in enumerate(rows):
        for j in range(cols):
            ax = axes[i, j]
            if j >= len(dists[fam]):
                ax.axis("off")
                continue
            n, d = list(dists[fam].items())[j]
            m = d.means(rec, prior)
            sel = p_subset(d.p)
            cols_p = p_colors(d.p[sel])
            ells = np.arange(m[key].shape[1])
            start = 1 if key == "C" else 0
            for c, jp in zip(cols_p, sel, strict=True):
                y = m[key][jp, start:]
                ax.plot(ells[start:], y, "-o", color=c, lw=1.1, ms=2.5,
                        label=f"p = {d.p[jp]:g}")  # fmt: skip
                summary[name][f"{fam}|{rec}|N{n}|p{d.p[jp]:g}"] = tolist(y)
            if key == "C":
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, None)
            style(ax)
            ax.set_title(
                f"{fam.capitalize()}, {RECORD_NAMES[rec]}, N = {n}",
                fontsize=7.5, color=INK,
            )  # fmt: skip
            if j == 0:
                ax.set_ylabel(
                    "C(ℓ, p)" if key == "C" else "R²(r_cut) / R²(∞)",
                    fontsize=8, color=INK,
                )  # fmt: skip
            if i == len(rows) - 1 or j >= len(dists[rows[i + 1][0]]):
                ax.set_xlabel("ℓ" if key == "C" else "r_cut", fontsize=8, color=INK)
    axes[0, 0].legend(fontsize=5.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def fits(c_row: np.ndarray) -> dict[str, float]:
    """Exponential and power-law fits of ``C(l)`` over ``l >= 1``.

    Least squares on ``ln C`` against ``l`` (slope ``-1 / xi``) and against
    ``ln l`` (slope ``-eta``); ``r2_exp`` and ``r2_pow`` are the ``R^2`` of the
    two straight lines. ``nan`` with fewer than three positive points.
    """
    ells = np.arange(c_row.size)
    ok = (ells >= 1) & np.isfinite(c_row) & (c_row > 0)
    nan = {"xi": np.nan, "eta": np.nan, "r2_exp": np.nan, "r2_pow": np.nan}
    if ok.sum() < 3:
        return nan
    y = np.log(c_row[ok])

    def line(x: np.ndarray) -> tuple[float, float]:
        a, b = np.polyfit(x, y, 1)
        res = y - (a * x + b)
        tot = np.sum((y - y.mean()) ** 2)
        return float(a), float(1 - np.sum(res**2) / tot) if tot > 0 else np.nan

    a_e, r_e = line(ells[ok].astype(float))
    a_p, r_p = line(np.log(ells[ok]))
    return {
        "xi": -1.0 / a_e if a_e < 0 else np.inf,
        "eta": -a_p,
        "r2_exp": r_e,
        "r2_pow": r_p,
    }


def r90(frac_row: np.ndarray) -> float:
    """Smallest cut-off reaching 90 % of the gain of all pairs (interpolated)."""
    if not np.all(np.isfinite(frac_row)):
        return np.nan
    above = np.flatnonzero(frac_row >= 0.9)
    if above.size == 0:
        return np.nan
    k = int(above[0])
    if k == 0:
        return 0.0
    f0, f1 = frac_row[k - 1], frac_row[k]
    return float(k - 1 + (0.9 - f0) / (f1 - f0)) if f1 > f0 else float(k)


def fig_scales(
    dists: dict[str, dict[int, Dist]], out: Path, summary: dict, prior: str
) -> None:
    rows = rows_of(dists)
    fig, axes = plt.subplots(
        len(rows), 3, figsize=(8.4, 2.3 * len(rows) + 0.3), squeeze=False,
        sharex=True,
    )  # fmt: skip
    summary["scales"] = {}
    for i, (fam, rec) in enumerate(rows):
        for n, d in dists[fam].items():
            m = d.means(rec, prior)
            f = [fits(m["C"][jp]) for jp in range(len(d.p))]
            xi = np.array([v["xi"] for v in f])
            r2e = np.array([v["r2_exp"] for v in f])
            r2p = np.array([v["r2_pow"] for v in f])
            rr = np.array([r90(m["gain_frac"][jp]) for jp in range(len(d.p))])
            col = SIZE_COLORS.get(n, MUTED)
            axes[i, 0].plot(d.p, xi, "-o", color=col, lw=1.1, ms=2.5, label=f"N = {n}")
            axes[i, 1].plot(d.p, r2e, "-o", color=col, lw=1.1, ms=2.5)
            axes[i, 1].plot(d.p, r2p, "--s", color=col, lw=0.9, ms=2.5, mfc="white")
            axes[i, 2].plot(d.p, rr, "-o", color=col, lw=1.1, ms=2.5)
            summary["scales"][f"{fam}|{rec}|N{n}"] = {
                "p": tolist(d.p),
                "xi": tolist(xi),
                "r2_exp": tolist(r2e),
                "r2_pow": tolist(r2p),
                "eta": tolist(np.array([v["eta"] for v in f])),
                "r90": tolist(rr),
            }
        titles = [
            "ξ(p) (fit exp, ℓ ≥ 1)",
            "qualité du fit : exp (plein), puissance (tirets)",
            "r_90(p) (coude du cutoff)",
        ]
        for j in range(3):
            ax = axes[i, j]
            style(ax)
            ax.axvline(P_C[fam], color=MUTED, lw=0.7, ls=":", zorder=0)
            ax.set_title(
                f"{fam.capitalize()}, {RECORD_NAMES[rec]} : {titles[j]}",
                fontsize=6.5, color=INK,
            )  # fmt: skip
            if i == len(rows) - 1:
                ax.set_xlabel("p", fontsize=8, color=INK)
        axes[i, 0].set_ylim(0, None)
        axes[i, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "distance_scales.png", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    ap.add_argument("--prior", choices=["flat", "iid"], default="iid")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    dists = load(args.data)
    summary: dict = {"prior": args.prior}
    fig_profiles(dists, args.out, summary, "C", args.prior, "distance_shells")
    fig_profiles(dists, args.out, summary, "cut", args.prior, "distance_cut")
    fig_scales(dists, args.out, summary, args.prior)
    summary["ratios"] = {
        f"{fam}|{rec}|N{n}|{prior}": {
            k: tolist(v)
            for k, v in d.means(rec, prior).items()
            if k in ("single", "order2", "full")
        }
        for fam, by_n in dists.items()
        for n, d in by_n.items()
        for rec in ("full", "final")
        for prior in ("flat", "iid")
    }
    (args.out / "summary_distance.json").write_text(json.dumps(summary, indent=1))
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
