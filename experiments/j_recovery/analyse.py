#!/usr/bin/env python3
"""Figures and summary of the J-recovery runs (#481).

Reads ``<runs>/<gate>_N<N>_p<p>_s<seed>.json`` (``run.py``) and writes, for
each ``N``:

- ``recovery_N<N>.png``: eigenspace overlap, J-weighted mode recovery and
  per-mode cost ``S_1/2(lambda_k)`` (Haar) or learned rank (Clifford);
- ``readout_N<N>.png``: one-hot, projected and oracle readouts against the
  Bayes bound, and the share of the one-hot error outside the support of J;
- ``summary_N<N>.json``: the medians plotted and the fitted exponents.

Example::

    uv run python experiments/j_recovery/analyse.py --runs runs --out figures
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUES = [
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#1b64be",
    "#0f4a96",
    "#0e3d7e",
]
SERIES = {"onehot": "#257de0", "projected": "#f47230", "oracle": "#00b894"}
LABEL = {
    "onehot": "one-hot",
    "projected": "projected on learned J (data only)",
    "oracle": "projected on exact J (oracle)",
}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.set_xscale("log", base=2)


def load(runs: Path, n: int) -> dict[str, dict[float, list[dict]]]:
    out: dict[str, dict[float, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for f in sorted(runs.glob(f"*_N{n}_p*_s*.json")):
        r = json.loads(f.read_text())
        if r["trace"] < 1e-6:  # no measurement: J = 0
            continue
        out[r["gate"]][r["p"]].append(r)
    return out


def sizes(rs: list[dict]) -> np.ndarray:
    return np.array([u["S"] for u in rs[0]["runs"]])


def med(rs: list[dict], fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.array([[fn(r, u) for u in r["runs"]] for r in rs])
    return np.median(v, 0), np.percentile(v, 25, 0), np.percentile(v, 75, 0)


def weighted_recovery(r: dict, u: dict) -> float:
    lam = np.clip(np.array(r["eig"]), 0, None)
    q = np.array(u["recovery"]["modes"])
    m = min(lam.size, q.size)
    return float(lam[:m] @ q[:m] / max(lam[:m].sum(), 1e-300))


def half_cost(
    r: dict, level: float = 0.5, lam_min: float = 0.02
) -> list[tuple[float, float]]:
    """``(lambda_k, S_1/2)``: first S (log-interpolated) with recovery ``level``."""
    lam = np.array(r["eig"])
    s = np.log2(sizes([r]))
    q = np.array([u["recovery"]["modes"][: lam.size] for u in r["runs"]])  # (nS, k)
    out = []
    for k in range(q.shape[1]):
        if lam[k] < lam_min:
            break
        above = np.flatnonzero(q[:, k] >= level)
        if above.size == 0 or np.any(q[above[0] :, k] < level - 0.2):
            continue
        i = above[0]
        if i == 0:
            continue
        t = (level - q[i - 1, k]) / max(q[i, k] - q[i - 1, k], 1e-12)
        out.append((float(lam[k]), float(2 ** (s[i - 1] + t))))
    return out


def fig_recovery(data: dict, n: int, out: Path, summary: dict) -> None:
    gates = [g for g in ("haar", "clifford") if g in data]
    fig, axes = plt.subplots(
        len(gates), 3, figsize=(13, 3.9 * len(gates)), squeeze=False
    )
    for row, g in enumerate(gates):
        ps = sorted(data[g])
        summary[g] = {}
        ax0, ax1, ax2 = axes[row]
        pts = []
        for i, p in enumerate(ps):
            rs = data[g][p]
            c = BLUES[i % len(BLUES)]
            S = sizes(rs)
            m, lo, hi = med(rs, lambda r, u: u["recovery"]["overlap_effective"])
            ax0.plot(S, m, color=c, lw=2, marker="o", ms=4, label=f"p = {p}")
            ax0.fill_between(S, lo, hi, color=c, alpha=0.15, lw=0)
            mw, lw_, hw = med(rs, weighted_recovery)
            ax1.plot(S, mw, color=c, lw=2, marker="o", ms=4)
            ax1.fill_between(S, lw_, hw, color=c, alpha=0.15, lw=0)
            summary[g][str(p)] = {
                "circuits": len(rs),
                "S": S.tolist(),
                "trace": float(np.median([r["trace"] for r in rs])),
                "rank": float(np.median([r["rank"] for r in rs])),
                "effective_rank": float(np.median([r["effective_rank"] for r in rs])),
                "bits": float(np.median([r["bits"] for r in rs])),
                "overlap_effective": m.tolist(),
                "weighted_recovery": mw.tolist(),
            }
            if g == "haar":
                cp = [x for r in rs for x in half_cost(r)]
                if len(cp) >= 5:
                    a = np.array(cp)
                    ax2.scatter(a[:, 0], a[:, 1], s=10, color=c, alpha=0.6, lw=0)
                    slope = np.polyfit(np.log(a[:, 0]), np.log(a[:, 1]), 1)[0]
                    summary[g][str(p)]["alpha_half"] = float(-slope)
                    summary[g][str(p)]["modes_fitted"] = int(a.shape[0])
                    pts.append(a)
            else:
                rk, rlo, rhi = med(
                    rs,
                    lambda r, u: u["recovery"]["rank_estimate"] / max(r["rank"], 1),
                )
                ax2.plot(S, rk, color=c, lw=2, marker="o", ms=4)
                ax2.fill_between(S, rlo, rhi, color=c, alpha=0.15, lw=0)
                summary[g][str(p)]["rank_ratio"] = rk.tolist()
        for ax in (ax0, ax1):
            style(ax)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel("training states S (one shot each)")
        ax0.set_ylabel("overlap of top-K_99 eigenspaces")
        ax1.set_ylabel("J-weighted mode recovery")
        ax0.set_title(f"{g.capitalize()}, N = {n}: eigenvectors", loc="left", color=INK)
        ax1.set_title("share of Tr J in recovered modes", loc="left", color=INK)
        ax0.legend(frameon=False, fontsize=8, ncol=2)
        style(ax2)
        if g == "haar":
            ax2.set_xscale("log")
            ax2.set_yscale("log", base=2)
            ax2.set_xlabel("exact eigenvalue λ_k")
            ax2.set_ylabel("S at which mode k is half recovered")
            ax2.set_title("per-mode cost (pair estimator)", loc="left", color=INK)
            if pts:
                a = np.concatenate(pts)
                sl, ic = np.polyfit(np.log(a[:, 0]), np.log(a[:, 1]), 1)
                xx = np.logspace(np.log10(a[:, 0].min()), np.log10(a[:, 0].max()), 20)
                ax2.plot(xx, np.exp(ic) * xx**sl, color=INK, lw=1.2, ls="--")
                ax2.text(
                    0.97,
                    0.95,
                    f"S ∝ λ^{sl:.2f} (all p)",
                    transform=ax2.transAxes,
                    ha="right",
                    va="top",
                    color=INK,
                )
                summary[g]["alpha_half_all"] = float(-sl)
        else:
            ax2.axhline(1, color=INK2, lw=1, ls="--")
            ax2.set_xlabel("training states S (one shot each)")
            ax2.set_ylabel("learned rank / exact rank")
            ax2.set_title(
                "rank read from learned eigenvalues > 1/2", loc="left", color=INK
            )
    fig.tight_layout()
    fig.savefig(out / f"recovery_N{n}.png", dpi=200)
    plt.close(fig)


def fig_readout(
    data: dict, n: int, out: Path, summary: dict, show_p: list[float]
) -> None:
    gates = [g for g in ("haar", "clifford") if g in data]
    cols = [p for p in show_p if all(p in data[g] for g in gates)]
    fig, axes = plt.subplots(
        len(gates),
        len(cols) + 1,
        figsize=(3.6 * (len(cols) + 1), 3.6 * len(gates)),
        squeeze=False,
    )
    for row, g in enumerate(gates):
        for j, p in enumerate(cols):
            ax = axes[row, j]
            rs = data[g][p]
            S = sizes(rs)
            for key in ("onehot", "projected", "oracle"):
                m, lo, hi = med(
                    rs, lambda r, u, k=key: 1 - u["readout"][k] / u["readout"]["bound"]
                )
                ax.plot(
                    S,
                    m,
                    color=SERIES[key],
                    lw=2,
                    marker="o",
                    ms=4,
                    label=LABEL[key] if (row, j) == (0, 0) else None,
                )
                ax.fill_between(S, lo, hi, color=SERIES[key], alpha=0.15, lw=0)
                summary[g][str(p)][f"r2_{key}"] = m.tolist()
            kk, _, _ = med(rs, lambda r, u: u["readout"]["projected_k"])
            summary[g][str(p)]["projected_k"] = kk.tolist()
            ax.axhline(1, color=INK2, lw=1, ls="--")
            style(ax)
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"{g.capitalize()}, p = {p}", loc="left", color=INK)
            ax.set_xlabel("training states S")
            if j == 0:
                ax.set_ylabel("R² / Bayes bound")
        ax = axes[row, -1]
        for i, p in enumerate(sorted(data[g])):
            rs = data[g][p]
            S = sizes(rs)
            m, lo, hi = med(rs, lambda r, u: u["readout"]["off_support_share"])
            ax.plot(
                S,
                m,
                color=BLUES[i % len(BLUES)],
                lw=2,
                marker="o",
                ms=4,
                label=f"p = {p}",
            )
            summary[g][str(p)]["off_support_share"] = m.tolist()
            me, _, _ = med(rs, lambda r, u: u["readout"]["off_effective_share"])
            summary[g][str(p)]["off_effective_share"] = me.tolist()
        style(ax)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("training states S")
        ax.set_ylabel("share of one-hot error off supp J")
        ax.set_title(
            f"{g.capitalize()}: error outside the support", loc="left", color=INK
        )
        ax.legend(frameon=False, fontsize=7, ncol=2)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / f"readout_N{n}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[4])
    ap.add_argument("--show-p", type=float, nargs="+", default=[0.08, 0.16, 0.3])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n in args.n:
        data = load(args.runs, n)
        if not data:
            continue
        summary: dict = {}
        fig_recovery(data, n, args.out, summary)
        fig_readout(data, n, args.out, summary, args.show_p)
        (args.out / f"summary_N{n}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
