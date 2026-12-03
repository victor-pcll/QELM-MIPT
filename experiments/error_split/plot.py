#!/usr/bin/env python3
"""Histograms of E_circuit, E_stat and E_total against p (Haar and Clifford).

Reads ``split_N<N>.npz`` of ``run.py`` and writes in ``--fig``:

- ``split_hist_K<K>_<kind>.png``: one column per ``p``, rows ``E_circuit``,
  ``E_stat(K)``, ``E_total(K)``; Haar and Clifford on the same axes;
  distribution over circuits x targets; vertical line = mean.
- ``stat_hist_K_<kind>.png``: ``E_stat`` of Haar for several ``K``.
- ``split_mean_<kind>.png``: mean ``E_circuit`` and ``E_circuit + E_stat(K)``
  against ``p`` for several ``K``.
- ``split_summary.json``: means, quantiles and histograms of every panel, the
  largest violation of the identity and the ``S / 2`` check.

``lambda = 1 / (K sigma^2)`` with the flat prior ``sigma^2 = 1``.

    uv run python experiments/error_split/plot.py --data outputs/error_split --n 4
    uv run python experiments/error_split/plot.py --n 6 \\
        --data outputs/error_split/N6_haar outputs/error_split/N6_clifford
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"haar": "#2a78d6", "clifford": "#eb6834"}
LABELS = {"haar": "Haar", "clifford": "Clifford"}
K_COLORS = ["#1baf7a", "#eda100", "#e34948", "#6250d6"]
P_SHOW = [0.04, 0.12, 0.20, 0.30, 0.40, 0.50]
K_SHOW = [10, 100, 1000, 10000]
MUTED, GRID = "#6b6a63", "#e1e0d9"
BINS = np.linspace(0.0, 1.0, 41)


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def lam_index(meta: dict, k: float) -> int:
    lams = np.array(meta["lambdas"])
    i = int(np.argmin(np.abs(np.log(lams) - np.log(1.0 / k))))
    if abs(np.log(lams[i] * k)) > 1e-6:
        raise ValueError(f"lambda = 1/{k} is not on the grid.")
    return i


def terms(raw: dict, gate: str, ip: int, kind: str, il: int) -> dict[str, np.ndarray]:
    """Flattened samples (circuits x targets) of the three terms."""
    circ = raw[f"{gate}_{ip}_{kind}_circuit"].astype(float).ravel()
    stat = raw[f"{gate}_{ip}_{kind}_stat"][il].astype(float).ravel()
    return {"circuit": circ, "stat": stat, "total": circ + stat}


NAMES = {
    "circuit": r"$E_{\rm circuit} = 1 - R^2(\infty)$",
    "stat": r"$E_{\rm stat} = R^2(\infty) - R^2(K,\lambda)$",
    "total": r"$E_{\rm total} = 1 - R^2(K,\lambda)$",
}


def hist_figure(raw: dict, meta: dict, kind: str, k: int, path: Path) -> None:
    ps = meta["p"]
    cols = [i for i, p in enumerate(ps) if any(abs(p - s) < 1e-9 for s in P_SHOW)]
    il = lam_index(meta, k)
    fig, axes = plt.subplots(3, len(cols), figsize=(2.9 * len(cols), 7.2))
    fig.patch.set_facecolor("white")
    for c, ip in enumerate(cols):
        for gate in meta["gates"]:
            t = terms(raw, gate, ip, kind, il)
            for r, term in enumerate(("circuit", "stat", "total")):
                ax = axes[r, c]
                x = t[term]
                w = np.full(x.size, 1.0 / x.size)
                ax.hist(
                    x,
                    bins=BINS,
                    weights=w,
                    color=COLORS[gate],
                    alpha=0.5,
                    label=LABELS[gate],
                )
                ax.axvline(x.mean(), color=COLORS[gate], lw=1.5)
        for r in range(3):
            ax = axes[r, c]
            style(ax)
            ax.set_xlim(0, 1)
            if c == 0:
                ax.set_ylabel(NAMES[r_term(r)] + "\nfraction", fontsize=8)
            if r == 2:
                ax.set_xlabel("part of Var y", fontsize=8, color=MUTED)
        axes[0, c].set_title(f"p = {ps[ip]:.2f}", fontsize=11)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left")
    target = (
        "t isotropic on all 4^N - 1 strings"
        if kind == "isotropic"
        else ("t isotropic on strings of weight <= 2")
    )
    fig.suptitle(
        f"Error split, N = {meta['n']}, T = {meta['depth']}, no final readout, "
        f"K = {k} shots per input, lambda = 1/K (sigma^2 = 1), {target}  "
        f"({meta['circuits']} circuits x {meta['targets']} targets per p)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def r_term(r: int) -> str:
    return ("circuit", "stat", "total")[r]


def stat_k_figure(raw: dict, meta: dict, kind: str, path: Path) -> None:
    ps = meta["p"]
    cols = [i for i, p in enumerate(ps) if any(abs(p - s) < 1e-9 for s in P_SHOW)]
    fig, axes = plt.subplots(
        len(meta["gates"]),
        len(cols),
        figsize=(2.9 * len(cols), 2.6 * len(meta["gates"]) + 0.6),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    for g, gate in enumerate(meta["gates"]):
        for c, ip in enumerate(cols):
            ax = axes[g, c]
            for kc, k in zip(K_COLORS, K_SHOW, strict=True):
                x = terms(raw, gate, ip, kind, lam_index(meta, k))["stat"]
                ax.hist(
                    x,
                    bins=BINS,
                    weights=np.full(x.size, 1.0 / x.size),
                    histtype="step",
                    lw=1.4,
                    color=kc,
                    label=f"K = {k}",
                )
            style(ax)
            ax.set_xlim(0, 1)
            if g == 0:
                ax.set_title(f"p = {ps[ip]:.2f}", fontsize=11)
            if c == 0:
                ax.set_ylabel(
                    f"{LABELS[gate]}\n" + r"$E_{\rm stat}$ fraction", fontsize=8
                )
            if g == len(meta["gates"]) - 1:
                ax.set_xlabel("part of Var y", fontsize=8, color=MUTED)
    axes[0, -1].legend(frameon=False, fontsize=7)
    fig.suptitle(
        f"E_stat = R^2(inf) - R^2(K, 1/K) for several K, N = {meta['n']}, "
        f"{kind} targets",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def mean_figure(raw: dict, meta: dict, kind: str, path: Path) -> None:
    ps = np.array(meta["p"])
    fig, axes = plt.subplots(
        1, len(meta["gates"]), figsize=(5.2 * len(meta["gates"]), 3.8), squeeze=False
    )
    fig.patch.set_facecolor("white")
    for g, gate in enumerate(meta["gates"]):
        ax = axes[0, g]
        circ = np.array(
            [terms(raw, gate, i, kind, 0)["circuit"].mean() for i in range(len(ps))]
        )
        ax.fill_between(
            ps, 0, circ, color="#c3c2b7", alpha=0.6, label=r"$E_{\rm circuit}$"
        )
        ax.plot(ps, circ, color="k", lw=1.5)
        for kc, k in zip(K_COLORS, K_SHOW, strict=True):
            il = lam_index(meta, k)
            tot = np.array(
                [terms(raw, gate, i, kind, il)["total"].mean() for i in range(len(ps))]
            )
            ax.plot(
                ps,
                tot,
                "o-",
                ms=3,
                color=kc,
                label=r"$E_{\rm circuit}+E_{\rm stat}$, " + f"K = {k}",
            )
        style(ax)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, ps.max())
        ax.set_xlabel("p", fontsize=9)
        ax.set_ylabel("mean error (part of Var y)", fontsize=9)
        ax.set_title(LABELS[gate], fontsize=11)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(
        f"Mean error split, N = {meta['n']}, T = {meta['depth']}, {kind} targets, "
        "lambda = 1/K",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def summary(raw: dict, meta: dict) -> dict:
    out: dict = {"meta": meta, "panels": {}}
    worst_half = 0.0
    for gate in meta["gates"]:
        for ip, p in enumerate(meta["p"]):
            rank = raw[f"{gate}_{ip}_rank"]
            half = raw[f"{gate}_{ip}_rank_half"]
            entry: dict = {
                "rank_mean": float(rank.mean()),
                "rank_values": sorted({int(r) for r in rank}),
                "rank_half_equal": float(np.mean(rank == half)),
                "tr_j_mean": float(raw[f"{gate}_{ip}_tr_j"].mean()),
            }
            for kind in meta["kinds"]:
                for k in K_SHOW:
                    il = lam_index(meta, k)
                    t = terms(raw, gate, ip, kind, il)
                    half_stat = raw[f"{gate}_{ip}_{kind}_stat_half"][il].astype(float)
                    rel = abs(half_stat.mean() - t["stat"].mean())
                    worst_half = max(worst_half, rel)
                    entry[f"{kind}_K{k}"] = {
                        term: {
                            "mean": float(x.mean()),
                            "q05_q50_q95": np.quantile(x, [0.05, 0.5, 0.95]).tolist(),
                            "hist": np.histogram(x, bins=BINS)[0].tolist(),
                        }
                        for term, x in t.items()
                    } | {"stat_mean_half_records": float(half_stat.mean())}
            out["panels"][f"{gate}_p{p:.2f}"] = entry
    out["bins"] = BINS.tolist()
    out["largest_shift_of_mean_E_stat_with_S_half"] = worst_half
    return out


def load(folders: list[Path], n: int) -> tuple[dict, dict]:
    """Merge the ``split_N<n>.npz`` of several folders (same ``p`` grid)."""
    raw: dict = {}
    meta: dict = {}
    for folder in folders:
        part = dict(np.load(folder / f"split_N{n}.npz"))
        m = json.loads(str(part.pop("meta")))
        if meta and m["p"] != meta["p"]:
            raise ValueError("The folders do not share the same p grid.")
        gates = meta.get("gates", []) + [
            g for g in m["gates"] if g not in meta.get("gates", [])
        ]
        meta = m | {"gates": gates}
        raw |= part
    return raw, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[Path("outputs/error_split")],
        help="One or several folders (e.g. one per gate set), merged.",
    )
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--fig", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    args.fig.mkdir(parents=True, exist_ok=True)
    raw, meta = load(args.data, args.n)
    suffix = f"N{args.n}"
    for kind in meta["kinds"]:
        for k in (100, 1000):
            hist_figure(
                raw, meta, kind, k, args.fig / f"split_hist_{suffix}_K{k}_{kind}.png"
            )
        stat_k_figure(raw, meta, kind, args.fig / f"stat_hist_{suffix}_{kind}.png")
        mean_figure(raw, meta, kind, args.fig / f"split_mean_{suffix}_{kind}.png")
    (args.fig / f"split_summary_{suffix}.json").write_text(
        json.dumps(summary(raw, meta), indent=1)
    )


if __name__ == "__main__":
    main()
