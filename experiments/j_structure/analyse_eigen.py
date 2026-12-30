"""Figures of the eigenvectors of ``J`` (runs of ``run_eigen.py``).

    uv run python experiments/j_structure/analyse_eigen.py --runs RUNS --out FIGURES

``RUNS`` holds ``brickwork_N<N>.jsonl``, ``cluster_N<N>.jsonl`` and the
Clifford control ``clifford/brickwork_N<N>.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

P_COLORS = {
    0.04: "#c6dbef",
    0.08: "#9ecae1",
    0.12: "#6baed6",
    0.17: "#3182bd",
    0.22: "#08519c",
    0.30: "#08306b",
    0.40: "#000000",
}
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _binned(rank: np.ndarray, val: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.digitize(rank, edges) - 1
    return np.array(
        [
            val[idx == i].mean() if np.any(idx == i) else np.nan
            for i in range(len(edges) - 1)
        ]
    )


def brickwork(runs: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    sizes = [n for n in (6, 8) if (runs / f"brickwork_N{n}.jsonl").exists()]
    if not sizes:
        return summary
    fig, ax = plt.subplots(len(sizes), 4, figsize=(16, 3.6 * len(sizes)), squeeze=False)
    cliff = {n: _load(runs / "clifford" / f"brickwork_N{n}.jsonl") for n in sizes}
    for row, n in enumerate(sizes):
        rows = _load(runs / f"brickwork_N{n}.jsonl")
        by: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by[r["p"]].append(r)
        d = 2**n - 1
        edges = np.unique(np.round(np.logspace(0, np.log10(512), 14))).astype(float)
        centres = np.sqrt(edges[:-1] * edges[1:]) / d
        kappa_p, ps = [], sorted(by)
        stats: dict[str, Any] = {}
        for p in ps:
            rs = by[p]
            col = P_COLORS.get(p, "0.5")
            rank = np.concatenate([np.arange(1, len(r["mu"]) + 1) for r in rs])
            # Keep the modes resolved by the records (mu above 1/S).
            keep = np.concatenate(
                [np.asarray(r["mu"]) > 4.0 / r["records"] for r in rs]
            )
            mw = np.concatenate([r["mean_weight"] for r in rs])
            ipr = np.concatenate([r["ipr"] for r in rs])
            loc2 = np.concatenate([np.asarray(r["local"])[:, 1] for r in rs])
            y1 = _binned(rank[keep], mw[keep], edges)
            y2 = _binned(rank[keep], ipr[keep], edges)
            y3 = _binned(rank[keep], loc2[keep], edges)
            ax[row, 0].plot(
                centres, y1, "o-", color=col, ms=3, lw=1.3, label=f"p = {p}"
            )
            ax[row, 1].plot(centres, y2, "o-", color=col, ms=3, lw=1.3)
            ax[row, 2].plot(centres, y3, "o-", color=col, ms=3, lw=1.3)
            kap = [np.mean(r["kappa"]) for r in rs]
            kappa_p.append((np.mean(kap), np.std(kap) / np.sqrt(len(kap))))
            stats[str(p)] = {
                "circuits": len(rs),
                "mean_weight_binned": np.nan_to_num(y1).tolist(),
                "ipr_binned": np.nan_to_num(y2).tolist(),
                "local2_binned": np.nan_to_num(y3).tolist(),
                "kappa_top24": kappa_p[-1][0],
                "kappa_top24_sem": kappa_p[-1][1],
            }
        kp = np.array(kappa_p)
        ax[row, 3].errorbar(
            ps, kp[:, 0], kp[:, 1], fmt="o-", color="#257de0", ms=4, label="Haar"
        )
        if cliff[n]:
            cby: dict[float, list[float]] = defaultdict(list)
            for r in cliff[n]:
                cby[r["p"]].append(float(np.mean(r["kappa"])))
            cps = sorted(cby)
            ax[row, 3].plot(
                cps,
                [np.mean(cby[p]) for p in cps],
                "s--",
                color="#f47230",
                ms=4,
                label="Clifford",
            )
            stats["clifford_kappa"] = {str(p): float(np.mean(cby[p])) for p in cps}
        ax[row, 0].axhline(3 * n / 4, color="0.5", ls="--", lw=1)
        ax[row, 0].set(
            xscale="log",
            xlabel=r"rang $k/(2^N-1)$",
            ylabel="poids de Pauli moyen",
            title=f"(a) N = {n} : poids des vecteurs propres (-- aléatoire 3N/4)",
        )
        ax[row, 1].set(
            xscale="log",
            yscale="log",
            xlabel=r"rang $k/(2^N-1)$",
            ylabel=r"$1/\sum_a u_a^4$",
            title="(b) nombre de chaînes mélangées",
        )
        ax[row, 2].set(
            xscale="log",
            xlabel=r"rang $k/(2^N-1)$",
            ylabel="part sur 2 sites voisins",
            title="(c) localité : meilleure paire de sites",
        )
        ax[row, 3].set(
            xlabel="$p$",
            ylabel=r"$\bar\kappa$ (24 premiers)",
            title="(d) non-commutativité des observables lus",
            ylim=(-0.02, 0.6),
        )
        ax[row, 0].legend(frameon=False, fontsize=7)
        ax[row, 3].legend(frameon=False, fontsize=7)
        for a in ax[row, :3]:
            a.axvline(1, color="0.75", ls=":", lw=1)
        summary[f"N{n}"] = stats
    fig.tight_layout()
    fig.savefig(out / "eigen_brickwork.png", dpi=160)
    plt.close(fig)
    return summary


def cluster(runs: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    sizes = [n for n in (6, 8) if (runs / f"cluster_N{n}.jsonl").exists()]
    if not sizes:
        return summary
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    cols = {6: "#84b9f3", 8: "#1757ac"}
    for n in sizes:
        rows = _load(runs / f"cluster_N{n}.jsonl")
        by: dict[tuple[float, float, int], list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by[(r["pu"], r["ps"], r["T"] // n)].append(r)
        d = 2**n - 1
        cut = sorted(k for k in by if k[0] == 0.1 and k[2] == 2)
        if cut:
            x = [k[1] for k in cut]
            tr = [np.mean([r["tr_j"] / d for r in by[k]]) for k in cut]
            even = [np.mean([r["charges"]["even"] for r in by[k]]) for k in cut]
            odd = [np.mean([r["charges"]["odd"] for r in by[k]]) for k in cut]
            edge = [np.mean([r["edge_left_diag"] / 15 for r in by[k]]) for k in cut]
            ax[0].plot(x, tr, "o-", color=cols[n], ms=4, label=f"N = {n}")
            ax[1].plot(
                x, even, "o-", color=cols[n], ms=4, label=f"N = {n}, $P_{{pair}}$"
            )
            ax[1].plot(
                x,
                odd,
                "s--",
                color=cols[n],
                ms=3,
                mfc="white",
                label=f"N = {n}, $P_{{impair}}$",
            )
            ax[2].plot(x, edge, "o-", color=cols[n], ms=4, label=f"N = {n}")
            summary[f"N{n}_cut_pu0.1"] = {
                "ps": x,
                "trj_norm": tr,
                "J_Peven": even,
                "J_Podd": odd,
                "edge_left_mean_diag": edge,
                "circuits": len(by[cut[0]]),
            }
        lt = sorted(k for k in by if k[0] == 0.2 and k[1] == 0.0)
        if lt:
            x = [k[2] for k in lt]
            tr = [np.mean([r["tr_j"] / d for r in by[k]]) for k in lt]
            edge = [np.mean([r["edge_left_diag"] / 15 for r in by[k]]) for k in lt]
            even = [np.mean([r["charges"]["even"] for r in by[k]]) for k in lt]
            ax[3].plot(
                x, tr, "o-", color=cols[n], ms=4, label=rf"N = {n}, Tr J/(2^N-1)"
            )
            ax[3].plot(
                x,
                edge,
                "s--",
                color=cols[n],
                ms=3,
                mfc="white",
                label=f"N = {n}, bord gauche",
            )
            ax[3].plot(
                x, even, "^:", color=cols[n], ms=3, label=f"N = {n}, $J_{{P_{{pair}}}}$"
            )
            summary[f"N{n}_longtime_pu0.2_ps0"] = {
                "T_over_N": x,
                "trj_norm": tr,
                "edge_left_mean_diag": edge,
                "J_Peven": even,
            }
        pts = {"SPT": (0.2, 0.0, 2), "volume": (0.5, 0.2, 2), "trivial": (0.2, 0.6, 2)}
        summary[f"N{n}_points"] = {
            name: {
                "trj_norm": float(np.mean([r["tr_j"] / d for r in by[k]])),
                "pr": float(np.mean([r["tr_j"] ** 2 / r["tr_j2"] for r in by[k]])),
                "J_charges": {
                    c: float(np.mean([r["charges"][c] for r in by[k]]))
                    for c in ("even", "odd", "both")
                },
                "edge_left_mean_diag": float(
                    np.mean([r["edge_left_diag"] / 15 for r in by[k]])
                ),
                "charged_diag": float(np.max([r["charged_diag"] for r in by[k]])),
                "kappa_top24": float(np.mean([np.mean(r["kappa"]) for r in by[k]])),
                "circuits": len(by[k]),
            }
            for name, k in pts.items()
            if by.get(k)
        }
    ax[0].axhline(0.25, color="0.5", ls="--", lw=1)
    ax[0].set(
        xlabel="$p_s$ ($p_u$ = 0.1, T = 2N)",
        ylabel=r"Tr J/(2^N-1)",
        title="(a) score single-shot (-- : 1/4, deux bits de bord cachés)",
    )
    ax[1].set(
        xlabel="$p_s$ ($p_u$ = 0.1, T = 2N)",
        ylabel=r"$J_{PP}$",
        title="(b) lecture des charges : $J_{PP}$",
    )
    ax[2].set(
        xlabel="$p_s$ ($p_u$ = 0.1, T = 2N)",
        ylabel="moyenne de $J_{aa}$, a sur les sites 0-1",
        title="(c) lecture des observables du bord gauche",
    )
    ax[3].set(
        xlabel="T / N ($p_u$ = 0.2, $p_s$ = 0)",
        xscale="log",
        title="(d) temps longs, portes de Haar symétriques",
    )
    ax[3].set_xticks([2, 8, 32], ["2", "8", "32"])
    ax[3].minorticks_off()
    for a in ax:
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "eigen_cluster_haar.png", dpi=160)
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"brickwork": brickwork(a.runs, a.out), "cluster": cluster(a.runs, a.out)}
    (a.out / "summary_eigen.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
