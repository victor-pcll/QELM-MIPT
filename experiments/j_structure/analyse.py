"""Figures and summary of the J-structure study.

    uv run python experiments/j_structure/analyse.py --runs RUNS --fisher FISHER_RUNS \
        --out FIGURES

``RUNS`` holds the outputs of ``run_clifford.py``; ``BORN10`` the ``N = 10``
run of ``experiments/born_budget`` (#407, moments only);
``FISHER_RUNS`` the runs of ``experiments/fisher_anatomy`` (#413, spectra of
single Haar circuits at ``N = 4, 6, 8``).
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

from QELM.evaluation.j_structure import spectral_shape  # noqa: E402

BLUES = {4: "#b6d5f8", 6: "#84b9f3", 8: "#519ced", 10: "#1757ac"}
BLUES_C = {16: "#b6d5f8", 32: "#84b9f3", 64: "#519ced", 128: "#1757ac"}
PART = {"read": "#257de0", "hidden": "#f47230", "destroyed": "#9aa0a6"}
P_C_HAAR, P_C_CLIFF = 0.17, 0.16
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)


def _sem(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0


# ---------------------------------------------------------------------------
# Haar
# ---------------------------------------------------------------------------


def haar(fisher: Path, born10: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for n in (4, 6, 8):
        f = fisher / f"haar_N{n}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        ps = sorted(d["runs"], key=float)
        rows = []
        for p in ps:
            circ = d["runs"][p]
            tr = np.array([c["tr_j"] for c in circ])
            pr = np.array([c["tr_j"] ** 2 / c["tr_j2"] for c in circ])
            shapes = [spectral_shape(np.array(c["mu"])) for c in circ]
            core = np.array([s["core"] for s in shapes])
            rows.append(
                (
                    float(p),
                    tr.mean() / (2**n - 1),
                    pr.mean() / (2**n - 1),
                    _sem(pr) / (2**n - 1),
                    np.mean(core / np.maximum(tr, 1e-12)),
                )
            )
            if p == min(ps, key=lambda q: abs(float(q) - P_C_HAAR)):
                mus = np.array([np.sort(np.clip(c["mu"], 0, None))[::-1] for c in circ])
                k = np.arange(1, mus.shape[1] + 1) / (2**n - 1)
                med = np.median(mus, axis=0)
                keep = med > 1e-7
                ax[0].plot(
                    k[keep],
                    med[keep],
                    color=BLUES[n],
                    lw=1.6,
                    label=f"N = {n}, p = {float(p):.2f}",
                )
        r = np.array(rows)
        ax[1].plot(
            r[:, 0], r[:, 1], "o-", color=BLUES[n], ms=4, lw=1.5, label=f"N = {n}"
        )
        ax[2].errorbar(
            r[:, 0],
            r[:, 2],
            r[:, 3],
            fmt="o-",
            color=BLUES[n],
            ms=4,
            lw=1.5,
            label=f"N = {n}",
        )
        summary[f"N{n}"] = {
            "p": r[:, 0].tolist(),
            "trj_norm": r[:, 1].tolist(),
            "pr_over_2N": r[:, 2].tolist(),
            "pr_over_2N_sem": r[:, 3].tolist(),
            "core_share": r[:, 4].tolist(),
        }
    # N = 10: moments of #407 (10 circuits, S = 128 records, unbiased Tr J^2).
    f10 = born10
    if f10.exists():
        d = json.loads(f10.read_text())
        n = d["n"]
        rows = []
        for p in sorted(d["runs"], key=float):
            circ = d["runs"][p]
            tr = np.array([c["tr_j"] for c in circ])
            pr = np.array([c["tr_j"] ** 2 / c["tr_j2"] for c in circ])
            rows.append(
                (
                    float(p),
                    tr.mean() / (2**n - 1),
                    pr.mean() / (2**n - 1),
                    _sem(pr) / (2**n - 1),
                )
            )
        r = np.array(rows)
        ax[1].plot(
            r[:, 0], r[:, 1], "o-", color=BLUES[10], ms=4, lw=1.5, label="N = 10"
        )
        ax[2].errorbar(
            r[:, 0],
            r[:, 2],
            r[:, 3],
            fmt="o-",
            color=BLUES[10],
            ms=4,
            lw=1.5,
            label=f"N = 10 ({len(circ)} circ., S = {d['records']})",
        )
        summary["N10"] = {
            "p": r[:, 0].tolist(),
            "trj_norm": r[:, 1].tolist(),
            "pr_over_2N": r[:, 2].tolist(),
            "pr_over_2N_sem": r[:, 3].tolist(),
        }
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel=r"rang $k / (2^N - 1)$",
        ylabel=r"$\mu_k$ (médiane sur circuits)",
        title=r"(a) spectre ordonné de $J$ près de $p_c$",
    )
    ax[0].axvline(1, color="0.6", ls=":", lw=1)
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].set(
        xlabel="$p$",
        ylabel=r"$\mathrm{Tr}\,J / (2^N - 1)$",
        title=r"(b) trace : la transition de purification",
    )
    ax[2].axhline(1, color="0.4", ls="--", lw=1)
    ax[2].text(
        0.33, 0.3, "borne des effets\ncommutants (Clifford)", fontsize=7, color="0.3"
    )
    ax[2].set(
        xlabel="$p$",
        ylabel=r"$\mathrm{PR}/(2^N - 1)$",
        title=r"(c) $\mathrm{PR} = (\mathrm{Tr}J)^2/\mathrm{Tr}J^2$",
    )
    for a in ax[1:]:
        a.axvline(P_C_HAAR, color="0.75", lw=1, ls=":")
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "haar_spectrum.png", dpi=160)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# Clifford brickwork
# ---------------------------------------------------------------------------


def brickwork(runs: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for n, color in BLUES_C.items():
        f = runs / f"brickwork_N{n}.json"
        if not f.exists():
            continue
        rows = [r for c in json.loads(f.read_text())["circuits"] for r in c]
        by = defaultdict(list)
        for r in rows:
            by[r["p"]].append(r)
        ps = sorted(by)
        delta = [np.mean([r["delta"] for r in by[p]]) / n for p in ps]
        ell = "4"
        bud = np.array(
            [np.mean([r["budget_in"][ell] for r in by[p]], axis=0) for p in ps]
        )
        bud_out = np.array(
            [np.mean([r["budget_out"][ell] for r in by[p]], axis=0) for p in ps]
        )
        dist_in = [
            np.median([r["d_in"] for r in by[p] if r["delta"] > 0] or [np.nan])
            for p in ps
        ]
        dist_out = [
            np.median([r["d_out"] for r in by[p] if r["delta"] > 0] or [np.nan])
            for p in ps
        ]
        frac_coded = [np.mean([r["delta"] > 0 for r in by[p]]) for p in ps]
        lread = [np.mean([r["l_read"] for r in by[p]]) for p in ps]
        ax[0].plot(ps, delta, "o-", color=color, ms=4, lw=1.5, label=f"N = {n}")
        share = np.array(delta)
        ok = share > 0.01
        ax[1].plot(
            np.array(ps)[ok],
            bud[ok, 1] / share[ok],
            "o-",
            color=color,
            ms=4,
            lw=1.5,
            label=f"N = {n}",
        )
        ax[1].plot(
            np.array(ps)[ok],
            bud_out[ok, 1] / share[ok],
            "s--",
            color=color,
            ms=3,
            lw=1,
            mfc="white",
        )
        ax[2].plot(ps, dist_in, "o-", color=color, ms=4, lw=1.5, label=f"N = {n}")
        ax[2].plot(ps, dist_out, "s--", color=color, ms=3, lw=1, mfc="white")
        ax[3].plot(ps, bud[:, 0], "o-", color=color, ms=4, lw=1.5, label=f"N = {n}")
        summary[f"N{n}"] = {
            "p": ps,
            "delta_over_N": delta,
            "budget_l4_in": bud.tolist(),
            "budget_l4_out": bud_out.tolist(),
            "d_in_median": dist_in,
            "d_out_median": dist_out,
            "fraction_with_hidden": frac_coded,
            "l_read_mean": lread,
            "circuits": len(by[ps[0]]),
        }
        if n == max(k for k in BLUES_C if (runs / f"brickwork_N{k}.json").exists()):
            summary["largest"] = n
    ax[0].set(
        xlabel="$p$", ylabel=r"$\Delta / N$", title=r"(a) qubits non lus $\Delta/N$"
    )
    ax[1].axhline(1, color="0.4", ls="--", lw=1)
    ax[1].set(
        xlabel="$p$",
        ylabel=r"part cachée (l = 4) / $(\Delta/N)$",
        title="(b) caché local / caché moyen, intervalle de 4 sites\n"
        "(— entrée, -- sortie ; 1 = réparti uniformément)",
    )
    ax[2].set(
        xlabel="$p$",
        ylabel="distance contiguë (médiane)",
        yscale="log",
        title="(c) distance du code caché\n(— entrée, -- sortie ; circuits avec Δ > 0)",
    )
    ax[3].set(
        xlabel="$p$",
        ylabel="part lue (l = 4)",
        title="(d) part lue d'un intervalle de 4 sites",
    )
    for a in ax:
        a.axvline(P_C_CLIFF, color="0.75", lw=1, ls=":")
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "brickwork_budget.png", dpi=160)
    plt.close(fig)

    # Budget profile against l at three p for the largest N.
    n = summary.get("largest")
    if n:
        rows = [
            r
            for c in json.loads((runs / f"brickwork_N{n}.json").read_text())["circuits"]
            for r in c
        ]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
        for a, p in zip(ax, (0.06, 0.14, 0.24), strict=True):
            rs = [r for r in rows if abs(r["p"] - p) < 1e-9]
            ls = sorted(int(k) for k in rs[0]["budget_in"])
            b = np.array(
                [np.mean([r["budget_in"][str(l_)] for r in rs], axis=0) for l_ in ls]
            )
            bottom = np.zeros(len(ls))
            for j, (name, col) in enumerate(PART.items()):
                a.bar(
                    range(len(ls)),
                    b[:, j],
                    bottom=bottom,
                    color=col,
                    width=0.8,
                    edgecolor="white",
                    linewidth=1,
                    label=name,
                )
                bottom += b[:, j]
            a.set_xticks(range(len(ls)), [str(l_) for l_ in ls])
            a.set(xlabel="longueur l de l'intervalle", title=f"p = {p}, N = {n}")
        ax[0].set_ylabel("part des 2l générateurs")
        ax[0].legend(
            ["lu", "caché", "détruit"], frameon=False, fontsize=8, loc="upper right"
        )
        fig.tight_layout()
        fig.savefig(out / "brickwork_profile.png", dpi=160)
        plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# Symmetric cluster
# ---------------------------------------------------------------------------


CUTS = {
    "0.3": ("cluster_N{n}.json", (0.094, 0.36)),
    "0.1": ("cluster_pu0.1_N{n}.json", (0.418,)),
}
"""File pattern and phase boundaries (#448) of each cut ``p_u``."""


def cluster(runs: Path, out: Path, pu: str) -> dict[str, Any]:
    pattern, bounds = CUTS[pu]
    summary: dict[str, Any] = {}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    cols = {32: "#84b9f3", 64: "#519ced", 128: "#1757ac"}
    for n, color in cols.items():
        f = runs / pattern.format(n=n)
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        rows = [r for c in d["circuits"] for r in c if r["T"] == 2 * n]
        by = defaultdict(list)
        for r in rows:
            by[r["ps"]].append(r)
        ps = sorted(by)
        delta = [np.mean([r["delta"] for r in by[p]]) for p in ps]
        both = [np.mean([r["charges"]["both"] for r in by[p]]) for p in ps]
        even = [np.mean([r["charges"]["even"] for r in by[p]]) for p in ps]
        edge = [np.mean([(r["in_L"][1] + r["in_R"][1]) / 2 for r in by[p]]) for p in ps]
        bulk = [np.mean([r["in_M"][1] for r in by[p]]) for p in ps]
        chl = [np.mean([r["in_L_charge"] for r in by[p]]) for p in ps]
        ax[0].plot(ps, delta, "o-", color=color, ms=4, lw=1.5, label=f"N = {n}")
        ax[1].plot(ps, even, "o-", color=color, ms=4, lw=1.5, label=f"N = {n}")
        ax[2].plot(ps, edge, "o-", color=color, ms=4, lw=1.5, label=f"N = {n}, bord")
        ax[2].plot(
            ps,
            bulk,
            "s--",
            color=color,
            ms=3,
            lw=1,
            mfc="white",
            label=f"N = {n}, milieu",
        )
        ax[3].plot(ps, chl, "o-", color=color, ms=4, lw=1.5, label=f"N = {n}")
        summary[f"N{n}"] = {
            "ps": ps,
            "delta": delta,
            "P_even_read": even,
            "P_even_P_odd_read": both,
            "hidden_edge_quarter": edge,
            "hidden_central_half": bulk,
            "hidden_charge_rank_L": chl,
            "circuits": len(by[ps[0]]),
            "pu": d["pu"],
        }
    titles = [
        r"(a) $\Delta$ (qubits d'entrée non lus)",
        r"(b) P(la charge $P_{\rm pair}$ est lue)",
        "(c) rang caché : quart de bord (—), moitié centrale (--)",
        "(d) charges portées par le caché du bord gauche",
    ]
    ylabels = [r"$\Delta$", "probabilité", "rang caché g(A)", "rang de charge (0 à 2)"]
    for a, t, y in zip(ax, titles, ylabels, strict=True):
        a.set(xlabel=f"$p_s$  ($p_u$ = {pu}, T = 2N)", ylabel=y, title=t)
        for x in bounds:
            a.axvline(x, color="0.75", lw=1, ls=":")
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"cluster_symmetry_pu{pu}.png", dpi=160)
    plt.close(fig)
    return summary


def longtime(runs: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    files = {n: runs / f"longtime_N{n}.json" for n in (16, 32, 64)}
    files = {n: f for n, f in files.items() if f.exists()}
    if not files:
        return summary
    cols = {16: "#b6d5f8", 32: "#519ced", 64: "#1757ac"}
    first = json.loads(next(iter(files.values())).read_text())
    points = sorted({(r["pu"], r["ps"]) for c in first["circuits"] for r in c})
    fig, ax = plt.subplots(
        2, len(points), figsize=(3.6 * len(points), 6.4), sharex=True
    )
    for n, f in files.items():
        rows = [r for c in json.loads(f.read_text())["circuits"] for r in c]
        for j, pt in enumerate(points):
            rs = [r for r in rows if (r["pu"], r["ps"]) == pt]
            ts = sorted({r["T"] for r in rs})
            delta = [np.mean([r["delta"] for r in rs if r["T"] == t]) for t in ts]
            read = [
                np.mean([r["charges"]["even"] for r in rs if r["T"] == t]) for t in ts
            ]
            x = np.array(ts) / n
            ax[0, j].plot(x, delta, "o-", color=cols[n], ms=4, lw=1.5, label=f"N = {n}")
            ax[1, j].plot(x, read, "o-", color=cols[n], ms=4, lw=1.5, label=f"N = {n}")
            summary[f"N{n}_pu{pt[0]}_ps{pt[1]}"] = {
                "T_over_N": x.tolist(),
                "delta": delta,
                "P_even_read": read,
            }
    for j, pt in enumerate(points):
        ax[0, j].set(
            title=f"$p_u$ = {pt[0]}, $p_s$ = {pt[1]}", xscale="log", ylabel=r"$\Delta$"
        )
        ax[1, j].set(
            xlabel="T / N",
            xscale="log",
            ylabel=r"P($P_{\rm pair}$ lue)",
            ylim=(-0.05, 1.05),
        )
        ax[0, j].set_xscale("log", base=2)
        ax[0, j].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "cluster_longtime.png", dpi=160)
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--fisher", type=Path, required=True)
    ap.add_argument("--born10", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "haar": haar(a.fisher, a.born10, a.out),
        "brickwork": brickwork(a.runs, a.out),
        "cluster": {pu: cluster(a.runs, a.out, pu) for pu in CUTS},
        "longtime": longtime(a.runs, a.out),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
