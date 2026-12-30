"""Figures and summary of the GF(2) readout sweep (see README.md).

uv run python experiments/gf2_readout/analyse.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {16: "#1f77b4", 32: "#ff7f0e", 64: "#2ca02c"}
P_C = 0.160


def load(runs: Path) -> dict[tuple[int, float], list[dict]]:
    rows: dict[tuple[int, float], list[dict]] = {}
    for f in sorted(runs.glob("N*_p*.json")):
        for o in json.loads(f.read_text()):
            rows.setdefault((o["n"], o["p"]), []).append(o)
    return rows


def sem(x: np.ndarray) -> float:
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("outputs/gf2_readout/runs"))
    ap.add_argument("--fig", type=Path, default=Path("experiments/gf2_readout/figures"))
    a = ap.parse_args()
    rows = load(a.runs)
    a.fig.mkdir(parents=True, exist_ok=True)
    sizes = sorted({n for n, _ in rows})
    summary = []
    for (n, p), L in sorted(rows.items()):
        last = [o["single"][-2] for o in L]  # S = 1.25 (n_bits + 1)
        summary.append(
            dict(
                n=n,
                p=p,
                circuits=len(L),
                nbits=float(np.mean([o["nbits"] for o in L])),
                rank=float(np.mean([o["single"][-1]["rank"] for o in L])),
                k=float(np.mean([o["k"] for o in L])),
                kprime_uniform=float(np.mean([o["kprime"][2] for o in L])),
                kprime_all=float(np.mean([o["kprime"][-1] for o in L])),
                batches=len(L[0]["kprime"]),
                exact_single=float(np.mean([o["exact_single"] for o in L])),
                trained_single=float(np.mean([s["trained"] for s in last])),
                false_pos=int(sum(s["false_pos"] for s in last)),
                missed=int(sum(s["missed"] for s in last)),
            )
        )
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    # (a) success against the budget
    for n in sizes:
        L = [o for (m, _), v in rows.items() if m == n for o in v]
        fr = [s["frac"] for s in L[0]["single"][:-1]]
        ok = [
            np.mean(
                [
                    o["single"][i]["false_pos"] == 0 and o["single"][i]["missed"] == 0
                    for o in L
                ]
            )
            for i in range(len(fr))
        ]
        ax[0].plot(
            fr, ok, "o-", color=COLORS.get(n), label=f"N = {n} ({len(L)} circuits)"
        )
    ax[0].set_xlabel(r"training states per batch $S / (n_{\rm bits} + 1)$")
    ax[0].set_ylabel("circuits where trained = Bayes")
    ax[0].set_title("(a) budget")
    ax[0].legend(fontsize=8)
    # (b) single-site score: Bayes vs trained
    for n in sizes:
        pts = [s for s in summary if s["n"] == n]
        ps = [s["p"] for s in pts]
        ex = [np.array([o["exact_single"] for o in rows[(n, s["p"])]]) for s in pts]
        ax[1].errorbar(
            ps,
            [e.mean() for e in ex],
            [sem(e) for e in ex],
            color=COLORS.get(n),
            ls="-",
            label=f"Bayes, N = {n}",
        )
        ax[1].plot(
            ps, [s["trained_single"] for s in pts], "x", color=COLORS.get(n), ms=8
        )
    ax[1].axvline(P_C, color="grey", ls=":")
    ax[1].set_xlabel("p")
    ax[1].set_ylabel("single-site score / max")
    ax[1].set_title("(b) single-site Pauli targets (x: trained)")
    ax[1].legend(fontsize=8)
    # (c) k and k'
    for n in sizes:
        pts = [s for s in summary if s["n"] == n]
        ps = [s["p"] for s in pts]
        ax[2].plot(
            ps,
            [s["k"] / n for s in pts],
            "-",
            color=COLORS.get(n),
            label=f"k / N, N = {n}",
        )
        ax[2].plot(
            ps,
            [s["kprime_all"] / n for s in pts],
            "--",
            color=COLORS.get(n),
            label=f"k' / N ({pts[0]['batches']} batches)",
        )
    ax[2].axvline(P_C, color="grey", ls=":")
    ax[2].set_xlabel("p")
    ax[2].set_ylabel("dimension / N")
    ax[2].set_title("(c) visible group: exact k, reached k'")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.fig / "gf2_readout.png", dpi=150)
    (a.fig.parent / "summary.json").write_text(json.dumps(summary, indent=1))
    for s in summary:
        print(
            f"N={s['n']:3d} p={s['p']:.2f} c={s['circuits']:2d} "
            f"nbits={s['nbits']:7.1f} k={s['k']:5.1f} "
            f"k'3={s['kprime_uniform']:5.1f} k'={s['kprime_all']:5.1f} "
            f"bayes1={s['exact_single']:.3f} trained1={s['trained_single']:.3f} "
            f"fp={s['false_pos']} miss={s['missed']}"
        )


if __name__ == "__main__":
    main()
