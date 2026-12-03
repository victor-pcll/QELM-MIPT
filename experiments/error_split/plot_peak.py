#!/usr/bin/env python3
"""Peak of E_stat against p on a fine grid, Haar, N = 4 and 6.

For isotropic targets the mean over targets is exact from the spectrum of
``J`` alone (``E[z_i^2] = 1/D``, ``D = 4^N - 1``):

    E[E_stat] = (1/D) sum_i lambda / (s_i + lambda),   E[R^2(inf)] = rank / D.

Panels (linear axes, mean over circuits, bars = bootstrap standard error):
(a) ``E_stat`` at ``lambda = 1/K``; (b) ``E_stat / R^2(inf)`` (ratio of the
means); (c) position of the maximum (parabola through the largest point and
its two neighbours) against ``K``; (d) height of the maximum against ``K``.

    uv run python experiments/error_split/plot_peak.py \
        --data outputs/error_split/fine_N4 outputs/error_split/fine_N6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

K_SHOW = (10, 100, 1000)
K_COLORS = {10: "#1baf7a", 100: "#eda100", 1000: "#e34948"}
N_COLORS = {4: "#2a78d6", 6: "#eb6834"}
STYLE = {4: "-", 6: "--"}
BOOT = 400


def per_circuit(path: Path) -> dict:
    """``E_stat`` and ``R^2(inf)`` of each circuit (exact target average)."""
    raw = dict(np.load(path))
    meta = json.loads(str(raw.pop("meta")))
    n = meta["n"]
    d = 4**n - 1
    lams = np.array(meta["lambdas"])
    stat, r2 = [], []
    for ip in range(len(meta["p"])):
        mu = raw[f"haar_{ip}_mu"]
        rank = raw[f"haar_{ip}_rank"]
        s = np.zeros((len(rank), len(lams)))
        for c, r in enumerate(rank):
            v = mu[c, :r]
            s[c] = (lams[:, None] / (v[None, :] + lams[:, None])).sum(axis=1) / d
        stat.append(s)
        r2.append(rank / d)
    return {"n": n, "p": np.array(meta["p"]), "lambdas": lams, "stat": stat, "r2": r2}


def peak(ps: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Position and height of the maximum, parabola on three points."""
    i = int(np.clip(np.argmax(y), 1, len(y) - 2))
    a, b, c = np.polyfit(ps[i - 1 : i + 2], y[i - 1 : i + 2], 2)
    if a >= 0:
        j = int(np.argmax(y))
        return float(ps[j]), float(y[j])
    x = -b / (2 * a)
    return float(x), float(np.polyval([a, b, c], x))


def curves(d: dict, il: int, rng: np.random.Generator) -> dict:
    """Means, bootstrap errors and peak statistics at one ``lambda``."""
    ps = d["p"]
    st = np.array([s[:, il].mean() for s in d["stat"]])
    ratio = np.array(
        [s[:, il].mean() / r.mean() for s, r in zip(d["stat"], d["r2"], strict=True)]
    )
    boot_st, boot_ratio, boot_pk = [], [], []
    for _ in range(BOOT):
        bs, br = [], []
        for s, r in zip(d["stat"], d["r2"], strict=True):
            idx = rng.integers(len(r), size=len(r))
            bs.append(s[idx, il].mean())
            br.append(s[idx, il].mean() / max(r[idx].mean(), 1e-30))
        boot_st.append(bs)
        boot_ratio.append(br)
        boot_pk.append(peak(ps, np.array(bs)) + peak(ps, np.array(br)))
    bp = np.array(boot_pk)
    pk_st, pk_ratio = peak(ps, st), peak(ps, ratio)
    return {
        "stat": st,
        "stat_err": np.std(boot_st, axis=0),
        "ratio": ratio,
        "ratio_err": np.std(boot_ratio, axis=0),
        "peak_stat": pk_st,
        "peak_stat_err": (float(bp[:, 0].std()), float(bp[:, 1].std())),
        "peak_ratio": pk_ratio,
        "peak_ratio_err": (float(bp[:, 2].std()), float(bp[:, 3].std())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--fig", type=Path, default=Path(__file__).parent / "figures")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    sets = [
        per_circuit(f / f"split_N{n}.npz")
        for f in args.data
        for n in (4, 6)
        if (f / f"split_N{n}.npz").exists()
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    fig.patch.set_facecolor("white")
    summary: dict = {}
    ks = np.array([10 ** (e / 4) for e in range(0, 17)])  # K = 1 ... 1e4
    for d in sets:
        n, ps, lams = d["n"], d["p"], d["lambdas"]
        entry: dict = {"p": ps.tolist(), "circuits": len(d["r2"][0])}
        for k in K_SHOW:
            il = int(np.argmin(np.abs(np.log(lams * k))))
            c = curves(d, il, rng)
            axes[0].errorbar(
                ps,
                c["stat"],
                c["stat_err"],
                fmt=STYLE[n],
                marker="o",
                ms=3,
                color=K_COLORS[k],
                capsize=2,
                label=f"N = {n}, K = {k}",
            )
            axes[1].errorbar(
                ps,
                c["ratio"],
                c["ratio_err"],
                fmt=STYLE[n],
                marker="o",
                ms=3,
                color=K_COLORS[k],
                capsize=2,
            )
            entry[f"K{k}"] = {
                key: (v.tolist() if isinstance(v, np.ndarray) else v)
                for key, v in c.items()
            }
        pos, height, pos_e, height_e = [], [], [], []
        for k in ks:
            il = int(np.argmin(np.abs(np.log(lams * k))))
            c = curves(d, il, rng)
            pos.append(c["peak_ratio"][0])
            height.append(c["peak_ratio"][1])
            pos_e.append(c["peak_ratio_err"][0])
            height_e.append(c["peak_ratio_err"][1])
        kk = 1.0 / lams[[int(np.argmin(np.abs(np.log(lams * k)))) for k in ks]]
        axes[2].errorbar(
            np.log10(kk),
            pos,
            pos_e,
            marker="o",
            ms=3,
            color=N_COLORS[n],
            capsize=2,
            label=f"N = {n}",
        )
        axes[3].errorbar(
            np.log10(kk),
            height,
            height_e,
            marker="o",
            ms=3,
            color=N_COLORS[n],
            capsize=2,
            label=f"N = {n}",
        )
        entry["peak_ratio_vs_K"] = {
            "K": kk.tolist(),
            "position": pos,
            "position_err": pos_e,
            "height": height,
            "height_err": height_e,
        }
        summary[f"N{n}"] = entry
    axes[0].set_ylabel(r"$E_{\rm stat}$", fontsize=9)
    axes[0].set_title("(a) E_stat, λ = 1/K", fontsize=10)
    axes[1].set_ylabel(r"$E_{\rm stat} / R^2(\infty)$", fontsize=9)
    axes[1].set_title("(b) share of the learnable part lost", fontsize=10)
    axes[2].set_ylabel("p of the maximum of (b)", fontsize=9)
    axes[2].set_title("(c) peak position", fontsize=10)
    axes[2].axhline(0.17, color="#6b6a63", lw=0.8, ls=":")
    axes[2].text(0.05, 0.172, "p_c(Δ) ≈ 0.17", fontsize=7, color="#6b6a63")
    axes[3].set_ylabel("height of the maximum of (b)", fontsize=9)
    axes[3].set_title("(d) peak height", fontsize=10)
    for ax in axes[:2]:
        ax.set_xlabel("p", fontsize=9)
        ax.set_ylim(bottom=0)
    for ax in axes[2:]:
        ax.set_xlabel("log10 K", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    axes[3].set_ylim(0, 1)
    axes[2].set_ylim(0, 0.2)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.suptitle(
        "Haar, T = 4N, no final readout, isotropic targets (exact target average), "
        "σ² = 1, λ = 1/K; solid N = 4, dashed N = 6",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.fig.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig / "estat_peak.png", dpi=150, facecolor="white")
    (args.fig / "estat_peak.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
