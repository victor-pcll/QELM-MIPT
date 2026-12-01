#!/usr/bin/env python3
"""Figure of k*(p, N): fewest record bits that read one input qubit (Clifford).

Reads ``runs/kstar_N*.json`` (:mod:`kstar`) and writes
``figures/kstar.png``, ``figures/kstar_freeze.png`` (linear ``k*(p)``
with the line ``k = 2``) and ``figures/kstar.json``. For site ``i`` of a
circuit, the qubit is readable when one of ``X_i, Z_i, Y_i`` is in the effect
group ``G``; ``G`` is abelian, so at most one of the three is. Then ``k*`` is
that Pauli's minimal parity weight. Errors: bootstrap over circuits.

    uv run python experiments/weight_spectrum/kstar_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "figures"
P_C = 0.1606
N_BOOT = 400
N_DEPTH = 8  # size of the depth scan
STYLE = {"ms": 4, "lw": 1.2, "elinewidth": 0.8, "capsize": 0}
FIXED_P = {0.0: "#08306b", 0.05: "#4292c6", 0.175: "k", 0.35: "#ef3b2c",
           0.9: "#99000d"}  # fmt: skip


def load(n_depth: int | None = None) -> dict[int, dict[str, Any]]:
    """``{N: {"p", "w"}}`` at ``T = 2N``, or ``{T: ...}`` at ``N = n_depth``.

    ``w`` has shape ``(circuits, n_p, 3, N)``, ``-1`` = unreadable.
    """
    out = {}
    for path in sorted(RUNS.glob("kstar_N*.json")):
        d = json.loads(path.read_text())
        if n_depth is None and d["depth"] == 2 * d["n"]:
            out[d["n"]] = {"p": d["p"], "w": np.array(d["w"])}
        elif n_depth is not None and d["n"] == n_depth:
            out[d["depth"]] = {"p": d["p"], "w": np.array(d["w"])}
    return dict(sorted(out.items()))


def per_circuit(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Per circuit and ``p``: readable sites, sum of ``k*`` over them, and the
    number of sites where two Paulis are readable (must be 0)."""
    ok = w >= 0
    both = ok.sum(axis=2) > 1
    k = np.where(ok, w, 0).sum(axis=2)  # one readable Pauli at most
    readable = ok.any(axis=2)
    return readable.sum(axis=2), np.where(readable, k, 0).sum(axis=2), int(both.sum())


def boot(num: np.ndarray, den: np.ndarray, rng: np.random.Generator) -> tuple:
    """Ratio of sums over circuits and its bootstrap error, per ``p``."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = num.sum(0) / den.sum(0)
        idx = rng.integers(0, len(num), (N_BOOT, len(num)))
        b = num[idx].sum(1) / den[idx].sum(1)
    return mean, np.nanstd(b, axis=0)


def freeze_figure(rng: np.random.Generator) -> None:
    """``kstar_freeze.png``: ``k*(p)`` on a linear axis, against N and T."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    sizes = load()
    depths = load(N_DEPTH)
    blues = [plt.get_cmap("Blues")(v) for v in np.linspace(0.45, 0.95, len(sizes))]
    reds = [plt.get_cmap("Reds")(v) for v in np.linspace(0.4, 0.95, len(depths))]
    for ax, runs, cols, kind in ((a, sizes, blues, "N"), (b, depths, reds, "T")):
        for (key, d), col in zip(runs.items(), cols, strict=True):
            ps = np.array(d["p"])
            cnt, ksum, _ = per_circuit(d["w"])
            ks, ke = boot(ksum, cnt, rng)
            good = np.isfinite(ks) & (cnt.sum(0) >= 10)
            if kind == "N":
                lab = f"N = {key}"
            else:
                r = key // N_DEPTH
                lab = "T = N" if r == 1 else f"T = {r}N"
            ax.errorbar(ps[good], ks[good], ke[good], marker="o", color=col,
                        label=lab, **STYLE)  # fmt: skip
        ax.axhspan(2, 4, color="0.92", zorder=0)
        ax.axhline(2, color="#238b45", lw=1.5, ls="-", zorder=1)
        ax.text(
            0.99,
            2.08,
            "k = 2: order-2 QELM decoder",
            color="#238b45",
            ha="right",
            fontsize=9,
            transform=ax.get_yaxis_transform(),
        )
        ax.axvline(P_C, color="0.4", ls="--", lw=0.9)
        ax.axvline(0.3, color="0.4", ls=":", lw=0.9)
        ax.text(P_C + 0.01, 7.6, "$p_c$", fontsize=9, color="0.3")
        ax.text(0.31, 7.6, r"$p = 0.3$ ($\xi \approx 3.7$)", fontsize=9, color="0.3")
        ax.set_xlim(-0.02, 0.92)
        ax.set_ylim(0, 8)
        ax.set_xlabel("measurement rate $p$", fontsize=11)
        ax.legend(fontsize=9, frameon=False, loc="upper right",
                  bbox_to_anchor=(1, 0.93))  # fmt: skip
    a.set_ylabel(r"$k^*$: fewest record bits that read $X_i$, $Z_i$ or $Y_i$",
                 fontsize=10.5)  # fmt: skip
    a.set_title("(a) against N, T = 2N", fontsize=11)
    b.set_title(f"(b) against depth T, N = {N_DEPTH}", fontsize=11)
    fig.suptitle("Clifford QELM, final Z readout: decoder mass $k^*$ (mean over "
                 "readable sites; grey band: 2 to 4)", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "kstar_freeze.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load()
    rng = np.random.default_rng(0)
    colors = [plt.get_cmap("Blues")(v) for v in np.linspace(0.45, 0.95, len(data))]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    a, b, c, e = axes.flat
    summary: dict[str, Any] = {"p_c": P_C, "T": "2N", "sizes": {}}
    for (n, d), col in zip(data.items(), colors, strict=True):
        ps = np.array(d["p"])
        cnt, ksum, both = per_circuit(d["w"])
        assert both == 0, "G is abelian: X_i and Z_i cannot both be readable"
        sites = np.full_like(cnt, n)
        pr, pr_e = boot(cnt, sites, rng)
        ks, ks_e = boot(ksum, cnt, rng)
        label = f"N = {n} ({len(cnt)} circuits)"
        a.errorbar(ps, pr, pr_e, marker="o", color=col, label=label, **STYLE)
        good = np.isfinite(ks) & (cnt.sum(0) >= 10)
        b.errorbar(ps[good], ks[good], ks_e[good], marker="o", color=col,
                   label=f"N = {n}", **STYLE)  # fmt: skip
        summary["sizes"][n] = {"p": ps.tolist(), "P_readable": pr.tolist(),
                               "P_err": pr_e.tolist(), "k_star": ks.tolist(),
                               "k_err": ks_e.tolist(),
                               "readable_sites": cnt.sum(0).tolist()}  # fmt: skip
    depths = load(N_DEPTH)
    reds = [plt.get_cmap("Reds")(v) for v in np.linspace(0.4, 0.95, len(depths))]
    summary["depth"] = {}
    for (t, d), col in zip(depths.items(), reds, strict=True):
        ps = np.array(d["p"])
        cnt, ksum, _ = per_circuit(d["w"])
        ks, ks_e = boot(ksum, cnt, rng)
        r = t // N_DEPTH
        lab = "T = N" if r == 1 else f"T = {r}N"
        c.errorbar(ps, ks, ks_e, marker="o", color=col, label=lab, **STYLE)
        summary["depth"][t] = {"p": ps.tolist(), "k_star": ks.tolist(),
                               "k_err": ks_e.tolist()}  # fmt: skip
    ns = np.array(list(data))
    for p, pcol in FIXED_P.items():
        ys, es = [], []
        for n in ns:
            j = data[n]["p"].index(p)
            s = summary["sizes"][n]
            ys.append(s["P_readable"][j])
            es.append(s["P_err"][j])
        ys_a, es_a = np.array(ys), np.array(es)
        pos = ys_a > 0
        e.errorbar(ns[pos], ys_a[pos], es_a[pos], marker="o", color=pcol,
                   label=f"p = {p}", **STYLE)  # fmt: skip
    nn = np.linspace(ns[0], ns[-1], 50)
    e.plot(nn, 3 * (2**nn - 1) / (4**nn - 1), color="0.5", ls=":", lw=1.0,
           label=r"random Clifford: $3(2^N-1)/(4^N-1)$")  # fmt: skip
    for ax in (a, b, c):
        ax.axvline(P_C, color="0.4", ls="--", lw=0.9)
        ax.set_xlabel("measurement rate $p$", fontsize=11)
        ax.set_xlim(-0.02, 0.92)
    a.text(P_C + 0.01, 0.005, f"$p_c$ = {P_C}", color="0.3", fontsize=9)
    a.set_ylabel(r"$P$(qubit $i$ readable)", fontsize=11)
    a.set_title("(a) one of $X_i, Z_i, Y_i$ is a parity of the record",
                fontsize=11)  # fmt: skip
    a.set_ylim(0, None)
    a.legend(fontsize=9, frameon=False, loc="upper left")
    a.text(0.98, 0.04, "never two of them: the effect group is abelian,\n"
           "so the full qubit is never readable", transform=a.transAxes,
           ha="right", fontsize=8.5, color="0.3")  # fmt: skip
    b.set_ylabel(r"$k^*$ (bits), mean over readable sites", fontsize=11)
    b.set_title(r"(b) $k^*$: fewest bits whose parity reads it", fontsize=11)
    b.set_ylim(0, None)
    b.legend(fontsize=9, frameon=False, loc="upper right")
    b.text(0.02, 0.03, "points with fewer than 10 readable sites dropped",
           transform=b.transAxes, fontsize=8, color="0.4")  # fmt: skip
    c.set_ylabel(r"$k^*$ (bits), mean over readable sites", fontsize=11)
    c.set_title(f"(c) $k^*$ against depth, N = {N_DEPTH}", fontsize=11)
    c.set_ylim(0, None)
    c.legend(fontsize=9, frameon=False, loc="upper right")
    e.set_yscale("log")
    e.set_xlabel("system size $N$", fontsize=11)
    e.set_ylabel(r"$P$(qubit $i$ readable)", fontsize=11)
    e.set_xticks(ns)
    e.set_title("(d) size dependence of (a) at fixed $p$", fontsize=11)
    e.legend(fontsize=8.5, frameon=False, loc="lower left")
    fig.suptitle("Clifford QELM, final Z readout (T = 2N unless stated): "
                 "fewest record bits that read one input qubit",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "kstar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (OUT / "kstar.json").write_text(json.dumps(summary, indent=1))
    freeze_figure(rng)
    for n, s in summary["sizes"].items():
        print(n, [f"{v:.3f}" for v in s["P_readable"]])
        print(" ", [f"{v:.2f}" for v in s["k_star"]])


if __name__ == "__main__":
    main()
