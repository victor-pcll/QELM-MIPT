#!/usr/bin/env python3
"""One figure for the "mass = length" bridge and the decoder mass k* (#392).

Reuses the runs of ``mass.py``, ``run.py --intervals`` and ``kstar.py``:

(a) mean weight ``<k>_ell`` of the elements of length exactly ``ell``
    (``runs/mass_clifford_N64.json``) against ``2 + 3/4 (ell - 2)``;
(b) mean mass of the generators, ``<k> = sum_ell rho(ell) k(ell) /
    sum_ell rho(ell)`` with ``k(1) = 1`` and ``k(ell) = 2 + 3/4 (ell - 2)``,
    for N = 64, 128, 256, with ``3/4 xi`` from ``xi_tail.json``;
(c) number of generators longer than ``N / 4`` in the whole system,
    ``N sum_{ell > N/4} rho(ell)``;
(d) decoder mass ``k*`` (fewest record bits whose parity reads one input
    Pauli, final Z readout, N = 8, T = N .. 8N) next to ``<k>`` of (b).

Writes ``figures/bridge.png`` and ``figures/bridge.json``.

    uv run python experiments/weight_spectrum/bridge.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import kstar_figure as kf  # type: ignore[import-not-found]  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xi_tail as xt  # type: ignore[import-not-found]  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
SIZES = (64, 128, 256)
P_C = 0.1606
STYLE: dict[str, Any] = {"ms": 3.2, "lw": 1.1, "elinewidth": 0.8, "capsize": 0}


def law(ell: np.ndarray) -> np.ndarray:
    return np.where(ell == 1, 1.0, 2 + 0.75 * (ell - 2))


def main() -> None:
    data = xt.load("clifford")
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.5, 0.95, len(SIZES))]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.4))
    a, b, c, d = axes.flat
    summary: dict[str, Any] = {"mass": {}, "long": {}, "kstar_T": {}}

    # (a) mass against length
    m = json.loads((HERE / "runs" / "mass_clifford_N64.json").read_text())
    shown = {0.05: "#2171b5", 0.16: "k", 0.25: "#fb6a4a", 0.5: "#99000d"}
    for row in m["per_p"]:
        if row["p"] not in shown:
            continue
        pcol = shown[row["p"]]
        s, cnt = np.array(row["sum_k"]), np.array(row["count"])
        ell = np.arange(len(s))
        ok = (cnt >= 20) & (ell >= 2)
        a.plot(ell[ok], s[ok] / cnt[ok], "o", ms=3.5, color=pcol,
               label=f"p = {row['p']}")  # fmt: skip
    xx = np.linspace(2, 32, 50)
    a.plot(xx, law(xx), color="0.3", ls="--", lw=1,
           label=r"$2 + \frac{3}{4}(\ell - 2)$")  # fmt: skip
    a.set_xlabel(r"generator length $\ell$ (sites)", fontsize=11)
    a.set_ylabel(r"mass $\langle k \rangle_\ell$ (non-identity sites)", fontsize=11)
    a.set_title("(a) claim 1: mass is set by length, at every p (N = 64)",
                fontsize=11)  # fmt: skip
    a.legend(fontsize=9, frameon=False, loc="upper left")

    # (b) mean mass of the generators, (c) generators longer than N/4
    xi = json.loads((OUT / "xi_tail.json").read_text())["clifford"]
    for n, col in zip(SIZES, cols, strict=True):
        ps = np.array(sorted(p for p in data[n] if p > 0))
        mass, longs = [], []
        for p in ps:
            r = data[n][p].mean(axis=0)
            ell = np.arange(1, len(r) + 1)
            mass.append((law(ell) * r).sum() / r.sum())
            longs.append(n * r[ell > n / 4].sum())
        b.plot(ps, mass, "o-", ms=3, lw=1.1, color=col, label=f"N = {n}")
        lp = np.array(longs)
        ok = lp > 1e-3  # below: rounding of the stored k(ell)
        c.plot(ps[ok], lp[ok], "o-", ms=3, lw=1.1, color=col, label=f"N = {n}")
        summary["mass"][n] = {"p": ps.tolist(), "k": mass}
        summary["long"][n] = {"p": ps.tolist(), "count": longs}
    x256 = xi[str(256)] if str(256) in xi else xi[256]
    px, xv = np.array(x256["p"]), np.array(x256["xi"], dtype=float)
    sel = (px > P_C) & np.isfinite(xv) & (xv >= 1)
    b.plot(px[sel], 0.75 * xv[sel], color="#cb181d", ls="--", lw=1.2,
           label=r"$\frac{3}{4}\xi(p)$, N = 256")  # fmt: skip
    b.axhline(1, color="0.6", ls=":", lw=1)
    b.text(
        0.98,
        1.08,
        "floor: one-site generators",
        ha="right",
        fontsize=8.5,
        color="0.4",
        transform=b.get_yaxis_transform(),
    )
    b.set_yscale("log")
    b.set_ylabel(r"mean mass of a generator $\langle k \rangle$", fontsize=11)
    b.set_title(r"(b) claim 2: bounded above $p_c$, grows slowly below",
                fontsize=11)  # fmt: skip
    b.legend(fontsize=9, frameon=False, loc="upper right")
    c.set_yscale("log")
    c.set_ylim(1e-3, 30)
    c.set_ylabel(r"generators longer than $N/4$ (whole system)", fontsize=11)
    c.set_title(r"(c) below $p_c$ only a handful span the box", fontsize=11)
    c.legend(fontsize=9, frameon=False, loc="upper right")
    for ax in (b, c, d):
        ax.axvline(P_C, color="0.4", ls="--", lw=0.9)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.set_xlabel("measurement rate $p$", fontsize=11)

    # (d) decoder mass k* against depth, with <k> of the generators
    depths = kf.load(kf.N_DEPTH)
    reds = [plt.get_cmap("Reds")(v) for v in np.linspace(0.4, 0.95, len(depths))]
    gen = np.random.default_rng(0)
    for (t, dd), col in zip(depths.items(), reds, strict=True):
        ps = np.array(dd["p"])
        cnt, ksum, _ = kf.per_circuit(dd["w"])
        ks, ke = kf.boot(ksum, cnt, gen)
        r_ = t // kf.N_DEPTH
        d.errorbar(ps, ks, ke, marker="o", color=col,
                   label=f"$k^*$, T = {'' if r_ == 1 else r_}N", **STYLE)  # fmt: skip
        summary["kstar_T"][t] = {"p": ps.tolist(), "k_star": ks.tolist()}
    mm = summary["mass"][256]
    d.plot(mm["p"], mm["k"], color=cols[-1], ls=":", lw=1.4,
           label=r"generator mass $\langle k \rangle$, N = 256")  # fmt: skip
    d.set_ylim(0, 8)
    d.set_ylabel("bits (k*) or sites (generator mass)", fontsize=11)
    d.set_title(f"(d) claim 3: decoder mass $k^*$ (N = {kf.N_DEPTH}, final Z "
                "readout)", fontsize=11)  # fmt: skip
    d.legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle("Clifford: is the mass of an operator its length, and is it "
                 "the mass of the decoder?", fontsize=12.5)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "bridge.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (OUT / "bridge.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
