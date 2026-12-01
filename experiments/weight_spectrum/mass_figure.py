#!/usr/bin/env python3
"""Figure of the mass <k>_ell of the elements of length ell (Clifford, #392).

Reads ``runs/mass_clifford_N*.json`` (:mod:`mass`) and writes
``figures/mass.png`` and ``figures/mass.json``.

    uv run python experiments/weight_spectrum/mass_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
SHOW = {0.05: "#2171b5", 0.16: "k", 0.25: "#fb6a4a", 0.5: "#cb181d",
        0.9: "#67000d"}  # fmt: skip
MIN_COUNT = 20  # intervals with an element of length ell, over all circuits


def main() -> None:
    path = max(HERE.glob("runs/mass_clifford_N*.json"), key=lambda q: q.stat().st_size)
    d = json.loads(path.read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    per_p: dict[float, object] = {}
    summary = {"N": d["n"], "per_p": per_p}
    slopes = {}
    for row in d["per_p"]:
        s, c = np.array(row["sum_k"]), np.array(row["count"])
        ell = np.arange(len(s))
        ok = c >= MIN_COUNT
        ok[:2] = False
        k = np.where(ok, s / np.maximum(c, 1), np.nan)
        fit = ok & (ell >= 4)
        slope = np.polyfit(ell[fit], k[fit], 1)[0] if fit.sum() >= 3 else np.nan
        slopes[row["p"]] = slope
        per_p[row["p"]] = {"ell": ell[ok].tolist(), "k": k[ok].tolist(),
                                     "slope": slope}  # fmt: skip
        if row["p"] in SHOW:
            col = SHOW[row["p"]]
            a.plot(ell[ok], k[ok], "o", ms=3.5, color=col, label=f"p = {row['p']}")
            b.plot(ell[ok], k[ok] / ell[ok], "o-", ms=3.5, lw=1, color=col,
                   label=f"p = {row['p']}")  # fmt: skip
    lmax = 32
    xx = np.linspace(2, lmax, 50)
    a.plot(
        xx,
        2 + 0.75 * (xx - 2),
        color="0.4",
        ls="--",
        lw=1,
        label=r"$2 + \frac{3}{4}(\ell - 2)$: interior sites non-identity w.p. 3/4",
    )
    a.plot(xx, xx, color="0.7", ls=":", lw=1, label=r"bound $k \leq \ell$")
    b.plot(xx, (2 + 0.75 * (xx - 2)) / xx, color="0.4", ls="--", lw=1)
    b.axhline(0.75, color="0.7", ls=":", lw=1)
    a.set_xlabel(r"length $\ell$ (sites)", fontsize=11)
    a.set_ylabel(r"mean weight $\langle k \rangle_\ell$", fontsize=11)
    a.set_title(r"(a) mass of the elements of length exactly $\ell$", fontsize=11)
    a.legend(fontsize=8.5, frameon=False, loc="upper left")
    a.set_xlim(0, lmax + 1)
    a.set_ylim(0, lmax + 1)
    b.set_xlabel(r"length $\ell$ (sites)", fontsize=11)
    b.set_ylabel(r"$\langle k \rangle_\ell / \ell$", fontsize=11)
    b.set_title(
        r"(b) same, divided by $\ell$: close to the 3/4 law at every $p$", fontsize=11
    )
    b.set_xscale("log")
    b.set_xticks([2, 5, 10, 20, 32])
    b.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_ylim(0.6, 1.02)
    b.legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle(f"Clifford, N = {d['n']}, no final readout, T = 4N, "
                 f"{d['samples']} circuits per p; points with fewer than "
                 f"{MIN_COUNT} intervals dropped", fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "mass.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (HERE / "figures" / "mass.json").write_text(json.dumps(summary, indent=1))
    print({p: round(v, 3) for p, v in slopes.items()})


if __name__ == "__main__":
    main()
