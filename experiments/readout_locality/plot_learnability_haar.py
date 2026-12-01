#!/usr/bin/env python3
"""Flat and iid ``R^2(inf)`` of the mid-circuit record: Haar against Clifford.

Reads ``haar_learnability_N<N>.npz`` (``learnability_haar.py``, open
brickwork, ``T = 2N``, same masks for both gate sets) and writes
``learnability_haar.png``: top row Haar, ``R^2_flat(inf)`` and
``R^2_iid(inf)`` (bounded by 1, Haar effects span up to ``4^N``); bottom row
Clifford, the efficiencies ``eta`` (``R^2`` over its value for the
single-site ``Z`` group, ``(2^N - 1)/(4^N - 1)`` and
``((4/3)^N - 1)/(2^N - 1)``). Dashed lines: ``p_c = 0.168`` (Haar) and
``0.161`` (Clifford).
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

STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
P_C = {"haar": 0.168, "clifford": 0.161}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    args = ap.parse_args(argv)
    files = sorted(
        args.data.glob("haar_learnability_N*.npz"),
        key=lambda f: int(re.findall(r"N(\d+)", f.name)[0]),
    )
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, len(files))]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    summary: dict = {}
    for col, f in zip(cols, files, strict=True):
        d = np.load(f)
        n = int(json.loads(str(d["config"]))["n"])
        p, r2 = d["p"], d["r2"]  # (family, circuit, p, prior)
        norm = {
            0: (2.0**n - 1) / (4.0**n - 1),
            1: ((4.0 / 3.0) ** n - 1) / (2.0**n - 1),
        }
        entry = summary.setdefault(f"N{n}", {"p": [float(x) for x in p]})
        for fam in (0, 1):
            for prior in (0, 1):
                x = r2[fam, :, :, prior] / (norm[prior] if fam == 1 else 1.0)
                m, e = x.mean(0), x.std(0, ddof=1) / np.sqrt(x.shape[0])
                axes[fam, prior].errorbar(
                    p, m, e, fmt="o-", color=col, label=f"N = {n}", **STYLE
                )
                key = f"{['haar', 'clifford'][fam]}_{['flat', 'iid'][prior]}"
                entry[key] = [float(v) for v in m]
    titles = [
        [
            r"Haar, flat: $R^2_{\rm flat}(\infty)$",
            r"Haar, iid: $R^2_{\rm iid}(\infty)$",
        ],
        [
            r"Clifford, flat: $\eta_{\rm flat} = "
            r"R^2_{\rm flat}(\infty)/R^2_{\rm flat,\max}$",
            r"Clifford, iid: $\eta_{\rm iid} = "
            r"R^2_{\rm iid}(\infty)/R^2_{\rm iid,\max}$",
        ],
    ]
    for fam, name in enumerate(("haar", "clifford")):
        for prior in (0, 1):
            ax = axes[fam, prior]
            ax.axvline(P_C[name], color="0.35", lw=0.8, ls="--")
            ax.set_xlabel("$p$")
            ax.set_title(titles[fam][prior], fontsize=10.5)
            ax.tick_params(labelsize=9)
    axes[1, 1].set_yscale("log")
    axes[0, 0].legend(frameon=False, fontsize=8.8)
    fig.suptitle(
        "QELM R²(∞) of the mid-circuit record, open brickwork, T = 2N, "
        "same masks for Haar and Clifford gates",
        fontsize=11.5,
    )
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "learnability_haar.png", dpi=200, bbox_inches="tight")
    (args.out / "learnability_haar.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
