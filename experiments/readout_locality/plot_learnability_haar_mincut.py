#!/usr/bin/env python3
"""Haar ``R^2_flat(inf)`` and ``eta`` of the mid-circuit record at large ``N``.

Reads ``haar_mincut_N<N>.npz`` (``learnability_haar_mincut.py``, min-cut
``C`` of each mask, ``D <= 2^C``) and, for the exact check,
``haar_learnability_N<N>.npz`` (``learnability_haar.py``, ``N <= 6``) and
``haar_rank_N<N>.jsonl`` (``haar_rank_exact.py``, ``N = 7``).
Writes ``learnability_haar_large_n.png``:

- (a) ``R^2_flat(inf) = (2^C - 1)/(4^N - 1)``, lines min-cut, open markers
  exact span;
- (b) ``eta = R^2_flat / R^2_max = (2^C - 1)/(2^N - 1)``;
- (c) the missing bits per qubit ``delta = (2N - C)/N``, so that
  ``R^2 ~ 2^{-N delta}`` and ``eta ~ 2^{N (1 - delta)}``; inset, the position
  ``p*`` of the minimum of ``delta`` against ``1/N``.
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

STYLE = {"ms": 3.0, "lw": 0.9}


def _files(data: Path, stem: str, ext: str = "npz") -> list[Path]:
    return sorted(
        data.glob(f"{stem}_N*.{ext}"),
        key=lambda f: int(re.findall(r"N(\d+)", f.name)[0]),
    )


def _exact(data: Path) -> dict[int, tuple[np.ndarray, list[np.ndarray]]]:
    """Exact ``D`` per ``p``: ``haar_learnability`` npz, then ``haar_rank`` jsonl."""
    out = {}
    for f in _files(data, "haar_learnability"):
        d = np.load(f)
        dim = d["dim"][0].astype(float)  # Haar family
        out[int(json.loads(str(d["config"]))["n"])] = (d["p"], list(dim.T))
    for f in _files(data, "haar_rank", "jsonl"):
        rows = [json.loads(line) for line in f.read_text().split("\n") if line]
        ps = np.array(sorted({r["p"] for r in rows}))
        dims = [np.array([r["dim"] for r in rows if r["p"] == p], float) for p in ps]
        out[int(re.findall(r"N(\d+)", f.name)[0])] = (ps, dims)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    args = ap.parse_args(argv)
    cut_files = _files(args.data, "haar_mincut")
    exact = _exact(args.data)
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.35, 0.97, len(cut_files))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    inset = axes[2].inset_axes([0.55, 0.55, 0.42, 0.4])
    summary: dict = {}
    star = []
    for col, f in zip(cols, cut_files, strict=True):
        d = np.load(f)
        n = int(json.loads(str(d["config"]))["n"])
        p, cut = d["p"], d["cut"].astype(float)
        r2 = ((2.0**cut - 1) / (4.0**n - 1)).mean(0)
        eta = ((2.0**cut - 1) / (2.0**n - 1)).mean(0)
        delta = ((2 * n - cut) / n).mean(0)
        lab = f"N = {n}"
        axes[0].plot(p, r2, "-", color=col, label=lab, **STYLE)
        axes[1].plot(p, eta, "-", color=col, label=lab, **STYLE)
        axes[2].plot(p, delta, "-", color=col, label=lab, **STYLE)
        star.append((n, float(p[np.argmin(delta)])))
        if n in exact:
            pe, dims = exact[n]
            for ax, y in zip(
                axes,
                (
                    [((dm - 1) / (4.0**n - 1)).mean() for dm in dims],
                    [((dm - 1) / (2.0**n - 1)).mean() for dm in dims],
                    [((2 * n - np.log2(dm)) / n).mean() for dm in dims],
                ),
                strict=True,
            ):
                ax.plot(pe, y, "o", mfc="none", color=col, **STYLE)
        summary[f"N{n}"] = {
            "p": [float(x) for x in p],
            "r2_flat": [float(x) for x in r2],
            "eta": [float(x) for x in eta],
            "delta": [float(x) for x in delta],
        }
    ns, ps = np.array(star).T
    inset.plot(1 / ns, ps, "o-", color=plt.get_cmap("Blues")(0.8), ms=3, lw=0.8)
    inset.set_xlabel("$1/N$", fontsize=8)
    inset.set_ylabel("$p^*$", fontsize=8)
    inset.tick_params(labelsize=7)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color="0.35", lw=0.8, ls="--")
    axes[0].set_title(r"(a) $R^2_{\rm flat}(\infty) = (D-1)/(4^N-1)$", fontsize=10.5)
    axes[1].set_title(
        r"(b) $\eta = R^2_{\rm flat}(\infty)/R^2_{\max}$, "
        r"$R^2_{\max} = (2^N-1)/(4^N-1)$",
        fontsize=10.5,
    )
    axes[2].set_title(
        r"(c) missing bits per qubit $\delta = (2N - \log_2 D)/N$", fontsize=10.5
    )
    for ax in axes:
        ax.set_xlabel("$p$")
        ax.tick_params(labelsize=9)
    axes[2].legend(
        frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5)
    )
    fig.suptitle(
        "Haar gates, mid-circuit record only, open brickwork, T = 2N: "
        r"lines $D = 2^C$ (min-cut), open markers exact rank of the span ($N \leq 7$)",
        fontsize=11.5,
    )
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.out / "learnability_haar_large_n.png", dpi=200, bbox_inches="tight"
    )
    summary["p_star"] = {f"N{int(a)}": b for a, b in star}
    (args.out / "learnability_haar_large_n.json").write_text(
        json.dumps(summary, indent=1)
    )


if __name__ == "__main__":
    main()
