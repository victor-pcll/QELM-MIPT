#!/usr/bin/env python3
"""Learnability transition of the QELM ``R^2(inf)``: crossing, collapse, map.

Reads ``learnability_N<N>.npz`` (``learnability.py``): periodic Clifford
brickwork, ``T = 2N``, record = mid-circuit bits only, population ``R^2`` of
the full record with the flat prior on all Pauli strings. Order parameter

    Delta = N - log2(1 + (4^N - 1) R^2_flat(inf)),

the number of input bits the QELM cannot learn. One figure in the style of
``experiments/collapse_error_budget/clifford_methodology.py`` (#381): (a)
``Delta(p)`` per ``N`` with the crossing, (b) the collapse at the optimum,
(c) the Houdayer-Hartmann quality map, with Gullans & Huse for the same
circuit. Writes ``learnability_transition.png`` and ``.json``.

Usage::

    uv run python experiments/readout_locality/plot_learnability.py \
        --data outputs/readout_locality --out experiments/readout_locality/figures
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "collapse_error_budget"))

import clifford_methodology as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from error_budget import GRID, fit  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from pc_nu_plane import FACTOR, region  # noqa: E402

from QELM.evaluation.finite_size_scaling import Curve  # noqa: E402

YLABEL = r"$\Delta = N - \log_2[1 + (4^N - 1)\,R^2_{\rm flat}(\infty)]$"


ETA_LABEL = r"$\eta = R^2_{\rm flat}(\infty)\,/\,R^2_{\max}$"


def load(data: Path, observable: str = "delta") -> dict[int, Curve]:
    """``{N: (p, mean, SEM)}`` of ``Delta`` or of the learning efficiency
    ``eta = R^2_flat(inf) / R^2_max = (2^(N - Delta) - 1) / (2^N - 1)``.

    ``Delta``: points with ``Delta > 2 SEM`` only (deep in the pure phase
    almost every circuit gives 0 and the log axis is empty). ``eta``: points
    where not every circuit gives the same value.
    """
    out: dict[int, Curve] = {}
    for f in data.glob("learnability_N*.npz"):
        n = int(re.findall(r"N(\d+)", f.name)[0])
        d = np.load(f)
        x = d["delta"].astype(float)
        if observable == "eta":
            x = (2.0 ** (n - x) - 1) / (2.0**n - 1)
        y, e = x.mean(0), x.std(0, ddof=1) / np.sqrt(x.shape[0])
        keep = (e > 0) & (y > 2 * e) if observable == "delta" else e > 0
        out[n] = (d["p"][keep], y[keep], e[keep])
    return dict(sorted(out.items()))


def eta_crossing_panel(
    ax: Any, curves: dict[int, Curve], pc: float, dpc: float
) -> None:
    """(a) ``eta(p)`` per size on a linear axis, the band and a zoom."""
    sizes = sorted(curves)
    ins = ax.inset_axes([0.07, 0.56, 0.31, 0.38])
    lo, hi = pc - 0.02, pc + 0.02
    zoom = []
    for col, n in zip(cm.blues(len(sizes)), sizes, strict=True):
        p, y, e = curves[n]
        ax.errorbar(p, y, yerr=e, fmt="o-", color=col, **cm.STYLE)
        m = (p >= lo) & (p <= hi)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **cm.STYLE)
        zoom.append(y[m])
    for a in (ax, ins):
        a.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        a.axvline(pc, color="0.35", lw=0.8, ls="--")
    ys = np.concatenate(zoom)
    pad = 0.08 * np.ptp(ys)
    ins.set_xlim(lo, hi)
    ins.set_ylim(ys.min() - pad, ys.max() + pad)
    ins.set_title("zoom near $p_c$", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("$p$")
    ax.set_ylabel(ETA_LABEL)
    ax.set_title(r"(a) $\eta$ vs $p$: the sizes cross at $p_c$", fontsize=10.5)


def figure(
    curves: dict[int, Curve],
    row: dict[str, Any],
    out: Path,
    observable: str = "delta",
) -> dict[str, Any]:
    """The three panels; returns the numbers shown."""
    pc, dpc, nu, dnu = row["p_c"], row["p_c_err_1.3"], row["nu"], row["nu_err_1.3"]
    qmin = row["S_min"]
    sizes = sorted(curves)
    cols = cm.blues(len(sizes))
    ratios = {"width_ratios": [1, 1, 1.12]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw=ratios)

    eta = observable == "eta"
    if eta:
        eta_crossing_panel(a, curves, pc, dpc)
    else:
        cm.crossing_panel(a, curves, pc, dpc)

    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **cm.STYLE)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    if not eta:
        b.set_yscale("log")
    b.set_xlabel(
        rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {cm.NU} = {nu:.2f}"
    )
    b.set_ylabel(ETA_LABEL if eta else YLABEL)
    b.set_title(rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.1f})",
                fontsize=10.5)  # fmt: skip

    pcs, nus, q = cm.q_map(curves, row)
    vmax = float(np.percentile(q[np.isfinite(q)], 98))
    im = c.pcolormesh(pcs, nus, q, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=vmax), rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=cm.DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    lit = cm.LIT
    c.errorbar(lit[1], lit[3], xerr=lit[2], yerr=lit[4], fmt="^", ms=5, color="k",
               mfc="white", capsize=3, lw=1.0, zorder=4)  # fmt: skip
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(cm.NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)

    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    handles: list[Any] = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9)
                          for col in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Patch(color="0.6", alpha=0.35),
        Line2D([], [], color=cm.DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.1f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{cm.NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"{lit[0]}\n$p_c$ = {lit[1]} ± {lit[2]}\n{cm.NU} = {lit[3]:.2f} ± {lit[4]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    head = (
        "Learning efficiency of the QELM, η = R²_flat(∞) / R²_max with "
        "R²_max = (2^N − 1)/(4^N − 1)"
        if eta
        else "Learnability transition of the QELM R²(∞), flat Pauli prior"
    )
    fig.suptitle(f"{head}: periodic Clifford brickwork, Z measurements, "
                 "T = 2N, mid-circuit record only", fontsize=12)  # fmt: skip
    fig.tight_layout()
    path = out / ("learning_efficiency.png" if eta else "learnability_transition.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    obs = (
        "eta = R2_flat(inf) / R2_max, R2_max = (2^N - 1)/(4^N - 1)"
        if eta
        else "Delta = N - log2(1 + (4^N - 1) R2_flat(inf))"
    )
    return {"file": path.name, "observable": obs,
            "sizes": sizes, "T": "2N", "p_c": pc, "p_c_err": dpc, "nu": nu,
            "nu_err": dnu, "Q_min": qmin, "Q_contour": FACTOR * qmin,
            "literature": cm.LIT}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/readout_locality"))
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/readout_locality/figures")
    )
    ap.add_argument("--observable", choices=["delta", "eta"], default="delta")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    curves = load(args.data, args.observable)
    best = fit(curves, None, GRID)
    wp, wn, _ = region(curves, False, best)
    row: dict[str, Any] = {
        "p_c": best[0],
        "nu": best[1],
        "S_min": best[2],
        "p_c_err_1.3": wp,
        "nu_err_1.3": wn,
    }
    cm.YLABEL = YLABEL  # used by cm.crossing_panel
    summary = figure(curves, row, args.out, args.observable)
    summary.update(
        {
            "record": "mid-circuit bits only (no final readout)",
            "points_per_N": {n: len(c[0]) for n, c in curves.items()},
        }
    )
    (args.out / summary["file"]).with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
