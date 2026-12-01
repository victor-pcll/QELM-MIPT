#!/usr/bin/env python3
"""Finite-size collapse of ``xi / N`` from the tail of ``rho(ell)`` (#401).

``xi_tail.py`` gives the correlation length ``xi`` at every ``p`` and ``N``
(Clifford, no final readout, ``T = 4N``). Below ``p_c`` it is set by the box
(``xi / N`` about 0.27), above it is finite, so ``xi / N`` is a
dimensionless order parameter whose curves cross at ``p_c``. If ``xi ~
|p - p_c|^-nu``, then

    xi / N = F((p - p_c) N^(1 / nu)),

and the collapse measures ``nu`` without the window fit of ``lengths.py``
(which gave ``nu`` = 1.05 from points with ``xi <= 29``).

Method, as in ``experiments/pc_nu_no_readout/figures.py`` (#385):

1. ``xi / N`` and its bootstrap error (over circuits) from
   ``figures/xi_tail.json``; points that are not detected or have no error
   are dropped;
2. the exact Houdayer-Hartmann quality ``Q(p_c, nu)`` (``hh_quality``),
   minimised on a grid then by Nelder-Mead;
3. errors: projected half-widths of the region ``Q <= 1.3 Q_min``.

Main fit: N = 64, 128, 256, ``0.15 <= p <= 0.25`` (just below ``p_c``, where
the curves are still flat, to ``xi(N = 256)`` of about 6 sites). The same fit
on other windows and size sets (with N = 512, 23 values of ``p``) is the
robustness scan.

Writes ``figures/xi_collapse.png`` (crossing, collapse, ``Q`` map),
``figures/xi_collapse_windows.png`` (``nu`` for every window and size set)
and ``figures/xi_collapse.json``.

    uv run python experiments/weight_spectrum/xi_collapse.py
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from QELM.evaluation.finite_size_scaling import Curve, hh_quality  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
FACTOR = 1.3
DARK = "#08306b"
NU = r"$\nu$"
STYLE: dict[str, Any] = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
SIZES = (64, 128, 256)
WINDOW = (0.15, 0.25)
# Delta of the same circuit, T = 4N (#385), and the window fit of lengths.py.
DELTA = (0.1606, 1.31)
WINDOW_FIT_NU = 1.05
# Gullans & Huse, PRX 10, 041020 (2020): I3 crossing (p_c), collapse (nu).
GULLANS = ("Gullans & Huse, PRX 2020\n(I3, t = 4L, N = 128-512)",
           0.1593, 0.0005, 1.28, 0.02)  # fmt: skip
SCAN_SIZES: tuple[tuple[int, ...], ...] = ((64, 128, 256), (64, 128, 256, 512),
                                           (128, 256, 512))  # fmt: skip
SCAN_WINDOWS: tuple[tuple[float, float], ...] = (
    (0.10, 0.30), (0.12, 0.40), (0.14, 0.30), (0.15, 0.25),
    (0.16, 0.30), (0.16, 0.22), (0.10, 0.22),
)  # fmt: skip


def curves_from_summary(
    clifford: Mapping[str, Mapping[str, list]],
    sizes: Sequence[int],
    window: tuple[float, float],
) -> dict[int, Curve]:
    """``{N: (p, xi / N, err / N)}`` in the ``p`` window, valid points only."""
    lo, hi = window
    out: dict[int, Curve] = {}
    for n in sizes:
        cv = clifford[str(n)]
        p = np.asarray(cv["p"], dtype=float)
        x = np.asarray(cv["xi"], dtype=float) / n
        e = np.asarray(cv["err"], dtype=float) / n
        keep = np.isfinite(x) & np.isfinite(e) & (e > 0)
        keep &= (p >= lo - 1e-9) & (p <= hi + 1e-9)
        out[n] = (p[keep], x[keep], e[keep])
    return out


def fit(curves: Mapping[int, Curve]) -> tuple[float, float, float]:
    """Minimum ``(p_c, nu, Q_min)`` of ``hh_quality``: grid, then Nelder-Mead."""
    p_all = np.concatenate([c[0] for c in curves.values()])
    pcs = np.linspace(max(p_all.min(), 0.10), min(p_all.max(), 0.30), 81)
    nus = np.linspace(0.5, 3.0, 51)
    q = np.array([[hh_quality(curves, a, b) for b in nus] for a in pcs])
    i, j = np.unravel_index(int(np.argmin(q)), q.shape)
    res = minimize(
        lambda v: hh_quality(curves, float(v[0]), float(v[1])),
        (pcs[i], nus[j]),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-7},
    )
    return float(res.x[0]), float(res.x[1]), float(res.fun)


def region(
    curves: Mapping[int, Curve], best: tuple[float, float, float], n: int = 51
) -> tuple[float, float]:
    """Projected half-widths of ``Q <= 1.3 Q_min``, grid refined to its extent."""
    half = (0.01, 0.4)
    wp = wn = 0.0
    for _ in range(6):
        pcs = np.linspace(best[0] - half[0], best[0] + half[0], n)
        nus = np.linspace(max(best[1] - half[1], 0.2), best[1] + half[1], n)
        q = np.array([[hh_quality(curves, a, b) for b in nus] for a in pcs])
        ii, jj = np.nonzero(q <= FACTOR * best[2])
        wp, wn = float(np.ptp(pcs[ii]) / 2), float(np.ptp(nus[jj]) / 2)
        edge = ii.min() == 0 or ii.max() == n - 1 or jj.min() == 0 or jj.max() == n - 1
        if edge:
            half = (2 * half[0], 2 * half[1])
        elif wp < half[0] / 6 or wn < half[1] / 6:
            half = (max(3 * wp, 4 * half[0] / n), max(3 * wn, 4 * half[1] / n))
        else:
            break
    return wp, wn


def analyse(curves: Mapping[int, Curve]) -> dict[str, float]:
    """Optimum and ``1.3 Q_min`` errors of one collapse."""
    best = fit(curves)
    wp, wn = region(curves, best)
    return {"p_c": best[0], "p_c_err": wp, "nu": best[1], "nu_err": wn,
            "Q_min": best[2]}  # fmt: skip


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def figure(full: dict[int, Curve], curves: dict[int, Curve],
           row: dict[str, float], path: Path) -> None:  # fmt: skip
    """Crossing (all p), collapse and ``Q`` map of the main fit."""
    pc, dpc, nu, dnu, qmin = (row[k] for k in ("p_c", "p_c_err", "nu", "nu_err",
                                               "Q_min"))  # fmt: skip
    sizes = sorted(curves)
    cols = blues(len(sizes))
    ratios = {"width_ratios": [1, 1, 1.12]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw=ratios)
    ins = a.inset_axes((0.55, 0.5, 0.4, 0.4))
    lo, hi = pc - 0.02, pc + 0.02
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = full[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        m = (p >= lo) & (p <= hi)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
        p, y, e = curves[n]
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col,
                   **STYLE)  # fmt: skip
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    a.axvspan(0, WINDOW[0], color="0.92", lw=0, zorder=0)
    a.axvspan(WINDOW[1], 0.5, color="0.92", lw=0, zorder=0)
    ins.set_xlim(lo, hi)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.set_xlim(0.05, 0.5)
    a.set_ylim(0, 0.34)
    a.set_xlabel("$p$")
    a.set_ylabel(r"$\xi / N$")
    a.set_title(r"(a) $\xi / N$ vs $p$: the sizes cross at $p_c$", fontsize=10.5)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel(r"$\xi / N$")
    b.set_title(rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.2f}), "
                f"{WINDOW[0]} ≤ p ≤ {WINDOW[1]}", fontsize=10.5)  # fmt: skip

    hp = max(4 * dpc, 1.3 * abs(GULLANS[1] - pc) + GULLANS[2], 0.003)
    hn = max(4 * dnu, 1.3 * abs(DELTA[1] - nu) + 0.05, 0.1)
    pcs = np.linspace(pc - hp, pc + hp, 81)
    nus = np.linspace(max(nu - hn, 0.3), nu + hn, 81)
    q = np.array([[hh_quality(curves, x, y) for x in pcs] for y in nus])
    finite = q[np.isfinite(q)]
    vmax = max(float(np.percentile(finite, 98)), 1.01 * qmin)
    im = c.pcolormesh(pcs, nus, q, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=vmax), rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    c.errorbar(GULLANS[1], GULLANS[3], xerr=GULLANS[2], yerr=GULLANS[4], fmt="^",
               ms=5, color="k", mfc="white", capsize=3, lw=1.0, zorder=4)  # fmt: skip
    c.plot(*DELTA, "s", ms=5, color="k", mfc="white", zorder=4)
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)

    handles: list[Any] = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9)
                          for col in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Patch(color="0.6", alpha=0.35),
        Patch(color="0.92"),
        Line2D([], [], color=DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
        Line2D([], [], color="k", marker="s", mfc="white", ms=5, ls="none"),
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        "outside the fit window (panel a)",
        rf"optimum, $Q_{{min}}$ = {qmin:.2f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        rf"$\Delta$ collapse, same circuit (#385)"
        f"\n$p_c$ = {DELTA[0]}, {NU} = {DELTA[1]}",
        f"{GULLANS[0]}\n$p_c$ = {GULLANS[1]} ± {GULLANS[2]}\n"
        f"{NU} = {GULLANS[3]:.2f} ± {GULLANS[4]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(r"Clifford MIPT without final readout, correlation length $\xi$ "
                 r"from the tail of $\rho(\ell)$ (xi_tail.py): periodic brickwork, "
                 "Z measurements, T = 4N", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scan_figure(scan: list[dict[str, Any]], path: Path) -> None:
    """``nu`` (1.3 Q_min bars) for every window and size set."""
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    cols = blues(len(SCAN_SIZES))
    labels = [f"{w[0]:.2f}-{w[1]:.2f}" for w in SCAN_WINDOWS]
    for k, (sizes, col) in enumerate(zip(SCAN_SIZES, cols, strict=True)):
        rows = [r for r in scan if tuple(r["sizes"]) == sizes]
        x = np.arange(len(rows)) + (k - 1) * 0.22
        ax.errorbar(x, [r["nu"] for r in rows], [r["nu_err"] for r in rows],
                    fmt="o", color=col, ms=4, capsize=2, lw=1,
                    label="N = " + ", ".join(map(str, sizes)))  # fmt: skip
        for xi, r in zip(x, rows, strict=True):
            ax.text(xi, 0.72, f"{r['Q_min']:.1f}", fontsize=6.5, ha="center",
                    color=col, rotation=90)  # fmt: skip
    ax.axhline(DELTA[1], color="k", ls="--", lw=0.9)
    ax.axhline(WINDOW_FIT_NU, color="#cb181d", ls=":", lw=1.1)
    ax.text(3.6, DELTA[1] + 0.02,
            rf"$\Delta$ collapse ({NU} = 1.31)", fontsize=8, ha="center")  # fmt: skip
    ax.text(4.5, WINDOW_FIT_NU - 0.045,
            rf"window fit of $\xi$ ({NU} = 1.05)", fontsize=8, ha="center",
            color="#cb181d")  # fmt: skip
    i = SCAN_WINDOWS.index(WINDOW)
    ax.axvspan(i - 0.4, i + 0.4, color="0.92", lw=0, zorder=0)
    ax.set_xticks(range(len(SCAN_WINDOWS)), labels, fontsize=8.5)
    ax.set_xlim(-0.6, len(SCAN_WINDOWS) - 0.4)
    ax.set_ylim(0.65, 1.75)
    ax.set_xlabel("fit window in $p$ (grey: main fit; vertical numbers: $Q_{min}$)")
    ax.set_ylabel(rf"{NU} from the collapse of $\xi / N$")
    ax.set_title(rf"Robustness of {NU}: error bars from $Q \leq 1.3\,Q_{{min}}$",
                 fontsize=10.5)  # fmt: skip
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    clifford = json.loads((OUT / "xi_tail.json").read_text())["clifford"]
    curves = curves_from_summary(clifford, SIZES, WINDOW)
    row = analyse(curves)
    full = curves_from_summary(clifford, SIZES, (0.0, 1.0))
    figure(full, curves, row, OUT / "xi_collapse.png")
    scan = []
    for sizes in SCAN_SIZES:
        for window in SCAN_WINDOWS:
            r = analyse(curves_from_summary(clifford, sizes, window))
            scan.append({"sizes": list(sizes), "window": list(window), **r})
            print(json.dumps(scan[-1]), flush=True)
    scan_figure(scan, OUT / "xi_collapse_windows.png")
    summary = {
        "observable": "xi / N, xi from xi_tail.py (tail of rho(ell))",
        "model": "clifford", "T": "4N", "sizes": list(SIZES),
        "p_range": list(WINDOW), **row, "Q_contour": FACTOR * row["Q_min"],
        "delta_collapse_385": {"p_c": DELTA[0], "nu": DELTA[1]},
        "window_fit_nu_lengths_py": WINDOW_FIT_NU,
        "literature": GULLANS, "scan": scan,
    }  # fmt: skip
    (OUT / "xi_collapse.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n"
    )
    print(json.dumps(row))


if __name__ == "__main__":
    main()
