"""Crossing, collapse and (p_c, nu) map of one parity-decoder observable (#430).

Three-panel figure in the style of
``experiments/collapse_error_budget/clifford_methodology.py``: (a) the
observable against ``p`` per size with a zoom on the crossing, (b) the
collapse against ``(p - p_c) N^(1/nu)`` at the Houdayer-Hartmann optimum,
(c) the exact quality ``Q(p_c, nu)`` with the ``1.3 Q_min`` region that sets
the error bars. Reads the ``summary.json`` of ``analyse.py``.
"""

from __future__ import annotations

import argparse
import json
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

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    hh_quality,
    quality_region,
)

DARK = "#08306b"
NU = r"$\nu$"
FACTOR = 1.3
# Zabalo et al., PRB 101, 060301(R) (2020), as in no_readout_methodology.py.
LIT = ("Zabalo et al., PRB 2020\n(Rényi-2 I3 of quarters, T = 4N)",
       0.162, 0.003, 1.3, 0.1)  # fmt: skip
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
LABELS = {
    "bayes_acc|2N": "Bayes accuracy of the parity, K = 2N",
    "bayes_acc|N": "Bayes accuracy of the parity, K = N",
    "bayes_r2|2N": r"Bayes $R^2$ of the parity, K = 2N",
    "I1": r"information of one record, $I_1$ (bits)",
    "Y_Z": r"$Y_Z = (2^N+1)\,\overline{J_{aa}}$ (Z strings)",
    "Y_parity": r"$Y_{par} = (2^N+1)\,J_{par}$",
}


def blues(n: int) -> list[Any]:
    """``n`` shades of blue, light (small ``N``) to dark (large ``N``)."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def load_curves(summary: Path, variant: str, quantity: str) -> dict[int, Curve]:
    s = json.loads(summary.read_text())[variant]["curves"][quantity]
    return {
        int(n): (np.array(v["p"]), np.array(v["mean"]), np.array(v["sem"]))
        for n, v in s.items()
    }


def optimum(curves: dict[int, Curve]) -> tuple[float, float, float]:
    best = (np.inf, 0.17, 1.5)
    for pc in np.linspace(0.10, 0.26, 33):
        for nu in np.linspace(0.6, 3.0, 25):
            q = hh_quality(curves, pc, nu)
            if q < best[0]:
                best = (q, pc, nu)
    res = minimize(
        lambda v: hh_quality(curves, v[0], v[1]) if v[1] > 0.2 else np.inf,
        x0=[best[1], best[2]],
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-6},
    )
    return float(res.x[0]), float(res.x[1]), float(res.fun)


def q_map(
    curves: dict[int, Curve], pc: float, nu: float, n: int = 81
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``Q`` on a grid that holds the ``1.3 Q_min`` region and the literature point."""
    hp = max(0.06, 1.6 * abs(LIT[1] - pc) + LIT[2])
    hn = max(1.2, 1.6 * abs(LIT[3] - nu) + LIT[4])
    pcs = np.linspace(pc - hp, pc + hp, n)
    nus = np.linspace(max(nu - hn, 0.3), nu + hn, n)
    q = np.array([[hh_quality(curves, a, b) for a in pcs] for b in nus])
    return pcs, nus, q


def figure(
    curves: dict[int, Curve], quantity: str, variant: str, out: Path
) -> dict[str, Any]:
    pc, nu, qmin = optimum(curves)
    pcs, nus, q = q_map(curves, pc, nu)
    qmin = min(qmin, float(np.nanmin(q)))
    reg = quality_region(pcs, nus, q.T, qmin, FACTOR)
    dpc, dnu = reg.p_c_half, reg.nu_half
    sizes = sorted(curves)
    cols = blues(len(sizes))
    ylabel = LABELS.get(quantity, quantity)
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    ins = a.inset_axes([0.57, 0.08, 0.4, 0.4])
    lo, hi = pc - 0.03, pc + 0.03
    zoom = []
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        m = (p >= lo) & (p <= hi)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
        zoom.append(y[m])
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    ys = np.concatenate(zoom)
    if ys.size:
        pad = 0.08 * np.ptp(ys) + 1e-3
        ins.set_ylim(ys.min() - pad, ys.max() + pad)
    ins.set_xlim(lo, hi)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.set_xlabel("$p$")
    a.set_ylabel(ylabel)
    a.set_title(r"(a) vs $p$: the sizes cross near $p_c$", fontsize=10.5)

    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.3f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylabel)
    b.set_title(
        rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.2f})", fontsize=10.5
    )

    finite = q[np.isfinite(q)]
    vmax = float(np.percentile(finite, 98))
    im = c.pcolormesh(
        pcs, nus, q, cmap="Reds", shading="auto",
        norm=LogNorm(vmin=qmin, vmax=max(vmax, qmin * 1.01)), rasterized=True,
    )  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    c.errorbar(LIT[1], LIT[3], xerr=LIT[2], yerr=LIT[4], fmt="^", ms=5, color="k",
               mfc="white", capsize=3, lw=1.0, zorder=4)  # fmt: skip
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)
    handles: list[Any] = [
        Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9) for col in cols
    ]
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Patch(color="0.6", alpha=0.35),
        Line2D([], [], color=DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.2f}"
        f"\n$p_c$ = {pc:.3f} ± {dpc:.3f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"{LIT[0]}\n$p_c$ = {LIT[1]} ± {LIT[2]}\n{NU} = {LIT[3]:.2f} ± {LIT[4]}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(
        "Parity of a basis input decoded with the circuit: Haar brickwork, "
        "2N unmeasured then T = 4N monitored half-layers, Z measurements",
        fontsize=12,
    )
    fig.tight_layout()
    stem = f"collapse_{variant}_{quantity.replace('|', '_').replace('/', '_')}"
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    row = {
        "quantity": quantity,
        "variant": variant,
        "sizes": sizes,
        "p_range": [
            float(min(c[0].min() for c in curves.values())),
            float(max(c[0].max() for c in curves.values())),
        ],  # fmt: skip
        "p_c": pc,
        "p_c_err": dpc,
        "nu": nu,
        "nu_err": dnu,
        "Q_min": qmin,
        "region_touches_edge": reg.touches_edge,
        "region_islands": reg.islands,
    }
    (out / f"{stem}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--summary", default="experiments/parity_decoder/figures/summary.json"
    )
    ap.add_argument("--variant", default="scrambled2")
    ap.add_argument("--quantity", nargs="+", default=["bayes_acc|2N", "I1"])
    ap.add_argument("--sizes", type=int, nargs="*", help="keep only these N")
    ap.add_argument("--out", default="experiments/parity_decoder/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for quantity in a.quantity:
        curves = load_curves(Path(a.summary), a.variant, quantity)
        if a.sizes:
            curves = {n: v for n, v in curves.items() if n in a.sizes}
        print(json.dumps(figure(curves, quantity, a.variant, out)))


if __name__ == "__main__":
    main()
