"""Shared data access and fits of the report figures (#461).

Every report figure reads its Haar and Clifford data through the loaders
below, which take **exactly** ``N_CIRCUITS = 1000`` circuits at every point
on one fixed grid of ``p`` (:mod:`QELM.evaluation.homogeneous`):

- Haar: ``pc-nu-no-readout/i2/haar_N*_i2.json``, N = 4-12, 13 values of p;
- Clifford: ``pc-nu-no-readout/runs/clifford_N*.json``, N = 16-512,
  18 values of p, the first 1000 circuits (seed order) of every point.

Paths can be changed with the environment variables ``QELM_RUNS`` (the
``pc-nu-no-readout`` folder) and ``QELM_REPORT`` (the folder the figures
are written to, ``rapport-epfl/figures_report``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from QELM.evaluation.finite_size_scaling import hh_quality
from QELM.evaluation.homogeneous import (
    CLIFFORD_GRID,
    CLIFFORD_SIZES,
    HAAR_GRID,
    HAAR_SIZES,
    N_CIRCUITS,
    Curve,
    Samples,
    clifford_samples,
    curves,
    haar_samples,
    paired_curves,
    window,
)

RUNS = Path(os.environ.get("QELM_RUNS", "/mnt/project-files/pc-nu-no-readout"))
REPORT = Path(
    os.environ.get("QELM_REPORT", "/mnt/project-files/rapport-epfl/figures_report")
)

__all__ = [
    "CLIFFORD_GRID",
    "CLIFFORD_SIZES",
    "HAAR_GRID",
    "HAAR_SIZES",
    "N_CIRCUITS",
    "REPORT",
    "RUNS",
    "Curve",
    "fit",
    "fit_hh",
    "fmt",
    "load",
    "load_paired",
    "out_dir",
    "samples",
    "window",
]


def out_dir(argv: list[str]) -> Path:
    """Output folder: first command-line argument, else :data:`REPORT`."""
    out = Path(argv[1]) if len(argv) > 1 else REPORT
    out.mkdir(parents=True, exist_ok=True)
    return out


def samples(model: str, key: str, ratio: int = 4, sizes=None) -> dict[int, Samples]:
    """Per-circuit values on the homogeneous set of ``model``."""
    if model == "haar":
        return haar_samples(RUNS / "i2", key, ratio=ratio, sizes=sizes or HAAR_SIZES)
    if model == "clifford":
        return clifford_samples(
            RUNS / "runs", key, ratio=ratio, sizes=sizes or CLIFFORD_SIZES
        )
    raise ValueError(model)


Score = Callable[[np.ndarray, int], np.ndarray]


def load(model: str, key: str, f: Score | None = None, ratio: int = 4, sizes=None):
    """``{N: (p, mean, sem)}`` of ``f(values, N)`` on the homogeneous set."""
    return curves(samples(model, key, ratio, sizes), f)


def load_paired(model: str, key: str, f: Score, sizes=None):
    """``{N: (p, mean, sem)}`` of ``f(T = 4N) - f(T = 2N)`` on the same circuits."""
    return paired_curves(
        samples(model, key, 4, sizes), samples(model, key, 2, sizes), f
    )


def fmt(v: float, e: float) -> str:
    """``v(e)`` with two significant digits of ``e`` if its first one is 1 or 2."""
    k = max(0, -int(math.floor(math.log10(e))))
    k += 1 if round(e * 10**k) < 3 else 0
    return f"{v:.{k}f}({round(e * 10**k)})"


def fit(cur: dict[int, Curve], sub: bool = False) -> dict[str, float]:
    """Collapse used in the insets: optimum of the Houdayer-Hartmann quality
    and projected half-widths of ``Q <= 1.3 Q_min``."""

    def q(a: float, b: float) -> float:
        return hh_quality(cur, a, b, sub)

    g = min(
        (q(a, b), a, b)
        for a in np.linspace(0.12, 0.24, 61)
        for b in np.linspace(0.4, 3.0, 53)
    )
    r = minimize(
        lambda v: q(*v),
        g[1:],
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-8},
    )
    pc, nu = r.x
    q0 = r.fun
    hp, hn = 0.02, 0.6
    for _ in range(6):
        pcs = np.linspace(pc - hp, pc + hp, 61)
        nus = np.linspace(max(nu - hn, 0.2), nu + hn, 61)
        Q = np.array([[q(a, b) for a in pcs] for b in nus])
        jj, ii = np.nonzero(Q <= 1.3 * q0)
        if ii.min() == 0 or ii.max() == 60 or jj.min() == 0 or jj.max() == 60:
            hp, hn = 2 * hp, 2 * hn
            continue
        break
    return dict(
        p_c=float(pc),
        nu=float(nu),
        Q_min=float(q0),
        p_c_err=float(np.ptp(pcs[ii]) / 2),
        nu_err=float(np.ptp(nus[jj]) / 2),
    )


def fit_hh(cur: dict[int, Curve], sub: bool = False) -> dict[str, float]:
    """Collapse of the (p_c, nu) summaries (``fig_pc_nu_all``): wider start
    grid and an adaptive zoom of the ``Q <= 1.3 Q_min`` region."""

    def q(a: float, b: float) -> float:
        return hh_quality(cur, a, b, sub)

    g = min(
        (q(a, b), a, b)
        for a in np.linspace(0.10, 0.26, 81)
        for b in np.linspace(0.4, 3.0, 53)
    )
    r = minimize(
        lambda v: q(*v),
        g[1:],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-9},
    )
    pc, nu = r.x
    q0 = r.fun
    hp, hn = 0.02, 0.6
    for _ in range(12):
        pcs = np.linspace(pc - hp, pc + hp, 61)
        nus = np.linspace(max(nu - hn, 0.1), nu + hn, 61)
        Q = np.array([[q(a, b) for a in pcs] for b in nus])
        jj, ii = np.nonzero(Q <= 1.3 * q0)
        if ii.min() == 0 or ii.max() == 60 or jj.min() == 0 or jj.max() == 60:
            hp, hn = 2 * hp, 2 * hn
            continue
        wp, wn = np.ptp(pcs[ii]) / (2 * hp), np.ptp(nus[jj]) / (2 * hn)
        if wp < 0.25 or wn < 0.25:  # region too small for the grid: zoom
            if wp < 0.25:
                hp *= max(min(wp / 0.5, 1), 0.2)
            if wn < 0.25:
                hn *= max(min(wn / 0.5, 1), 0.2)
            continue
        break
    return dict(
        p_c=float(pc),
        nu=float(nu),
        Q_min=float(q0),
        p_c_err=float(np.ptp(pcs[ii]) / 2),
        nu_err=float(np.ptp(nus[jj]) / 2),
    )
