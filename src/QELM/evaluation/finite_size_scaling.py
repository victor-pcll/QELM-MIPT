"""Crossings and data collapse of an order parameter ``O(p, N)`` (issue #185).

Near a continuous transition at ``p_c``, with correlation-length exponent
``nu``, the curves of different sizes ``N`` fall on one curve::

    O(p, N) = F((p - p_c) N**(1 / nu))

so they cross at ``p_c`` (up to corrections in ``N``). :func:`crossings`
locates the crossing of each pair of sizes, and :func:`fit_collapse` finds
the ``(p_c, nu)`` that best collapse every size on one curve, with the
quality function of Houdayer & Hartmann, PRB 70, 014418 (2004): each point
is compared with the other sizes linearly interpolated at its scaled
abscissa, in units of the error bars. Its minimum is about 1 for a good
collapse.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize

# One size: (p, O, error of O), three arrays of the same length, p increasing.
Curve = tuple[np.ndarray, np.ndarray, np.ndarray]


def crossing(x: np.ndarray, y_a: np.ndarray, y_b: np.ndarray) -> float | None:
    """Return the first ``x`` where two curves on the same grid cross.

    The difference is interpolated linearly between grid points; ``nan``
    values are skipped.

    Args:
        x: Common abscissae, increasing.
        y_a: First curve on ``x``.
        y_b: Second curve on ``x``.

    Returns:
        The crossing abscissa, or ``None`` if the curves do not cross.
    """
    d = np.asarray(y_a, dtype=float) - np.asarray(y_b, dtype=float)
    keep = np.isfinite(d)
    x, d = np.asarray(x, dtype=float)[keep], d[keep]
    for k in range(len(x) - 1):
        if d[k] == 0:
            return float(x[k])
        if d[k] * d[k + 1] < 0:
            return float(x[k] - d[k] * (x[k + 1] - x[k]) / (d[k + 1] - d[k]))
    if len(x) and d[-1] == 0:
        return float(x[-1])
    return None


def crossings(curves: Mapping[int, Curve]) -> dict[tuple[int, int], float | None]:
    """Return the crossing of every pair of sizes, on the ``p`` they share.

    Args:
        curves: ``{N: (p, O, err)}``.

    Returns:
        ``{(N_a, N_b): p of the first crossing, or None}``, ``N_a < N_b``.
    """
    out: dict[tuple[int, int], float | None] = {}
    for a, b in combinations(sorted(curves), 2):
        ya = dict(zip(curves[a][0], curves[a][1], strict=True))
        yb = dict(zip(curves[b][0], curves[b][1], strict=True))
        p = np.array(sorted(set(ya) & set(yb)), dtype=float)
        out[(a, b)] = crossing(
            p, np.array([ya[q] for q in p]), np.array([yb[q] for q in p])
        )
    return out


def crossing_errors(
    curves: Mapping[int, Curve],
    n_boot: int = 200,
    rng: np.random.Generator | None = None,
) -> dict[tuple[int, int], float]:
    """Return the bootstrap error of each crossing of :func:`crossings`.

    Each point is redrawn from a normal law of its error bar, the crossings
    are located again, and the error is half the 16-84 % range of the
    resamples where the pair still crosses: a robust standard deviation,
    since a resample can cross a second time far from the first crossing.

    Args:
        curves: ``{N: (p, O, err)}``.
        n_boot: Bootstrap resamples.
        rng: Random generator of the bootstrap.

    Returns:
        ``{(N_a, N_b): error}``, ``nan`` when fewer than two resamples cross.
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    samples: dict[tuple[int, int], list[float]] = {}
    for _ in range(n_boot):
        noisy = {
            N: (p, np.asarray(y) + gen.normal(size=np.shape(y)) * np.asarray(e), e)
            for N, (p, y, e) in curves.items()
        }
        for pair, value in crossings(noisy).items():
            samples.setdefault(pair, [])
            if value is not None:
                samples[pair].append(value)
    return {
        pair: float(np.subtract(*np.percentile(v, [84, 16])) / 2)
        if len(v) > 1
        else float("nan")
        for pair, v in samples.items()
    }


def subtract_at(curves: Mapping[int, Curve], p_c: float) -> dict[int, Curve]:
    """Return ``O(p, N) - O(p_c, N)``, ``O(p_c, N)`` interpolated linearly in ``p``.

    For an order parameter that grows with ``N`` at the critical point, like
    the half-chain entropy ``~ log N`` (Li, Chen & Fisher 2019), the scaling
    form is ``O(p, N) - O(p_c, N) = F((p - p_c) N**(1 / nu))``. The error
    bars are kept as they are.
    """
    return {
        N: (np.asarray(p), np.asarray(y) - np.interp(p_c, p, y), np.asarray(e))
        for N, (p, y, e) in curves.items()
    }


def collapse_quality(
    curves: Mapping[int, Curve], p_c: float, nu: float, subtract: bool = False
) -> float:
    """Houdayer-Hartmann quality of the collapse with ``(p_c, nu)``.

    Every point ``(x_i, y_i, dy_i)``, with ``x = (p - p_c) N**(1 / nu)``, is
    compared with each other size whose scaled curve brackets ``x_i``,
    linearly interpolated there to ``(Y, dY)``; the quality is the mean of
    ``(y_i - Y)**2 / (dy_i**2 + dY**2)`` over these pairs.

    Args:
        curves: ``{N: (p, O, err)}``, at least two sizes.
        p_c: Trial critical point.
        nu: Trial exponent, positive.
        subtract: Collapse ``O(p, N) - O(p_c, N)`` (:func:`subtract_at`)
            instead of ``O``.

    Returns:
        The quality, ``inf`` if no two sizes overlap or ``nu <= 0``.
    """
    if nu <= 0:
        return float("inf")
    if subtract:
        curves = subtract_at(curves, p_c)
    scaled = {
        N: ((np.asarray(p) - p_c) * N ** (1 / nu), np.asarray(y), np.asarray(e))
        for N, (p, y, e) in curves.items()
    }
    terms = []
    for N, (x, y, e) in scaled.items():
        for M, (xm, ym, em) in scaled.items():
            if M == N:
                continue
            for xi, yi, ei in zip(x, y, e, strict=True):
                k = int(np.searchsorted(xm, xi))
                if k == 0 or k == len(xm):
                    continue
                w = (xi - xm[k - 1]) / (xm[k] - xm[k - 1])
                Y = (1 - w) * ym[k - 1] + w * ym[k]
                dY2 = ((1 - w) * em[k - 1]) ** 2 + (w * em[k]) ** 2
                terms.append((yi - Y) ** 2 / max(ei**2 + dY2, 1e-30))
    return float(np.mean(terms)) if terms else float("inf")


def hh_terms(
    curves: Mapping[int, Curve], p_c: float, nu: float, subtract: bool = False
) -> np.ndarray:
    """Terms of the exact Houdayer-Hartmann quality, appendix A of PRB 70, 014418.

    For each point ``(x_ij, y_ij, dy_ij)`` of size ``i``, with
    ``x = (p - p_c) N**(1 / nu)``, every other size that brackets ``x_ij``
    gives its two bracketing points. One straight line is fitted through all
    these points, weighted by ``1 / dy**2``, and read at ``x_ij`` as
    ``(Y_ij, dY_ij)`` (eqs. A2, A3). The term is
    ``(y_ij - Y_ij)**2 / (dy_ij**2 + dY_ij**2)``. A point that no other size
    brackets gives no term.

    :func:`collapse_quality` instead interpolates each other size on its own
    and averages over pairs; the optimum is close, but only this quality has
    the reference value ``S ~ 1`` of the paper.

    Args:
        curves: ``{N: (p, O, err)}``, ``p`` increasing.
        p_c: Trial critical point.
        nu: Trial exponent, positive.
        subtract: Use ``O(p, N) - O(p_c, N)`` (:func:`subtract_at`).

    Returns:
        The terms, one per point with a master curve; empty if ``nu <= 0``.
    """
    if nu <= 0:
        return np.array([])
    if subtract:
        curves = subtract_at(curves, p_c)
    scaled = [
        ((np.asarray(p) - p_c) * N ** (1 / nu), np.asarray(y), np.asarray(e))
        for N, (p, y, e) in curves.items()
    ]
    terms: list[float] = []
    for i, (x, y, e) in enumerate(scaled):
        for xi, yi, ei in zip(x, y, e, strict=True):
            xs: list[float] = []
            ys: list[float] = []
            ws: list[float] = []
            for k, (xk, yk, ek) in enumerate(scaled):
                if k == i:
                    continue
                j = int(np.searchsorted(xk, xi))
                if j == 0 or j == len(xk):
                    continue
                xs += [xk[j - 1], xk[j]]
                ys += [yk[j - 1], yk[j]]
                ws += [1 / ek[j - 1] ** 2, 1 / ek[j] ** 2]
            if not xs:
                continue
            xa, ya, wa = np.array(xs), np.array(ys), np.array(ws)
            K, Kx, Ky = wa.sum(), (wa * xa).sum(), (wa * ya).sum()
            Kxx, Kxy = (wa * xa**2).sum(), (wa * xa * ya).sum()
            D = K * Kxx - Kx**2
            if D <= 0:
                continue
            Y = (Kxx * Ky - Kx * Kxy) / D + xi * (K * Kxy - Kx * Ky) / D
            dY2 = (Kxx - 2 * xi * Kx + xi**2 * K) / D
            terms.append(float((yi - Y) ** 2 / (ei**2 + dY2)))
    return np.array(terms)


def hh_quality(
    curves: Mapping[int, Curve], p_c: float, nu: float, subtract: bool = False
) -> float:
    """Exact Houdayer-Hartmann quality ``S``: the mean of :func:`hh_terms`.

    About 1 when the data collapse within their error bars.

    Returns:
        ``S``, or ``inf`` when no point has a master curve.
    """
    terms = hh_terms(curves, p_c, nu, subtract)
    return float(terms.mean()) if len(terms) else float("inf")


def quality_map(
    curves: Mapping[int, Curve],
    p_c_grid: np.ndarray,
    nu_grid: np.ndarray,
    subtract: bool = False,
) -> np.ndarray:
    """:func:`collapse_quality` on every pair of a ``(p_c, nu)`` grid.

    Args:
        curves: ``{N: (p, O, err)}``, at least two sizes.
        p_c_grid: Trial critical points, shape ``(a,)``.
        nu_grid: Trial exponents, shape ``(b,)``.
        subtract: As in :func:`collapse_quality`.

    Returns:
        The qualities, shape ``(a, b)``: row ``i`` is ``p_c_grid[i]``,
        column ``j`` is ``nu_grid[j]``.
    """
    return np.array(
        [
            [collapse_quality(curves, float(a), float(b), subtract) for b in nu_grid]
            for a in p_c_grid
        ]
    )


@dataclass(frozen=True)
class Collapse:
    """Result of :func:`fit_collapse`.

    Attributes:
        p_c: Best critical point.
        nu: Best exponent.
        quality: :func:`collapse_quality` at the optimum.
        p_c_err: Standard deviation of ``p_c`` over the bootstrap.
        nu_err: Standard deviation of ``nu`` over the bootstrap.
    """

    p_c: float
    nu: float
    quality: float
    p_c_err: float
    nu_err: float


def _optimum(
    curves: Mapping[int, Curve], starts: list[tuple[float, float]], subtract: bool
) -> tuple[float, float, float]:
    """Best Nelder-Mead minimum of the quality over ``starts``: ``(p_c, nu, q)``."""

    def quality(v: np.ndarray) -> float:
        return collapse_quality(curves, float(v[0]), float(v[1]), subtract)

    best = (float("nan"), float("nan"), float("inf"))
    for start in starts:
        res = minimize(
            quality,
            [float(start[0]), float(start[1])],
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-6},
        )
        if res.fun < best[2]:
            best = (float(res.x[0]), float(res.x[1]), float(res.fun))
    return best


def fit_collapse(
    curves: Mapping[int, Curve],
    p_c0: float,
    nu0: float,
    n_boot: int = 50,
    rng: np.random.Generator | None = None,
    subtract: bool = False,
) -> Collapse:
    """Find the ``(p_c, nu)`` that minimize :func:`collapse_quality`.

    Nelder-Mead from ``(p_c0, nu0)`` and four starts around it. The errors
    come from a parametric bootstrap: each point is redrawn from a normal
    law of its error bar and the collapse is fitted again.

    Args:
        curves: ``{N: (p, O, err)}``, at least two sizes.
        p_c0: Starting critical point.
        nu0: Starting exponent.
        n_boot: Bootstrap resamples; 0 gives ``nan`` errors.
        rng: Random generator of the bootstrap.
        subtract: Collapse ``O(p, N) - O(p_c, N)`` (:func:`subtract_at`),
            for the half-chain entropy.

    Returns:
        The :class:`Collapse`.

    Raises:
        ValueError: With fewer than two sizes.
    """
    if len(curves) < 2:
        raise ValueError(f"A collapse needs at least two sizes, got {len(curves)}.")
    data: dict[int, Curve] = {
        int(N): (
            np.asarray(p, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(e, dtype=float),
        )
        for N, (p, y, e) in curves.items()
    }
    starts = [(p_c0, nu0)] + [
        (p_c0 + dp, nu0 * f) for dp in (-0.02, 0.02) for f in (0.7, 1.4)
    ]
    p_c, nu, quality = _optimum(data, starts, subtract)
    gen = rng if rng is not None else np.random.default_rng(0)
    boot = []
    for _ in range(n_boot):
        noisy: dict[int, Curve] = {
            N: (p, y + gen.normal(size=y.shape) * e, e) for N, (p, y, e) in data.items()
        }
        b = _optimum(noisy, [(p_c, nu)], subtract)
        boot.append(b[:2])
    arr = np.array(boot) if boot else np.full((1, 2), np.nan)
    return Collapse(
        p_c=p_c,
        nu=nu,
        quality=quality,
        p_c_err=float(np.std(arr[:, 0])) if boot else float("nan"),
        nu_err=float(np.std(arr[:, 1])) if boot else float("nan"),
    )


@dataclass(frozen=True)
class QualityRegion:
    """Region ``Q <= factor * Q_min`` of a quality map on a ``(p_c, nu)`` grid.

    ``p_c_half`` and ``nu_half`` are the projected half-widths (the error
    bars of Zabalo et al., PRB 101, 060301(R), 2020). ``touches_edge`` says
    that the region reaches the border of the grid, so the half-widths are
    only lower bounds. ``islands`` counts the connected pieces of the region
    (8-neighbour connectivity) that hold at least ``min_fraction`` of its grid
    points: more than one means that the collapse does not single out one
    pair. Smaller pieces are single points next to the main valley, from the
    jagged ``Q`` of a piecewise-linear interpolation, and are not counted.
    """

    p_c_half: float
    nu_half: float
    touches_edge: bool
    islands: int


def quality_region(
    p_cs: np.ndarray,
    nus: np.ndarray,
    q: np.ndarray,
    q_min: float,
    factor: float = 1.3,
    min_fraction: float = 0.05,
) -> QualityRegion:
    """Describe the region ``q <= factor * q_min``, ``q[i, j] = Q(p_cs[i], nus[j])``."""
    q = np.asarray(q, dtype=float)
    if q.shape != (len(p_cs), len(nus)):
        raise ValueError("q must have shape (len(p_cs), len(nus)).")
    mask = q <= factor * q_min
    if not mask.any():
        return QualityRegion(0.0, 0.0, False, 0)
    ii, jj = np.nonzero(mask)
    edge = bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )
    # Connected components by flood fill (no extra dependency).
    seen = np.zeros_like(mask)
    islands = 0
    steps = [(da, db) for da in (-1, 0, 1) for db in (-1, 0, 1) if da or db]
    for start in zip(ii, jj, strict=True):
        if seen[start]:
            continue
        size = 0
        stack = [start]
        seen[start] = True
        while stack:
            a, b = stack.pop()
            size += 1
            for da, db in steps:
                x, y = a + da, b + db
                inside = 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1]
                if inside and mask[x, y] and not seen[x, y]:
                    seen[x, y] = True
                    stack.append((x, y))
        islands += size >= min_fraction * len(ii)
    return QualityRegion(
        p_c_half=float(np.ptp(np.asarray(p_cs)[ii]) / 2),
        nu_half=float(np.ptp(np.asarray(nus)[jj]) / 2),
        touches_edge=edge,
        islands=islands,
    )
