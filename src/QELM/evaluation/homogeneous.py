"""Homogeneous data sets for the report figures (#461).

Every figure of the report that compares sizes or observables must read
**exactly** the same number of circuits at every point ``(N, p)``, on the same
grid of ``p``, and every observable of one model must come from the same
circuits. This module is the single place where those runs are read.

Two sources, both written by ``experiments/pc_nu_no_readout``:

- **Haar**: ``i2/haar_N{N}_i2.json`` (``run_i2.py``). One record per circuit,
  in seed order (``SeedSequence([0, 0, N, round(10^4 p), index])``, the same
  circuits as the first records of ``runs/haar_N{N}.json``), checkpoints
  ``T = 2N`` and ``4N``, eight columns per record (:data:`I2_COLUMNS`).
- **Clifford**: ``runs/clifford_N{N}.json`` (``run.py``). ``samples_<key>_T<r>N``
  holds one value per circuit in seed order, so the first ``n`` values are
  the circuits ``0 .. n - 1``.

The loaders keep the first ``n_circuits`` circuits of every point and
**raise** :class:`HomogeneityError` if a size, a value of ``p`` or a circuit
is missing. They never fall back to fewer circuits or to another grid: a
figure that cannot be drawn on the homogeneous set fails instead of being
drawn on a different one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_CIRCUITS = 1000
"""Circuits per point ``(N, p)`` in every report figure, Haar and Clifford."""

HAAR_SIZES = (4, 6, 8, 10, 12)
HAAR_GRID = (
    0.10,
    0.12,
    0.14,
    0.15,
    0.16,
    0.17,
    0.18,
    0.19,
    0.20,
    0.22,
    0.24,
    0.27,
    0.30,
)
"""The 13 values of ``p`` shared by every Haar size."""

CLIFFORD_SIZES = (16, 32, 64, 128, 256, 512)
CLIFFORD_GRID = (
    0.10,
    0.12,
    0.13,
    0.14,
    0.15,
    0.1525,
    0.155,
    0.1575,
    0.16,
    0.1625,
    0.165,
    0.1675,
    0.17,
    0.18,
    0.19,
    0.20,
    0.22,
    0.24,
)
"""The 18 values of ``p`` shared by every Clifford size."""

I2_COLUMNS = {
    "w_a": 0,  # 1 + W_A, averaged over the N rotations of A
    "w_c": 1,  # 1 + W_C
    "w_ac": 2,  # 1 + W_AC
    "w": 3,  # 1 + W (all references)
    "delta": 4,
    "s_half": 5,
    "i3": 6,
    "s_one": 7,
}
"""Columns of one record of ``i2/haar_N*_i2.json``."""

_TOL = 1e-9


class HomogeneityError(ValueError):
    """A point of the homogeneous set is missing or has too few circuits."""


@dataclass(frozen=True)
class Samples:
    """Per-circuit values of one observable at one size.

    ``values[i, j]`` is circuit ``j`` (seed index ``j``) at ``p[i]``; every
    row has the same length.
    """

    p: np.ndarray
    values: np.ndarray

    @property
    def n_circuits(self) -> int:
        return int(self.values.shape[1])


def first_circuits(values: Iterable[float], n_circuits: int, where: str) -> np.ndarray:
    """The first ``n_circuits`` values, or :class:`HomogeneityError`."""
    x = np.asarray(list(values), dtype=float)
    if x.ndim != 1:
        raise HomogeneityError(f"{where}: expected one value per circuit")
    if len(x) < n_circuits:
        raise HomogeneityError(f"{where}: {len(x)} circuits, {n_circuits} required")
    x = x[:n_circuits]
    if not np.all(np.isfinite(x)):
        raise HomogeneityError(f"{where}: non-finite values")
    return x


def _row_for(rows: list[dict], p: float, where: str) -> dict:
    hit = [r for r in rows if abs(float(r["p"]) - p) < _TOL]
    if not hit:
        raise HomogeneityError(f"{where}: p = {p:g} missing")
    return hit[0]


def _stack(p: Iterable[float], rows: list[np.ndarray]) -> Samples:
    return Samples(np.asarray(list(p), dtype=float), np.vstack(rows))


def haar_samples(
    i2_dir: Path,
    key: str,
    *,
    ratio: int = 4,
    sizes: Iterable[int] = HAAR_SIZES,
    grid: Iterable[float] = HAAR_GRID,
    n_circuits: int = N_CIRCUITS,
) -> dict[int, Samples]:
    """Haar values of ``key`` (:data:`I2_COLUMNS`) at ``T = ratio N``."""
    if key not in I2_COLUMNS:
        raise KeyError(f"unknown Haar column {key!r}")
    if ratio not in (2, 4):
        raise ValueError("the i2 runs have T = 2N and 4N only")
    grid = tuple(grid)
    out: dict[int, Samples] = {}
    for n in sizes:
        path = Path(i2_dir) / f"haar_N{n}_i2.json"
        if not path.exists():
            raise HomogeneityError(f"{path} missing")
        rows = json.loads(path.read_text())["per_p"]
        data = []
        for p in grid:
            where = f"Haar N={n} p={p:g} T={ratio}N {key}"
            records = _row_for(rows, p, where)[f"T{ratio}N"]
            col = [r[I2_COLUMNS[key]] for r in records]
            data.append(first_circuits(col, n_circuits, where))
        out[n] = _stack(grid, data)
    return out


def clifford_samples(
    runs_dir: Path,
    key: str,
    *,
    ratio: int = 4,
    sizes: Iterable[int] = CLIFFORD_SIZES,
    grid: Iterable[float] = CLIFFORD_GRID,
    n_circuits: int = N_CIRCUITS,
) -> dict[int, Samples]:
    """Clifford values of ``key`` (``delta``, ``s_half``, ``i3``, ``s_one``)."""
    grid = tuple(grid)
    out: dict[int, Samples] = {}
    for n in sizes:
        path = Path(runs_dir) / f"clifford_N{n}.json"
        if not path.exists():
            raise HomogeneityError(f"{path} missing")
        rows = json.loads(path.read_text())["per_p"]
        data = []
        for p in grid:
            where = f"Clifford N={n} p={p:g} T={ratio}N {key}"
            row = _row_for(rows, p, where)
            field = f"samples_{key}_T{ratio}N"
            if field not in row:
                raise HomogeneityError(f"{where}: no {field}")
            data.append(first_circuits(row[field], n_circuits, where))
        out[n] = _stack(grid, data)
    return out


Curve = tuple[np.ndarray, np.ndarray, np.ndarray]


def mean_sem(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over circuits (last axis)."""
    v = np.asarray(values, dtype=float)
    return v.mean(axis=-1), v.std(axis=-1, ddof=1) / np.sqrt(v.shape[-1])


def curves(
    samples: Mapping[int, Samples],
    f: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> dict[int, Curve]:
    """``{N: (p, mean, sem)}`` of ``f(values, N)`` (identity by default)."""
    out: dict[int, Curve] = {}
    for n, s in sorted(samples.items()):
        v = s.values if f is None else np.asarray(f(s.values, n), dtype=float)
        m, e = mean_sem(v)
        out[n] = (s.p.copy(), m, e)
    return out


def paired_curves(
    a: Mapping[int, Samples],
    b: Mapping[int, Samples],
    f: Callable[[np.ndarray, int], np.ndarray],
) -> dict[int, Curve]:
    """``{N: (p, mean, sem)}`` of ``f(a) - f(b)`` circuit by circuit.

    ``a`` and ``b`` must hold the same circuits (same sizes, same ``p``, same
    number of circuits), e.g. the same runs at ``T = 4N`` and ``2N``.
    """
    if set(a) != set(b):
        raise HomogeneityError("paired samples have different sizes")
    out: dict[int, Curve] = {}
    for n in sorted(a):
        sa, sb = a[n], b[n]
        if sa.values.shape != sb.values.shape or not np.allclose(sa.p, sb.p):
            raise HomogeneityError(f"N={n}: paired samples differ in shape or p")
        m, e = mean_sem(f(sa.values, n) - f(sb.values, n))
        out[n] = (sa.p.copy(), m, e)
    return out


def window(
    cur: Mapping[int, Curve], sizes: Iterable[int], lo: float, hi: float
) -> dict[int, Curve]:
    """Restrict curves to ``sizes`` and ``lo <= p <= hi``."""
    keep = set(sizes)
    out: dict[int, Curve] = {}
    for n, (p, y, e) in cur.items():
        if n not in keep:
            continue
        k = (p >= lo - _TOL) & (p <= hi + _TOL)
        out[n] = (p[k], y[k], e[k])
    return out


def count_table(path: Path) -> dict[float, int]:
    """Circuits per ``p`` in one run file (``runs/`` or ``i2/`` format)."""
    rows = json.loads(Path(path).read_text())["per_p"]
    out: dict[float, int] = {}
    for r in rows:
        if "T4N" in r:
            out[float(r["p"])] = len(r["T4N"])
        else:
            lens = {len(v) for k, v in r.items() if k.startswith("samples_")}
            if len(lens) != 1:
                raise HomogeneityError(
                    f"{path} p={r['p']}: observables differ in length"
                )
            out[float(r["p"])] = lens.pop()
    return dict(sorted(out.items()))
