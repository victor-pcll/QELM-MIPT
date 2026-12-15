"""Tests of the homogeneous loaders of the report figures (#461)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation.homogeneous import (
    CLIFFORD_GRID,
    CLIFFORD_SIZES,
    HAAR_GRID,
    HAAR_SIZES,
    I2_COLUMNS,
    N_CIRCUITS,
    HomogeneityError,
    clifford_samples,
    count_table,
    curves,
    first_circuits,
    haar_samples,
    mean_sem,
    paired_curves,
    window,
)


def _write_i2(path: Path, n: int, counts: dict[float, int]) -> None:
    """Records whose columns encode (column, p, circuit index)."""
    rows = []
    for p, c in counts.items():
        rec = [[col + 10 * p + 1e-4 * j for col in range(8)] for j in range(c)]
        rows.append({"p": p, "samples": c, "seconds": 0.0, "T2N": rec, "T4N": rec})
    path.write_text(json.dumps({"n": n, "q": n // 4, "per_p": rows}))


def _write_runs(path: Path, n: int, counts: dict[float, int]) -> None:
    rows = []
    for p, c in counts.items():
        row: dict[str, object] = {"p": p, "samples": c}
        for key in ("delta", "i3"):
            for r in (2, 4):
                row[f"samples_{key}_T{r}N"] = [r + 10 * p + 1e-4 * j for j in range(c)]
        rows.append(row)
    path.write_text(json.dumps({"model": "clifford", "n": n, "per_p": rows}))


def test_constants() -> None:
    assert N_CIRCUITS == 1000
    assert len(HAAR_GRID) == 13 and len(set(HAAR_GRID)) == 13
    assert len(CLIFFORD_GRID) == 18 and list(CLIFFORD_GRID) == sorted(CLIFFORD_GRID)
    assert HAAR_SIZES == (4, 6, 8, 10, 12)
    assert CLIFFORD_SIZES == (16, 32, 64, 128, 256, 512)
    assert sorted(I2_COLUMNS.values()) == list(range(8))


def test_first_circuits_truncates_and_checks() -> None:
    np.testing.assert_array_equal(first_circuits(range(5), 3, "x"), [0, 1, 2])
    with pytest.raises(HomogeneityError, match="2 circuits, 3 required"):
        first_circuits([1.0, 2.0], 3, "x")
    with pytest.raises(HomogeneityError, match="non-finite"):
        first_circuits([1.0, float("nan"), 2.0], 3, "x")


def test_haar_keeps_first_circuits_of_every_point(tmp_path: Path) -> None:
    grid = (0.1, 0.2)
    _write_i2(tmp_path / "haar_N4_i2.json", 4, {0.1: 7, 0.2: 5, 0.3: 9})
    _write_i2(tmp_path / "haar_N6_i2.json", 6, {0.2: 6, 0.1: 4})
    s = haar_samples(tmp_path, "delta", sizes=(4, 6), grid=grid, n_circuits=4)
    assert sorted(s) == [4, 6]
    for n in (4, 6):
        assert s[n].values.shape == (2, 4) and s[n].n_circuits == 4
        np.testing.assert_allclose(s[n].p, grid)
        # column 4, circuits 0..3, in seed order
        np.testing.assert_allclose(s[n].values[1], 4 + 2.0 + 1e-4 * np.arange(4))


def test_haar_observables_share_circuits(tmp_path: Path) -> None:
    _write_i2(tmp_path / "haar_N4_i2.json", 4, {0.1: 3})
    a = haar_samples(tmp_path, "delta", sizes=(4,), grid=(0.1,), n_circuits=3)
    b = haar_samples(tmp_path, "w", sizes=(4,), grid=(0.1,), n_circuits=3)
    # same records: the circuit index part is identical
    np.testing.assert_allclose(a[4].values - 4, b[4].values - 3)


def test_haar_fails_on_short_or_missing_point(tmp_path: Path) -> None:
    _write_i2(tmp_path / "haar_N4_i2.json", 4, {0.1: 3, 0.2: 2})
    with pytest.raises(HomogeneityError, match="p=0.2.*2 circuits, 3 required"):
        haar_samples(tmp_path, "delta", sizes=(4,), grid=(0.1, 0.2), n_circuits=3)
    with pytest.raises(HomogeneityError, match="p = 0.15 missing"):
        haar_samples(tmp_path, "delta", sizes=(4,), grid=(0.15,), n_circuits=1)
    with pytest.raises(HomogeneityError, match="missing"):
        haar_samples(tmp_path, "delta", sizes=(8,), grid=(0.1,), n_circuits=1)
    with pytest.raises(KeyError):
        haar_samples(tmp_path, "nope", sizes=(4,), grid=(0.1,), n_circuits=1)
    with pytest.raises(ValueError):
        haar_samples(tmp_path, "delta", ratio=1, sizes=(4,), grid=(0.1,))


def test_clifford_truncates_larger_runs(tmp_path: Path) -> None:
    _write_runs(tmp_path / "clifford_N16.json", 16, {0.1: 40, 0.2: 40})
    _write_runs(tmp_path / "clifford_N32.json", 32, {0.1: 10, 0.2: 12})
    s = clifford_samples(tmp_path, "i3", sizes=(16, 32), grid=(0.1, 0.2), n_circuits=10)
    assert {n: x.values.shape for n, x in s.items()} == {16: (2, 10), 32: (2, 10)}
    np.testing.assert_allclose(s[16].values[0], 4 + 1.0 + 1e-4 * np.arange(10))
    with pytest.raises(HomogeneityError, match="no samples_s_one_T4N"):
        clifford_samples(tmp_path, "s_one", sizes=(16,), grid=(0.1,), n_circuits=1)
    with pytest.raises(HomogeneityError, match="11 required"):
        clifford_samples(tmp_path, "i3", sizes=(32,), grid=(0.1,), n_circuits=11)


def test_curves_and_paired(tmp_path: Path) -> None:
    _write_runs(tmp_path / "clifford_N16.json", 16, {0.1: 5, 0.2: 5})
    a4 = clifford_samples(
        tmp_path, "delta", ratio=4, sizes=(16,), grid=(0.1, 0.2), n_circuits=5
    )
    a2 = clifford_samples(
        tmp_path, "delta", ratio=2, sizes=(16,), grid=(0.1, 0.2), n_circuits=5
    )
    p, m, e = curves(a4)[16]
    np.testing.assert_allclose(m, [4 + 1 + 2e-4, 4 + 2 + 2e-4])
    np.testing.assert_allclose(e, np.std(1e-4 * np.arange(5), ddof=1) / np.sqrt(5))
    # paired difference: the circuit part cancels exactly
    p, m, e = paired_curves(a4, a2, lambda v, n: v)[16]
    np.testing.assert_allclose(m, [2, 2])
    np.testing.assert_allclose(e, 0, atol=1e-12)
    _, m2, _ = curves(a4, lambda v, n: v * n)[16]
    np.testing.assert_allclose(m2, 16 * curves(a4)[16][1])
    w = window(curves(a4), (16,), 0.15, 0.3)
    np.testing.assert_allclose(w[16][0], [0.2])
    short = clifford_samples(
        tmp_path, "delta", sizes=(16,), grid=(0.1, 0.2), n_circuits=4
    )
    with pytest.raises(HomogeneityError):
        paired_curves(a4, short, lambda v, n: v)


def test_mean_sem_matches_numpy() -> None:
    x = np.random.default_rng(0).normal(size=(3, 50))
    m, e = mean_sem(x)
    np.testing.assert_allclose(m, x.mean(1))
    np.testing.assert_allclose(e, x.std(1, ddof=1) / np.sqrt(50))


def test_count_table_both_formats(tmp_path: Path) -> None:
    _write_i2(tmp_path / "haar_N4_i2.json", 4, {0.2: 3, 0.1: 5})
    _write_runs(tmp_path / "clifford_N16.json", 16, {0.1: 7})
    assert count_table(tmp_path / "haar_N4_i2.json") == {0.1: 5, 0.2: 3}
    assert count_table(tmp_path / "clifford_N16.json") == {0.1: 7}
