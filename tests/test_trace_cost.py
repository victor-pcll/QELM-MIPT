"""Tests of :mod:`QELM.evaluation.trace_cost` (issue #465)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation import trace_cost as tc
from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.evaluation.born_spectrum import draw_circuit as draw_haar
from QELM.evaluation.clifford_ridge import draw_circuit as draw_clifford
from QELM.evaluation.clifford_ridge import with_mask


def _small_haar(seed: int = 1) -> HaarCircuit:
    return draw_haar(4, 0.15, 8, np.random.default_rng(seed))


# --- variance components ----------------------------------------------------


def test_components_recovers_known_split() -> None:
    rng = np.random.default_rng(0)
    n, k = 4000, 8
    x = 3.0 + 2.0 * rng.standard_normal((n, 1)) + 0.5 * rng.standard_normal((n, k))
    c = tc.components(x)
    assert c.mean == pytest.approx(3.0, abs=0.1)
    assert c.v_task == pytest.approx(4.0, rel=0.08)
    assert c.v_shot == pytest.approx(0.25, rel=0.03)


def test_components_needs_two_by_two() -> None:
    with pytest.raises(ValueError):
        tc.components(np.zeros((1, 5)))
    with pytest.raises(ValueError):
        tc.components(np.zeros((5, 1)))


def test_design_variance_formula() -> None:
    v = tc.design_variance(2.0, 1.0, tasks=4, shots=3, v_circ=6.0, circuits=2)
    assert float(v) == pytest.approx(6.0 / 2 + 1.0 / 8 + 2.0 / 24)
    # At fixed S = n k, one shot per task is the smallest.
    s = 16
    ks = np.array([1, 2, 4, 8, 16])
    var = tc.design_variance(1.0, 0.5, tasks=s / ks, shots=ks)
    assert np.all(np.diff(var) > 0)
    assert float(tc.samples_for_precision(0.25, 0.05)) == pytest.approx(100.0)


# --- Haar ---------------------------------------------------------------------


def test_haar_states_normalised() -> None:
    psi = tc.haar_states(3, 5, np.random.default_rng(0))
    assert psi.shape == (5, 8)
    assert np.allclose(np.linalg.norm(psi, axis=1), 1.0)


def test_exact_trace_known_values() -> None:
    rng = np.random.default_rng(0)
    c = draw_haar(4, 0.0, 4, rng)
    # No measurement: the effect is I, W = 0.
    assert tc.exact_trace_j(c) == pytest.approx(0.0, abs=1e-12)
    mask = np.zeros_like(c.mask)
    mask[-1] = True  # every site read at the end: rank-one effects, W = d - 1
    full = HaarCircuit(n=4, gates=c.gates, mask=mask)
    assert tc.exact_trace_j(full) == pytest.approx(15.0)


def test_haar_records_ranges_and_seed() -> None:
    c = _small_haar()
    psi = tc.haar_states(4, 50, np.random.default_rng(3))
    w1, x1 = tc.haar_records(c, psi, np.random.default_rng(9))
    w2, x2 = tc.haar_records(c, psi, np.random.default_rng(9))
    assert np.array_equal(w1, w2) and np.array_equal(x1, x2)
    assert np.all(w1 >= -1e-9) and np.all(w1 <= 15 + 1e-9)
    assert np.all(x1 >= -1 - 1e-9)


def test_haar_estimators_are_unbiased() -> None:
    c = _small_haar()
    exact = tc.exact_trace_j(c)
    rng = np.random.default_rng(4)
    s = 6000
    # Calibration records of Born(I / d).
    w, _ = tc.haar_records(c, tc.haar_states(4, s, rng), rng, born="mixed")
    assert abs(w.mean() - exact) < 5 * w.std() / np.sqrt(s)
    # S tasks, one shot each: the same law, and the task-based estimator.
    w, x = tc.haar_records(c, tc.haar_states(4, s, rng), rng, born="input")
    assert abs(w.mean() - exact) < 5 * w.std() / np.sqrt(s)
    y = tc.task_estimator_scale(4) * x
    assert abs(y.mean() - exact) < 5 * y.std() / np.sqrt(s)
    # One task, S shots: converges to E[W | psi], not to Tr J.
    psi = tc.haar_states(4, 1, rng)
    w, _ = tc.haar_records(c, np.repeat(psi, s, axis=0), rng, born="input")
    cond = tc.exact_trace_j(c, psi[0])
    assert abs(w.mean() - cond) < 5 * w.std() / np.sqrt(s)


def test_haar_task_grid_shape() -> None:
    w, x = tc.haar_task_grid(_small_haar(), 3, 4, np.random.default_rng(0))
    assert w.shape == (3, 4) and x.shape == (3, 4)


def test_haar_records_rejects_bad_input() -> None:
    c = _small_haar()
    with pytest.raises(ValueError):
        tc.haar_records(c, np.ones((2, 8)), np.random.default_rng(0))
    with pytest.raises(ValueError):
        tc.haar_records(
            c,
            tc.haar_states(4, 2, np.random.default_rng(0)),
            np.random.default_rng(0),
            born="other",
        )


# --- Clifford -------------------------------------------------------------------


def _clifford(n: int, p: float, seed: int):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    t = 4 * n
    return with_mask(draw_clifford(n, t, rng), rng.random((t, n)), p)


def test_clifford_trace_does_not_depend_on_outcomes() -> None:
    c = _clifford(6, 0.2, 0)
    runs = [tc.clifford_trace(c, seed=s) for s in range(6)]
    assert len({r.delta for r in runs}) == 1
    assert len({r.r0 for r in runs}) == 1
    assert len({r.bits for r in runs}) > 1  # the records themselves differ


def test_clifford_no_measurement() -> None:
    c = _clifford(4, 0.0, 1)
    r = tc.clifford_trace(c)
    assert r.delta == 4 and r.r0 == 0 and r.weight(4) == 0.0


def test_clifford_task_r_does_not_depend_on_outcomes() -> None:
    c = _clifford(6, 0.2, 2)
    prog = tc.stabilizer_input_program(6, np.random.default_rng(5))
    assert len({tc.clifford_task_r(c, prog, seed=s)[0] for s in range(6)}) == 1


def test_clifford_task_estimator_unbiased() -> None:
    n = 4
    c = _clifford(n, 0.15, 3)
    ref = tc.clifford_trace(c)
    rng = np.random.default_rng(7)
    rs = np.array(
        [
            tc.clifford_task_r(c, tc.stabilizer_input_program(n, rng), j)[0]
            for j in range(3000)
        ]
    )
    y = tc.task_estimator_scale(n) * tc.clifford_x(ref.r0, rs)
    assert abs(y.mean() - ref.weight(n)) < 5 * y.std() / np.sqrt(y.size)


def test_relative_variance() -> None:
    assert tc.relative_variance([1.0, 3.0]) == pytest.approx(2.0 / 4.0)
