"""Tests of the trained GF(2) readout of monitored Clifford circuits."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import stim  # type: ignore[import-untyped]

from QELM.evaluation import gf2_readout as g


def test_draw_circuit_reproducible_and_counts_bits() -> None:
    a = g.draw_circuit(6, 0.3, 12, np.random.default_rng(5))
    b = g.draw_circuit(6, 0.3, 12, np.random.default_rng(5))
    assert str(a.program) == str(b.program)
    assert a.n_bits == a.program.num_measurements
    with pytest.raises(ValueError):
        g.draw_circuit(6, 1.5, 4, np.random.default_rng(0))


def test_gate_programs_are_the_unitaries() -> None:
    from QELM.models.circuits.clifford import clifford_group_2q

    group = clifford_group_2q()
    progs = g._gate_programs()
    assert len(progs) == len(group) == 11520
    for i in (0, 17, 4000, 11519):
        u = stim.Tableau.from_circuit(progs[i]).to_unitary_matrix(endian="big")
        overlap = np.vdot(u, group[i]) / 4
        assert abs(abs(overlap) - 1) < 1e-6  # stim works in float32


@pytest.mark.parametrize("basis", ["X", "Y", "Z"])
def test_preparation_sign_is_the_eigenvalue(basis: str) -> None:
    n = 3
    meas = {"X": "MX", "Y": "MY", "Z": "M"}[basis]
    c = g.preparation(n, basis * n)
    c.append(meas, list(range(n)))
    out = c.compile_sampler(seed=1).sample(200).astype(np.uint8)
    assert out[:, :n].std(axis=0).min() > 0.3  # random signs
    np.testing.assert_array_equal(out[:, :n], out[:, n:])


def test_solve_affine_planted_and_inconsistent() -> None:
    rng = np.random.default_rng(0)
    m = rng.integers(0, 2, size=(60, 20)).astype(np.uint8)
    x = rng.integers(0, 2, size=21).astype(np.uint8)
    y_good = g.predict(x, m)
    y_bad = rng.integers(0, 2, size=60).astype(np.uint8)
    fit = g.solve_affine(m, np.stack([y_good, y_bad], axis=1))
    assert fit.ok.tolist() == [True, False]
    np.testing.assert_array_equal(g.predict(fit.coef[0], m), y_good)
    assert fit.rank == g.gf2_rank(np.concatenate([m, np.ones((60, 1), np.uint8)], 1))


def test_solve_affine_matches_brute_force() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        m = rng.integers(0, 2, size=(6, 4)).astype(np.uint8)
        y = rng.integers(0, 2, size=(6, 1)).astype(np.uint8)
        design = np.concatenate([m, np.ones((6, 1), np.uint8)], 1)
        brute = any(
            np.array_equal(design @ np.array(v) % 2, y[:, 0])
            for v in itertools.product((0, 1), repeat=5)
        )
        assert bool(g.solve_affine(m, y).ok[0]) == brute


def test_nullspace() -> None:
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, size=(7, 12)).astype(np.uint8)
    basis = g.gf2_nullspace(a)
    assert basis.shape[0] == 12 - g.gf2_rank(a)
    assert not (a.astype(int) @ basis.T.astype(int) % 2).any()


def test_exact_visibility_limits() -> None:
    rng = np.random.default_rng(3)
    none = g.exact_visibility(g.draw_circuit(4, 0.0, 16, rng))
    assert none.k == 0 and not none.single.any()
    full = g.exact_visibility(g.draw_circuit(4, 1.0, 16, rng))
    assert full.k == 4
    assert full.single.any(axis=1).sum() >= 1


@pytest.mark.parametrize("p", [0.2, 0.4, 0.7])
def test_trained_readout_equals_bayes_visibility(p: float) -> None:
    """With S > rank, the black-box readout finds exactly the visible strings."""
    n = 4
    for seed in range(4):
        rng = np.random.default_rng(seed)
        c = g.draw_circuit(n, p, 4 * n, rng)
        vis = g.exact_visibility(c, seed=seed)
        shots = c.n_bits + 1 + 40
        train = {b: g.sample(c, b * n, shots, 10 + i) for i, b in enumerate("XYZ")}
        tests = []
        for i in range(12):
            bases = "".join(rng.choice(list("XYZ"), n))
            tests.append((bases, *g.sample(c, bases, 30, 100 + i)))
        res = g.train_single_site(train, shots, tests)
        np.testing.assert_array_equal(res.declared, vis.single)
        acc = res.test_accuracy[res.declared]
        assert np.all(np.isnan(acc) | (acc == 1.0))


def test_reachable_dimension_is_a_visible_subgroup() -> None:
    n = 4
    rng = np.random.default_rng(7)
    c = g.draw_circuit(n, 0.4, 4 * n, rng)
    vis = g.exact_visibility(c)
    batches = []
    for i in range(10):
        bases = "".join(rng.choice(list("XYZ"), n))
        batches.append((bases, *g.sample(c, bases, c.n_bits + 41, i)))
    dims = g.reachable_dimension(batches)
    assert dims == sorted(dims)
    assert dims[-1] <= vis.k
