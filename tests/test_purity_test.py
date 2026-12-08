"""Tests of the pure-versus-mixed recognition task (``QELM.evaluation.purity_test``)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import (
    HaarCircuit,
    draw_circuit,
    gram,
    sample_effects,
)
from QELM.evaluation.fisher_anatomy import pauli_coordinates
from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.purity_test import (
    best_threshold,
    gaussian_accuracy,
    null_std,
    pair_statistic,
    predicted_accuracy,
    pure_mean,
    shots_for_accuracy,
    threshold_accuracy,
)
from QELM.evaluation.synthetic_tasks import haar_state, sample_effects_for_state
from QELM.models.circuits.stabilizer import periodic_bonds


def _dense_kraus(
    circuit: HaarCircuit, outcomes: dict[tuple[int, int], int]
) -> np.ndarray:
    """Slow reference ``K_m`` from full matrices (qubit 0 most significant)."""
    n = circuit.n
    dim = 2**n
    k = np.eye(dim, dtype=complex)
    for t in range(circuit.depth):
        for (a, b), gate in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
            k = apply_pair(k.T, n, a, b, gate).T
        for site in np.flatnonzero(circuit.mask[t]):
            bit = (np.arange(dim) >> (n - 1 - site)) & 1
            k = np.diag((bit == outcomes[(t, int(site))]).astype(float)) @ k
    return k


def _enumerate(circuit: HaarCircuit) -> tuple[np.ndarray, np.ndarray]:
    """Every record: unnormalised effects ``E_m`` and normalised ``e_m``."""
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    big, small = [], []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        k = _dense_kraus(circuit, dict(zip(slots, bits, strict=True)))
        e = k.conj().T @ k
        tr = np.trace(e).real
        if tr < 1e-14:
            continue
        big.append(e)
        small.append(e / tr)
    return np.array(big), np.array(small)


def _small_circuit(seed: int, slots: int = 5) -> HaarCircuit:
    rng = np.random.default_rng(seed)
    while True:
        c = draw_circuit(4, 0.15, 6, rng)
        if int(c.mask.sum()) == slots:
            return c


@pytest.fixture(scope="module")
def exact() -> dict[str, np.ndarray]:
    """Exact Fisher frame and record distributions of one small circuit."""
    circuit = _small_circuit(3)
    big, small = _enumerate(circuit)
    dim = 16
    c = pauli_coordinates(small)[:, 1:]  # drop the identity: c_a(m) = Tr[e_m P_a]
    p0 = np.einsum("mii->m", big).real / dim
    j = (c * p0[:, None]).T @ c
    kern = dim * np.einsum("aij,bji->ab", small, small).real - 1.0
    return {"big": big, "c": c, "p0": p0, "j": j, "kern": kern}


def test_pair_statistic_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 7))
    g = a + a.T
    out = pair_statistic(g, [2, 5, 7])
    for val, k in zip(out, [2, 5, 7], strict=True):
        sub = g[:k, :k]
        assert val == pytest.approx((sub.sum() - np.trace(sub)) / (k * (k - 1)))
    with pytest.raises(ValueError):
        pair_statistic(g, [1])
    with pytest.raises(ValueError):
        pair_statistic(g, [8])


def test_exact_null_mean_and_variance(exact: dict[str, np.ndarray]) -> None:
    """Mixed input: E[k(m, m')] = 0 and E[k(m, m')^2] = Tr J^2, exactly."""
    p0, kern, j = exact["p0"], exact["kern"], exact["j"]
    assert p0.sum() == pytest.approx(1.0)
    assert p0 @ kern @ p0 == pytest.approx(0.0, abs=1e-10)
    assert p0 @ kern**2 @ p0 == pytest.approx(np.trace(j @ j), rel=1e-10)
    # E[k(m, m') | m] = 0 for every m: the first projection vanishes
    np.testing.assert_allclose(kern @ p0, 0.0, atol=1e-10)


def test_exact_pure_mean_is_quadratic_form(exact: dict[str, np.ndarray]) -> None:
    """Any input g: E[S_K | g] = sum_{m m'} p_g(m) p_g(m') k(m, m') = g^T J^2 g."""
    rng = np.random.default_rng(1)
    big, kern, j = exact["big"], exact["kern"], exact["j"]
    for _ in range(3):
        psi = haar_state(4, rng)
        rho = np.outer(psi, psi.conj())
        pg = np.einsum("mij,ji->m", big, rho).real
        g = pauli_coordinates(rho[None])[0, 1:]  # Tr[rho P_a] = g_a
        assert pg.sum() == pytest.approx(1.0)
        assert pg @ kern @ pg == pytest.approx(g @ j @ j @ g, rel=1e-9)


def test_haar_average_of_pure_mean(exact: dict[str, np.ndarray]) -> None:
    """E_Haar[g g^T] = I / (2^N + 1), so E[S_K | pure] = Tr J^2 / (2^N + 1)."""
    rng = np.random.default_rng(2)
    j2 = exact["j"] @ exact["j"]
    vals = []
    for _ in range(4000):
        psi = haar_state(4, rng)
        g = pauli_coordinates(np.outer(psi, psi.conj())[None])[0, 1:]
        vals.append(g @ j2 @ g)
    expected = float(pure_mean(np.trace(j2), 4))
    assert np.mean(vals) == pytest.approx(expected, rel=0.05)


def test_sampled_statistics_agree_with_formulas() -> None:
    """Monte Carlo of S_K for both classes on a sampled N = 4 circuit."""
    rng = np.random.default_rng(5)
    circuit = draw_circuit(4, 0.25, 16, rng)
    big = sample_effects(circuit, 4000, rng)
    g = gram(big)
    s = g.shape[0]
    tr_j2 = (np.sum(g**2) - np.sum(np.diag(g) ** 2)) / (s * (s - 1))
    k = 8
    s_mixed, s_pure = [], []
    for _ in range(600):
        s_mixed.append(pair_statistic(gram(sample_effects(circuit, k, rng)), [k])[0])
        e = sample_effects_for_state(circuit, haar_state(4, rng), k, rng)
        s_pure.append(pair_statistic(gram(e), [k])[0])
    se = np.std(s_mixed) / np.sqrt(len(s_mixed))
    assert abs(np.mean(s_mixed)) < 4 * se
    assert np.std(s_mixed) == pytest.approx(float(null_std(tr_j2, k)), rel=0.1)
    se_p = np.std(s_pure) / np.sqrt(len(s_pure))
    assert abs(np.mean(s_pure) - float(pure_mean(tr_j2, 4))) < 4 * se_p


def test_predicted_accuracy_and_inverse() -> None:
    assert float(predicted_accuracy(0.0, 6, 100)) == pytest.approx(0.5)
    acc = predicted_accuracy(30.0, 6, np.array([2, 10, 100, 1000]))
    assert np.all(np.diff(acc) > 0)
    k75 = float(shots_for_accuracy(30.0, 6, 0.75))
    assert float(predicted_accuracy(30.0, 6, k75)) == pytest.approx(0.75, abs=1e-9)
    assert np.isinf(shots_for_accuracy(0.0, 6))
    with pytest.raises(ValueError):
        shots_for_accuracy(1.0, 4, 0.4)


def test_threshold_and_gaussian_accuracy() -> None:
    rng = np.random.default_rng(7)
    s0 = rng.normal(0.0, 1.0, 4000)
    s1 = rng.normal(2.0, 1.0, 4000)
    expected = gaussian_accuracy(0.0, 1.0, 2.0, 1.0)
    assert expected == pytest.approx(0.8413, abs=1e-3)  # Phi(1)
    assert best_threshold(s0, s1) == pytest.approx(1.0, abs=0.15)
    assert threshold_accuracy(s0, s1, rng) == pytest.approx(expected, abs=0.015)
    # identical classes: chance
    assert threshold_accuracy(s0, rng.normal(0.0, 1.0, 4000), rng) == pytest.approx(
        0.5, abs=0.03
    )
    with pytest.raises(ValueError):
        threshold_accuracy(s0[:3], s1[:3], rng, folds=4)


def test_reproducible_with_seed() -> None:
    def run(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        c = draw_circuit(4, 0.2, 8, rng)
        e = sample_effects_for_state(c, haar_state(4, rng), 6, rng)
        return pair_statistic(gram(e), [2, 4, 6])

    np.testing.assert_array_equal(run(11), run(11))
