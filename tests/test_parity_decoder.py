"""Tests of the circuit-aware parity decoder (issue #430)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import HaarCircuit, draw_circuit, sample_effects
from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.parity_decoder import (
    bayes_parity,
    draw_scrambled_circuit,
    evaluate_circuit,
    hamming_weights,
    linear_r2_exact,
    linear_weights,
    parities,
    record_posteriors,
    resample,
    score,
    shannon_information,
    walsh_hadamard,
    y_by_weight,
)
from QELM.models.circuits.stabilizer import periodic_bonds


def _enumerate(circuit: HaarCircuit) -> tuple[np.ndarray, np.ndarray]:
    """Every record: posterior ``q_m`` (rows) and Born probability of ``I/2^N``."""
    n = circuit.n
    dim = 2**n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    qs, probs = [], []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        outcomes = dict(zip(slots, bits, strict=True))
        k = np.eye(dim, dtype=complex)
        for t in range(circuit.depth):
            for (a, b), gate in zip(
                periodic_bonds(n, t), circuit.gates[t], strict=True
            ):
                k = apply_pair(k.T, n, a, b, gate).T
            for site in np.flatnonzero(circuit.mask[t]):
                bit = (np.arange(dim) >> (n - 1 - site)) & 1
                k = np.diag((bit == outcomes[(t, int(site))]).astype(float)) @ k
        col = (np.abs(k) ** 2).sum(axis=0)  # Pr(m | x)
        tr = col.sum()
        if tr < 1e-14:
            continue
        qs.append(col / tr)
        probs.append(tr / dim)
    return np.array(qs), np.array(probs)


def _identity_circuit(n: int, depth: int, mask: np.ndarray) -> HaarCircuit:
    gates = tuple(
        tuple(np.eye(4, dtype=complex) for _ in periodic_bonds(n, t))
        for t in range(depth)
    )
    return HaarCircuit(n=n, gates=gates, mask=mask)


def test_walsh_hadamard_matches_dense() -> None:
    rng = np.random.default_rng(0)
    n = 4
    v = rng.random((3, 2**n))
    x = np.arange(2**n)
    h = np.array(
        [[(-1) ** bin(int(a & b)).count("1") for b in x] for a in x], dtype=float
    )
    np.testing.assert_allclose(walsh_hadamard(v), v @ h.T, atol=1e-12)
    with pytest.raises(ValueError):
        walsh_hadamard(np.ones(6))


def test_parities_and_weights() -> None:
    np.testing.assert_array_equal(parities(2), [1, -1, -1, 1])
    np.testing.assert_array_equal(hamming_weights(3), [0, 1, 1, 2, 1, 2, 2, 3])
    # The parity is the last Walsh-Hadamard component.
    v = np.random.default_rng(1).random(16)
    assert walsh_hadamard(v)[-1] == pytest.approx(v @ parities(4))


def test_record_posteriors_are_the_diagonal_of_the_effects() -> None:
    circuit = draw_circuit(4, 0.3, 6, np.random.default_rng(2))
    q = record_posteriors(circuit, 20, np.random.default_rng(3), dtype=np.complex128)
    e = sample_effects(circuit, 20, np.random.default_rng(3), batch=16)
    np.testing.assert_allclose(q, np.einsum("sii->si", e).real, atol=1e-12)
    assert np.all(q >= 0)
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12)


def test_full_first_layer_measurement_reveals_the_input() -> None:
    n = 4
    mask = np.zeros((3, n), dtype=bool)
    mask[0] = True
    circuit = _identity_circuit(n, 3, mask)
    rng = np.random.default_rng(4)
    q = record_posteriors(circuit, 512, rng)
    assert np.all(np.isclose(q.max(axis=1), 1.0))
    c = walsh_hadamard(q)
    y = y_by_weight(c, n)
    np.testing.assert_allclose(y, 2**n + 1, rtol=1e-6)
    x = rng.integers(0, 2**n, size=50)
    picks = resample(q, x, 1, rng)
    # Each input picks a record consistent with it.
    assert np.all(q[picks[:, 0], x] > 0.99)
    acc, r2 = score(parities(n)[x], bayes_parity(q, x, picks))
    assert acc == 1.0
    assert r2 == pytest.approx(1.0)


def test_no_measurement_gives_no_information() -> None:
    n = 4
    circuit = _identity_circuit(n, 2, np.zeros((2, n), dtype=bool))
    rng = np.random.default_rng(5)
    q = record_posteriors(circuit, 8, rng)
    np.testing.assert_allclose(q, 1.0 / 2**n, atol=1e-7)
    np.testing.assert_allclose(y_by_weight(walsh_hadamard(q), n), 0.0, atol=1e-10)
    x = rng.integers(0, 2**n, size=10)
    y_hat = bayes_parity(q, x, resample(q, x, 4, rng))
    np.testing.assert_allclose(y_hat, 0.0, atol=1e-6)
    assert score(parities(n)[x], y_hat) == (0.5, 0.0)


def test_scrambled_circuit_masks_the_first_half_layers() -> None:
    c = draw_scrambled_circuit(6, 0.9, 5, 4, np.random.default_rng(6))
    assert c.depth == 9
    assert not c.mask[:4].any()
    assert c.mask[4:].any()
    with pytest.raises(ValueError):
        draw_scrambled_circuit(6, 0.5, 5, -1, np.random.default_rng(6))


def test_resample_draws_distinct_records() -> None:
    rng = np.random.default_rng(7)
    q = rng.dirichlet(np.ones(16), size=40)
    picks = resample(q, np.arange(5), 10, rng)
    assert picks.shape == (5, 10)
    assert all(len(set(row)) == 10 for row in picks)
    with pytest.raises(ValueError):
        resample(q, np.arange(5), 41, rng)
    # An input that no pool record supports.
    q[:, 3] = 0.0
    with pytest.raises(ValueError):
        resample(q, np.array([3]), 1, rng)


def test_resample_follows_the_likelihood() -> None:
    # Two records, the first ten times more likely for input 0.
    q = np.array([[10.0, 1.0], [1.0, 10.0]]) / 11.0
    picks = resample(q, np.zeros(20000, dtype=int), 1, np.random.default_rng(8))
    assert np.mean(picks == 0) == pytest.approx(10 / 11, abs=0.01)


@pytest.fixture(scope="module")
def small_circuit() -> tuple[HaarCircuit, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    circuit = draw_circuit(4, 0.25, 4, rng)
    mask = np.zeros_like(circuit.mask)
    mask[1, 0] = mask[2, 2] = mask[3, 1] = mask[3, 3] = True
    circuit = HaarCircuit(n=4, gates=circuit.gates, mask=mask)
    q, prob = _enumerate(circuit)
    return circuit, q, prob


def test_bayes_k1_r2_equals_the_parity_fisher_information(
    small_circuit: tuple[HaarCircuit, np.ndarray, np.ndarray],
) -> None:
    circuit, q_all, prob = small_circuit
    np.testing.assert_allclose(prob.sum(), 1.0, atol=1e-12)
    c_par = q_all @ parities(4)
    j_par = float(prob @ c_par**2)
    # Exact Bayes K = 1: E_x E_{m|x} [(y - E[y|m])^2] = 1 - J_par.
    lik = q_all * prob[:, None] * 2**4  # Pr(m | x)
    mse = np.mean([lik[:, x] @ (parities(4)[x] - c_par) ** 2 for x in range(16)])
    assert 1.0 - mse == pytest.approx(j_par, abs=1e-12)
    # Monte Carlo: Born pool, resampled K = 1 records.
    rng = np.random.default_rng(10)
    q = record_posteriors(circuit, 4000, rng)
    x = rng.integers(0, 16, size=20000)
    _, r2 = score(parities(4)[x], bayes_parity(q, x, resample(q, x, 1, rng)))
    assert r2 == pytest.approx(j_par, abs=0.02)
    yw = y_by_weight(walsh_hadamard(q), 4)
    assert yw[-1] / 17 == pytest.approx(j_par, abs=0.01)


def test_linear_r2_exact_matches_monte_carlo(
    small_circuit: tuple[HaarCircuit, np.ndarray, np.ndarray],
) -> None:
    _, q_all, prob = small_circuit
    c = walsh_hadamard(q_all)[:, 1:]
    j = (c * prob[:, None]).T @ c
    lik = q_all * prob[:, None] * 2**4
    rng = np.random.default_rng(11)
    for k in (1, 3, 8):
        w = linear_weights(j, k)
        x = rng.integers(0, 16, size=20000)
        cum = np.cumsum(lik[:, x], axis=0)
        u = rng.random((k, len(x)))
        m = np.array([(cum < u[i]).sum(axis=0) for i in range(k)])  # (k, B)
        m = np.minimum(m, len(prob) - 1)
        y_hat = c[m].sum(axis=0) @ w / k
        _, r2 = score(parities(4)[x], y_hat)
        assert r2 == pytest.approx(linear_r2_exact(j, k), abs=0.02)
    # The exact R^2 of every direction is in [0, 1].
    for a in range(15):
        assert -1e-12 <= linear_r2_exact(j, 4, index=a) <= 1 + 1e-12


def test_evaluate_circuit_is_reproducible() -> None:
    circuit = draw_scrambled_circuit(4, 0.2, 16, 8, np.random.default_rng(12))
    a = evaluate_circuit(circuit, 64, [1, 4], 50, np.random.default_rng(13))
    b = evaluate_circuit(circuit, 64, [1, 4], 50, np.random.default_rng(13))
    assert a == b
    assert len(a["y_by_weight"]) == 4
    assert set(a["k"]) == {"1", "4"}
    for v in a["k"].values():
        assert 0.0 <= v["bayes_acc"] <= 1.0
        assert 0.0 <= v["linear_acc"] <= 1.0


def test_shannon_information_limits() -> None:
    n = 3
    assert shannon_information(np.full((4, 2**n), 1 / 2**n)) == pytest.approx(0.0)
    assert shannon_information(np.eye(2**n)) == pytest.approx(n)
    # Porter-Thomas posteriors of large N: about (1 - gamma) / ln 2 bits.
    rng = np.random.default_rng(14)
    q = rng.exponential(size=(200, 2**12))
    q /= q.sum(axis=1, keepdims=True)
    assert shannon_information(q) == pytest.approx(
        (1 - np.euler_gamma) / np.log(2), abs=0.01
    )
