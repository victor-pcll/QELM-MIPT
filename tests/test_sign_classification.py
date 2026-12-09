"""Tests of the one-shot sign classification (issue #451)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation import blackbox_k1 as bb
from QELM.evaluation import sign_classification as sc


def test_isotropic_observable_is_traceless_hermitian_with_unit_pauli_variance() -> None:
    rng = np.random.default_rng(0)
    coeffs = []
    for _ in range(40):
        o = sc.isotropic_observable(3, rng)
        assert np.allclose(o, o.conj().T)
        assert abs(np.trace(o)) < 1e-10
        c = sc.pauli_coefficients(o)
        assert abs(c[0]) < 1e-12
        coeffs.append(c[1:])
    c = np.concatenate(coeffs)
    # 40 * 63 standard normals: mean 0, variance 1 within ~5 standard errors.
    assert abs(c.mean()) < 5 / np.sqrt(c.size)
    assert abs(c.var() - 1) < 5 * np.sqrt(2 / c.size)


def test_pauli_coefficients_reconstruct_known_operator() -> None:
    z = np.diag([1.0, -1.0])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    o = 0.7 * np.kron(z, np.eye(2)) - 1.3 * np.kron(x, z)
    c = sc.pauli_coefficients(o.astype(complex))
    expected = np.zeros(16)
    expected[3 * 4 + 0] = 0.7  # Z I
    expected[1 * 4 + 3] = -1.3  # X Z
    assert np.allclose(c, expected)


def test_target_variance_matches_haar_sampling() -> None:
    rng = np.random.default_rng(1)
    o = sc.isotropic_observable(3, rng)
    psi = bb.sample_inputs(3, 40000, rng)
    f = np.einsum("si,ij,sj->s", psi.conj(), o, psi).real
    assert f.var() == pytest.approx(sc.target_variance(o), rel=0.03)


def test_sign_kernel_commutes_with_o_and_is_close_to_gaussian_value() -> None:
    rng = np.random.default_rng(2)
    o = sc.isotropic_observable(4, rng)
    m = sc.sign_kernel(o, 200000, rng)
    assert np.allclose(m, m.conj().T)
    assert np.allclose(m @ o, o @ m, atol=1e-10)
    d = 16
    lin = np.sqrt(2 / np.pi) * o / (d * (d + 1) * np.sqrt(sc.target_variance(o)))
    assert np.linalg.norm(m - lin) / np.linalg.norm(lin) < 0.15
    # Direct Monte Carlo of E[sgn(f) |psi><psi|].
    psi = bb.sample_inputs(4, 100000, rng)
    f = np.einsum("si,ij,sj->s", psi.conj(), o, psi).real
    direct = np.einsum("s,si,sj->ij", np.sign(f), psi, psi.conj()) / f.size
    assert np.linalg.norm(m - direct) / np.linalg.norm(m) < 0.15


def test_record_terms_limits() -> None:
    rng = np.random.default_rng(3)
    o = sc.isotropic_observable(4, rng)
    d = 16
    c0 = bb.draw_circuit(4, 0.0, 8, rng, gate="clifford")
    r = sc.record_terms(c0, [4, 8], o, o, 3, rng)
    assert np.allclose(r.weight, 0.0, atol=1e-10)
    assert np.allclose(r.fhat, 0.0, atol=1e-10)
    # Every site measured after every half-layer: e_m is a basis projector
    # pulled back by unitaries, a pure state, W = d - 1.
    c1 = bb.draw_circuit(4, 1.0, 8, rng, gate="haar")
    r = sc.record_terms(c1, [2, 8], o, None, 3, rng)
    assert np.allclose(r.weight, d - 1)
    assert np.all(r.q == 0)
    # Clifford: W = 2^{N - Delta} - 1 is an integer.
    c2 = bb.draw_circuit(4, 0.2, 8, rng, gate="clifford")
    r = sc.record_terms(c2, [4, 8], o, None, 5, rng)
    assert np.allclose(r.weight, np.round(r.weight), atol=1e-8)
    with pytest.raises(ValueError):
        sc.record_terms(c2, [0, 8], o, None, 1, rng)


def test_record_terms_reproducible() -> None:
    o = sc.isotropic_observable(4, np.random.default_rng(4))
    c = bb.draw_circuit(4, 0.3, 8, np.random.default_rng(5), gate="clifford")
    a = sc.record_terms(c, [4, 8], o, o, 4, np.random.default_rng(6))
    b = sc.record_terms(c, [4, 8], o, o, 4, np.random.default_rng(6))
    assert np.array_equal(a.fhat, b.fhat) and np.array_equal(a.weight, b.weight)


def test_direct_experiment_agrees_with_exact_accuracy() -> None:
    """Fully measured Haar circuit: Monte Carlo of y_hat == y vs the exact value."""
    rng = np.random.default_rng(7)
    n, d = 4, 16
    o = sc.isotropic_observable(n, rng)
    ker = sc.sign_kernel(o, 400000, rng)
    circuit = bb.draw_circuit(n, 1.0, 2, rng, gate="haar")
    r = sc.record_terms(circuit, [2], o, ker, 4000, rng)
    exact = sc.accuracies(
        r.fhat[:, 0], r.q[:, 0], r.weight[:, 0], sc.target_variance(o), d
    )["lmmse"]
    hits = []
    for _ in range(10):
        psi = bb.sample_inputs(n, 4000, rng)
        y, f = sc.direct_accuracy(circuit, psi, o, [2], rng)
        hits.append(y == np.sign(f[:, 0]))
    h = np.concatenate(hits)
    se = 0.5 / np.sqrt(h.size)
    assert abs(h.mean() - exact[0]) < 4 * np.hypot(se, exact[1])
    assert exact[0] > 0.5


def test_direct_predictions_are_record_posterior_means() -> None:
    """Without measurements the record is empty and f(m) = Tr(O) / ... = 0."""
    rng = np.random.default_rng(8)
    o = sc.isotropic_observable(4, rng)
    c = bb.draw_circuit(4, 0.0, 4, rng, gate="clifford")
    psi = bb.sample_inputs(4, 20, rng, "stabilizer")
    y, f = sc.direct_accuracy(c, psi, o, [2, 4], rng)
    assert y.shape == (20,) and f.shape == (20, 2)
    assert np.allclose(f, 0.0, atol=1e-10)
    assert set(np.unique(y)) <= {-1.0, 1.0}


def test_accuracies_on_gaussian_predictions() -> None:
    """Gaussian f(m) with the Gaussian kernel: lmmse = gaussian = Sheppard."""
    rng = np.random.default_rng(9)
    d, sigma2 = 64, 63.0
    fhat = rng.standard_normal(400000) * 0.05
    q = np.sqrt(2 / np.pi) * fhat / np.sqrt(sigma2)
    w = np.full_like(fhat, 10.0)
    a = sc.accuracies(fhat, q, w, sigma2, d)
    assert a["lmmse"][0] == pytest.approx(a["gaussian"][0], abs=1e-12)
    assert a["sheppard"][0] - 0.5 == pytest.approx(a["gaussian"][0] - 0.5, rel=0.01)
    # Constant W: E sqrt(W) = sqrt(E W), purity formula = small-R^2 Sheppard.
    assert a["purity"][0] - 0.5 == pytest.approx(a["sheppard_iso"][0] - 0.5, rel=1e-4)
    assert a["r2_iso"][0] == pytest.approx(10.0 / (65**2 * 63))


def test_clifford_advantage_and_gain() -> None:
    assert sc.clifford_advantage(np.array([0]), 8)[0] == pytest.approx(1.0)
    assert sc.clifford_advantage(np.array([8]), 8)[0] == pytest.approx(0.0)
    v = sc.clifford_advantage(np.array([3]), 6)[0]
    assert v == pytest.approx(np.sqrt((2**3 - 1) / (2**6 - 1)))
    big = sc.clifford_advantage(np.array([0, 10, 128]), 128)
    assert np.all(np.isfinite(big))
    assert big[1] == pytest.approx(2.0**-5)
    delta = np.zeros((5, 3, 2), dtype=int)
    delta[..., 0] = 2
    m, s = sc.accuracy_gain(delta, 4, 0, 1)
    assert m.shape == (3,) and np.allclose(s, 0.0)
    assert np.allclose(m, 1.0 - np.sqrt(3 / 15))


def test_ties_are_coin_flips() -> None:
    f = np.array([1e-17, -1e-16, 0.3, -0.2])
    z = sc.zero_ties(f, 4.0)
    assert np.array_equal(z, [0.0, 0.0, 0.3, -0.2])
    y = np.array([1.0, -1.0, 1.0, 1.0])
    assert np.array_equal(sc.direct_hits(y, z), [0.5, 0.5, 1.0, 0.0])
    # No measurement: every record is a tie, exact accuracy 1/2.
    rng = np.random.default_rng(10)
    o = sc.isotropic_observable(4, rng)
    c = bb.draw_circuit(4, 0.0, 4, rng, gate="clifford")
    r = sc.record_terms(c, [4], o, sc.sign_kernel(o, 1000, rng), 5, rng)
    a = sc.accuracies(r.fhat[:, 0], r.q[:, 0], r.weight[:, 0], 1.0, 16)
    assert a["lmmse"][0] == 0.5
