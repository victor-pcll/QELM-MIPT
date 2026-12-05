"""Tests of :mod:`QELM.evaluation.product_encoding` (#434)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation.product_encoding import (
    haar_product_sample,
    haar_pure_reference,
    input_weight,
    monomials,
    one_shot_r2_exact,
    pauli_strings,
    r2_coefficients,
    ring_span,
    sample_bloch,
    string_counts,
    string_weights,
    weight_span_spectrum,
)
from QELM.evaluation.weight_spectrum import haar_weight_sample, weight_spectrum


def _random_state(
    n: int, rng: np.random.Generator, rank: int | None = None
) -> np.ndarray:
    d = 2**n
    a = rng.normal(size=(d, rank or d)) + 1j * rng.normal(size=(d, rank or d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def _random_povm(n: int, outcomes: int, rng: np.random.Generator) -> np.ndarray:
    """Effects ``K_m^dagger K_m`` of a random isometry (non-uniform ``p_0``)."""
    d = 2**n
    a = rng.normal(size=(outcomes * d, d)) + 1j * rng.normal(size=(outcomes * d, d))
    q, _ = np.linalg.qr(a)  # isometry d -> outcomes * d
    kraus = q.reshape(outcomes, d, d)
    return np.einsum("mji,mjk->mik", kraus.conj(), kraus)


def _letters(n: int) -> np.ndarray:
    return np.array(np.unravel_index(np.arange(4**n), (4,) * n)).T


def test_ring_span() -> None:
    assert ring_span(0, 6) == 0
    assert ring_span(0b000001, 6) == 1
    assert ring_span(0b100001, 6) == 2  # neighbours across the boundary
    assert ring_span(0b000101, 6) == 3
    assert ring_span(0b010101, 6) == 5
    assert ring_span(0b111111, 6) == 6
    assert ring_span(0b001001, 6) == 4


def test_weight_span_spectrum_against_brute_force() -> None:
    rng = np.random.default_rng(3)
    n = 4
    rho = _random_state(n, rng)
    ws, xz = weight_span_spectrum(rho, n)
    assert np.allclose(ws.sum(axis=1), weight_spectrum(rho, n))
    c = np.einsum("ij,aji->a", rho, pauli_strings(n)).real
    letters = _letters(n)
    weight = (letters > 0).sum(axis=1)
    no_y = ~(letters == 2).any(axis=1)
    masks = ((letters > 0) * (1 << np.arange(n)[::-1])).sum(axis=1)
    span = np.array([ring_span(int(m), n) for m in masks])
    for k in range(n + 1):
        assert xz[k] == pytest.approx(np.sum(c[(weight == k) & no_y] ** 2))
        for s in range(n + 1):
            sel = (weight == k) & (span == s)
            assert ws[k, s] == pytest.approx(np.sum(c[sel] ** 2), abs=1e-12)
    # the transpose (how the circuit returns rho) gives the same spectrum
    ws_t, xz_t = weight_span_spectrum(rho.T, n)
    assert np.allclose(ws, ws_t) and np.allclose(xz, xz_t)


def test_product_state_spectrum() -> None:
    """A pure product state on the XZ circle: W_k = C(N, k), all Y-free."""
    n = 4
    rng = np.random.default_rng(0)
    bloch = sample_bloch(n, 1, "xz", rng)[0]
    rho = np.ones((1, 1), dtype=complex)
    for b in bloch:
        rho = np.kron(rho, 0.5 * np.array([[1 + b[2], b[0]], [b[0], 1 - b[2]]]))
    ws, xz = weight_span_spectrum(rho, n)
    assert np.allclose(ws.sum(axis=1), string_counts(n, "xz") / 2.0 ** np.arange(n + 1))
    assert np.allclose(xz, ws.sum(axis=1))


def test_sample_matches_weight_spectrum_run() -> None:
    """Same random stream as #392: same circuit, record and W_k."""
    for p in (0.1, 0.4):
        a = haar_product_sample(6, p, (12, 24), np.random.default_rng(11))
        b = haar_weight_sample(6, p, (12, 24), np.random.default_rng(11))
        assert a.shape == (2, 8, 7)
        assert np.allclose(a[:, :7].sum(axis=2), b)
        assert np.all(a[:, 7] <= a[:, :7].sum(axis=2) + 1e-12)
    a1 = haar_product_sample(4, 0.2, (16,), np.random.default_rng(5))
    a2 = haar_product_sample(4, 0.2, (16,), np.random.default_rng(5))
    assert np.array_equal(a1, a2)
    with pytest.raises(ValueError):
        haar_product_sample(5, 0.2, (10,), np.random.default_rng(0))


@pytest.mark.parametrize("encoding", ["sphere", "xz"])
def test_encoding_covariance(encoding: str) -> None:
    """E[B_a] = 0 and E[B_a B_b] = w_a delta_ab for the monomials."""
    n = 2
    rng = np.random.default_rng(7)
    b = monomials(sample_bloch(n, 200_000, encoding, rng))
    cov = b.T @ b / len(b)
    assert np.allclose(cov, np.diag(string_weights(n, encoding)), atol=6e-3)
    w = string_weights(n, encoding)
    weight = (_letters(n) > 0).sum(axis=1)
    base = 3.0 if encoding == "sphere" else 2.0
    vis = w > 0
    assert np.allclose(w[vis], base ** -weight[vis])
    assert np.allclose(input_weight(n, encoding), base ** -np.arange(n + 1.0))


def test_monomials_are_traces() -> None:
    """Tr[P_a rho(x)] = B_a(x) for a product state."""
    n = 3
    rng = np.random.default_rng(2)
    bloch = sample_bloch(n, 4, "sphere", rng)
    b = monomials(bloch)
    paulis = pauli_strings(n)
    single = pauli_strings(1)  # I, X, Y, Z
    for s in range(4):
        rho = np.ones((1, 1), dtype=complex)
        for v in bloch[s]:
            rho = np.kron(rho, 0.5 * (single[0] + np.tensordot(v, single[1:], axes=1)))
        tr = np.einsum("ij,aji->a", rho, paulis).real
        assert np.allclose(tr, b[s])


@pytest.mark.parametrize("encoding", ["sphere", "xz"])
def test_one_shot_r2_monte_carlo(encoding: str) -> None:
    """R^2(K = 1) = o w J w o / sum w o^2 against sampled product inputs."""
    n = 2
    rng = np.random.default_rng(4)
    effects = _random_povm(n, 3, rng)
    assert np.allclose(effects.sum(axis=0), np.eye(4))
    o = rng.normal(size=4**n)
    formula, direct = one_shot_r2_exact(effects, o, encoding, n)
    assert formula == pytest.approx(direct, rel=1e-10)
    # Monte Carlo: E[y | m] from inputs drawn on the sphere / circle
    paulis = pauli_strings(n)
    tr = np.einsum("mij,aji->ma", effects, paulis).real  # Tr[E_m P_a]
    b = monomials(sample_bloch(n, 400_000, encoding, rng))
    prob = b @ tr.T / 2**n  # Pr(m | x)
    o[0] = 0.0
    y = b @ o
    pm = prob.mean(axis=0)
    cond = (prob * y[:, None]).mean(axis=0) / pm
    r2_mc = float(np.sum(pm * cond**2) / np.var(y))
    assert r2_mc == pytest.approx(formula, rel=0.03)
    assert 0 < formula < 1


@pytest.mark.parametrize("encoding", ["sphere", "xz"])
@pytest.mark.parametrize("prior", ["iid", "flat"])
def test_r2_coefficients_against_strings(encoding: str, prior: str) -> None:
    """sum_k a_k W_k = sum_a v_a w_a^2 J_aa / sum_a v_a w_a (string by string)."""
    n = 2
    rng = np.random.default_rng(9)
    effects = _random_povm(n, 4, rng)
    tr = np.einsum("mij,aji->ma", effects, pauli_strings(n)).real
    p0, c = tr[:, 0] / 2**n, tr / tr[:, :1]
    jdiag = p0 @ c**2
    w = string_weights(n, encoding)
    vis = (w > 0) & (np.arange(4**n) > 0)
    v = (
        np.ones_like(w)
        if prior == "iid"
        else np.where(w > 0, 1 / np.where(w > 0, w, 1), 0)
    )
    direct = np.sum((v * w**2 * jdiag)[vis]) / np.sum((v * w)[vis])
    weight = (_letters(n) > 0).sum(axis=1)
    wk = np.array([np.sum(jdiag[vis & (weight == k)]) for k in range(n + 1)])
    a = r2_coefficients(n, encoding, prior)
    assert a[0] == 0.0
    assert float(a @ wk) == pytest.approx(direct, rel=1e-12)
    # the flat prior weights every string equally: a_k = w_k / (number of strings)
    if prior == "flat":
        assert np.allclose(
            a[1:], input_weight(n, encoding)[1:] / string_counts(n, encoding)[1:].sum()
        )
    with pytest.raises(ValueError):
        r2_coefficients(n, "bloch", prior)


def test_haar_pure_reference() -> None:
    """Mean W_k of Haar-random pure states, all strings and Y-free strings."""
    n = 3
    rng = np.random.default_rng(1)
    acc_all, acc_xz = np.zeros(n + 1), np.zeros(n + 1)
    draws = 3000
    for _ in range(draws):
        ws, xz = weight_span_spectrum(_random_state(n, rng, rank=1), n)
        acc_all += ws.sum(axis=1)
        acc_xz += xz
    assert np.allclose(acc_all / draws, haar_pure_reference(n, "sphere"), rtol=0.03)
    assert np.allclose(acc_xz / draws, haar_pure_reference(n, "xz"), rtol=0.03)
