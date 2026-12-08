"""Tests of the synthetic-task learnability with a fixed-lambda ridge (issue #418)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import (
    HaarCircuit,
    draw_circuit,
    effective_dimension,
    gram,
    gram_spectrum,
    sample_effects,
)
from QELM.evaluation.fisher_anatomy import pauli_coordinates
from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.synthetic_tasks import (
    Calibration,
    calibrate,
    cross_gram,
    decoder_terms,
    haar_state,
    one_shot_bias_bound,
    one_shot_y,
    pure_r2,
    sample_effects_for_state,
    state_scores,
    target_spread,
    task_r2,
    task_r2_matched,
)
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
    """Every record: normalised effects and Born probabilities of ``I / 2^N``."""
    dim = 2**circuit.n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    effects, probs = [], []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        k = _dense_kraus(circuit, dict(zip(slots, bits, strict=True)))
        e = k.conj().T @ k
        tr = np.trace(e).real
        if tr < 1e-14:
            continue
        effects.append(e / tr)
        probs.append(tr / dim)
    return np.array(effects), np.array(probs)


def _small_circuit(seed: int, slots: int = 5) -> HaarCircuit:
    """A ``N = 4`` circuit with exactly ``slots`` measured sites."""
    rng = np.random.default_rng(seed)
    while True:
        c = draw_circuit(4, 0.15, 6, rng)
        if int(c.mask.sum()) == slots:
            return c


def _exact_calibration(effects: np.ndarray, probs: np.ndarray) -> Calibration:
    """Calibration of the exact ``J = sum_m p0(m) c c^T`` (weighted records)."""
    w = np.sqrt(probs)
    gw = w[:, None] * gram(effects) * w[None, :]
    cal = calibrate(gw)
    return Calibration(records=1, mu=cal.gamma, u=cal.u, gamma=cal.gamma)


def test_task_r2_matched_is_wiener_plus_one_over_k() -> None:
    rng = np.random.default_rng(0)
    mu = rng.random(30) ** 3
    dim, sigma2 = 255, 1 / 17
    for k in (1, 3, 40):
        lam = 1 / (k * sigma2)
        want = (
            effective_dimension(mu, lam) + np.sum(mu**2 / (mu + lam) ** 2) / k
        ) / dim
        assert task_r2_matched(mu, k, sigma2, dim) == pytest.approx(float(want))


def test_task_r2_limits() -> None:
    mu = np.array([0.5, 0.2, 0.01])
    dim, sigma2 = 255, 1 / 17
    lam = 1e8  # far above every mu: 2 Tr J / lambda - Tr J / (K sigma^2 lambda^2)
    r2 = task_r2(mu, lam, 1.0, sigma2, dim)
    want = (2 * mu.sum() / lam - mu.sum() / sigma2 / lam**2) / dim
    assert r2 == pytest.approx(want)
    # A pure-effect circuit (Tr J = 2^N - 1) far in the shot-starved regime
    # (matched lambda = 1 / (K sigma^2) >> 1) gives R^2_pure.
    n, tiny = 4, 1e-7
    mu_pure = np.full(2**n - 1, 1.0)
    got = task_r2_matched(mu_pure, 3.0, tiny, 4**n - 1)
    assert got == pytest.approx(float(pure_r2(n, 3.0, tiny)), rel=1e-5)
    with pytest.raises(ValueError):
        task_r2(mu, 0.0, 1.0, sigma2, dim)
    with pytest.raises(ValueError):
        task_r2(mu, 1.0, 0.5, sigma2, dim)


def test_target_spread_zero_for_flat_spectrum() -> None:
    dim = 15
    mu = np.full(dim, 0.3)
    assert target_spread(mu, 1.0, 2.0, 0.2, dim) == pytest.approx(0.0, abs=1e-12)
    assert target_spread(np.array([0.3]), 1.0, 2.0, 0.2, dim) > 0


def test_haar_state_normalised_and_seeded() -> None:
    a = haar_state(4, np.random.default_rng(3))
    b = haar_state(4, np.random.default_rng(3))
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert np.array_equal(a, b)


def test_sampler_effects_valid_and_reproducible() -> None:
    circuit = draw_circuit(4, 0.2, 8, np.random.default_rng(1))
    psi = haar_state(4, np.random.default_rng(2))
    e1 = sample_effects_for_state(circuit, psi, 20, np.random.default_rng(5), batch=7)
    e2 = sample_effects_for_state(circuit, psi, 20, np.random.default_rng(5), batch=7)
    assert np.array_equal(e1, e2)
    assert np.allclose(np.einsum("sii->s", e1).real, 1.0)
    assert np.allclose(e1, e1.conj().transpose(0, 2, 1))
    assert np.min(np.linalg.eigvalsh(e1)) > -1e-10


def test_sampler_follows_born_rule_of_the_state() -> None:
    circuit = _small_circuit(11)
    effects, _ = _enumerate(circuit)
    psi = haar_state(4, np.random.default_rng(4))
    p_state = []
    for bits in itertools.product((0, 1), repeat=int(circuit.mask.sum())):
        slots = [
            (t, int(s))
            for t in range(circuit.depth)
            for s in np.flatnonzero(circuit.mask[t])
        ]
        k = _dense_kraus(circuit, dict(zip(slots, bits, strict=True)))
        p_state.append(float(np.linalg.norm(k @ psi) ** 2))
    p_state = np.array(p_state)
    assert p_state.sum() == pytest.approx(1.0)
    shots = 20_000
    drawn = sample_effects_for_state(circuit, psi, shots, np.random.default_rng(6))
    dist = np.linalg.norm(
        drawn.reshape(shots, 1, -1) - effects.reshape(1, len(effects), -1), axis=2
    )
    idx = np.argmin(dist, axis=1)
    assert np.max(np.min(dist, axis=1)) < 1e-8
    freq = np.bincount(idx, minlength=len(effects)) / shots
    err = np.sqrt(p_state * (1 - p_state) / shots)
    assert np.all(np.abs(freq - p_state) < 5 * err + 1e-12)


def test_cross_gram_and_scores_match_pauli_coordinates() -> None:
    circuit = draw_circuit(4, 0.2, 8, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    a = sample_effects(circuit, 6, rng)
    b = sample_effects(circuit, 5, rng)
    ca = pauli_coordinates(a)[:, 1:]
    cb = pauli_coordinates(b)[:, 1:]
    assert np.allclose(cross_gram(a, b), ca @ cb.T)
    psi = haar_state(4, rng)
    g = pauli_coordinates(np.outer(psi, psi.conj())[None])[0, 1:]
    assert np.sum(g**2) == pytest.approx(2**4 - 1)
    assert np.allclose(state_scores(a, psi), ca @ g)


def test_decoder_terms_match_explicit_pauli_algebra() -> None:
    circuit = draw_circuit(4, 0.15, 8, np.random.default_rng(7))
    rng = np.random.default_rng(8)
    cal_e = sample_effects(circuit, 40, rng)
    psi = haar_state(4, rng)
    shot_e = sample_effects_for_state(circuit, psi, 6, rng)
    cal = calibrate(gram(cal_e))
    shots, lams = [1, 3, 6], [0.05, 1.0, 20.0]
    gg, hh = decoder_terms(
        cal,
        cross_gram(cal_e, shot_e),
        gram(shot_e),
        state_scores(cal_e, psi),
        state_scores(shot_e, psi),
        shots,
        lams,
    )
    c = pauli_coordinates(cal_e)[:, 1:]
    cs = pauli_coordinates(shot_e)[:, 1:]
    g = pauli_coordinates(np.outer(psi, psi.conj())[None])[0, 1:]
    j = c.T @ c / len(c)
    for i, k in enumerate(shots):
        phi = cs[:k].sum(axis=0)
        for li, lam in enumerate(lams):
            ghat = np.linalg.solve(j + lam * np.eye(len(j)), phi) / k
            assert gg[i, li] == pytest.approx(ghat @ g, rel=1e-8, abs=1e-10)
            assert hh[i, li] == pytest.approx(ghat @ ghat, rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("k", [1, 4])
def test_monte_carlo_agrees_with_exact_r2(k: int) -> None:
    """Real Haar states and Born shots against the exact second-moment formula."""
    circuit = _small_circuit(11)
    effects, probs = _enumerate(circuit)
    cal = _exact_calibration(effects, probs)
    w = np.sqrt(probs)
    n, sigma2, dim = 4, 1 / 17, 255
    lam = 1 / (k * sigma2)
    rng = np.random.default_rng(12)
    s = []
    for _ in range(1500):
        psi = haar_state(n, rng)
        shot_e = sample_effects_for_state(circuit, psi, k, rng)
        gg, hh = decoder_terms(
            cal,
            w[:, None] * cross_gram(effects, shot_e),
            gram(shot_e),
            w * state_scores(effects, psi),
            state_scores(shot_e, psi),
            [k],
            [lam],
        )
        s.append(2 * gg[0, 0] - hh[0, 0])
    s = np.array(s)
    r2_mc = s.mean() / (2**n - 1)
    err = s.std(ddof=1) / np.sqrt(len(s)) / (2**n - 1)
    r2_th = float(task_r2_matched(cal.mu, k, sigma2, dim))
    assert abs(r2_mc - r2_th) < 4 * err
    assert r2_th > 0


# ---------------------------------------------------------------------------
# One-shot learnability from Born samples of W (issue #422)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [4, 6, 8])
def test_one_shot_y_is_trace_of_j_up_to_the_bound(n: int) -> None:
    """At K = 1 and lambda = 2^N + 1, Y = Tr J / (2^N - 1) within the bound."""
    rng = np.random.default_rng(n)
    mu = rng.uniform(0, 1, size=4**n // 3) ** 3  # 0 <= J <= 1, uneven spectrum
    s2 = 1.0 / (2**n + 1)
    y = float(task_r2_matched(mu, 1, s2, 4**n - 1) / pure_r2(n, 1, s2))
    y_w = mu.sum() / (2**n - 1)
    lam = 2**n + 1
    exact_bias = np.sum(mu**3 / (mu + lam) ** 2) / (2**n - 1)
    assert y_w - y == pytest.approx(exact_bias, rel=1e-6)
    mu_bar = np.sum(mu**2) / mu.sum()
    assert 0 <= (y_w - y) / y_w <= one_shot_bias_bound(mu_bar, n)


def test_one_shot_y_from_circuit_weights_matches_spectrum() -> None:
    """The mean of W = 2^N Tr[e^2] - 1 over Born records is Tr J_S."""
    rng = np.random.default_rng(7)
    n = 4
    circuit = draw_circuit(n, 0.2, 4 * n, rng)
    e = sample_effects(circuit, 200, rng)
    g = gram(e)
    w = 2**n * np.einsum("sij,sji->s", e, e).real - 1
    np.testing.assert_allclose(w, np.diag(g), rtol=1e-10, atol=1e-10)
    mean, err = one_shot_y(w, n)
    assert mean == pytest.approx(gram_spectrum(g).sum() / (2**n - 1), rel=1e-10)
    assert err > 0
    # W = 2^(N - Delta_2) - 1, Delta_2 the Renyi-2 entropy of e_m / Tr e_m
    delta2 = -np.log2(np.einsum("sij,sji->s", e, e).real)
    np.testing.assert_allclose(w, 2.0 ** (n - delta2) - 1, rtol=1e-10)


def test_one_shot_y_needs_two_samples() -> None:
    with pytest.raises(ValueError):
        one_shot_y(np.array([3.0]), 4)
