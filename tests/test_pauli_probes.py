"""Tests of isotropic tomography with single-Pauli probes (I ± P)/2^N (issue #435)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import draw_circuit, gram, sample_effects
from QELM.evaluation.fisher_anatomy import pauli_coordinates
from QELM.evaluation.pauli_probes import (
    draw_probe,
    pauli_index,
    pauli_labels,
    pauli_matrix,
    pauli_values,
    probe_lambda,
    probe_scores,
    probe_sigma2,
    probe_state,
    sample_effects_for_probe,
)
from QELM.evaluation.synthetic_tasks import (
    cross_gram,
    decoder_terms,
    task_r2,
    task_r2_matched,
)
from test_synthetic_tasks import (
    _dense_kraus,
    _enumerate,
    _exact_calibration,
    _small_circuit,
)


def test_index_labels_roundtrip_and_convention() -> None:
    n = 3
    for idx in range(4**n):
        assert pauli_index(pauli_labels(idx, n)) == idx
    # Same ordering as fisher_anatomy.pauli_coordinates.
    labels = np.array([2, 0, 3])
    p = pauli_matrix(labels)
    coords = pauli_coordinates(p[None] / 8)[0]
    expected = np.zeros(4**n)
    expected[pauli_index(labels)] = 1.0
    assert np.allclose(coords, expected)
    with pytest.raises(ValueError):
        pauli_labels(4**n, n)


def test_probe_state_is_a_density_matrix() -> None:
    rng = np.random.default_rng(0)
    for _ in range(10):
        labels, sign = draw_probe(3, rng)
        rho = probe_state(labels, sign)
        assert np.allclose(rho, rho.conj().T)
        assert np.trace(rho).real == pytest.approx(1.0)
        ev = np.linalg.eigvalsh(rho)
        assert ev.min() > -1e-12
        # Half the spectrum at 2^(1-N), half at 0, purity 2^(1-N).
        assert np.allclose(np.sort(ev), np.repeat([0.0, 0.25], 4))
        g = pauli_coordinates(rho[None])[0, 1:]
        assert np.sum(g**2) == pytest.approx(1.0)
        assert g[pauli_index(labels) - 1] == pytest.approx(sign)


def test_ensemble_moments_are_isotropic() -> None:
    """Exact average over all (a, s): E[g] = 0, E[g g^T] = I / (4^N - 1)."""
    n = 2
    dim = 4**n - 1
    gs = []
    for idx in range(1, 4**n):
        for sign in (1, -1):
            rho = probe_state(pauli_labels(idx, n), sign)
            gs.append(pauli_coordinates(rho[None])[0, 1:])
    g = np.array(gs)
    assert np.allclose(g.mean(axis=0), 0.0)
    assert np.allclose(g.T @ g / len(g), np.eye(dim) * probe_sigma2(n))
    assert probe_sigma2(n) == pytest.approx(1 / 15)
    assert np.allclose(probe_lambda(n, [1, 3]), [15.0, 5.0])


def test_draw_probe_is_uniform_and_seeded() -> None:
    n = 2
    rng = np.random.default_rng(3)
    draws = [draw_probe(n, rng) for _ in range(30_000)]
    idx = np.array([pauli_index(lab) for lab, _ in draws])
    signs = np.array([s for _, s in draws])
    assert idx.min() == 1 and idx.max() == 15
    counts = np.bincount(idx, minlength=16)[1:]
    expected = len(draws) / 15
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))
    assert abs(signs.mean()) < 5 / np.sqrt(len(draws))
    a = draw_probe(5, np.random.default_rng(9))
    b = draw_probe(5, np.random.default_rng(9))
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_pauli_values_and_scores_match_pauli_coordinates() -> None:
    circuit = draw_circuit(4, 0.2, 8, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    e = sample_effects(circuit, 7, rng)
    c = pauli_coordinates(e)
    for _ in range(20):
        labels, sign = draw_probe(4, rng)
        v = pauli_values(e, labels)
        assert np.allclose(v, c[:, pauli_index(labels)])
        assert np.allclose(v, np.einsum("sij,ji->s", e, pauli_matrix(labels)).real)
        g = pauli_coordinates(probe_state(labels, sign)[None])[0, 1:]
        assert np.allclose(probe_scores(e, labels, sign), c[:, 1:] @ g)
        assert np.all(np.abs(v) <= 1 + 1e-12)


def test_probe_sampler_valid_and_reproducible() -> None:
    circuit = draw_circuit(4, 0.2, 8, np.random.default_rng(5))
    labels = np.array([1, 3, 0, 2])
    e1 = sample_effects_for_probe(circuit, labels, -1, 9, np.random.default_rng(7))
    e2 = sample_effects_for_probe(circuit, labels, -1, 9, np.random.default_rng(7))
    assert e1.shape == (9, 16, 16)
    assert np.array_equal(e1, e2)
    assert np.allclose(np.einsum("sii->s", e1).real, 1.0)
    assert np.allclose(e1, e1.conj().transpose(0, 2, 1))
    with pytest.raises(ValueError):
        sample_effects_for_probe(circuit, labels[:3], 1, 2, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_effects_for_probe(circuit, labels, 0, 2, np.random.default_rng(0))


@pytest.mark.parametrize("sign", [1, -1])
def test_probe_sampler_follows_born_rule_of_the_mixed_state(sign: int) -> None:
    circuit = _small_circuit(11)
    effects, _ = _enumerate(circuit)
    labels = np.array([3, 1, 1, 2])
    rho = probe_state(labels, sign)
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    p_state = []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        k = _dense_kraus(circuit, dict(zip(slots, bits, strict=True)))
        p_state.append(float(np.trace(k @ rho @ k.conj().T).real))
    p = np.array(p_state)
    assert p.sum() == pytest.approx(1.0)
    shots = 20_000
    drawn = sample_effects_for_probe(
        circuit, labels, sign, shots, np.random.default_rng(6), batch=512
    )
    dist = np.linalg.norm(
        drawn.reshape(shots, 1, -1) - effects.reshape(1, len(effects), -1), axis=2
    )
    assert np.max(np.min(dist, axis=1)) < 1e-8
    freq = np.bincount(np.argmin(dist, axis=1), minlength=len(effects)) / shots
    err = np.sqrt(p * (1 - p) / shots)
    assert np.all(np.abs(freq - p) < 5 * err + 1e-12)


@pytest.mark.parametrize("k", [1, 16])
def test_monte_carlo_agrees_with_exact_r2(k: int) -> None:
    """Real probe states and exact Born shots against the formula with sigma^2 = 1/D."""
    circuit = _small_circuit(11)
    effects, probs = _enumerate(circuit)
    cal = _exact_calibration(effects, probs)
    w = np.sqrt(probs)
    n, dim = 4, 255
    sigma2 = probe_sigma2(n)
    lam = 1 / (k * sigma2)
    rng = np.random.default_rng(12)
    s = []
    for _ in range(3000):
        labels, sign = draw_probe(n, rng)
        shot_e = sample_effects_for_probe(circuit, labels, sign, k, rng)
        gg, hh = decoder_terms(
            cal,
            w[:, None] * cross_gram(effects, shot_e),
            gram(shot_e),
            w * probe_scores(effects, labels, sign),
            probe_scores(shot_e, labels, sign),
            [k],
            [lam],
        )
        s.append(2 * gg[0, 0] - hh[0, 0])
    s = np.array(s)
    r2_mc = s.mean()  # |g|^2 = 1
    err = s.std(ddof=1) / np.sqrt(len(s))
    r2_th = float(task_r2_matched(cal.mu, k, sigma2, dim))
    assert r2_th > 0
    assert err < r2_th / 3  # the comparison is not vacuous
    assert abs(r2_mc - r2_th) < 4 * err


def test_same_lambda_gives_same_r2_as_haar() -> None:
    """At equal lambda, probes and Haar inputs differ only through the 1/K term."""
    rng = np.random.default_rng(1)
    mu = rng.random(60) ** 2
    n, dim = 4, 255
    for k_haar in (1, 2, 4):
        lam = (2**n + 1) / k_haar
        k_probe = dim / lam
        r_haar = float(task_r2(mu, lam, k_haar, 1 / (2**n + 1), dim))
        r_probe = float(task_r2(mu, lam, k_probe, probe_sigma2(n), dim))
        bound = np.sum(mu**2 / (mu + lam) ** 2) / dim / k_haar
        assert abs(r_probe - r_haar) <= bound + 1e-15
        assert r_probe <= r_haar
