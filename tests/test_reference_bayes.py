"""Tests of the reference-qubit Bayesian decoder (issue #432)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import HaarCircuit, draw_circuit
from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.reference_bayes import (
    k_shot_accuracy,
    reference_entropy_bits,
    sample_reference_records,
)
from QELM.models.circuits.stabilizer import periodic_bonds


def _project(psi: np.ndarray, n: int, qubit: int, bit: int) -> np.ndarray:
    """Project qubit ``qubit`` of an ``n``-qubit vector on ``|bit>`` (no norm)."""
    mask = (np.arange(2**n) >> (n - 1 - qubit)) & 1
    return np.where(mask == bit, psi, 0.0)


def _flip(psi: np.ndarray, n: int, qubit: int) -> np.ndarray:
    return psi[np.arange(2**n) ^ (1 << (n - 1 - qubit))]


def _slow_reference(
    circuit: HaarCircuit, t0: int, site: int, outcomes: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Full ``N + 1``-qubit simulation with ``R`` as qubit 0, given the outcomes.

    Returns the Bloch vector of ``R`` conditioned on the record, and the
    likelihoods ``P(m | Q = 0)``, ``P(m | Q = 1)`` of the record computed by
    two independent runs with the site reset to ``|Q>`` and no ``R``.
    """
    n = circuit.n

    def run(mode: str) -> np.ndarray:
        nq = n + 1 if mode == "bell" else n
        off = 1 if mode == "bell" else 0
        psi = np.zeros(2**nq, dtype=complex)
        psi[0] = 1.0
        it = iter(outcomes.tolist())
        for t in range(circuit.depth):
            if t == t0:
                o = next(it)
                psi = _project(psi, nq, site + off, o)
                if o:
                    psi = _flip(psi, nq, site + off)
                if mode == "bell":  # H on R, then CNOT R -> site
                    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2.0)
                    psi = (h @ psi.reshape(2, -1)).reshape(-1)
                    rows = psi.reshape(2, -1)
                    rows[1] = _flip(rows[1], n, site)
                    psi = rows.reshape(-1)
                elif mode == "q1":
                    psi = _flip(psi, nq, site)
            for (a, b), g in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
                psi = apply_pair(psi, nq, a + off, b + off, g)
            for m in np.flatnonzero(circuit.mask[t]).tolist():
                psi = _project(psi, nq, m + off, next(it))
        return psi

    bell = run("bell").reshape(2, -1)
    rho = bell @ bell.conj().T
    rho = rho / np.trace(rho).real
    bloch = np.array(
        [2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real]
    )
    p0 = float(np.sum(np.abs(run("q0")) ** 2))
    p1 = float(np.sum(np.abs(run("q1")) ** 2))
    return bloch, p0, p1


@pytest.mark.parametrize("t0", [0, 3])
def test_matches_full_simulation(t0: int) -> None:
    rng = np.random.default_rng(1)
    circuit = draw_circuit(4, 0.3, 8, rng)
    rec = sample_reference_records(circuit, t0, 12, rng, batch=5, return_outcomes=True)
    assert rec.outcomes is not None
    assert rec.outcomes.shape == (
        12,
        int(circuit.mask[t0:].sum() + circuit.mask[:t0].sum() + 1),
    )
    for s in range(12):
        bloch, p0, p1 = _slow_reference(circuit, t0, 2, rec.outcomes[s])
        np.testing.assert_allclose(rec.bloch[s], bloch, atol=1e-9)
        assert rec.llr[s] == pytest.approx(np.log(p0) - np.log(p1), abs=1e-8)
        # The posterior mean of 1 - 2Q is <Z_R>.
        assert np.tanh(rec.llr[s] / 2) == pytest.approx(bloch[2], abs=1e-9)


def test_born_calibration() -> None:
    """``E[(1 - 2Q) | m] = z(m)``: the hidden bit follows the posterior."""
    rng = np.random.default_rng(2)
    circuit = draw_circuit(4, 0.25, 8, rng)
    rec = sample_reference_records(circuit, 2, 6000, rng)
    sign = 1.0 - 2.0 * rec.q
    z = rec.bloch[:, 2]
    assert abs(sign.mean()) < 0.04
    # E[(1 - 2Q) z] = E[z^2] for a calibrated posterior.
    diff = sign * z - z**2
    assert abs(diff.mean()) < 4 * diff.std() / np.sqrt(len(diff))


def test_no_measurement_keeps_r_mixed() -> None:
    rng = np.random.default_rng(3)
    circuit = draw_circuit(6, 0.0, 6, rng)
    rec = sample_reference_records(circuit, 2, 20, rng)
    np.testing.assert_allclose(rec.bloch, 0.0, atol=1e-12)
    np.testing.assert_allclose(reference_entropy_bits(rec.bloch), 1.0, atol=1e-12)


def test_full_measurement_purifies_r() -> None:
    rng = np.random.default_rng(4)
    circuit = draw_circuit(4, 1.0, 4, rng)
    rec = sample_reference_records(circuit, 1, 20, rng)
    np.testing.assert_allclose(np.linalg.norm(rec.bloch, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(reference_entropy_bits(rec.bloch), 0.0, atol=1e-6)


def test_reproducible_with_seed() -> None:
    circuit = draw_circuit(4, 0.2, 6, np.random.default_rng(5))
    a = sample_reference_records(circuit, 2, 30, np.random.default_rng(7), batch=7)
    b = sample_reference_records(circuit, 2, 30, np.random.default_rng(7), batch=7)
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_array_equal(a.llr, b.llr)


def test_rejects_bad_arguments() -> None:
    circuit = draw_circuit(4, 0.2, 4, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_reference_records(circuit, 4, 2, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_reference_records(circuit, 0, 2, np.random.default_rng(0), site=4)


def test_k_shot_accuracy_limits() -> None:
    rng = np.random.default_rng(0)
    q = rng.integers(0, 2, 400)
    # No information: exactly 1/2 (every sum is zero).
    np.testing.assert_allclose(k_shot_accuracy(q, np.zeros(400), [1, 4], rng), 0.5)
    # Perfect information.
    llr = np.where(q == 0, 50.0, -50.0)
    np.testing.assert_allclose(k_shot_accuracy(q, llr, [1, 8], rng), 1.0)
    with pytest.raises(ValueError):
        k_shot_accuracy(q, llr, [1000], rng)


def test_k_shot_accuracy_symmetric_channel() -> None:
    """Records with ``|z| = c``: majority vote of a binary symmetric channel."""
    rng = np.random.default_rng(1)
    c = 0.4
    n = 4000
    q = rng.integers(0, 2, n)
    right = rng.random(n) < (1 + c) / 2
    sign = np.where(right, 1.0, -1.0) * (1.0 - 2.0 * q)
    llr = sign * np.log((1 + c) / (1 - c))
    acc = k_shot_accuracy(q, llr, [1, 3], rng, resamples=20000)
    e = (1 + c) / 2
    assert acc[0] == pytest.approx(e, abs=0.01)
    assert acc[1] == pytest.approx(e**3 + 3 * e**2 * (1 - e), abs=0.01)
