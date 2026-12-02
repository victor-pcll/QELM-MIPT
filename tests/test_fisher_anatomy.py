"""Tests of the anatomy of the Fisher frame J (issue #413)."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import (
    HaarCircuit,
    draw_circuit,
    frame_moments,
    gram,
    gram_spectrum,
    sample_effects,
)
from QELM.evaluation.fisher_anatomy import (
    Labels,
    draw_clifford_circuit,
    frame_statistics,
    numerical_rank,
    pair_supports,
    pauli_coordinates,
    pauli_weights,
    span_dimension,
    summary_scalars,
    unshadowed_measurements,
)
from QELM.evaluation.haar_mipt import apply_pair
from QELM.models.circuits.stabilizer import periodic_bonds

_P = [
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.diag([1.0, -1.0]).astype(complex),
]


def _all_effects(circuit: HaarCircuit) -> tuple[np.ndarray, np.ndarray]:
    """Every normalised effect of a small circuit and its Born probability."""
    n = circuit.n
    dim = 2**n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    effects, probs = [], []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        out = dict(zip(slots, bits, strict=True))
        k = np.eye(dim, dtype=complex)
        for t in range(circuit.depth):
            for (a, b), g in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
                k = apply_pair(k.T, n, a, b, g).T
            for site in np.flatnonzero(circuit.mask[t]):
                bit = (np.arange(dim) >> (n - 1 - site)) & 1
                k = np.diag((bit == out[(t, int(site))]).astype(float)) @ k
        e = k.conj().T @ k
        tr = np.trace(e).real
        if tr > 1e-14:
            effects.append(e / tr)
            probs.append(tr / dim)
    return np.array(effects), np.array(probs)


def test_pauli_coordinates_match_traces() -> None:
    rng = np.random.default_rng(0)
    e = sample_effects(draw_circuit(4, 0.3, 8, rng), 3, rng)
    c = pauli_coordinates(e)
    assert c.shape == (3, 256)
    np.testing.assert_allclose(c[:, 0], 1.0, atol=1e-12)
    for idx in rng.integers(256, size=12):
        digits = [(int(idx) >> (2 * (3 - q))) & 3 for q in range(4)]
        op = reduce(np.kron, [_P[d] for d in digits])
        ref = np.einsum("sij,ji->s", e, op).real
        np.testing.assert_allclose(c[:, idx], ref, atol=1e-12)
    # Parseval: sum_a c_a^2 = 2^N Tr e^2, and the diagonal of the Gram is W.
    w = np.sum(c[:, 1:] ** 2, axis=1)
    np.testing.assert_allclose(w, np.diag(gram(e)), atol=1e-10)


def test_labels() -> None:
    w = pauli_weights(2)
    assert w.tolist() == [0, 1, 1, 1, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2]
    pairs = pair_supports(4)
    # IIXI touches pair 1 only; XIII pair 0; XIIX both.
    assert pairs[4 * 1] == 0b10
    assert pairs[64 * 1] == 0b01
    assert pairs[64 + 1] == 0b11
    lab = Labels.of(4)
    assert lab.weight.size == 255 and lab.weight.min() == 1


def test_dense_and_gram_routes_agree() -> None:
    rng = np.random.default_rng(1)
    circuit = draw_circuit(4, 0.25, 12, rng)
    e = sample_effects(circuit, 300, rng)
    c = pauli_coordinates(e)[:, 1:]
    lab = Labels.of(4)
    a = frame_statistics(c, lab, dense=True)
    b = frame_statistics(c, lab, dense=False)
    for key in ("tr_j", "tr_j2", "tr_j2_plugin", "diag_mass"):
        assert a[key] == pytest.approx(b[key], rel=1e-10)
    np.testing.assert_allclose(a["block_frob"], b["block_frob"], atol=1e-10)
    np.testing.assert_allclose(a["mu"][:255], b["mu"][:255], atol=1e-10)
    np.testing.assert_allclose(a["mu_half"][:150], b["mu_half"][:150], atol=1e-10)
    k = numerical_rank(a["mu"])
    np.testing.assert_allclose(
        a["eig_weight_content"][: min(k, 64)],
        b["eig_weight_content"][: min(k, 64)],
        atol=1e-7,
    )
    # Same moments as the #407 estimator.
    tr, tr2 = frame_moments(gram(e))
    assert a["tr_j"] == pytest.approx(tr)
    assert a["tr_j2"] == pytest.approx(tr2)
    np.testing.assert_allclose(a["mu"][:255], gram_spectrum(gram(e))[:255], atol=1e-10)
    # Blocks add up: traces to Tr J, Frobenius to Tr J^2, content rows to 1.
    assert a["block_trace"].sum() == pytest.approx(a["tr_j"])
    assert a["pair_trace"].sum() == pytest.approx(a["tr_j"])
    np.testing.assert_allclose(a["eig_weight_content"][:k].sum(axis=1), 1.0)


def test_exact_frame_against_enumeration() -> None:
    """``J`` from every record: rank D - 1, moments, eigenvalues."""
    rng = np.random.default_rng(5)
    circuit = draw_circuit(4, 0.0, 6, rng)
    mask = np.zeros((6, 4), dtype=bool)
    mask[2, [0, 2]] = True
    mask[4, [1, 3]] = True
    mask[5, 0] = True
    circuit = HaarCircuit(n=4, gates=circuit.gates, mask=mask)
    e, prob = _all_effects(circuit)
    c = pauli_coordinates(e)[:, 1:]
    j = (c * prob[:, None]).T @ c
    mu = np.linalg.eigvalsh(j)[::-1]
    assert numerical_rank(mu) == span_dimension(circuit) - 1
    assert np.trace(j) == pytest.approx(float(prob @ np.sum(c**2, axis=1)))
    # Many Born records: the unbiased Tr J^2 converges to the exact one.
    rec = sample_effects(circuit, 4000, np.random.default_rng(6))
    st = frame_statistics(pauli_coordinates(rec)[:, 1:], Labels.of(4), dense=True)
    assert st["tr_j"] == pytest.approx(np.trace(j), rel=0.05)
    assert st["tr_j2"] == pytest.approx(np.sum(j**2), rel=0.05)
    assert st["diag_mass"] == pytest.approx(np.sum(np.diag(j) ** 2), rel=0.1)


def test_span_dimension_limits() -> None:
    rng = np.random.default_rng(7)
    assert span_dimension(draw_circuit(4, 0.0, 8, rng)) == 1  # nothing measured
    # Every site measured after the last half-layer only: D = 2^N.
    c = draw_circuit(4, 0.0, 4, rng)
    mask = np.zeros((4, 4), dtype=bool)
    mask[-1] = True
    assert span_dimension(HaarCircuit(4, c.gates, mask)) == 16


def test_rank_from_records_reaches_span() -> None:
    rng = np.random.default_rng(8)
    circuit = draw_circuit(4, 0.2, 16, rng)
    st = frame_statistics(
        pauli_coordinates(sample_effects(circuit, 2000, rng))[:, 1:],
        Labels.of(4),
        dense=True,
    )
    assert numerical_rank(st["mu"]) == span_dimension(circuit) - 1


def test_clifford_frame_is_a_projector() -> None:
    """Clifford: c_a = ±1 on a fixed group, so J has eigenvalues 0 and 1."""
    rng = np.random.default_rng(9)
    circuit = draw_clifford_circuit(4, 0.2, 16, rng)
    c = pauli_coordinates(sample_effects(circuit, 200, rng))[:, 1:]
    support = np.abs(c) > 1e-8
    assert np.all(support == support[0])
    np.testing.assert_allclose(np.abs(c[support]), 1.0, atol=1e-8)
    assert int(support[0].sum()) == span_dimension(circuit) - 1
    # Exact frame by enumeration: a projector.
    e, prob = _all_effects(
        HaarCircuit(4, circuit.gates[:6], circuit.mask[:6] | _first_mask())
    )
    cc = pauli_coordinates(e)[:, 1:]
    j = (cc * prob[:, None]).T @ cc
    np.testing.assert_allclose(j @ j, j, atol=1e-10)


def _first_mask() -> np.ndarray:
    m = np.zeros((6, 4), dtype=bool)
    m[3, [0, 1]] = True
    m[5, 2] = True
    return m


def test_circuit_average_is_diagonal() -> None:
    """``E_U1[J]`` over the first half-layer is diagonal in the Pauli basis."""
    rng = np.random.default_rng(10)
    base = draw_circuit(4, 0.0, 4, rng)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, [0, 3]] = True
    mask[3, [1, 2]] = True
    reps = 200
    samples = np.empty((reps, 255, 255))
    for r in range(reps):
        first = draw_circuit(4, 0.0, 1, rng).gates[0]
        circuit = HaarCircuit(4, (first,) + base.gates[1:], mask)
        e, prob = _all_effects(circuit)
        c = pauli_coordinates(e)[:, 1:]
        samples[r] = (c * prob[:, None]).T @ c
    acc = samples.mean(axis=0)
    se2 = samples.var(axis=0, ddof=1) / reps
    off = ~np.eye(255, dtype=bool)
    # The off-diagonal means are pure noise: chi^2 per entry close to 1.
    chi2 = np.sum(acc[off] ** 2) / np.sum(se2[off])
    assert 0.7 < chi2 < 1.3
    # The diagonal is far above its noise.
    assert np.all(np.diag(acc) > 5 * np.sqrt(np.diag(se2)))
    lab = Labels.of(4)
    for mask_val in (1, 2, 3):
        d = np.diag(acc)[lab.pairs == mask_val]
        assert d.std() < 0.2 * d.mean()


def test_summary_scalars() -> None:
    rng = np.random.default_rng(11)
    circuit = draw_circuit(4, 0.2, 16, rng)
    st = frame_statistics(
        pauli_coordinates(sample_effects(circuit, 500, rng))[:, 1:],
        Labels.of(4),
        dense=True,
    )
    sc = summary_scalars(st, 4)
    assert sc["mu_bar"] == pytest.approx(st["tr_j2"] / st["tr_j"])
    assert sc["pr"] * sc["mu_bar"] == pytest.approx(st["tr_j"])
    assert 0 < sc["diag_fraction"] <= 1.0 + 1e-9
    assert sc["pr"] <= sc["rank_s"] + 1e-9
    assert sc["two_minus_delta"] == pytest.approx(
        np.mean((1 + st["weight_rec"]) / 16), rel=1e-12
    )


def test_seed_reproducibility() -> None:
    def run() -> np.ndarray:
        rng = np.random.default_rng(12)
        c = draw_clifford_circuit(4, 0.3, 8, rng)
        return pauli_coordinates(sample_effects(c, 5, rng))

    np.testing.assert_array_equal(run(), run())


def test_exactly_learned_core() -> None:
    """``J <= 1``; unshadowed measurements give 2^k - 1 eigenvalues at 1."""
    rng = np.random.default_rng(13)
    base = draw_circuit(4, 0.0, 5, rng)
    mask = np.zeros((5, 4), dtype=bool)
    mask[0, [0, 2]] = True  # two unshadowed measurements
    mask[3, 1] = True  # its past cone contains the first ones
    circuit = HaarCircuit(4, base.gates, mask)
    assert unshadowed_measurements(mask) == 2
    e, prob = _all_effects(circuit)
    c = pauli_coordinates(e)[:, 1:]
    mu = np.linalg.eigvalsh((c * prob[:, None]).T @ c)[::-1]
    assert mu[0] <= 1 + 1e-10
    assert int(np.sum(mu > 1 - 1e-9)) == 3
