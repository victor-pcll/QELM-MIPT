"""Tests of the eigenvector tools of J (j_eigen)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import draw_circuit, sample_effects
from QELM.evaluation.fisher_anatomy import draw_clifford_circuit, pauli_coordinates
from QELM.evaluation.j_eigen import (
    commutator_fraction,
    commutator_matrix,
    draw_symmetric_haar,
    eigen_anatomy,
    operator_from_coordinates,
    symmetric_effects,
    symmetric_haar_gate,
    top_eigenvectors,
)
from QELM.evaluation.j_structure import charged_mass, cluster_charges

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0]).astype(complex)
_I = np.eye(2)


def test_operator_round_trip() -> None:
    rng = np.random.default_rng(0)
    n = 3
    v = rng.normal(size=4**n)
    op = operator_from_coordinates(v, n)
    assert np.allclose(op, op.conj().T)
    assert np.allclose(pauli_coordinates(op[None])[0] / 2**n, v)
    single = np.zeros(4**n - 1)
    single[2] = 1.0  # I I Z
    assert np.allclose(operator_from_coordinates(single, n), np.kron(np.eye(4), _Z))


def test_commutator_fraction_values() -> None:
    assert commutator_fraction(_X, _Z) == pytest.approx(1.0)
    assert commutator_fraction(_X, _X) == pytest.approx(0.0)
    assert commutator_fraction(np.kron(_X, _X), np.kron(_Z, _Z)) == pytest.approx(0.0)


def test_eigen_anatomy_of_strings() -> None:
    n = 3
    u = np.zeros((2, 4**n - 1))
    u[0, 2] = 1.0  # I I Z: weight 1, Z-only, local on 1 site
    u[1, 4**n - 2] = 1.0  # Z Z Z
    a = eigen_anatomy(u, n, lengths=(1, 3))
    assert a.mean_weight.tolist() == pytest.approx([1.0, 3.0])
    assert a.ipr_strings.tolist() == pytest.approx([1.0, 1.0])
    assert a.local[0].tolist() == pytest.approx([1.0, 1.0])
    assert a.local[1].tolist() == pytest.approx([0.0, 1.0])
    assert a.xz[:, 0].tolist() == pytest.approx([1.0, 1.0])
    assert a.sites[0].tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_top_eigenvectors_match_dense() -> None:
    rng = np.random.default_rng(1)
    c = rng.normal(size=(40, 15))
    mu, u = top_eigenvectors(c, 5)
    w, v = np.linalg.eigh(c.T @ c / 40)
    assert mu == pytest.approx(w[::-1][:5])
    for k in range(5):
        assert abs(u[k] @ v[:, -1 - k]) == pytest.approx(1.0, abs=1e-8)


def test_clifford_reads_commuting_observables() -> None:
    rng = np.random.default_rng(2)
    n = 4
    circuit = draw_clifford_circuit(n, 0.3, 4 * n, rng)
    c = pauli_coordinates(sample_effects(circuit, 256, rng))[:, 1:]
    _, u = top_eigenvectors(c, 6)
    assert np.max(commutator_matrix(u, n)) < 1e-10


def test_haar_reads_non_commuting_observables() -> None:
    rng = np.random.default_rng(3)
    n = 4
    circuit = draw_circuit(n, 0.17, 4 * n, rng)
    c = pauli_coordinates(sample_effects(circuit, 512, rng))[:, 1:]
    _, u = top_eigenvectors(c, 8)
    assert np.max(commutator_matrix(u, n)) > 1e-3


def test_symmetric_haar_gate_commutes_with_charges() -> None:
    rng = np.random.default_rng(4)
    g = symmetric_haar_gate(rng)
    assert np.allclose(g @ g.conj().T, np.eye(8))
    for q in (np.kron(np.kron(_X, _I), _X), np.kron(np.kron(_I, _X), _I)):
        assert np.allclose(g @ q, q @ g)


def test_symmetric_haar_effects_are_neutral() -> None:
    rng = np.random.default_rng(5)
    n = 5
    circuit = draw_symmetric_haar(n, 2 * n, 0.4, 0.2, rng)
    e = symmetric_effects(circuit, 64, rng)
    assert np.allclose(np.einsum("sii->s", e).real, 1.0)
    assert np.allclose(e, np.conj(np.transpose(e, (0, 2, 1))))
    c = pauli_coordinates(e)[:, 1:]
    j = c.T @ c / c.shape[0]
    ch = cluster_charges(n)
    assert charged_mass(j, n, ch["even"]) + charged_mass(j, n, ch["odd"]) < 1e-20
