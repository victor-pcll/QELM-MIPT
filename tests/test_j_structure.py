"""Tests of the structure of J beyond its trace (read / hidden / destroyed)."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest

from QELM.evaluation.clifford_ridge import draw_circuit, effect_groups, with_mask
from QELM.evaluation.fisher_anatomy import pauli_coordinates
from QELM.evaluation.j_structure import (
    brickwork_groups,
    budget,
    charge_status,
    charged_mass,
    charged_strings,
    cluster_charges,
    commuting_pr_bound,
    contiguous_distance,
    gf2_nullspace,
    hidden_charge_rank,
    hidden_strings,
    in_span,
    mean_budget,
    read_length,
    spectral_shape,
    symmetric_groups,
    symplectic,
    x_string,
)
from QELM.evaluation.symmetric_cluster import draw
from QELM.models.circuits.stabilizer import gf2_rank

_I = np.eye(2)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0]).astype(complex)


def _bits(n: int, ops: dict[int, str]) -> np.ndarray:
    out = np.zeros(2 * n, dtype=bool)
    for q, o in ops.items():
        if o in "XY":
            out[q] = True
        if o in "YZ":
            out[n + q] = True
    return out


def test_gf2_nullspace_is_kernel() -> None:
    rng = np.random.default_rng(0)
    m = rng.random((5, 9)) < 0.5
    k = gf2_nullspace(m)
    assert k.shape[0] == 9 - gf2_rank(m)
    assert not ((m.astype(int) @ k.T.astype(int)) % 2).any()


def test_budget_of_a_single_read_string() -> None:
    # G = <Z_0> on two sites: Z_0 read, X_0 destroyed, site 1 hidden.
    g = _bits(2, {0: "Z"})[None]
    assert budget(g, 2, [0]) == budget(g, 2, [0]).__class__(1, 0, 1)
    b1 = budget(g, 2, [1])
    assert (b1.read, b1.hidden, b1.destroyed) == (0, 2, 0)
    full = budget(g, 2, [0, 1])
    assert (full.read, full.hidden, full.destroyed) == (1, 2, 1)


def test_distances_of_a_repetition_group() -> None:
    g = np.stack([_bits(3, {0: "Z", 1: "Z"}), _bits(3, {1: "Z", 2: "Z"})])
    assert contiguous_distance(g, 3, periodic=False) == 1  # Z_0 is logical
    assert read_length(g, 3, periodic=False) == 2  # Z_0 Z_1
    full = np.stack([_bits(2, {0: "Z"}), _bits(2, {1: "Z"})])
    assert contiguous_distance(full, 2, periodic=False) == 3


@pytest.mark.parametrize("p", [0.06, 0.15, 0.3])
def test_brickwork_budgets_add_up(p: float) -> None:
    rng = np.random.default_rng(1)
    n, t = 12, 24
    circuit = with_mask(draw_circuit(n, t, rng), rng.random((t, n)), p)
    g = brickwork_groups(circuit)
    r = g.inputs.shape[0]
    assert g.outputs.shape[0] == r
    assert r == effect_groups(circuit).mid.shape[0]
    whole = budget(g.inputs, n, range(n))
    assert (whole.read, whole.hidden, whole.destroyed) == (r, 2 * (n - r), r)
    for a in ([0, 1, 2], [3, 7, 8, 11], [5]):
        comp = np.setdiff1d(np.arange(n), a)
        ba, bc = budget(g.inputs, n, a), budget(g.inputs, n, comp)
        assert ba.total == 2 * len(a)
        assert ba.hidden + bc.hidden == 2 * (n - r)
        h = hidden_strings(g.inputs, n, a)
        assert h.shape[0] == ba.hidden
        if h.shape[0] and r:
            for v in h:
                assert not symplectic(g.inputs, v, n).any()
                assert not in_span(g.inputs, v)
    frac = mean_budget(g.inputs, n, 3, True)
    assert frac.sum() == pytest.approx(1.0)


def test_cluster_charges_selection_and_phases() -> None:
    rng = np.random.default_rng(2)
    n = 16
    # Trivial corner (only X measurements): every charge is read, nothing hidden.
    triv = symmetric_groups(draw(n, 8 * n, 0.0, 1.0, rng), [8 * n])[0]
    assert charge_status(triv.inputs, n) == {"even": 1, "odd": 1, "both": 1}
    assert triv.inputs.shape[0] == n
    # Cluster corner (only K measurements): two edge qubits hidden, charges hidden,
    # each edge carries both charges (projective representation).
    spt = symmetric_groups(draw(n, 8 * n, 0.0, 0.0, rng), [8 * n])[0]
    assert n - spt.inputs.shape[0] == 2
    assert charge_status(spt.inputs, n) == {"even": 0, "odd": 0, "both": 0}
    left, right = np.arange(4), np.arange(n - 4, n)
    assert budget(spt.inputs, n, left).hidden == 2
    assert budget(spt.inputs, n, right).hidden == 2
    assert hidden_charge_rank(spt.inputs, n, left) == 2
    assert budget(spt.inputs, n, np.arange(4, n - 4)).hidden == 0


def _random_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _kron(ops: list[np.ndarray]) -> np.ndarray:
    return reduce(np.kron, ops)


def _symmetric_unitary(
    charges: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Haar unitary inside each joint eigenspace of commuting charges."""
    dim = charges[0].shape[0]
    u = np.zeros((dim, dim), dtype=complex)
    for signs in itertools.product((1, -1), repeat=len(charges)):
        proj = reduce(
            np.matmul, [(np.eye(dim) + s * c) / 2 for s, c in zip(signs, charges)]
        )
        w, v = np.linalg.eigh(proj)
        basis = v[:, w > 0.5]
        u += basis @ _random_unitary(basis.shape[1], rng) @ basis.conj().T
    return u


def _frame(kraus: list[np.ndarray]) -> np.ndarray:
    effects = np.stack([k.conj().T @ k for k in kraus])
    tr = np.einsum("sii->s", effects).real
    keep = tr > 1e-12
    e = effects[keep] / tr[keep, None, None]
    prob = tr[keep] / effects.shape[1]
    c = pauli_coordinates(e)[:, 1:]
    return (c * prob[:, None]).T @ c


@pytest.mark.parametrize("symmetric", [True, False])
def test_selection_rule_beyond_clifford(symmetric: bool) -> None:
    """J vanishes on charged strings for any symmetric circuit (non-Clifford)."""
    rng = np.random.default_rng(3)
    n = 4
    p_even = _kron([_X, _I, _X, _I])
    p_odd = _kron([_I, _X, _I, _X])
    proj_x = [
        [
            (_kron([_I] * q + [(np.eye(2) + s * _X) / 2] + [_I] * (n - q - 1)))
            for s in (1, -1)
        ]
        for q in range(n)
    ]
    k_op = _kron([_Z, _X, _Z, _I])  # K_1, neutral
    proj_k = [(np.eye(16) + s * k_op) / 2 for s in (1, -1)]
    kraus = [np.eye(16, dtype=complex)]
    for layer in range(3):
        u = (
            _symmetric_unitary([p_even, p_odd], rng)
            if symmetric
            else _random_unitary(16, rng)
        )
        kraus = [u @ k for k in kraus]
        meas = proj_x[layer % n] if layer != 1 else proj_k
        kraus = [m @ k for k in kraus for m in meas]
    j = _frame(kraus)
    assert np.allclose(j, j.T, atol=1e-10)
    assert np.linalg.eigvalsh(j).max() <= 1 + 1e-9
    charges = cluster_charges(n)
    mass = charged_mass(j, n, charges["even"]) + charged_mass(j, n, charges["odd"])
    if symmetric:
        assert mass < 1e-20
    else:
        assert mass > 1e-3


def test_charged_strings_count() -> None:
    n = 3
    q = x_string(n, [0, 2])
    mask = charged_strings(n, q)
    assert mask.shape == (4**n - 1,)
    assert mask.sum() == 4**n // 2  # half of all strings anticommute


def test_spectral_shape_of_a_projector() -> None:
    mu = np.array([1.0] * 7 + [0.0] * 8)
    s = spectral_shape(mu)
    assert s["tr"] == s["pr"] == pytest.approx(7)
    assert s["h1"] == pytest.approx(7)
    assert s["core"] == 7
    assert commuting_pr_bound(3) == 7
