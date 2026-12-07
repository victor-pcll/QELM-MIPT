"""Tests of the Z2 parity decoder (issue #433)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.z2_parity import (
    _apply_gate,
    bayes_statistics,
    binary_entropy,
    draw_circuit,
    half_chain_entropy,
    initial_state,
    parity_signs,
    periodic_bonds,
    ridge_accuracy,
    simulate,
    subsystem_entropy,
    tripartite_information,
)
from QELM.models.circuits.base import apply_two_qubit_gate


def test_parity_signs_small():
    # |00> +, |01> -, |10> -, |11> +
    assert parity_signs(2).tolist() == [1, -1, -1, 1]
    assert parity_signs(4).sum() == 0


def test_initial_state_is_balanced_and_normalized():
    rng = np.random.default_rng(0)
    psi = initial_state(6, rng)
    even = parity_signs(6) == 1
    assert np.isclose(np.linalg.norm(psi), 1.0)
    assert np.isclose(np.sum(np.abs(psi[even]) ** 2), 0.5)


def test_bonds_cover_ring():
    assert periodic_bonds(6, 0) == [(0, 1), (2, 3), (4, 5)]
    assert periodic_bonds(6, 1) == [(1, 2), (3, 4), (5, 0)]
    with pytest.raises(ValueError):
        draw_circuit(5, 2, np.random.default_rng(0))


def test_batched_gate_matches_reference():
    rng = np.random.default_rng(1)
    N = 5
    psi = rng.normal(size=(3, 2**N)) + 1j * rng.normal(size=(3, 2**N))
    gate = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    for i, j in [(0, 1), (3, 1), (4, 0)]:
        got = _apply_gate(psi.reshape((3,) + (2,) * N), gate, i, j).reshape(3, -1)
        for b in range(3):
            assert np.allclose(got[b], apply_two_qubit_gate(psi[b], gate, i, j))


def test_circuit_conserves_parity():
    rng = np.random.default_rng(2)
    N = 6
    signs = parity_signs(N)
    psi = initial_state(N, rng)
    weight_even = np.sum(np.abs(psi[signs == 1]) ** 2)
    state = psi.reshape((1,) + (2,) * N)
    for step in draw_circuit(N, 8, rng):
        for i, j, g in step:
            state = _apply_gate(state, g, i, j)
    flat = state.reshape(-1)
    assert np.isclose(np.linalg.norm(flat), 1.0)
    assert np.isclose(np.sum(np.abs(flat[signs == 1]) ** 2), weight_even)


def test_limits_p0_and_p1():
    rng = np.random.default_rng(3)
    N = 4
    c = draw_circuit(N, 2 * N, rng)
    psi = initial_state(N, rng)
    tr0 = simulate(c, psi, 0.0, 20, rng)
    assert np.allclose(tr0.q, 0.5)
    assert np.all(tr0.M == 0)
    tr1 = simulate(c, psi, 1.0, 20, rng)
    # Every site measured after the first step: the parity is known.
    assert np.allclose(np.minimum(tr1.q[:, 1:], 1 - tr1.q[:, 1:]), 0.0)
    # And it is the product of the outcomes of that step.
    prod = np.prod(tr1.M[:, 0, :], axis=1)
    assert np.all(np.where(tr1.q[:, -1] > 0.5, 1, -1) == prod)
    assert np.all(tr1.label == prod)
    assert bayes_statistics(tr1.q[:, -1])["acc"] == 1.0


def test_posterior_matches_exhaustive_bayes():
    """Born probabilities of every full record, one measured site per step."""
    rng = np.random.default_rng(4)
    N, T = 4, 3
    c = draw_circuit(N, T, rng)
    psi0 = initial_state(N, rng)
    signs = parity_signs(N)
    sectors = {s: np.where(signs == s, psi0, 0) for s in (1, -1)}
    site = 1
    total = 0.0
    for outcomes in itertools.product((0, 1), repeat=T):
        norms = {}
        for s, v in sectors.items():
            st = v.reshape((1,) + (2,) * N)
            for t, step in enumerate(c):
                for i, j, g in step:
                    st = _apply_gate(st, g, i, j)
                proj = np.zeros_like(st)
                idx = [slice(None)] * (N + 1)
                idx[site + 1] = outcomes[t]
                proj[tuple(idx)] = st[tuple(idx)]
                st = proj
            norms[s] = float(np.sum(np.abs(st) ** 2))
        total += norms[1] + norms[-1]
        # The decoder's posterior for this record, through the batched code.
        st = psi0.reshape((1,) + (2,) * N).copy()
        for t, step in enumerate(c):
            for i, j, g in step:
                st = _apply_gate(st, g, i, j)
            idx = [slice(None)] * (N + 1)
            idx[site + 1] = 1 - outcomes[t]
            st[tuple(idx)] = 0
            st = st / np.linalg.norm(st)
        flat = np.abs(st.reshape(-1)) ** 2
        q = flat[signs == 1].sum()
        assert np.isclose(q, norms[1] / (norms[1] + norms[-1]))
    assert np.isclose(total, 1.0)


def test_born_sampling_frequencies():
    """Outcome frequencies of a single measurement follow the Born rule."""
    rng = np.random.default_rng(5)
    N = 4
    c = draw_circuit(N, 1, rng)
    psi0 = initial_state(N, rng)
    st = psi0.reshape((1,) + (2,) * N)
    for i, j, g in c[0]:
        st = _apply_gate(st, g, i, j)
    p0 = float(np.sum(np.abs(st[0, 0]) ** 2))  # site 0 in |0>
    tr = simulate(c, psi0, 1.0, 4000, rng)
    freq = np.mean(tr.M[:, 0, 0] == 1)
    assert abs(freq - p0) < 4 * np.sqrt(p0 * (1 - p0) / 4000)


def test_reproducible_with_seed():
    def run():
        rng = np.random.default_rng(6)
        c = draw_circuit(6, 6, rng)
        return simulate(c, initial_state(6, rng), 0.3, 50, rng, batch=16)

    a, b = run(), run()
    assert np.array_equal(a.q, b.q) and np.array_equal(a.M, b.M)


def test_entropies():
    assert np.allclose(binary_entropy(np.array([0.0, 0.5, 1.0])), [0.0, 1.0, 0.0])
    s = bayes_statistics(np.array([0.5, 1.0]))
    assert np.isclose(s["S"], 0.5) and np.isclose(s["acc"], 0.75)
    bell = np.zeros(16)
    bell[0] = bell[15] = 1 / np.sqrt(2)  # GHZ on 4 qubits: 1 bit
    prod = np.zeros(16)
    prod[0] = 1.0
    assert np.allclose(half_chain_entropy(np.stack([bell, prod])), [1.0, 0.0])


def test_ridge_learns_linear_label_and_not_parity():
    rng = np.random.default_rng(7)
    M = rng.choice([-1, 1], size=(2000, 2, 3)).astype(np.int8)
    assert ridge_accuracy(M, M[:, 0, 0].astype(int)) > 0.99
    parity = np.prod(M.reshape(2000, -1)[:, :2], axis=1).astype(int)
    assert abs(ridge_accuracy(M, parity) - 0.5) < 0.06


def test_subsystem_entropy_and_i3():
    rng = np.random.default_rng(8)
    N = 4
    psi = rng.normal(size=2**N) + 1j * rng.normal(size=2**N)
    psi /= np.linalg.norm(psi)
    batch = psi[None, :]
    # Pure state: S(X) = S(complement), half chain agrees.
    assert np.allclose(
        subsystem_entropy(batch, [0, 2]), subsystem_entropy(batch, [1, 3])
    )
    assert np.allclose(subsystem_entropy(batch, [0, 1]), half_chain_entropy(batch))
    # GHZ on 4 qubits: every S = 1 bit, I3 = 1 + 1 + 1 - 1 - 1 - 1 + 1 = 1.
    ghz = np.zeros((1, 16))
    ghz[0, 0] = ghz[0, 15] = 1 / np.sqrt(2)
    assert np.allclose(tripartite_information(ghz), 1.0)
    # Product state: 0.
    prod = np.zeros((1, 16))
    prod[0, 5] = 1.0
    assert np.allclose(tripartite_information(prod), 0.0)
    # Two Bell pairs (0, 2) and (1, 3): S_A = S_B = S_C = 1, S_AB = 2,
    # S_BC = 2, S_AC = 0, S_ABC = 1, so I3 = 3 - 4 + 1 = 0.
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    st = np.einsum("ac,bd->abcd", bell.reshape(2, 2), bell.reshape(2, 2))
    assert np.allclose(tripartite_information(st.reshape(1, 16)), 0.0)
