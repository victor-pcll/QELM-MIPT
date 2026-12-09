"""Tests of the pre-scrambled product encoding (#453)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.prescrambled_encoding import (
    brickwork_gates,
    choi_group,
    conjugate_effect,
    dense_unitary,
    design_tail,
    draw_clifford_history,
    group_weight_histogram,
    haar_prescrambled_sample,
    pauli_weights,
    reference_subgroup,
    right_multiply,
    subset_tail,
    tail_from_histogram,
)
from QELM.evaluation.product_encoding import (
    haar_product_sample,
    pauli_strings,
    weight_span_spectrum,
)
from QELM.models.circuits.clifford import clifford_group_2q
from QELM.models.circuits.stabilizer import periodic_bonds


def _random_state(n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(2**n, 3)) + 1j * rng.normal(size=(2**n, 3))
    rho = a @ a.conj().T
    return rho / np.trace(rho).real


def test_conjugate_effect_matches_dense() -> None:
    rng = np.random.default_rng(1)
    n = 4
    for kind in ("haar", "clifford"):
        gates = brickwork_gates(n, 5, rng, kind)
        v = dense_unitary(n, gates)
        np.testing.assert_allclose(v.conj().T @ v, np.eye(2**n), atol=1e-12)
        e = _random_state(n, rng)
        np.testing.assert_allclose(
            conjugate_effect(e, n, gates), v.conj().T @ e @ v, atol=1e-12
        )


def test_dense_unitary_time_order() -> None:
    """The first gate acts first on a state."""
    rng = np.random.default_rng(2)
    n = 4
    gates = brickwork_gates(n, 3, rng, "haar")
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    out = psi.copy()
    for a, b, g in gates:
        out = apply_pair(out, n, a, b, g)
    np.testing.assert_allclose(dense_unitary(n, gates) @ psi, out, atol=1e-12)


def test_depth_zero_reproduces_product_encoding() -> None:
    n, p = 4, 0.2
    a = haar_prescrambled_sample(n, p, 4 * n, [], np.random.default_rng(7))
    b = haar_product_sample(n, p, (4 * n,), np.random.default_rng(7))[0]
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_prescrambling_keeps_purity() -> None:
    rng = np.random.default_rng(3)
    n, p = 4, 0.3
    v = brickwork_gates(n, 2 * n, rng, "haar")
    a = haar_prescrambled_sample(n, p, 4 * n, v, np.random.default_rng(9))
    b = haar_prescrambled_sample(n, p, 4 * n, [], np.random.default_rng(9))
    np.testing.assert_allclose(a[: n + 1].sum(), b[: n + 1].sum(), rtol=1e-10)


def test_global_haar_average_is_isotropic() -> None:
    """2-design limit: E_V[c_a^2] = W / (4^N - 1) for every string."""
    rng = np.random.default_rng(4)
    n = 3
    rho = _random_state(n, rng)
    w = 2**n * np.trace(rho @ rho).real - 1
    acc = np.zeros(n + 1)
    draws = 3000
    for _ in range(draws):
        z = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
        q, r = np.linalg.qr(z)
        q = q * (np.diag(r) / np.abs(np.diag(r)))
        ws, _ = weight_span_spectrum(q.conj().T @ rho @ q, n)
        acc += ws.sum(axis=1)
    acc /= draws
    counts = np.array([1, 9, 27, 27])
    expected = counts * w / (4**n - 1)
    np.testing.assert_allclose(acc[1:], expected[1:], rtol=0.06)


def test_design_tail_values() -> None:
    assert design_tail(1, 1 / 3) == pytest.approx(1 / 3)
    n, u = 5, 1 / 9
    k = np.arange(n + 1)
    counts = np.array([1, 15, 90, 270, 405, 243])
    brute = np.sum(counts[1:] * u ** k[1:]) / (4**n - 1)
    assert design_tail(n, u) == pytest.approx(brute)


def test_reference_subgroup_bell_pairs() -> None:
    """No circuit: the Choi state of N Bell pairs has no reference-only element."""
    n = 4
    gates, measured = draw_clifford_history(n, 0.0, 3, 2, np.random.default_rng(0))
    gens, record = choi_group(gates, measured, seed=0)
    assert gens.shape == (0, 2 * n)
    assert record.size == 0


def test_measure_everything_purifies() -> None:
    n = 4
    gates, measured = draw_clifford_history(n, 1.0, 2, 4, np.random.default_rng(1))
    gens, _ = choi_group(gates, measured, seed=1)
    assert gens.shape == (n, 2 * n)  # pure record: r = N


def _dense_record_state(
    gates: np.ndarray, measured: np.ndarray, record: np.ndarray
) -> np.ndarray:
    """``rho_m`` from the dense Kraus operator of the same history."""
    n = measured.shape[1]
    group = clifford_group_2q()
    k = np.eye(2**n, dtype=complex)  # columns: input basis
    pos = 0
    for t in range(measured.shape[0]):
        for g, (a, b) in zip(gates[t], periodic_bonds(n, t), strict=True):
            k = apply_pair(k.T, n, a, b, group[int(g)]).T
        for s in np.flatnonzero(measured[t]):
            bit = (np.arange(2**n) >> (n - 1 - s)) & 1
            k[bit != int(record[pos])] = 0.0
            pos += 1
    e = k.conj().T @ k
    return e / np.trace(e).real


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_choi_group_matches_dense_effect(seed: int) -> None:
    n = 4
    rng = np.random.default_rng(seed)
    gates, measured = draw_clifford_history(n, 0.25, 4 * n, n, rng)
    gens, record = choi_group(gates, measured, seed=seed)
    rho = _dense_record_state(gates, measured, record)
    r = gens.shape[0]
    assert 2**n * np.trace(rho @ rho).real == pytest.approx(2.0**r)
    ws, _ = weight_span_spectrum(rho, n)
    dense_k = ws.sum(axis=1)
    hist, exact = group_weight_histogram(gens, n, rng)
    assert exact
    np.testing.assert_allclose(dense_k[1:], hist[1:] * (2**r - 1), atol=1e-9)
    # every element of S is a string with c_a^2 = 1 in rho (up to transpose)
    paulis = pauli_strings(n)
    letters = np.array(np.unravel_index(np.arange(4**n), (4,) * n)).T
    c2 = np.abs(np.einsum("ij,aji->a", rho, paulis)) ** 2
    for g in gens:
        x, z = g[:n], g[n:]
        code = np.where(x & z, 2, np.where(x, 1, np.where(z, 3, 0)))
        idx = int(np.flatnonzero((letters == code).all(axis=1))[0])
        assert c2[idx] == pytest.approx(1.0)


def test_histogram_sampling_is_unbiased() -> None:
    rng = np.random.default_rng(5)
    n = 8
    gates, measured = draw_clifford_history(n, 0.15, 4 * n, 2 * n, rng)
    gens, _ = choi_group(gates, measured, seed=5)
    if gens.shape[0] == 0:
        pytest.skip("empty group")
    exact, ok = group_weight_histogram(gens, n, rng)
    sampled, ok2 = group_weight_histogram(gens, n, rng, samples=40000, exact_rank=0)
    assert ok and not ok2
    np.testing.assert_allclose(sampled, exact, atol=0.012)
    assert tail_from_histogram(exact, 1 / 3) == pytest.approx(
        tail_from_histogram(sampled, 1 / 3), rel=0.05
    )


def test_reference_subgroup_elimination() -> None:
    """A generator with a system bit is removed, a reference-only one kept."""
    n = 1
    x = np.array([[1, 1], [0, 0]], dtype=bool)  # X0 X1
    z = np.array([[0, 0], [1, 1]], dtype=bool)  # Z0 Z1
    assert reference_subgroup(x, z, n).shape == (0, 2)
    x2 = np.array([[1, 0], [0, 1]], dtype=bool)  # X0, X1
    z2 = np.zeros((2, 2), dtype=bool)
    out = reference_subgroup(x2, z2, n)
    assert out.shape == (1, 2) and out[0].tolist() == [True, False]


def test_pauli_weights() -> None:
    rows = np.array([[1, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0]], dtype=bool)
    assert pauli_weights(rows, 3).tolist() == [2, 0]  # Y0 Z1


def test_fixed_v_indices_are_used() -> None:
    n = 4
    v = np.arange(2 * n * n // 2).reshape(2 * n, n // 2)
    gates, measured = draw_clifford_history(
        n, 0.5, 3, 2 * n, np.random.default_rng(0), v_indices=v
    )
    np.testing.assert_array_equal(gates[: 2 * n], v)
    assert not measured[: 2 * n].any()


def test_right_multiply_matches_dense() -> None:
    rng = np.random.default_rng(6)
    n = 4
    gates = brickwork_gates(n, 6, rng, "haar")
    m = rng.normal(size=(5, 2**n)) + 1j * rng.normal(size=(5, 2**n))
    np.testing.assert_allclose(
        right_multiply(m, n, gates), m @ dense_unitary(n, gates), atol=1e-12
    )


@pytest.mark.parametrize("p,depth", [(0.1, 16), (0.3, 16), (0.15, 0)])
def test_subset_tail_matches_enumeration(p: float, depth: int) -> None:
    """Importance-sampled t_u against the exact enumeration of S (N = 8)."""
    rng = np.random.default_rng(11)
    n = 8
    gates, measured = draw_clifford_history(n, p, 4 * n, depth, rng)
    gens, _ = choi_group(gates, measured, seed=11)
    if gens.shape[0] == 0:
        pytest.skip("empty group")
    hist, exact = group_weight_histogram(gens, n, rng)
    assert exact
    for u in (1 / 9, 1 / 3):
        est, err = subset_tail(gens, n, u, rng, samples=6000)
        ref = tail_from_histogram(hist, u)
        assert abs(est - ref) < 4 * err + 1e-3 * ref


def test_subset_tail_identity_small_group() -> None:
    """S = {I, Z0 Z1}: t_u = u^2, any proposal."""
    n = 3
    gens = np.zeros((1, 2 * n), dtype=bool)
    gens[0, n + 0] = gens[0, n + 1] = True
    est, err = subset_tail(gens, n, 1 / 3, np.random.default_rng(0), samples=20000)
    assert est == pytest.approx(1 / 9, abs=4 * err)
    assert subset_tail(gens[:0], n, 1 / 3, np.random.default_rng(0)) == (0.0, 0.0)
