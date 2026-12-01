"""Tests of the Pauli-weight spectrum W_k (#392)."""

from __future__ import annotations

from functools import reduce
from math import comb

import numpy as np
import pytest

from QELM.evaluation import no_readout as nr
from QELM.evaluation import weight_spectrum as ws

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
Y = 1j * X @ Z


def kron(*ops: np.ndarray) -> np.ndarray:
    return reduce(np.kron, ops)


def test_pauli_counts_sum_to_4n() -> None:
    for n in (1, 3, 6):
        d = ws.pauli_counts(n)
        assert d.sum() == 4**n
        assert d[1] == 3 * n


def test_product_state() -> None:
    n = 4
    zero = np.diag([1.0, 0.0])
    rho = kron(*([zero] * n))
    w = ws.weight_spectrum(rho, n)
    np.testing.assert_allclose(w, [comb(n, k) for k in range(n + 1)], atol=1e-12)
    np.testing.assert_allclose(ws.transfer(w, n), 3.0 ** -np.arange(n + 1))


def test_maximally_mixed() -> None:
    n = 3
    w = ws.weight_spectrum(np.eye(2**n) / 2**n, n)
    np.testing.assert_allclose(w, [1, 0, 0, 0], atol=1e-12)
    assert ws.delta_from_weights(w, n) == pytest.approx(n)
    assert np.isnan(ws.mean_weight(w))


def test_bell_pair_and_mixed_bloch() -> None:
    psi = np.array([1, 0, 0, 1]) / np.sqrt(2)
    w = ws.weight_spectrum(np.outer(psi, psi.conj()), 2)
    np.testing.assert_allclose(w, [1, 0, 3], atol=1e-12)
    # One qubit with Bloch vector r: W_1 = |r|^2.
    r = np.array([0.3, -0.2, 0.5])
    rho = (I2 + r[0] * X + r[1] * Y + r[2] * Z) / 2
    np.testing.assert_allclose(ws.weight_spectrum(rho, 1), [1, r @ r], atol=1e-12)


def test_pure_state_bound_on_t1() -> None:
    rng = np.random.default_rng(0)
    n = 4
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    v /= np.linalg.norm(v)
    w = ws.weight_spectrum(np.outer(v, v.conj()), n)
    assert w.sum() == pytest.approx(2**n)
    assert ws.transfer(w, n)[1] <= 1 / 3 + 1e-12


def _projector(group: np.ndarray, n: int) -> np.ndarray:
    """``prod (I + g) / 2^N`` with the signs of the generators set to +."""
    paulis = {(0, 0): I2, (1, 0): X, (0, 1): Z, (1, 1): X @ Z}
    out = np.eye(2**n, dtype=complex)
    for row in group:
        g = kron(*[paulis[(int(row[q]), int(row[n + q]))] for q in range(n)])
        if np.allclose(g @ g, -np.eye(2**n)):
            g = 1j * g
        out = out @ (np.eye(2**n) + g) / 2
    return out / np.trace(out).real


def test_group_spectrum_matches_dense() -> None:
    n = 4
    # <ZZII, IXXI, YIIY>: commuting, independent.
    group = np.zeros((3, 2 * n), dtype=bool)
    group[0, [n + 0, n + 1]] = True
    group[1, [1, 2]] = True
    group[2, [0, n + 0, 3, n + 3]] = True
    w_group = ws.group_weight_spectrum(group, n)
    w_dense = ws.weight_spectrum(_projector(group, n), n)
    np.testing.assert_allclose(w_group, w_dense, atol=1e-10)
    assert w_group.sum() == 2**3


def test_group_spectrum_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    n = 6
    group = rng.random((5, 2 * n)) < 0.5  # any rows: only the span is counted
    full = ws.group_weight_spectrum(group, n)
    monkeypatch.setattr(ws, "_BLOCK", 2)
    np.testing.assert_allclose(ws.group_weight_spectrum(group, n), full)


@pytest.mark.parametrize("p", [0.05, 0.3])
def test_haar_sample_matches_no_readout_delta(p: float) -> None:
    n, cps = 4, [4, 8]
    w = ws.haar_weight_sample(n, p, cps, np.random.default_rng(7))
    ref = nr.haar_sample(n, p, cps, np.random.default_rng(7))
    np.testing.assert_allclose(ws.delta_from_weights(w, n), ref[:, 0], atol=1e-9)
    np.testing.assert_allclose(w[:, 0], 1.0)
    assert np.all(w >= -1e-12)


@pytest.mark.parametrize("p", [0.1, 0.4])
def test_clifford_sample_matches_no_readout_delta(p: float) -> None:
    n, cps = 8, [8, 16]
    w = ws.clifford_weight_sample(n, p, cps, np.random.default_rng(11))
    ref = nr.clifford_sample(n, p, cps, np.random.default_rng(11))
    np.testing.assert_allclose(ws.delta_from_weights(w, n), ref[:, 0], atol=1e-9)
    assert np.all(w == np.round(w))


def test_samples_reproducible() -> None:
    a = ws.clifford_weight_sample(8, 0.2, [8], np.random.default_rng(5))
    b = ws.clifford_weight_sample(8, 0.2, [8], np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_mean_weight() -> None:
    w = np.array([1.0, 2.0, 0.0, 2.0])
    assert ws.mean_weight(w) == pytest.approx((2 + 6) / 4)


def test_interval_ranks_product_and_bell_chain() -> None:
    n = 6
    # Product state: G = <Z_i>, k(ell) = ell, one generator of length 1 per site.
    group = np.zeros((n, 2 * n), dtype=bool)
    group[np.arange(n), n + np.arange(n)] = True
    k = ws.interval_ranks(group, n)
    np.testing.assert_allclose(k, np.arange(n + 1))
    rho = ws.length_density(k)
    np.testing.assert_allclose(rho, [0, 1, 0, 0, 0, 0, 0])
    # Bell pairs (0,1), (2,3), (4,5): XX and ZZ of length 2 on half the bonds.
    bell = np.zeros((n, 2 * n), dtype=bool)
    for j, q in enumerate(range(0, n, 2)):
        bell[2 * j, [q, q + 1]] = True
        bell[2 * j + 1, [n + q, n + q + 1]] = True
    rho_bell = ws.length_density(ws.interval_ranks(bell, n))
    np.testing.assert_allclose(rho_bell[2], 1.0)  # 2 generators per 2 sites
    np.testing.assert_allclose(np.delete(rho_bell, 2)[:-1], 0.0, atol=1e-12)


def test_dense_interval_ranks_match_group() -> None:
    n = 4
    group = np.zeros((3, 2 * n), dtype=bool)
    group[0, [n + 0, n + 1]] = True
    group[1, [1, 2]] = True
    group[2, [0, n + 0, 3, n + 3]] = True
    dense = ws.dense_interval_ranks(nr.region_weights(_projector(group, n), n), n)
    np.testing.assert_allclose(dense, ws.interval_ranks(group, n), atol=1e-9)


def test_interval_samples_match_no_readout() -> None:
    n = 8
    k = ws.clifford_interval_sample(n, 0.2, [16], np.random.default_rng(4))[0]
    ref = nr.clifford_sample(n, 0.2, [16], np.random.default_rng(4))[0]
    assert n // 2 - k[n // 2] == pytest.approx(ref[1])  # S_2(N / 2)
    assert 1 - k[1] == pytest.approx(ref[3])  # S_2 of one site
    h = ws.haar_interval_sample(4, 0.3, [8], np.random.default_rng(6))[0]
    w = ws.haar_weight_sample(4, 0.3, [8], np.random.default_rng(6))[0]
    np.testing.assert_allclose(h[:5], w)
    np.testing.assert_allclose(h[5 + 4], np.log2(w.sum()))  # k(N) = log2(1 + W)
