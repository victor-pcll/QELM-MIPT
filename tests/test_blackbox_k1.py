"""Tests of the black-box one-shot training (issue #442)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation import blackbox_k1 as bb


def _random_states(n_states: int, d: int, rng: np.random.Generator) -> np.ndarray:
    psi = rng.standard_normal((n_states, d)) + 1j * rng.standard_normal((n_states, d))
    return psi / np.linalg.norm(psi, axis=1, keepdims=True)


def _x(psi: np.ndarray) -> np.ndarray:
    d = psi.shape[-1]
    return np.outer(psi, psi.conj()) - np.eye(d) / d


def test_draw_circuit_checks_and_shape() -> None:
    rng = np.random.default_rng(0)
    c = bb.draw_circuit(4, 0.3, 6, rng)
    assert c.depth == 6
    assert all(len(g) == 2 for g in c.gates)
    assert c.n_measured(6) == sum(len(m) for m in c.measured)
    for bad in ({"n": 3}, {"n": 2}):
        with pytest.raises(ValueError):
            bb.draw_circuit(bad["n"], 0.3, 2, rng)
    with pytest.raises(ValueError):
        bb.draw_circuit(4, 1.5, 2, rng)
    with pytest.raises(ValueError):
        bb.draw_circuit(4, 0.5, 2, rng, gate="foo")
    cc = bb.draw_circuit(4, 0.3, 2, rng, gate="clifford")
    u = cc.gates[0][0][2]
    assert np.allclose(u @ u.conj().T, np.eye(4))


@pytest.mark.parametrize("ensemble", ["haar", "stabilizer"])
def test_inputs_are_a_two_design(ensemble: str) -> None:
    n, d = 4, 16
    psi = bb.sample_inputs(n, 20000, np.random.default_rng(1), ensemble)
    assert np.allclose(np.linalg.norm(psi, axis=1), 1.0)
    # E |<0|psi>|^4 = 2 / (d (d + 1)) for any 2-design.
    m4 = np.mean(np.abs(psi[:, 0]) ** 4)
    assert m4 == pytest.approx(2 / (d * (d + 1)), rel=0.1)


def test_run_shots_born_rule_and_reproducible() -> None:
    rng = np.random.default_rng(2)
    c = bb.draw_circuit(4, 0.5, 4, rng)
    psi = bb.sample_inputs(4, 4000, rng)
    rec = bb.run_shots(c, psi, np.random.default_rng(5), [2, 4])
    again = bb.run_shots(c, psi, np.random.default_rng(5), [2, 4])
    assert np.array_equal(rec[4], again[4])
    assert rec[2].shape == (4000, c.n_measured(2))
    assert rec[4].shape == (4000, c.n_measured(4))
    assert np.array_equal(rec[4][:, : c.n_measured(2)], rec[2])
    # Haar inputs: each outcome is unbiased on average.
    assert np.all(np.abs(rec[4].mean(axis=0) - 0.5) < 0.05)
    none = bb.run_shots(bb.draw_circuit(4, 0.0, 3, rng), psi[:5], rng, [3])
    assert none[3].shape == (5, 0)


def test_record_ids_common_labels() -> None:
    a = np.array([[0, 1], [1, 1], [0, 1]], dtype=np.uint8)
    b = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    ia, ib = bb.record_ids(a, b)
    assert ia[0] == ia[2] and ia[1] != ia[0]
    assert ib[0] == ia[1] and ib[1] not in ia
    (empty,) = bb.record_ids(np.zeros((3, 0), dtype=np.uint8))
    assert np.all(empty == 0)


@pytest.mark.parametrize("chunk", [3, 1000])
def test_group_states_matches_brute_force(chunk: int) -> None:
    rng = np.random.default_rng(3)
    d = 4
    psi = _random_states(40, d, rng)
    ids = rng.integers(0, 5, size=40)
    ids[:12] = 7  # one group larger than the small chunk
    g = bb.group_states(psi, ids, chunk=chunk)
    for i in range(40):
        mem = psi[ids == ids[i]]
        gm = mem.T @ mem.conj()
        assert g.own_count[i] == len(mem)
        assert g.own_purity[i] == pytest.approx(np.vdot(gm, gm).real)
        assert g.own_quad[i] == pytest.approx((psi[i].conj() @ gm @ psi[i]).real)
    assert g.count.sum() == 40


def test_onehot_loo_matches_brute_force() -> None:
    rng = np.random.default_rng(4)
    d = 4
    psi = _random_states(30, d, rng)
    ids = rng.integers(0, 6, size=30)
    g = bb.group_states(psi, ids)
    lams = [0.0, 2.0]
    got = bb.onehot_loo(g, lams)
    for lam, val in zip(lams, got, strict=True):
        loss = []
        for i in range(30):
            others = [j for j in range(30) if j != i and ids[j] == ids[i]]
            a = sum((_x(psi[j]) for j in others), np.zeros((d, d)))
            a = a / (len(others) + lam) if others else a
            loss.append(np.linalg.norm(a - _x(psi[i])) ** 2)
        assert val == pytest.approx(1 - np.mean(loss) / (1 - 1 / d))


def test_parity_features() -> None:
    bits = np.array([[0, 1, 1], [1, 1, 0]], dtype=np.uint8)
    f = bb.parity_features(bits, 2)
    assert f.shape == (2, 1 + 3 + 3)
    assert np.allclose(f[0], [1, 1, -1, -1, -1, -1, 1])
    assert bb.parity_features(bits, 0).shape == (2, 1)
    with pytest.raises(ValueError):
        bb.parity_features(bits, -1)


def test_state_vectors_inner_product() -> None:
    rng = np.random.default_rng(5)
    psi = _random_states(2, 4, rng)
    v = bb.state_vectors(psi)
    assert v[0] @ v[1] == pytest.approx(np.trace(_x(psi[0]) @ _x(psi[1])).real)


def test_parity_loo_matches_brute_force() -> None:
    rng = np.random.default_rng(6)
    d, size = 4, 25
    psi = _random_states(size, d, rng)
    bits = rng.integers(0, 2, size=(size, 3)).astype(np.uint8)
    feats = bb.parity_features(bits, 1)
    xs = bb.state_vectors(psi)
    lams = [0.5, 5.0]
    got = bb.parity_loo(psi, feats, lams, chunk=7)
    for lam, val in zip(lams, got, strict=True):
        loss = []
        for i in range(size):
            keep = np.arange(size) != i
            f = feats[keep]
            b = np.linalg.solve(f.T @ f + lam * np.eye(f.shape[1]), f.T @ xs[keep])
            r = feats[i] @ b - xs[i]
            loss.append(r @ r)
        assert val == pytest.approx(1 - np.mean(loss) / (1 - 1 / d))


def test_parity_loo_interpolating_fit_is_minus_inf() -> None:
    rng = np.random.default_rng(9)
    psi = _random_states(4, 4, rng)
    bits = rng.integers(0, 2, size=(4, 5)).astype(np.uint8)
    feats = bb.parity_features(bits, 1)  # 6 features > 4 states
    got = bb.parity_loo(psi, feats, [0.0, 1.0])
    assert got[0] == -np.inf
    assert np.isfinite(got[1])


def test_exact_reference_limits() -> None:
    rng = np.random.default_rng(7)
    d = 16
    free = bb.exact_reference(bb.draw_circuit(4, 0.0, 4, rng), [4], 3, rng)
    assert free.weight[0] == pytest.approx(0.0, abs=1e-10)
    assert free.r2[0] == pytest.approx(0.0, abs=1e-12)
    full = bb.exact_reference(bb.draw_circuit(4, 1.0, 2, rng), [1, 2], 3, rng)
    # Every site measured: the effect is rank one, W = d - 1.
    assert np.allclose(full.weight, d - 1)
    assert np.allclose(full.r2, 1 / (d + 1) ** 2)
    assert np.allclose(bb.r2_to_purity(full.r2, 4), 1.0)
    assert full.entropy[0] == pytest.approx(4.0)


def test_pair_estimate_converges_to_exact() -> None:
    rng = np.random.default_rng(8)
    n = 4
    c = bb.draw_circuit(n, 0.4, 2, rng)
    ref = bb.exact_reference(c, [2], 3000, rng)
    psi = bb.sample_inputs(n, 2**15, rng)
    (ids,) = bb.record_ids(bb.run_shots(c, psi, rng, [2])[2])
    g = bb.group_states(psi, ids)
    assert bb.singleton_fraction(g) < 0.01
    assert bb.pair_estimate(g) == pytest.approx(ref.r2[0], rel=0.15)
    # The trained one-hot readout approaches it from below.
    loo = bb.onehot_loo(g, [0.0, float(2**n) ** 2])
    assert loo.max() <= ref.r2[0] * 1.15
    assert loo.max() > 0.5 * ref.r2[0]
