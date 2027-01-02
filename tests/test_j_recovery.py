"""Tests of the learning of J from one-shot data (#481)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation import blackbox_k1 as bb
from QELM.evaluation import j_recovery as jr


def _random_herm(rng: np.random.Generator, d: int, size: int) -> np.ndarray:
    a = rng.standard_normal((size, d, d)) + 1j * rng.standard_normal((size, d, d))
    return a + np.swapaxes(a.conj(), -1, -2)


def test_coordinates_are_orthonormal() -> None:
    rng = np.random.default_rng(0)
    h = _random_herm(rng, 4, 2)
    x = jr.herm_coords(h)
    assert x.shape == (2, 16)
    assert np.isclose(x[0] @ x[1], np.trace(h[0] @ h[1]).real)


def test_state_coords_are_traceless_and_normalised() -> None:
    rng = np.random.default_rng(1)
    psi = bb.sample_inputs(4, 5, rng)
    x = jr.state_coords(psi)
    d = 16
    assert np.allclose(x[:, :d].sum(axis=1), 0.0)
    assert np.allclose(np.sum(x**2, axis=1), 1.0 - 1.0 / d)


@pytest.mark.parametrize("gate", ["haar", "clifford"])
def test_exact_j_matches_weight_and_bounds(gate: str) -> None:
    rng = np.random.default_rng(2)
    c = bb.draw_circuit(4, 0.12, 8, rng, gate=gate)
    eff = jr.enumerate_effects(c, 8)
    assert np.isclose(eff.prob.sum(), 1.0)
    j = jr.exact_j(eff)
    w, _ = jr.spectrum(j)
    assert w[0] <= 1.0 + 1e-9 and w[-1] >= -1e-9
    # Tr J = E_m[W(m)], W = d Tr e^2 - 1, against the Monte Carlo reference.
    ref = bb.exact_reference(c, [8], 400, rng)
    if gate == "clifford":
        assert np.isclose(np.trace(j), ref.weight[0])
        # J of a Clifford circuit is a projector (on the group of effects).
        assert np.allclose(j @ j, j, atol=1e-9)
        assert np.isclose(np.log2(np.trace(j) + 1), round(np.log2(np.trace(j) + 1)))
    else:
        assert abs(np.trace(j) - ref.weight[0]) < 5 * ref.weight_se[0] + 1e-9


def test_effects_along_matches_enumeration() -> None:
    rng = np.random.default_rng(3)
    c = bb.draw_circuit(4, 0.2, 8, rng)
    eff = jr.enumerate_effects(c, 8)
    again = jr.effects_along(c, 8, eff.bits, chunk=3)
    assert np.allclose(again.prob, eff.prob)
    assert np.allclose(again.x, eff.x)


def test_born_sampled_j_converges_to_exact() -> None:
    rng = np.random.default_rng(4)
    c = bb.draw_circuit(4, 0.2, 8, rng)
    j = jr.exact_j(jr.enumerate_effects(c, 8))
    psi = bb.sample_inputs(4, 6000, rng)
    bits = bb.run_shots(c, psi, rng, [8])[8]
    eff = jr.effects_along(c, 8, bits)
    jm = jr.exact_j(eff, np.full(len(bits), 1 / len(bits)))
    assert np.linalg.norm(jm - j) / np.linalg.norm(j) < 0.1


def test_pair_estimator_is_unbiased() -> None:
    """Mean of J_pair over independent training sets, against exact J."""
    rng = np.random.default_rng(5)
    c = bb.draw_circuit(4, 0.08, 8, rng)
    eff = jr.enumerate_effects(c, 8)
    j = jr.exact_j(eff)
    reps, size = 40, 512
    acc = np.zeros_like(j)
    for _ in range(reps):
        psi = bb.sample_inputs(4, size, rng)
        bits = bb.run_shots(c, psi, rng, [8])[8]
        (ids,) = bb.record_ids(bits)
        acc += jr.train_stats(psi, ids, chunk=100).j_pair
    acc /= reps
    # The records are few (<= 2^bits), all repeated: no singleton bias.
    assert abs(np.trace(acc) - np.trace(j)) < 0.1 * np.trace(j)
    w, v = jr.spectrum(j)
    top = v[:, 0]
    assert abs(top @ acc @ top - w[0]) < 0.1


def test_train_stats_group_sums() -> None:
    rng = np.random.default_rng(6)
    psi = bb.sample_inputs(4, 30, rng)
    ids = rng.integers(0, 5, 30)
    tr = jr.train_stats(psi, ids, keep=np.array([7]), chunk=7)
    x = jr.state_coords(psi)
    for g, key in enumerate(tr.keys):
        assert np.allclose(tr.sums[g], x[ids == key].sum(axis=0))
    assert np.array_equal(tr.lookup(np.array([tr.keys[0], 99])), [0, -1])


def test_recovery_metrics_of_exact_j_are_perfect() -> None:
    rng = np.random.default_rng(7)
    c = bb.draw_circuit(4, 0.16, 8, rng)
    j = jr.exact_j(jr.enumerate_effects(c, 8))
    w, v = jr.spectrum(j)
    m = jr.recovery_metrics(w, v, j, j, n_modes=5)
    assert np.isclose(m["overlap_rank"], 1.0)
    assert np.allclose(m["modes"], 1.0)
    assert np.isclose(m["rel_fro"], 0.0)
    assert np.isclose(m["capture"][1], 1.0)


def test_subspace_overlap_of_random_space() -> None:
    rng = np.random.default_rng(8)
    q1, _ = np.linalg.qr(rng.standard_normal((200, 200)))
    q2, _ = np.linalg.qr(rng.standard_normal((200, 200)))
    assert abs(jr.subspace_overlap(q1, q2, 20) - 20 / 200) < 0.05
    assert np.isclose(jr.subspace_overlap(q1, q1, 20), 1.0)


def test_projection_on_the_support_helps_the_readout() -> None:
    """Clifford, few distinct records: the projection removes off-support noise."""
    rng = np.random.default_rng(9)
    c = bb.draw_circuit(4, 0.08, 16, rng, gate="clifford")
    eff = jr.enumerate_effects(c, 16)
    j = jr.exact_j(eff)
    w, v = jr.spectrum(j)
    psi = bb.sample_inputs(4, 4096, rng)
    bits = bb.run_shots(c, psi, rng, [16])[16]
    psi_v = bb.sample_inputs(4, 1024, rng)
    bits_v = bb.run_shots(c, psi_v, rng, [16])[16]
    ids, ids_v, ids_e = bb.record_ids(bits, bits_v, eff.bits)
    tr = jr.train_stats(psi, ids, keep=np.concatenate([ids_v, ids_e]))
    _, vl = jr.spectrum(tr.j_pair)
    ro = jr.readout_errors(
        tr, vl, v, w, jr.state_coords(psi_v), ids_v, eff.x, ids_e, eff.prob
    )
    assert ro.oracle <= ro.exact_support + 1e-12
    assert ro.oracle <= ro.onehot + 1e-12
    assert ro.projected < ro.onehot
    assert 0.0 <= ro.off_support_share <= 1.0


def test_k_grid() -> None:
    ks = jr.k_grid(256)
    assert ks[0] == 1 and ks[-1] == 256
    assert np.all(np.diff(ks) > 0)


def test_readout_without_any_stored_group() -> None:
    """All records distinct and absent from the evaluation: nothing is learned."""
    rng = np.random.default_rng(10)
    psi = bb.sample_inputs(4, 8, rng)
    tr = jr.train_stats(psi, np.arange(8))
    assert tr.keys.size == 0
    eye = np.eye(256)
    x_e = np.zeros((2, 256))
    x_e[:, 1] = 0.5
    ro = jr.readout_errors(
        tr,
        eye,
        eye,
        np.ones(256),
        jr.state_coords(psi[:3]),
        np.array([20, 21, 22]),
        x_e,
        np.array([30, 31]),
        np.array([0.5, 0.5]),
    )
    assert np.isclose(ro.onehot, ro.bound)
