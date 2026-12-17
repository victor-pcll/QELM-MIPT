"""Tests of the charge / intra-sector split of the Fisher frame (issue #467)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation import charge_blocks as cb
from QELM.evaluation.born_spectrum import draw_circuit, sample_effects
from QELM.evaluation.fisher_anatomy import pauli_coordinates


def _exact(gates: str, seed: int, n: int = 4, p: float = 0.3, depth: int = 4):
    """Every effect of a small circuit and its Born probabilities."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        circuit = draw_circuit(n, p, depth, rng, gates=gates)
        if 2 <= circuit.mask.sum() <= 8:
            break
    effects = cb.enumerate_effects(circuit)
    probs = np.einsum("sii->s", effects).real / 2**n
    keep = probs > 1e-14
    return circuit, effects[keep], probs[keep]


def test_draw_circuit_gate_families_conserve_their_charge() -> None:
    rng = np.random.default_rng(0)
    for gates, symmetry in (("z2", "z2"), ("u1", "u1")):
        circuit = draw_circuit(4, 0.0, 2, rng, gates=gates)
        labels = cb.sector_labels(2, symmetry)
        for layer in circuit.gates:
            for g in layer:
                assert np.allclose(g.conj().T @ g, np.eye(4))
                off = labels[:, None] != labels[None, :]
                assert np.abs(g[off]).max() < 1e-12
    with pytest.raises(ValueError, match="gates"):
        draw_circuit(4, 0.1, 2, rng, gates="xy")


def test_draw_circuit_haar_default_unchanged() -> None:
    a = draw_circuit(4, 0.2, 3, np.random.default_rng(5))
    b = draw_circuit(4, 0.2, 3, np.random.default_rng(5), gates="haar")
    assert all(
        np.array_equal(x, y)
        for la, lb in zip(a.gates, b.gates, strict=True)
        for x, y in zip(la, lb, strict=True)
    )
    assert np.array_equal(a.mask, b.mask)


def test_labels_values_prior() -> None:
    assert cb.sector_labels(3, "u1").tolist() == [0, 1, 1, 2, 1, 2, 2, 3]
    assert cb.sector_labels(3, "z2").tolist() == [0, 1, 1, 0, 1, 0, 0, 1]
    assert np.allclose(cb.prior(4, "u1"), np.array([1, 4, 6, 4, 1]) / 16)
    assert np.allclose(cb.prior(4, "z2"), [0.5, 0.5])
    assert cb.charge_values(2, "z2").tolist() == [1.0, -1.0]
    with pytest.raises(ValueError):
        cb.sector_labels(2, "su2")  # type: ignore[arg-type]


def test_enumerate_effects_is_a_povm() -> None:
    for gates in ("haar", "z2", "u1"):
        circuit, effects, _ = _exact(gates, seed=1)
        total = effects.sum(axis=0)
        assert np.allclose(total, np.eye(16), atol=1e-10)
        assert np.allclose(effects, effects.conj().transpose(0, 2, 1))


@pytest.mark.parametrize("symmetry", ["z2", "u1"])
def test_split_is_exact_per_record(symmetry: str) -> None:
    _, effects, _ = _exact(symmetry, seed=2)
    split = cb.charge_split(effects, symmetry)  # type: ignore[arg-type]
    assert np.abs(split.off_block).max() < 1e-10
    assert np.allclose(split.w, split.chi2 + split.w_perp, atol=1e-10)
    assert np.all(split.chi2 >= -1e-12)
    assert np.all(split.w_perp >= -1e-10)
    assert np.allclose(split.posterior.sum(axis=1), 1.0)
    coords = pauli_coordinates(
        effects / np.einsum("sii->s", effects).real[:, None, None]
    )
    assert np.allclose(split.w, (coords[:, 1:] ** 2).sum(axis=1), atol=1e-10)


def test_haar_circuit_has_off_block_weight() -> None:
    _, effects, _ = _exact("haar", seed=3)
    split = cb.charge_split(effects, "z2")
    assert split.off_block.max() > 1e-3
    assert np.allclose(split.w, split.chi2 + split.w_perp + split.off_block, atol=1e-10)


def test_z2_frame_vanishes_off_the_commutant_and_J_PP() -> None:
    _, effects, probs = _exact("z2", seed=2)
    e = effects / np.einsum("sii->s", effects).real[:, None, None]
    c = pauli_coordinates(e)[:, 1:]
    j = (c * probs[:, None]).T @ c
    split = cb.charge_split(effects, "z2")
    assert np.ptp(split.var) > 0.1  # the record learns the parity in part
    v = cb.charge_direction(4, "z2")
    # Record by record, c_P(m) = pi_even - pi_odd and c_P^2 = 1 - Var(P | m).
    assert np.allclose(c @ v, split.posterior[:, 0] - split.posterior[:, 1])
    assert np.allclose((c @ v) ** 2, 1.0 - split.var)
    assert v @ j @ v == pytest.approx(1.0 - probs @ split.var, abs=1e-10)
    # Strings that anticommute with P (odd number of X or Y) carry nothing.
    digits = np.array(
        [[(a >> (2 * (3 - q))) & 3 for q in range(4)] for a in range(1, 256)]
    )
    odd = ((digits == 1) | (digits == 2)).sum(axis=1) % 2 == 1
    assert np.abs(j[odd]).max() < 1e-12


def test_u1_centre_trace_and_total_variance() -> None:
    _, effects, probs = _exact("u1", seed=7)
    e = effects / np.einsum("sii->s", effects).real[:, None, None]
    c = pauli_coordinates(e)[:, 1:]
    j = (c * probs[:, None]).T @ c
    split = cb.charge_split(effects, "u1")
    assert np.ptp(split.var) > 0.1  # posterior variances differ between records
    basis = cb.center_basis(4, "u1")
    assert basis.shape == (255, 4)
    assert np.allclose(basis.T @ basis, np.eye(4))
    # Tr J_C = E[chi2], Tr J = E[chi2] + E[W_perp].
    assert np.trace(basis.T @ j @ basis) == pytest.approx(probs @ split.chi2, abs=1e-10)
    assert np.trace(j) == pytest.approx(probs @ (split.chi2 + split.w_perp), abs=1e-10)
    # Law of total variance under the exact Born average.
    assert probs @ split.mean == pytest.approx(2.0, abs=1e-10)
    v = cb.charge_direction(4, "u1")
    # Not true record by record: only the Born average obeys it.
    assert not np.allclose((c @ v) ** 2, 1.0 - split.var)
    assert v @ j @ v == pytest.approx(1.0 - (probs @ split.var) / (4 / 4), abs=1e-10)


def test_z2_centre_is_the_parity_string() -> None:
    basis = cb.center_basis(4, "z2")
    assert basis.shape == (255, 1)
    assert abs(basis[:, 0] @ cb.charge_direction(4, "z2")) == pytest.approx(1.0)


def test_sharp_charge_factorises() -> None:
    """With a sharp charge, 1 + W = (1 + chi2)(1 + w_q), w_q = d_q Tr sigma_q^2 - 1."""
    rng = np.random.default_rng(6)
    n, dim = 4, 16
    labels = cb.sector_labels(n, "u1")
    idx = np.flatnonzero(labels == 2)
    a = rng.normal(size=(6, 3)) + 1j * rng.normal(size=(6, 3))
    e = np.zeros((1, dim, dim), dtype=complex)
    e[0][np.ix_(idx, idx)] = a @ a.conj().T
    split = cb.charge_split(e, "u1")
    assert split.var[0] == pytest.approx(0.0, abs=1e-12)
    w_q = 6 * split.purity[0, 2] - 1.0
    assert 1.0 + split.w[0] == pytest.approx((1.0 + split.chi2[0]) * (1.0 + w_q))
    assert split.chi2[0] == pytest.approx(16 / 6 - 1)


def test_sampled_effects_match_split() -> None:
    """Born sampling of born_spectrum works with symmetric gates."""
    rng = np.random.default_rng(7)
    circuit = draw_circuit(4, 0.2, 8, rng, gates="z2")
    effects = sample_effects(circuit, 64, rng)
    split = cb.charge_split(effects, "z2")
    assert np.abs(split.off_block).max() < 1e-10
    assert np.all((split.var >= -1e-12) & (split.var <= 1.0 + 1e-12))
