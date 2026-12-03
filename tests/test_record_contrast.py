"""Tests of QELM.evaluation.record_contrast."""

import numpy as np
import pytest

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation.record_contrast import (
    ENSEMBLES,
    clifford_contrast_sample,
    clifford_contrasts,
    contrast_ceiling,
    contrast_direct,
    contrasts_from_squares,
    group_elements,
    haar_contrast_sample,
    pauli_squares,
)


def _random_effect(n: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(rank, 2**n)) + 1j * rng.normal(size=(rank, 2**n))
    return a.conj().T @ a


def test_pauli_squares_parseval() -> None:
    rng = np.random.default_rng(0)
    e = _random_effect(3, 2, rng)
    rho = e / np.trace(e).real
    c2 = pauli_squares(rho, 3)
    assert c2[0, 0] == pytest.approx(1.0)
    assert c2.sum() == pytest.approx(8 * np.trace(rho @ rho).real)


@pytest.mark.parametrize("ensemble", ["sphere", "xz"])
def test_product_contrast_matches_enumeration(ensemble: str) -> None:
    rng = np.random.default_rng(1)
    for rank in (1, 3, 8):
        e = _random_effect(3, rank, rng)
        kappa = contrasts_from_squares(pauli_squares(e / np.trace(e).real, 3), 3)
        assert kappa[ENSEMBLES.index(ensemble)] == pytest.approx(
            contrast_direct(e, ensemble), rel=1e-10
        )


def test_design_contrast_is_w_over_d_plus_one() -> None:
    # Haar average: E[Tr(E psi)^2] = (Tr E^2 + Tr(E)^2) / (d (d + 1)).
    rng = np.random.default_rng(2)
    n, d = 3, 8
    e = _random_effect(n, 3, rng)
    kappa = contrasts_from_squares(pauli_squares(e / np.trace(e).real, n), n)[0]
    w = d * np.trace(e @ e).real / np.trace(e).real ** 2 - 1
    assert kappa == pytest.approx(w / (d + 1))
    psi = rng.normal(size=(200_000, d)) + 1j * rng.normal(size=(200_000, d))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    pr = np.einsum("ai,ij,aj->a", psi.conj(), e, psi).real
    assert pr.var() / pr.mean() ** 2 == pytest.approx(kappa, rel=0.03)


def test_ceilings_reached_by_product_projector() -> None:
    n = 3
    e = np.zeros((8, 8), dtype=complex)
    e[0, 0] = 1.0  # |000><000|, a pure product Z effect
    kappa = contrasts_from_squares(pauli_squares(e, n), n)
    for i, ens in enumerate(ENSEMBLES):
        assert kappa[i] == pytest.approx(contrast_ceiling(n, ens))


def test_group_elements_and_clifford_contrasts() -> None:
    n = 3
    # group <Z0 Z1, X0 X1 X2>, bits [x | z], site s in column s
    group = np.array([[0, 0, 0, 1, 1, 0], [1, 1, 1, 0, 0, 0]], dtype=np.uint8)
    x, z = group_elements(group, n)
    assert len(x) == 4
    # dense projector rho = prod (I + g) / 2^N, compare with the dense route
    paulis = {
        (0, 0): np.eye(2),
        (1, 0): np.array([[0, 1], [1, 0]]),
        (0, 1): np.diag([1.0, -1.0]),
        (1, 1): np.array([[0, -1j], [1j, 0]]),
    }
    rho = np.eye(8, dtype=complex)
    for g in group:
        op = np.array([[1.0]])
        for s in range(n):
            op = np.kron(op, paulis[(int(g[s]), int(g[n + s]))])
        rho = rho @ (np.eye(8) + op)
    rho /= np.trace(rho).real
    dense = contrasts_from_squares(pauli_squares(rho, n), n)
    out = clifford_contrasts(group, n)
    assert out[0] == pytest.approx(1.0)
    assert out[1:] == pytest.approx(dense)


def test_samples_shapes_and_seed() -> None:
    a = haar_contrast_sample(4, 0.3, [4, 8], np.random.default_rng(3))
    b = haar_contrast_sample(4, 0.3, [4, 8], np.random.default_rng(3))
    assert a.shape == (2, 4)
    assert np.array_equal(a, b)
    assert np.all(a[:, 1:] >= -1e-12)
    c = clifford_contrast_sample(6, 0.3, [4, 8], np.random.default_rng(4))
    assert c.shape == (2, 4)
    assert np.all(c[:, 1] <= 1.0)


@pytest.mark.parametrize("ensemble", ENSEMBLES)
def test_born_mean_is_canonical_trace_and_single_shot_r2(ensemble: str) -> None:
    """E_m[kappa] = sum_k mu_k = M <R^2(K = 1)> over an isotropic target."""
    n = 3
    rng = np.random.default_rng(5)
    circuit = ff.draw_circuit(n, 3, 0.5, "haar", rng)
    records = ff.enumerate_records(circuit, final=False)
    effects = records.effects
    c = ff.feature_matrix(effects)
    keep = c[:, 0] > 1e-12
    c, effects = c[keep], effects[keep]
    if ensemble == "design":
        w = np.full(4**n, 1.0 / (2**n + 1))
        w[0] = 1.0
    else:
        w = ff.input_weights(n, ensemble)
    i = ENSEMBLES.index(ensemble)
    chi2 = sum(
        float(c[m, 0])
        * contrasts_from_squares(
            pauli_squares(effects[m] / np.trace(effects[m]).real, n), n
        )[i]
        for m in range(len(c))
    )
    mu = ff.canonical_spectrum(c, w).mu
    assert chi2 == pytest.approx(mu.sum(), rel=1e-8)
    visible = np.flatnonzero(w[1:] > 0) + 1
    r2 = []
    for a in visible:
        beta = np.zeros(4**n)
        beta[a] = 1.0 / np.sqrt(w[a])
        r2.append(ff.histogram_r2(c, w, beta, shots=1.0))
    assert np.mean(r2) == pytest.approx(chi2 / len(visible), rel=1e-6)
