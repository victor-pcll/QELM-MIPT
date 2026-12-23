"""Numerical checks of the statements of the EPFL report (Secs. 2 and 3).

Each test checks one identity or one stated behaviour of the report, on small
circuits where everything is exact: every record of the circuit is enumerated
(:func:`QELM.evaluation.fourier_framework.enumerate_records`, no final
readout, the qubits are traced out at the end as in Fig. 1 of the report), and
the 2-design averages over inputs are done exactly over the 60 stabiliser
states of two qubits (a 3-design), not by sampling.

Notation of the report: ``c_alpha(m) = Tr[E_m P_alpha] / d``,
``r = c / c_0``, ``W(m) = |r(m)|^2``, ``S_2(m) = N - log2(1 + W(m))``,
``J = sum_m c_0 r r^T``, ``sigma^2 = 1 / (2^N + 1)``, ``M = 4^N - 1``.

The tests named ``*_caveat`` document a place where the report's wording is
stronger than what the numbers give (an approximation stated as exact, or a
normalisation left implicit); see the proposed rewordings in the report's
``corrections-2026-12-22/tests`` folder.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import symmetric_cluster as sc
from QELM.evaluation.mincut_graph import mincut, periodic_mincut
from QELM.models.circuits.clifford import random_clifford_gate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class Record:
    """Exact Pauli data of every record of one circuit (no final readout)."""

    def __init__(self, circuit: ff.Circuit) -> None:
        self.n = circuit.n
        self.d = 2**circuit.n
        records = ff.enumerate_records(circuit, final=False)
        self.effects = records.effects
        self.c = ff.feature_matrix(self.effects)  # (n_records, 4^N)
        keep = self.c[:, 0] > 1e-14  # records of probability zero
        self.effects = self.effects[keep]
        self.c = self.c[keep]
        self.c0 = self.c[:, 0]
        self.r = self.c[:, 1:] / self.c0[:, None]
        self.w = np.sum(self.r**2, axis=1)
        self.s2 = self.n - np.log2(1.0 + self.w)
        self.j = (self.r * self.c0[:, None]).T @ self.r

    @property
    def sigma2(self) -> float:
        return 1.0 / (self.d + 1)

    @property
    def m_strings(self) -> int:
        return self.d**2 - 1


def _circuit(kind: str, n: int, depth: int, p: float, seed: int) -> ff.Circuit:
    return ff.draw_circuit(n, depth, p, kind, np.random.default_rng(seed))


@cache
def stabiliser_states_2q() -> np.ndarray:
    """The 60 two-qubit stabiliser states, as density matrices ``(60, 4, 4)``.

    Uniform two-qubit Cliffords applied to ``|00>`` reach every stabiliser
    state; we draw until all 60 distinct ones are found.
    """
    rng = np.random.default_rng(0)
    zero = np.zeros(4, dtype=complex)
    zero[0] = 1.0
    found: dict[bytes, np.ndarray] = {}
    while len(found) < 60:
        psi = random_clifford_gate(rng) @ zero
        rho = np.outer(psi, psi.conj())
        key = (np.round(rho, 8) + 0.0).tobytes()  # + 0.0 maps -0.0 to 0.0
        found.setdefault(key, rho)
    return np.array(list(found.values()))


def _bloch(rhos: np.ndarray) -> np.ndarray:
    """``b_alpha(x) = Tr[rho(x) P_alpha]``, ``alpha != 0``."""
    d = rhos.shape[-1]
    return np.asarray(ff.pauli_vectors(rhos).real)[:, 1:] * d


def _haar_states(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((count, 2**n)) + 1j * rng.standard_normal((count, 2**n))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.einsum("si,sj->sij", z, z.conj())


HAAR = [("haar", s) for s in range(3)]
BOTH = HAAR + [("clifford", s) for s in range(3)]


# ---------------------------------------------------------------------------
# Sec. 2.1, Pauli geometry of a record
# ---------------------------------------------------------------------------


def test_pauli_strings_are_orthogonal() -> None:
    """Eq. (orth): ``Tr[P_a P_b] = d delta_ab``."""
    n = 2
    mats = np.array([ff.pauli_matrix(c) for c in ff.pauli_codes(n)])
    gram = np.einsum("aij,bji->ab", mats, mats)
    np.testing.assert_allclose(gram, 2**n * np.eye(4**n), atol=1e-12)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_likelihood_is_affine_in_the_input_pauli_vector(kind: str, seed: int) -> None:
    """Eq. (likelihood): ``Pr(m|x) = c_0(m) [1 + r(m) . b(x)]``, ``c_0 > 0``."""
    rec = Record(_circuit(kind, 3, 3, 0.3, seed))
    rhos = _haar_states(3, 5, np.random.default_rng(seed))
    born = np.einsum("mij,xji->xm", rec.effects, rhos).real
    pred = rec.c0[None, :] * (1.0 + _bloch(rhos) @ rec.r.T)
    np.testing.assert_allclose(born, pred, atol=1e-12)
    assert np.all(rec.c0 > 0)
    np.testing.assert_allclose(rec.c0.sum(), 1.0, atol=1e-12)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_fourier_weight_is_a_purity_and_gives_s2(kind: str, seed: int) -> None:
    """Eqs. (W), (main), (delta): ``1 + W = d Tr rho_m^2``, ``0 <= W <= d - 1``."""
    rec = Record(_circuit(kind, 3, 3, 0.3, seed))
    rho_hat = rec.effects / np.trace(rec.effects, axis1=1, axis2=2).real[:, None, None]
    purity = np.einsum("mij,mji->m", rho_hat, rho_hat).real
    np.testing.assert_allclose(1.0 + rec.w, rec.d * purity, atol=1e-10)
    s2_direct = -np.log2(purity)
    np.testing.assert_allclose(rec.s2, s2_direct, atol=1e-10)
    assert np.all(rec.w >= -1e-12) and np.all(rec.w <= rec.d - 1 + 1e-10)
    assert np.all(rec.s2 >= -1e-10) and np.all(rec.s2 <= rec.n + 1e-10)


def test_s2_limits_identity_and_rank_one() -> None:
    """``S_2 = N`` when ``E_m ~ Id`` (no measurement), ``S_2 = 0`` for rank one."""
    no_meas = Record(_circuit("haar", 3, 2, 0.0, 0))
    assert len(no_meas.c0) == 1
    np.testing.assert_allclose(no_meas.s2, 3.0, atol=1e-12)
    every_site = ff.with_mask(_circuit("haar", 3, 2, 0.0, 0), np.ones((2, 3), bool))
    rec = Record(every_site)
    np.testing.assert_allclose(rec.s2, 0.0, atol=1e-10)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_subsystem_entropy_of_references_reads_partial_weight(
    kind: str, seed: int
) -> None:
    """Eqs. (WA), (S2A): the reference state is ``rho_m^T``, and ``S_A`` of a
    region ``A`` is ``|A| - log2(1 + W_A)``, ``W_A`` summed over strings in ``A``.
    """
    n = 4
    codes = ff.pauli_codes(n)[1:]
    regions = [(0,), (1, 2), (0, 3), (0, 1, 2)]
    # Reference state from the Choi construction: (K (x) I)|Phi>.
    records = ff.enumerate_records(_circuit(kind, n, 3, 0.3, seed), final=False)
    d = 2**n
    phi = np.eye(d).reshape(d * d) / np.sqrt(d)
    for idx in range(min(8, len(records.kraus))):
        k = records.kraus[idx]
        joint = np.kron(k, np.eye(d)) @ phi
        if np.linalg.norm(joint) < 1e-7:
            continue
        joint /= np.linalg.norm(joint)
        mat = joint.reshape(d, d)  # system x reference
        ref = mat.T @ mat.conj()  # Tr_system |joint><joint|
        e = records.effects[idx]
        np.testing.assert_allclose(ref, (e / np.trace(e).real).T, atol=1e-10)
        cvec = ff.pauli_vectors(e).real
        r = cvec[1:] / cvec[0]
        for region in regions:
            inside = np.all((codes == 0) | np.isin(np.arange(n), region), axis=1)
            w_a = float(np.sum(r[inside] ** 2))
            tens = ref.reshape([2] * (2 * n))
            out = [q for q in range(n) if q not in region]
            for q in sorted(out, reverse=True):
                tens = np.trace(tens, axis1=q, axis2=q + tens.ndim // 2)
            dim = 2 ** len(region)
            red = tens.reshape(dim, dim)
            s_a = -np.log2(np.trace(red @ red).real)
            np.testing.assert_allclose(s_a, len(region) - np.log2(1 + w_a), atol=1e-9)


def test_i3_region_sizes_cancel() -> None:
    """Eq. (I3): the region sizes cancel in ``I_3``, so ``I_3 = 0`` when every
    ``W_A = 0`` (only the size arithmetic is checked here).
    """
    a, b, c = 2, 2, 2
    sizes = a + b + c - (a + b) - (b + c) - (a + c) + (a + b + c)
    assert sizes == 0


# ---------------------------------------------------------------------------
# Sec. 2.2, second moments of the record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_j_bounds_rank_and_trace(kind: str, seed: int) -> None:
    """Eqs. (J-bounds), (J-rank), (J-trace)."""
    rec = Record(_circuit(kind, 3, 3, 0.3, seed))
    mu = np.linalg.eigvalsh(rec.j)
    assert mu.min() > -1e-10 and mu.max() < 1 + 1e-10
    rank_j = int(np.sum(mu > 1e-9))
    span = int(np.linalg.matrix_rank(rec.c, tol=1e-9))
    assert rank_j == span - 1
    np.testing.assert_allclose(
        np.trace(rec.j), np.sum(rec.c0 * 2.0 ** (rec.n - rec.s2)) - 1.0, atol=1e-10
    )


@pytest.mark.parametrize("seed", range(8))
def test_rank_is_bounded_by_the_min_cut(seed: int) -> None:
    """Eq. (J-rank): ``rank J <= 2^C - 1`` and ``C <= 2N``."""
    n, depth = 4, 3
    circuit = _circuit("haar", n, depth, 0.35, seed)
    if ff.n_bits(circuit, final=False) > 12:
        pytest.skip("too many records for an exact check")
    rec = Record(circuit)
    cut = mincut(circuit.mask, final=False).value
    rank_j = int(np.sum(np.linalg.eigvalsh(rec.j) > 1e-9))
    assert cut <= 2 * n
    assert rank_j <= 2**cut - 1


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_j_is_the_fisher_information_at_the_mixed_state(kind: str, seed: int) -> None:
    """``J`` is the classical Fisher information of the record at ``theta = 0``."""
    n = 2
    rec = Record(_circuit(kind, n, 2, 0.5, seed))
    paulis = np.array([ff.pauli_matrix(c) for c in ff.pauli_codes(n)])[1:]
    d = 2**n
    h = 1e-5

    def born(theta: np.ndarray) -> np.ndarray:
        rho = (np.eye(d) + np.einsum("a,aij->ij", theta, paulis)) / d
        return np.einsum("mij,ji->m", rec.effects, rho).real

    p0 = born(np.zeros(len(paulis)))
    grads = np.array(
        [(born(h * e) - born(-h * e)) / (2 * h) for e in np.eye(len(paulis))]
    )  # (alpha, m)
    fisher = (grads / p0) @ grads.T
    np.testing.assert_allclose(fisher, rec.j, atol=1e-7)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_mean_feature_is_the_linear_response(kind: str, seed: int) -> None:
    """``E[phi_K | x] = J b(x)`` (any ``K``: the mean of one shot)."""
    rec = Record(_circuit(kind, 3, 3, 0.3, seed))
    rhos = _haar_states(3, 4, np.random.default_rng(10 + seed))
    born = np.einsum("mij,xji->xm", rec.effects, rhos).real
    np.testing.assert_allclose(born @ rec.r, _bloch(rhos) @ rec.j, atol=1e-10)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_min_cut_limits(n: int) -> None:
    """Sec. 3.2: ``C = N`` at ``p = 1`` and ``C = 0`` at ``p = 0`` (no record),
    ``0 < C <= 2N`` in between, for the periodic half-layer brickwork at
    ``T = 4N``.
    """
    t = 4 * n
    assert periodic_mincut(np.ones((t, n), bool)) == n
    assert periodic_mincut(np.zeros((t, n), bool)) == 0
    rng = np.random.default_rng(n)
    for p in (0.05, 0.3, 0.6):
        c = periodic_mincut(rng.random((t, n)) < p)
        assert 0 < c <= 2 * n


# ---------------------------------------------------------------------------
# Sec. 2.3, Bayes-optimal single-shot score (exact 2-design averages, N = 2)
# ---------------------------------------------------------------------------


def test_stabiliser_states_are_a_2_design() -> None:
    """Eq. (inputs): ``E b = 0``, ``E b b^T = sigma^2 Id``, ``sigma^2 = 1/(d + 1)``."""
    rhos = stabiliser_states_2q()
    assert len(rhos) == 60
    b = _bloch(rhos)
    np.testing.assert_allclose(b.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(b.T @ b / len(b), np.eye(15) / 5.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(b**2, axis=1), 2**2 - 1, atol=1e-12)


def _joint(rec: Record) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint law ``Pr(x, m)`` over the 60 states and the Bloch vectors."""
    rhos = stabiliser_states_2q()
    born = np.einsum("mij,xji->xm", rec.effects, rhos).real / len(rhos)
    return born, _bloch(rhos)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_posterior_mean_is_sigma2_r(kind: str, seed: int) -> None:
    """Eq. (posterior): ``Pr(m) = c_0(m)`` and ``E[b | m] = sigma^2 r(m)``."""
    rec = Record(_circuit(kind, 2, 3, 0.4, seed))
    joint, b = _joint(rec)
    pm = joint.sum(axis=0)
    np.testing.assert_allclose(pm, rec.c0, atol=1e-12)
    post = (joint.T @ b) / pm[:, None]
    np.testing.assert_allclose(post, rec.sigma2 * rec.r, atol=1e-10)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_single_shot_score_is_sigma2_trace_j(kind: str, seed: int) -> None:
    """Eqs. (R2-K1), (R2-K1-norm): ``R^2_alpha = sigma^2 J_aa``,
    ``R^2 = sigma^2 Tr J / M``, ``R^2_max = (2^N + 1)^-2``.
    """
    rec = Record(_circuit(kind, 2, 3, 0.4, seed))
    joint, b = _joint(rec)
    pred = rec.sigma2 * rec.r  # (m, alpha)
    var_y = np.sum(joint.sum(axis=1)[:, None] * b**2, axis=0)
    np.testing.assert_allclose(var_y, rec.sigma2, atol=1e-12)
    mse = np.einsum("xm,xma->a", joint, (b[:, None, :] - pred[None, :, :]) ** 2)
    r2_alpha = 1.0 - mse / var_y
    np.testing.assert_allclose(r2_alpha, rec.sigma2 * np.diag(rec.j), atol=1e-10)
    r2 = r2_alpha.mean()
    np.testing.assert_allclose(r2, rec.sigma2 * np.trace(rec.j) / rec.m_strings)
    r2_max = rec.sigma2 * (rec.d - 1) / rec.m_strings
    np.testing.assert_allclose(r2_max, 1.0 / (rec.d + 1) ** 2)
    norm = (np.sum(rec.c0 * 2.0 ** (rec.n - rec.s2)) - 1) / (rec.d - 1)
    np.testing.assert_allclose(r2 / r2_max, norm, atol=1e-10)
    assert -1e-12 <= norm <= 1 + 1e-12
    assert np.all(r2_alpha <= 1.0 / (rec.d + 1) + 1e-12)


def _best_linear_r2(rec: Record, shots: int) -> float:
    """Exact best linear readout of ``phi_K`` (pseudo-inverse), flat prior."""
    joint, b = _joint(rec)
    px = joint.sum(axis=1)
    cond = joint / px[:, None]  # Pr(m | x)
    mean = cond @ rec.r  # E[phi | x]
    second = np.einsum("xm,ma,mb->xab", cond, rec.r, rec.r)  # E[r r^T | x]
    cov_x = second - np.einsum("xa,xb->xab", mean, mean)
    big = np.einsum(
        "x,xab->ab", px, cov_x / shots + np.einsum("xa,xb->xab", mean, mean)
    )
    cross = np.einsum("x,xa,xb->ab", px, mean, b)  # E[phi y_beta] for y = b_beta
    gain = cross.T @ np.linalg.pinv(big, rcond=1e-10) @ cross
    return float(np.trace(gain) / rec.sigma2 / rec.m_strings)


@pytest.mark.parametrize(("kind", "seed"), BOTH)
@pytest.mark.parametrize("shots", [1, 2, 5])
def test_k_shot_ridge_score(kind: str, seed: int, shots: int) -> None:
    """Eqs. (readout), (R2-K): covariance ``sigma^2 (1 - 1/K) J^2 + J / K`` and
    ``R^2 = Tr[J ((1 - 1/K) J + lambda)^-1] / M``, ``lambda = 1 / (K sigma^2)``.
    """
    rec = Record(_circuit(kind, 2, 3, 0.4, seed))
    lam = 1.0 / (shots * rec.sigma2)
    mu = np.linalg.eigvalsh(rec.j)
    formula = np.sum(mu / ((1 - 1 / shots) * mu + lam)) / rec.m_strings
    np.testing.assert_allclose(_best_linear_r2(rec, shots), formula, atol=1e-10)
    if shots == 1:
        np.testing.assert_allclose(
            formula, rec.sigma2 * np.trace(rec.j) / rec.m_strings, atol=1e-14
        )


@pytest.mark.parametrize(("kind", "seed"), BOTH)
def test_many_shots_count_the_rank(kind: str, seed: int) -> None:
    """``M R^2 -> rank J`` when ``K >> (2^N + 1) / mu_min``."""
    rec = Record(_circuit(kind, 3, 3, 0.3, seed))
    mu = np.linalg.eigvalsh(rec.j)
    mu = mu[mu > 1e-9]
    shots = 1e4 * (rec.d + 1) / mu.min()
    lam = 1.0 / (shots * rec.sigma2)
    score = np.sum(mu / ((1 - 1 / shots) * mu + lam))
    np.testing.assert_allclose(score, len(mu), rtol=1e-3)


@pytest.mark.parametrize(("kind", "seed"), HAAR)
def test_k_shot_deviation_from_k1_caveat(kind: str, seed: int) -> None:
    """The text: "the normalised score deviates from its K = 1 value by a
    relative amount of at most K / 2^N". What holds exactly is
    ``R^2_K = K R^2_1 (1 - eps)`` with ``0 <= eps <= (K - 1) / (2^N + 1)``:
    the score *per shot* is within ``K / 2^N`` of the ``K = 1`` score, while
    ``R^2_K / R^2_1`` itself is close to ``K``, not to 1. Normalised by the
    pure-effect value at the same ``K``, the text holds as written.
    """
    n = 3
    rec = Record(_circuit(kind, n, 3, 0.3, seed))
    mu = np.linalg.eigvalsh(rec.j)
    r2_1 = rec.sigma2 * mu.sum() / rec.m_strings
    for shots in (2, 4, 8):
        lam = 1.0 / (shots * rec.sigma2)
        r2_k = np.sum(mu / ((1 - 1 / shots) * mu + lam)) / rec.m_strings
        eps = 1.0 - r2_k / (shots * r2_1)
        assert -1e-12 <= eps <= (shots - 1) / (rec.d + 1) + 1e-12
        assert eps < shots / 2**n
        assert r2_k / r2_1 > 1.5  # the raw ratio is ~K, not ~1

        # Second reading: normalised by the value of a pure-effect J (projector
        # of rank d - 1) at the same K, the deviation is at most (K-1)/(d+1).
        def pure(k: int) -> float:
            lam_k = 1.0 / (k * rec.sigma2)
            return (rec.d - 1) / ((1 - 1 / k) + lam_k) / rec.m_strings

        r2_1_max = rec.sigma2 * (rec.d - 1) / rec.m_strings
        dev = (r2_k / pure(shots)) / (r2_1 / r2_1_max) - 1.0
        assert -1e-12 <= dev <= (shots - 1) / (rec.d + 1) + 1e-12


# ---------------------------------------------------------------------------
# Clifford structure (Sec. 3.1, last paragraph)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_clifford_effects_are_stabiliser_projectors(seed: int) -> None:
    """``r in {0, +-1}``, ``1 + W = 2^g``, flat spectrum (all Renyi equal),
    ``S_2`` the same for every record, ``J`` a projector of rank
    ``Tr J = 2^(N - S_2) - 1``, and every ``R^2_K`` a function of the rank.
    """
    n = 3
    rec = Record(_circuit("clifford", n, 3, 0.3, seed))
    assert np.all(np.isclose(np.abs(rec.r), 0) | np.isclose(np.abs(rec.r), 1))
    g = np.log2(1 + rec.w)
    np.testing.assert_allclose(g, np.round(g), atol=1e-10)
    for e in rec.effects:
        ev = np.linalg.eigvalsh(e / np.trace(e).real)
        nz = ev[ev > 1e-10]
        np.testing.assert_allclose(nz, nz[0], atol=1e-10)
    np.testing.assert_allclose(rec.s2, rec.s2[0], atol=1e-10)
    np.testing.assert_allclose(rec.j @ rec.j, rec.j, atol=1e-10)
    rank_j = int(np.sum(np.linalg.eigvalsh(rec.j) > 1e-9))
    np.testing.assert_allclose(np.trace(rec.j), rank_j, atol=1e-10)
    np.testing.assert_allclose(rank_j, 2 ** (n - rec.s2[0]) - 1, atol=1e-9)


@pytest.mark.parametrize("seed", [0, 2, 5])
def test_haar_separates_renyi0_and_renyi2(seed: int) -> None:
    """In Haar circuits ``J`` is not a projector and ``S_2(m)`` varies.

    Generic, not universal: with very few measurements (seed 1 of this grid,
    two clicks) a Haar circuit can still give ``Tr J = rank J``.
    """
    rec = Record(_circuit("haar", 3, 3, 0.3, seed))
    rank_j = int(np.sum(np.linalg.eigvalsh(rec.j) > 1e-9))
    assert np.trace(rec.j) < rank_j - 1e-3
    assert np.ptp(rec.s2) > 1e-3


# ---------------------------------------------------------------------------
# Sign classification (Sec. 3.2, last paragraph)
# ---------------------------------------------------------------------------


def _sign_accuracy_pure_records(n: int, samples: int, seed: int) -> float:
    """Exact-in-records Monte Carlo of ``Acc - 1/2`` when every effect is pure.

    Records are the computational basis (every site measured): ``W = d - 1``.
    ``O`` is the isotropic Gaussian observable of the report, ``psi`` Haar.
    """
    rng = np.random.default_rng(seed)
    d = 2**n
    hits = 0.0
    done = 0
    while done < samples:
        bsz = min(4000, samples - done)
        a = rng.standard_normal((bsz, d, d))
        bb = rng.standard_normal((bsz, d, d))
        off = np.triu(a, 1) + 1j * np.triu(bb, 1)
        h = (off + np.conj(np.swapaxes(off, 1, 2))) / np.sqrt(2)
        h = h + np.einsum("bii->bi", a)[:, :, None] * np.eye(d)
        h = h - np.trace(h, axis1=1, axis2=2).real[:, None, None] / d * np.eye(d)
        z = rng.standard_normal((bsz, d)) + 1j * rng.standard_normal((bsz, d))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        y = np.sign(np.einsum("bi,bij,bj->b", z.conj(), h, z).real)
        born = np.abs(z) ** 2
        guess = np.sign(np.einsum("bii->bi", h).real)
        hits += float(np.sum(born * (guess == y[:, None])))
        done += bsz
    return hits / samples - 0.5


def test_sign_classification_formula_is_large_d_caveat() -> None:
    """``Acc - 1/2 = E sqrt(W) / (pi (d + 1) sqrt(d - 1))`` is the leading
    order in ``1/d`` (Gaussian ``<psi|O|psi>``), not an exact identity: for
    pure records it gives ``1/(pi (d + 1))``, which the exact accuracy exceeds
    by about 6-7 % at ``N = 2`` and agrees within the Monte Carlo error
    (asserted to 6 %) at ``N = 4``. Checked for pure records only.
    """
    pred = {n: 1.0 / (np.pi * (2**n + 1)) for n in (2, 4)}
    ratio2 = _sign_accuracy_pure_records(2, 200_000, 1) / pred[2]
    ratio4 = _sign_accuracy_pure_records(4, 200_000, 2) / pred[4]
    assert 1.03 < ratio2 < 1.12
    assert abs(ratio4 - 1.0) < 0.06
    assert pred[2] > 0  # bound of the text: below 1e-4 at N = 12
    assert 1.0 / (np.pi * (2**12 + 1)) < 1e-4


# ---------------------------------------------------------------------------
# Sec. 3.3, plateaus of the symmetric cluster circuit
# ---------------------------------------------------------------------------


def _cluster_score(n: int, p_u: float, p_s: float, seed: int) -> float:
    c = sc.draw(n, 2 * n, p_u, p_s, np.random.default_rng(seed))
    delta = int(sc.bulk_run(c, [2 * n], seed=seed)[0])
    return (2.0 ** (n - delta) - 1) / (2.0**n - 1)


@pytest.mark.parametrize("seed", range(3))
def test_cluster_plateaus_deep_in_each_phase(seed: int) -> None:
    """Plateaus at ``T = 2N``: 1 (only ``X`` measurements), ``1/4`` up to
    ``O(2^-N)`` (only cluster measurements: ``S_2 = 2``), 0 (only gates).
    """
    n = 12
    np.testing.assert_allclose(_cluster_score(n, 0.0, 1.0, seed), 1.0)
    spt = _cluster_score(n, 0.0, 0.0, seed)
    np.testing.assert_allclose(spt, (2.0 ** (n - 2) - 1) / (2.0**n - 1))
    assert abs(spt - 0.25) < 2.0**-n
    assert _cluster_score(n, 1.0, 0.0, seed) == 0.0


def test_large_n_score_is_two_to_minus_s2() -> None:
    """``(2^(N - S_2) - 1) / (2^N - 1) -> 2^-S_2`` at fixed ``S_2``."""
    for s2 in range(4):
        vals = [(2.0 ** (n - s2) - 1) / (2.0**n - 1) for n in (16, 64, 256)]
        assert abs(vals[-1] - 2.0**-s2) < 1e-12
        assert abs(vals[0] - 2.0**-s2) < 2.0**-15
