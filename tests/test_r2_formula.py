"""Validation of the exact flat-task ``R^2(lambda, K)`` of the fixed-``lambda`` ridge.

Checks :func:`QELM.evaluation.synthetic_tasks.task_r2` against

- exact averages (no sampling) over finite isotropic ensembles: the stabilizer
  states of ``N = 1, 2`` (pure, ``sigma^2 = 1/(2^N + 1)``) and the mixed
  "Pauli axis" states ``(I +- P_a) / 2^N`` (``sigma^2 = 1/(4^N - 1)``), with
  the multinomial moments of ``K`` shots in closed form;
- generic POVMs and real ``N = 4`` circuits, any ``lambda`` (matched or not);
- the structure behind the formula: averaged shot-noise covariance
  ``J - sigma^2 J^2`` (not ``J``), matched ``lambda`` versus the optimal
  linear decoder;
- negative controls (non-isotropic inputs or targets, non-zero mean) where the
  isotropic formula must fail and the general matrix formula must hold;
- the Monte Carlo pipeline of #418 (Born shots of Haar states, calibration
  ``J_S``) against the exact prediction for a finite calibration.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import (
    HaarCircuit,
    draw_circuit,
    gram,
    sample_effects,
)
from QELM.evaluation.fisher_anatomy import pauli_coordinates
from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.synthetic_tasks import (
    calibrate,
    cross_gram,
    decoder_terms,
    haar_state,
    sample_effects_for_state,
    state_scores,
    task_r2,
    task_r2_matched,
)
from QELM.models.circuits.stabilizer import periodic_bonds

PAULI = np.array(
    [np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1.0, -1.0])]
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pauli(idx: tuple[int, ...]) -> np.ndarray:
    m = np.array([[1.0 + 0j]])
    for i in idx:
        m = np.kron(m, PAULI[i])
    return m


def _strings(n: int) -> list[tuple[int, ...]]:
    return [s for s in itertools.product(range(4), repeat=n) if any(s)]


def _coords(rho: np.ndarray) -> np.ndarray:
    """Pauli coordinates (identity dropped) of a stack of operators."""
    return pauli_coordinates(rho)[:, 1:]


def _povm(n: int, outcomes: int, rank: int, seed: int) -> np.ndarray:
    """Random POVM ``E_m = K_m^dagger K_m`` from a Haar isometry."""
    rng = np.random.default_rng(seed)
    d = 2**n
    x = rng.normal(size=(outcomes * rank, d)) + 1j * rng.normal(
        size=(outcomes * rank, d)
    )
    q, _ = np.linalg.qr(x)
    k = q.reshape(outcomes, rank, d)
    return np.asarray(np.einsum("mri,mrj->mij", k.conj(), k))


def _circuit_effects(circuit: HaarCircuit) -> np.ndarray:
    """Every un-normalised effect ``E_m`` of a circuit (dense enumeration)."""
    n = circuit.n
    dim = 2**n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    out = []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        outcome = dict(zip(slots, bits, strict=True))
        k = np.eye(dim, dtype=complex)
        for t in range(circuit.depth):
            for (a, b), gate in zip(
                periodic_bonds(n, t), circuit.gates[t], strict=True
            ):
                k = apply_pair(k.T, n, a, b, gate).T
            for site in np.flatnonzero(circuit.mask[t]):
                bit = (np.arange(dim) >> (n - 1 - site)) & 1
                k = np.diag((bit == outcome[(t, int(site))]).astype(float)) @ k
        e = k.conj().T @ k
        if np.trace(e).real > 1e-14:
            out.append(e)
    return np.array(out)


def _small_circuit(seed: int, slots: int = 5) -> HaarCircuit:
    rng = np.random.default_rng(seed)
    while True:
        c = draw_circuit(4, 0.15, 6, rng)
        if int(c.mask.sum()) == slots:
            return c


def _frame(effects: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(C, p0, J)``: scores ``c(m)``, ``p0(m) = Tr E_m / 2^N`` and ``J``."""
    d = effects.shape[1]
    tr = np.einsum("mii->m", effects).real
    c = _coords(effects / tr[:, None, None])
    p0 = tr / d
    return c, p0, (c * p0[:, None]).T @ c


def _stabilizer_states(n: int) -> np.ndarray:
    """Pauli coordinates of all stabilizer states of ``n <= 2`` qubits."""
    d = 2**n
    strs = _strings(n)
    found: dict[bytes, np.ndarray] = {}
    for gens in itertools.combinations(strs, n):
        mats = [_pauli(g) for g in gens]
        if any(
            not np.allclose(a @ b, b @ a) for a, b in itertools.combinations(mats, 2)
        ):
            continue
        for signs in itertools.product((1, -1), repeat=n):
            rho = np.eye(d, dtype=complex)
            for s, m in zip(signs, mats, strict=True):
                rho = rho @ (np.eye(d) + s * m) / 2
            if abs(np.trace(rho).real - 1) > 1e-9:
                continue  # dependent generators
            key = np.round(rho, 9).tobytes()
            found[key] = rho
    rhos = np.array(list(found.values()))
    return _coords(rhos)


def _pauli_axis_states(n: int) -> np.ndarray:
    """Coordinates of ``(I +- P_a) / 2^N``: ``+- e_a``."""
    dim = 4**n - 1
    eye = np.eye(dim)
    return np.concatenate([eye, -eye])


def _exact_average(
    c: np.ndarray,
    p0: np.ndarray,
    gs: np.ndarray,
    decoder: np.ndarray,
    shots: int,
    target_cov: np.ndarray | None = None,
) -> float:
    """Exact ``R^2`` of ``g_hat = A phi`` averaged over the states ``gs``.

    Uses ``Pr(m | g) = p0(m) (1 + c(m) . g)`` and the multinomial moments
    ``E[n] = K p``, ``E[n n^T] = K diag(p) + K (K - 1) p p^T``: no sampling.
    """
    so = np.eye(c.shape[1]) if target_cov is None else target_cov
    ac = decoder @ c.T  # (D, M): A c(m)
    w = np.einsum("am,ab,bm->m", ac, so, ac)  # c(m)^T A^T So A c(m)
    num = den = 0.0
    for g in gs:
        p = p0 * (1 + c @ g)
        a_phi = shots * ac @ p  # A E[phi]
        quad = shots * (w @ p) + shots * (shots - 1) * (ac @ p) @ so @ (ac @ p)
        num += g @ so @ g - 2 * g @ so @ a_phi + quad
        den += g @ so @ g
    return float(1 - num / den)


def _ridge(j: np.ndarray, lam: float, shots: int) -> np.ndarray:
    return np.asarray(np.linalg.inv(j + lam * np.eye(len(j))) / shots)


def _general_r2(
    j: np.ndarray,
    lam: float,
    shots: int,
    sc: np.ndarray,
    so: np.ndarray,
    j_hat: np.ndarray | None = None,
) -> float:
    """Matrix formula for ``E[c] = 0``, ``E[c c^T] = sc``, ``E[o o^T] = so``."""
    jh = j if j_hat is None else j_hat
    b = np.linalg.inv(jh + lam * np.eye(len(j)))
    bjs = b @ j @ sc
    m = j / shots + (1 - 1 / shots) * j @ sc @ j
    err = sc - bjs - bjs.T + b @ m @ b
    return float(1 - np.trace(so @ err) / np.trace(so @ sc))


def _spectrum(j: np.ndarray) -> np.ndarray:
    mu = np.linalg.eigvalsh(j)
    return np.asarray(mu[mu > 1e-12])


SHOTS = [1, 2, 7, 64, 1000]


def _lams(shots: int, sigma2: float) -> list[float]:
    return [1 / (shots * sigma2), 1 / shots, 0.3, 50.0]


# ---------------------------------------------------------------------------
# Exact averages over finite isotropic ensembles
# ---------------------------------------------------------------------------


def test_stabilizer_ensembles_are_isotropic_two_designs() -> None:
    for n in (1, 2):
        gs = _stabilizer_states(n)
        assert len(gs) == {1: 6, 2: 60}[n]
        np.testing.assert_allclose(gs.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(
            gs.T @ gs / len(gs), np.eye(4**n - 1) / (2**n + 1), atol=1e-12
        )


POVM_CASES = [
    (1, 3, 1, 0),  # informationally incomplete
    (1, 4, 1, 1),
    (2, 4, 1, 2),  # rank-deficient J
    (2, 6, 1, 3),
    (2, 16, 1, 4),
    (2, 8, 2, 5),  # rank-2 effects
    (2, 4, 3, 6),
]


@pytest.mark.parametrize("n,outcomes,rank,seed", POVM_CASES)
@pytest.mark.parametrize("shots", SHOTS)
def test_pure_stabilizer_states_exact(
    n: int, outcomes: int, rank: int, seed: int, shots: int
) -> None:
    """Pure inputs, ``sigma^2 = 1/(2^N + 1)``: exact for every ``lambda``."""
    c, p0, j = _frame(_povm(n, outcomes, rank, seed))
    gs = _stabilizer_states(n)
    sigma2, dim = 1 / (2**n + 1), 4**n - 1
    for lam in _lams(shots, sigma2):
        exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots)
        theory = float(task_r2(_spectrum(j), lam, shots, sigma2, dim))
        assert exact == pytest.approx(theory, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("n,outcomes,rank,seed", POVM_CASES)
@pytest.mark.parametrize("shots", SHOTS)
def test_mixed_pauli_axis_states_exact(
    n: int, outcomes: int, rank: int, seed: int, shots: int
) -> None:
    """Mixed, non-Haar inputs with the same two moments: still exact."""
    c, p0, j = _frame(_povm(n, outcomes, rank, seed))
    gs = _pauli_axis_states(n)
    dim = 4**n - 1
    sigma2 = 1 / dim
    for lam in _lams(shots, sigma2):
        exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots)
        theory = float(task_r2(_spectrum(j), lam, shots, sigma2, dim))
        assert exact == pytest.approx(theory, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("seed", [11, 21, 31])
@pytest.mark.parametrize("shots", [1, 4, 64])
def test_real_circuit_exact(seed: int, shots: int) -> None:
    """Measured Haar brickwork ``N = 4`` (all records enumerated)."""
    c, p0, j = _frame(_circuit_effects(_small_circuit(seed)))
    gs = _pauli_axis_states(4)
    sigma2 = 1 / 255
    for lam in _lams(shots, 1 / 17) + [1 / (shots * sigma2)]:
        exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots)
        theory = float(task_r2(_spectrum(j), lam, shots, sigma2, 255))
        assert exact == pytest.approx(theory, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# Structure of the formula
# ---------------------------------------------------------------------------


def test_matched_lambda_closed_form_and_sign() -> None:
    """At ``lambda = 1/(K sigma^2)``: ``[d_eff + (1/K) sum x^2] / D``.

    ``x = mu / (mu + lambda)``; the ``1/K`` term has a ``+`` sign.
    """
    c, p0, j = _frame(_povm(2, 16, 1, 4))
    mu = _spectrum(j)
    sigma2, dim = 1 / 5, 15
    for shots in SHOTS:
        lam = 1 / (shots * sigma2)
        x = mu / (mu + lam)
        closed = float(np.sum(x + x**2 / shots) / dim)
        assert float(task_r2_matched(mu, shots, sigma2, dim)) == pytest.approx(
            closed, rel=1e-12
        )
        # Wiener (noise covariance J) alone underestimates it.
        assert float(np.sum(x) / dim) < closed


def test_paste_formula_fails_away_from_matched_lambda() -> None:
    c, p0, j = _frame(_povm(2, 16, 1, 4))
    mu = _spectrum(j)
    gs = _stabilizer_states(2)
    shots = 4
    lam = 1 / shots  # "flat" lambda applied to real states
    exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots)
    x = mu / (mu + lam)
    paste = float(np.sum(x + x**2 / shots) / 15)
    assert exact < 0 < paste


def test_averaged_shot_noise_covariance_is_j_minus_sigma2_j2() -> None:
    """``E_g Cov(c | g) = J - sigma^2 J^2``: smaller than ``J``."""
    c, p0, j = _frame(_povm(2, 8, 2, 5))
    gs = _stabilizer_states(2)
    cov = np.zeros_like(j)
    for g in gs:
        p = p0 * (1 + c @ g)
        mean = c.T @ p
        cov += c.T @ (p[:, None] * c) - np.outer(mean, mean)
    cov /= len(gs)
    np.testing.assert_allclose(cov, j - j @ j / 5, atol=1e-12)


@pytest.mark.parametrize("shots", [1, 3, 32])
def test_matched_lambda_is_not_the_optimal_linear_decoder(shots: int) -> None:
    """The LMMSE decoder beats the matched ``lambda``.

    ``R^2_LMMSE = (1/D) sum K s^2 mu / (1 + (K - 1) s^2 mu)``.
    """
    c, p0, j = _frame(_povm(2, 6, 1, 3))
    gs = _stabilizer_states(2)
    sigma2, dim = 1 / 5, 15
    lmmse = sigma2 * np.linalg.pinv(j + (shots - 1) * sigma2 * j @ j) @ j
    exact = _exact_average(c, p0, gs, lmmse, shots)
    mu = _spectrum(j)
    closed = float(np.sum(shots * sigma2 * mu / (1 + (shots - 1) * sigma2 * mu)) / dim)
    assert exact == pytest.approx(closed, rel=1e-9)
    matched = float(task_r2_matched(mu, shots, sigma2, dim))
    assert closed >= matched - 1e-12
    # Per-mode optimum lambda_k = (1/sigma^2 - mu_k)/K is below the matched value.
    for m in mu:
        lams = np.linspace(0.01, 3, 3000) / (shots * sigma2)
        r = [float(task_r2(np.array([m]), lam, shots, sigma2, 1)) for lam in lams]
        best = lams[int(np.argmax(r))]
        assert best == pytest.approx((1 / sigma2 - m) / shots, rel=2e-3, abs=2e-3)


# ---------------------------------------------------------------------------
# Negative controls: the hypotheses matter
# ---------------------------------------------------------------------------


def _product_stabilizer_states() -> np.ndarray:
    one = _stabilizer_states(1)  # Bloch vectors +-x, +-y, +-z
    out = []
    for a in one:
        for b in one:
            ra = (np.eye(2) + np.einsum("a,aij->ij", a, PAULI[1:])) / 2
            rb = (np.eye(2) + np.einsum("a,aij->ij", b, PAULI[1:])) / 2
            out.append(np.kron(ra, rb))
    return _coords(np.array(out))


@pytest.mark.parametrize("shots", [1, 8])
def test_product_inputs_break_isotropic_formula(shots: int) -> None:
    c, p0, j = _frame(_povm(2, 16, 1, 4))
    gs = _product_stabilizer_states()
    sc = gs.T @ gs / len(gs)
    assert not np.allclose(sc, sc[0, 0] * np.eye(15))
    sigma2 = float(np.trace(sc) / 15)
    for lam in (1 / (shots * sigma2), 1.0):
        exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots)
        assert exact == pytest.approx(
            _general_r2(j, lam, shots, sc, np.eye(15)), rel=1e-9
        )
        iso = float(task_r2(_spectrum(j), lam, shots, sigma2, 15))
        assert abs(exact - iso) > 1e-3 * abs(exact)


def test_local_targets_break_isotropic_formula() -> None:
    c, p0, j = _frame(_povm(2, 16, 1, 4))
    gs = _stabilizer_states(2)
    weight1 = np.array([sum(x > 0 for x in s) == 1 for s in _strings(2)], float)
    so = np.diag(weight1)
    shots, sigma2 = 4, 1 / 5
    lam = 1 / (shots * sigma2)
    exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots, target_cov=so)
    assert exact == pytest.approx(
        _general_r2(j, lam, shots, sigma2 * np.eye(15), so), rel=1e-9
    )
    iso = float(task_r2(_spectrum(j), lam, shots, sigma2, 15))
    assert abs(exact - iso) > 1e-3 * abs(exact)


def test_nonzero_mean_breaks_second_moment_formula() -> None:
    """With ``E[c] != 0`` the third moment of the records no longer cancels."""
    c, p0, j = _frame(_povm(2, 16, 1, 4))
    base = _stabilizer_states(2)
    zero = _coords(np.diag([1.0, 0, 0, 0]).astype(complex)[None])[0]
    gs = 0.7 * base + 0.3 * zero
    sc = gs.T @ gs / len(gs)  # non-central second moment
    shots, lam = 4, 1.0
    exact = _exact_average(c, p0, gs, _ridge(j, lam, shots), shots)
    general = _general_r2(j, lam, shots, sc, np.eye(15))
    assert abs(exact - general) > 1e-4


# ---------------------------------------------------------------------------
# Monte Carlo with Born shots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,outcomes,rank,seed", [(2, 6, 1, 3), (2, 8, 2, 5)])
@pytest.mark.parametrize("shots", [1, 16])
def test_haar_monte_carlo_with_shots(
    n: int, outcomes: int, rank: int, seed: int, shots: int
) -> None:
    """Haar states and multinomial shots, matched and mismatched ``lambda``."""
    c, p0, j = _frame(_povm(n, outcomes, rank, seed))
    rng = np.random.default_rng(seed + 100)
    d, dim = 2**n, 4**n - 1
    sigma2 = 1 / (d + 1)
    states = 20000
    psi = rng.normal(size=(states, d)) + 1j * rng.normal(size=(states, d))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    g = _coords(np.einsum("si,sj->sij", psi, psi.conj()))
    prob = np.clip(p0 * (1 + g @ c.T), 0, None)
    prob /= prob.sum(axis=1, keepdims=True)
    phi = rng.multinomial(shots, prob) @ c
    for lam in (1 / (shots * sigma2), 1 / shots, 1.0):
        g_hat = phi @ _ridge(j, lam, shots).T
        s = 2 * np.sum(g_hat * g, 1) - np.sum(g_hat**2, 1)
        r2 = s.mean() / (d - 1)
        err = s.std(ddof=1) / np.sqrt(states) / (d - 1)
        theory = float(task_r2(_spectrum(j), lam, shots, sigma2, dim))
        assert abs(r2 - theory) < 4 * err


@pytest.mark.parametrize("shots_lam", [(16, "matched"), (4, "flat")])
def test_pipeline_with_finite_calibration(shots_lam: tuple[int, str]) -> None:
    """#418 Monte Carlo (``J_S``, ``S = 256``) against the exact finite-S value.

    The decoder uses ``J_S`` while the data follow the true ``J``; the matrix
    formula with both is exact, the plug-in ``task_r2(J_S)`` is not.
    """
    shots, kind = shots_lam
    circuit = _small_circuit(11)
    _, _, j = _frame(_circuit_effects(circuit))
    rng = np.random.default_rng(5)
    cal_e = sample_effects(circuit, 256, rng)
    cs = _coords(cal_e)
    j_s = cs.T @ cs / len(cs)
    cal = calibrate(gram(cal_e))
    n, sigma2 = 4, 1 / 17
    lam = 1 / (shots * sigma2) if kind == "matched" else 1 / shots
    s = []
    for _ in range(1500):
        psi = haar_state(n, rng)
        shot_e = sample_effects_for_state(circuit, psi, shots, rng)
        gg, hh = decoder_terms(
            cal,
            cross_gram(cal_e, shot_e),
            gram(shot_e),
            state_scores(cal_e, psi),
            state_scores(shot_e, psi),
            [shots],
            [lam],
        )
        s.append(2 * gg[0, 0] - hh[0, 0])
    arr = np.array(s)
    r2 = arr.mean() / 15
    err = arr.std(ddof=1) / np.sqrt(len(arr)) / 15
    exact = _general_r2(j, lam, shots, sigma2 * np.eye(255), np.eye(255), j_hat=j_s)
    assert abs(r2 - exact) < 4 * err
