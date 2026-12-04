"""Learnability of synthetic linear tasks with a fixed-``lambda`` ridge (issue #418).

Setting of :mod:`QELM.evaluation.born_spectrum` (periodic Haar brickwork, a
``Z`` measurement of each site with probability ``p`` after every half-layer,
no final readout). An input state is ``rho = 2^-N (I + sum_a g_a P_a)``, ``a``
over the ``D = 4^N - 1`` non-identity Pauli strings, and a record ``m`` with
normalised effect ``e_m`` has the score vector ``c_a(m) = Tr[e_m P_a]``.

**Task.** A synthetic target is ``f(rho) = sum_a o_a g_a = Tr[O rho]`` with
Gaussian Pauli coefficients ``o ~ N(0, I_D)`` (a "flat" target).

**Decoder.** With ``K`` shots ``m_1, ..., m_K`` of the same input, the summed
score ``phi = sum_j c(m_j)`` has ``E[phi | g] = K J g`` (exactly: the Born
probability ``Tr[E_m rho]`` is linear in ``g``), with ``J = E_0[c c^T]`` the
frame of :mod:`QELM.evaluation.born_spectrum`. The ridge decoder with a fixed
``lambda`` is

    g_hat = (J_S + lambda)^-1 phi / K,     f_hat = o . g_hat,

with ``J_S`` the frame estimated on ``S`` calibration records of the
maximally mixed input.

**Exact mean R^2.** For any input prior with ``E[g] = 0`` and
``E[g g^T] = sigma^2 I`` (Haar-random pure states: ``sigma^2 = 1/(2^N + 1)``,
a 2-design), only second moments enter:
``E[phi g^T] = K sigma^2 J`` and ``E[phi phi^T] = K J + K (K - 1) sigma^2 J^2``
(no Gaussian approximation of the likelihood). Averaged over flat targets
``o``, the test ``R^2 = 1 - E[(f - f_hat)^2] / E[f^2]`` of the decoder with
``J_S = J`` is

    R^2 = (1/D) sum_k [ 2 mu_k / (mu_k + lambda)
                        - (mu_k / (K sigma^2) + (1 - 1/K) mu_k^2) / (mu_k + lambda)^2 ],

``mu_k`` the eigenvalues of ``J``. At the matched ``lambda = 1 / (K sigma^2)``
this is ``[d_eff(lambda) + Tr J^2 (J + lambda)^-2 / K] / D``: the Wiener value of
#407 plus a ``1/K`` term. The two priors of #416 set ``lambda(K)``: ``1/K``
(flat, ``sigma^2 = 1``, a formal prior no ensemble of states has) and
``(2^N + 1)/K`` (i.i.d. Haar states).

**Normalised learnability.** ``Y = R^2 / R^2_pure`` with
``R^2_pure = K sigma^2 (2^N - 1) / D``, the shot-starved (``lambda >> mu``)
``R^2`` of a circuit whose every record is a pure effect (``W = 2^N - 1``,
``Delta = 0``). At the matched ``lambda``, ``Y = lambda D R^2 / (2^N - 1)``,
which tends to ``E[W] / (2^N - 1)`` as ``lambda -> infinity`` (#407, #416).

**Monte Carlo estimator.** For a pure input ``|psi>``, the flat-target average
needs only ``|g|^2 = 2^N - 1`` and the unbiased per-state quantity
``s = 2 g_hat . g - |g_hat|^2`` (``E_o[(f - f_hat)^2] = |g|^2 - s``), so
``R^2 = E[s] / (2^N - 1)``. All inner products are traces of effects:
``c(m) . c(m') = 2^N Tr[e_m e_m'] - 1`` and ``c(m) . g = 2^N <psi|e_m|psi> - 1``;
``(J_S + lambda)^-1`` acts through the ``S x S`` calibration Gram matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.models.circuits.stabilizer import periodic_bonds

# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------


def task_r2(
    mu: np.ndarray,
    lam: float | Sequence[float] | np.ndarray,
    shots: float | Sequence[float] | np.ndarray,
    sigma2: float,
    dim: int,
) -> np.ndarray:
    """Exact flat-target mean ``R^2`` of the decoder ``(J + lambda)^-1 phi / K``.

    Args:
        mu: Eigenvalues of ``J`` (zeros may be omitted).
        lam: Ridge ``lambda > 0`` (broadcast with ``shots``).
        shots: Number of shots ``K >= 1`` per input.
        sigma2: Prior variance per Pauli coefficient of the inputs.
        dim: ``D = 4^N - 1``.

    Returns:
        ``R^2`` with the broadcast shape of ``lam`` and ``shots``.

    Raises:
        ValueError: For ``lambda <= 0``, ``K < 1`` or ``sigma2 <= 0``.
    """
    lam_arr, k_arr = np.broadcast_arrays(
        np.asarray(lam, dtype=float), np.asarray(shots, dtype=float)
    )
    if np.any(lam_arr <= 0) or np.any(k_arr < 1) or sigma2 <= 0:
        raise ValueError("need lambda > 0, shots >= 1 and sigma2 > 0.")
    m = np.asarray(mu, dtype=float).reshape(-1)
    lam_f = lam_arr.reshape(-1, 1)
    k_f = k_arr.reshape(-1, 1)
    den = m + lam_f
    term = 2 * m / den - (m / (k_f * sigma2) + (1 - 1 / k_f) * m**2) / den**2
    return np.asarray(np.sum(term, axis=1).reshape(lam_arr.shape) / dim)


def task_r2_matched(
    mu: np.ndarray,
    shots: float | Sequence[float] | np.ndarray,
    sigma2: float,
    dim: int,
) -> np.ndarray:
    """:func:`task_r2` at ``lambda = 1 / (K sigma^2)``.

    Equal to ``[d_eff(lambda) + Tr J^2 (J + lambda)^-2 / K] / D``.
    """
    k = np.asarray(shots, dtype=float)
    return task_r2(mu, 1.0 / (k * sigma2), k, sigma2, dim)


def pure_r2(n: int, shots: float | np.ndarray, sigma2: float) -> np.ndarray:
    """``R^2_pure = K sigma^2 (2^N - 1) / (4^N - 1)``.

    The shot-starved (``lambda >> mu``) ``R^2`` when every record is pure.
    """
    return np.asarray(np.asarray(shots, float) * sigma2 * (2.0**n - 1) / (4.0**n - 1))


def one_shot_y(weights: np.ndarray, n: int) -> tuple[float, float]:
    """Normalised one-shot learnability from Born samples of ``W`` (issue #422).

    With one shot per input and the matched i.i.d. ridge,
    ``lambda = 2^N + 1``, the normalised learnability is

        Y = lambda D R^2 / (2^N - 1)
          = [Tr J - sum_k mu_k^3 / (mu_k + lambda)^2] / (2^N - 1),

    and ``Tr J = E_0[W]`` with ``W(m) = 2^N Tr[e_m^2] - 1 = 2^(N - Delta_2(m)) - 1``
    for records drawn with the Born rule of the maximally mixed input.
    The second term is at most ``Tr J^2 / lambda^2`` (``0 <= J <= 1``,
    :func:`one_shot_bias_bound`), so ``Y`` is the sample mean of
    ``W / (2^N - 1)`` up to that bias.

    Args:
        weights: Samples of ``W(m)``, one per (circuit, record).
        n: Number of qubits.

    Returns:
        ``(mean, standard error)`` of ``W / (2^N - 1)``.

    Raises:
        ValueError: With fewer than two samples.
    """
    w = np.asarray(weights, dtype=float).reshape(-1) / (2.0**n - 1)
    if w.size < 2:
        raise ValueError("need at least two samples of W.")
    return float(w.mean()), float(w.std(ddof=1) / np.sqrt(w.size))


def one_shot_bias_bound(mu_bar: float, n: int) -> float:
    """Upper bound on the relative bias of :func:`one_shot_y`.

    ``0 <= E[W] / (2^N - 1) - Y <= Tr J^2 / (lambda^2 (2^N - 1))``, i.e. a
    relative bias at most ``mu_bar / lambda^2`` with
    ``mu_bar = Tr J^2 / Tr J`` and ``lambda = 2^N + 1``.
    """
    return float(mu_bar / (2.0**n + 1) ** 2)


def target_spread(
    mu: np.ndarray, lam: float, shots: float, sigma2: float, dim: int
) -> float:
    """Standard deviation over flat targets ``o`` of the per-target ``R^2(o)``.

    ``R^2(o) = o^T M o / |o|^2`` with ``M`` diagonal in the eigenbasis of ``J``,
    ``m_k = [2 mu_k / (mu_k + lambda) - (mu_k / (K sigma^2) + (1 - 1/K) mu_k^2)
    / (mu_k + lambda)^2]`` and 0 on the kernel; for ``o`` isotropic Gaussian in
    ``D`` dimensions, ``Var = 2 (Tr M^2 / D - (Tr M / D)^2) / (D + 2)``.
    """
    m = np.asarray(mu, dtype=float)
    den = m + lam
    mk = 2 * m / den - (m / (shots * sigma2) + (1 - 1 / shots) * m**2) / den**2
    mean = np.sum(mk) / dim
    second = np.sum(mk**2) / dim
    return float(np.sqrt(max(0.0, 2 * (second - mean**2) / (dim + 2))))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def haar_state(n: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random pure state of ``n`` qubits (qubit 0 the most significant bit)."""
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return np.asarray(psi / np.linalg.norm(psi))


def sample_effects_for_state(
    circuit: HaarCircuit,
    psi: np.ndarray,
    shots: int,
    rng: np.random.Generator,
    batch: int = 64,
    dtype: type = np.complex128,
) -> np.ndarray:
    """Draw records of ``circuit`` with the Born rule of the input ``|psi>``.

    The Kraus operator of the record and the state ``K |psi>`` are evolved
    together (the state as one more column); the outcome of each measured
    site is drawn from the state, each part is renormalised separately.

    Args:
        circuit: The circuit.
        psi: Input state, ``2^N`` amplitudes (normalised inside).
        shots: Number ``K`` of records.
        rng: Random generator of the outcomes.
        batch: Records evolved together.
        dtype: Complex type of the Kraus operators.

    Returns:
        ``e``, shape ``(K, 2^N, 2^N)``: normalised effects ``E_m / Tr E_m``.
    """
    n = circuit.n
    dim = 2**n
    psi = np.asarray(psi, dtype=np.complex128)
    if psi.shape != (dim,):
        raise ValueError(f"psi must have {dim} amplitudes.")
    psi = psi / np.linalg.norm(psi)
    out = np.empty((shots, dim, dim), dtype=dtype)
    for start in range(0, shots, batch):
        b = min(batch, shots - start)
        k = _evolve_with_state(circuit, psi, b, rng, dtype)
        e = np.matmul(k.conj().transpose(0, 2, 1), k)
        tr = np.einsum("bii->b", e).real
        out[start : start + b] = e / tr[:, None, None]
    return out


def _evolve_with_state(
    circuit: HaarCircuit,
    psi: np.ndarray,
    batch: int,
    rng: np.random.Generator,
    dtype: type,
) -> np.ndarray:
    """Kraus operators ``(batch, dim_out, dim_in)`` of records drawn from ``|psi>``.

    Same layout as :func:`QELM.evaluation.born_spectrum._evolve`, with
    ``dim_in + 1`` columns, the last one being ``K |psi>``.
    """
    n = circuit.n
    dim = 2**n
    cols = dim + 1
    k = np.zeros((dim, cols, batch), dtype=dtype)
    k[np.arange(dim), np.arange(dim), :] = 1.0 / np.sqrt(dim)
    k[:, dim, :] = psi.astype(dtype)[:, None]
    for t in range(circuit.depth):
        for (a, b), gate in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
            g: np.ndarray = gate.astype(dtype)
            if b == a + 1:
                k = np.matmul(g, k.reshape(2**a, 4, -1)).reshape(dim, cols, batch)
            else:  # the bond (n - 1, 0): gate basis |q_{n-1} q_0>
                v = k.reshape(2, 2 ** (n - 2), 2, -1).transpose(0, 2, 1, 3)
                g_ba = g.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                w = np.matmul(g_ba, v.reshape(4, -1)).reshape(2, 2, 2 ** (n - 2), -1)
                k = np.ascontiguousarray(w.transpose(0, 2, 1, 3)).reshape(
                    dim, cols, batch
                )
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            v = k.reshape(2**site, 2, 2 ** (n - site - 1), cols, batch)
            # Norms of both branches are computed directly (not as 1 - p), so
            # that single precision cannot turn a vanishing branch into a
            # huge rescaling.
            p_state = [_norm2(v[:, o, :, dim]) for o in (0, 1)]
            p_mix = [_norm2(v[:, o, :, :dim]) for o in (0, 1)]
            total = np.maximum(p_state[0] + p_state[1], 1e-300)
            one = rng.random(batch) * total >= p_state[0]
            # An outcome whose Kraus branch vanishes has probability 0 for every
            # input; only rounding can draw it, so it is replaced by the other.
            one = np.where(p_mix[1] > 0, one, False)
            one = np.where(p_mix[0] > 0, one, True)
            for o, keep in ((0, ~one), (1, one)):
                scale_k = np.where(
                    keep, 1.0 / np.sqrt(np.maximum(p_mix[o], 1e-300)), 0.0
                )
                scale_s = np.where(
                    keep, 1.0 / np.sqrt(np.maximum(p_state[o], 1e-300)), 0.0
                )
                v[:, o, :, :dim] *= scale_k.astype(v.real.dtype)
                v[:, o, :, dim] *= scale_s.astype(v.real.dtype)
    return np.ascontiguousarray(np.moveaxis(k[:, :dim, :], 2, 0))


def _norm2(x: np.ndarray) -> np.ndarray:
    """Squared norm over every axis but the last (the batch), in double precision."""
    y = x.reshape(-1, x.shape[-1])
    return np.asarray(np.einsum("ib,ib->b", y.conj(), y).real.astype(np.float64))


def cross_gram(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``c(m_s) . c(m'_t) = 2^N Tr[a_s b_t] - 1`` for two stacks of effects."""
    dim = a.shape[1]
    x = a.reshape(a.shape[0], -1).astype(np.complex128)
    y = b.reshape(b.shape[0], -1).astype(np.complex128)
    # Tr[a b] = sum_ij a_ij b_ji = sum_ij a_ij conj(b_ij) for Hermitian b.
    return np.asarray(dim * (x @ y.conj().T).real - 1.0)


def state_scores(effects: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """``c(m_s) . g = 2^N <psi|e_s|psi> - 1`` for each effect."""
    dim = effects.shape[1]
    psi = np.asarray(psi, dtype=np.complex128)
    val = np.einsum("i,sij,j->s", psi.conj(), effects.astype(np.complex128), psi).real
    return np.asarray(dim * val - 1.0)


@dataclass(frozen=True)
class Calibration:
    """Eigen-decomposition of the calibration Gram matrix ``G = C C^T``.

    Attributes:
        records: Number ``S`` of calibration records.
        mu: Non-zero eigenvalues of ``J_S = C^T C / S`` (kept: ``> tol``).
        u: Matching eigenvectors of ``G``, shape ``(S, r)``.
        gamma: Matching eigenvalues of ``G`` (``S mu``).
    """

    records: int
    mu: np.ndarray
    u: np.ndarray
    gamma: np.ndarray


def calibrate(g: np.ndarray, tol: float = 1e-10) -> Calibration:
    """:class:`Calibration` from a Gram matrix of :func:`born_spectrum.gram`."""
    s = g.shape[0]
    gamma, u = np.linalg.eigh(g)
    keep = gamma > tol * max(1.0, float(gamma.max()))
    return Calibration(records=s, mu=gamma[keep] / s, u=u[:, keep], gamma=gamma[keep])


def decoder_terms(
    cal: Calibration,
    cross: np.ndarray,
    shot_gram: np.ndarray,
    cal_scores: np.ndarray,
    shot_scores: np.ndarray,
    shots: Sequence[int],
    lambdas: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``g_hat . g`` and ``|g_hat|^2`` of one input for nested shot counts.

    Uses the first ``K`` shots for each ``K`` of ``shots``. With
    ``x . v_k = (u_k . C x) / sqrt(gamma_k)`` and ``P_perp`` the kernel of
    ``J_S``,
    ``x^T (J_S + lambda)^-q y = x . y / lambda^q
    + sum_k (x . v_k)(y . v_k) [(mu_k + lambda)^-q - lambda^-q]``.

    Args:
        cal: Calibration of ``J_S``.
        cross: ``(S, K_max)`` matrix ``c(m_s) . c(m'_j)`` (calibration, shots).
        shot_gram: ``(K_max, K_max)`` matrix ``c(m'_i) . c(m'_j)``.
        cal_scores: ``(S,)`` vector ``c(m_s) . g``.
        shot_scores: ``(K_max,)`` vector ``c(m'_j) . g``.
        shots: Increasing shot counts ``K <= K_max``.
        lambdas: Ridge values.

    Returns:
        ``(gg, hh)``, each ``(len(shots), len(lambdas))``: ``g_hat . g`` and
        ``|g_hat|^2``.
    """
    lam = np.asarray(lambdas, dtype=float).reshape(1, -1)
    sq = np.sqrt(cal.gamma)
    # projections on v_k of g and of the cumulative phi
    pg = (cal.u.T @ cal_scores) / sq  # (r,)
    cum = np.cumsum(cross, axis=1)  # C phi_K for K = 1..K_max, (S, K_max)
    gg = np.empty((len(shots), lam.shape[1]))
    hh = np.empty_like(gg)
    phig_all = np.cumsum(shot_scores)
    for i, kk in enumerate(shots):
        pphi = (cal.u.T @ cum[:, kk - 1]) / sq  # (r,)
        phig = phig_all[kk - 1]
        phi2 = float(np.sum(shot_gram[:kk, :kk]))
        mu = cal.mu.reshape(-1, 1)
        d1 = 1.0 / (mu + lam) - 1.0 / lam
        d2 = 1.0 / (mu + lam) ** 2 - 1.0 / lam**2
        x1 = phig / lam + (pphi * pg) @ d1
        x2 = phi2 / lam**2 + (pphi**2) @ d2
        gg[i] = (x1 / kk).ravel()
        hh[i] = (x2 / kk**2).ravel()
    return gg, hh
