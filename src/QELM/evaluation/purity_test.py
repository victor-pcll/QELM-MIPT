"""Recognising pure from mixed input states with ``K`` shots of a monitored circuit.

Task (state-phase recognition, the QELM version of the purification question):
an input state of the ``N`` qubits is either **Haar-random pure** (label 1) or
**maximally mixed** (label 0). It is sent through one fixed monitored Haar
circuit of :mod:`QELM.evaluation.born_spectrum` (no final readout) ``K`` times,
and only the ``K`` records ``m_1 .. m_K`` are seen. Which class is it?

**A linear readout is blind.** With ``rho = 2^-N (I + sum_a g_a P_a)``, every
first-order feature of the shots is linear in ``g``: ``E[phi | g] = K J g`` with
``phi = sum_j c(m_j)`` and ``c_a(m) = Tr[e_m P_a]`` (#418). Both classes have
``E[g] = 0`` and a distribution symmetric under ``g -> -g`` (Haar states are a
2-design; the mixed state has ``g = 0``), so ``w . phi`` has the same mean, zero,
in both classes, for any ``w``: a linear (ridge) classifier is at chance, at every
``p``, ``N`` and ``K``. The label lives in the second moment of ``g``, the purity.

**Pair statistic.** The weak-signal (locally optimal) test is the U-statistic of
the shot pairs

    S_K = 1 / (K (K - 1)) sum_{i != j} k(m_i, m_j),
    k(m, m') = c(m) . c(m') = 2^N Tr[e_m e_m'] - 1,

a linear readout of the pair features. Since ``E_m[c(m) | g] = J g``,

    E[S_K | g] = g^T J^2 g,   so   E[S_K | mixed] = 0,
    E[S_K | Haar pure] = Tr J^2 / (2^N + 1),

and under the mixed input (independent records, ``E[k(m, m') | m] = 0``)

    Var[S_K | mixed] = 2 Tr J^2 / (K (K - 1)),

because ``E[k(m, m')^2] = sum_{ab} J_ab^2 = Tr J^2``. With the same spread in both
classes (a good approximation while ``K Tr J^2`` is not large compared with
``2^N``), the accuracy of the best threshold is ``Phi(SNR / 2)`` with

    SNR = sqrt(K (K - 1) / 2) sqrt(Tr J^2) / (2^N + 1).

The task is therefore governed by ``Tr J^2``, a collision moment of the Fisher
frame, and **not** by ``Tr J = E[W]``, whose normalised value ``E[2^-Delta]``
carries the Haar transition (#407, #416, #418). ``Tr J^2 <= mu_max Tr J``; for a
complete projective measurement of the input (``J`` a projector of rank
``2^N - 1``) ``Tr J^2 = Tr J = 2^N - 1`` and ``K ~ 2^{N/2}`` shots suffice (the
collision bound).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm


def pair_statistic(shot_gram: np.ndarray, shots: Sequence[int]) -> np.ndarray:
    """``S_K`` of the first ``K`` shots, for each ``K`` of ``shots``.

    Args:
        shot_gram: ``(K_max, K_max)`` matrix ``2^N Tr[e_i e_j] - 1`` of the shots
            of one input (:func:`QELM.evaluation.born_spectrum.gram`).
        shots: Shot counts, each between 2 and ``K_max``.

    Returns:
        ``S_K`` for each ``K``, shape ``(len(shots),)``.

    Raises:
        ValueError: If a shot count is below 2 or above ``K_max``.
    """
    g = np.asarray(shot_gram, dtype=float)
    k_max = g.shape[0]
    off = g - np.diag(np.diag(g))
    # cumulative sums over the leading square blocks
    block = np.cumsum(np.cumsum(off, axis=0), axis=1)
    out = np.empty(len(shots))
    for i, k in enumerate(shots):
        if k < 2 or k > k_max:
            raise ValueError(f"shot counts must be in [2, {k_max}], got {k}.")
        out[i] = block[k - 1, k - 1] / (k * (k - 1))
    return out


def pure_mean(tr_j2: float | np.ndarray, n: int) -> np.ndarray:
    """``E[S_K | Haar pure] = Tr J^2 / (2^N + 1)``."""
    return np.asarray(tr_j2, dtype=float) / (2**n + 1)


def null_std(tr_j2: float | np.ndarray, shots: float | np.ndarray) -> np.ndarray:
    """Spread of ``S_K`` under the mixed input, ``sqrt(2 Tr J^2 / K(K-1))``."""
    k = np.asarray(shots, dtype=float)
    return np.asarray(np.sqrt(2.0 * np.asarray(tr_j2, dtype=float) / (k * (k - 1.0))))


def predicted_accuracy(
    tr_j2: float | np.ndarray, n: int, shots: float | np.ndarray
) -> np.ndarray:
    """Accuracy ``Phi(SNR / 2)`` of the pair test with equal class spreads.

    Args:
        tr_j2: ``Tr J^2`` of the circuit (non-negative; negative estimates are
            clipped at 0).
        n: Number of qubits.
        shots: Number of shots ``K >= 2`` per input.

    Returns:
        The predicted accuracy, broadcast over ``tr_j2`` and ``shots``.
    """
    t2 = np.clip(np.asarray(tr_j2, dtype=float), 0.0, None)
    k = np.asarray(shots, dtype=float)
    snr = np.sqrt(k * (k - 1.0) / 2.0) * np.sqrt(t2) / (2**n + 1)
    return np.asarray(norm.cdf(snr / 2.0))


def shots_for_accuracy(
    tr_j2: float | np.ndarray, n: int, target: float = 0.75
) -> np.ndarray:
    """Smallest (real) ``K`` with :func:`predicted_accuracy` equal to ``target``.

    Solves ``K (K - 1) = 2 (2 Phi^-1(target) (2^N + 1))^2 / Tr J^2``.

    Args:
        tr_j2: ``Tr J^2`` of the circuit, positive.
        n: Number of qubits.
        target: Accuracy in ``(1/2, 1)``.

    Returns:
        ``K`` (``inf`` where ``Tr J^2 <= 0``).
    """
    if not 0.5 < target < 1.0:
        raise ValueError("target must be in (1/2, 1).")
    t2 = np.asarray(tr_j2, dtype=float)
    z = 2.0 * norm.ppf(target) * (2**n + 1)
    with np.errstate(divide="ignore"):
        q = np.where(t2 > 0, 2.0 * z**2 / np.where(t2 > 0, t2, 1.0), np.inf)
    return np.asarray(0.5 + np.sqrt(0.25 + q))


def threshold_accuracy(
    s_mixed: np.ndarray,
    s_pure: np.ndarray,
    rng: np.random.Generator,
    folds: int = 2,
) -> float:
    """Test accuracy of a threshold on ``S_K`` fitted by cross-validation.

    The inputs of each class are split into ``folds`` parts at random; for each
    part the threshold that maximises the balanced accuracy on the other parts
    (``S_K > t`` means pure) is scored on that part. Returns the mean balanced
    test accuracy.

    Args:
        s_mixed: ``S_K`` of the mixed inputs, ``(M0,)``.
        s_pure: ``S_K`` of the pure inputs, ``(M1,)``.
        rng: Random generator of the split.
        folds: Number of folds, at least 2 and at most ``min(M0, M1)``.

    Returns:
        Balanced test accuracy in ``[0, 1]``.
    """
    s0 = np.asarray(s_mixed, dtype=float)
    s1 = np.asarray(s_pure, dtype=float)
    if folds < 2 or folds > min(s0.size, s1.size):
        raise ValueError("folds must be in [2, min(M0, M1)].")
    f0 = rng.permutation(s0.size) % folds
    f1 = rng.permutation(s1.size) % folds
    accs = []
    for f in range(folds):
        t = best_threshold(s0[f0 != f], s1[f1 != f])
        accs.append(0.5 * (np.mean(s0[f0 == f] <= t) + np.mean(s1[f1 == f] > t)))
    return float(np.mean(accs))


def best_threshold(s_mixed: np.ndarray, s_pure: np.ndarray) -> float:
    """Threshold ``t`` maximising the balanced accuracy of ``S > t`` = pure.

    Candidates are the midpoints of the sorted pooled values (and both ends);
    ties are broken by the candidate closest to the middle of the optimal set.
    """
    s0 = np.sort(np.asarray(s_mixed, dtype=float))
    s1 = np.sort(np.asarray(s_pure, dtype=float))
    pooled = np.unique(np.concatenate([s0, s1]))
    cand = np.concatenate(
        [[pooled[0] - 1.0], 0.5 * (pooled[1:] + pooled[:-1]), [pooled[-1] + 1.0]]
    )
    tn = np.searchsorted(s0, cand, side="right") / s0.size
    tp = 1.0 - np.searchsorted(s1, cand, side="right") / s1.size
    acc = 0.5 * (tn + tp)
    best = np.flatnonzero(acc >= acc.max() - 1e-12)
    return float(cand[best[len(best) // 2]])


def gaussian_accuracy(mu0: float, sd0: float, mu1: float, sd1: float) -> float:
    """Best one-sided threshold accuracy between ``N(mu0, sd0)`` and ``N(mu1, sd1)``.

    Equal priors, decision ``x > t`` for class 1 (``mu1 >= mu0`` assumed). The
    threshold is found on a fine grid between the two means.
    """
    if sd0 <= 0 or sd1 <= 0:
        return 1.0 if mu1 > mu0 else 0.5
    lo = min(mu0, mu1) - 6 * max(sd0, sd1)
    hi = max(mu0, mu1) + 6 * max(sd0, sd1)
    t = np.linspace(lo, hi, 4001)
    acc = 0.5 * (norm.cdf((t - mu0) / sd0) + norm.cdf((mu1 - t) / sd1))
    return float(acc.max())
