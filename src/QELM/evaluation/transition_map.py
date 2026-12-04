"""Where the learnability transition is visible: shot budget ``K`` vs prior.

For a linear target with a Gaussian prior ``g ~ N(0, sigma^2)`` on the
``4^N - 1`` Pauli coefficients of the input, ``K`` Born records of a circuit
with Fisher frame ``J`` give the ridge (Wiener) learnability
``d_eff(lambda) = Tr[J (J + lambda)^-1]`` with ``lambda = 1 / (K sigma^2)``
(issue #407). Two priors fix ``sigma^2``:

- ``"flat"``: ``sigma^2 = 1`` on every Pauli string, ``lambda = 1 / K``. It is a
  formal prior: no ensemble of states has it, since a state has
  ``sum_a g_a^2 <= 2^N - 1`` while ``(4^N - 1) sigma^2 = 4^N - 1``.
- ``"iid"``: Haar-random (2-design) pure input states. A pure state has
  ``sum_{a != 0} <P_a>^2 = 2^N - 1`` exactly, spread evenly over the
  ``4^N - 1`` strings by the 2-design, so ``sigma^2 = 1 / (2^N + 1)`` and
  ``lambda = (2^N + 1) / K``.

The prior does not change ``J``: it only sets ``lambda(K)``. The transition of
``Delta`` (Rényi-2) is seen through ``lambda d_eff -> Tr J = E[W]``; how far a
given ``lambda`` is from that limit is the trace deficit

    eps(lambda) = 1 - lambda E[d_eff(lambda)] / E[Tr J],

with the exact bounds (``0 <= J <= 1``, ``mu_bar = E[Tr J^2] / E[Tr J]``)

    mu_bar / (1 + lambda) <= eps(lambda) <= mu_bar / lambda.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from QELM.evaluation.born_spectrum import effective_dimension

Prior = Literal["flat", "iid"]
PRIORS: tuple[Prior, ...] = ("flat", "iid")


def prior_variance(n: int, prior: Prior) -> float:
    """Variance ``sigma^2`` per Pauli coefficient of the input prior.

    Args:
        n: Number of qubits.
        prior: ``"flat"`` (``sigma^2 = 1``) or ``"iid"`` (Haar pure states,
            ``sigma^2 = 1 / (2^N + 1)``).

    Returns:
        ``sigma^2``.

    Raises:
        ValueError: For an unknown prior or ``n < 1``.
    """
    if n < 1:
        raise ValueError("n must be at least 1.")
    if prior == "flat":
        return 1.0
    if prior == "iid":
        return 1.0 / (2.0**n + 1.0)
    raise ValueError(f"unknown prior {prior!r}.")


def ridge_lambda(shots: float | np.ndarray, n: int, prior: Prior) -> float | np.ndarray:
    """``lambda = 1 / (K sigma^2)`` for ``K`` shots under ``prior``."""
    k = np.asarray(shots, dtype=float)
    if np.any(k <= 0):
        raise ValueError("shots must be positive.")
    out = 1.0 / (k * prior_variance(n, prior))
    return float(out) if out.ndim == 0 else out


def shots_for_lambda(
    lam: float | np.ndarray, n: int, prior: Prior
) -> float | np.ndarray:
    """Inverse of :func:`ridge_lambda`: ``K = 1 / (lambda sigma^2)``."""
    lam_arr = np.asarray(lam, dtype=float)
    if np.any(lam_arr <= 0):
        raise ValueError("lambda must be positive.")
    out = 1.0 / (lam_arr * prior_variance(n, prior))
    return float(out) if out.ndim == 0 else out


def trace_deficit(
    spectra: Sequence[np.ndarray], lam: float | Sequence[float] | np.ndarray
) -> np.ndarray:
    """Circuit-averaged deficit ``1 - lambda E[d_eff(lambda)] / E[Tr J]``.

    Args:
        spectra: Eigenvalues of ``J``, one array per circuit.
        lam: One or several positive ``lambda``.

    Returns:
        ``eps`` with the shape of ``lam``; 0 when ``lambda d_eff = Tr J``
        (Rényi-2 limit), 1 when ``lambda d_eff = 0``.
    """
    lam_arr = np.asarray(lam, dtype=float)
    tr = float(np.mean([np.sum(m) for m in spectra]))
    if tr <= 0:
        raise ValueError("Tr J must be positive.")
    d = np.mean([effective_dimension(np.asarray(m), lam_arr) for m in spectra], axis=0)
    return np.asarray(1.0 - lam_arr * d / tr)


def deficit_bounds(
    mu_bar: float | np.ndarray, lam: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact bounds ``(mu_bar / (1 + lambda), min(1, mu_bar / lambda))`` on ``eps``.

    The lower bound uses ``mu_max <= 1`` (``J <= 1``, issue #413).
    """
    mb = np.asarray(mu_bar, dtype=float)
    lam_arr = np.asarray(lam, dtype=float)
    if np.any(lam_arr <= 0):
        raise ValueError("lambda must be positive.")
    return mb / (1.0 + lam_arr), np.minimum(1.0, mb / lam_arr)


def deficit_estimate(mu_bar: float | np.ndarray, lam: float | np.ndarray) -> np.ndarray:
    """``mu_bar / (lambda + mu_bar)``: ``eps`` of a spectrum with all ``mu = mu_bar``.

    Exact for ``lambda >> mu_bar`` (it tends to ``mu_bar / lambda``) and always
    inside ``[0, 1]``; used to draw the map between measured sizes.
    """
    mb = np.asarray(mu_bar, dtype=float)
    lam_arr = np.asarray(lam, dtype=float)
    return np.asarray(mb / (lam_arr + mb))


def fit_log2_mu_bar(
    sizes: Sequence[int], mu_bar: Sequence[float]
) -> tuple[float, float]:
    """Least-squares ``log2 mu_bar = a + b N``; returns ``(a, b)``."""
    b, a = np.polyfit(np.asarray(sizes, float), np.log2(np.asarray(mu_bar)), 1)
    return float(a), float(b)


def mu_bar_model(n: float | np.ndarray, a: float, b: float) -> np.ndarray:
    """``2^(a + b N)``, capped at 1 (``mu_bar <= mu_max <= 1``)."""
    return np.minimum(1.0, 2.0 ** (a + b * np.asarray(n, dtype=float)))
