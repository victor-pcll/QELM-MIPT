"""Tests of :mod:`QELM.evaluation.transition_map`."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import effective_dimension
from QELM.evaluation.transition_map import (
    deficit_bounds,
    deficit_estimate,
    fit_log2_mu_bar,
    mu_bar_model,
    prior_variance,
    ridge_lambda,
    shots_for_lambda,
    trace_deficit,
)

PAULI = [
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.array([[1, 0], [0, -1]]),
]


def pauli_expectations(psi: np.ndarray, n: int) -> np.ndarray:
    """``<psi|P_a|psi>`` for the ``4^n - 1`` non-identity strings."""
    out = []
    for idx in itertools.product(range(4), repeat=n):
        if not any(idx):
            continue
        p = reduce(np.kron, [PAULI[i] for i in idx])
        out.append(np.real(np.vdot(psi, p @ psi)))
    return np.array(out)


def haar_state(n: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def test_pure_state_pauli_sum() -> None:
    rng = np.random.default_rng(0)
    for n in (1, 2, 3):
        c = pauli_expectations(haar_state(n, rng), n)
        assert np.sum(c**2) == pytest.approx(2**n - 1, rel=1e-12)


def test_iid_variance_matches_haar_average() -> None:
    rng = np.random.default_rng(1)
    n = 2
    c2 = np.mean([pauli_expectations(haar_state(n, rng), n) ** 2 for _ in range(3000)],
                 axis=0)  # fmt: skip
    assert np.mean(c2) == pytest.approx(prior_variance(n, "iid"), rel=1e-12)
    # Each string separately, within sampling noise.
    assert np.allclose(c2, 1 / (2**n + 1), atol=0.02)


def test_lambda_of_priors() -> None:
    assert prior_variance(5, "flat") == 1.0
    assert ridge_lambda(10.0, 5, "flat") == pytest.approx(0.1)
    assert ridge_lambda(10.0, 5, "iid") == pytest.approx(3.3)
    lam = np.array([0.1, 1.0, 30.0])
    for prior in ("flat", "iid"):
        k = shots_for_lambda(lam, 6, prior)
        assert np.allclose(ridge_lambda(k, 6, prior), lam)
    with pytest.raises(ValueError):
        prior_variance(3, "gaussian")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ridge_lambda(0.0, 3, "flat")


def test_deficit_limits_and_bounds() -> None:
    rng = np.random.default_rng(2)
    spectra = [np.concatenate([np.ones(3), rng.uniform(0, 1, 40) ** 4])
               for _ in range(5)]  # fmt: skip
    lam = np.logspace(-3, 3, 25)
    eps = trace_deficit(spectra, lam)
    mu_bar = np.mean([np.sum(m**2) for m in spectra]) / np.mean(
        [np.sum(m) for m in spectra]
    )
    lo, hi = deficit_bounds(mu_bar, lam)
    assert np.all(lo <= eps + 1e-12) and np.all(eps <= hi + 1e-12)
    assert np.all(np.diff(eps) < 0)
    assert eps[-1] == pytest.approx(mu_bar / lam[-1], rel=2e-3)
    assert eps[0] > 0.9
    est = deficit_estimate(mu_bar, lam)
    assert est[-1] == pytest.approx(mu_bar / lam[-1], rel=2e-3)
    assert np.all((est > 0) & (est < 1))


def test_deficit_of_projector_is_exact() -> None:
    # Clifford: J is a projector, eps = 1 / (1 + lambda) exactly.
    lam = np.array([0.5, 2.0])
    eps = trace_deficit([np.ones(7)], lam)
    assert np.allclose(eps, 1 / (1 + lam))
    assert np.allclose(eps, deficit_estimate(1.0, lam))
    d = effective_dimension(np.ones(7), lam)
    assert np.allclose(1 - lam * d / 7, eps)


def test_mu_bar_fit() -> None:
    sizes = [4, 6, 8, 10]
    mb = 2.0 ** (0.6 - 0.43 * np.array(sizes))
    a, b = fit_log2_mu_bar(sizes, mb)
    assert (a, b) == pytest.approx((0.6, -0.43))
    assert mu_bar_model(0, 3.0, -1.0) == 1.0
