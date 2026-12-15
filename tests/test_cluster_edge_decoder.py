"""Tests of the empirical edge-bit decoders of the Z2 x Z2 cluster circuit."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation.cluster_edge_decoder import (
    bayes_learnable,
    gf2_accuracy,
    gf2_solve,
    mt_bits,
    record_layout,
    ridge_accuracy,
    sample_dataset,
    split,
)
from QELM.evaluation.symmetric_cluster import GATE, draw


def _circuit(n: int, p_u: float, p_s: float, seed: int = 0):
    return draw(n, 2 * n, p_u, p_s, np.random.default_rng(seed))


def test_shapes_and_values() -> None:
    c = _circuit(8, 0.2, 0.4)
    d = sample_dataset(c, 50, seed=1)
    n_meas = int(np.sum(c.kind != GATE))
    assert d.M.shape == (50, c.T, 8)
    assert d.bits.shape == (50, n_meas)
    assert set(np.unique(d.M)) <= {-1, 0, 1}
    assert set(np.unique(d.y)) <= {-1, 1}
    step, site, _ = record_layout(c)
    assert np.all(d.M[:, step, site] != 0)
    blank = np.ones((c.T, 8), bool)
    blank[step, site] = False
    assert np.all(d.M[:, blank] == 0)


def test_reproducible_and_balanced() -> None:
    c = _circuit(8, 0.0, 0.5)
    a, b = sample_dataset(c, 400, seed=3), sample_dataset(c, 400, seed=3)
    assert np.array_equal(a.M, b.M) and np.array_equal(a.y, b.y)
    assert abs(a.y.mean()) < 0.2


def test_odd_n_rejected() -> None:
    with pytest.raises(ValueError):
        sample_dataset(_circuit(7, 0.0, 0.5), 10)


def test_all_x_reads_the_charge_as_parity() -> None:
    """At p_s = 1 every odd site is read: y = product of their last X outcomes."""
    c = _circuit(8, 0.0, 1.0)
    d = sample_dataset(c, 200, seed=0)
    assert bayes_learnable(c)
    step, site, _ = record_layout(c)
    last = {}
    for j, s in enumerate(site):
        last[int(s)] = j
    odd = [last[i] for i in range(1, 8, 2)]
    sign = 1 - 2 * d.bits[:, odd].astype(int)
    assert np.array_equal(np.prod(sign, axis=1), d.y)


def test_spt_point_hides_the_charge() -> None:
    """At p_s = 0 (only cluster measurements) the record carries nothing on y."""
    c = _circuit(8, 0.0, 0.0)
    assert not bayes_learnable(c)
    d = sample_dataset(c, 1000, seed=0)
    train = split(1000, 0.8, 0)
    assert abs(gf2_accuracy(d.bits, d.y, train)[1] - 0.5) < 0.1


def test_gf2_reaches_one_where_bayes_learnable() -> None:
    c = _circuit(8, 0.0, 1.0)
    d = sample_dataset(c, 1000, seed=0)
    train = split(1000, 0.8, 0)
    assert gf2_accuracy(d.bits, d.y, train)[1] == 1.0
    assert gf2_accuracy(mt_bits(d.M), d.y, train)[1] == 1.0


def test_ridge_cannot_read_a_high_weight_parity() -> None:
    c = _circuit(8, 0.0, 1.0)
    d = sample_dataset(c, 2000, seed=0)
    train = split(2000, 0.8, 0)
    assert abs(ridge_accuracy(d.M, d.y, train)[1] - 0.5) < 0.06


def test_gf2_solve() -> None:
    rng = np.random.default_rng(0)
    A = rng.integers(0, 2, size=(40, 25)).astype(np.uint8)
    w = rng.integers(0, 2, size=25).astype(np.uint8)
    b = (A.astype(int) @ w % 2).astype(np.uint8)
    sol = gf2_solve(A, b)
    assert sol is not None
    assert np.array_equal(A.astype(int) @ sol % 2, b)
    A2 = np.zeros((2, 1), np.uint8)
    assert gf2_solve(A2, np.array([1, 0], np.uint8)) is None


def test_split_size() -> None:
    m = split(100, 0.8, 0)
    assert m.sum() == 80
