"""Tests of the depth gain of the Clifford QELM (QELM.evaluation.depth_gain)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation.clifford_ridge import CliffordQELM, draw_circuit, with_mask
from QELM.evaluation.depth_gain import delta_profile, depth_gain, sample
from QELM.evaluation.range_readout import effect_group


def _circuit(n: int, t: int, p: float, seed: int = 0) -> CliffordQELM:
    rng = np.random.default_rng(seed)
    return with_mask(draw_circuit(n, t, rng), rng.random((t, n)), p)


def test_no_measurement_keeps_every_input_hidden() -> None:
    c = _circuit(6, 24, 0.0)
    assert delta_profile(c, [6, 12, 24]).tolist() == [6, 6, 6]


def test_full_measurement_learns_everything() -> None:
    c = _circuit(6, 24, 1.0)
    assert delta_profile(c, [2, 12, 24]).tolist() == [0, 0, 0]


@pytest.mark.parametrize("p", [0.1, 0.2, 0.35])
def test_profile_matches_the_effect_group_of_the_truncated_circuit(p: float) -> None:
    n, t_max = 8, 32
    c = _circuit(n, t_max, p, seed=3)
    depths = [8, 16, 24, 32]
    prof = delta_profile(c, depths)
    for t, d in zip(depths, prof, strict=True):
        trunc = CliffordQELM(gates=c.gates[:t], measured=c.measured[:t])
        assert d == n - effect_group(trunc).shape[0]
    # Delta never increases with the depth.
    assert np.all(np.diff(prof) <= 0)


def test_depths_must_be_even_and_increasing() -> None:
    c = _circuit(4, 16, 0.2)
    with pytest.raises(ValueError):
        delta_profile(c, [3, 8])
    with pytest.raises(ValueError):
        delta_profile(c, [8, 4])
    with pytest.raises(ValueError):
        delta_profile(c, [8, 32])


def test_sample_is_reproducible_and_gain_is_nonnegative() -> None:
    ps, depths = [0.1, 0.16, 0.3], [8, 16]
    a = np.array(
        [sample(8, ps, depths, np.random.default_rng((1, i))) for i in range(20)]
    )
    b = np.array(
        [sample(8, ps, depths, np.random.default_rng((1, i))) for i in range(20)]
    )
    assert np.array_equal(a, b)
    assert a.shape == (20, 3, 2)
    mean, sem = depth_gain(a, 0, 1)
    assert mean.shape == sem.shape == (3,)
    assert np.all(mean >= 0)
    # Circuit by circuit: 2^-Delta(T2) >= 2^-Delta(T1).
    assert np.all(a[..., 1] <= a[..., 0])


def test_far_learnability_limits() -> None:
    from QELM.evaluation.depth_gain import far_learnability
    from QELM.evaluation.weight_spectrum import interval_ranks

    # No measurement: nothing is read.
    assert far_learnability(_circuit(6, 24, 0.0), 0).sum() == 0
    # dist = 0 reads the whole record: the mixed count is the number of
    # strings of G on one site, k(1) of the interval ranks, summed over sites.
    for p in (0.15, 0.3):
        c = _circuit(8, 32, p, seed=5)
        k = far_learnability(c, 0)
        group = effect_group(c)
        assert k[0].sum() == round(8 * interval_ranks(group, 8)[1])
        assert np.all(k[1] >= k[0])
        assert set(np.unique(k)) <= {0, 1}
