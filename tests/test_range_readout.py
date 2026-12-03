"""Tests of the readout of range r (#402)."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.evaluation import range_readout as rr
from QELM.evaluation.clifford_ridge import bit_times
from QELM.evaluation.readout_locality import nullspace_gf2, parity_linear_maps
from QELM.evaluation.weight_spectrum import interval_ranks


def _brute_window(circuit, member: np.ndarray) -> list[int]:
    """``G_W = B (ker A restricted to the bits of W)`` by direct GF(2) algebra."""
    n = circuit.N
    a_map, b_map = parity_linear_maps(circuit)
    steps, sites = bit_times(circuit)
    cols = np.flatnonzero((steps < circuit.T) & member[sites])
    if cols.size == 0:
        return []
    ker = nullspace_gf2(a_map[:, cols])
    strings = (ker.astype(int) @ b_map[:, cols].T.astype(int)) % 2
    return rr.group_ints(strings.astype(bool), n)


@pytest.mark.parametrize(("n", "p", "seed"), [(6, 0.2, 1), (8, 0.1, 2), (8, 0.4, 3)])
def test_window_groups_match_brute_force(n: int, p: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    circuit = rr.draw(n, 2 * n, p, rng)
    members = rr.windows(n, list(range(1, n + 1)))
    code = rr.window_groups(circuit, members)
    for w in range(members.shape[0]):
        mine = rr._as_ints(code[w])
        ref = _brute_window(circuit, members[w])
        assert rr.rank_of(mine) == len(mine)  # independent rows
        assert rr.rank_of(mine) == rr.rank_of(ref) == rr.rank_of(mine + ref)


@pytest.mark.parametrize(("n", "p"), [(8, 0.05), (10, 0.16), (12, 0.5)])
def test_full_window_is_the_effect_group(n: int, p: float) -> None:
    rng = np.random.default_rng(7)
    circuit = rr.draw(n, 4 * n, p, rng)
    group = rr.group_ints(rr.effect_group(circuit), n)
    code = rr.window_groups(circuit, rr.windows(n, [n]))
    for w in range(n):
        mine = rr._as_ints(code[w])
        assert rr.rank_of(mine) == len(group) == rr.rank_of(mine + group)


def test_readout_ranks_nested_and_bounded() -> None:
    n = 12
    rng = np.random.default_rng(11)
    for p in (0.1, 0.2, 0.6):
        s = rr.sample(n, p, 4 * n, list(range(1, n + 1)), rng)
        assert np.all(np.diff(s["readout"]) >= 0)
        assert s["readout"][-1] == s["rank"]
        assert np.all(np.diff(s["input"]) >= 0)
        assert s["input"][n] == s["rank"]


def test_windows_membership() -> None:
    m = rr.windows(6, [2, 6, 9])
    assert m.shape == (18, 6)
    np.testing.assert_array_equal(m[:6].sum(axis=1), 2)
    assert m[5, 5] and m[5, 0]  # periodic
    assert m[6:].all()
    with pytest.raises(ValueError):
        rr.windows(4, [0])


def _paulis(n: int, ops: list[dict[int, str]]) -> np.ndarray:
    g = np.zeros((len(ops), 2 * n), dtype=bool)
    for i, op in enumerate(ops):
        for q, c in op.items():
            g[i, q] = c in "XY"
            g[i, n + q] = c in "ZY"
    return g


def test_input_local_ranks_known_states() -> None:
    n = 8
    product = _paulis(n, [{i: "Z"} for i in range(n)])
    np.testing.assert_array_equal(rr.input_local_ranks(product, n), [0] + [n] * n)
    bell = _paulis(
        n, [{i: c, i + 1: c} for i in range(0, n, 2) for c in "XZ"]
    )  # Bell pairs on (0, 1), (2, 3), ...
    np.testing.assert_array_equal(rr.input_local_ranks(bell, n), [0, 0] + [n] * (n - 1))
    # Bell pairs on the odd bonds (1, 2), ..., (7, 0): the wrap-around counts.
    odd = _paulis(n, [{i: c, (i + 1) % n: c} for i in range(1, n, 2) for c in "XZ"])
    np.testing.assert_array_equal(rr.input_local_ranks(odd, n), [0, 0] + [n] * (n - 1))
    # Gauge counting: N sum_{ell <= r} rho(ell) = dim G^in_r for these states.
    for g in (product, bell, odd):
        pred = rr.predicted_ranks(interval_ranks(g, n))
        np.testing.assert_allclose(
            pred[: n // 2 + 1], rr.input_local_ranks(g, n)[: n // 2 + 1]
        )


def test_sample_is_reproducible() -> None:
    a = rr.sample(8, 0.2, 32, [1, 2, 8], np.random.default_rng(5))
    b = rr.sample(8, 0.2, 32, [1, 2, 8], np.random.default_rng(5))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
