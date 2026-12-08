"""Tests of the mutual learnability I_L(A:B) (QELM.evaluation.mutual_learnability)."""

from __future__ import annotations

import numpy as np
import pytest
import stim  # type: ignore[import-untyped]

from QELM.evaluation.clifford_ridge import draw_circuit, with_mask
from QELM.evaluation.mutual_learnability import (
    antipodal,
    mutual_learnability,
    region_rank,
)
from QELM.evaluation.range_readout import effect_group
from QELM.models.circuits.stabilizer import stabilizer_entropy


def _paulis(n: int, strings: list[str]) -> np.ndarray:
    """``[x | z]`` rows of Pauli strings written as ``"XZI..."``."""
    rows = np.zeros((len(strings), 2 * n), dtype=bool)
    for i, s in enumerate(strings):
        for q, c in enumerate(s):
            rows[i, q] = c in "XY"
            rows[i, n + q] = c in "ZY"
    return rows


def test_product_group_has_no_mutual_learnability() -> None:
    n = 8
    g = _paulis(n, ["I" * q + "Z" + "I" * (n - q - 1) for q in range(n)])
    assert region_rank(g, n, [0, 1, 2]) == 3
    assert mutual_learnability(g, n, [0, 1], [4, 5]) == 0
    assert antipodal(g, n, 2) == 0.0


def test_bell_pair_across_the_ring() -> None:
    n = 8
    g = _paulis(n, ["XIIIXIII", "ZIIIZIII"])
    assert region_rank(g, n, [0]) == 0
    assert region_rank(g, n, [0, 4]) == 2
    assert mutual_learnability(g, n, [0], [4]) == 2
    assert mutual_learnability(g, n, [0], [3]) == 0
    assert region_rank(np.zeros((0, 2 * n), dtype=bool), n, [0, 1]) == 0


def test_equals_mutual_information_of_a_pure_stabilizer_state() -> None:
    n = 10
    for seed in range(5):
        t = stim.Tableau.random(n)
        sim = stim.TableauSimulator()
        sim.do_tableau(t, list(range(n)))
        _, _, z2x, z2z, _, _ = sim.current_inverse_tableau().inverse().to_numpy()
        g = np.concatenate([z2x, z2z], axis=1)
        a, b = [0, 1, 2], [5, 6]
        mi = (
            stabilizer_entropy(g, a)
            + stabilizer_entropy(g, b)
            - stabilizer_entropy(g, a + b)
        )
        assert mutual_learnability(g, n, a, b) == round(mi), seed


def test_effect_group_values_are_bounded() -> None:
    n = 16
    rng = np.random.default_rng(2)
    gates, u = draw_circuit(n, 4 * n, rng), rng.random((4 * n, n))
    for p in (0.0, 0.16, 1.0):
        g = effect_group(with_mask(gates, u, p))
        v = antipodal(g, n, 2)
        assert 0.0 <= v <= 2 * 2
        if p in (0.0, 1.0):
            assert v == 0.0


def test_size_is_checked() -> None:
    g = np.zeros((0, 8), dtype=bool)
    with pytest.raises(ValueError):
        antipodal(g, 4, 3)


def test_quarter_regions_and_informations() -> None:
    from QELM.evaluation.mutual_learnability import informations, quarter_regions

    regs = quarter_regions(8, 7)
    assert [r.tolist() for r in regs[:3]] == [[0, 7], [1, 2], [3, 4]]
    assert regs[6].tolist() == [0, 1, 2, 3, 4, 7]
    with pytest.raises(ValueError):
        quarter_regions(6, 0)
    # Product group: k_X = |X| for every region, so I_2 = I_3 = 0.
    sizes = np.array([2, 2, 2, 4, 4, 4, 6])
    i2, i3 = informations(sizes)
    assert i2 == 0 and i3 == 0


def test_haar_weight_matches_clifford_rank() -> None:
    """For a Clifford circuit simulated densely, log2(1 + W_X) = k_X."""
    from QELM.evaluation.clifford_ridge import clifford_gate_programs
    from QELM.evaluation.mutual_learnability import (
        clifford_quarter_ranks,
        haar_quarter_weights,
    )
    from QELM.models.circuits.stabilizer import periodic_bonds

    n, t_steps = 8, 16
    rng = np.random.default_rng(4)
    c = with_mask(draw_circuit(n, t_steps, rng), rng.random((t_steps, n)), 0.2)
    # Dense Kraus operator of the same circuit with outcomes from stim.
    progs = clifford_gate_programs()
    sim = stim.TableauSimulator(seed=1)
    k = np.eye(2**n, dtype=complex)
    for t in range(t_steps):
        for g, (a, b) in zip(c.gates[t], periodic_bonds(n, t), strict=True):
            u = (
                stim.Circuit(progs[int(g)].format(a=0, b=1))
                .to_tableau()
                .to_unitary_matrix(endian="big")
            )
            kk = k.reshape([2] * n + [2**n])
            kk = np.moveaxis(kk, [a, b], [0, 1]).reshape(4, -1)
            kk = (u @ kk).reshape([2, 2] + [2] * (n - 2) + [2**n])
            k = np.moveaxis(kk, [0, 1], [a, b]).reshape(2**n, 2**n)
            sim.do_circuit(stim.Circuit(progs[int(g)].format(a=a, b=b)))
        for s in np.flatnonzero(c.measured[t]):
            o = int(sim.measure(int(s)))
            kk = k.reshape([2] * n + [2**n])
            kk = np.moveaxis(kk, int(s), 0).copy()
            kk[1 - o] = 0
            k = np.moveaxis(kk, 0, int(s)).reshape(2**n, 2**n)
    w = haar_quarter_weights(k, n, [0, 1])
    kr = clifford_quarter_ranks(effect_group(c), n, [0, 1])
    assert np.allclose(np.log2(1 + w), kr, atol=1e-8)
