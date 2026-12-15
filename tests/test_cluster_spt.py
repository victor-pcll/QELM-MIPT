"""Tests of the edge probes of the cluster MIPT (QELM.evaluation.cluster_spt)."""

from __future__ import annotations

import numpy as np
import pytest
import stim  # type: ignore[import-untyped]

from QELM.evaluation.cluster_spt import (
    ClusterCircuit,
    depth_gain,
    edge_ranks,
    edge_ranks_of,
    edge_scores,
    i2_annealed,
    i2_quenched,
    init_program,
    reference_group,
    step_program,
    with_p,
)


def _sim(
    n: int, start: str, x_mask: np.ndarray, seed: int = 0
) -> stim.TableauSimulator:
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(stim.Circuit(init_program(n, start)))
    for row in x_mask:
        sim.do_circuit(stim.Circuit(step_program(row)))
    return sim


def _bell(n: int) -> str:
    return f"H {n}\nCX {n} 0\nH {n + 1}\nCX {n + 1} {n - 1}"


def _entropy_bits(rho: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-10]
    return float(-(ev * np.log2(ev)).sum())


def _dense_ranks(sim: stim.TableauSimulator, n: int) -> np.ndarray:
    """``k_X = |X| - S_X`` from the state vector (independent of the GF(2) code)."""
    psi = sim.state_vector(endian="big").reshape([2] * (n + 2))
    m = np.moveaxis(psi, [n, n + 1], [0, 1]).reshape(4, -1)
    rho = m @ m.conj().T  # refs (R_L, R_R), R_L most significant
    r4 = rho.reshape(2, 2, 2, 2)
    rho_l = np.einsum("ajbj->ab", r4)
    rho_r = np.einsum("jajb->ab", r4)
    s = [_entropy_bits(rho_l), _entropy_bits(rho_r), _entropy_bits(rho)]
    return np.array([1 - s[0], 1 - s[1], 2 - s[2]])


def test_step_program_measures_commuting_sublattices() -> None:
    row = np.array([True, False, False, True, False, True])
    prog = step_program(row)
    assert prog.splitlines() == [
        "MX 0",
        "MPP Z1*X2*Z3 Z3*X4*Z5",
        "MX 3 5",
        "MPP Z0*X1*Z2",
    ]
    # Edge sites without X: nothing measured there.
    assert "X5" not in step_program(np.zeros(6, dtype=bool))
    with pytest.raises(ValueError):
        step_program(np.zeros(3, dtype=bool))


def test_cluster_start_is_the_spt_fixed_point_with_edge_inputs() -> None:
    n = 8
    sim = _sim(n, "cluster", np.zeros((0, n), dtype=bool))
    for i in range(1, n - 1):
        k = stim.PauliString(n + 2)
        k[i - 1], k[i], k[i + 1] = "Z", "X", "Z"
        assert sim.peek_observable_expectation(k) == 1
    # Edge logical operators carry the input: Z_0 Z_RL and X_0 Z_1 X_RL.
    zl = stim.PauliString("Z" + "_" * (n - 1) + "Z_")
    xl = stim.PauliString("XZ" + "_" * (n - 2) + "X_")
    assert sim.peek_observable_expectation(zl) == 1
    assert sim.peek_observable_expectation(xl) == 1
    assert edge_ranks_of(reference_group(sim, n)).tolist() == [0, 0, 0]


@pytest.mark.parametrize("start", ["cluster", "plus", "reset"])
@pytest.mark.parametrize("n", [4, 5, 6])
def test_ranks_match_dense_entropies(start: str, n: int) -> None:
    rng = np.random.default_rng((n, 445))
    for p in [0.2, 0.5, 0.8]:
        u = rng.random((6, n))
        c = with_p(u, p)
        burn = 2 if start == "reset" else 0
        for seed in range(3):
            k = edge_ranks(c, [1, 2, 6 - burn], start=start, burn=burn, seed=seed)
            sim = stim.TableauSimulator(seed=seed)
            sim.do_circuit(stim.Circuit(init_program(n, start)))
            for t in range(6):
                if start == "reset" and t == burn:
                    sim.do_circuit(stim.Circuit(f"R 0 {n - 1}\n" + _bell(n)))
                sim.do_circuit(stim.Circuit(step_program(c.x_mask[t])))
            np.testing.assert_allclose(_dense_ranks(sim, n), k[-1], atol=1e-4)


def test_ranks_do_not_depend_on_outcomes() -> None:
    n = 12
    c = with_p(np.random.default_rng(1).random((24, n)), 0.45)
    a = edge_ranks(c, [6, 12, 24], seed=0)
    b = edge_ranks(c, [6, 12, 24], seed=99)
    np.testing.assert_array_equal(a, b)


def test_ranks_never_decrease_with_depth() -> None:
    n = 16
    rng = np.random.default_rng(2)
    for p in [0.4, 0.5, 0.6]:
        k = edge_ranks(with_p(rng.random((64, n)), p), [8, 16, 32, 64])
        assert np.all(np.diff(k, axis=0) >= 0)


def test_limits_of_the_phases() -> None:
    n = 10
    every_x = ClusterCircuit(x_mask=np.ones((2, n), dtype=bool))
    no_x = ClusterCircuit(x_mask=np.zeros((20, n), dtype=bool))
    # Trivial limit: the record reads the two Z2 charges. From the cluster
    # start each is tied to one string of both references (I_2 = 2 bits);
    # from the product start each edge is read alone.
    assert edge_ranks(every_x, [2], "cluster").tolist() == [[0, 0, 2]]
    assert edge_ranks(every_x, [2], "plus").tolist() == [[1, 1, 2]]
    # SPT limit: the edge logical operators commute with every K_i.
    assert edge_ranks(no_x, [20], "cluster").tolist() == [[0, 0, 0]]
    assert edge_ranks(no_x, [20], "plus").tolist() == [[0, 0, 0]]


def test_symmetry_charges_stay_tied_to_the_references() -> None:
    n = 10
    rng = np.random.default_rng(3)
    c = with_p(rng.random((30, n)), 0.5)
    sim = _sim(n, "cluster", c.x_mask)
    # P_even X_RL Z_RR and P_odd Z_RL X_RR commute with every measurement.
    even = "".join("X" if i % 2 == 0 else "_" for i in range(n))
    odd = "".join("X" if i % 2 == 1 else "_" for i in range(n))
    assert abs(sim.peek_observable_expectation(stim.PauliString(even + "XZ"))) == 1
    assert abs(sim.peek_observable_expectation(stim.PauliString(odd + "ZX"))) == 1


def test_scores_and_informations() -> None:
    k = np.array([[0, 0, 2], [1, 1, 2], [0, 0, 0], [1, 0, 1]])
    np.testing.assert_allclose(i2_quenched(k), [2, 0, 0, 0])
    w = (2.0**k - 1).mean(axis=0)
    np.testing.assert_allclose(edge_scores(k), w / [3, 3, 15])
    kt = np.log2(1 + w)
    assert i2_annealed(k) == pytest.approx(kt[2] - kt[0] - kt[1])
    g, sem = depth_gain(np.array([2, 2, 1, 0]), np.array([0, 2, 1, 0]))
    assert g == pytest.approx(0.75 / 4)
    assert sem > 0


def test_bad_arguments() -> None:
    c = with_p(np.zeros((4, 6)), 0.5)
    with pytest.raises(ValueError):
        edge_ranks(c, [8])
    with pytest.raises(ValueError):
        edge_ranks(c, [2], start="plus", burn=1)
    with pytest.raises(ValueError):
        init_program(6, "nope")
