"""Tests of the three-phase symmetric cluster circuit (symmetric_cluster)."""

from __future__ import annotations

import numpy as np
import pytest
import stim  # type: ignore[import-untyped]

from QELM.evaluation.symmetric_cluster import (
    GATE,
    MEAS_K,
    MEAS_X,
    bulk_run,
    draw,
    edge_run,
    gate_programs,
    step_program,
    symmetric_gates,
)

CHARGES = [stim.PauliString("X_X"), stim.PauliString("_X_")]


def test_symmetric_group_is_complete_and_exact() -> None:
    gates = symmetric_gates()
    # |Sp(6, 2)| / (63 * 30) symplectic classes, times 16 sign-fixing Paulis.
    assert len(gates) == 1451520 // (63 * 30) * 16 == 12288
    keys = {str(t) for t in gates}
    assert len(keys) == len(gates)
    for t in gates[::97]:
        assert all(t(c) == c for c in CHARGES)
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.integers(len(gates), size=2)
        assert str(gates[a] * gates[b]) in keys


def test_gate_programs_implement_the_tableaux() -> None:
    progs = gate_programs()
    gates = symmetric_gates()
    for j in range(0, len(gates), 41):
        circ = stim.Circuit(progs[j].format(a=0, b=1, c=2))
        assert stim.Tableau.from_circuit(circ) == gates[j]


def test_draw_ranges_and_limits() -> None:
    rng = np.random.default_rng(1)
    c = draw(10, 20, 0.3, 0.3, rng)
    assert c.kind.shape == (200,) and c.T == 20
    assert set(np.unique(c.kind)) == {GATE, MEAS_X, MEAS_K}
    bulk = c.kind != MEAS_X
    assert c.site[bulk].min() >= 1 and c.site[bulk].max() <= 8
    assert c.site[~bulk].min() >= 0 and c.site[~bulk].max() <= 9
    assert np.all(draw(10, 5, 1.0, 0.0, rng).kind == GATE)
    assert np.all(draw(10, 5, 0.0, 1.0, rng).kind == MEAS_X)
    assert np.all(draw(10, 5, 0.0, 0.0, rng).kind == MEAS_K)
    with pytest.raises(ValueError):
        draw(10, 5, 0.7, 0.5, rng)
    with pytest.raises(ValueError):
        draw(3, 5, 0.1, 0.1, rng)


def test_measurement_only_limits() -> None:
    rng = np.random.default_rng(2)
    n = 12
    triv = draw(n, 3 * n, 0.0, 1.0, rng)
    spt = draw(n, 3 * n, 0.0, 0.0, rng)
    # Trivial: both charges read, each tied to both edges; bulk fully read.
    assert edge_run(triv, [3 * n])[0].tolist() == [0, 0, 2]
    assert bulk_run(triv, [3 * n])[0] == 0
    # SPT: nothing of the edges is read; the two edge logical qubits stay.
    assert edge_run(spt, [3 * n])[0].tolist() == [0, 0, 0]
    assert bulk_run(spt, [3 * n])[0] == 2


def test_charges_stay_tied_to_edge_references_with_gates() -> None:
    n = 10
    c = draw(n, 20, 0.4, 0.3, np.random.default_rng(3))
    sim = stim.TableauSimulator(seed=0)
    sim.do_circuit(
        stim.Circuit(
            "H " + " ".join(str(i) for i in range(1, n - 1)) + "\n"
            f"H {n}\nCX {n} 0\nH {n + 1}\nCX {n + 1} {n - 1}\n"
            "CZ " + " ".join(f"{i} {i + 1}" for i in range(n - 1))
        )
    )
    for t in range(c.T):
        sim.do_circuit(stim.Circuit(step_program(c, t)))
    even = "".join("X" if i % 2 == 0 else "_" for i in range(n))
    odd = "".join("X" if i % 2 == 1 else "_" for i in range(n))
    assert abs(sim.peek_observable_expectation(stim.PauliString(even + "XZ"))) == 1
    assert abs(sim.peek_observable_expectation(stim.PauliString(odd + "ZX"))) == 1


def _entropy_bits(rho: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-9]
    return float(-(ev * np.log2(ev)).sum())


@pytest.mark.parametrize("p", [(0.5, 0.2), (0.2, 0.5), (0.9, 0.05)])
def test_bulk_delta_matches_dense_entropy(p: tuple[float, float]) -> None:
    n = 5
    c = draw(n, 4, p[0], p[1], np.random.default_rng(4))
    delta = bulk_run(c, [4], seed=7)[0]
    sim = stim.TableauSimulator(seed=7)
    sim.do_circuit(
        stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
    )
    for t in range(4):
        sim.do_circuit(stim.Circuit(step_program(c, t)))
    psi = sim.state_vector(endian="big").reshape(2**n, 2**n)  # (system, refs)
    rho = psi.T @ psi.conj()
    assert _entropy_bits(rho) == pytest.approx(delta, abs=1e-3)


def test_probes_are_monotone_and_outcome_independent() -> None:
    n = 16
    c = draw(n, 4 * n, 0.4, 0.2, np.random.default_rng(5))
    d0 = bulk_run(c, [n, 2 * n, 4 * n], seed=0)
    d1 = bulk_run(c, [n, 2 * n, 4 * n], seed=11)
    np.testing.assert_array_equal(d0, d1)
    assert np.all(np.diff(d0) <= 0)
    k0 = edge_run(c, [n, 2 * n, 4 * n], seed=0)
    np.testing.assert_array_equal(k0, edge_run(c, [n, 2 * n, 4 * n], seed=3))
    assert np.all(np.diff(k0, axis=0) >= 0)
