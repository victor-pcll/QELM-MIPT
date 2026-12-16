"""The minimal stim script agrees with the project's Clifford Fourier weight (#327)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import stim  # type: ignore[import-untyped]

from QELM.evaluation.effect_mipt import (
    CliffordHalfLayers,
    dense_weight_bits,
    draw_open_half_layers,
    draw_periodic_half_layers,
    fourier_weight,
    sample_kraus,
)
from QELM.models.circuits.clifford import clifford_group_2q
from QELM.models.circuits.stabilizer import clifford_gate_programs

_PATH = Path(__file__).parents[1] / "experiments" / "effect_mipt" / "stim_minimal.py"
_SPEC = importlib.util.spec_from_file_location("stim_minimal", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
stim_minimal = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stim_minimal)


def _to_stim(circuit: CliffordHalfLayers) -> list:
    programs = clifford_gate_programs()
    out = []
    for bonds, ids, sites in zip(
        circuit.bonds, circuit.gates, circuit.measured, strict=True
    ):
        gates = [
            (
                int(a),
                int(b),
                stim.Tableau.from_circuit(stim.Circuit(programs[g].format(a=0, b=1))),
            )
            for (a, b), g in zip(bonds.tolist(), ids.tolist(), strict=True)
        ]
        out.append((gates, [int(j) for j in sites]))
    return out


@pytest.mark.parametrize("n", [6, 12, 24])
@pytest.mark.parametrize("p", [0.1, 0.16, 0.3])
def test_stim_count_matches_dense_weight_bits(n: int, p: float) -> None:
    rng = np.random.default_rng((n, int(100 * p)))
    for _ in range(5):
        circuit = draw_periodic_half_layers(n, p, 2 * n, rng)
        k = int(dense_weight_bits(circuit, [2 * n])[0])
        for seed in range(3):  # three different records m
            assert stim_minimal.stabilizer_count(_to_stim(circuit), n, seed) == k


@pytest.mark.parametrize("n", [4, 6])
def test_stim_count_matches_explicit_fourier_weight(n: int) -> None:
    rng = np.random.default_rng(n)
    group = clifford_group_2q()
    for p in (0.2, 0.5):
        masks = rng.random((3, n)) < p
        circuit = draw_open_half_layers(n, masks, rng)
        k = stim_minimal.stabilizer_count(_to_stim(circuit), n)
        mats = [
            [
                group[g]
                for g in np.concatenate(
                    [circuit.gates[2 * t], circuit.gates[2 * t + 1]]
                )
            ]
            for t in range(len(masks))
        ]
        for _ in range(3):  # three Born-drawn records, explicit 2^N x 2^N Kraus
            w = fourier_weight(sample_kraus(mats, masks, rng)).dense
            assert np.log2(1 + w) == pytest.approx(k, abs=1e-9)


_PATH_IBM = (
    Path(__file__).parents[1] / "experiments" / "effect_mipt" / "ibm_reference_qubit.py"
)
_SPEC_IBM = importlib.util.spec_from_file_location("ibm_reference_qubit", _PATH_IBM)
assert _SPEC_IBM is not None and _SPEC_IBM.loader is not None
ibm = importlib.util.module_from_spec(_SPEC_IBM)
sys.modules["ibm_reference_qubit"] = ibm
_SPEC_IBM.loader.exec_module(ibm)


def test_reference_decoder_replays_the_born_trajectory() -> None:
    rng = np.random.default_rng(7)
    for p in (0.1, 0.3, 0.6):
        circuit = ibm.draw_circuit(5, p, 10, 5, rng)
        for seed in range(4):
            sim = stim.TableauSimulator(seed=seed)
            sim.set_num_qubits(circuit.n + 1)
            sim.h(0)
            sim.cnot(0, 1)
            record = []
            for op in circuit.ops:
                if op[0] == "gate":
                    ibm._apply(sim, op[3], op[1], op[2])
                else:
                    record.append(int(sim.measure(op[1])))
            bloch = sim.peek_bloch(0)
            sign = int(bloch.sign.real)
            expected = ("I", 0) if bloch[0] == 0 else ("_XYZ"[bloch[0]], sign)
            assert ibm.predict(circuit, record) == expected
            # purification does not depend on the record either
            other = ibm.ideal_purified(circuit, 1, seed + 100)
            assert (expected[0] != "I") == (other == 1.0)


def test_reference_score_is_unbiased_for_a_purified_qubit() -> None:
    # R in +Z: basis Z gives 3 * (+1), X and Y give 0; mean over bases is 1.
    scores = [ibm.score_shot(("Z", 1), b, 0) for b in ibm.BASES]
    assert np.mean(scores) == 1.0
    assert ibm.score_shot(None, "Z", 0) == 0.0
    assert ibm.score_shot(("I", 0), "Z", 1) == 0.0
