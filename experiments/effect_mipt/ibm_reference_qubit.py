"""Clifford reference-qubit probe on IBM hardware, decoded with stim.

Why not ``W(m)`` directly: for a Clifford circuit, ``log2(1 + W(m)) = k`` is
fixed by the gates and the measured sites (``stim_minimal.py``); the
outcomes a chip returns do not enter it, so running the chip adds nothing to
the noiseless value. What hardware can measure is a quantity whose estimator
uses the outcomes. The standard one (Gullans & Huse, PRX 10, 041020 (2020);
Noel et al., Nat. Phys. 18, 760 (2022)) is the reference qubit, the
one-qubit version of the same quantity (Figure 6 of the README, #325).

Protocol, one shot:

1. A reference qubit ``R`` makes a Bell pair with system site 0.
2. ``scramble`` unmeasured half-layers of random two-qubit Cliffords
   (open brickwork), then ``half_layers`` measured half-layers: after each,
   every site is measured in ``Z`` with probability ``p`` (mid-circuit).
3. ``R`` is measured in a basis ``B`` in ``{X, Y, Z}``.

Decoding, classically, per shot: stim replays the same circuit with the
mid-circuit outcomes forced to the ones the chip returned
(``postselect_z``) and reads the Bloch vector of ``R`` (``peek_bloch``):
either ``+-P`` (the record purified ``R``; then ``P`` is known) or ``I``
(``R`` still maximally mixed). The score of a shot is ``s b`` if
``P = B`` (``s`` the predicted sign, ``b = +-1`` the outcome), times 3, and ``0``
otherwise (``R`` mixed, ``P != B``, or a record that is impossible for the
noiseless circuit). ``B`` is uniform, so noiselessly the mean score is the
purified fraction ``1 - <S_R>``; noise lowers it.

Usage::

    # noiseless and noisy (fake Heron backend) simulation, no account needed
    uv run --group hardware python experiments/effect_mipt/ibm_reference_qubit.py \
        --n 6 --p 0.05 0.15 0.3 0.5 --circuits 20 --shots 300 --backend fake_fez
    # real chip (IBM Quantum account saved with QiskitRuntimeService.save_account)
    uv run --group hardware python experiments/effect_mipt/ibm_reference_qubit.py \
        --n 6 --p 0.15 --circuits 20 --shots 300 --backend ibm_kingston
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.models.circuits.stabilizer import clifford_gate_programs

BASES = ("X", "Y", "Z")


@dataclass(frozen=True)
class RefCircuit:
    """Qubit 0 is ``R``, system site ``i`` is qubit ``i + 1``.

    Attributes:
        n: Number of system sites.
        ops: Instructions in order: ``("gate", a, b, stim_program)``, with
            ``a, b`` qubit indices, or ``("measure", q)``.
    """

    n: int
    ops: list[tuple]

    @property
    def measured(self) -> list[int]:
        return [op[1] for op in self.ops if op[0] == "measure"]


def draw_circuit(
    n: int, p: float, half_layers: int, scramble: int, rng: np.random.Generator
) -> RefCircuit:
    """Random Clifford open brickwork with a reference qubit (see module doc).

    Gates are uniform in :func:`~QELM.models.circuits.clifford.clifford_group_2q`.
    """
    programs = clifford_gate_programs()
    ops: list[tuple] = []
    for t in range(scramble + half_layers):
        for a in range(t % 2, n - 1, 2):
            gate = stim.Circuit(programs[rng.integers(len(programs))].format(a=0, b=1))
            ops.append(("gate", a + 1, a + 2, gate))
        if t >= scramble:
            ops += [("measure", j + 1) for j in np.flatnonzero(rng.random(n) < p)]
    return RefCircuit(n=n, ops=ops)


def _apply(sim: stim.TableauSimulator, gate: stim.Circuit, a: int, b: int) -> None:
    for inst in gate:
        targets = [a if t.value == 0 else b for t in inst.targets_copy()]
        sim.do(stim.CircuitInstruction(inst.name, targets))


def _bell(sim: stim.TableauSimulator) -> None:
    sim.h(0)
    sim.cnot(0, 1)


def predict(circuit: RefCircuit, record: list[int]) -> tuple[str, int] | None:
    """Noiseless state of ``R`` given the mid-circuit outcomes.

    Returns:
        ``(P, s)`` if ``R`` is in the ``s = +-1`` eigenstate of ``P``;
        ``("I", 0)`` if ``R`` is maximally mixed; ``None`` if the record has
        zero probability for the noiseless circuit.
    """
    sim = stim.TableauSimulator()
    sim.set_num_qubits(circuit.n + 1)
    _bell(sim)
    outcomes = iter(record)
    for op in circuit.ops:
        if op[0] == "gate":
            _apply(sim, op[3], op[1], op[2])
        else:
            try:
                sim.postselect_z(op[1], desired_value=bool(next(outcomes)))
            except ValueError:
                return None
    bloch = sim.peek_bloch(0)
    for k, name in enumerate(BASES, start=1):
        if bloch[0] == k:
            return name, int(bloch.sign.real)
    return "I", 0


def ideal_purified(circuit: RefCircuit, samples: int, seed: int) -> float:
    """Noiseless purified fraction of ``R``, Born-drawn records (stim only)."""
    out = 0
    for s in range(samples):
        sim = stim.TableauSimulator(seed=seed + s)
        sim.set_num_qubits(circuit.n + 1)
        _bell(sim)
        for op in circuit.ops:
            if op[0] == "gate":
                _apply(sim, op[3], op[1], op[2])
            else:
                sim.measure(op[1])
        out += int(sim.peek_bloch(0)[0] != 0)
    return out / samples


def score_shot(pred: tuple[str, int] | None, basis: str, bit: int) -> float:
    """Score of one shot (module doc), ``pred`` from :func:`predict`."""
    if pred is None or pred[0] != basis:
        return 0.0
    return float(3 * pred[1] * (1 - 2 * bit))


# ---------------------------------------------------------------------------
# Qiskit side (optional dependency group ``hardware``)
# ---------------------------------------------------------------------------


def to_qiskit(circuit: RefCircuit, basis: str):  # noqa: ANN201
    """The same circuit as a Qiskit dynamic circuit, ``R`` read in ``basis``.

    Classical bit ``i`` is the ``i``-th mid-circuit measurement; the last bit
    is ``R``.
    """
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    q = QuantumRegister(circuit.n + 1, "q")
    c = ClassicalRegister(len(circuit.measured) + 1, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.cx(0, 1)
    names = {"H": qc.h, "S": qc.s, "S_DAG": qc.sdg, "X": qc.x, "Y": qc.y, "Z": qc.z}
    k = 0
    for op in circuit.ops:
        if op[0] == "gate":
            _, a, b, gate = op
            for inst in gate:
                ts = [a if t.value == 0 else b for t in inst.targets_copy()]
                if inst.name == "CX":
                    for i in range(0, len(ts), 2):
                        qc.cx(ts[i], ts[i + 1])
                else:
                    for t in ts:
                        names[inst.name](t)
        else:
            qc.measure(op[1], k)
            k += 1
    if basis == "X":
        qc.h(0)
    elif basis == "Y":
        qc.sdg(0)
        qc.h(0)
    qc.measure(0, k)
    return qc


def parse(bitstring: str, n_meas: int) -> tuple[list[int], int]:
    """Qiskit memory string (bit 0 rightmost) to ``(record, R outcome)``."""
    bits = [int(b) for b in reversed(bitstring.replace(" ", ""))]
    return bits[:n_meas], bits[n_meas]


def _backend(name: str):  # noqa: ANN202
    from qiskit_aer import AerSimulator

    if name == "ideal":
        return AerSimulator()
    if name.startswith("fake_"):
        from qiskit_ibm_runtime import fake_provider

        cls = getattr(fake_provider, "Fake" + name[5:].capitalize())
        return AerSimulator.from_backend(cls())
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService().backend(name)


def run(args: argparse.Namespace) -> dict:
    from qiskit import transpile

    backend = _backend(args.backend)
    real = not (args.backend == "ideal" or args.backend.startswith("fake_"))
    rng = np.random.default_rng(args.seed)
    depth = args.half_layers or 2 * args.n
    scramble = args.n if args.scramble is None else args.scramble
    out: dict = {"backend": args.backend, "n": args.n, "half_layers": depth}
    out.update(scramble=scramble, shots=args.shots, points=[])
    for p in args.p:
        circuits = [
            draw_circuit(args.n, p, depth, scramble, rng) for _ in range(args.circuits)
        ]
        jobs = [(c, b) for c in circuits for b in BASES]
        qcs = transpile(
            [to_qiskit(c, b) for c, b in jobs],
            backend,
            optimization_level=1,
            seed_transpiler=0,
        )
        if real:
            from qiskit_ibm_runtime import SamplerV2

            res = SamplerV2(mode=backend).run(qcs, shots=args.shots).result()
            memories = [r.data.c.get_bitstrings() for r in res]
        else:
            res = backend.run(
                qcs, shots=args.shots, memory=True, seed_simulator=args.seed
            ).result()
            memories = [res.get_memory(i) for i in range(len(qcs))]
        scores, impossible, total = [], 0, 0
        cache: dict = {}
        for (c, b), mem in zip(jobs, memories, strict=True):
            for s in mem:
                record, bit = parse(s, len(c.measured))
                key = (id(c), tuple(record))
                if key not in cache:
                    cache[key] = predict(c, record)
                total += 1
                impossible += cache[key] is None
                scores.append(score_shot(cache[key], b, bit))
        ideal = np.mean([ideal_purified(c, 200, args.seed) for c in circuits])
        two_q = int(
            np.mean(
                [
                    sum(v for k, v in q.count_ops().items() if k in ("cz", "ecr", "cx"))
                    for q in qcs
                ]
            )
        )
        point = {
            "p": p,
            "measured_order": float(np.mean(scores)),
            "sem": float(np.std(scores) / np.sqrt(len(scores))),
            "ideal_purified": float(ideal),
            "impossible_records": impossible / total,
            "two_qubit_gates_per_circuit": two_q,
        }
        out["points"].append(point)
        print(json.dumps(point), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--p", type=float, nargs="+", default=[0.05, 0.15, 0.3, 0.5])
    parser.add_argument("--half-layers", type=int, default=None, help="default 2N")
    parser.add_argument("--scramble", type=int, default=None, help="default N")
    parser.add_argument("--circuits", type=int, default=20)
    parser.add_argument("--shots", type=int, default=300)
    parser.add_argument(
        "--backend", default="ideal", help="ideal, fake_fez, or an IBM backend name"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = run(args)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
