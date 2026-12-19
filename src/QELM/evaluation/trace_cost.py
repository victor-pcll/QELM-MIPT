"""Shot, task and circuit cost of reconstructing ``Tr J`` (issue #465).

Setting of :mod:`QELM.evaluation.born_spectrum` (Haar) and
:mod:`QELM.evaluation.clifford_ridge` (Clifford): periodic brickwork, a ``Z``
measurement of each site with probability ``p`` after every half-layer, no
final readout. For a record ``m`` with normalised effect ``e_m`` and
``d = 2^N``,

    W(m) = d Tr[e_m^2] - 1 = 2^(N - S_2(m)) - 1,
    Tr J = E_{m ~ Born(I/d)}[W(m)],

``S_2(m)`` the Rényi-2 entropy of ``e_m`` (``Delta_2`` in the report).

**Three levels of randomness.** A *circuit* ``C`` (gates and measured sites),
a *task* (an input state ``psi``, drawn from a 2-design: Haar states, or
random stabilizer states in Clifford), a *shot* (one record ``m`` of the
Born rule of ``psi`` on ``C``). Because the Born probability is linear in the
input and ``E[psi] = I / d``, a record drawn with a fresh random input has the
Born law of the maximally mixed input: one shot per task is an exact sample of
``Born(I / d)``. With a fixed input the records follow ``Born(psi)`` instead,
and ``E[W | psi] = Tr J + u . g(psi)`` (``u = E_0[W c]``, ``g`` the Pauli
coefficients of ``psi``), which differs from ``Tr J`` task by task.

**Two estimators.**

- *direct*: ``W(m)`` averaged over the records; it needs the effect of each
  record (classical post-processing of the circuit and the record);
- *task-based*: ``(d + 1) X``, ``X(m, psi) = d <psi|e_m|psi> - 1``, averaged;
  ``E[X] = g^T J g`` averaged over a 2-design is ``Tr J / (d + 1)``. It uses the
  known input, as a learning task does.

**Variance of a design.** With ``n`` tasks of ``k`` shots on one circuit,

    Var = V_shot / (n k) + V_task / n,

``V_shot`` the mean variance of the estimator between shots of one task,
``V_task`` the variance of its task means; over ``M`` circuits, add
``V_circ / M`` with the other two divided by ``M``. At a fixed ``S = n k`` the
variance is ``[V_shot + V_task + (k - 1) V_task] / S``: one shot per task is
optimal, and ``n = 1`` (one task) does not converge to ``Tr J``.

**Clifford.** Whether a measurement is random, and the entropy of the
references, depend only on the unsigned stabilizer group, not on the
outcomes. So ``W(m) = 2^(N - Delta) - 1`` is the same for every record of a
circuit (``V_shot = V_task = 0`` for the direct estimator), and
``1 + X = Pr(m | psi) / Pr(m | I/d) = 2^(r_0 - r_psi)``, ``r`` the number of
random outcomes, depends on the task but not on the shot.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.born_spectrum import HaarCircuit, apply_half_layer
from QELM.evaluation.clifford_ridge import CliffordQELM, _reference_group
from QELM.models.circuits.stabilizer import (
    clifford_gate_programs,
    periodic_bonds,
    stabilizer_matrix,
)

# ---------------------------------------------------------------------------
# Variance components and designs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Components:
    """Variance components of an estimator on one circuit.

    Attributes:
        mean: Grand mean over tasks and shots.
        v_shot: Mean variance between the shots of one task.
        v_task: Variance of the task means, shot noise removed. Unbiased, so
            it can be negative on one circuit: average over circuits before
            clipping (clipping circuit by circuit biases it upwards).
    """

    mean: float
    v_shot: float
    v_task: float


def components(x: np.ndarray) -> Components:
    """One-way random-effects split of ``x[task, shot]``.

    ``v_shot`` is the pooled within-task variance; ``v_task`` the variance of
    the task means minus ``v_shot / k`` (unbiased, not clipped).

    Args:
        x: ``(n, k)`` values, ``n >= 2`` tasks of ``k >= 2`` shots.

    Returns:
        The :class:`Components`.

    Raises:
        ValueError: If ``n < 2`` or ``k < 2``.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError(f"need at least 2 tasks of 2 shots, got {x.shape}.")
    k = x.shape[1]
    v_shot = float(np.mean(np.var(x, axis=1, ddof=1)))
    v_means = float(np.var(np.mean(x, axis=1), ddof=1))
    return Components(
        mean=float(np.mean(x)), v_shot=v_shot, v_task=v_means - v_shot / k
    )


def design_variance(
    v_shot: float | np.ndarray,
    v_task: float | np.ndarray,
    tasks: float | np.ndarray,
    shots: float | np.ndarray,
    v_circ: float | np.ndarray = 0.0,
    circuits: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Variance of the mean over ``M`` circuits x ``n`` tasks x ``k`` shots.

    ``V_circ / M + V_task / (M n) + V_shot / (M n k)``.
    """
    m = np.asarray(circuits, dtype=float)
    n = np.asarray(tasks, dtype=float)
    k = np.asarray(shots, dtype=float)
    return np.asarray(v_circ / m + v_task / (m * n) + v_shot / (m * n * k))


def samples_for_precision(
    rel_var_per_sample: float | np.ndarray, epsilon: float
) -> np.ndarray:
    """Number of independent samples for a relative standard error ``epsilon``.

    Args:
        rel_var_per_sample: Variance of one sample over the squared mean.
        epsilon: Target relative standard error.
    """
    return np.asarray(np.asarray(rel_var_per_sample, dtype=float) / epsilon**2)


# ---------------------------------------------------------------------------
# Haar circuits
# ---------------------------------------------------------------------------


def haar_states(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` Haar-random pure states of ``n`` qubits, shape ``(count, 2^n)``."""
    z = rng.standard_normal((count, 2**n)) + 1j * rng.standard_normal((count, 2**n))
    return np.asarray(z / np.linalg.norm(z, axis=1, keepdims=True))


def haar_records(
    circuit: HaarCircuit,
    inputs: np.ndarray,
    rng: np.random.Generator,
    born: str = "input",
    batch: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``W(m)`` and ``X(m, psi)`` of one record per row of ``inputs``.

    The Kraus operator ``K_m`` (normalised to ``Tr K^dagger K = 1``) and the
    state ``K_m psi`` are evolved together. With ``born="input"`` each outcome
    is drawn from the state (records of ``Born(psi)``: the task protocol);
    with ``born="mixed"`` from ``K`` (records of ``Born(I / d)``, the
    calibration of #407), ``psi`` only entering ``X``.

    Args:
        circuit: The circuit.
        inputs: ``(B, 2^N)`` normalised input states; repeat a row for several
            shots of the same task.
        rng: Generator of the outcomes.
        born: ``"input"`` or ``"mixed"``.
        batch: Records evolved together (memory ``~ 16 batch 4^N`` bytes);
            ``None`` for all at once. The outcomes depend on it.

    Returns:
        ``(W, X)``, each of shape ``(B,)``.

    Raises:
        ValueError: For an unknown ``born`` or a wrong input shape.
    """
    if born not in ("input", "mixed"):
        raise ValueError(f"born must be 'input' or 'mixed', got {born!r}.")
    n = circuit.n
    dim = 2**n
    psi0 = np.asarray(inputs, dtype=np.complex128)
    if psi0.ndim != 2 or psi0.shape[1] != dim:
        raise ValueError(f"inputs must have shape (B, {dim}), got {psi0.shape}.")
    batch = psi0.shape[0] if batch is None else batch
    parts = [
        _haar_batch(circuit, psi0[i : i + batch], rng, born)
        for i in range(0, psi0.shape[0], batch)
    ]
    return (
        np.concatenate([w for w, _ in parts]),
        np.concatenate([x for _, x in parts]),
    )


def _haar_batch(
    circuit: HaarCircuit, psi0: np.ndarray, rng: np.random.Generator, born: str
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`haar_records` on one batch."""
    n = circuit.n
    dim = 2**n
    batch = psi0.shape[0]
    cols = dim + 1
    k = np.zeros((dim, cols, batch), dtype=np.complex128)
    k[np.arange(dim), np.arange(dim), :] = 1.0 / np.sqrt(dim)
    k[:, dim, :] = psi0.T
    for t in range(circuit.depth):
        k = apply_half_layer(k.reshape(dim, -1), n, t, circuit.gates[t]).reshape(
            dim, cols, batch
        )
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            v = k.reshape(2**site, 2, -1, cols, batch)
            zk = v[:, 0, :, :dim, :]
            zs = v[:, 0, :, dim, :]
            pk = np.einsum("xycb,xycb->b", zk.conj(), zk).real
            ps = np.einsum("xyb,xyb->b", zs.conj(), zs).real
            p0 = ps if born == "input" else pk
            one = rng.random(batch) >= p0
            for blk, prob in ((slice(0, dim), pk), (slice(dim, cols), ps)):
                keep0 = np.where(one, 0.0, 1.0 / np.sqrt(np.maximum(prob, 1e-300)))
                keep1 = np.where(
                    one, 1.0 / np.sqrt(np.maximum(1.0 - prob, 1e-300)), 0.0
                )
                v[:, 0, :, blk, :] *= keep0
                v[:, 1, :, blk, :] *= keep1
    kk = np.moveaxis(k[:, :dim, :], 2, 0)  # (B, dim_out, dim_in), Tr K^dag K = 1
    gram = np.matmul(kk, kk.conj().transpose(0, 2, 1))  # K K^dag
    w = dim * np.sum(np.abs(gram) ** 2, axis=(1, 2)) - 1.0
    kpsi = np.einsum("boi,bi->bo", kk, psi0)
    x = dim * np.sum(np.abs(kpsi) ** 2, axis=1) - 1.0
    return np.asarray(w), np.asarray(x)


def haar_task_grid(
    circuit: HaarCircuit,
    tasks: int,
    shots: int,
    rng: np.random.Generator,
    batch: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``W`` and ``X`` of ``tasks`` Haar inputs x ``shots`` records each.

    Returns:
        ``(W, X)``, each of shape ``(tasks, shots)``.
    """
    psi = haar_states(circuit.n, tasks, rng)
    w, x = haar_records(
        circuit, np.repeat(psi, shots, axis=0), rng, born="input", batch=batch
    )
    return w.reshape(tasks, shots), x.reshape(tasks, shots)


def exact_trace_j(circuit: HaarCircuit, psi: np.ndarray | None = None) -> float:
    """Exact ``Tr J`` (or ``E[W | psi]``) by enumerating every record.

    Only for small circuits (``2^(number of measurements)`` branches).

    Args:
        circuit: The circuit.
        psi: ``None`` for ``Tr J = E_{Born(I/d)}[W]``; else the input state.
    """
    n = circuit.n
    dim = 2**n
    branches = [np.eye(dim, dtype=np.complex128)]
    for t in range(circuit.depth):
        branches = [apply_half_layer(kb, n, t, circuit.gates[t]) for kb in branches]
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            new = []
            for kb in branches:
                for bit in (0, 1):
                    proj = kb.reshape(2**site, 2, -1).copy()
                    proj[:, 1 - bit, :] = 0.0
                    kp = proj.reshape(dim, dim)
                    if np.linalg.norm(kp) > 1e-12:
                        new.append(kp)
            branches = new
    total = 0.0
    for kb in branches:
        eff = kb.conj().T @ kb  # E_m
        tr = float(np.trace(eff).real)
        w = dim * float(np.sum(np.abs(eff) ** 2)) / tr**2 - 1.0
        if psi is None:
            prob = tr / dim
        else:
            prob = float(np.vdot(psi, eff @ psi).real)
        total += prob * w
    return total


# ---------------------------------------------------------------------------
# Clifford circuits
# ---------------------------------------------------------------------------


def _step_program(circuit: CliffordQELM, t: int, offset: int = 0) -> str:
    programs = clifford_gate_programs()
    bonds = periodic_bonds(circuit.N, t)
    return "\n".join(
        programs[int(g)].format(a=a + offset, b=b + offset)
        for g, (a, b) in zip(circuit.gates[t], bonds, strict=True)
    )


def _run_counting(
    sim: stim.TableauSimulator, circuit: CliffordQELM
) -> tuple[int, list[bool]]:
    """Run the monitored steps, return the number of random outcomes and the bits."""
    random_count = 0
    bits: list[bool] = []
    for t in range(circuit.T):
        sim.do_circuit(stim.Circuit(_step_program(circuit, t)))
        for site in np.flatnonzero(circuit.measured[t]).tolist():
            if sim.peek_z(site) == 0:
                random_count += 1
            bits.append(bool(sim.measure(site)))
    return random_count, bits


@dataclass(frozen=True)
class CliffordTrace:
    """``Tr J`` of one Clifford circuit, from one run on Bell pairs.

    Attributes:
        delta: Entropy of the references (``S_2 = Delta``), bits.
        r0: Number of random outcomes with the maximally mixed input.
        bits: The record of this run.
    """

    delta: int
    r0: int
    bits: tuple[bool, ...]

    def weight(self, n: int) -> float:
        """``W = Tr J = 2^(N - Delta) - 1``."""
        return float(2.0 ** (n - self.delta) - 1.0)


def clifford_trace(circuit: CliffordQELM, seed: int = 0) -> CliffordTrace:
    """Run ``circuit`` with every site in a Bell pair with a reference.

    Args:
        circuit: Gates and mask.
        seed: Seed of the outcomes (``delta`` and ``r0`` do not depend on it).
    """
    n = circuit.N
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(
        stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
    )
    r0, bits = _run_counting(sim, circuit)
    delta = n - _reference_group(stabilizer_matrix(sim), n).shape[0]
    return CliffordTrace(delta=int(delta), r0=r0, bits=tuple(bits))


def stabilizer_input_program(
    n: int, rng: np.random.Generator, depth: int | None = None
) -> str:
    """A random stabilizer input: ``depth`` (default ``4n``) layers on ``|0>``.

    Random two-qubit Cliffords on the periodic brickwork mix to the uniform
    distribution on stabilizer states (a 2-design) in a depth linear in
    ``n``; the draw is reproducible from ``rng`` (``stim.Tableau.random`` is
    not seeded). The tests check ``(d + 1) E[X] = Tr J`` with these inputs.
    """
    depth = 4 * n if depth is None else depth
    programs = clifford_gate_programs()
    lines = []
    for t in range(depth):
        for a, b in periodic_bonds(n, t):
            lines.append(programs[int(rng.integers(len(programs)))].format(a=a, b=b))
    return "\n".join(lines)


def clifford_task_r(
    circuit: CliffordQELM, input_program: str, seed: int = 0
) -> tuple[int, list[bool]]:
    """Number of random outcomes ``r_psi`` for the input of ``input_program``.

    Returns:
        ``(r_psi, bits)``.
    """
    sim = stim.TableauSimulator(seed=seed)
    if input_program:
        sim.do_circuit(stim.Circuit(input_program))
    return _run_counting(sim, circuit)


def clifford_x(r0: int, r_psi: int | np.ndarray) -> np.ndarray:
    """``X = 2^(r_0 - r_psi) - 1`` (the same for every record of the task)."""
    return np.asarray(2.0 ** (r0 - np.asarray(r_psi, dtype=float)) - 1.0)


def task_estimator_scale(n: int) -> float:
    """Factor ``d + 1`` of the task-based estimator ``Tr J = (d + 1) E[X]``."""
    return float(2**n + 1)


def relative_variance(values: Sequence[float] | np.ndarray) -> float:
    """``Var / mean^2`` of a sample (``ddof = 1``)."""
    v = np.asarray(values, dtype=float)
    return float(np.var(v, ddof=1) / np.mean(v) ** 2)
