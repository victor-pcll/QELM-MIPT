"""A trainable readout that reaches the one-shot Bayes bound in Clifford circuits.

The one-shot score ``R^2(K=1)`` is a bound computed from the effects ``E_m``
of the circuit. A one-hot readout trained from pairs (input, one record)
reaches it only with ``S ~ 83 x 4^N x 2^{H_2(m)}`` input states (#442, #471).
This module tests a readout whose function class is the one of the Bayes
decoder of a Clifford circuit, trained black-box, one shot per state.

**Why a GF(2) readout.** In a Clifford circuit the product of a set ``a`` of
record outcomes is either a random bit or the eigenvalue of one Pauli string
``P`` of the input, ``(-1)^{a . m + b} = <P>`` for every eigenstate of ``P``
(``b`` a sign fixed by the circuit). ``P`` is *visible* (in the effect group
``G`` of #386) iff such an ``a`` exists. The Bayes posterior mean of ``<P>``
for 2-design inputs is then ``(-1)^{a . m + b}`` times a constant if ``P`` is
visible and 0 otherwise, so the Bayes decoder of a Pauli target is an affine
function of the record over GF(2), and the normalised one-shot score of a set
of Pauli targets is the fraction of them that is visible.

**Black-box training.** The training inputs are product states, each qubit a
random-sign eigenstate of ``X``, ``Y`` or ``Z`` (prepared by a measurement:
the sign bit ``s_j`` is the label), one record per state. For a batch of
states with the same bases ``B``, the relation ``s_j = a . m + b`` is found
by Gaussian elimination mod 2 on the matrix ``[m, 1]`` with all ``s_j`` as
right-hand sides (:func:`solve_affine`). It exists iff ``B_j`` (on site
``j``) is visible, and once the batch has more states than the rank of
``[m, 1]`` (at most the number of record bits plus one), a solution that
holds by chance has probability ``2^{rank - S}``. The ``a`` found is unique up to
parities that are constant for every input, so it holds for any input, not
only for the bases it was trained on. More generally, the set ``V_B`` of
sign combinations ``v`` such that ``v . s`` is an affine function of the
record gives the visible strings ``prod_j B_j^{v_j}`` (:func:`batch_relations`);
their span over batches is the part ``G'`` of ``G`` that product-state
training can reach.

**Exact reference** (analysis only). The input is maximally entangled with
``N`` reference qubits; ``P`` is visible iff ``P^T`` on the references is a
stabilizer of the final state (a deterministic observable), and
``k = dim G = N - S(system)`` (:func:`exact_visibility`).

Circuit: periodic brickwork of uniform two-qubit Cliffords
(:func:`~QELM.models.circuits.stabilizer.periodic_bonds`), a ``Z``
measurement of each site with probability ``p`` after every half-layer, no
final readout, as in #407 and #442.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.models.circuits.clifford import clifford_group_2q
from QELM.models.circuits.stabilizer import periodic_bonds

BASES = "XYZ"


@dataclass(frozen=True)
class CliffordCircuit:
    """One monitored Clifford brickwork, gates and measured sites fixed.

    Attributes:
        n: Number of qubits (even, at least 2).
        program: The ``stim`` program of the gates and mid-circuit ``M``.
        n_bits: Number of measurements (record bits).
    """

    n: int
    program: stim.Circuit
    n_bits: int


def draw_circuit(
    n: int, p: float, depth: int, rng: np.random.Generator
) -> CliffordCircuit:
    """Draw one circuit: uniform two-qubit Cliffords and measured sites.

    Args:
        n: Number of qubits, even.
        p: Measurement probability of each site after each half-layer.
        depth: Number of half-layers ``T``.
        rng: Random generator (gates and sites).

    Returns:
        The :class:`CliffordCircuit`.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}.")
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}.")
    program = stim.Circuit()
    n_bits = 0
    gates = _gate_programs()
    for t in range(depth):
        for a, b in periodic_bonds(n, t):
            sub = gates[int(rng.integers(len(gates)))]
            for ins in sub:
                targets = [a if q.value == 0 else b for q in ins.targets_copy()]
                program.append(ins.name, targets)
        sites = np.flatnonzero(rng.random(n) < p).tolist()
        if sites:
            program.append("M", sites)
            n_bits += len(sites)
    return CliffordCircuit(n=n, program=program, n_bits=n_bits)


@cache
def _gate_programs() -> tuple[stim.Circuit, ...]:
    """``stim`` programs of the ``11 520`` two-qubit Cliffords, on qubits 0, 1.

    Same group and order as :func:`clifford_group_2q`, so a uniform index is
    a uniform two-qubit Clifford (qubit 0 is the most significant bit).
    """
    return tuple(
        stim.Tableau.from_unitary_matrix(np.asarray(u), endian="big").to_circuit(
            "elimination"
        )
        for u in clifford_group_2q()
    )


def preparation(n: int, bases: str) -> stim.Circuit:
    """Prepare random-sign eigenstates of ``bases[j]`` on each qubit ``j``.

    The ``n`` first measurements of the program are the sign bits ``s_j``:
    the state of qubit ``j`` is the ``(-1)^{s_j}`` eigenstate of ``bases[j]``.
    """
    if len(bases) != n or set(bases) - set(BASES):
        raise ValueError(f"bases must be {n} letters among {BASES}, got {bases!r}.")
    prep = stim.Circuit()
    qubits = list(range(n))
    prep.append("R", qubits)
    prep.append("H", qubits)
    prep.append("M", qubits)
    for j, basis in enumerate(bases):
        if basis in "XY":
            prep.append("H", [j])
        if basis == "Y":
            prep.append("S", [j])
    return prep


def sample(
    circuit: CliffordCircuit, bases: str, shots: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """One record per input state, for ``shots`` product inputs in ``bases``.

    Returns:
        ``(s, m)``: sign bits ``(shots, n)`` and records
        ``(shots, n_bits)``, uint8.
    """
    full = preparation(circuit.n, bases) + circuit.program
    out = full.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    return out[:, : circuit.n], out[:, circuit.n :]


@dataclass(frozen=True)
class Visibility:
    """Exact visibility of the input Pauli strings (analysis only).

    Attributes:
        single: ``(n, 3)`` bool, ``single[j, b]`` iff ``BASES[b]`` on site
            ``j`` is visible.
        k: Dimension of the effect group, ``N - S(system)``.
    """

    single: np.ndarray
    k: int


def exact_visibility(circuit: CliffordCircuit, seed: int = 0) -> Visibility:
    """Visibility from a tableau run with ``N`` Bell-pair references."""
    n = circuit.n
    refs = list(range(n, 2 * n))
    prep = stim.Circuit()
    prep.append("R", list(range(2 * n)))
    prep.append("H", refs)
    for j in range(n):
        prep.append("CX", [n + j, j])
    sim = stim.TableauSimulator(seed=seed)
    sim.do(prep + circuit.program)
    single = np.zeros((n, 3), dtype=bool)
    for j in range(n):
        for b, basis in enumerate(BASES):
            pauli = stim.PauliString(2 * n)
            pauli[n + j] = basis
            single[j, b] = sim.peek_observable_expectation(pauli) != 0
    stabilizers = sim.canonical_stabilizers()
    xs = np.array([[s[q] in (1, 2) for q in range(n)] for s in stabilizers])
    zs = np.array([[s[q] in (2, 3) for q in range(n)] for s in stabilizers])
    rank_system = gf2_rank(np.concatenate([xs, zs], axis=1))
    return Visibility(single=single, k=n - (rank_system - n))


def gf2_rank(a: np.ndarray) -> int:
    """Rank of a 0/1 matrix over GF(2)."""
    m = np.array(a, dtype=np.uint8) & 1
    rows, cols = m.shape
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.flatnonzero(m[r:, c])
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        m[[r, i]] = m[[i, r]]
        hit = m[:, c].astype(bool)
        hit[r] = False
        m[hit] ^= m[r]
        r += 1
    return r


def gf2_nullspace(a: np.ndarray) -> np.ndarray:
    """Basis (rows) of ``{v : a v = 0}`` over GF(2)."""
    m = np.array(a, dtype=np.uint8) & 1
    rows, cols = m.shape
    r = 0
    pivots: list[int] = []
    for c in range(cols):
        if r == rows:
            break
        nz = np.flatnonzero(m[r:, c])
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        m[[r, i]] = m[[i, r]]
        hit = m[:, c].astype(bool)
        hit[r] = False
        m[hit] ^= m[r]
        pivots.append(c)
        r += 1
    free = [c for c in range(cols) if c not in set(pivots)]
    basis = np.zeros((len(free), cols), dtype=np.uint8)
    for i, f in enumerate(free):
        basis[i, f] = 1
        for row, c in enumerate(pivots):
            basis[i, c] = m[row, f]
    return basis


@dataclass(frozen=True)
class AffineFit:
    """Affine GF(2) fits ``y_j = x_j . [m, 1]`` of several labels.

    Attributes:
        ok: ``(J,)`` bool, a fit exists for label ``j``.
        coef: ``(J, n_bits + 1)`` uint8, one solution (free variables 0).
        rank: Rank of ``[m, 1]`` on the training set.
        residual: ``(S - rank, J)`` uint8, the labels after elimination on the
            rows without pivot; ``v . y`` has an affine fit iff
            ``residual v = 0``.
    """

    ok: np.ndarray
    coef: np.ndarray
    rank: int
    residual: np.ndarray


def solve_affine(m: np.ndarray, y: np.ndarray) -> AffineFit:
    """Fit every column of ``y`` as an affine function of ``m`` mod 2.

    Gaussian elimination on the packed rows of ``[m, 1 | y]``, pivots in the
    ``[m, 1]`` block only.

    Args:
        m: ``(S, n_bits)`` 0/1 records.
        y: ``(S, J)`` 0/1 labels.
    """
    shots = m.shape[0]
    design = np.concatenate([m, np.ones((shots, 1), dtype=np.uint8)], axis=1)
    cols = design.shape[1]
    n_labels = y.shape[1]
    aug = np.concatenate([design, y], axis=1).astype(np.uint8)
    w = np.packbits(aug, axis=1, bitorder="little")
    r = 0
    pivots: list[int] = []
    for c in range(cols):
        if r == shots:
            break
        byte, bit = divmod(c, 8)
        nz = np.flatnonzero((w[r:, byte] >> bit) & 1)
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            w[[r, i]] = w[[i, r]]
        hit = ((w[:, byte] >> bit) & 1).astype(bool)
        hit[r] = False
        w[hit] ^= w[r]
        pivots.append(c)
        r += 1
    full = np.unpackbits(w, axis=1, bitorder="little", count=cols + n_labels)
    labels = full[:, cols:]
    coef = np.zeros((n_labels, cols), dtype=np.uint8)
    for row, c in enumerate(pivots):
        coef[:, c] = labels[row]
    residual = labels[r:]
    return AffineFit(
        ok=~residual.any(axis=0), coef=coef, rank=r, residual=residual.copy()
    )


def predict(coef: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Predicted bits ``coef . [m, 1]`` mod 2, shape ``(S,)`` for one fit."""
    design = np.concatenate([m, np.ones((m.shape[0], 1), dtype=np.uint8)], axis=1)
    return (design.astype(np.int64) @ coef.astype(np.int64) % 2).astype(np.uint8)


def batch_relations(fit: AffineFit) -> np.ndarray:
    """Sign combinations ``v`` (rows) with ``v . s`` affine in the record."""
    if fit.residual.shape[0] == 0:
        return np.eye(fit.ok.size, dtype=np.uint8)
    return gf2_nullspace(fit.residual)


def symplectic(bases: str, v: np.ndarray) -> np.ndarray:
    """``(x | z)`` vector of ``prod_j B_j^{v_j}`` in GF(2)^{2N}."""
    n = len(bases)
    out = np.zeros(2 * n, dtype=np.uint8)
    for j in np.flatnonzero(v):
        if bases[j] in "XY":
            out[j] = 1
        if bases[j] in "YZ":
            out[n + j] = 1
    return out


@dataclass(frozen=True)
class SingleSiteResult:
    """Trained single-site readout of one circuit at one training budget.

    Attributes:
        shots: States per uniform batch (three batches, ``X``, ``Y``, ``Z``).
        rank: Largest rank of ``[m, 1]`` over the three batches.
        declared: ``(n, 3)`` bool, a fit was found.
        test_accuracy: ``(n, 3)`` accuracy on the test inputs whose basis on
            site ``j`` is ``BASES[b]`` (``nan`` if none or not declared).
    """

    shots: int
    rank: int
    declared: np.ndarray
    test_accuracy: np.ndarray

    def trained(self) -> np.ndarray:
        """Declared visible and exact on the test inputs."""
        acc = np.nan_to_num(self.test_accuracy, nan=0.0)
        return np.asarray(self.declared & (acc >= 0.99))


def train_single_site(
    train: dict[str, tuple[np.ndarray, np.ndarray]],
    shots: int,
    tests: Sequence[tuple[str, np.ndarray, np.ndarray]],
) -> SingleSiteResult:
    """Fit the single-site decoders on the first ``shots`` states of each batch.

    Args:
        train: ``{basis: (s, m)}`` for the uniform batches ``X^N``, ``Y^N``,
            ``Z^N``.
        shots: Training states per batch.
        tests: ``(bases, s, m)`` test batches with mixed bases.
    """
    n = next(iter(train.values()))[0].shape[1]
    declared = np.zeros((n, 3), dtype=bool)
    coefs: dict[str, np.ndarray] = {}
    rank = 0
    for b, basis in enumerate(BASES):
        s, m = train[basis]
        fit = solve_affine(m[:shots], s[:shots])
        declared[:, b] = fit.ok
        coefs[basis] = fit.coef
        rank = max(rank, fit.rank)
    correct = np.zeros((n, 3))
    count = np.zeros((n, 3))
    for bases, s, m in tests:
        for j, basis in enumerate(bases):
            b = BASES.index(basis)
            if declared[j, b]:
                correct[j, b] += np.sum(predict(coefs[basis][j], m) == s[:, j])
                count[j, b] += s.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(count > 0, correct / np.maximum(count, 1), np.nan)
    return SingleSiteResult(
        shots=shots, rank=rank, declared=declared, test_accuracy=acc
    )


def reachable_dimension(
    batches: Sequence[tuple[str, np.ndarray, np.ndarray]],
) -> list[int]:
    """``dim G'`` after each batch: span of the visible strings found so far."""
    n = len(batches[0][0])
    span = np.zeros((0, 2 * n), dtype=np.uint8)
    dims: list[int] = []
    for bases, s, m in batches:
        relations = batch_relations(solve_affine(m, s))
        if relations.shape[0]:
            vecs = np.array([symplectic(bases, v) for v in relations])
            span = np.concatenate([span, vecs], axis=0)
        dims.append(gf2_rank(span) if span.shape[0] else 0)
    return dims
