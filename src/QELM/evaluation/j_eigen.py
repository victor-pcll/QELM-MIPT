"""Eigenvectors of the frame ``J``: which input observables a record reads.

Each eigenvector ``u`` of ``J = E_m[c(m) c(m)^T]`` (``c_a = Tr[e_m P_a]``,
``a`` the ``4^N - 1`` non-identity strings) is an input observable
``O_u = sum_a u_a P_a`` with ``Tr O_u^2 / 2^N = 1``, and its eigenvalue is the
variance of the feature that reads it. This module describes these observables:

- **where they act**: Pauli-weight distribution, site profile
  ``rho_q = sum_a u_a^2 [a_q != I]`` and the largest weight of ``u`` on the
  strings of one interval of ``l`` sites (:func:`eigen_anatomy`);
- **how many strings they mix**: inverse participation ratio in the Pauli
  basis, ``1 / sum_a u_a^4`` (1 for a single string, as in Clifford);
- **whether they commute**: ``kappa(u, v) = ||[O_u, O_v]||_2^2 / (4 ||O_u||^2
  ||O_v||^2)`` in ``[0, 1]`` (normalised Hilbert–Schmidt norms;
  ``kappa = 0`` for commuting observables, ``1`` for two anticommuting Pauli
  strings, about ``1/2`` for two random traceless observables at large ``N``)
  (:func:`commutator_matrix`).

For ``N >= 8`` the dense ``J_S`` is too large; :func:`top_eigenvectors` takes
the leading eigenvectors from the ``S x S`` Gram matrix of the records.

It also simulates the **symmetric cluster circuit with Haar gates**
(:func:`draw_symmetric_haar`, :func:`symmetric_effects`): the update protocol
of :mod:`symmetric_cluster` with each three-site Clifford replaced by a Haar
unitary inside each joint eigenspace of the local charges ``X_0 X_2`` and
``X_1``, so that the dynamics keeps ``Z2 x Z2`` but is not Clifford. Effects
are exact Kraus operators (``N <= 8``), records drawn with the Born rule of the
maximally mixed input.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import reduce

import numpy as np

from QELM.evaluation.symmetric_cluster import GATE, MEAS_K, MEAS_X

_PAULI = np.array(
    [
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
        [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]],
    ],
    dtype=complex,
)


# ---------------------------------------------------------------------------
# From Pauli coordinates to operators
# ---------------------------------------------------------------------------


def operator_from_coordinates(u: np.ndarray, n: int) -> np.ndarray:
    """``O = sum_a u_a P_a`` as a ``2^N x 2^N`` matrix.

    Args:
        u: ``(4^N,)`` (identity first) or ``(4^N - 1,)`` coordinates, in the
            order of :func:`QELM.evaluation.fisher_anatomy.pauli_coordinates`
            (qubit 0 the most significant base-4 digit).
        n: Number of qubits.
    """
    u = np.asarray(u, dtype=complex)
    if u.size == 4**n - 1:
        u = np.concatenate([[0.0], u])
    t = u.reshape((4,) * n)
    # Contract each base-4 digit with the Pauli tensor: O[i.., j..].
    for _q in range(n):
        t = np.tensordot(t, _PAULI, axes=([0], [0]))  # moves (i_q, j_q) to the end
    # Axes now (i_0, j_0, i_1, j_1, ...).
    order = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return np.asarray(t.transpose(order).reshape(2**n, 2**n))


def commutator_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """``||[A, B]||^2 / (4 ||A||^2 ||B||^2)``, ``||X||^2 = Tr X^dag X / d``."""
    d = a.shape[0]
    c = a @ b - b @ a
    num = float(np.vdot(c, c).real) / d
    na = float(np.vdot(a, a).real) / d
    nb = float(np.vdot(b, b).real) / d
    return num / (4 * na * nb) if na > 0 and nb > 0 else 0.0


def commutator_matrix(vectors: np.ndarray, n: int) -> np.ndarray:
    """``kappa`` of every pair of the observables of ``vectors`` (rows)."""
    ops = [operator_from_coordinates(v, n) for v in vectors]
    k = len(ops)
    out = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            out[i, j] = out[j, i] = commutator_fraction(ops[i], ops[j])
    return out


# ---------------------------------------------------------------------------
# Anatomy of an eigenvector
# ---------------------------------------------------------------------------


def _digits(n: int) -> np.ndarray:
    """Base-4 digits of the non-identity strings, shape ``(4^N - 1, N)``."""
    return np.asarray(
        (np.arange(1, 4**n)[:, None] // 4 ** np.arange(n - 1, -1, -1)) % 4
    )


@dataclass(frozen=True)
class Anatomy:
    """Where the observables of a set of eigenvectors act.

    Attributes:
        weight: ``(k, N + 1)`` share of ``u^2`` on strings of Pauli weight
            ``0 .. N`` (column 0 is always 0).
        mean_weight: ``(k,)`` mean Pauli weight.
        sites: ``(k, N)`` site profile ``rho_q``.
        ipr_strings: ``(k,)`` ``1 / sum_a u_a^4``, number of strings mixed.
        local: ``(k, len(lengths))`` largest share of ``u^2`` on the strings
            of one interval of ``l`` sites (periodic).
        lengths: Interval lengths of ``local``.
        xz: ``(k, 3)`` share of ``u^2`` on strings made only of ``I, Z`` (the
            measurement basis), only of ``I, X``, and mixed.
    """

    weight: np.ndarray
    mean_weight: np.ndarray
    sites: np.ndarray
    ipr_strings: np.ndarray
    local: np.ndarray
    lengths: tuple[int, ...]
    xz: np.ndarray


def eigen_anatomy(
    vectors: np.ndarray, n: int, lengths: tuple[int, ...] = (1, 2, 3)
) -> Anatomy:
    """:class:`Anatomy` of unit vectors ``(k, 4^N - 1)``."""
    v = np.asarray(vectors, dtype=float)
    v2 = v**2
    v2 /= np.maximum(v2.sum(axis=1, keepdims=True), 1e-300)
    dig = _digits(n)
    support = dig != 0
    w = support.sum(axis=1)
    weight = np.stack([v2[:, w == k].sum(axis=1) for k in range(n + 1)], axis=1)
    sites = v2 @ support.astype(float)
    ipr = 1.0 / np.maximum((v2**2).sum(axis=1), 1e-300)
    local = np.zeros((v.shape[0], len(lengths)))
    for j, length in enumerate(lengths):
        best = np.zeros(v.shape[0])
        for s in range(n):
            inside = np.zeros(n, dtype=bool)
            inside[(s + np.arange(length)) % n] = True
            mask = ~(support[:, ~inside].any(axis=1))
            best = np.maximum(best, v2[:, mask].sum(axis=1))
        local[:, j] = best
    only_z = np.all((dig == 0) | (dig == 3), axis=1)
    only_x = np.all((dig == 0) | (dig == 1), axis=1)
    xz = np.stack(
        [
            v2[:, only_z].sum(axis=1),
            v2[:, only_x].sum(axis=1),
            v2[:, ~(only_z | only_x)].sum(axis=1),
        ],
        axis=1,
    )
    return Anatomy(
        weight=weight,
        mean_weight=weight @ np.arange(n + 1),
        sites=sites,
        ipr_strings=ipr,
        local=local,
        lengths=tuple(lengths),
        xz=xz,
    )


def top_eigenvectors(c: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Leading eigenpairs of ``J_S = c^T c / S`` through the Gram matrix.

    Args:
        c: ``(S, D)`` Pauli coordinates of ``S`` records (identity removed).
        k: Number of eigenpairs.

    Returns:
        ``(mu, u)``: ``(k,)`` eigenvalues, decreasing, and ``(k, D)`` unit
        eigenvectors.
    """
    s = c.shape[0]
    g = (c @ c.T) / s
    mu, w = np.linalg.eigh(g)
    idx = np.argsort(mu)[::-1][:k]
    mu, w = mu[idx], w[:, idx]
    u = (c.T @ w).T
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    return np.clip(mu, 0.0, None), u


# ---------------------------------------------------------------------------
# Symmetric cluster circuit with Haar gates
# ---------------------------------------------------------------------------

_I2 = np.eye(2, dtype=complex)
_X = _PAULI[1]
_Z = _PAULI[3]


def _kron(ops: list[np.ndarray]) -> np.ndarray:
    return reduce(np.kron, ops)


def _haar(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def symmetric_haar_gate(rng: np.random.Generator) -> np.ndarray:
    """Three-qubit unitary, Haar inside each joint eigenspace of ``X_0 X_2``, ``X_1``.

    Qubit 0 is the most significant bit. The gate commutes with both local
    charges, hence with ``P_even`` and ``P_odd`` of the chain.
    """
    charges = [_kron([_X, _I2, _X]), _kron([_I2, _X, _I2])]
    u = np.zeros((8, 8), dtype=complex)
    for signs in itertools.product((1, -1), repeat=2):
        proj = reduce(
            np.matmul, [(np.eye(8) + s * c) / 2 for s, c in zip(signs, charges)]
        )
        w, v = np.linalg.eigh(proj)
        basis = v[:, w > 0.5]
        u += basis @ _haar(basis.shape[1], rng) @ basis.conj().T
    return u


@dataclass(frozen=True)
class SymmetricHaarCircuit:
    """Updates of the symmetric cluster circuit with Haar gates.

    Attributes:
        kind: :data:`GATE`, :data:`MEAS_X` or :data:`MEAS_K` per update.
        site: Site of each update (centre of the gate or of ``K_i``).
        gates: ``(T N, 8, 8)`` gates (identity where ``kind != GATE``).
        n: Number of sites.
    """

    kind: np.ndarray
    site: np.ndarray
    gates: np.ndarray
    n: int


def draw_symmetric_haar(
    n: int, t_steps: int, p_u: float, p_s: float, rng: np.random.Generator
) -> SymmetricHaarCircuit:
    """Draw ``t_steps * N`` updates with probabilities ``(p_u, p_s, p_t)``.

    Same rules as :func:`QELM.evaluation.symmetric_cluster.draw`.
    """
    if n < 4:
        raise ValueError(f"N must be >= 4, got {n}.")
    m = t_steps * n
    r = rng.random(m)
    kind = np.where(r < p_u, GATE, np.where(r < p_u + p_s, MEAS_X, MEAS_K))
    bulk = rng.integers(1, n - 1, size=m)
    every = rng.integers(0, n, size=m)
    site = np.where(kind == MEAS_X, every, bulk)
    gates = np.stack(
        [symmetric_haar_gate(rng) if k == GATE else np.eye(8) for k in kind]
    )
    return SymmetricHaarCircuit(kind=kind, site=site, gates=gates, n=n)


def _apply_three(k: np.ndarray, n: int, i: int, gate: np.ndarray) -> np.ndarray:
    """Apply ``gate`` on sites ``(i - 1, i, i + 1)`` to rows of ``k (2^N, cols)``."""
    a = i - 1
    v = k.reshape(2**a, 8, -1)
    return np.matmul(gate, v).reshape(k.shape)


def _apply_op(k: np.ndarray, n: int, op: np.ndarray, sites: list[int]) -> np.ndarray:
    """Apply a product of one-site operators ``op`` on ``sites`` (rows of ``k``)."""
    for q in sites:
        v = k.reshape(2**q, 2, -1)
        k = np.matmul(op, v).reshape(k.shape)
    return k


def symmetric_effects(
    circuit: SymmetricHaarCircuit, records: int, rng: np.random.Generator
) -> np.ndarray:
    """Normalised effects ``e = E / Tr E`` of Born records, ``(S, 2^N, 2^N)``.

    The input is maximally mixed; each record evolves ``K / sqrt(Tr K^dag K)``
    and draws each outcome with probability ``||Pi K||^2``.
    """
    n = circuit.n
    dim = 2**n
    out = np.empty((records, dim, dim), dtype=complex)
    for s in range(records):
        k = np.eye(dim, dtype=complex) / np.sqrt(dim)
        for j in range(circuit.kind.shape[0]):
            i = int(circuit.site[j])
            kind = int(circuit.kind[j])
            if kind == GATE:
                k = _apply_three(k, n, i, circuit.gates[j])
                continue
            if kind == MEAS_X:
                flipped = _apply_op(k, n, _X, [i])
            else:
                flipped = _apply_op(k, n, _Z, [i - 1, i + 1])
                flipped = _apply_op(flipped, n, _X, [i])
            plus = 0.5 * (k + flipped)
            p_plus = float(np.vdot(plus, plus).real)
            if rng.random() < p_plus:
                k = plus / np.sqrt(max(p_plus, 1e-300))
            else:
                minus = 0.5 * (k - flipped)
                k = minus / np.sqrt(max(1.0 - p_plus, 1e-300))
        e = k.conj().T @ k
        out[s] = e / np.trace(e).real
    return out
