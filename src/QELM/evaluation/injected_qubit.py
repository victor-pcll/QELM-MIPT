"""Learnability of an injected qubit from the mid-circuit record (issue #398).

QELM analogue of the local probe of Gullans and Huse: in the periodic Clifford
brickwork of #337, a fresh input qubit replaces site ``site`` just before the
gates of layer ``t0`` (the old qubit of that site is discarded), and the record
is the mid-circuit bits only (no final readout). The target is a Pauli ``Q`` of
the fresh qubit.

In the Heisenberg picture the parity of a set ``S`` of bits back-propagates to
a string on the ``N`` old input qubits and the fresh one (:func:`injection_maps`);
the readout of order ``k`` reads ``Q`` iff ``Q (x) I_old = B S`` for an alive
``S`` with ``|S| <= k``. The minimal order

    k*(Q) = min { |S| : S alive, B S = Q (x) I_old }

is computed exactly by :func:`min_order`, the dynamic programme of
:func:`QELM.evaluation.readout_locality.min_parity_weights` extended to the
injection: walk from the last layer down to ``t0`` with a table over the
``4^N`` strings, keep at the injection the strings whose component on
``site`` is ``Q`` and drop that component (it belongs to the fresh qubit),
then walk down to ``t = 0``, where the string on the old qubits must be ``I``.
"""

from __future__ import annotations

import numpy as np

from QELM.evaluation.clifford_ridge import (
    CliffordQELM,
    bit_times,
    heisenberg_table,
    periodic_bonds,
)
from QELM.evaluation.readout_locality import INF

PAULIS = {"X": 1, "Z": 2, "Y": 3}


def injection_maps(
    circuit: CliffordQELM, t0: int, site: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GF(2) maps of the mid-circuit bits with a qubit injected at ``t0``.

    Returns:
        ``A`` ``(n_mid, n_mid)`` bool (dephasing constraints), ``B``
        ``(2 (N + 1), n_mid)`` bool (rows ``[x | z]``, qubit ``N`` is the
        fresh one) and the site of each bit. ``S`` is alive iff ``A S = 0``.
    """
    table = heisenberg_table()
    n, t_steps = circuit.N, circuit.T
    steps, sites = bit_times(circuit)
    mid = steps < t_steps
    steps, sites = steps[mid], sites[mid]
    code = np.zeros((steps.size, n + 1), dtype=np.int64)
    rows: list[np.ndarray] = []
    for t in reversed(range(t_steps)):
        for k in np.flatnonzero(circuit.measured[t]):
            rows.append((code[:, k] == 1) | (code[:, k] == 3))
        new = steps == t
        code[new, sites[new]] ^= 2
        for g, (a, b) in zip(circuit.gates[t], periodic_bonds(n, t), strict=True):
            out = table[int(g), 4 * code[:, a] + code[:, b]]
            code[:, a], code[:, b] = out // 4, out % 4
        if t == t0:
            code[:, n] = code[:, site]
            code[:, site] = 0
    x = (code == 1) | (code == 3)
    z = code >= 2
    b_map = np.concatenate([x, z], axis=1).T
    a_map = np.array(rows, dtype=bool).reshape(len(rows), steps.size)
    return a_map, b_map, sites


def _measure(d: np.ndarray, k: int) -> None:
    """A measurement of site ``k``: dephase ``x_k = 1``, then let its bit in."""
    v = np.moveaxis(d, k, 0)
    v[1] = INF
    v[3] = INF
    moved = np.minimum(v[[2, 3, 0, 1]].astype(np.int16) + 1, INF).astype(np.uint8)
    np.minimum(v, moved, out=v)


def _gate(d: np.ndarray, g: int, a: int, b: int, table: np.ndarray) -> np.ndarray:
    v = np.moveaxis(d, (a, b), (0, 1))
    shape = v.shape
    flat = v.reshape(16, -1)
    new = np.empty_like(flat)
    new[table[g]] = flat
    return np.moveaxis(new.reshape(shape), (0, 1), (a, b)).copy()


def _layer(
    d: np.ndarray, circuit: CliffordQELM, t: int, table: np.ndarray
) -> np.ndarray:
    for k in np.flatnonzero(circuit.measured[t]):
        _measure(d, int(k))
    for g, (a, b) in zip(circuit.gates[t], periodic_bonds(circuit.N, t), strict=True):
        d = _gate(d, int(g), a, b, table)
    return d


def min_order(circuit: CliffordQELM, t0: int, site: int = 0) -> dict[str, int]:
    """Exact ``k*(Q)`` for ``Q = X, Z, Y`` of the injected qubit.

    Returns:
        ``{"X": k, "Z": k, "Y": k}`` with :data:`INF` (255) where ``Q`` is not
        learnable from the mid-circuit record.
    """
    table = heisenberg_table()
    n = circuit.N
    d = np.full((4,) * n, INF, dtype=np.uint8)
    d[(0,) * n] = 0
    for t in reversed(range(t0, circuit.T)):
        d = _layer(d, circuit, t, table)
    out = {}
    for name, q in PAULIS.items():
        f = np.full_like(d, INF)
        fv, dv = np.moveaxis(f, site, 0), np.moveaxis(d, site, 0)
        fv[0] = dv[q]
        for t in reversed(range(t0)):
            f = _layer(f, circuit, t, table)
        out[name] = int(f[(0,) * n])
    return out
