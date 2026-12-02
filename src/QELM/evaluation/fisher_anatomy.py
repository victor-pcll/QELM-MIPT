"""Anatomy of the Born-weighted Fisher frame ``J`` against ``p`` (issue #413).

Setting of :mod:`QELM.evaluation.born_spectrum` (#407): a periodic brickwork
with fixed gates and measured sites, a ``Z`` measurement of each site with
probability ``p`` after every half-layer, no final readout, records drawn
with the Born rule of the maximally mixed input. For a record ``m`` with
normalised effect ``e_m = E_m / Tr E_m``,

    c_a(m) = Tr[e_m P_a],        J = E_{m ~ Born}[c(m) c(m)^T],

with ``a`` the ``4^N - 1`` non-identity Pauli strings of the input. This
module goes beyond the spectrum of #407: it keeps the Pauli coordinates
``c(m)`` and resolves ``J`` by **Pauli weight** ``|a|`` and by the **pairs of
the first layer** touched by ``a``.

**Exact structure of the circuit average.** The effect is
``E_m = U_1^dagger E'_m U_1``, with ``U_1`` the first half-layer of
independent two-qubit Haar gates on the bonds ``(0, 1), (2, 3), ...``, and
the Born weight ``Tr E_m`` does not depend on ``U_1``. Averaging ``c_a c_b``
over ``U_1`` (a 2-design on each pair) gives ``delta_{ab}`` times a function
of the pairs touched by ``a``: ``E_circuits[J]`` is **diagonal** in the Pauli
basis and constant on the strings with the same pair support, while one
circuit's ``J`` is not. The quenched spectrum (one circuit) and the annealed
one (``E[J]``) are therefore different objects.

**Clifford gates.** With Clifford gates the effects are stabilizer
projectors: ``c_a(m) = ±1`` on the non-identity elements of one group whose
support does not depend on ``m``, ``0`` elsewhere, and the signs of the
generators are uniform. Then ``J`` is the orthogonal projector on these
strings: every non-zero eigenvalue is 1 and ``rank J = Tr J = E[W]``.

**Estimators.** From ``S`` records, either the dense ``J_S = c^T c / S``
(``N <= 6``, ``4^N - 1 <= 4095`` rows) or the ``S x S`` Gram matrices
``G_w = c_w c_w^T`` of each weight (any ``N``). Both give the same numbers.
Quadratic quantities (``Tr J^2``, the Frobenius norms of the weight blocks,
the diagonal mass ``sum_a J_aa^2``) are reported unbiased: the terms of one
record with itself are removed (U-statistics over pairs of distinct records).
The spectrum of ``J_S`` is biased (rank at most ``S``, small eigenvalues
pushed to 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.evaluation.effect_rank import heisenberg_transfer, measure_site
from QELM.models.circuits.clifford import random_clifford_gate
from QELM.models.circuits.stabilizer import periodic_bonds

_PAULI = np.array(
    [
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
        [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]],
    ],
    dtype=complex,
)
"""``I, X, Y, Z`` (indices 0 to 3)."""


# ---------------------------------------------------------------------------
# Pauli coordinates and labels
# ---------------------------------------------------------------------------


def pauli_coordinates(effects: np.ndarray) -> np.ndarray:
    """``Tr[e P_a]`` for every Pauli string ``a`` (identity included).

    Index of ``P_{a_0} (x) ... (x) P_{a_{N-1}}``: ``sum_q a_q 4^(N-1-q)``
    (qubit 0 the most significant digit, digits ``I, X, Y, Z = 0..3``), the
    convention of :mod:`QELM.evaluation.effect_rank`.

    Args:
        effects: ``(S, 2^N, 2^N)`` Hermitian matrices, qubit 0 the most
            significant bit.

    Returns:
        Real ``(S, 4^N)`` array.
    """
    s, dim, _ = effects.shape
    n = dim.bit_length() - 1
    # t[s, i_0..i_{N-1}, j_0..j_{N-1}] -> contract (i_q, j_q) with P_a[j_q, i_q].
    t = effects.astype(np.complex128).reshape((s,) + (2,) * (2 * n))
    for q in range(n):
        # Axes now: s, a_0..a_{q-1} (done), i_q..i_{N-1}, j_q..j_{N-1}.
        i_ax = 1 + q
        j_ax = 1 + q + (n - q)
        t = np.tensordot(t, _PAULI, axes=([i_ax, j_ax], [2, 1]))
        # tensordot puts the new axis a_q last: move it after a_{q-1}.
        t = np.moveaxis(t, -1, 1 + q)
    return np.ascontiguousarray(t.reshape(s, 4**n).real)


def pauli_weights(n: int) -> np.ndarray:
    """Weight ``|a|`` (number of non-identity factors) of every string."""
    digits = np.indices((4,) * n).reshape(n, -1)
    return np.asarray(np.sum(digits != 0, axis=0))


def pair_supports(n: int) -> np.ndarray:
    """Pairs ``(2k, 2k + 1)`` of the first half-layer touched by each string.

    Returns:
        Integer bit masks, bit ``k`` set when the string acts on site ``2k``
        or ``2k + 1``.
    """
    digits = np.indices((4,) * n).reshape(n, -1) != 0
    out = np.zeros(4**n, dtype=np.int64)
    for k in range(n // 2):
        out |= (digits[2 * k] | digits[2 * k + 1]).astype(np.int64) << k
    return out


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------


def draw_clifford_circuit(
    n: int, p: float, depth: int, rng: np.random.Generator
) -> HaarCircuit:
    """Same brickwork as :func:`born_spectrum.draw_circuit`, Clifford gates."""
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    gates = tuple(
        tuple(random_clifford_gate(rng) for _ in periodic_bonds(n, t))
        for t in range(depth)
    )
    mask = rng.random((depth, n)) < p
    return HaarCircuit(n=n, gates=gates, mask=mask)


def _apply_bond(
    basis: np.ndarray, n: int, bond: tuple[int, int], r: np.ndarray
) -> np.ndarray:
    """``E -> U^dagger E U`` on the Pauli rows of ``basis``, bond ``(a, b)``.

    ``r`` is :func:`heisenberg_transfer` of the gate, whose basis is
    ``|q_a q_b>`` (first factor on site ``a``, also for the bond
    ``(N - 1, 0)``).
    """
    a, b = bond
    rows = basis.shape[0]
    t = basis.reshape((rows,) + (4,) * n)
    t = np.tensordot(r.reshape(4, 4, 4, 4), t, axes=([2, 3], [1 + a, 1 + b]))
    # Result axes: a', b', rows, other sites in order; put them back.
    others = [q for q in range(n) if q not in (a, b)]
    order = [0] * (n + 1)
    order[0] = 2
    order[1 + a] = 0
    order[1 + b] = 1
    for k, q in enumerate(others):
        order[1 + q] = 3 + k
    return np.ascontiguousarray(np.transpose(t, order)).reshape(rows, 4**n)


def span_dimension(circuit: HaarCircuit, tol: float = 1e-6) -> int:
    """Exact dimension ``D`` of the span of the effects of a circuit.

    Backward (Heisenberg) recursion of :mod:`QELM.evaluation.effect_rank`,
    for the periodic bonds of :func:`periodic_bonds` and **no** final
    readout: the span starts as ``{I}`` after the last layer. Since the
    identity is in the span, ``rank J = D - 1``.

    Args:
        circuit: The circuit.
        tol: Relative tolerance of every rank.

    Returns:
        ``D``.
    """
    n = circuit.n
    basis = np.zeros((1, 4**n))
    basis[0, 0] = 1.0
    for t in reversed(range(circuit.depth)):
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            basis = measure_site(basis, n, int(site), tol)
        bonds = periodic_bonds(n, t)
        for bond, gate in zip(reversed(bonds), reversed(circuit.gates[t])):
            basis = _apply_bond(basis, n, bond, heisenberg_transfer(gate))
    return int(basis.shape[0])


# ---------------------------------------------------------------------------
# Statistics of J
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Labels:
    """Weight and pair-support labels of the non-identity strings."""

    weight: np.ndarray
    pairs: np.ndarray

    @classmethod
    def of(cls, n: int) -> Labels:
        """Labels of the ``4^N - 1`` non-identity strings of ``n`` qubits."""
        return cls(weight=pauli_weights(n)[1:], pairs=pair_supports(n)[1:])


def _unbiased(full: float, self_terms: float, s: int) -> float:
    """``E`` over distinct pairs from ``S^2 X_S`` and the ``S`` self terms."""
    return float((full - self_terms) / (s * (s - 1)))


def frame_statistics(
    c: np.ndarray, labels: Labels, dense: bool, top: int = 64
) -> dict[str, Any]:
    """All the statistics of ``J`` from the coordinates of ``S`` records.

    Args:
        c: ``(S, 4^N - 1)`` coordinates ``c_a(m_s)`` (identity removed).
        labels: :meth:`Labels.of` ``(N)``.
        dense: Build ``J_S`` (``(4^N - 1)``-square); otherwise use the
            ``S x S`` Gram matrices of each weight.
        top: Number of leading eigenvectors whose weight content is kept.

    Returns:
        Dictionary with

        - ``records`` ``S``; ``weight_rec``: ``W(m_s) = |c(m_s)|^2``;
        - ``tr_j`` (``E[W]``), ``tr_j2`` (unbiased), ``tr_j2_plugin``
          (``Tr J_S^2``), ``diag_mass`` (unbiased ``sum_a J_aa^2``);
        - ``mu``: eigenvalues of ``J_S``, decreasing (non-zero part:
          ``min(S, 4^N - 1)`` values); ``mu_half``: the same for the first
          ``S / 2`` records;
        - ``block_trace[w]``: ``sum_{|a| = w} J_aa`` (index ``w = 0..N``,
          entry 0 is 0); ``block_frob[w][w']``: unbiased
          ``||J_{w w'}||_F^2``;
        - ``pair_trace[mask]``: ``sum_a J_aa`` over the strings of each pair
          support (``2^(N/2)`` entries, entry 0 is 0);
        - ``eig_mean_weight``: ``sum_a |a| v_k[a]^2`` for every eigenvector
          ``v_k`` of ``J_S`` (same order as ``mu``, 0 for null ones);
        - ``eig_weight_content``: ``(top, N + 1)`` weight content of the
          ``top`` leading eigenvectors.
    """
    s, m = c.shape
    if s < 4:
        raise ValueError("Need at least 4 records.")
    w_lab = labels.weight
    n = int(w_lab.max())
    if m != w_lab.size:
        raise ValueError("c and labels disagree on 4^N - 1.")
    c = np.asarray(c, dtype=np.float64)
    weight_rec = np.einsum("sa,sa->s", c, c)
    tr_j = float(weight_rec.mean())
    # Squared norm of each weight class of each record: (S, N + 1).
    nw = np.zeros((s, n + 1))
    for w in range(1, n + 1):
        cw = c[:, w_lab == w]
        nw[:, w] = np.einsum("sa,sa->s", cw, cw)
    c2 = c**2
    diag_j = c2.mean(axis=0)
    block_trace = np.bincount(w_lab, weights=diag_j, minlength=n + 1)
    pair_trace = np.bincount(labels.pairs, weights=diag_j, minlength=2 ** (n // 2))
    diag_self = float(np.sum(c2**2))
    diag_mass = _unbiased(float(np.sum((c2.sum(axis=0)) ** 2)), diag_self, s)
    frob_self = nw.T @ nw  # sum_s n_w(s) n_w'(s)
    out: dict[str, Any] = {"records": s}
    if dense:
        j_s = (c.T @ c) / s
        # S^2 ||J_S,ww'||^2 for every pair of weights.
        full = np.zeros((n + 1, n + 1))
        sq = j_s**2
        for w in range(1, n + 1):
            rw = sq[w_lab == w]
            for v in range(1, n + 1):
                full[w, v] = s * s * float(rw[:, w_lab == v].sum())
        mu, vec = np.linalg.eigh(j_s)
        mu, vec = np.clip(mu[::-1], 0.0, None), vec[:, ::-1]
        content = np.zeros((m, n + 1))
        sq_vec = vec**2
        for w in range(1, n + 1):
            content[:, w] = sq_vec[w_lab == w].sum(axis=0)
        half = c[: s // 2]
        mu_half = np.clip(np.linalg.eigvalsh(half.T @ half / (s // 2))[::-1], 0, None)
        tr_j2_plugin = float(np.sum(sq))
    else:
        grams = []
        for w in range(1, n + 1):
            cw = c[:, w_lab == w]
            grams.append(cw @ cw.T)
        g = np.sum(grams, axis=0)
        full = np.zeros((n + 1, n + 1))
        for w in range(1, n + 1):
            for v in range(w, n + 1):
                val = float(np.sum(grams[w - 1] * grams[v - 1]))
                full[w, v] = full[v, w] = val
        lam, u = np.linalg.eigh(g / s)
        lam, u = lam[::-1], u[:, ::-1]
        mu = np.clip(lam, 0.0, None)
        content = np.zeros((s, n + 1))
        good = mu > 1e-12 * max(mu[0], 1e-300)
        for w in range(1, n + 1):
            q = np.einsum("sk,st,tk->k", u, grams[w - 1], u) / s
            content[good, w] = q[good] / mu[good]
        mu_half = np.clip(np.linalg.eigvalsh(g[: s // 2, : s // 2] / (s // 2)), 0, None)
        mu_half = mu_half[::-1]
        tr_j2_plugin = float(np.sum(g**2)) / s**2
    block_frob = (full - frob_self) / (s * (s - 1))
    block_frob[0, :] = 0.0
    block_frob[:, 0] = 0.0
    tr_j2 = float(block_frob.sum())
    mean_w = content @ np.arange(n + 1)
    out.update(
        weight_rec=weight_rec,
        tr_j=tr_j,
        tr_j2=tr_j2,
        tr_j2_plugin=tr_j2_plugin,
        diag_mass=diag_mass,
        mu=mu,
        mu_half=mu_half,
        block_trace=block_trace,
        block_frob=block_frob,
        pair_trace=pair_trace,
        eig_mean_weight=mean_w,
        eig_weight_content=content[:top],
    )
    return out


def numerical_rank(mu: np.ndarray, rtol: float = 1e-9) -> int:
    """Eigenvalues above ``rtol`` times the largest one."""
    mu = np.asarray(mu)
    if mu.size == 0 or mu.max() <= 0:
        return 0
    return int(np.sum(mu > rtol * mu.max()))


def summary_scalars(stats: dict[str, Any], n: int) -> dict[str, float]:
    """Scalar summary of :func:`frame_statistics` for one circuit.

    ``mu_bar = Tr J^2 / Tr J``, participation ratio ``PR = (Tr J)^2 / Tr J^2``
    (number of directions that carry the trace), diagonal fraction
    ``sum_a J_aa^2 / Tr J^2`` (1 for a diagonal ``J``), the record averages of
    ``Delta = N - log2(1 + W)`` and of ``2^-Delta``.
    """
    w = np.asarray(stats["weight_rec"])
    delta = n - np.log2(1.0 + w)
    tr_j, tr_j2 = stats["tr_j"], stats["tr_j2"]
    return {
        "tr_j": float(tr_j),
        "tr_j2": float(tr_j2),
        "mu_bar": float(tr_j2 / tr_j) if tr_j > 0 else 0.0,
        "pr": float(tr_j**2 / tr_j2) if tr_j2 > 0 else 0.0,
        "diag_fraction": float(stats["diag_mass"] / tr_j2) if tr_j2 > 0 else 0.0,
        "rank_s": float(numerical_rank(stats["mu"])),
        "mu_max": float(np.max(stats["mu"])),
        "delta_mean": float(delta.mean()),
        "two_minus_delta": float(np.mean(2.0**-delta)),
        "w_std": float(w.std()),
    }


def unshadowed_measurements(mask: np.ndarray) -> int:
    """Measurements with no earlier measurement in their past light cone.

    For such a measurement of site ``s`` after half-layer ``t``, the input
    observable ``O = V^dagger Z_s V`` (``V`` the gates of its past cone) is
    read out exactly by every record: ``Tr[e_m O] = ±1``. These observables
    commute, so the ``k`` of them generate ``2^k - 1`` non-identity directions
    with ``c . v = ±1``: eigenvalues of ``J`` equal to 1, the largest possible
    value (``J <= 1`` by Cauchy-Schwarz, ``(Tr E O)^2 <= Tr E Tr E O^2``).

    Args:
        mask: Boolean ``(T, N)``, the measured sites after each half-layer of
            the periodic brickwork (:func:`periodic_bonds`).

    Returns:
        ``k``.
    """
    mask = np.asarray(mask, dtype=bool)
    depth, n = mask.shape
    count = 0
    for t in range(depth):
        for s in np.flatnonzero(mask[t]).tolist():
            cone = {int(s)}
            free = True
            for tp in range(t, -1, -1):
                if tp < t and any(mask[tp, q] for q in cone):
                    free = False
                    break
                for a, b in periodic_bonds(n, tp):
                    if a in cone or b in cone:
                        cone |= {a, b}
            count += free
    return count
