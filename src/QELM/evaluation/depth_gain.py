"""Depth gain of the shot-limited QELM ``R^2`` (issue #438).

Circuit of :mod:`QELM.evaluation.range_readout` and #337 / #346: periodic
brickwork of random two-qubit Cliffords, a ``Z`` measurement of each site with
probability ``p`` after every half-layer, no final readout, one reference
(input) qubit per site in a Bell pair with it at ``t = 0``.

**The task.** Haar-random input states, flat linear Pauli targets, ``K`` shots
of the mid-circuit record, ridge at the matched ``lambda``. For ``K << 2^N``
its test ``R^2`` is ``K sigma^2 Tr J / D`` (#407, #418), and in Clifford
``Tr J = 2^{N - Delta} - 1``, so

    R^2(K; T) ~ K / (2^N + 1) * (2^N E[2^{-Delta(T)}] - 1) / (4^N - 1),

``Delta(T)`` being the entropy of the references after ``T`` half-layers.
Up to the ``K``- and ``N``-dependent prefactor, the score is
``E[2^{-Delta(T)}]``: the probability (Clifford: ``2^{-Delta}`` is the
fraction of the input space learned) that one shot carries information.

**The depth gain** is what the layers between ``T_1`` and ``T_2`` add,

    G(p) = E[2^{-Delta(T_2)}] - E[2^{-Delta(T_1)}],   T_i = alpha_i N.

``Delta(T)`` only decreases with ``T``, so ``G >= 0`` circuit by circuit.

:func:`delta_profile` returns ``Delta`` at several depths of one circuit, with
one ``stim`` run (the tableau is read at each checkpoint).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.clifford_ridge import (
    CliffordQELM,
    _reference_group,
    body_program,
    draw_circuit,
    with_mask,
)
from QELM.models.circuits.stabilizer import stabilizer_matrix


def delta_profile(
    circuit: CliffordQELM, depths: Sequence[int], seed: int = 0
) -> np.ndarray:
    """``Delta(T)`` (entropy of the references, bits) at each depth ``T``.

    Args:
        circuit: Gates and mask, of depth at least ``max(depths)``.
        depths: Increasing depths (numbers of half-layers), each even so that
            the brickwork parity of a segment is that of the full circuit.
        seed: Seed of the ``stim`` measurement outcomes (``Delta`` does not
            depend on them).

    Returns:
        ``int64`` array of ``Delta(T)``, one per depth.
    """
    n = circuit.N
    depths = [int(t) for t in depths]
    if any(t % 2 for t in depths) or sorted(depths) != depths:
        raise ValueError(f"Depths must be even and increasing, got {depths}.")
    if depths and depths[-1] > circuit.T:
        raise ValueError(f"Depth {depths[-1]} exceeds the circuit depth {circuit.T}.")
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(
        stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
    )
    out = np.zeros(len(depths), dtype=np.int64)
    start = 0
    for i, stop in enumerate(depths):
        if stop > start:
            segment = CliffordQELM(
                gates=circuit.gates[start:stop], measured=circuit.measured[start:stop]
            )
            sim.do_circuit(stim.Circuit(body_program(segment, final=False)))
            start = stop
        out[i] = n - _reference_group(stabilizer_matrix(sim), n).shape[0]
    return out


def sample(
    n: int, ps: Sequence[float], depths: Sequence[int], rng: np.random.Generator
) -> np.ndarray:
    """One circuit with nested masks ``u < p``: ``Delta``, ``(len(ps), len(depths))``.

    The gates and the uniform numbers ``u`` of the mask are drawn once, so the
    curves in ``p`` (and in ``T``) are correlated, which lowers the noise of
    differences.
    """
    t_max = max(depths)
    gates = draw_circuit(n, t_max, rng)
    u = rng.random((t_max, n))
    seed = int(rng.integers(2**31))
    return np.array([delta_profile(with_mask(gates, u, p), depths, seed) for p in ps])


def depth_gain(delta: np.ndarray, i1: int, i2: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of ``2^{-Delta(T_2)} - 2^{-Delta(T_1)}``.

    Args:
        delta: ``Delta`` of shape ``(n_circuits, n_p, n_depths)``.
        i1: Index of ``T_1`` in the depths.
        i2: Index of ``T_2``.

    Returns:
        ``(mean, sem)``, each of shape ``(n_p,)``.
    """
    g = 2.0 ** (-delta[..., i2].astype(float)) - 2.0 ** (-delta[..., i1].astype(float))
    m = g.shape[0]
    return g.mean(axis=0), g.std(axis=0, ddof=1) / np.sqrt(m)


# ---------------------------------------------------------------------------
# Control: source -> detector readout (input on one site A, records of a far B)
# ---------------------------------------------------------------------------


def _rank(code: np.ndarray) -> int:
    """GF(2) rank of ``(rows, N)`` Pauli codes (``x + 2 z``)."""
    from QELM.evaluation.range_readout import _as_ints, rank_of

    return rank_of(_as_ints(code))


def far_learnability(circuit: CliffordQELM, dist: int) -> np.ndarray:
    """Input on site ``u``, ridge on the records of the sites at distance ``>= dist``.

    For each site ``u`` the readable group ``G_B`` of the records of
    ``B = {j : |j - u| >= dist}`` (periodic distance, any time) is computed by
    :func:`QELM.evaluation.range_readout.window_groups` (the other mid-circuit
    measurements dephase). The number of independent Paulis of the input
    qubit ``u`` that ``G_B`` reads is returned for two states of the other
    inputs:

    - ``mixed`` (unknown inputs, ``I / 2``): strings of ``G_B`` supported on
      ``u`` only, ``dim G_B - rank(G_B without site u)``;
    - ``pure`` (known ``|0>``): strings whose part off ``u`` is ``Z``-type,
      ``rank[x_rest, u] - rank[x_rest]``.

    Returns:
        ``int64`` array ``(2, N)``: rows ``mixed``, ``pure``; values 0 or 1
        (a qubit has at most one stabilizer).
    """
    from QELM.evaluation.range_readout import window_groups

    n = circuit.N
    sites = np.arange(n)
    gap = np.abs(sites[None, :] - sites[:, None])
    members = np.minimum(gap, n - gap) >= dist
    code = window_groups(circuit, members)
    out = np.zeros((2, n), dtype=np.int64)
    for u in range(n):
        g = code[u]
        h = g.copy()
        h[:, u] = 0
        out[0, u] = _rank(g) - _rank(h)
        gx = g.copy()
        rest = sites != u
        gx[:, rest] &= 1
        gr = gx.copy()
        gr[:, u] = 0
        out[1, u] = _rank(gx) - _rank(gr)
    return out
