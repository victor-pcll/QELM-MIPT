"""Pauli-weight spectrum of the effect without final readout (#392).

Circuit and conventions of :mod:`QELM.evaluation.no_readout`: periodic
brickwork, a ``Z`` measurement of each site with probability ``p`` after
every half-layer, no final readout, one reference (input) qubit per site.
For one circuit and one record ``m``, ``rho = E_m / Tr E_m`` is the state of
the references and ``c_a = Tr[rho P_a]``. The Fourier weight splits by Pauli
weight ``k = |a|`` (number of sites where ``P_a`` is not the identity):

    W = sum_{a != 0} c_a^2 = sum_{k=1}^N W_k,    W_k = sum_{|a| = k} c_a^2,

and ``Delta = S_2 = N - log2(1 + W)``.

Normalised by the number ``d_k = C(N, k) 3^k`` of strings of weight ``k``,

    T(k) = E_m[W_k] / d_k

is the mean ``c_a^2`` over the strings of weight ``k``: the single-shot
``R^2`` of a weight-``k`` Pauli target, up to the factor ``w_a`` of the
encoding (theorem "variance totale" of the Pauli-variance note). Two exact
bounds frame it:

- ``rho`` pure: ``sum_{a on one site, != 0} c_a^2 <= 1``, so ``T(1) <= 1/3``;
  a product state has ``W_k = C(N, k)``, hence ``T(k) = 3^-k``;
- ``rho = I / 2^N`` (mixed phase, ``Delta = N``): ``W_k = 0`` for all ``k``.

**Haar.** ``W_k`` is read from the support-resolved weights of
:func:`~QELM.evaluation.no_readout.support_weights` (exact).

**Clifford.** ``rho`` is the normalised projector of the group ``G`` of the
effect, ``c_a^2 = 1`` on ``G`` and 0 elsewhere, so ``W_k`` is the number of
non-identity elements of ``G`` of weight ``k``: the ``2^r`` elements are
enumerated (exact; ``r = N - Delta``).
"""

from __future__ import annotations

from collections.abc import Sequence
from math import comb

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.clifford_ridge import (
    CliffordQELM,
    _reference_group,
    body_program,
    draw_circuit,
)
from QELM.evaluation.haar_mipt import evolve_kraus
from QELM.evaluation.no_readout import (
    _columns,
    _insert,
    interval,
    mask_of,
    region_weights,
    support_weights,
)
from QELM.models.circuits.stabilizer import stabilizer_matrix

#: Largest rank of the group enumerated in one block (``2^20`` elements).
_BLOCK = 20
#: Largest rank accepted by :func:`group_weight_spectrum`.
MAX_RANK = 30


def pauli_counts(n: int) -> np.ndarray:
    """``d_k = C(N, k) 3^k``, the number of Pauli strings of weight ``k``.

    Returns:
        Integer-valued float array of length ``N + 1`` (``d_0 = 1``).
    """
    return np.array([comb(n, k) * 3.0**k for k in range(n + 1)])


def weight_spectrum(rho: np.ndarray, n: int) -> np.ndarray:
    """``W_k`` of a state of ``N`` qubits, ``k = 0..N`` (``W_0 = c_I^2 = 1``).

    Args:
        rho: ``2^N x 2^N`` Hermitian matrix of trace 1 (or its transpose).
        n: Number of qubits.

    Returns:
        Array of length ``N + 1``; ``sum W = 2^N Tr rho^2``.
    """
    w = support_weights(rho, n)
    size = np.bitwise_count(np.arange(2**n, dtype=np.uint64)).astype(np.intp)
    return np.bincount(size, weights=w, minlength=n + 1)


def _pack(bits: np.ndarray) -> np.ndarray:
    """Rows of booleans (at most 64 columns) to ``uint64`` integers."""
    weights = np.left_shift(np.uint64(1), np.arange(bits.shape[1], dtype=np.uint64))
    return np.bitwise_or.reduce(
        np.where(bits, weights[None, :], np.uint64(0)), axis=1, initial=np.uint64(0)
    )


def _span(gens: np.ndarray) -> np.ndarray:
    """All ``2^g`` XOR combinations of the packed generators."""
    out = np.zeros(1, dtype=np.uint64)
    for g in gens:
        out = np.concatenate([out, out ^ g])
    return out


def group_weight_spectrum(group: np.ndarray, n: int) -> np.ndarray:
    """``W_k`` of the normalised projector of a Pauli group (Clifford).

    Args:
        group: ``[x | z]`` generators, shape ``(r, 2 N)``, independent, of a
            group without ``-I`` (phases do not enter ``c_a^2``).
        n: Number of qubits, at most 64.

    Returns:
        Array of length ``N + 1``: entry ``k`` is the number of elements of
        weight ``k`` (``W_0 = 1``, ``sum W = 2^r``).

    Raises:
        ValueError: If ``r > MAX_RANK`` or ``N > 64``.
    """
    r = group.shape[0]
    if n > 64:
        raise ValueError(f"n must be at most 64, got {n}.")
    if r > MAX_RANK:
        raise ValueError(f"Rank {r} > {MAX_RANK}: 2^r elements is too many.")
    g = np.asarray(group, dtype=bool)
    # The support of a product is not the OR of the supports: keep x and z.
    x, z = _pack(g[:, :n]), _pack(g[:, n:])
    head = min(r, _BLOCK)
    ax, az = _span(x[:head]), _span(z[:head])
    bx, bz = _span(x[head:]), _span(z[head:])
    out = np.zeros(n + 1)
    for u, v in zip(bx, bz, strict=True):
        size = np.bitwise_count((ax ^ u) | (az ^ v))
        out += np.bincount(size, minlength=n + 1)
    return out


def haar_weight_sample(
    n: int,
    p: float,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
    dtype: type = np.complex128,
) -> np.ndarray:
    """One Haar circuit and Born record: ``W_k`` at each checkpoint.

    Same circuit, record and random stream as
    :func:`QELM.evaluation.no_readout.haar_sample`.

    Returns:
        Array ``(len(checkpoints), N + 1)``.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    out = np.zeros((len(checkpoints), n + 1))
    for i, k, _ in evolve_kraus(n, p, checkpoints, rng, dtype):
        m = k[np.flatnonzero(np.any(k != 0, axis=1))]
        e = m.conj().T @ m  # rho of the inputs, transposed
        e /= np.trace(e).real
        out[i] = weight_spectrum(e, n)
    return out


def clifford_weight_sample(
    n: int, p: float, checkpoints: Sequence[int], rng: np.random.Generator
) -> np.ndarray:
    """One Clifford circuit: ``W_k`` at each checkpoint.

    Same circuit and random stream as
    :func:`QELM.evaluation.no_readout.clifford_sample`. The group, hence
    ``W_k``, does not depend on the outcomes.

    Returns:
        Array ``(len(checkpoints), N + 1)``.
    """
    cps = list(checkpoints)
    if any(c % 2 for c in cps):
        raise ValueError(f"Checkpoints must be even (bond parity), got {cps}.")
    t_max = cps[-1]
    gates = draw_circuit(n, t_max, rng)
    measured = rng.random((t_max, n)) < p
    sim = stim.TableauSimulator(seed=int(rng.integers(2**31)))
    prep = "\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n))
    sim.do_circuit(stim.Circuit(prep))
    out = np.zeros((len(cps), n + 1))
    t0 = 0
    for i, t1 in enumerate(cps):
        seg = CliffordQELM(gates=gates[t0:t1], measured=measured[t0:t1])
        sim.do_circuit(stim.Circuit(body_program(seg, final=False)))
        group = _reference_group(stabilizer_matrix(sim), n)
        out[i] = group_weight_spectrum(group, n)
        t0 = t1
    return out


def transfer(weights: np.ndarray, n: int) -> np.ndarray:
    """``T(k) = W_k / d_k`` (last axis ``k = 0..N``)."""
    return np.asarray(weights) / pauli_counts(n)


def mean_weight(weights: np.ndarray) -> np.ndarray:
    """``<k> = sum_k k W_k / sum_{k >= 1} W_k`` (``nan`` where ``W = 0``)."""
    w = np.asarray(weights, dtype=float)
    k = np.arange(w.shape[-1])
    tot = w[..., 1:].sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (w * k).sum(axis=-1) / tot, np.nan)


def delta_from_weights(weights: np.ndarray, n: int) -> np.ndarray:
    """``Delta = N - log2(sum_k W_k)`` (``W_0 = 1`` included)."""
    return n - np.log2(np.asarray(weights).sum(axis=-1))


# ---------------------------------------------------------------------------
# Spatial counterpart: the weight on intervals and the operator lengths
# ---------------------------------------------------------------------------
#
# The Pauli weight ``|a|`` ignores where the sites are. The spatial
# information sits in the weight of the strings supported *inside* an
# interval ``A`` of ``ell`` consecutive sites, ``1 + W_A = 2^{k_A}``, so
# ``k_A = ell - S_2(A)`` (``no_readout``). For a Clifford effect, ``k_A`` is the
# number of independent elements of ``G`` inside ``A``; in the clipped gauge
# of Li, Chen & Fisher (PRB 2019) a generator of length ``ell'`` lies in
# ``ell - ell' + 1`` of the intervals of length ``ell`` (when it fits), so
# the mean number of generators of length ``ell`` per site is the second
# difference ``rho(ell) = k(ell) - 2 k(ell - 1) + k(ell - 2)`` of the
# translation-averaged ``k(ell)``. The same formula, with ``S_2``, defines a
# length density for Haar.


def interval_ranks(group: np.ndarray, n: int) -> np.ndarray:
    """``k(ell)``: elements of ``G`` inside ``ell`` consecutive sites.

    Args:
        group: ``[x | z]`` generators, shape ``(r, 2 N)``, independent.
        n: Number of sites (periodic chain).

    Returns:
        Array of length ``N + 1``: entry ``ell`` is ``log2`` of the number of
        elements of ``G`` supported in an interval of length ``ell``,
        averaged over the ``N`` starts (``k(0) = 0``, ``k(N) = r``).
    """
    r = group.shape[0]
    cols = _columns(group, n)
    out = np.zeros(n + 1)
    out[n] = r
    for u in range(n):  # the complement is [u, u + c); A has length n - c
        pivots: dict[int, int] = {}
        for c in range(1, n):
            for v in cols[(u + c - 1) % n]:
                _insert(pivots, v)
            out[n - c] += r - len(pivots)
    out[1:n] /= n
    return out


def dense_interval_ranks(region: np.ndarray, n: int) -> np.ndarray:
    """``k(ell) = log2(1 + W_A)`` averaged over the intervals of length ``ell``.

    Args:
        region: Output of :func:`QELM.evaluation.no_readout.region_weights`.
        n: Number of sites.
    """
    out = np.zeros(n + 1)
    for ell in range(1, n + 1):
        out[ell] = np.mean(
            [np.log2(region[mask_of(interval(s, ell, n), n)]) for s in range(n)]
        )
    return out


def length_density(k: np.ndarray) -> np.ndarray:
    """``rho(ell) = k(ell) - 2 k(ell - 1) + k(ell - 2)``, ``ell = 1..N``.

    ``k(-1) = k(0) = 0``. Last axis is ``ell = 0..N``; the result has the
    same shape with ``rho(0) = 0``.
    """
    k = np.asarray(k, dtype=float)
    pad = np.concatenate([np.zeros(k.shape[:-1] + (1,)), k], axis=-1)
    out = np.zeros_like(k)
    out[..., 1:] = pad[..., 2:] - 2 * pad[..., 1:-1] + pad[..., :-2]
    return out


def clifford_interval_sample(
    n: int, p: float, checkpoints: Sequence[int], rng: np.random.Generator
) -> np.ndarray:
    """One Clifford circuit: ``k(ell)`` at each checkpoint (no enumeration).

    Same circuit and random stream as :func:`clifford_weight_sample`.

    Returns:
        Array ``(len(checkpoints), N + 1)``.
    """
    cps = list(checkpoints)
    if any(c % 2 for c in cps):
        raise ValueError(f"Checkpoints must be even (bond parity), got {cps}.")
    t_max = cps[-1]
    gates = draw_circuit(n, t_max, rng)
    measured = rng.random((t_max, n)) < p
    sim = stim.TableauSimulator(seed=int(rng.integers(2**31)))
    prep = "\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n))
    sim.do_circuit(stim.Circuit(prep))
    out = np.zeros((len(cps), n + 1))
    t0 = 0
    for i, t1 in enumerate(cps):
        seg = CliffordQELM(gates=gates[t0:t1], measured=measured[t0:t1])
        sim.do_circuit(stim.Circuit(body_program(seg, final=False)))
        out[i] = interval_ranks(_reference_group(stabilizer_matrix(sim), n), n)
        t0 = t1
    return out


def haar_interval_sample(
    n: int,
    p: float,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
    dtype: type = np.complex128,
) -> np.ndarray:
    """One Haar circuit and record: ``W_k`` and ``k(ell)`` at each checkpoint.

    Same random stream as :func:`haar_weight_sample`.

    Returns:
        Array ``(len(checkpoints), 2 (N + 1))``: ``W_k`` then ``k(ell)``.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    out = np.zeros((len(checkpoints), 2 * (n + 1)))
    for i, k, _ in evolve_kraus(n, p, checkpoints, rng, dtype):
        m = k[np.flatnonzero(np.any(k != 0, axis=1))]
        e = m.conj().T @ m
        e /= np.trace(e).real
        out[i, : n + 1] = weight_spectrum(e, n)
        out[i, n + 1 :] = dense_interval_ranks(region_weights(e, n), n)
    return out
