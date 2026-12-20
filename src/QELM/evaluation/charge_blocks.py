"""Charge and intra-sector blocks of the Fisher frame ``J`` (issue #467).

Setting: the Born-weighted frame of :mod:`QELM.evaluation.born_spectrum`,
``J = E_m[c(m) c(m)^T]`` with ``c_a(m) = Tr[e_m P_a]``, ``e_m = E_m / Tr E_m``
and the records drawn with the Born rule of the maximally mixed input. When
every gate and every ``Z`` measurement commutes with a charge ``Q``
(``gates="z2"``: the parity ``P = prod_i Z_i``; ``gates="u1"``: the number
of ones ``Q = sum_i (1 - Z_i) / 2``), every effect is block diagonal over
the sectors ``q`` (projectors ``Pi_q``, dimensions ``d_q``):

    e_m = sum_q pi_q(m) sigma_q(m),     pi_q(m) = Tr[Pi_q E_m] / Tr E_m,

``pi(m)`` the posterior of the charge given the record (prior
``pi0_q = d_q / d``) and ``sigma_q(m)`` the normalised block of sector ``q``.
Split ``e_m = e_C + e_perp`` with ``e_C = sum_q pi_q Pi_q / d_q`` (the part in
the centre ``span{Pi_q}``). The two parts are Hilbert-Schmidt orthogonal, so
with ``W(m) = d Tr[e_m^2] - 1 = |c(m)|^2`` (identity excluded):

    W(m) = chi2(m) + W_perp(m),
    chi2(m)   = d sum_q pi_q^2 / d_q - 1           (chi^2 divergence pi || pi0),
    W_perp(m) = d sum_q pi_q^2 (Tr sigma_q^2 - 1/d_q).

Averaged over records, ``Tr J = Tr J_C + Tr J_perp`` with ``Tr J_C = E[chi2]``
the trace of ``J`` on the centre (dimension 1 for ``z2``, ``N`` for ``u1``)
and ``Tr J_perp = E[W_perp]``. Two consequences:

- ``z2``: the centre is the single string ``P``, and record by record
  ``c_P(m) = pi_even - pi_odd``, so ``J_PP = 1 - E[Var(P | m)]``.
- ``u1``: along the unit vector ``v_Q`` of ``sum_i Z_i`` in Pauli
  coordinates, the law of total variance gives
  ``v_Q^T J v_Q = 1 - E[Var(Q | m)] / Var_0(Q)``, ``Var_0(Q) = N / 4``
  (an identity of the Born average, not of each record).

``chi2`` is at most ``1 / min_q pi0_q - 1`` while ``W`` reaches ``2^N - 1``:
the charge part is a vanishing share of ``Tr J`` at large ``N`` once the
sectors purify. The charge-sharpening order parameter lives in the centre
block, not in the trace. Everything here is exact linear algebra on dense
effects, for ``N`` up to about 10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit, apply_half_layer
from QELM.evaluation.fisher_anatomy import pauli_coordinates

Symmetry = Literal["z2", "u1"]


def _check_symmetry(symmetry: str) -> None:
    if symmetry not in ("z2", "u1"):
        raise ValueError(f"symmetry must be 'z2' or 'u1', got {symmetry!r}.")


def sector_labels(n: int, symmetry: Symmetry) -> np.ndarray:
    """Sector index of every computational basis state.

    Args:
        n: Number of qubits (qubit 0 the most significant bit).
        symmetry: ``"u1"``: the number of ones ``q`` (sectors ``0..n``);
            ``"z2"``: its parity (sector 0 even, 1 odd).

    Returns:
        Integer array of length ``2^n``.
    """
    _check_symmetry(symmetry)
    ones = np.array([bin(x).count("1") for x in range(2**n)], dtype=np.int64)
    return ones if symmetry == "u1" else ones % 2


def charge_values(n: int, symmetry: Symmetry) -> np.ndarray:
    """Value of the charge in each sector.

    ``"u1"``: ``Q = q`` (number of ones), ``q = 0..n``. ``"z2"``: the
    eigenvalue of ``P = prod_i Z_i``, ``+1`` (even) and ``-1`` (odd).
    """
    _check_symmetry(symmetry)
    if symmetry == "u1":
        return np.arange(n + 1, dtype=np.float64)
    return np.array([1.0, -1.0])


def prior(n: int, symmetry: Symmetry) -> np.ndarray:
    """Sector weights ``d_q / 2^n`` of the maximally mixed input."""
    labels = sector_labels(n, symmetry)
    return np.bincount(labels, minlength=len(charge_values(n, symmetry))) / 2**n


@dataclass(frozen=True)
class ChargeSplit:
    """Per-record split of the Pauli weight ``W(m)`` (module docstring).

    Attributes:
        posterior: ``(S, n_sectors)`` posterior ``pi_q(m)`` of the charge.
        prior: ``(n_sectors,)`` prior ``d_q / d``.
        purity: ``(S, n_sectors)`` ``Tr sigma_q(m)^2`` (``nan`` where
            ``pi_q(m) = 0``).
        w: ``(S,)`` ``W(m) = d Tr e_m^2 - 1``.
        chi2: ``(S,)`` charge part ``d sum_q pi_q^2 / d_q - 1``.
        w_perp: ``(S,)`` intra-sector part.
        off_block: ``(S,)`` ``d`` times the squared norm of the blocks of
            ``e_m`` between different sectors; 0 for a symmetric circuit,
            and ``w = chi2 + w_perp + off_block`` always.
        mean: ``(S,)`` posterior mean of the charge.
        var: ``(S,)`` posterior variance of the charge.
    """

    posterior: np.ndarray
    prior: np.ndarray
    purity: np.ndarray
    w: np.ndarray
    chi2: np.ndarray
    w_perp: np.ndarray
    off_block: np.ndarray
    mean: np.ndarray
    var: np.ndarray


def charge_split(effects: np.ndarray, symmetry: Symmetry) -> ChargeSplit:
    """Split the Pauli weight of each effect into charge and intra-sector parts.

    Args:
        effects: ``(S, 2^N, 2^N)`` effects (normalised or not), qubit 0 the
            most significant bit.
        symmetry: ``"z2"`` or ``"u1"``.

    Returns:
        The :class:`ChargeSplit`.
    """
    s, dim, _ = effects.shape
    n = dim.bit_length() - 1
    labels = sector_labels(n, symmetry)
    values = charge_values(n, symmetry)
    pi0 = prior(n, symmetry)
    n_sec = len(values)
    tr = np.einsum("sii->s", effects).real
    e = effects / tr[:, None, None]
    diag = np.einsum("sii->si", e).real
    posterior = np.stack([diag[:, labels == q].sum(axis=1) for q in range(n_sec)], 1)
    total_sq = np.einsum("sij,sij->s", e.conj(), e).real
    block_sq = np.zeros((s, n_sec))
    for q in range(n_sec):
        idx = np.flatnonzero(labels == q)
        blk = e[:, idx[:, None], idx[None, :]]
        block_sq[:, q] = np.einsum("sij,sij->s", blk.conj(), blk).real
    dq = pi0 * dim
    with np.errstate(invalid="ignore", divide="ignore"):
        purity = np.where(posterior > 0, block_sq / posterior**2, np.nan)
    chi2 = dim * np.sum(posterior**2 / dq, axis=1) - 1.0
    w_perp = dim * np.sum(block_sq - posterior**2 / dq, axis=1)
    off_block = dim * (total_sq - block_sq.sum(axis=1))
    mean = posterior @ values
    var = posterior @ values**2 - mean**2
    return ChargeSplit(
        posterior=posterior,
        prior=pi0,
        purity=purity,
        w=dim * total_sq - 1.0,
        chi2=chi2,
        w_perp=w_perp,
        off_block=off_block,
        mean=mean,
        var=var,
    )


def center_basis(n: int, symmetry: Symmetry) -> np.ndarray:
    """Orthonormal basis of the centre in Pauli coordinates (identity excluded).

    The span of the traceless parts of the sector projectors ``Pi_q``,
    written in the coordinates ``c_a = Tr[O P_a]`` of
    :func:`fisher_anatomy.pauli_coordinates` (``a != 0``).

    Returns:
        ``(4^n - 1, k)`` matrix with orthonormal columns, ``k = 1`` for
        ``"z2"`` and ``n`` for ``"u1"``.
    """
    labels = sector_labels(n, symmetry)
    n_sec = len(charge_values(n, symmetry))
    projectors = np.stack(
        [np.diag((labels == q).astype(np.float64)) for q in range(n_sec)]
    )
    coords = pauli_coordinates(projectors)[:, 1:].T
    u, sv, _ = np.linalg.svd(coords, full_matrices=False)
    rank = int(np.sum(sv > 1e-9 * sv[0]))
    return np.ascontiguousarray(u[:, :rank])


def charge_direction(n: int, symmetry: Symmetry) -> np.ndarray:
    """Unit vector of the charge observable in Pauli coordinates (no identity).

    ``"z2"``: the string ``Z...Z``; ``"u1"``: ``sum_i Z_i / sqrt(n)``.
    """
    _check_symmetry(symmetry)
    v = np.zeros(4**n - 1)
    if symmetry == "z2":
        v[4**n - 2] = 1.0  # index sum_q 3 * 4^(n-1-q) = 4^n - 1, minus the identity
    else:
        for q in range(n):
            v[3 * 4 ** (n - 1 - q) - 1] = 1.0 / np.sqrt(n)
    return v


def enumerate_effects(circuit: HaarCircuit, max_records: int = 4096) -> np.ndarray:
    """Every effect ``E_m = K_m^dagger K_m`` of a circuit, unnormalised.

    The Born probability of record ``m`` for the maximally mixed input is
    ``Tr E_m / 2^N``; they sum to 1. Records are ordered by their outcomes
    in time order, outcome 0 first.

    Args:
        circuit: The circuit (any gate family).
        max_records: Refuse circuits with more records (``2^`` number of
            measurements).

    Returns:
        ``(2^k, 2^N, 2^N)`` complex array, ``k`` the number of measurements.

    Raises:
        ValueError: If ``2^k > max_records``.
    """
    n = circuit.n
    dim = 2**n
    k_meas = int(circuit.mask.sum())
    if 2**k_meas > max_records:
        raise ValueError(f"{2**k_meas} records exceed max_records = {max_records}.")
    k = np.eye(dim, dtype=np.complex128)[None]
    for t in range(circuit.depth):
        b = k.shape[0]
        flat = np.moveaxis(k, 0, 2).reshape(dim, dim * b)
        flat = apply_half_layer(flat, n, t, circuit.gates[t])
        k = np.moveaxis(flat.reshape(dim, dim, b), 2, 0)
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            v = k.reshape(k.shape[0], 2**site, 2, -1)
            zero = v.copy()
            zero[:, :, 1] = 0.0
            one = v.copy()
            one[:, :, 0] = 0.0
            k = np.stack([zero, one], axis=1).reshape(-1, dim, dim)
    return np.matmul(k.conj().transpose(0, 2, 1), k)
