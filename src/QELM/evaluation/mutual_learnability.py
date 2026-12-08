"""Mutual learnability of two distant regions from three ridge scores (issue #443).

Clifford brickwork of :mod:`QELM.evaluation.range_readout` (periodic, ``Z``
measurement of each site with probability ``p`` after every half-layer, no
final readout, one reference (input) qubit per site).

**From scores to ranks.** For a set ``X`` of input sites, the population ridge
(``lambda -> 0+``) on flat targets supported on ``X`` reads exactly the strings
of the effect group ``G`` supported on ``X``, so

    k_X = log2(1 + D_X R^2_X(inf)),   D_X = 4^|X| - 1,

is the rank of ``G`` inside ``X``. In the shot-limited regime the same
``2^{k_X} - 1`` is ``D_X R^2_X(K)`` up to a factor that depends only on ``K``
and ``N`` (#418), so ``k_X`` is also read from three finite-``K`` scores.

**Mutual learnability.** For two regions ``A`` and ``B``,

    I_L(A:B) = k_{A u B} - k_A - k_B

counts the input strings on ``A u B`` that the ridge reads but that are not
products of a string read on ``A`` and one read on ``B``. For the stabilizer
state of the references after the record, ``S_X = |X| - k_X``, so ``I_L`` is
the mutual information ``I(A:B)`` of that state (von Neumann = Renyi-2 here):
the antipodal probe of Li, Chen and Fisher (PRB 100, 134306, 2019) read off
three ridge scores. The linear combination ``D_{AB} R^2_{AB} - D_A R^2_A -
D_B R^2_B`` is ``2^{k_AB} - 2^{k_A} - 2^{k_B} + 1``; it does not vanish when
``G`` factorises (it is then ``(2^{k_A} - 1)(2^{k_B} - 1)``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from QELM.models.circuits.stabilizer import gf2_rank

Sites = Sequence[int] | np.ndarray


def region_rank(group: np.ndarray, n: int, region: Sites) -> int:
    """``k_X``: rank of the elements of ``G`` supported on ``region``.

    Args:
        group: ``[x | z]`` independent generators of ``G``, shape ``(r, 2 N)``.
        n: Number of sites ``N``.
        region: Sites of ``X`` (repeats are ignored).

    Returns:
        ``r - rank(G restricted to the complement of X)``.
    """
    group = np.asarray(group, dtype=bool)
    if group.shape[0] == 0:
        return 0
    keep = np.ones(n, dtype=bool)
    keep[np.asarray(region, dtype=np.int64) % n] = False
    return int(group.shape[0] - gf2_rank(group[:, np.concatenate([keep, keep])]))


def mutual_learnability(group: np.ndarray, n: int, a: Sites, b: Sites) -> int:
    """``I_L(A:B) = k_{A u B} - k_A - k_B`` (non-negative integer)."""
    both = np.union1d(np.asarray(a) % n, np.asarray(b) % n)
    return (
        region_rank(group, n, both)
        - region_rank(group, n, a)
        - region_rank(group, n, b)
    )


def antipodal(group: np.ndarray, n: int, size: int, step: int = 1) -> float:
    """Mean ``I_L`` of two intervals of ``size`` sites, ``N/2`` apart.

    ``A = [s, s + size)``, ``B = A + N/2`` (periodic), averaged over the starts
    ``s = 0, step, 2 step, ...``.
    """
    if not 1 <= size <= n // 2:
        raise ValueError(f"Size must be in [1, N/2], got {size}.")
    vals = []
    for s in range(0, n, step):
        a = (s + np.arange(size)) % n
        vals.append(mutual_learnability(group, n, a, (a + n // 2) % n))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Quarters: I_2 of antipodal quarters and I_3, Clifford and Haar
# ---------------------------------------------------------------------------

#: Order of the seven regions built from three consecutive quarters A, B, C.
REGIONS = ("A", "B", "C", "AB", "AC", "BC", "ABC")


def quarter_regions(n: int, start: int) -> list[np.ndarray]:
    """Sites of the regions of :data:`REGIONS` for quarters starting at ``start``.

    ``A = [s, s + N/4)``, ``B = A + N/4``, ``C = A + N/2`` (periodic); ``A`` and
    ``C`` are antipodal. ``N`` must be a multiple of 4.
    """
    if n % 4:
        raise ValueError(f"N must be a multiple of 4, got {n}.")
    q = n // 4
    a, b, c = ((start + j * q + np.arange(q)) % n for j in range(3))
    parts = {"A": a, "B": b, "C": c}
    return [np.sort(np.concatenate([parts[x] for x in name])) for name in REGIONS]


def informations(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``I_2(A:C)`` and ``I_3(A:B:C)`` from ``k_X`` in the order of :data:`REGIONS`.

    With ``S_X = |X| - k_X`` (the sizes cancel in both combinations),

        I_2(A:C) = k_AC - k_A - k_C,
        I_3 = -(k_A + k_B + k_C) + k_AB + k_AC + k_BC - k_ABC.

    Args:
        k: Array ``(..., 7)``: Clifford ranks, or ``log2(1 + W_X)`` (quenched)
            or ``log2(1 + E[W_X])`` (annealed, from ``R^2_X(K = 1)``).
    """
    k = np.asarray(k, dtype=float)
    ka, kb, kc, kab, kac, kbc, kabc = (k[..., i] for i in range(7))
    return kac - ka - kc, -(ka + kb + kc) + kab + kac + kbc - kabc


def clifford_quarter_ranks(
    group: np.ndarray, n: int, starts: Sequence[int]
) -> np.ndarray:
    """``k_X`` of the seven regions for each start, shape ``(len(starts), 7)``."""
    return np.array(
        [[region_rank(group, n, x) for x in quarter_regions(n, s)] for s in starts],
        dtype=np.int64,
    )


def region_weight(k: np.ndarray, n: int, region: Sites) -> float:
    """``W_X(m) = 2^|X| Tr[e_X^2] - 1`` from a Kraus operator (Haar).

    ``k`` is ``K_m`` up to a factor, shape ``(2^N, 2^N)``, rows the output basis
    (in any order), columns the input basis with qubit 0 the most significant
    bit (:func:`QELM.evaluation.haar_mipt.evolve_kraus`). ``e = E / Tr E`` with
    ``E = k^dagger k``; ``e_X`` is its partial trace on the inputs outside ``X``.
    ``W_X`` is the Fourier weight of the record distribution on the non-identity
    Pauli strings supported on ``X``, and ``log2(1 + W_X) = |X| - S_2(e_X)``.
    """
    region = [int(x) for x in region]
    rest = [q for q in range(n) if q not in set(region)]
    t = k.reshape([k.shape[0]] + [2] * n)
    m = np.transpose(t, [0] + [1 + q for q in rest] + [1 + q for q in region])
    m = m.reshape(-1, 2 ** len(region))
    e = m.conj().T @ m
    tr = float(np.trace(e).real)
    return float(2 ** len(region) * np.vdot(e, e).real / tr**2 - 1.0)


def haar_quarter_weights(k: np.ndarray, n: int, starts: Sequence[int]) -> np.ndarray:
    """``W_X`` of the seven regions for each start, shape ``(len(starts), 7)``."""
    return np.array(
        [[region_weight(k, n, x) for x in quarter_regions(n, s)] for s in starts]
    )
