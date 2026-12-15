"""One-shot learnability of the amplitude encoding, real against complex (#455).

Circuit of :mod:`QELM.evaluation.weight_spectrum` (#392, #407, #434): periodic
brickwork, ``Z`` measurement of each site with probability ``p`` after every
half-layer, no final readout. For one circuit and one Born record ``m`` of the
maximally mixed input, ``rho_m = E_m / Tr E_m`` and ``c_a(m) = Tr[rho_m P_a]``.

**Amplitude encoding.** The input ``x`` (``2^N`` components) is loaded as the
pure state ``|x> = x / |x|_2`` in the computational basis, with no product
structure. Writing ``r_a(x) = <x|P_a|x>``,

    Pr(m | x) = p_0(m) (1 + sum_{a != I} c_a(m) r_a(x)).

For ``x`` with i.i.d. Gaussian components, with ``d = 2^N``:

- ``complex``: ``|x>`` is Haar-random (an exact 2-design) and
  ``E[r_a r_b] = delta_ab / (d + 1)`` for every ``a, b != I``;
- ``real``: ``E[r_a r_b] = 2 delta_ab / (d + 2)`` on the *symmetric* strings
  (an even number of ``Y``, ``P_a^T = P_a``) and ``r_a = 0`` on the
  *antisymmetric* ones (odd number of ``Y``: ``P_a`` is imaginary and
  antisymmetric, so ``<x|P_a|x> = 0`` for real ``x``).

In both cases ``E[r_a] = 0``, so the best predictor of a linear target
``y = sum_a o_a r_a(x)`` from one record is ``E[y | m] = sum_a o_a w c_a(m)``
and, for targets with i.i.d. ``o_a`` on the visible strings (a GUE matrix
``A`` with ``y = <x|A|x>`` for ``complex``, a GOE one for ``real``; the
weights being flat, the ``iid`` and ``flat`` priors of #434 coincide),

    R^2(K = 1) = w E_m[W_vis(m)] / D_vis.

``W_vis`` is the sum of ``c_a^2`` over the visible strings and ``D_vis`` their
number: all ``d^2 - 1`` strings and ``W = 2^N Tr rho_m^2 - 1`` for
``complex``; the ``d (d + 1) / 2 - 1`` symmetric strings for ``real``, where,
since ``P_a^T = (-1)^{#Y(a)} P_a``,

    W_sym = (W + Q) / 2,    W_anti = (W - Q) / 2,    Q = 2^N Tr[rho_m rho_m^T] - 1.

``Q`` is the only place where the real encoding differs from the complex one:
the missing odd-``Y`` strings cost exactly ``W_anti``. A real ``rho_m``
(``Q = W``) loses nothing; a record state with no structure under complex
conjugation (``Q`` of order 1) loses half of ``W``, which the larger input
weight ``2 / (d + 2)`` compensates.

**Normalisation.** As in #418 and #434, ``Y = R^2 / R^2_pure`` with
``R^2_pure`` the value for a Haar-random pure record
(``E[c_a^2] = 1 / (d + 1)``):

    Y_complex = E[W] / (d - 1),    Y_real = (d + 1) E[W_sym] / D_sym.

``Y_complex`` is the 2-design limit of the pre-scrambled product encoding of
#454 (the mean record purity), here reached without any ``V``.

**Clifford.** ``rho_m`` is the normalised projector of a stabilizer group
``G`` of rank ``r``: ``W = 2^r - 1``. The ``Y`` parity is a homomorphism on
the abelian group ``G`` (``(gh)^T = h^T g^T = s_g s_h gh``), so either every
element is symmetric (``Q = W``) or exactly half of them are (``Q = -1``);
it is read from the generators alone, with no enumeration.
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
)
from QELM.evaluation.haar_mipt import evolve_kraus
from QELM.models.circuits.stabilizer import stabilizer_matrix

FIELDS = ("complex", "real")


# ---------------------------------------------------------------------------
# Record quantities
# ---------------------------------------------------------------------------


def purity_weight(rho: np.ndarray) -> float:
    """``W = 2^N Tr rho^2 - 1`` of a trace-one ``2^N x 2^N`` matrix."""
    dim = rho.shape[0]
    return float(dim * np.vdot(rho, rho).real - 1.0)


def transpose_overlap(rho: np.ndarray) -> float:
    """``Q = 2^N Tr[rho rho^T] - 1`` (computational basis).

    ``Tr[rho rho^T] = sum_ij rho_ij rho_ji^T = sum_ij rho_ij rho_ij``; it is
    real for Hermitian ``rho`` and equal for ``rho`` and ``rho^T``.
    """
    dim = rho.shape[0]
    return float(dim * np.sum(rho * rho).real - 1.0)


def symmetric_weight(w: np.ndarray | float, q: np.ndarray | float) -> np.ndarray:
    """``W_sym = (W + Q) / 2``: ``c_a^2`` on the strings with an even ``Y`` count."""
    return 0.5 * (np.asarray(w, dtype=float) + np.asarray(q, dtype=float))


def visible_count(n: int, field: str) -> float:
    """Visible strings ``a != I``: ``4^N - 1`` or ``2^N (2^N + 1) / 2 - 1``."""
    dim = 2.0**n
    if field == "complex":
        return dim * dim - 1.0
    if field == "real":
        return dim * (dim + 1.0) / 2.0 - 1.0
    raise ValueError(f"unknown field {field!r}")


def input_weight(n: int, field: str) -> float:
    """``E[r_a^2]`` on a visible string: ``1 / (d + 1)`` or ``2 / (d + 2)``."""
    dim = 2.0**n
    if field == "complex":
        return 1.0 / (dim + 1.0)
    if field == "real":
        return 2.0 / (dim + 2.0)
    raise ValueError(f"unknown field {field!r}")


def visible_weight(w: np.ndarray, q: np.ndarray, field: str) -> np.ndarray:
    """``W`` (``complex``) or ``W_sym`` (``real``) per record."""
    if field == "complex":
        return np.asarray(w, dtype=float)
    if field == "real":
        return symmetric_weight(w, q)
    raise ValueError(f"unknown field {field!r}")


def one_shot_r2(w: np.ndarray, q: np.ndarray, n: int, field: str) -> float:
    """Exact ``R^2(K = 1)``, averaged over the targets, from records ``(W, Q)``."""
    vis = visible_weight(w, q, field)
    return float(input_weight(n, field) * np.mean(vis) / visible_count(n, field))


def pure_reference(n: int, field: str) -> float:
    """``R^2_pure``: :func:`one_shot_r2` of a Haar-random pure record.

    ``E[c_a^2] = 1 / (d + 1)`` on every string, so
    ``R^2_pure = input_weight / (d + 1)``.
    """
    return input_weight(n, field) / (2.0**n + 1.0)


def normalised_score(w: np.ndarray, q: np.ndarray, n: int, field: str) -> float:
    """``Y = R^2(K = 1) / R^2_pure`` (1 for Haar-random pure records)."""
    return one_shot_r2(w, q, n, field) / pure_reference(n, field)


def delta_from_weight(w: np.ndarray | float, n: int) -> np.ndarray:
    """``Delta = S_2(rho_m) = N - log2(1 + W)``."""
    return n - np.log2(1.0 + np.asarray(w, dtype=float))


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


def haar_amplitude_sample(
    n: int,
    p: float,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
    dtype: type = np.complex128,
) -> np.ndarray:
    """One Haar circuit and Born record: ``(W, Q)`` at each checkpoint.

    Same circuit, record and random stream as
    :func:`QELM.evaluation.weight_spectrum.haar_weight_sample` and
    :func:`QELM.evaluation.product_encoding.haar_product_sample` (so the same
    seeds give the same records as #392, #434 and the ``V``-free runs of
    #454). The columns of the Kraus operator are the computational basis of
    the inputs, the basis of the amplitude encoding.

    Returns:
        Array ``(len(checkpoints), 2)``: ``W`` and ``Q``.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    out = np.zeros((len(checkpoints), 2))
    for i, k, _ in evolve_kraus(n, p, checkpoints, rng, dtype):
        m = k[np.flatnonzero(np.any(k != 0, axis=1))]
        e = m.conj().T @ m  # rho of the inputs, transposed (W, Q unchanged)
        e /= np.trace(e).real
        out[i] = purity_weight(e), transpose_overlap(e)
    return out


def y_even(group: np.ndarray, n: int) -> bool:
    """Whether every element of a Pauli group has an even number of ``Y``.

    Args:
        group: ``[x | z]`` generators, shape ``(r, 2 N)``, of an abelian group.
        n: Number of qubits.
    """
    g = np.asarray(group, dtype=bool)
    if g.shape[0] == 0:
        return True
    parity = np.sum(g[:, :n] & g[:, n:], axis=1) % 2
    return bool(np.all(parity == 0))


def clifford_amplitude_sample(
    n: int, p: float, checkpoints: Sequence[int], rng: np.random.Generator
) -> np.ndarray:
    """One Clifford circuit: rank ``r`` of the group and its ``Y`` parity.

    Same circuit and random stream as
    :func:`QELM.evaluation.weight_spectrum.clifford_weight_sample`. Then
    ``W = 2^r - 1`` and ``Q = W`` if the group is ``Y``-even, else ``-1``
    (:func:`clifford_weights`).

    Returns:
        Array ``(len(checkpoints), 2)``: ``r`` and 1.0 if ``Y``-even else 0.0.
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
    out = np.zeros((len(cps), 2))
    t0 = 0
    for i, t1 in enumerate(cps):
        seg = CliffordQELM(gates=gates[t0:t1], measured=measured[t0:t1])
        sim.do_circuit(stim.Circuit(body_program(seg, final=False)))
        group = _reference_group(stabilizer_matrix(sim), n)
        out[i] = group.shape[0], float(y_even(group, n))
        t0 = t1
    return out


def clifford_weights(
    rank: np.ndarray, even: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(W, Q)`` from the rank and ``Y`` parity of the Clifford groups."""
    w = 2.0 ** np.asarray(rank, dtype=float) - 1.0
    q = np.where(np.asarray(even) > 0.5, w, -1.0)
    return w, q
