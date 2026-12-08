"""Small-shot learnability of tasks on product (angle) encodings (#434).

Circuit of :mod:`QELM.evaluation.weight_spectrum` (#392, #407): periodic Haar
brickwork, ``Z`` measurement of each site with probability ``p`` after every
half-layer, no final readout, read after ``T`` half-layers. For one circuit
and one record ``m`` drawn with the Born rule of the maximally mixed input,
``rho_m = E_m / Tr E_m`` and ``c_a(m) = Tr[rho_m P_a]``. The per-shot Fisher
frame of #407 is ``J_ab = E_m[c_a(m) c_b(m)]``.

**Product encoding.** The input ``x`` is written in

    rho(x) = prod_i (I + n_i . sigma) / 2,      B_a(x) = prod_{i in supp a} n_i^{a_i},

so ``Pr(m | x) = p_0(m) (1 + sum_a c_a(m) B_a(x))``. With ``n_i`` uniform on
the Bloch sphere (``sphere``) or on the XZ circle (``xz``), ``E[B_a] = 0`` and
``E[B_a B_b] = w_a delta_ab`` with ``w_a = 3^-|a|`` (sphere) or ``2^-|a|`` on
the strings without ``Y`` and 0 on the others (``xz``).

**One-shot R^2.** For a linear target ``y = sum_a o_a B_a(x)`` the best
predictor from one record is ``E[y | m] = sum_a o_a w_a c_a(m)``, so exactly

    R^2(K = 1) = sum_ab o_a w_a J_ab w_b o_b / sum_a w_a o_a^2,

and, at small ``K``, ``R^2 ≈ K`` times that (the matched ridge of #418 to first
order in ``K``). Averaged over targets with ``E[o_a o_b] = v_a delta_ab``, only
the diagonal of ``J`` enters:

    R^2_1 = sum_a v_a w_a^2 J_aa / sum_a v_a w_a.

Two priors, as in ``r2_budget`` (#360): ``iid`` (``v_a = 1``, the target is a
plain linear function of the Bloch monomials) and ``flat`` (``v_a = 1 / w_a``,
every string carries the same variance). Grouping the strings by weight ``k``
turns the numerator into ``sum_k a_k W_k`` with the Pauli-weight sums of
:mod:`QELM.evaluation.weight_spectrum`. This module returns those sums
exactly, split by the span of the support on the ring (local versus spread
strings) and restricted to ``Y``-free strings (for ``xz``).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import comb

import numpy as np

from QELM.evaluation.haar_mipt import evolve_kraus
from QELM.evaluation.no_readout import _walsh_hadamard

ENCODINGS = ("sphere", "xz")
PRIORS = ("iid", "flat")


def ring_span(mask: int, n: int) -> int:
    """Length of the shortest arc of the ring of ``n`` sites holding ``mask``.

    Args:
        mask: Support, bit ``n - 1 - s`` for site ``s`` (any fixed convention
            works: the span does not depend on the orientation).
        n: Number of sites.

    Returns:
        0 for the empty support, else ``n`` minus the longest run of empty
        sites around the ring.
    """
    if mask == 0:
        return 0
    bits = [(mask >> s) & 1 for s in range(n)]
    longest = run = 0
    for b in bits + bits:  # twice around: runs that wrap
        run = 0 if b else run + 1
        longest = max(longest, run)
    return n - min(longest, n)


@lru_cache(maxsize=8)
def _tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``(weight, span)`` of every support mask, length ``2^n`` each."""
    masks = np.arange(2**n)
    weight = np.array([bin(int(m)).count("1") for m in masks])
    span = np.array([ring_span(int(m), n) for m in masks])
    return weight, span


def weight_span_spectrum(rho: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pauli spectrum of ``rho`` by weight and span, and its ``Y``-free part.

    Args:
        rho: ``2^N x 2^N`` matrix of trace 1 (or its transpose: ``c_a^2`` and
            the letters ``X``, ``Z`` do not change).
        n: Number of qubits.

    Returns:
        ``(ws, xz)``: ``ws[k, s]`` is the sum of ``c_a^2`` over the strings of
        weight ``k`` whose support spans ``s`` sites of the ring
        (``ws[0, 0] = 1``); ``xz[k]`` the same sum over the strings of weight
        ``k`` without any ``Y``.
    """
    dim = 2**n
    i = np.arange(dim)
    # f[x, i] = rho[i, i xor x]; its transform over i gives c(x, z) up to phases
    f = rho[i[None, :], i[None, :] ^ i[:, None]]
    _walsh_hadamard(f)
    c2 = np.abs(f).astype(np.float64) ** 2  # c2[x, z]
    weight, span = _tables(n)
    support = (i[:, None] | i[None, :]).ravel()
    ws = np.zeros((n + 1, n + 1))
    np.add.at(ws, (weight[support], span[support]), c2.ravel())
    no_y = ((i[:, None] & i[None, :]) == 0).ravel()
    xz = np.bincount(weight[support[no_y]], weights=c2.ravel()[no_y], minlength=n + 1)
    return ws, xz


def haar_product_sample(
    n: int,
    p: float,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
    dtype: type = np.complex128,
) -> np.ndarray:
    """One Haar circuit and Born record: weight/span spectrum at each checkpoint.

    Same circuit, record and random stream as
    :func:`QELM.evaluation.weight_spectrum.haar_weight_sample` (so the same
    seeds give the same ``W_k``).

    Returns:
        Array ``(len(checkpoints), N + 2, N + 1)``: rows ``0..N`` are
        ``ws[k, s]``, row ``N + 1`` is ``xz[k]``.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    out = np.zeros((len(checkpoints), n + 2, n + 1))
    for i, k, _ in evolve_kraus(n, p, checkpoints, rng, dtype):
        m = k[np.flatnonzero(np.any(k != 0, axis=1))]
        e = m.conj().T @ m  # rho of the inputs, transposed
        e /= np.trace(e).real
        ws, xz = weight_span_spectrum(e, n)
        out[i, : n + 1] = ws
        out[i, n + 1] = xz
    return out


# ---------------------------------------------------------------------------
# Encoding weights and the one-shot R^2
# ---------------------------------------------------------------------------


def string_counts(n: int, encoding: str) -> np.ndarray:
    """Number of visible strings of each weight: ``C(N,k) 3^k`` or ``C(N,k) 2^k``."""
    letters = {"sphere": 3.0, "xz": 2.0}[encoding]
    return np.array([comb(n, k) * letters**k for k in range(n + 1)])


def input_weight(n: int, encoding: str) -> np.ndarray:
    """``w`` of a visible string of weight ``k``: ``3^-k`` (sphere) or ``2^-k`` (xz)."""
    base = {"sphere": 3.0, "xz": 2.0}[encoding]
    return base ** -np.arange(n + 1.0)


def r2_coefficients(n: int, encoding: str, prior: str) -> np.ndarray:
    """``a_k`` with ``R^2(K = 1) = sum_k a_k W_k`` (``a_0 = 0``).

    ``W_k`` is the sum of ``c_a^2`` over the visible strings of weight ``k``
    (all strings for ``sphere``, the ``Y``-free ones for ``xz``).

    Args:
        n: Number of qubits.
        encoding: ``"sphere"`` or ``"xz"``.
        prior: ``"iid"`` (``v_a = 1``) or ``"flat"`` (``v_a = 1 / w_a``).
    """
    if encoding not in ENCODINGS or prior not in PRIORS:
        raise ValueError(f"unknown encoding/prior {encoding!r}/{prior!r}")
    w = input_weight(n, encoding)
    d = string_counts(n, encoding)
    v = np.ones(n + 1) if prior == "iid" else 1.0 / w
    a = v * w**2 / float(np.sum((v * w * d)[1:]))
    a[0] = 0.0
    return a


def haar_pure_reference(n: int, encoding: str) -> np.ndarray:
    """Mean ``W_k`` (visible strings) of a Haar-random pure record.

    ``E[c_a^2] = (2^N - 1) / (4^N - 1)`` for every string ``a != I``; this is
    the ``R^2_pure`` normalisation of #418 when inserted in
    :func:`r2_coefficients`.
    """
    ref = string_counts(n, encoding) * (2.0**n - 1) / (4.0**n - 1)
    ref[0] = 1.0
    return ref


def one_shot_r2_exact(
    effects: np.ndarray, o: np.ndarray, encoding: str, n: int
) -> tuple[float, float]:
    """``R^2(K = 1)`` of ``y = o . B(x)`` from the effects, two ways.

    Brute force for small ``n``: ``(formula, direct)`` where ``formula`` is
    ``o w J w o / sum w o^2`` and ``direct`` is
    ``Var_m(E[y | m]) / Var(y)`` with ``E[y | m]`` built from the effect.
    They agree identically; the Monte Carlo test checks ``direct`` against
    sampled product inputs.

    Args:
        effects: ``(M, 2^n, 2^n)`` POVM elements summing to the identity.
        o: ``(4^n,)`` target coefficients on the Pauli strings in the order of
            :func:`pauli_strings` (entry 0, the identity, is ignored).
        encoding: ``"sphere"`` or ``"xz"``.
        n: Number of qubits.
    """
    paulis, weights = pauli_strings(n), string_weights(n, encoding)
    tr = np.einsum("mij,aji->ma", effects, paulis).real  # Tr[E_m P_a]
    p0 = tr[:, 0] / 2**n
    c = tr / tr[:, :1]
    o = np.array(o, dtype=float)
    o[0] = 0.0
    wo = weights * o
    jac = np.einsum("m,ma,mb->ab", p0, c, c)
    formula = float(wo @ jac @ wo / np.sum(weights * o**2))
    cond = c @ wo  # E[y | m]
    direct = float(np.sum(p0 * cond**2) / np.sum(weights * o**2))
    return formula, direct


@lru_cache(maxsize=4)
def pauli_strings(n: int) -> np.ndarray:
    """All ``4^n`` Pauli strings, letter index ``0..3 = I, X, Y, Z`` per site
    (site 0 the most significant digit and the leftmost tensor factor)."""
    single = np.array(
        [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]
    )
    out = np.ones((1, 1, 1), dtype=complex)
    for _ in range(n):
        out = np.einsum("aij,bkl->abikjl", out, single).reshape(
            out.shape[0] * 4, out.shape[1] * 2, out.shape[2] * 2
        )
    return out


def string_weights(n: int, encoding: str) -> np.ndarray:
    """``w_a`` of every string of :func:`pauli_strings` (``w_I = 1``)."""
    letters = np.array(np.unravel_index(np.arange(4**n), (4,) * n)).T
    if encoding == "sphere":
        per = np.array([1.0, 1 / 3, 1 / 3, 1 / 3])
    elif encoding == "xz":
        per = np.array([1.0, 1 / 2, 0.0, 1 / 2])
    else:
        raise ValueError(f"unknown encoding {encoding!r}")
    return np.prod(per[letters], axis=1)


def sample_bloch(
    n: int, size: int, encoding: str, rng: np.random.Generator
) -> np.ndarray:
    """``(size, n, 3)`` Bloch vectors: uniform on the sphere or the XZ circle."""
    if encoding == "sphere":
        v = rng.normal(size=(size, n, 3))
        return v / np.linalg.norm(v, axis=-1, keepdims=True)
    if encoding == "xz":
        t = rng.uniform(0, 2 * np.pi, size=(size, n))
        return np.stack([np.sin(t), np.zeros_like(t), np.cos(t)], axis=-1)
    raise ValueError(f"unknown encoding {encoding!r}")


def monomials(bloch: np.ndarray) -> np.ndarray:
    """``B_a(x)`` for every string of :func:`pauli_strings`: ``(size, 4^n)``."""
    size, n, _ = bloch.shape
    per = np.concatenate([np.ones((size, n, 1)), bloch], axis=-1)  # I, X, Y, Z
    out = np.ones((size, 1))
    for s in range(n):
        out = (out[:, :, None] * per[:, s, None, :]).reshape(size, -1)
    return out
