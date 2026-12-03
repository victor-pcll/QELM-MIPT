"""Split of the total error ``1 - R^2(K, lambda)`` into circuit and shot terms (#411).

Setting of :mod:`QELM.evaluation.born_spectrum` (#407): periodic brickwork of
fixed gates and measured sites, no final readout, records drawn with the Born
rule of the maximally mixed input. With ``c_a(m) = Tr[e_m P_a]`` (``e_m`` the
normalised effect, ``a`` a non-identity Pauli string), the Fisher frame of one
record is ``J = E_m[c(m) c(m)^T]``, a ``D x D`` matrix, ``D = 4^N - 1``.

**Gaussian model.** Input ``rho = 2^-N (I + sum_a g_a P_a)``, prior
``g ~ N(0, sigma^2 I)``, ``K`` records of the input and the Gaussian (Fisher)
approximation of the likelihood near ``g = 0``. The posterior precision is
``I / sigma^2 + K J``, so for a linear target ``y = t . g`` the posterior mean
(the ridge / Wiener decoder) explains the fraction

    R^2(K, lambda) = sum_i z_i^2 s_i / (s_i + lambda),
    lambda = 1 / (K sigma^2),

of the prior variance of ``y``, with ``s_i`` the eigenvalues of ``J`` and
``z_i`` the components of ``t / |t|`` on its eigenvectors. Then

    E_total   = 1 - R^2(K, lambda)
              = (1 - R^2(inf)) + (R^2(inf) - R^2(K, lambda))
              =   E_circuit    +       E_stat,

    E_circuit = 1 - sum_{s_i > 0} z_i^2           (part of t outside span J),
    E_stat    = sum_{s_i > 0} z_i^2 lambda / (s_i + lambda).

Both terms lie in ``[0, 1]`` and the split is an identity. ``span J`` is the
span of the (traceless parts of the) effects, so ``E_circuit`` is the
``E_circuit`` of the population budget of #360 for the flat prior.

**Estimator.** ``J`` is estimated by ``J_S`` on ``S`` Born records,
accumulated directly as a ``D x D`` matrix (``N <= 6``). Its column space is
contained in ``span J`` and equals it once the records cover it, so the rank
(hence ``E_circuit``) is exact for large enough ``S``; the small eigenvalues
are biased, which only affects ``E_stat`` (checked with the first ``S / 2``
records).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit, _evolve
from QELM.models.circuits.clifford import random_clifford_gate
from QELM.models.circuits.haar import haar_gate
from QELM.models.circuits.stabilizer import periodic_bonds

GATES: dict[str, Callable[[np.random.Generator], np.ndarray]] = {
    "haar": haar_gate,
    "clifford": random_clifford_gate,
}

# Single-qubit map vec(e)_(i j) -> Tr[e sigma_k] = sum_ij e_ij sigma_k[j, i].
_SIGMA = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
    dtype=complex,
)
_PAULI_MAP = np.einsum("kji->ijk", _SIGMA).reshape(4, 4)


def draw_circuit(
    n: int, p: float, depth: int, gate: str, rng: np.random.Generator
) -> HaarCircuit:
    """Draw the gates (Haar or Clifford) and measured sites of one circuit.

    Args:
        n: Number of qubits, even, at least 4.
        p: Measurement probability of each site after each half-layer.
        depth: Number of half-layers ``T``.
        gate: ``"haar"`` or ``"clifford"``.
        rng: Random generator.

    Returns:
        A :class:`~QELM.evaluation.born_spectrum.HaarCircuit` (the container
        does not depend on the gate set).

    Raises:
        ValueError: If ``n`` is odd or below 4, ``depth < 1`` or ``gate``
            is unknown.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    if depth < 1:
        raise ValueError(f"depth must be positive, got {depth}.")
    if gate not in GATES:
        raise ValueError(f"gate must be one of {sorted(GATES)}, got {gate!r}.")
    draw = GATES[gate]
    gates = tuple(tuple(draw(rng) for _ in periodic_bonds(n, t)) for t in range(depth))
    mask = rng.random((depth, n)) < p
    return HaarCircuit(n=n, gates=gates, mask=mask)


def pauli_coefficients(e: np.ndarray) -> np.ndarray:
    """``c_a = Tr[e P_a]`` for every Pauli string ``a``.

    Args:
        e: ``(B, 2^N, 2^N)`` Hermitian matrices (qubit 0 the most
            significant bit).

    Returns:
        Real ``(B, 4^N)``; the string ``a = (a_0, ..., a_{N-1})`` with
        ``a_q in {I, X, Y, Z} = {0, 1, 2, 3}`` is at index
        ``sum_q a_q 4^(N - 1 - q)``; index 0 is the identity (``Tr e``).
    """
    b, dim, _ = e.shape
    n = dim.bit_length() - 1
    x = e.reshape((b,) + (2,) * (2 * n))
    # interleave (i_0 j_0 i_1 j_1 ...) so that qubit q owns the pair index q
    order = [0] + [v for q in range(n) for v in (1 + q, 1 + n + q)]
    x = x.transpose(order).reshape(b, 4**n)
    for q in range(n):
        x = x.reshape(b, 4**q, 4, 4 ** (n - q - 1))
        x = np.einsum("bxjy,jk->bxky", x, _PAULI_MAP)
    return x.reshape(b, 4**n).real


def frame_matrix(
    circuit: HaarCircuit,
    records: int,
    rng: np.random.Generator,
    batch: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimated Fisher frame ``J_S`` on ``records`` Born records.

    Args:
        circuit: The circuit.
        records: Number ``S`` of records (even).
        rng: Random generator of the outcomes.
        batch: Records evolved together.

    Returns:
        ``(J_S, J_{S/2})``, both ``D x D`` (non-identity strings), the
        second on the first half of the records.
    """
    n = circuit.n
    d = 4**n - 1
    acc = np.zeros((d, d))
    half = np.zeros((d, d))
    done = 0
    while done < records:
        bsz = min(batch, records - done)
        k = _evolve(circuit, bsz, rng, np.complex128)
        e = np.einsum("boi,boj->bij", k.conj(), k)
        c = pauli_coefficients(e)[:, 1:]
        if done + bsz <= records // 2:
            half += c.T @ c
        elif done < records // 2:
            m = records // 2 - done
            half += c[:m].T @ c[:m]
        acc += c.T @ c
        done += bsz
    return acc / records, half / (records // 2)


@dataclass(frozen=True)
class Spectrum:
    """Eigen-decomposition of ``J`` restricted to its span.

    Attributes:
        values: Non-zero eigenvalues ``s_i`` (decreasing).
        vectors: ``(D, r)`` orthonormal eigenvectors.
    """

    values: np.ndarray
    vectors: np.ndarray

    @property
    def rank(self) -> int:
        """Dimension of ``span J``."""
        return int(self.values.size)


def spectrum(j: np.ndarray, rtol: float = 1e-9) -> Spectrum:
    """Non-zero part of the spectrum of a frame matrix.

    Args:
        j: Symmetric positive semi-definite ``D x D`` matrix.
        rtol: Eigenvalues below ``rtol * max(1, Tr j)`` count as zero.

    Returns:
        The :class:`Spectrum`.
    """
    j = 0.5 * (j + j.T)
    w, v = np.linalg.eigh(j)
    keep = w > rtol * max(1.0, float(np.trace(j)))
    order = np.argsort(w[keep])[::-1]
    return Spectrum(values=w[keep][order], vectors=v[:, keep][:, order])


def error_split(
    spec: Spectrum, targets: np.ndarray, lam: float | Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``E_circuit`` and ``E_stat(lambda)`` of each target.

    Args:
        spec: Spectrum of ``J``.
        targets: ``(M, D)`` target directions ``t`` (normalised inside).
        lam: One or several ``lambda > 0``.

    Returns:
        ``(E_circuit, E_stat)``, shapes ``(M,)`` and ``(L, M)``.

    Raises:
        ValueError: If a ``lambda`` is not positive.
    """
    lam_arr = np.atleast_1d(np.asarray(lam, dtype=float))
    if np.any(lam_arr <= 0):
        raise ValueError("lambda must be positive.")
    t = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    z2 = (t @ spec.vectors) ** 2  # (M, r)
    e_circuit = np.clip(1.0 - z2.sum(axis=1), 0.0, 1.0)
    filt = lam_arr[:, None] / (spec.values[None, :] + lam_arr[:, None])  # (L, r)
    e_stat = filt @ z2.T  # (L, M)
    return e_circuit, e_stat


def string_weights(n: int) -> np.ndarray:
    """Number of non-identity factors of each non-identity string (index order
    of :func:`pauli_coefficients` without the identity)."""
    digits = (np.arange(1, 4**n)[:, None] // 4 ** np.arange(n)[None, :]) % 4
    return (digits > 0).sum(axis=1)


def draw_targets(n: int, count: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Random target directions ``t`` in the Pauli coordinates of the input.

    Args:
        n: Number of qubits.
        count: Number of targets.
        kind: ``"isotropic"`` (``t`` uniform on the sphere of all
            ``4^N - 1`` strings, the flat prior) or ``"local"`` (uniform on
            the sphere of the strings of weight at most 2).
        rng: Random generator.

    Returns:
        ``(count, 4^N - 1)`` unit vectors.

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    d = 4**n - 1
    t = rng.standard_normal((count, d))
    if kind == "local":
        t[:, string_weights(n) > 2] = 0.0
    elif kind != "isotropic":
        raise ValueError(f"kind must be 'isotropic' or 'local', got {kind!r}.")
    return t / np.linalg.norm(t, axis=1, keepdims=True)
