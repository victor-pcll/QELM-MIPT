"""Born-weighted frame of the effects, ridge ``lambda > 0`` and shot budget (#407).

Circuit: the periodic brickwork of :mod:`QELM.evaluation.haar_mipt` (Haar
gates, a ``Z`` measurement of each site with probability ``p`` after every
half-layer, **no final readout**). Unlike :func:`haar_mipt.haar_record`, the
circuit (gates **and** measured sites) is drawn once and kept, and many
records ``m`` are drawn from it with the Born rule of the maximally mixed
input: this is the setting of the effect rank and of ``R^2_flat(inf)``.

For a record ``m`` with effect ``E_m`` let ``e_m = E_m / Tr E_m`` and

    c_a(m) = Tr[e_m P_a],    a a non-identity Pauli string of the inputs.

**Fisher frame.** Write an input state as ``rho = 2^-N (I + sum_a g_a P_a)``.
Near ``g = 0``, the Fisher information of one record about ``g`` is

    J = E_{m ~ Born}[ c(m) c(m)^T ],

a ``(4^N - 1)``-square matrix with ``Tr J = E_m[W(m)]``, ``W`` the Fourier
weight of #314 (so ``Delta = N - log2(1 + W)`` is the per-record version of
``log2 Tr J``). Its rank is the dimension of the span of the effects, the
``D = 2^C`` (min cut) of #383 that gives ``R^2_flat(inf) = (D - 1)/(4^N - 1)``.

**Ridge and shot budget.** With ``K`` records of the same input, a Gaussian
prior ``g ~ N(0, sigma^2 I)`` (the flat prior: equal power on every string)
and the Gaussian (Fisher) approximation of the likelihood, the posterior
precision is ``I / sigma^2 + K J``. The fraction of the prior variance of a
flat-prior linear target that is recovered (the Wiener-filter / ridge
``R^2``) is

    R^2(lambda) = d_eff(lambda) / (4^N - 1),
    d_eff(lambda) = Tr[J (J + lambda)^-1] = sum_k mu_k / (mu_k + lambda),

with ``lambda = 1 / (K sigma^2)`` and ``mu_k`` the eigenvalues of ``J``. At
``lambda -> 0+`` this is the rank (``R^2_flat(inf)``); for ``lambda`` much
larger than every ``mu_k`` it is ``Tr J / lambda = E[W] / lambda``.

**Estimator.** ``J`` is estimated by ``J_S = (1/S) sum_s c(m_s) c(m_s)^T``
on ``S`` Born records of the circuit. Its non-zero eigenvalues are those of
the ``S x S`` Gram matrix ``G / S`` with

    G_{st} = c(m_s) . c(m_t) = 2^N Tr[e_s e_t] - 1,

so no ``4^N`` matrix is formed. ``E[J_S] = J``, ``J_S`` has rank at most
``S``, and ``d_eff`` is concave in ``J``, so ``E[d_eff(J_S)] <= d_eff(J)``:
the estimate is biased low when ``lambda`` is not much larger than ``1/S``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from QELM.models.circuits.haar import haar_gate, random_u1_gate
from QELM.models.circuits.stabilizer import periodic_bonds
from QELM.models.circuits.symmetric import z2_gate

GATE_FAMILIES = {"haar": haar_gate, "z2": z2_gate, "u1": random_u1_gate}
"""Two-qubit gate families of :func:`draw_circuit`: Haar ``U(4)``, parity
conserving (:func:`z2_gate`, #433) and charge conserving
(:func:`random_u1_gate`)."""


@dataclass(frozen=True)
class HaarCircuit:
    """One periodic Haar brickwork with fixed gates and measured sites.

    Attributes:
        n: Number of qubits (even, at least 4).
        gates: ``gates[t][j]`` is the ``4 x 4`` gate of the ``j``-th bond of
            :func:`periodic_bonds` ``(n, t)``.
        mask: Boolean ``(T, n)``: site measured after half-layer ``t``.
    """

    n: int
    gates: tuple[tuple[np.ndarray, ...], ...]
    mask: np.ndarray

    @property
    def depth(self) -> int:
        """Number of half-layers ``T``."""
        return len(self.gates)


def draw_circuit(
    n: int, p: float, depth: int, rng: np.random.Generator, gates: str = "haar"
) -> HaarCircuit:
    """Draw the gates and the measured sites of one circuit.

    Args:
        n: Number of qubits, even, at least 4.
        p: Measurement probability of each site after each half-layer.
        depth: Number of half-layers ``T``.
        rng: Random generator.
        gates: Gate family, a key of :data:`GATE_FAMILIES`: ``"haar"`` (the
            default, the circuit of #407), ``"z2"`` (gates and ``Z``
            measurements commute with ``prod_i Z_i``) or ``"u1"`` (they
            commute with ``sum_i Z_i``). The draw order of ``rng`` is the
            same for every family.

    Returns:
        The :class:`HaarCircuit` (the name is kept for every family).

    Raises:
        ValueError: If ``n`` is odd or below 4, ``depth < 1`` or ``gates``
            is unknown.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    if depth < 1:
        raise ValueError(f"depth must be positive, got {depth}.")
    if gates not in GATE_FAMILIES:
        raise ValueError(
            f"gates must be one of {sorted(GATE_FAMILIES)}, got {gates!r}."
        )
    draw = GATE_FAMILIES[gates]
    drawn = tuple(tuple(draw(rng) for _ in periodic_bonds(n, t)) for t in range(depth))
    mask = rng.random((depth, n)) < p
    return HaarCircuit(n=n, gates=drawn, mask=mask)


def sample_effects(
    circuit: HaarCircuit,
    records: int,
    rng: np.random.Generator,
    batch: int = 256,
    dtype: type = np.complex128,
) -> np.ndarray:
    """Draw Born records of a circuit and return their normalised effects.

    The outcomes are drawn with the Born rule of the maximally mixed input,
    ``Pr(m) = Tr[E_m] / 2^N``, independently for each record.

    Args:
        circuit: The circuit.
        records: Number ``S`` of records.
        rng: Random generator of the outcomes.
        batch: Records evolved together.
        dtype: Complex type of the Kraus operators.

    Returns:
        ``e``, shape ``(S, 2^N, 2^N)``: ``e[s] = E_s / Tr E_s``, with
        ``E_s = K_s^dagger K_s`` in the input basis (qubit 0 the most
        significant bit).
    """
    n = circuit.n
    dim = 2**n
    out = np.empty((records, dim, dim), dtype=dtype)
    for start in range(0, records, batch):
        b = min(batch, records - start)
        k = _evolve(circuit, b, rng, dtype)
        # k: (b, dim_out, dim_in), Tr k^dagger k = 1.
        out[start : start + b] = np.matmul(k.conj().transpose(0, 2, 1), k)
    return out


def _evolve(
    circuit: HaarCircuit, batch: int, rng: np.random.Generator, dtype: type
) -> np.ndarray:
    """Evolve ``batch`` copies of ``K / sqrt(Tr K^dagger K)`` with Born outcomes.

    Layout ``(dim_out, dim_in, batch)``, output qubit 0 the most significant
    bit, so that a gate on neighbours ``(a, a + 1)`` is one matmul over a long
    trailing axis. Returns ``k`` with shape ``(batch, dim_out, dim_in)``.
    """
    n = circuit.n
    dim = 2**n
    k = np.zeros((dim, dim, batch), dtype=dtype)
    k[np.arange(dim), np.arange(dim), :] = 1.0 / np.sqrt(dim)
    for t in range(circuit.depth):
        k = apply_half_layer(k.reshape(dim, -1), n, t, circuit.gates[t]).reshape(
            dim, dim, batch
        )
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            v = k.reshape(2**site, 2, -1, batch)
            zero = v[:, 0]
            p0 = np.einsum("xyb,xyb->b", zero.conj(), zero).real.astype(np.float64)
            one = rng.random(batch) >= p0  # outcome 1; the norm of each copy is 1
            # Project on the outcome and renormalise, one pass over each half.
            v[:, 0] *= np.where(one, 0.0, 1.0 / np.sqrt(np.maximum(p0, 1e-300)))
            v[:, 1] *= np.where(one, 1.0 / np.sqrt(np.maximum(1.0 - p0, 1e-300)), 0.0)
    return np.ascontiguousarray(np.moveaxis(k, 2, 0))


def apply_half_layer(
    k: np.ndarray, n: int, t: int, gates: Sequence[np.ndarray]
) -> np.ndarray:
    """Apply the gates of half-layer ``t`` to the columns of ``k``.

    Args:
        k: Array of shape ``(2**n, cols)``: each column is a vector of the
            ``n`` qubits, qubit 0 the most significant bit.
        n: Number of qubits.
        t: Half-layer index; the bonds are :func:`periodic_bonds` ``(n, t)``.
        gates: One ``4 x 4`` gate per bond, in the order of the bonds.

    Returns:
        The new array, shape ``(2**n, cols)``.
    """
    dim = 2**n
    for (a, b), gate in zip(periodic_bonds(n, t), gates, strict=True):
        g: np.ndarray = gate.astype(k.dtype)
        if b == a + 1:
            k = np.matmul(g, k.reshape(2**a, 4, -1)).reshape(dim, -1)
        else:  # the bond (n - 1, 0): gate basis |q_{n-1} q_0>
            # out[B, m, A, r] = sum_{a, b} g[(A, B), (a, b)] v[b, m, a, r]
            v = k.reshape(2, 2 ** (n - 2), 2, -1).transpose(0, 2, 1, 3)
            g_ba = g.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
            w = np.matmul(g_ba, v.reshape(4, -1)).reshape(2, 2, 2 ** (n - 2), -1)
            k = np.ascontiguousarray(w.transpose(0, 2, 1, 3)).reshape(dim, -1)
    return k


def gram(effects: np.ndarray, block: int = 64) -> np.ndarray:
    """Gram matrix ``G_{st} = c(m_s) . c(m_t) = 2^N Tr[e_s e_t] - 1``.

    The products are taken in double precision block by block, so single
    precision effects (``N >= 10``) need no full double copy.

    Args:
        effects: ``(S, 2^N, 2^N)`` normalised effects (Hermitian, trace 1).
        block: Number of records converted to double precision at once.

    Returns:
        Real symmetric ``(S, S)`` matrix; its diagonal is ``W(m_s)``.
    """
    s, dim, _ = effects.shape
    x = effects.reshape(s, dim * dim)
    g = np.empty((s, s))
    for i in range(0, s, block):
        xi = x[i : i + block].astype(np.complex128)
        for j in range(i, s, block):
            xj = xi if j == i else x[j : j + block].astype(np.complex128)
            gij = (xi.conj() @ xj.T).real  # Tr[e_s^dagger e_t] = Tr[e_s e_t]
            g[i : i + block, j : j + block] = gij
            g[j : j + block, i : i + block] = gij.T
    g = 0.5 * (g + g.T)
    return dim * g - 1.0


def frame_moments(g: np.ndarray) -> tuple[float, float]:
    """Unbiased estimates of ``Tr J`` and ``Tr J^2`` from a Gram matrix.

    ``Tr J = E[c . c] = E[W]`` and ``Tr J^2 = E[(c . c')^2]`` for two
    independent records, so the mean of the diagonal and the mean of the
    squared off-diagonal entries are unbiased (a U-statistic), unlike
    ``Tr J_S^2``, which also counts the diagonal ``W^2 / S``.

    Args:
        g: Gram matrix of :func:`gram`, at least ``2 x 2``.

    Returns:
        ``(Tr J, Tr J^2)``.
    """
    s = g.shape[0]
    tr = float(np.mean(np.diag(g)))
    off = float((np.sum(g**2) - np.sum(np.diag(g) ** 2)) / (s * (s - 1)))
    return tr, off


def frame_spectrum(effects: np.ndarray) -> np.ndarray:
    """Eigenvalues ``mu_k`` of the estimated Fisher frame ``J_S``, decreasing.

    Args:
        effects: ``(S, 2^N, 2^N)`` normalised effects of Born records.

    Returns:
        The ``S`` eigenvalues of ``G / S`` (clipped at 0), decreasing.
    """
    return gram_spectrum(gram(effects))


def gram_spectrum(g: np.ndarray) -> np.ndarray:
    """Eigenvalues of ``J_S`` from its Gram matrix ``g``, decreasing.

    Args:
        g: Gram matrix of :func:`gram`.

    Returns:
        The eigenvalues of ``g / S`` (clipped at 0), decreasing.
    """
    mu = np.linalg.eigvalsh(g / g.shape[0])
    return np.clip(mu, 0.0, None)[::-1]


def effective_dimension(
    mu: np.ndarray, lam: float | Sequence[float] | np.ndarray
) -> np.ndarray:
    """``d_eff(lambda) = sum_k mu_k / (mu_k + lambda)`` for each ``lambda > 0``.

    Args:
        mu: Eigenvalues of ``J`` (non-negative).
        lam: One or several positive regularisations.

    Returns:
        ``d_eff`` with the shape of ``lam``.

    Raises:
        ValueError: If a ``lambda`` is not positive.
    """
    lam_arr = np.asarray(lam, dtype=float)
    if np.any(lam_arr <= 0):
        raise ValueError("lambda must be positive.")
    mu = np.asarray(mu, dtype=float)
    return np.sum(mu[None, :] / (mu[None, :] + lam_arr.reshape(-1, 1)), axis=1).reshape(
        lam_arr.shape
    )
