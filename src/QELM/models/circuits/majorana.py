"""Monitored free-fermion (Majorana) circuits simulated with Gaussian states (#424).

Two circuits are built on the same layer engine:

- :func:`matchgate_brickwork`: the brickwork of
  :mod:`QELM.evaluation.born_spectrum` (periodic, ``n`` sites, half-layer ``t`` on
  the bonds of ``periodic_bonds(n, t)``, projective ``Z`` measurement of each site
  with probability ``p`` after every half-layer), with each Haar gate replaced by
  a Haar-random matchgate (a rotation in ``SO(4)`` of the four Majoranas of the
  bond). ``Z_j = i gamma_{2j} gamma_{2j+1}``.
- :func:`kitaev_monitored`: the circuit of Oshima, Mochizuki, Hamazaki and Fuji,
  PRL 134, 240401 (2025): ``U = exp(-i H)`` with
  ``H = i J sum_l gamma_l gamma_{l+1}``, then weak measurements of the parities of
  the bonds ``(2j, 2j+1)`` (strength ``mu_o``) and ``(2j+1, 2j+2)`` (``mu_e``).

**Measurements.** The parity ``P = i gamma_a gamma_b`` measured with outcome
``s = +-1`` has the Kraus operator ``K(s) = exp(s theta P) / sqrt(2 cosh 2 theta)``,
``theta = atanh(mu)``, so that ``K(s)^2 = (1 + s m P) / 2`` with
``m = tanh(2 theta) = 2 mu / (1 + mu^2)`` and ``p(s) = (1 + s m <P>) / 2``.
``m = 1`` is the projector ``(1 + s P) / 2``.

**State.** A Gaussian state (pure or mixed) is stored as its real antisymmetric
Majorana covariance ``Gamma_ab = Tr[rho i gamma_a gamma_b]`` (``a != b``), the
convention of the paper's ``(i/2) <[gamma_a, gamma_b]>``. The maximally mixed state
has ``Gamma = 0``. With the Jordan-Wigner map used in the tests
(``gamma_{2j} = Z..Z Y_j``, ``gamma_{2j+1} = Z..Z X_j``), ``i gamma_{2j}
gamma_{2j+1} = Z_j`` and the vacuum ``|0..0>`` has ``Gamma_{2j, 2j+1} = 1``.

**Unitary.** A Gaussian unitary ``U = exp(-i H)`` with ``H = (i/4) gamma^T h gamma``
(``h`` real antisymmetric) has ``U^dag gamma U = R gamma``, ``R = expm(h)`` in
``SO(2L)``, so ``Gamma -> R Gamma R^T``.

**Measurement update.** Wick's theorem gives a closed form. With ``u = Gamma[:, a]``,
``v = Gamma[:, b]``, ``g = Gamma_ab`` and ``Z = 1 + s m g``:

- ``Gamma'_cd = [Gamma_cd + s m (g Gamma_cd - (u v^T - v u^T)_cd)] / Z`` when
  ``{c, d}`` and ``{a, b}`` are disjoint (``Q = i gamma_c gamma_d`` commutes with
  ``P``);
- ``Gamma'_ad = sqrt(1 - m^2) Gamma_ad / Z`` (same for ``b``) when ``Q``
  anticommutes with ``P``;
- ``Gamma'_ab = (g + s m) / Z``.

It holds for mixed states and for ``m = 1`` (rows ``a, b`` become ``s`` on the bond).

**Effects.** For a record ``m`` (all outcomes) the Kraus operator is
``K_m = A_T .. A_1`` with ``A_t = M_t U_t`` (``M_t`` the product of the layer's
Hermitian measurement Kraus operators), and the effect is ``E_m = K_m^dag K_m``.
Since ``E_m = A_1^dag (.. (A_T^dag I A_T) ..) A_1``, the time-reversed circuit
(measurements of layer ``t``, then ``U_t^dag``, from the last layer down)
applied to ``I / 2^L`` produces ``e_m = E_m / Tr E_m``, and the product of its
sequential Born probabilities is ``p_0(m) = Tr E_m / 2^L``, the probability of
``m`` for the maximally mixed input. One reversed pass with
sampling therefore draws ``m ~ p_0`` and returns the covariance of ``e_m``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import expm

Boundary = Literal["open", "periodic"]


@dataclass(frozen=True)
class Layer:
    """One layer: a Gaussian unitary, then parity measurements.

    The unitary acts as ``Gamma -> R Gamma R^T`` with ``R`` either ``dense``
    (``2L x 2L``) or block diagonal: ``blocks[k]`` (``4 x 4``) acts on the
    Majoranas ``(shift + 4k + i) mod 2L``, ``i = 0..3``. Then each pair
    ``pairs[i] = (a, b)`` is measured with ``m = strengths[i]``.

    Attributes:
        dense: Dense rotation, or ``None``.
        blocks: Block rotations ``(n_blocks, 4, 4)``, or ``None``.
        shift: First Majorana of the first block.
        pairs: Measured pairs ``(k, 2)`` (may be empty).
        strengths: ``m`` of each pair, ``(k,)``.
    """

    dense: np.ndarray | None
    blocks: np.ndarray | None
    shift: int
    pairs: np.ndarray
    strengths: np.ndarray


@dataclass(frozen=True)
class GaussianCircuit:
    """A sequence of :class:`Layer` on ``2L`` Majoranas."""

    n_modes: int
    layers: tuple[Layer, ...]

    @property
    def n_majoranas(self) -> int:
        """``2L``."""
        return 2 * self.n_modes

    @property
    def depth(self) -> int:
        """Number of layers."""
        return len(self.layers)


def site_pair(j: int) -> tuple[int, int]:
    """Majoranas of site ``j``: ``i gamma_{2j} gamma_{2j+1} = Z_j``."""
    return 2 * j, 2 * j + 1


def haar_so4(rng: np.random.Generator) -> np.ndarray:
    """Haar-random ``R`` in ``SO(4)``: a generic nearest-neighbour matchgate."""
    q, r = np.linalg.qr(rng.normal(size=(4, 4)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return np.asarray(q)


def matchgate_brickwork(
    n_modes: int, p: float, depth: int, rng: np.random.Generator
) -> GaussianCircuit:
    """Victor's brickwork with matchgates in place of Haar gates.

    Same geometry as :func:`QELM.evaluation.born_spectrum.draw_circuit`: half-layer
    ``t`` applies a gate on each bond of ``periodic_bonds(n, t)`` (pairs
    ``(0,1), (2,3), ..`` for even ``t``, ``(1,2), .., (n-1,0)`` for odd ``t``),
    then each site is measured projectively in ``Z`` with probability ``p``.
    Each gate is a Haar-random ``SO(4)`` rotation of the four Majoranas of its
    two sites. The ring is periodic for the fermions (the bond ``(n-1, 0)`` is a
    Gaussian gate on ``gamma_{2n-2}, gamma_{2n-1}, gamma_0, gamma_1``).

    Args:
        n_modes: Number of sites ``n`` (even, at least 4).
        p: Measurement probability per site and half-layer.
        depth: Number of half-layers ``T``.
        rng: Random generator (gates and measured sites).

    Returns:
        The circuit, ``depth`` layers.
    """
    if n_modes < 4 or n_modes % 2:
        raise ValueError(f"n_modes must be even and >= 4, got {n_modes}.")
    if depth < 1:
        raise ValueError(f"depth must be positive, got {depth}.")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1].")
    layers = []
    for t in range(depth):
        blocks = np.stack([haar_so4(rng) for _ in range(n_modes // 2)])
        sites = np.flatnonzero(rng.random(n_modes) < p)
        pairs = np.array([site_pair(int(j)) for j in sites], dtype=int).reshape(-1, 2)
        layers.append(Layer(None, blocks, 2 * (t % 2), pairs, np.ones(len(pairs))))
    return GaussianCircuit(n_modes, tuple(layers))


def kitaev_monitored(
    n_modes: int,
    depth: int,
    mu_odd: float,
    mu_even: float | None = None,
    coupling: float = 0.5,
    boundary: Boundary = "open",
) -> GaussianCircuit:
    """Circuit of Oshima et al., PRL 134, 240401 (2025).

    Per time step: ``U = exp(-i H)``, ``H = i J sum_l gamma_l gamma_{l+1}``
    (``+ i J gamma_{2L-1} gamma_0`` if periodic), then weak measurements of every
    bond ``(2j, 2j+1)`` with ``mu_o``, then of every bond ``(2j+1, 2j+2)`` with
    ``mu_e`` (default ``1 - mu_o``). Three layers per time step.
    """
    if n_modes < 2 or depth < 0:
        raise ValueError("need n_modes >= 2 and depth >= 0.")
    mu_e = 1.0 - mu_odd if mu_even is None else mu_even
    for mu in (mu_odd, mu_e):
        if not 0.0 <= mu <= 1.0:
            raise ValueError("measurement strengths must be in [0, 1].")
    if boundary not in ("open", "periodic"):
        raise ValueError("boundary must be 'open' or 'periodic'.")
    n2 = 2 * n_modes
    h = np.zeros((n2, n2))
    idx = np.arange(n2 - 1)
    h[idx, idx + 1] = 2 * coupling
    if boundary == "periodic":
        h[n2 - 1, 0] += 2 * coupling
    rot = np.asarray(expm(h - h.T))
    j = np.arange(n_modes)
    odd = np.stack([2 * j, 2 * j + 1], axis=1)
    even = np.stack([2 * j[:-1] + 1, 2 * j[:-1] + 2], axis=1)
    if boundary == "periodic":
        even = np.vstack([even, [[n2 - 1, 0]]])
    empty = np.zeros((0, 2), dtype=int)
    step = (
        Layer(rot, None, 0, empty, np.zeros(0)),
        Layer(None, None, 0, odd, np.full(len(odd), strength_to_m(mu_odd))),
        Layer(None, None, 0, even, np.full(len(even), strength_to_m(mu_e))),
    )
    return GaussianCircuit(n_modes, step * depth)


Record = tuple[np.ndarray, ...]
"""Outcomes ``+-1`` of one trajectory, one array per layer (its measured pairs)."""


def strength_to_m(mu: float) -> float:
    """``m = tanh(2 atanh mu) = 2 mu / (1 + mu^2)``."""
    return 2.0 * mu / (1.0 + mu * mu)


def vacuum_covariance(n_modes: int) -> np.ndarray:
    """Covariance of ``|0..0>``: ``Gamma_{2j, 2j+1} = 1``."""
    g = np.zeros((2 * n_modes, 2 * n_modes))
    j = np.arange(n_modes)
    g[2 * j, 2 * j + 1] = 1.0
    return g - g.T


def polarised_mode_covariance(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Covariance of ``rho = 2^-L (1 + i gamma_u gamma_v)``.

    ``gamma_u = sum_a u_a gamma_a`` with ``u, v`` orthonormal;
    ``Gamma = u v^T - v u^T``. ``rho`` has only a quadratic Majorana component.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if not (np.isclose(u @ u, 1) and np.isclose(v @ v, 1) and np.isclose(u @ v, 0)):
        raise ValueError("u and v must be orthonormal.")
    return np.asarray(np.outer(u, v) - np.outer(v, u))


def random_polarised_mode(n_modes: int, rng: np.random.Generator) -> np.ndarray:
    """Single-mode-polarised state with ``(u, v)`` Haar-random in ``O(2L)``.

    The ensemble has ``E[Gamma] = 0`` and ``E[Gamma_ab Gamma_cd] = delta / D_2`` for
    ``a < b``, ``c < d``, with ``D_2 = L (2L - 1)``.
    """
    q, _ = np.linalg.qr(rng.normal(size=(2 * n_modes, 2)))
    return polarised_mode_covariance(q[:, 0], q[:, 1])


def apply_rotation(gamma: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """``Gamma -> R Gamma R^T``."""
    return np.asarray(rot @ gamma @ rot.T)


def outcome_probability(gamma: np.ndarray, a: int, b: int, s: int, m: float) -> float:
    """Born probability ``(1 + s m Gamma_ab) / 2`` of outcome ``s`` on ``(a, b)``."""
    return 0.5 * (1.0 + s * m * gamma[a, b])


def measure_pair(gamma: np.ndarray, a: int, b: int, s: int, m: float) -> np.ndarray:
    """Covariance after the outcome ``s`` of the parity ``i gamma_a gamma_b``.

    Args:
        gamma: Covariance before the measurement (not modified).
        a, b: The two Majoranas, ``a != b``.
        s: Outcome ``+1`` or ``-1``.
        m: ``tanh(2 theta)`` in ``[0, 1]``.

    Returns:
        The normalised post-measurement covariance.

    Raises:
        ValueError: If the outcome has zero probability.
    """
    g = gamma[a, b]
    z = 1.0 + s * m * g
    if z <= 1e-300:
        raise ValueError("outcome has zero probability.")
    u = gamma[:, a].copy()
    v = gamma[:, b].copy()
    out = gamma + s * m * (g * gamma - (np.outer(u, v) - np.outer(v, u)))
    c = np.sqrt(max(0.0, 1.0 - m * m))
    out[a, :] = c * gamma[a, :]
    out[b, :] = c * gamma[b, :]
    out[:, a] = c * gamma[:, a]
    out[:, b] = c * gamma[:, b]
    out[a, b] = g + s * m
    out[b, a] = -(g + s * m)
    return np.asarray(out / z)


def rotate(gamma: np.ndarray, layer: Layer, inverse: bool = False) -> np.ndarray:
    """Apply the layer's unitary (``inverse``: its adjoint) to ``Gamma``."""
    if layer.dense is not None:
        r = layer.dense.T if inverse else layer.dense
        return np.asarray(r @ gamma @ r.T)
    if layer.blocks is None:
        return gamma
    blocks = layer.blocks.transpose(0, 2, 1) if inverse else layer.blocks
    n2 = gamma.shape[0]
    nb = len(blocks)
    g = np.roll(gamma, (-layer.shift, -layer.shift), axis=(0, 1))
    g4 = g[: 4 * nb].reshape(nb, 4, n2)
    g = g.copy()
    g[: 4 * nb] = np.einsum("kij,kjc->kic", blocks, g4).reshape(4 * nb, n2)
    g4 = g[:, : 4 * nb].reshape(n2, nb, 4)
    g[:, : 4 * nb] = np.einsum("rkj,kij->rki", g4, blocks).reshape(n2, 4 * nb)
    return np.asarray(np.roll(g, (layer.shift, layer.shift), axis=(0, 1)))


def _measure_layer(
    gamma: np.ndarray,
    layer: Layer,
    rng: np.random.Generator | None,
    outcomes: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Measure the layer's pairs, drawing (``rng``) or replaying ``outcomes``."""
    k = len(layer.pairs)
    if k > 1 and np.all(layer.strengths == 1.0):
        idx = layer.pairs.reshape(-1)
        if len(np.unique(idx)) == 2 * k:
            return _project_layer(gamma, layer.pairs, rng, outcomes)
    out = np.empty(k, dtype=np.int8)
    logp = 0.0
    for i, ((a, b), m) in enumerate(zip(layer.pairs, layer.strengths, strict=True)):
        if outcomes is None:
            assert rng is not None
            s = 1 if rng.random() < outcome_probability(gamma, a, b, 1, m) else -1
        else:
            s = int(outcomes[i])
        prob = outcome_probability(gamma, a, b, s, m)
        if prob <= 0.0:
            return gamma, out, -np.inf
        logp += float(np.log(prob))
        gamma = measure_pair(gamma, a, b, s, m)
        out[i] = s
    return gamma, out, logp


def _project_layer(
    gamma: np.ndarray,
    pairs: np.ndarray,
    rng: np.random.Generator | None,
    outcomes: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Projective measurement of disjoint pairs in one Schur-complement step.

    The outcomes are drawn (or replayed) sequentially on the ``2k x 2k`` block
    of the measured Majoranas ``M``, which the sequential updates of
    :func:`measure_pair` never leave. With ``Sigma`` the final block (``s`` on
    each pair), the rest ``R`` is then updated at once,
    ``Gamma'_RR = Gamma_RR + Gamma_RM (Sigma^-1 - Gamma_MM)^-1 Gamma_MR``,
    ``Gamma'_RM = 0``, ``Gamma'_MM = Sigma`` (equal to the sequential updates;
    ``Sigma^-1 = -Sigma``).
    """
    k = len(pairs)
    idx = pairs.reshape(-1)
    sub = gamma[np.ix_(idx, idx)]
    local = np.arange(2 * k).reshape(k, 2)
    out = np.empty(k, dtype=np.int8)
    logp = 0.0
    work = sub
    for i, (a, b) in enumerate(local):
        if outcomes is None:
            assert rng is not None
            s = 1 if rng.random() < outcome_probability(work, a, b, 1, 1.0) else -1
        else:
            s = int(outcomes[i])
        prob = outcome_probability(work, a, b, s, 1.0)
        if prob <= 0.0:
            return gamma, out, -np.inf
        logp += float(np.log(prob))
        work = measure_pair(work, a, b, s, 1.0)
        out[i] = s
    sigma = np.zeros((2 * k, 2 * k))
    sigma[local[:, 0], local[:, 1]] = out
    sigma[local[:, 1], local[:, 0]] = -out
    rest = np.setdiff1d(np.arange(gamma.shape[0]), idx)
    g_rm = gamma[np.ix_(rest, idx)]
    new = np.zeros_like(gamma)
    new[np.ix_(rest, rest)] = gamma[np.ix_(rest, rest)] + g_rm @ np.linalg.solve(
        -sigma - sub, -g_rm.T
    )
    new[np.ix_(idx, idx)] = sigma
    new = 0.5 * (new - new.T)
    return new, out, logp


def run_forward(
    circuit: GaussianCircuit,
    gamma0: np.ndarray,
    rng: np.random.Generator | None = None,
    record: Record | None = None,
) -> tuple[np.ndarray, Record, float]:
    """Evolve the input ``gamma0`` through the circuit.

    Outcomes are drawn with the Born rule (``rng``) or replayed (``record``).

    Returns:
        The final covariance, the record and ``log p(record | rho_0)``
        (``-inf`` and an unfinished state if the replayed record is impossible).
    """
    if (rng is None) == (record is None):
        raise ValueError("give exactly one of rng and record.")
    gamma = np.array(gamma0, dtype=float)
    outs: list[np.ndarray] = []
    logp = 0.0
    for t, layer in enumerate(circuit.layers):
        gamma = rotate(gamma, layer)
        gamma, o, lp = _measure_layer(
            gamma, layer, rng, None if record is None else record[t]
        )
        outs.append(o)
        logp += lp
        if lp == -np.inf:
            break
    return gamma, tuple(outs), logp


def run_effect(
    circuit: GaussianCircuit,
    rng: np.random.Generator | None = None,
    record: Record | None = None,
) -> tuple[np.ndarray, Record, float]:
    """Covariance of the normalised effect ``e_m = E_m / Tr E_m``.

    Runs the time-reversed circuit (last layer first: its measurements, then the
    adjoint of its unitary) from ``I / 2^L``. With ``rng`` the record is drawn
    from ``p_0(m) = Tr E_m / 2^L``, the Born law of the maximally mixed input;
    with ``record`` it is replayed.

    Returns:
        ``Gamma_m``, the record (in forward layer order) and ``log p_0(m)``.
    """
    if (rng is None) == (record is None):
        raise ValueError("give exactly one of rng and record.")
    gamma = np.zeros((circuit.n_majoranas, circuit.n_majoranas))
    outs: list[np.ndarray] = [np.zeros(0, dtype=np.int8)] * circuit.depth
    logp = 0.0
    for t in reversed(range(circuit.depth)):
        layer = circuit.layers[t]
        gamma, outs[t], lp = _measure_layer(
            gamma, layer, rng, None if record is None else record[t]
        )
        logp += lp
        if lp == -np.inf:
            break
        gamma = rotate(gamma, layer, inverse=True)
    return gamma, tuple(outs), logp


def quadratic_overlap(gamma_effect: np.ndarray, gamma_input: np.ndarray) -> float:
    """``2^L Tr[e_m rho]`` for an input with only a quadratic component.

    For ``rho = 2^-L (1 + sum_{a<b} G_ab i gamma_a gamma_b)`` (e.g. a single
    polarised mode) this equals ``1 + sum_{a<b} G_ab Gamma^m_ab`` exactly, so
    ``p(m | rho) = p_0(m) * quadratic_overlap``.
    """
    return float(1.0 + 0.5 * np.sum(gamma_effect * gamma_input))


def upper_features(gamma: np.ndarray) -> np.ndarray:
    """The ``D_2 = L (2L - 1)`` entries ``Gamma_ab``, ``a < b`` (row-major)."""
    iu = np.triu_indices(gamma.shape[0], k=1)
    return np.asarray(gamma[iu])
