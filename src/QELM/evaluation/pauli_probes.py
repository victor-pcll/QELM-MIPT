"""Isotropic tomography with single-Pauli probe states ``(I ± P_a) / 2^N``.

Setting of :mod:`QELM.evaluation.synthetic_tasks` (periodic Haar brickwork,
``Z`` measurements with probability ``p``, no final readout, flat Gaussian
Pauli targets, ridge decoder ``g_hat = (J_S + lambda)^-1 phi / K``). The
Haar-random pure inputs of #418 are replaced by a finite ensemble of mixed
states: draw one of the ``D = 4^N - 1`` non-identity Pauli strings ``P_a``
uniformly and a sign ``s = ±1`` uniformly, and send

    rho_{a, s} = (I + s P_a) / 2^N,     g_b = s delta_{ab}.

**Hypothesis H1.** The exact mean ``R^2`` of
:func:`QELM.evaluation.synthetic_tasks.task_r2` needs only ``E[g] = 0`` and
``E[g g^T] = sigma^2 I``. Here ``E[g] = 0`` (the sign) and
``E[g g^T] = I / D`` (uniform ``a``), so the same formula holds with
``sigma^2 = 1 / (4^N - 1)`` instead of ``1 / (2^N + 1)``, the same frame ``J``
(a property of the circuit only) and the matched ridge
``lambda = 1 / (K sigma^2) = (4^N - 1) / K``.

**Born rule of a probe.** With ``E_m`` the effect of record ``m`` and
``e_m = E_m / Tr E_m``,
``Pr(m | rho_{a, s}) = Tr[E_m] / 2^N (1 + s Tr[e_m P_a]) = p_0(m) (1 + s v_m)``,
``|v_m| <= 1``. Records of a probe are drawn exactly by rejection: draw ``m``
from ``p_0`` (the maximally mixed input) and keep it with probability
``(1 + s v_m) / 2`` (acceptance 1/2 on average, since ``sum_m p_0 v_m = 0``).
An experiment can realise the same distribution by preparing, for each shot,
a random eigenstate of ``P_a`` with eigenvalue ``s``.

**Scores.** ``c(m) . g = s Tr[e_m P_a]`` and ``|g|^2 = 1``, so the per-input
quantity ``s_in = 2 g_hat . g - |g_hat|^2`` of
:func:`QELM.evaluation.synthetic_tasks.decoder_terms` gives
``R^2 = E[s_in]`` directly.
"""

from __future__ import annotations

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit, sample_effects

_PAULI = np.array(
    [
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
        [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]],
    ],
    dtype=np.complex128,
)


def probe_sigma2(n: int) -> float:
    """``sigma^2 = 1 / (4^N - 1)`` of the single-Pauli probe ensemble."""
    return 1.0 / (4.0**n - 1)


def probe_lambda(n: int, shots: float | np.ndarray) -> np.ndarray:
    """Matched ridge ``lambda = 1 / (K sigma^2) = (4^N - 1) / K``."""
    return np.asarray((4.0**n - 1) / np.asarray(shots, dtype=float))


def pauli_index(labels: np.ndarray) -> int:
    """Index ``sum_q a_q 4^(N-1-q)`` of a string (convention of ``fisher_anatomy``)."""
    idx = 0
    for a in np.asarray(labels, dtype=int).tolist():
        idx = 4 * idx + int(a)
    return idx


def pauli_labels(index: int, n: int) -> np.ndarray:
    """Inverse of :func:`pauli_index`: digits ``I, X, Y, Z = 0..3``, qubit 0 first."""
    if not 0 <= index < 4**n:
        raise ValueError(f"index must be in [0, 4^{n}).")
    out = np.empty(n, dtype=int)
    for q in range(n - 1, -1, -1):
        out[q] = index % 4
        index //= 4
    return out


def draw_probe(n: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """A uniform non-identity Pauli string and a uniform sign ``±1``."""
    index = int(rng.integers(1, 4**n))
    sign = 1 if rng.random() < 0.5 else -1
    return pauli_labels(index, n), sign


def pauli_matrix(labels: np.ndarray) -> np.ndarray:
    """Dense ``P_{a_0} (x) ... (x) P_{a_{N-1}}`` (qubit 0 the most significant bit)."""
    out = np.ones((1, 1), dtype=np.complex128)
    for a in np.asarray(labels, dtype=int).tolist():
        out = np.kron(out, _PAULI[a])
    return out


def probe_state(labels: np.ndarray, sign: int) -> np.ndarray:
    """Density matrix ``(I + s P_a) / 2^N``."""
    p = pauli_matrix(labels)
    dim = p.shape[0]
    return np.asarray((np.eye(dim) + sign * p) / dim)


def pauli_action(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``P |j> = phase_j |j xor x>``: the flip mask ``x`` and the phases.

    Returns:
        ``(target, phase)``: ``target[j] = j xor x`` and ``phase[j]``.
    """
    labels = np.asarray(labels, dtype=int)
    n = len(labels)
    j = np.arange(2**n)
    target = j.copy()
    phase = np.ones(2**n, dtype=np.complex128)
    for q, a in enumerate(labels.tolist()):
        bit = (j >> (n - 1 - q)) & 1
        if a in (1, 2):
            target ^= 1 << (n - 1 - q)
        if a == 2:  # Y|0> = i|1>, Y|1> = -i|0>
            phase *= np.where(bit == 0, 1j, -1j)
        elif a == 3:
            phase *= np.where(bit == 0, 1.0, -1.0)
    return target, phase


def pauli_values(effects: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """``v_m = Tr[e_m P_a]`` for a stack of effects, without forming ``P_a``.

    ``Tr[e P] = sum_j <j| e P |j> = sum_j phase_j e[j, j xor x]``.
    """
    target, phase = pauli_action(labels)
    j = np.arange(len(target))
    vals = effects[:, j, target].astype(np.complex128) @ phase
    return np.asarray(vals.real)


def probe_scores(effects: np.ndarray, labels: np.ndarray, sign: int) -> np.ndarray:
    """``c(m) . g = s Tr[e_m P_a]`` for each effect."""
    return np.asarray(sign * pauli_values(effects, labels))


def sample_effects_for_probe(
    circuit: HaarCircuit,
    labels: np.ndarray,
    sign: int,
    shots: int,
    rng: np.random.Generator,
    batch: int = 64,
    dtype: type = np.complex128,
) -> np.ndarray:
    """Draw ``K`` records with the Born rule of ``(I + s P_a) / 2^N``.

    Rejection from the maximally mixed input: a record ``m ~ p_0`` is kept
    with probability ``(1 + s Tr[e_m P_a]) / 2``. Accepted records are
    independent and follow ``p_0(m) (1 + s Tr[e_m P_a])`` exactly.

    Returns:
        ``e``, shape ``(K, 2^N, 2^N)``: normalised effects.
    """
    dim = 2**circuit.n
    if len(labels) != circuit.n:
        raise ValueError("labels must have one digit per qubit.")
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1.")
    out = np.empty((shots, dim, dim), dtype=dtype)
    got = 0
    while got < shots:
        b = min(batch, max(2 * (shots - got), 1))
        e = sample_effects(circuit, b, rng, batch=b, dtype=dtype)
        v = sign * pauli_values(e, labels)
        keep = rng.random(b) < (1.0 + v) / 2.0
        take = e[keep][: shots - got]
        out[got : got + len(take)] = take
        got += len(take)
    return out
