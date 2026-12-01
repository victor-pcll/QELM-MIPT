"""Relative contrast of the record probabilities, without final readout (#406).

For one circuit and one mid-circuit record ``m`` with effect
``E = K_m^dagger K_m``, the feature seen by a decoder is ``x -> Pr(m | x) =
Tr[E rho(x)]``. With ``rho_E = E / Tr E = 2^-N sum_P c_P P`` (``c_I = 1``,
convention of :mod:`QELM.evaluation.no_readout`) and an input ensemble whose
monomials ``B_P(x) = Tr[rho(x) P]`` satisfy ``E[B_P] = 0`` and
``E[B_P B_Q] = w_P delta_PQ`` for ``P != I``, the **relative contrast** of the
record is

    kappa(m) = Var_x Pr(m | x) / E_x[Pr(m | x)]^2 = sum_{P != I} w_P c_P^2.

Three ensembles, :data:`ENSEMBLES`:

- ``"design"``: a state 2-design on the ``N`` inputs (Haar states, uniform
  stabilizer states), ``w_P = 1 / (2^N + 1)``. Then
  ``kappa = W / (2^N + 1) = (2^{N - Delta} - 1) / (2^N + 1)`` exactly
  (Parseval, ``1 + W = 2^{N - Delta}``), close to ``2^{-Delta}`` when
  ``2^{N - Delta} >> 1``;
- ``"sphere"``: product of uniform Bloch-sphere states (or of the six Pauli
  eigenstates), ``w_P = 3^{-|P|}``, the ``UniformBlochEncoding`` moments;
- ``"xz"``: product of states on the XZ great circle (or ``|0>, |1>, |+>,
  |->``), ``w_P = 2^{-|P|}`` for strings without ``Y``, 0 otherwise.

For the product ensembles,
``1 + kappa = sum_A y^{|A|} (1 - y)^{N - |A|} (1 + W_A)`` with ``y = 1/3``
(sphere): an average of ``2^{|A| - S_2(A)}`` over random regions ``A`` of
the inputs, so ``kappa`` is no longer a function of ``Delta`` alone.

Born average. With ``E[B_P] = 0``, ``E_x Pr(m | x) = Tr E / 2^N`` is the Born
probability of the maximally mixed input, the one with which
:func:`QELM.evaluation.haar_mipt.evolve_kraus` draws its records. The
Born-weighted mean of the contrast is

    chi2 = E_m[kappa(m)] = sum_m Var_x Pr(m | x) / Pr(m)
         = E_x chi^2( Pr(. | x) || Pr(.) ),

the mean chi-square divergence of the record distribution from its
input average. It is also ``Tr[M^+ Sigma] = sum_k mu_k``, the sum of the
squared canonical correlations of one shot with the input
(:func:`QELM.evaluation.fourier_framework.canonical_spectrum`); for a target
drawn isotropically in the monomials (``E[beta_P^2] w_P`` constant), the
single-shot population ``R^2`` of the best linear readout of the histogram is
``chi2 / D`` on average, ``D`` the number of visible strings ``P != I``.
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
from QELM.evaluation.no_readout import _walsh_hadamard
from QELM.models.circuits.stabilizer import stabilizer_matrix

ENSEMBLES = ("design", "sphere", "xz")

# Above this rank, the 2^r elements of a stabilizer group are not enumerated.
MAX_GROUP_RANK = 24


def pauli_squares(rho: np.ndarray, n: int) -> np.ndarray:
    """``c_P^2`` of ``rho = 2^-N sum_P c_P P``, indexed by ``(x, z)``.

    Args:
        rho: ``2^N x 2^N`` Hermitian matrix of trace 1 (or its transpose),
            qubit 0 the most significant bit.
        n: Number of qubits.

    Returns:
        Real array ``(2^N, 2^N)``: entry ``[x, z]`` is ``c_P^2`` of the
        string ``P ~ X^x Z^z`` (bit ``N - 1 - s`` of ``x`` is site ``s``).
        Entry ``[0, 0]`` is 1.
    """
    dim = 2**n
    i = np.arange(dim)
    f = rho[i[None, :], i[None, :] ^ i[:, None]]
    _walsh_hadamard(f)
    return np.asarray(np.abs(f).astype(np.float64) ** 2)


def _popcount(a: np.ndarray) -> np.ndarray:
    return np.asarray(np.bitwise_count(a.astype(np.uint64)), dtype=np.int64)


def contrasts_from_squares(c2: np.ndarray, n: int) -> np.ndarray:
    """``kappa`` of each ensemble of :data:`ENSEMBLES` from :func:`pauli_squares`."""
    dim = 2**n
    i = np.arange(dim)
    x, z = i[:, None], i[None, :]
    weight = _popcount(x | z)
    no_y = (x & z) == 0
    design = (c2.sum() - 1.0) / (dim + 1)
    sphere = float(np.sum(c2 * 3.0 ** (-weight.astype(float)))) - 1.0
    xz = float(np.sum(np.where(no_y, c2 * 2.0 ** (-weight.astype(float)), 0.0))) - 1.0
    return np.array([design, sphere, xz])


def contrast_direct(effect: np.ndarray, ensemble: str) -> float:
    """``Var_x Pr / E_x[Pr]^2`` by explicit enumeration of the input states.

    For checks at small ``N``: ``"sphere"`` enumerates the ``6^N`` products
    of Pauli eigenstates, ``"xz"`` the ``4^N`` products of ``|0>, |1>, |+>,
    |->``. Both have the stated first and second moments exactly.

    Args:
        effect: ``2^N x 2^N`` positive matrix.
        ensemble: ``"sphere"`` or ``"xz"``.
    """
    s = 1 / np.sqrt(2)
    one = {
        "xz": [[1, 0], [0, 1], [s, s], [s, -s]],
        "sphere": [[1, 0], [0, 1], [s, s], [s, -s], [s, 1j * s], [s, -1j * s]],
    }[ensemble]
    kets = np.array(one, dtype=complex)
    n = int(np.log2(effect.shape[0]))
    states = kets
    for _ in range(n - 1):
        states = np.einsum("ai,bj->abij", states, kets).reshape(
            states.shape[0] * kets.shape[0], -1
        )
    probs = np.einsum("ai,ij,aj->a", states.conj(), effect, states).real
    return float(probs.var() / probs.mean() ** 2)


def haar_contrast_sample(
    n: int,
    p: float,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
    dtype: type = np.complex128,
) -> np.ndarray:
    """One Haar circuit and Born record: ``Delta`` and the three ``kappa``.

    The circuit and record are those of
    :func:`QELM.evaluation.haar_mipt.haar_record` with the same ``rng``.

    Returns:
        Array ``(len(checkpoints), 4)``: ``Delta``, ``kappa_design``,
        ``kappa_sphere``, ``kappa_xz``.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    out = np.zeros((len(checkpoints), 1 + len(ENSEMBLES)))
    for i, k, _ in evolve_kraus(n, p, checkpoints, rng, dtype):
        m = k[np.flatnonzero(np.any(k != 0, axis=1))]
        e = (m.conj().T @ m).astype(np.complex128)
        e /= np.trace(e).real
        c2 = pauli_squares(e, n)
        out[i, 0] = n - np.log2(c2.sum())
        out[i, 1:] = contrasts_from_squares(c2, n)
    return out


def group_elements(group: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``x`` and ``z`` bit masks of the ``2^r`` elements of a stabilizer group.

    Args:
        group: ``[x | z]`` independent generators, shape ``(r, 2 N)``.
        n: Number of qubits, at most 64.

    Returns:
        ``(x, z)``, two ``uint64`` arrays of length ``2^r`` (signs dropped;
        bit ``s`` is site ``s``).
    """
    r = group.shape[0]
    if r > MAX_GROUP_RANK:
        raise ValueError(f"group rank {r} > {MAX_GROUP_RANK}: too many elements.")
    bits = np.uint64(1) << np.arange(n, dtype=np.uint64)
    gx = (group[:, :n].astype(np.uint64) * bits).sum(axis=1, dtype=np.uint64)
    gz = (group[:, n:].astype(np.uint64) * bits).sum(axis=1, dtype=np.uint64)
    x = np.zeros(1, dtype=np.uint64)
    z = np.zeros(1, dtype=np.uint64)
    for a, b in zip(gx, gz, strict=True):
        x = np.concatenate([x, x ^ a])
        z = np.concatenate([z, z ^ b])
    return x, z


def clifford_contrasts(
    group: np.ndarray, n: int, max_rank: int = MAX_GROUP_RANK
) -> np.ndarray:
    """``(Delta, kappa_design, kappa_sphere, kappa_xz)`` of a stabilizer effect.

    ``rho_E`` is the normalised projector on the group ``G``: ``c_P^2 = 1``
    on ``G`` and 0 elsewhere, so ``kappa = sum_{g in G, g != I} w_g``.
    ``kappa_sphere`` and ``kappa_xz`` are ``nan`` when ``G`` has more than
    ``2^max_rank`` elements (``max_rank <= MAX_GROUP_RANK``).
    """
    r = group.shape[0]
    design = (2.0**r - 1.0) / (2.0**n + 1.0)
    sphere = xz = float("nan")
    if r <= min(max_rank, MAX_GROUP_RANK):
        x, z = group_elements(group, n)
        weight = _popcount(x | z).astype(float)
        sphere = float(np.sum(3.0**-weight)) - 1.0
        no_y = (x & z) == 0
        xz = float(np.sum(2.0 ** -weight[no_y])) - 1.0
    return np.array([float(n - r), design, sphere, xz])


def clifford_contrast_sample(
    n: int,
    p: float,
    checkpoints: Sequence[int],
    rng: np.random.Generator,
    max_rank: int = MAX_GROUP_RANK,
) -> np.ndarray:
    """One Clifford circuit: :func:`clifford_contrasts` at each checkpoint.

    Circuit of :func:`QELM.evaluation.no_readout.clifford_sample`; the group,
    hence every contrast, does not depend on the outcomes, so the Born
    average over records is trivial. ``max_rank`` is passed to
    :func:`clifford_contrasts`.

    Returns:
        Array ``(len(checkpoints), 4)``.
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
    out = np.zeros((len(cps), 1 + len(ENSEMBLES)))
    t0 = 0
    for i, t1 in enumerate(cps):
        seg = CliffordQELM(gates=gates[t0:t1], measured=measured[t0:t1])
        sim.do_circuit(stim.Circuit(body_program(seg, final=False)))
        group = _reference_group(stabilizer_matrix(sim), n)
        out[i] = clifford_contrasts(group, n, max_rank)
        t0 = t1
    return out


def contrast_ceiling(n: int, ensemble: str) -> float:
    """Largest ``kappa`` of one record: that of a pure product effect.

    ``(2^N - 1) / (2^N + 1)`` for ``"design"`` (any pure effect),
    ``(4/3)^N - 1`` for
    ``"sphere"`` and ``(3/2)^N - 1`` for ``"xz"`` (a product of Pauli
    eigenstates, of the XZ circle for ``"xz"``). ``1 + kappa`` is
    ``2^N`` times the purity of ``rho_E`` after the local depolarisation of
    Pauli eigenvalue ``sqrt(w_1)``, largest for a pure product state.
    """
    if ensemble == "design":
        return float((2.0**n - 1.0) / (2.0**n + 1.0))
    base = {"sphere": 4.0 / 3.0, "xz": 1.5}[ensemble]
    return float(base**n - 1.0)


def learnability_ratio(kappa_mean: np.ndarray, n: int, ensemble: str) -> np.ndarray:
    """``eta_2 = E_m[kappa] / kappa_max`` in ``[0, 1]``.

    For ``"design"``, ``eta_2 = E_m[2^{N - Delta(m)} - 1] / (2^N - 1)``: the
    single-shot (``K = 1``) population ``R^2`` of an isotropic target,
    divided by its value for a projective measurement.
    """
    return np.asarray(kappa_mean) / contrast_ceiling(n, ensemble)
