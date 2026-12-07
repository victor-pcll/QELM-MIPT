"""Reference qubit read by a Bayesian decoder that knows the circuit (issue #432).

**Protocol.** The periodic Haar brickwork of :mod:`QELM.evaluation.born_spectrum`
(gates **and** measured sites fixed per circuit, a ``Z`` measurement of each
site with probability ``p`` after every half-layer, no final readout) runs
from ``|0...0>``. After ``t0`` half-layers (the scrambling phase), the
middle site is measured and reset to ``|Q>``, with a hidden bit ``Q`` drawn
uniformly; the circuit then runs ``T`` more half-layers. The record ``m``
(every outcome, with the measured sites, which are fixed by the circuit) is
what the observer sees.

This is the purification probe of Gullans & Huse, PRX 10, 041020 (2020), and
of Dehghani et al., Nat. Commun. 14, 2918 (2023) (``t0 = 0``), in its
learnability form: a reference qubit ``R`` in a Bell pair with the site, then
measured in ``Z`` at the end, gives the same joint law of ``(Q, m)``, since
``R`` is never touched by the circuit.

**Decoder.** Knowing the gates ``U``, the likelihoods ``P(m | Q, U)`` follow
from the two branches ``|A_Q(m)>``: the state of the system evolved from the
site set to ``Q`` and projected on the outcomes of ``m``, with ``P(m | Q, U) =
|A_Q(m)|^2`` (up to a factor common to both ``Q``). Both branches are evolved
with the same gates and projectors; the outcomes are drawn from the branch of
the true ``Q``. The posterior log-odds of one record are

    llr(m) = log P(m | Q = 0, U) - log P(m | Q = 1, U),

and the reduced state of ``R`` in the Bell picture, ``rho_R = A A^dagger``
with ``A`` the ``2 x 2^N`` matrix of the branches (normalised jointly), gives
the Bloch vector of ``R``: ``z = <Z_R> = tanh(llr / 2)`` is the posterior
mean of ``1 - 2Q``, and ``|r|`` measures the purification of ``R``. This is
the optimal (postBQP) decoder of Agrawal et al., PRX 12, 041002 (2022), and
of Barratt et al., PRL 129, 200602 (2022), for the reference qubit.

**Finite shot budget.** With ``K`` records of the same circuit and the same
hidden ``Q``, the Bayes guess is the sign of ``sum_k llr(m_k)``;
:func:`k_shot_accuracy` estimates its accuracy by resampling the records of
one circuit. ``K = 1`` gives ``E[(1 + |z|) / 2]``; ``K -> infinity`` gives 1
on every circuit with any information, so only a finite ``K`` can show a
transition.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit, apply_half_layer

_TINY = 1e-300


@dataclass(frozen=True)
class ReferenceRecords:
    """Records of one circuit, read by the Bayesian decoder.

    Attributes:
        q: Hidden bit of each record, ``0`` or ``1``, shape ``(S,)``.
        llr: Posterior log-odds ``log P(m | 0) - log P(m | 1)``, shape ``(S,)``.
        bloch: Bloch vector of ``R`` conditioned on the record, ``(S, 3)``.
        outcomes: Outcomes ``0`` or ``1`` of every measurement in time order
            (the reset measurement at ``t0`` first among those of half-layer
            ``t0``), shape ``(S, M)``, or ``None`` if not requested.
    """

    q: np.ndarray
    llr: np.ndarray
    bloch: np.ndarray
    outcomes: np.ndarray | None = None


def sample_reference_records(
    circuit: HaarCircuit,
    t0: int,
    records: int,
    rng: np.random.Generator,
    site: int | None = None,
    batch: int = 256,
    return_outcomes: bool = False,
) -> ReferenceRecords:
    """Draw records of a circuit with a hidden bit and read them exactly.

    Args:
        circuit: The circuit (gates and measured sites), ``t0 + T`` half-layers.
        t0: Half-layer before which the site is measured and reset to ``|Q>``,
            from 0 to ``depth - 1``.
        records: Number ``S`` of records.
        rng: Generator of the hidden bits and of the outcomes.
        site: Site that carries ``Q``; the middle site ``n // 2`` by default.
        batch: Records evolved together.
        return_outcomes: Also return the outcomes of every record.

    Returns:
        The :class:`ReferenceRecords`.

    Raises:
        ValueError: If ``t0`` or ``site`` is out of range.
    """
    n = circuit.n
    if not 0 <= t0 < circuit.depth:
        raise ValueError(f"t0 must be in [0, {circuit.depth - 1}], got {t0}.")
    s = n // 2 if site is None else site
    if not 0 <= s < n:
        raise ValueError(f"site must be in [0, {n - 1}], got {s}.")
    q = np.empty(records, dtype=np.int8)
    llr = np.empty(records)
    bloch = np.empty((records, 3))
    outs: list[np.ndarray] = []
    for start in range(0, records, batch):
        b = min(batch, records - start)
        qb, lb, rb, ob = _run_batch(circuit, t0, s, b, rng, return_outcomes)
        q[start : start + b] = qb
        llr[start : start + b] = lb
        bloch[start : start + b] = rb
        if ob is not None:
            outs.append(ob)
    outcomes = np.concatenate(outs, axis=0) if return_outcomes else None
    return ReferenceRecords(q=q, llr=llr, bloch=bloch, outcomes=outcomes)


def _measure_single(
    psi: np.ndarray, site: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Born measurement of ``site`` on ``psi`` ``(dim, batch)``, in place."""
    batch = psi.shape[-1]
    v = psi.reshape(2**site, 2, -1, batch)
    zero = v[:, 0]
    p0 = np.einsum("xyb,xyb->b", zero.conj(), zero).real
    one = rng.random(batch) >= p0
    v[:, 0] *= np.where(one, 0.0, 1.0 / np.sqrt(np.maximum(p0, _TINY)))
    v[:, 1] *= np.where(one, 1.0 / np.sqrt(np.maximum(1.0 - p0, _TINY)), 0.0)
    return psi, one


def _measure_pair(
    psi: np.ndarray, site: int, q: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Measure ``site`` on both branches ``psi`` ``(dim, 2, batch)``, in place.

    The outcome is drawn from the branch ``q`` of each record; both branches
    are projected on it and renormalised jointly (``|A_0|^2 + |A_1|^2 = 1``),
    which keeps the ratio of their norms, the likelihood ratio.
    """
    batch = psi.shape[-1]
    v = psi.reshape(2**site, 2, -1, 2, batch)
    n0 = np.einsum("xyrb,xyrb->rb", v[:, 0].conj(), v[:, 0]).real
    n1 = np.einsum("xyrb,xyrb->rb", v[:, 1].conj(), v[:, 1]).real
    cols = np.arange(batch)
    w0, w1 = n0[q, cols], n1[q, cols]
    p0 = w0 / np.maximum(w0 + w1, _TINY)
    one = rng.random(batch) >= p0
    kept = np.where(one, n1.sum(axis=0), n0.sum(axis=0))
    scale = 1.0 / np.sqrt(np.maximum(kept, _TINY))
    v[:, 0] *= np.where(one, 0.0, scale)
    v[:, 1] *= np.where(one, scale, 0.0)
    return one


def _run_batch(
    circuit: HaarCircuit,
    t0: int,
    site: int,
    batch: int,
    rng: np.random.Generator,
    return_outcomes: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    n = circuit.n
    dim = 2**n
    q = rng.integers(0, 2, size=batch).astype(np.int8)
    outs: list[np.ndarray] = []
    psi = np.zeros((dim, batch), dtype=complex)
    psi[0] = 1.0
    pair: np.ndarray = np.empty(0)
    for t in range(circuit.depth):
        if t == t0:
            psi, one = _measure_single(psi, site, rng)
            outs.append(one)
            v = psi.reshape(2**site, 2, -1, batch)
            kept = np.where(one, v[:, 1], v[:, 0])  # (2**site, rest, batch)
            pair = np.zeros((2**site, 2, kept.shape[1], 2, batch), dtype=complex)
            pair[:, 0, :, 0] = kept / np.sqrt(2.0)  # branch Q = 0: site in |0>
            pair[:, 1, :, 1] = kept / np.sqrt(2.0)  # branch Q = 1: site in |1>
            pair = pair.reshape(dim, 2, batch)
        if t < t0:
            psi = apply_half_layer(psi, n, t, circuit.gates[t])
            for m in np.flatnonzero(circuit.mask[t]).tolist():
                psi, one = _measure_single(psi, m, rng)
                outs.append(one)
        else:
            pair = apply_half_layer(
                pair.reshape(dim, -1), n, t, circuit.gates[t]
            ).reshape(dim, 2, batch)
            for m in np.flatnonzero(circuit.mask[t]).tolist():
                outs.append(_measure_pair(pair, m, q, rng))
    norms = np.einsum("xrb,xrb->rb", pair.conj(), pair).real
    overlap = np.einsum("xb,xb->b", pair[:, 0], pair[:, 1].conj())  # rho_01
    total = np.maximum(norms.sum(axis=0), _TINY)
    bloch = np.stack(
        [
            2.0 * overlap.real / total,
            -2.0 * overlap.imag / total,
            (norms[0] - norms[1]) / total,
        ],
        axis=1,
    )
    llr = np.log(np.maximum(norms[0], _TINY)) - np.log(np.maximum(norms[1], _TINY))
    outcomes = (
        np.stack(outs, axis=1).astype(np.int8)
        if return_outcomes and outs
        else (np.zeros((batch, 0), dtype=np.int8) if return_outcomes else None)
    )
    return q, llr, bloch, outcomes


def k_shot_accuracy(
    q: np.ndarray,
    llr: np.ndarray,
    ks: Sequence[int],
    rng: np.random.Generator,
    resamples: int = 1000,
) -> np.ndarray:
    """Accuracy of the Bayes guess ``sign(sum_k llr_k)`` from ``K`` records.

    The ``K`` records share the hidden bit: for each ``Q`` they are drawn
    without replacement among the records of the circuit with that ``Q``, and
    the accuracy is averaged over the two values of ``Q`` (uniform prior). A
    zero sum counts 1/2.

    Args:
        q: Hidden bits, shape ``(S,)``.
        llr: Log-odds of the records, shape ``(S,)``.
        ks: Shot budgets ``K``, each at most the number of records of the
            smaller class.
        rng: Generator of the resampling.
        resamples: Draws of ``K`` records per class.

    Returns:
        Accuracies, shape ``(len(ks),)``.

    Raises:
        ValueError: If a ``K`` is below 1 or above the size of a class.
    """
    q = np.asarray(q)
    llr = np.asarray(llr, dtype=float)
    ks_arr = np.asarray(list(ks), dtype=int)
    k_max = int(ks_arr.max())
    acc = np.zeros(len(ks_arr))
    for value in (0, 1):
        y = llr[q == value] * (1.0 - 2.0 * value)  # evidence for the truth
        if ks_arr.min() < 1 or k_max > y.size:
            raise ValueError(f"K must be in [1, {y.size}] for Q = {value}, got {ks}.")
        order = rng.random((resamples, y.size)).argsort(axis=1)[:, :k_max]
        sums = np.cumsum(y[order], axis=1)[:, ks_arr - 1]
        score = np.where(sums > 0, 1.0, np.where(sums < 0, 0.0, 0.5))
        acc += 0.5 * score.mean(axis=0)
    return acc


def reference_entropy_bits(bloch: np.ndarray) -> np.ndarray:
    """Von Neumann entropy of ``R`` in bits for each Bloch vector ``(S, 3)``."""
    r = np.clip(np.linalg.norm(np.asarray(bloch, dtype=float), axis=-1), 0.0, 1.0)
    lam = np.stack([(1.0 + r) / 2.0, (1.0 - r) / 2.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(lam > 1e-15, -lam * np.log2(lam), 0.0)
    return np.asarray(terms.sum(axis=0))
