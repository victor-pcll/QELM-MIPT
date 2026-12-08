"""Parity of a basis-state input decoded with knowledge of the circuit (issue #430).

Setting of :mod:`QELM.evaluation.born_spectrum` (periodic Haar brickwork, a
``Z`` measurement of each site with probability ``p`` after every half-layer,
no final readout). The input is a computational basis state ``|x>`` with ``x``
uniform over the ``2^N`` bit strings, and the label is its parity
``y = (-1)^{|x|}``, the eigenvalue of ``Z^{(x)N}``: a **global** label.

**Posterior of one record.** For a record ``m`` with normalised effect
``e_m = E_m / Tr E_m``, Bayes' rule with the uniform prior gives

    q_m(x) = Pr(x | m) = <x| e_m |x>,      sum_x q_m(x) = 1,

the diagonal of the effect: the squared column norms of the Kraus operator.
The ``Z`` coordinates of the record are its Walsh-Hadamard transform,
``c_a(m) = Tr[e_m Z_a] = sum_x (-1)^{a.x} q_m(x)``, and ``c_parity(m)`` is the
posterior mean of the parity after one record.

**Bayes-optimal decoder.** With ``K`` records of the same input,
``Pr(x | m_1..m_K) ∝ prod_k q_{m_k}(x)``; the decoder outputs the posterior
mean ``y_hat`` of the parity (``R^2``) and its sign (accuracy). No decoder of
the records does better. At ``K = 1`` its mean ``R^2`` is exactly
``J_par = E_m[c_parity(m)^2]``, the per-shot Fisher information of #429.

**Records of a given input.** The records of the circuit are drawn once, with
the Born rule of the maximally mixed input (a *pool*). Since
``Pr(m | x) / Pr(m) = 2^N q_m(x)``, the records of the input ``x`` are drawn
from the pool with weights ``q_m(x)`` (importance resampling, without
replacement: the Gumbel top-``K`` trick). This needs ``K`` much smaller than
the pool.

**Linear decoder of #418, restricted to the Z subspace.** A uniform basis
state has ``Z`` coordinates ``z_a(x) = (-1)^{a.x}`` with zero mean and
covariance ``I`` on the ``2^N - 1`` non-identity ``Z`` strings, and no weight
on the other Pauli strings. The decoder of
:mod:`QELM.evaluation.synthetic_tasks` with ``sigma^2 = 1`` is
``z_hat = (J_S + lambda)^-1 phi / K``, ``lambda = 1 / K``,
``phi = sum_k c(m_k)``, ``J_S`` the ``Z`` block of the frame estimated on
calibration records; ``y_hat`` is its parity component. Its exact mean
``R^2`` for the direction ``a`` (only second moments enter, as in #418) is

    R^2_a = 2 (A J)_aa - [A (J / K + (1 - 1/K) J^2) A]_aa,   A = (J + lambda)^-1.

**Scrambled encoding.** Early measurements read nearby input bits directly
(the learned core of #413), and the pulled-back effect of a deep record is an
area-law state with small weight on global strings. Both make the parity a
poor proxy for the direction average. :func:`draw_scrambled_circuit` first
runs ``scramble`` half-layers of the same brickwork **without** measurements
(known to the decoder, as in the reference-qubit protocol of Gullans and Huse),
so that the input bits are spread over the whole system before the first
measurement and every ``Z`` direction becomes typical.

**Shannon information of one record.** The Bayes decoder does not need the
linear signal of one direction: it learns ``x`` itself and then its parity.
The information one record carries about the input is
``I_1 = N - E_m[H(q_m)]`` bits (``H`` the Shannon entropy in bits, ``E_m``
over Born records of the mixed input): the Rényi-1 counterpart of the
Rényi-2 learnability ``Y``. A record of a scrambled pure effect gives
``I_1 ≈ N - log2(2^N) + (1 - gamma)/ln 2 ≈ 0.61`` bits (Porter-Thomas weights,
``gamma`` Euler's constant), so ``K ∝ N`` records, not ``K ∝ 2^N``, identify the
input in the pure phase.

**Normalised learnability.** For a Haar-random pure record
``E[c_a^2] = 1/(2^N + 1)``, so ``Y_a = (2^N + 1) J_aa`` is 1 for pure records;
averaged over all ``4^N - 1`` Pauli strings it is the quantity of #407 whose
curves cross at ``p_c``. ``Y`` by Hamming weight of the ``Z`` string shows
which directions carry it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit, _evolve, draw_circuit


def draw_scrambled_circuit(
    n: int, p: float, depth: int, scramble: int, rng: np.random.Generator
) -> HaarCircuit:
    """Brickwork with ``scramble`` unmeasured half-layers, then ``depth`` monitored.

    Args:
        n: Number of qubits, even, at least 4.
        p: Measurement probability after each monitored half-layer.
        depth: Number of monitored half-layers.
        scramble: Number of initial half-layers without measurement (``0``:
            the circuit of :func:`QELM.evaluation.born_spectrum.draw_circuit`).
        rng: Random generator.

    Returns:
        A :class:`HaarCircuit` of ``scramble + depth`` half-layers whose mask
        is ``False`` on the first ``scramble``.

    Raises:
        ValueError: If ``scramble`` is negative.
    """
    if scramble < 0:
        raise ValueError(f"scramble must be >= 0, got {scramble}.")
    c = draw_circuit(n, p, scramble + depth, rng)
    mask = c.mask.copy()
    mask[:scramble] = False
    return HaarCircuit(n=n, gates=c.gates, mask=mask)


def walsh_hadamard(v: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform over the last axis.

    ``out[..., a] = sum_x (-1)^{popcount(a & x)} v[..., x]``.

    Args:
        v: Real array whose last axis has length ``2^N``.

    Returns:
        The transform, same shape, float64.

    Raises:
        ValueError: If the last axis is not a power of two.
    """
    dim = v.shape[-1]
    if dim < 1 or dim & (dim - 1):
        raise ValueError(f"last axis must be a power of two, got {dim}.")
    out = np.array(v, dtype=np.float64, copy=True)
    lead = out.shape[:-1]
    h = 1
    while h < dim:
        w = out.reshape(*lead, dim // (2 * h), 2, h)
        a = w[..., 0, :].copy()
        b = w[..., 1, :]
        w[..., 0, :] = a + b
        w[..., 1, :] = a - b
        h *= 2
    return out


def parities(n: int) -> np.ndarray:
    """``(-1)^{|x|}`` for ``x = 0 .. 2^N - 1``, float64."""
    x = np.arange(2**n)
    w = np.zeros(2**n, dtype=np.int64)
    for q in range(n):
        w += (x >> q) & 1
    return 1.0 - 2.0 * (w % 2)


def hamming_weights(n: int) -> np.ndarray:
    """Hamming weight of ``a = 0 .. 2^N - 1``."""
    a = np.arange(2**n)
    return np.array([bin(int(v)).count("1") for v in a])


def record_posteriors(
    circuit: HaarCircuit,
    records: int,
    rng: np.random.Generator,
    batch: int = 16,
    dtype: type = np.complex64,
) -> np.ndarray:
    """Posterior ``q_m(x) = <x|e_m|x>`` of Born records of the mixed input.

    Args:
        circuit: The circuit.
        records: Number of records.
        rng: Random generator of the outcomes.
        batch: Records evolved together.
        dtype: Complex type of the Kraus operators.

    Returns:
        ``(records, 2^N)``, non-negative rows summing to 1 (qubit 0 the most
        significant bit of ``x``).
    """
    out = np.empty((records, 2**circuit.n))
    for start in range(0, records, batch):
        b = min(batch, records - start)
        k = _evolve(circuit, b, rng, dtype)  # (b, out, in), Tr k^dagger k = 1
        q = (np.abs(k) ** 2).sum(axis=1).astype(np.float64)
        out[start : start + b] = q / q.sum(axis=1, keepdims=True)
    return out


def shannon_information(q: np.ndarray) -> float:
    """``I_1 = N - mean_m H(q_m)`` in bits, ``H`` the Shannon entropy.

    Args:
        q: ``(S, 2^N)`` posteriors of Born records of the mixed input.

    Returns:
        The mutual information between the uniform input and one record.
    """
    n = np.log2(q.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(q > 0, q * np.log2(q), 0.0).sum(axis=1)
    return float(n - h.mean())


def y_by_weight(c: np.ndarray, n: int) -> np.ndarray:
    """Normalised learnability ``Y = (2^N + 1) J_aa`` averaged by weight.

    Args:
        c: ``(S, 2^N)`` ``Z`` coordinates of Born records (column 0 the
            identity).
        n: Number of qubits.

    Returns:
        ``(N,)``: entry ``w - 1`` is the mean of ``Y_a`` over the ``Z``
        strings of weight ``w``; the last entry is the parity.
    """
    j = (c**2).mean(axis=0)
    w = hamming_weights(n)
    return np.array([(2**n + 1) * j[w == k].mean() for k in range(1, n + 1)])


def resample(
    q: np.ndarray, inputs: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Indices of ``k`` pool records of each input, drawn without replacement.

    Args:
        q: ``(R, 2^N)`` posteriors of the pool (Born records of the mixed
            input).
        inputs: ``(B,)`` basis inputs ``x``.
        k: Records per input, ``k <= R``.
        rng: Random generator.

    Returns:
        ``(B, k)`` indices into the pool, weights ``q_m(x)`` (Gumbel top-k).

    Raises:
        ValueError: If ``k`` exceeds the pool, or if fewer than ``k`` pool
            records have a non-zero likelihood for one of the inputs.
    """
    r = q.shape[0]
    if not 1 <= k <= r:
        raise ValueError(f"k must be in [1, {r}], got {k}.")
    support = (q[:, inputs] > 0).sum(axis=0)
    if support.min() < k:
        raise ValueError(
            f"an input has only {support.min()} pool records of non-zero "
            f"likelihood, fewer than k = {k}."
        )
    with np.errstate(divide="ignore"):
        keys = np.log(q[:, inputs].T) + rng.gumbel(size=(len(inputs), r))
    return np.argpartition(-keys, k - 1, axis=1)[:, :k]


def bayes_parity(
    q: np.ndarray,
    inputs: np.ndarray,
    picks: np.ndarray,
    chunk: int = 64,
) -> np.ndarray:
    """Posterior mean of the parity from the records ``picks`` of each input.

    Args:
        q: ``(R, 2^N)`` pool posteriors.
        inputs: ``(B,)`` basis inputs (only their number is used).
        picks: ``(B, K)`` pool indices of the records of each input.
        chunk: Inputs processed together.

    Returns:
        ``(B,)`` posterior means ``E[y | records]`` in ``[-1, 1]``.
    """
    n = int(np.log2(q.shape[1]))
    par = parities(n)
    logq = np.log(np.maximum(q, 1e-300))
    out = np.empty(len(inputs))
    for s in range(0, len(inputs), chunk):
        ll = logq[picks[s : s + chunk]].sum(axis=1)  # (b, 2^N)
        ll -= ll.max(axis=1, keepdims=True)
        w = np.exp(ll)
        out[s : s + chunk] = (w @ par) / w.sum(axis=1)
    return out


def linear_weights(j: np.ndarray, k: int) -> np.ndarray:
    """Parity row of ``(J + 1/K)^-1`` (``Z`` block, identity excluded).

    Args:
        j: ``(2^N - 1, 2^N - 1)`` ``Z`` block of the frame, strings
            ``a = 1 .. 2^N - 1``.
        k: Number of records.

    Returns:
        ``(2^N - 1,)``: ``y_hat = weights . phi / K``.
    """
    e = np.zeros(j.shape[0])
    e[-1] = 1.0
    return np.linalg.solve(j + np.eye(j.shape[0]) / k, e)


def linear_r2_exact(j: np.ndarray, k: int, index: int = -1) -> float:
    """Exact mean ``R^2`` of the linear decoder for one ``Z`` direction.

    ``R^2_a = 2 (A J)_aa - [A (J / K + (1 - 1/K) J^2) A]_aa``,
    ``A = (J + 1/K)^-1``, for a prior with zero mean and covariance ``I``
    (uniform basis states), with the decoder built on the same ``J``.

    Args:
        j: ``Z`` block of the frame (identity excluded).
        k: Number of records.
        index: Direction ``a`` (row of ``j``); default the parity.

    Returns:
        ``R^2`` of that direction.
    """
    mu, v = np.linalg.eigh(j)
    mu = np.clip(mu, 0.0, None)
    lam = 1.0 / k
    va = v[index]
    gain = 2.0 * mu / (mu + lam) - (mu / k + (1.0 - 1.0 / k) * mu**2) / (mu + lam) ** 2
    return float((va**2 * gain).sum())


def score(y: np.ndarray, y_hat: np.ndarray) -> tuple[float, float]:
    """Accuracy of ``sign(y_hat)`` (ties count 1/2) and ``R^2 = 1 - MSE``.

    ``y = ±1`` has unit variance, so ``R^2 = 1 - mean((y - y_hat)^2)``.
    """
    s = np.sign(y_hat)
    acc = float(np.mean(np.where(s == 0, 0.5, (s == y).astype(float))))
    return acc, float(1.0 - np.mean((y - y_hat) ** 2))


def evaluate_circuit(
    circuit: HaarCircuit,
    records: int,
    ks: Sequence[int],
    inputs: int,
    rng: np.random.Generator,
    calibration_fraction: float = 0.25,
    batch: int = 16,
) -> dict:
    """All parity scores of one circuit from one pool of Born records.

    Args:
        circuit: The circuit.
        records: Pool size ``R``.
        ks: Numbers of records per input (each at most a small fraction of
            the pool).
        inputs: Test inputs per ``K``.
        rng: Random generator.
        calibration_fraction: Share of the pool used to estimate ``J_S`` for
            the linear decoder; its test records come from the rest. The
            Bayes decoder uses the whole pool.
        batch: Records evolved together.

    Returns:
        Dict with ``y_by_weight`` (``Y`` per weight, the last is the parity),
        ``y_z`` (``Y`` averaged over all ``2^N - 1`` ``Z`` strings),
        ``info_bits`` (:func:`shannon_information`) and, per
        ``K``, the Bayes and linear accuracy and ``R^2`` and the exact linear
        ``R^2``.
    """
    n = circuit.n
    q = record_posteriors(circuit, records, rng, batch=batch)
    c = walsh_hadamard(q)
    yw = y_by_weight(c, n)
    j_full = (c[:, 1:].T @ c[:, 1:]) / records
    y_z = float((2**n + 1) * np.trace(j_full) / (2**n - 1))
    s_cal = max(1, int(round(calibration_fraction * records)))
    j_cal = (c[:s_cal, 1:].T @ c[:s_cal, 1:]) / s_cal
    q_test, c_test = q[s_cal:], c[s_cal:, 1:]
    par = parities(n)
    out: dict = {
        "y_by_weight": yw.tolist(),
        "y_parity": float(yw[-1]),
        "y_z": y_z,
        "j_parity": float(yw[-1] / (2**n + 1)),
        "info_bits": shannon_information(q),
        "k": {},
    }
    for k in ks:
        x = rng.integers(0, 2**n, size=inputs)
        y = par[x]
        picks = resample(q, x, k, rng)
        acc_b, r2_b = score(y, bayes_parity(q, x, picks))
        picks_t = resample(q_test, x, k, rng)
        w = linear_weights(j_cal, k)
        y_lin = c_test[picks_t].sum(axis=1) @ w / k
        acc_l, r2_l = score(y, y_lin)
        out["k"][str(k)] = {
            "bayes_acc": acc_b,
            "bayes_r2": r2_b,
            "linear_acc": acc_l,
            "linear_r2": r2_l,
            "linear_r2_exact": linear_r2_exact(j_full, k),
        }
    return out
