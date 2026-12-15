"""Black-box one-shot training of the QELM decoder (issue #442).

The one-shot score ``R^2(K=1)`` of #407 and #418, and the depth gain of #438,
are computed from the exact effects ``E_m`` of the circuit. This module
trains the decoder instead, as an experiment would: ``S`` input states, **one
shot each**, and only the pairs ``(rho_i, m_i)`` (input, record) are used.
The simulator evolves state vectors and samples records with the Born rule;
``E_m``, ``W(m)`` and ``J`` never enter the training or the score.

Training: state-prior online training (Romancino et al., "How to train
quantum models with a single shot per state", arXiv:2611.35093). With one
shot per state, the estimate of the effect of outcome ``m`` is
``mu_m = sum_{i: m_i = m} F^-1(rho_i)``, ``F^-1(A) = [d (d+1) A - d Tr(A) I]
/ S`` the inverse frame of Haar pure states (``d = 2^N``). The one-shot
predictor of a traceless target ``O`` is the posterior mean
``E[<O> | m] = Tr(O e_m) / (d + 1)``, ``e_m = E_m / Tr E_m``, and with
``Tr E_m ~ d n_m / S`` the estimate becomes
``Tr(O mu_m) / ((d + 1) d n_m / S) = (1 / n_m) sum_{i: m_i = m} Tr(O rho_i)``:
the mean of the training labels over the states that gave the record ``m``.
It is also the least-squares fit of a linear readout on the one-hot vector of
the record (the ``K = 1`` frequency vector). We add the ridge shrinkage of
the ``K = 1`` features, ``A_lambda(m) = sum_{i: m_i = m} X_i / (n_m + lambda)``
with ``X = rho - I / d``, ``lambda`` chosen on validation states.

Score: pooled over the ``4^N - 1`` Pauli targets (flat prior), which is the
mean ``R^2`` of the isotropic targets of #407,

    R^2 = 1 - E_test || A(m) - X ||_HS^2 / E || X ||_HS^2,   E || X ||^2 = 1 - 1/d.

Exact reference (same circuit): for 2-design inputs ``E[rho | m] = (I + e_m)
/ (d + 1)``, so the Bayes (``S -> infinity``) value is

    R^2_exact(K=1) = E_m[W(m)] / ((d + 1)^2 (d - 1)),   W(m) = d Tr e_m^2 - 1,

the ``K = 1`` value of ``K Tr J / ((2^N + 1)(4^N - 1))`` up to the ridge
factor ``1 / (1 + K sigma^2 mu)``; in #407 units ``E[2^-Delta] = (1 + E[W])
/ d``. It is computed by :func:`exact_reference` from the Kraus operator
along Born records, for the analysis only.

A one-hot readout only learns records it has seen about ``d`` times, so the
number of states needed grows like ``d 2^{H(m)}``, ``H(m)`` the entropy of the
record: :func:`pair_estimate` and :func:`singleton_fraction` give the
black-box diagnostics of this coverage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.haar_mipt import apply_pair
from QELM.models.circuits.clifford import clifford_group_2q, random_clifford_gate
from QELM.models.circuits.haar import haar_gate
from QELM.models.circuits.stabilizer import periodic_bonds

GATES = ("haar", "clifford")
INPUTS = ("haar", "stabilizer")


@dataclass(frozen=True)
class Circuit:
    """One monitored periodic brickwork: gates and measured sites, fixed.

    Attributes:
        n: Number of qubits (even, at least 4).
        gates: For each half-layer, the ``(a, b, U)`` of its bonds
            (:func:`periodic_bonds`), ``U`` a ``4 x 4`` unitary.
        measured: For each half-layer, the sites measured in ``Z`` after its
            gates.
    """

    n: int
    gates: tuple[tuple[tuple[int, int, np.ndarray], ...], ...]
    measured: tuple[tuple[int, ...], ...]

    @property
    def depth(self) -> int:
        """Number of half-layers ``T``."""
        return len(self.gates)

    def n_measured(self, t: int) -> int:
        """Number of measurements in the first ``t`` half-layers."""
        return sum(len(m) for m in self.measured[:t])


def draw_circuit(
    n: int, p: float, depth: int, rng: np.random.Generator, gate: str = "haar"
) -> Circuit:
    """Draw the gates and the measured sites of one circuit.

    Args:
        n: Number of qubits, even, at least 4.
        p: Measurement probability of each site after each half-layer.
        depth: Number of half-layers ``T``.
        rng: Random generator.
        gate: ``"haar"`` (Haar two-qubit gates) or ``"clifford"`` (uniform
            two-qubit Cliffords).

    Returns:
        The :class:`Circuit`.

    Raises:
        ValueError: On an odd or too small ``n``, a negative depth, ``p``
            outside ``[0, 1]`` or an unknown gate set.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}.")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}.")
    if gate not in GATES:
        raise ValueError(f"unknown gate set {gate!r}")
    draw = haar_gate if gate == "haar" else random_clifford_gate
    gates = []
    measured = []
    for t in range(depth):
        gates.append(
            tuple((a, b, np.asarray(draw(rng))) for a, b in periodic_bonds(n, t))
        )
        measured.append(tuple(np.flatnonzero(rng.random(n) < p).tolist()))
    return Circuit(n=n, gates=tuple(gates), measured=tuple(measured))


def sample_inputs(
    n: int, size: int, rng: np.random.Generator, ensemble: str = "haar"
) -> np.ndarray:
    """Draw pure input states of a 2-design.

    Args:
        n: Number of qubits.
        size: Number of states.
        rng: Random generator.
        ensemble: ``"haar"`` (Haar-random pure states) or ``"stabilizer"``
            (random stabilizer states, see below).

    Returns:
        ``(size, 2^n)`` complex128 unit vectors, qubit 0 the most significant
        bit.
    """
    if ensemble not in INPUTS:
        raise ValueError(f"unknown input ensemble {ensemble!r}")
    d = 2**n
    if ensemble == "haar":
        psi = rng.standard_normal((size, d)) + 1j * rng.standard_normal((size, d))
        return np.asarray(psi / np.linalg.norm(psi, axis=1, keepdims=True))
    # Uniform two-qubit Cliffords, independent for each state, on a periodic
    # brickwork of depth 4n applied to |0...0>: a random walk on the Clifford
    # group that converges to the uniform stabilizer states (a 3-design).
    group = np.stack(clifford_group_2q())
    out = np.zeros((size, d), dtype=complex)
    out[:, 0] = 1.0
    for t in range(4 * n):
        for a, b in periodic_bonds(n, t):
            u = group[rng.integers(0, group.shape[0], size=size)]
            out = _apply_pair_batched(out, n, a, b, u)
    return out


def _apply_pair_batched(
    psi: np.ndarray, n: int, a: int, b: int, gates: np.ndarray
) -> np.ndarray:
    """Apply a different ``4 x 4`` gate ``gates[s]`` to each state ``psi[s]``."""
    size = psi.shape[0]
    t = np.moveaxis(psi.reshape(size, *([2] * n)), (1 + a, 1 + b), (-2, -1))
    shape = t.shape
    t = np.einsum("sri,sji->srj", t.reshape(size, -1, 4), gates).reshape(shape)
    t = np.moveaxis(t, (-2, -1), (1 + a, 1 + b))
    return np.ascontiguousarray(t).reshape(size, -1)


def run_shots(
    circuit: Circuit,
    psi: np.ndarray,
    rng: np.random.Generator,
    checkpoints: Sequence[int],
) -> dict[int, np.ndarray]:
    """Run the circuit once on each input state and return the records.

    This is the experiment: each state gives one record, drawn with the Born
    rule. Only state vectors are evolved.

    Args:
        circuit: The circuit.
        psi: ``(S, 2^n)`` input states; not modified.
        rng: Random generator of the outcomes.
        checkpoints: Numbers of half-layers ``t`` at which the record (the
            outcomes of the first ``t`` half-layers) is returned; the circuit
            is run up to the largest.

    Returns:
        ``{t: bits}``, ``bits`` a ``(S, n_measured(t))`` uint8 array of
        outcomes in time order.
    """
    n = circuit.n
    cps = sorted(set(int(c) for c in checkpoints))
    if not cps or cps[0] < 0 or cps[-1] > circuit.depth:
        raise ValueError(f"checkpoints must be in [0, {circuit.depth}], got {cps}.")
    state = np.array(psi, dtype=complex, copy=True)
    size = state.shape[0]
    bits: list[np.ndarray] = []
    out: dict[int, np.ndarray] = {}
    if cps[0] == 0:
        out[0] = np.zeros((size, 0), dtype=np.uint8)
    for t in range(cps[-1]):
        for a, b, u in circuit.gates[t]:
            state = apply_pair(state, n, a, b, u)
        for site in circuit.measured[t]:
            v = state.reshape(size, 2**site, 2, -1)
            p0 = np.sum(np.abs(v[:, :, 0, :]) ** 2, axis=(1, 2))
            o = (rng.random(size) >= p0).astype(np.uint8)
            v[o == 0, :, 1, :] = 0.0
            v[o == 1, :, 0, :] = 0.0
            norm = np.where(o == 0, p0, 1.0 - p0)
            state /= np.sqrt(np.maximum(norm, 1e-300))[:, None]
            bits.append(o)
        if t + 1 in cps:
            out[t + 1] = (
                np.stack(bits, axis=1) if bits else np.zeros((size, 0), dtype=np.uint8)
            )
    return out


def record_ids(*records: np.ndarray) -> list[np.ndarray]:
    """Integer labels of records, common to several sets of the same circuit.

    Args:
        records: ``(S_k, n_bits)`` arrays of the same ``n_bits``.

    Returns:
        One ``(S_k,)`` int64 array per input: equal labels for equal records.
    """
    allbits = np.concatenate(records, axis=0)
    if allbits.shape[1] == 0:
        inv = np.zeros(allbits.shape[0], dtype=np.int64)
    else:
        packed = np.ascontiguousarray(np.packbits(allbits, axis=1))
        keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        _, inv = np.unique(keys, return_inverse=True)
    sizes = np.cumsum([r.shape[0] for r in records])[:-1]
    return [np.asarray(x, dtype=np.int64) for x in np.split(inv.ravel(), sizes)]


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def pooled_r2(norm2: np.ndarray, overlap: np.ndarray, dim: int) -> float:
    """Pooled ``R^2`` of predictions ``A_t`` of ``X_t = |psi_t><psi_t| - I/d``.

    Args:
        norm2: ``||A_t||_HS^2`` per test state.
        overlap: ``<A_t, X_t>_HS`` per test state.
        dim: ``d``.

    Returns:
        ``1 - mean ||A_t - X_t||^2 / (1 - 1/d)``.
    """
    base = 1.0 - 1.0 / dim
    loss = np.asarray(norm2) - 2.0 * np.asarray(overlap) + base
    return float(1.0 - np.mean(loss) / base)


def pooled_r2_samples(norm2: np.ndarray, overlap: np.ndarray, dim: int) -> np.ndarray:
    """Per-test-state contributions whose mean is :func:`pooled_r2`."""
    base = 1.0 - 1.0 / dim
    return np.asarray(
        1.0 - (np.asarray(norm2) - 2.0 * np.asarray(overlap) + base) / base
    )


# ---------------------------------------------------------------------------
# One-hot readout (state-prior online training)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Groups:
    """Training states grouped by record (sufficient statistics of the readout).

    Attributes:
        dim: ``d = 2^N``.
        size: Number of training states ``S``.
        count: ``n_m`` of each record seen.
        purity: ``Tr G_m^2`` of each record seen,
            ``G_m = sum_{i: m_i = m} |psi_i><psi_i|``.
        own_count: ``n_{m_i}`` of the record of each training state.
        own_purity: ``Tr G_{m_i}^2`` of the record of each training state.
        own_quad: ``<psi_i| G_{m_i} |psi_i>`` of each training state.
    """

    dim: int
    size: int
    count: np.ndarray
    purity: np.ndarray
    own_count: np.ndarray
    own_purity: np.ndarray
    own_quad: np.ndarray


def group_states(psi: np.ndarray, ids: np.ndarray, chunk: int = 2048) -> Groups:
    """Accumulate ``G_m`` of the training states by record.

    The states are sorted by record and processed in batches of whole
    groups (at most ``chunk`` states, or one larger group in sub-blocks), so
    each ``G_m`` is complete when ``<psi_i| G_m |psi_i>`` is read.

    Args:
        psi: ``(S, d)`` training input states.
        ids: ``(S,)`` record labels (:func:`record_ids`).
        chunk: Largest number of states per batch.

    Returns:
        The :class:`Groups`.
    """
    size, d = psi.shape
    order = np.argsort(ids, kind="stable")
    _, count = np.unique(ids[order], return_counts=True)
    ends = np.cumsum(count)
    starts = ends - count
    # A record seen once: G = |psi><psi|, Tr G^2 = <psi|G|psi> = 1.
    purity = np.ones(count.size)
    own_quad = np.ones(size)
    multi = np.flatnonzero(count > 1)
    j = 0
    while j < multi.size:
        g = int(multi[j])
        if count[g] > chunk:  # one big group, two passes in sub-blocks
            idx = order[starts[g] : ends[g]]
            mat = np.zeros((d, d), dtype=complex)
            for b0 in range(0, idx.size, chunk):
                v = psi[idx[b0 : b0 + chunk]]
                mat += v.T @ v.conj()
            purity[g] = float(np.vdot(mat, mat).real)
            for b0 in range(0, idx.size, chunk):
                v = psi[idx[b0 : b0 + chunk]]
                own_quad[idx[b0 : b0 + chunk]] = np.einsum(
                    "ia,ab,ib->i", v.conj(), mat, v
                ).real
            j += 1
            continue
        # Next groups of at least two states, at most ``chunk`` states in all.
        cum = np.cumsum(count[multi[j:]])
        h = j + max(int(np.searchsorted(cum, chunk, side="right")), 1)
        grp = multi[j:h]
        h_count = count[grp]
        idx = np.concatenate([order[starts[q] : ends[q]] for q in grp])
        v = psi[idx]
        outer = v[:, :, None] * v[:, None, :].conj()
        local = np.concatenate([[0], np.cumsum(h_count)[:-1]])
        part = np.add.reduceat(outer, local, axis=0)
        purity[grp] = np.einsum("gab,gab->g", part, part.conj()).real
        member = np.repeat(np.arange(grp.size), h_count)
        # <psi_i| G |psi_i> with G = sum_j psi_j psi_j^dagger (outer = psi psi^*).
        own_quad[idx] = np.einsum("ia,iab,ib->i", v, part[member].conj(), v.conj()).real
        j = h
    group_of = np.empty(size, dtype=np.int64)
    group_of[order] = np.repeat(np.arange(count.size), count)
    return Groups(
        dim=d,
        size=size,
        count=count,
        purity=purity,
        own_count=count[group_of],
        own_purity=purity[group_of],
        own_quad=own_quad,
    )


def onehot_loo(groups: Groups, lambdas: Sequence[float]) -> np.ndarray:
    """Leave-one-out pooled ``R^2`` of the one-hot readout, for each ``lambda``.

    Each training state is predicted by the readout fitted on the others:
    ``A_{-i}(m_i) = sum_{j != i, m_j = m_i} X_j / (n_{m_i} - 1 + lambda)``,
    ``0`` if its record was seen only once. ``lambda = 0`` is state-prior OT.

    Returns:
        ``(len(lambdas),)`` leave-one-out ``R^2``.
    """
    d = groups.dim
    n = groups.own_count.astype(float)
    # sum_{j != i} <X_j, X_i> and || sum_{j != i} X_j ||^2.
    over = groups.own_quad - 1.0 - (n - 1.0) / d
    norm = (
        (groups.own_purity - n**2 / d) - 2.0 * (groups.own_quad - n / d) + (1 - 1 / d)
    )
    out = []
    for lam in lambdas:
        den = np.where(n > 1, n - 1.0 + lam, 1.0)
        a2 = np.where(n > 1, norm / den**2, 0.0)
        ax = np.where(n > 1, over / den, 0.0)
        out.append(pooled_r2(a2, ax, d))
    return np.array(out)


def pair_estimate(groups: Groups) -> float:
    """Pair (U-statistic) estimate of the ``S -> infinity`` one-hot ``R^2``.

    ``sum_{i != j in m} <X_i, X_j>`` is unbiased for
    ``n_m (n_m - 1) ||E[X | m]||^2``; weighting each record by ``n_m / S``
    gives ``sum_m p(m) ||E[X | m]||^2 / (1 - 1/d)``, the exact ``R^2(K=1)``,
    minus the share of the records seen only once (they are left out).

    Returns:
        The estimate (biased low by the records with ``n_m = 1``).
    """
    d, n = groups.dim, groups.count.astype(float)
    m = n >= 2
    pairs = groups.purity[m] - n[m] ** 2 / d - n[m] * (1.0 - 1.0 / d)
    val = np.sum(pairs / (n[m] - 1.0)) / groups.size
    return float(val / (1.0 - 1.0 / d))


def singleton_fraction(groups: Groups) -> float:
    """Share of the training states whose record was seen once.

    Good-Turing estimate of the Born mass of the records not seen yet: the
    black-box measure of how far the one-hot readout is from converging.
    """
    return float(np.sum(groups.count == 1) / groups.size)


# ---------------------------------------------------------------------------
# Bounded-parity readout
# ---------------------------------------------------------------------------


def parity_features(bits: np.ndarray, k: int) -> np.ndarray:
    """Parities ``(-1)^{sum_{j in s} m_j}`` of all sets ``|s| <= k`` of bits.

    Args:
        bits: ``(S, n_bits)`` records (0/1).
        k: Largest order (0: the constant only).

    Returns:
        ``(S, F)`` float array, ``F = sum_{j <= k} C(n_bits, j)``, the
        constant first, then order 1, 2, ...
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}.")
    s = 1.0 - 2.0 * np.asarray(bits, dtype=float)
    cols = [np.ones((s.shape[0], 1))]
    import itertools

    for order in range(1, min(k, s.shape[1]) + 1):
        combos = np.array(list(itertools.combinations(range(s.shape[1]), order)))
        cols.append(np.prod(s[:, combos], axis=2))
    return np.concatenate(cols, axis=1)


def state_vectors(psi: np.ndarray) -> np.ndarray:
    """Real vectors of ``X = |psi><psi| - I / d`` with ``<u, v> = Tr(X Y)``.

    Returns:
        ``(S, 2 d^2)``: real parts then imaginary parts of the entries.
    """
    size, d = psi.shape
    x = psi[:, :, None] * psi[:, None, :].conj()
    x[:, np.arange(d), np.arange(d)] -= 1.0 / d
    return np.concatenate([x.real.reshape(size, -1), x.imag.reshape(size, -1)], axis=1)


def parity_loo(
    psi: np.ndarray,
    features: np.ndarray,
    lambdas: Sequence[float],
    chunk: int = 4096,
) -> np.ndarray:
    """Leave-one-out pooled ``R^2`` of the bounded-parity ridge.

    One ridge for all Pauli targets at once: ``A(m) = sum_s phi_s(m) B_s``,
    ``B = (Phi^T Phi + lambda I)^-1 Phi^T X``. The leave-one-out residual of
    a ridge is ``r_i / (1 - h_i)``, ``h_i = phi_i^T (Phi^T Phi + lambda)^-1
    phi_i``, the same for every target.

    Args:
        psi: ``(S, d)`` training input states.
        features: ``(S, F)`` features of their records.
        lambdas: Ridge parameters (in units of states, like ``n_m``).
        chunk: States per block.

    Returns:
        ``(len(lambdas),)`` leave-one-out ``R^2``.
    """
    size, d = psi.shape
    f = features.shape[1]
    cross = np.zeros((f, 2 * d * d))
    for g0 in range(0, size, chunk):
        sl = slice(g0, min(g0 + chunk, size))
        cross += features[sl].T @ state_vectors(psi[sl])
    evals, evecs = np.linalg.eigh(features.T @ features)
    rot = evecs.T @ cross  # (F, 2 d^2): Phi^T X in the eigenbasis
    q = rot @ rot.T
    base = 1.0 - 1.0 / d
    weights = [1.0 / np.maximum(evals + lam, 1e-12) for lam in lambdas]
    total = np.zeros(len(lambdas))
    interpolating = np.zeros(len(lambdas), dtype=bool)
    for g0 in range(0, size, chunk):
        sl = slice(g0, min(g0 + chunk, size))
        phi = features[sl] @ evecs
        rx = state_vectors(psi[sl]) @ rot.T
        for j, w in enumerate(weights):
            pw = phi * w
            h = np.sum(pw * phi, axis=1)
            if np.any(h > 1.0 - 1e-10):  # interpolating fit: no left-out prediction
                interpolating[j] = True
                continue
            a2 = np.sum((pw @ q) * pw, axis=1)
            ax = np.sum(pw * rx, axis=1)
            total[j] += float(np.sum((a2 - 2.0 * ax + base) / (1.0 - h) ** 2))
    out = [
        -np.inf if bad else 1.0 - tot / size / base
        for bad, tot in zip(interpolating, total, strict=True)
    ]
    return np.array(out)


# ---------------------------------------------------------------------------
# Exact reference (analysis only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """Exact one-shot quantities of a circuit, at each checkpoint.

    Attributes:
        checkpoints: Numbers of half-layers.
        weight: ``E_m[W(m)]`` over Born records of ``I / d`` (Monte Carlo).
        weight_se: Its standard error.
        r2: ``E[W] / ((d + 1)^2 (d - 1))``, the exact one-hot ``R^2(K=1)``.
        entropy: Shannon entropy ``-E log2 Pr(m)`` of the record, bits.
        collision: ``-log2 E Pr(m)`` (Renyi-2 entropy), bits.
    """

    checkpoints: np.ndarray
    weight: np.ndarray
    weight_se: np.ndarray
    r2: np.ndarray
    entropy: np.ndarray
    collision: np.ndarray


def exact_reference(
    circuit: Circuit,
    checkpoints: Sequence[int],
    n_records: int,
    rng: np.random.Generator,
) -> Reference:
    """``E_m[W(m)]`` of the circuit from its Kraus operator along Born records.

    Uses the effects of the circuit: for comparison only, never in training.
    """
    n = circuit.n
    d = 2**n
    cps = sorted(set(int(c) for c in checkpoints))
    w = np.zeros((n_records, len(cps)))
    logp = np.zeros((n_records, len(cps)))
    for r in range(n_records):
        # Columns of K / sqrt(d) as a batch of d unnormalised vectors.
        k = np.eye(d, dtype=complex) / np.sqrt(d)
        lp = 0.0
        ci = 0
        for t in range(cps[-1]):
            for a, b, u in circuit.gates[t]:
                k = apply_pair(k, n, a, b, u)
            for site in circuit.measured[t]:
                v = k.reshape(d, 2**site, 2, -1)
                total = float(np.sum(np.abs(k) ** 2))
                p0 = float(np.sum(np.abs(v[:, :, 0, :]) ** 2)) / total
                o = 0 if rng.random() < p0 else 1
                v[:, :, 1 - o, :] = 0.0
                q = p0 if o == 0 else 1.0 - p0
                k /= np.sqrt(np.sum(np.abs(k) ** 2))
                lp += np.log2(max(q, 1e-300))
            while ci < len(cps) and cps[ci] == t + 1:
                gmat = k.conj() @ k.T  # E / Tr E up to transpose: same purity
                purity = (
                    float(np.vdot(gmat, gmat).real) / float(np.trace(gmat).real) ** 2
                )
                w[r, ci] = d * purity - 1.0
                logp[r, ci] = lp
                ci += 1
        if cps[0] == 0:
            w[r, 0] = 0.0
    mean_w = w.mean(axis=0)
    return Reference(
        checkpoints=np.array(cps),
        weight=mean_w,
        weight_se=w.std(axis=0, ddof=1) / np.sqrt(n_records)
        if n_records > 1
        else 0 * mean_w,
        r2=mean_w / ((d + 1) ** 2 * (d - 1)),
        entropy=-logp.mean(axis=0),
        collision=-np.log2(np.mean(2.0**logp, axis=0)),
    )


def r2_to_purity(r2: np.ndarray | float, n: int) -> np.ndarray:
    """Convert a pooled one-shot ``R^2`` to ``E[2^-Delta] = (1 + E[W]) / d`` units."""
    d = 2**n
    return np.asarray(1.0 + np.asarray(r2) * (d + 1) ** 2 * (d - 1)) / d
