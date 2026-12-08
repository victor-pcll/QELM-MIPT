"""Classification with a QELM read out from ``K`` shots of a monitored Haar circuit.

Circuit: the periodic Haar brickwork of :mod:`QELM.evaluation.born_spectrum`
(gates **and** measured sites drawn once per circuit, a ``Z`` measurement of
each site with probability ``p`` after every half-layer, no final readout).
An input ``x`` is encoded in the initial state ``|psi(x)>``; each *shot* is one
trajectory of the circuit from ``|psi(x)>``, its outcomes drawn with the Born
rule. The *record* of a shot is the vector of its outcomes, one bit per
measured space-time site (the same sites for every shot of a circuit).

**Readout.** As in an experiment, the readout sees only the records. With the
spins ``s = 1 - 2 m`` of a record, the features of an input are the averages
over its ``K`` shots of

- the spins ``s_i`` (``order = 1``), and
- the products ``s_i s_j``, ``i < j`` (``order = 2``, appended to the spins),

so a feature is the empirical value of a parity of at most ``order`` bits.
A ridge on the standardised features is fitted to the labels ``+-1``; its
regularisation is chosen by cross-validation on the training set, and the
sign of the prediction gives the class.

**Encodings** of an input in ``|psi>``:

- :func:`angle_states`: one angle per qubit, ``R_y(theta_i)|0>`` (a product
  state; the information is in low-weight Pauli strings);
- :func:`amplitude_states`: ``2^N`` non-negative values as amplitudes
  (normalised), e.g. an image of ``2^N`` pixels;
- :func:`basis_states`: a bit string ``b`` as ``|b>``.

Qubit 0 is the most significant bit of an amplitude index throughout, as in
:mod:`QELM.evaluation.born_spectrum`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.models.circuits.stabilizer import periodic_bonds


def measured_sites(circuit: HaarCircuit) -> np.ndarray:
    """Return the ``(t, site)`` pairs of the measured sites, in record order."""
    return np.argwhere(circuit.mask)


def sample_records(
    circuit: HaarCircuit,
    states: np.ndarray,
    shots: int,
    rng: np.random.Generator,
    batch: int = 4096,
    dtype: type = np.complex64,
) -> np.ndarray:
    """Draw ``shots`` records of ``circuit`` for each input state.

    Args:
        circuit: The circuit (fixed gates and measured sites).
        states: Input states, shape ``(M, 2^N)`` (normalised inside).
        shots: Number ``K`` of shots per input.
        rng: Random generator of the outcomes.
        batch: Trajectories evolved together.
        dtype: Complex type of the evolution.

    Returns:
        ``bits``, ``uint8`` of shape ``(M, K, B)``, ``B`` the number of measured
        sites (:func:`measured_sites` order): the outcomes ``0`` or ``1``.

    Raises:
        ValueError: If the states do not have ``2^N`` amplitudes or
            ``shots < 1``.
    """
    n = circuit.n
    dim = 2**n
    states = np.asarray(states)
    if states.ndim != 2 or states.shape[1] != dim:
        raise ValueError(f"states must have shape (M, {dim}), got {states.shape}.")
    if shots < 1:
        raise ValueError(f"shots must be positive, got {shots}.")
    norms = np.linalg.norm(states, axis=1)
    if np.any(norms == 0):
        raise ValueError("an input state is zero.")
    states = states / norms[:, None]
    n_bits = int(circuit.mask.sum())
    m = len(states)
    total = m * shots
    out = np.empty((total, n_bits), dtype=np.uint8)
    for start in range(0, total, batch):
        stop = min(total, start + batch)
        idx = np.arange(start, stop) // shots
        out[start:stop] = _trajectories(circuit, states[idx].T, rng, dtype)
    return out.reshape(m, shots, n_bits)


def _trajectories(
    circuit: HaarCircuit, psi: np.ndarray, rng: np.random.Generator, dtype: type
) -> np.ndarray:
    """Evolve the columns of ``psi`` (``(2^N, b)``); return their records ``(b, B)``."""
    n = circuit.n
    dim = 2**n
    b = psi.shape[1]
    v: np.ndarray = np.ascontiguousarray(psi, dtype=dtype)
    bits = np.empty((b, int(circuit.mask.sum())), dtype=np.uint8)
    col = 0
    for t in range(circuit.depth):
        for (a, c), gate in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
            g: np.ndarray = gate.astype(dtype)
            if c == a + 1:
                v = np.matmul(g, v.reshape(2**a, 4, -1)).reshape(dim, b)
            else:  # the bond (n - 1, 0): gate basis |q_{n-1} q_0>
                w = v.reshape(2, 2 ** (n - 2), 2, b).transpose(0, 2, 1, 3)
                g_ba = g.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                w = np.matmul(g_ba, w.reshape(4, -1)).reshape(2, 2, 2 ** (n - 2), b)
                v = np.ascontiguousarray(w.transpose(0, 2, 1, 3)).reshape(dim, b)
        for site in np.flatnonzero(circuit.mask[t]).tolist():
            u = v.reshape(2**site, 2, -1, b)
            p0 = np.einsum("xyb,xyb->b", u[:, 0].conj(), u[:, 0]).real
            p1 = np.einsum("xyb,xyb->b", u[:, 1].conj(), u[:, 1]).real
            p0 = p0.astype(np.float64)
            p1 = p1.astype(np.float64)
            one = rng.random(b) * (p0 + p1) >= p0
            one = np.where(p1 > 0, one, False)
            one = np.where(p0 > 0, one, True)
            s0 = np.where(one, 0.0, 1.0 / np.sqrt(np.maximum(p0, 1e-300)))
            s1 = np.where(one, 1.0 / np.sqrt(np.maximum(p1, 1e-300)), 0.0)
            u[:, 0] *= s0.astype(u.real.dtype)
            u[:, 1] *= s1.astype(u.real.dtype)
            bits[:, col] = one
            col += 1
    return bits


def angle_states(theta: np.ndarray) -> np.ndarray:
    """Product states ``prod_i R_y(theta_i)|0>``, shape ``(M, 2^N)``.

    Args:
        theta: Angles, shape ``(M, N)``; qubit ``i`` gets ``theta[:, i]``.
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    m, n = theta.shape
    psi = np.ones((m, 1))
    for i in range(n):
        q = np.stack([np.cos(theta[:, i] / 2), np.sin(theta[:, i] / 2)], axis=1)
        psi = (psi[:, :, None] * q[:, None, :]).reshape(m, -1)
    return psi.astype(np.complex128)


def amplitude_states(values: np.ndarray) -> np.ndarray:
    """Amplitude encoding: row ``x`` (``2^N`` values) becomes ``x / |x|``.

    Raises:
        ValueError: If the length of a row is not a power of two or a row is zero.
    """
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    d = values.shape[1]
    if d < 2 or d & (d - 1):
        raise ValueError(f"rows must have 2^N values, got {d}.")
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms == 0):
        raise ValueError("a row is zero.")
    return (values / norms[:, None]).astype(np.complex128)


def basis_states(bits: np.ndarray) -> np.ndarray:
    """Computational basis states ``|b>`` of bit strings ``b`` (``(M, N)``)."""
    bits = np.atleast_2d(np.asarray(bits, dtype=np.int64))
    m, n = bits.shape
    index = bits @ (2 ** np.arange(n - 1, -1, -1))
    psi = np.zeros((m, 2**n), dtype=np.complex128)
    psi[np.arange(m), index] = 1.0
    return psi


def resize_images(images: np.ndarray, side: int, width: int = 28) -> np.ndarray:
    """Resize square images to ``side x side`` pixels by area averaging.

    Bilinear-free and dependency-free: each output pixel is the mean of the
    input pixels it covers (fractional coverage weighted), so the total
    intensity per area is kept.

    Args:
        images: Flat images, shape ``(M, width * width)``.
        side: Output side.
        width: Input side.

    Returns:
        Flat images, shape ``(M, side * side)``.
    """
    images = np.asarray(images, dtype=np.float64).reshape(-1, width, width)
    w = _area_weights(width, side)
    out = np.einsum("ij,mjk,lk->mil", w, images, w)
    return out.reshape(len(images), side * side)


def _area_weights(width: int, side: int) -> np.ndarray:
    """``(side, width)`` matrix: row ``i`` averages the input pixels of output ``i``."""
    w = np.zeros((side, width))
    edges = np.linspace(0.0, width, side + 1)
    for i in range(side):
        lo, hi = edges[i], edges[i + 1]
        for j in range(int(np.floor(lo)), int(np.ceil(hi))):
            w[i, j] = max(0.0, min(hi, j + 1) - max(lo, j))
        w[i] /= w[i].sum()
    return w


def shot_features(bits: np.ndarray, order: int, shots: int | None = None) -> np.ndarray:
    """Average over the first ``shots`` shots of the parities of at most ``order`` bits.

    Args:
        bits: Records, shape ``(M, K, B)``.
        order: 1 (spins) or 2 (spins and products of two spins).
        shots: Shots used (default: all ``K``).

    Returns:
        Features, ``float32`` of shape ``(M, B)`` (order 1) or
        ``(M, B + B (B - 1) / 2)`` (order 2).

    Raises:
        ValueError: If ``order`` is not 1 or 2, or ``shots`` is out of range.
    """
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}.")
    k = bits.shape[1] if shots is None else int(shots)
    if not 1 <= k <= bits.shape[1]:
        raise ValueError(f"shots must be in [1, {bits.shape[1]}], got {shots}.")
    s = 1.0 - 2.0 * bits[:, :k, :].astype(np.float32)
    first = s.mean(axis=1)
    if order == 1:
        return first
    b = s.shape[2]
    iu, ju = np.triu_indices(b, k=1)
    pairs = np.einsum("mki,mkj->mij", s, s) / k
    return np.concatenate([first, pairs[:, iu, ju]], axis=1)


@dataclass(frozen=True)
class RidgeFit:
    """Result of :func:`ridge_classify`.

    Attributes:
        accuracy: Test accuracy of the sign of the prediction.
        train_accuracy: Training accuracy at the chosen ``alpha``.
        alpha: Ridge parameter chosen by cross-validation (standardised features).
        score: Test margin ``mean(y * y_hat)`` (``y = +-1``), a smooth score.
        r2: Test ``R^2`` of the ``+-1`` labels.
    """

    accuracy: float
    train_accuracy: float
    alpha: float
    score: float
    r2: float


DEFAULT_ALPHAS = tuple(float(a) for a in np.logspace(-3, 5, 17))


def ridge_classify(
    f_train: np.ndarray,
    y_train: np.ndarray,
    f_test: np.ndarray,
    y_test: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    folds: int = 5,
    seed: int = 0,
) -> RidgeFit:
    """Ridge classifier on standardised features, ``alpha`` chosen by ``folds``-fold CV.

    The ridge is solved in the dual (``n x n`` kernel) when the number of
    features exceeds the number of samples, in the primal otherwise. The CV
    criterion is the validation accuracy (ties broken by the mean squared
    error). Labels are ``0/1`` or ``+-1``; they are mapped to ``+-1``.

    Returns:
        The :class:`RidgeFit` on the test set.
    """
    return ridge_classify_many(
        f_train,
        np.asarray(y_train)[:, None],
        f_test,
        np.asarray(y_test)[:, None],
        alphas,
        folds,
        seed,
    )[0]


def ridge_classify_many(
    f_train: np.ndarray,
    y_train: np.ndarray,
    f_test: np.ndarray,
    y_test: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    folds: int = 5,
    seed: int = 0,
) -> list[RidgeFit]:
    """:func:`ridge_classify` for several binary labels on the same features.

    Args:
        y_train: Labels, shape ``(n_train, L)``; each column is one task,
            with its own ``alpha``.
        y_test: Labels, shape ``(n_test, L)``.

    Returns:
        One :class:`RidgeFit` per column.
    """
    y_tr = np.stack([_pm(c) for c in np.asarray(y_train).T], axis=1)
    y_te = np.stack([_pm(c) for c in np.asarray(y_test).T], axis=1)
    x_tr = np.asarray(f_train, dtype=np.float64)
    x_te = np.asarray(f_test, dtype=np.float64)
    n = len(y_tr)
    order = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(order, folds)
    grid = np.asarray(alphas, dtype=np.float64)
    labels = y_tr.shape[1]
    if x_tr.shape[1] > n:
        path = _kernel_paths(x_tr, x_te)
    else:

        def path(
            fit: np.ndarray, ev: np.ndarray | None, y: np.ndarray, al: np.ndarray
        ) -> np.ndarray:
            return _ridge_path(x_tr[fit], y, x_te if ev is None else x_tr[ev], al)

    acc = np.zeros((len(grid), labels))
    mse = np.zeros((len(grid), labels))
    for k in range(folds):
        val = parts[k]
        fit = np.concatenate([parts[j] for j in range(folds) if j != k])
        pred = path(fit, val, y_tr[fit], grid)
        acc += (np.sign(pred) == y_tr[val][None]).sum(axis=1)
        mse += ((pred - y_tr[val][None]) ** 2).sum(axis=1)
    best = [int(np.lexsort((mse[:, j], -acc[:, j]))[0]) for j in range(labels)]
    everything = np.arange(n)
    pred_te_all = path(everything, None, y_tr, grid)  # (A, n_test, L)
    pred_tr_all = path(everything, everything, y_tr, grid)
    out = []
    for j in range(labels):
        pred_te = pred_te_all[best[j], :, j]
        pred_tr = pred_tr_all[best[j], :, j]
        yt = y_te[:, j]
        resid = ((pred_te - yt) ** 2).mean()
        var = ((yt - yt.mean()) ** 2).mean()
        out.append(
            RidgeFit(
                accuracy=float((np.sign(pred_te) == yt).mean()),
                train_accuracy=float((np.sign(pred_tr) == y_tr[:, j]).mean()),
                alpha=float(grid[best[j]]),
                score=float((yt * pred_te).mean()),
                r2=float(1.0 - resid / var) if var > 0 else float("nan"),
            )
        )
    return out


def _kernel_paths(
    x_tr: np.ndarray, x_te: np.ndarray
) -> Callable[[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray], np.ndarray]:
    """Ridge paths in the dual from one Gram matrix of the train and test features.

    Features are standardised once with the statistics of the whole training
    set (not of each CV fold, a negligible difference for the choice of
    ``alpha``); the intercept is fitted exactly, by centring the kernel on
    the fitting rows. Used when there are more features than samples.
    """
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    keep = sd > 1e-12
    n = len(x_tr)
    z = np.concatenate([x_tr[:, keep], x_te[:, keep]]) - mu[keep]
    z /= sd[keep]
    gram = z @ z.T

    def path(
        fit: np.ndarray, ev: np.ndarray | None, y: np.ndarray, alphas: np.ndarray
    ) -> np.ndarray:
        rows = np.arange(n, len(gram)) if ev is None else ev
        k_ff = gram[np.ix_(fit, fit)]
        k_ef = gram[np.ix_(rows, fit)]
        m_f = k_ff.mean(axis=0)
        mu_f = m_f.mean()
        k_ffc = k_ff - m_f[None, :] - m_f[:, None] + mu_f
        k_efc = k_ef - m_f[None, :] - k_ef.mean(axis=1, keepdims=True) + mu_f
        lam, vec = np.linalg.eigh(k_ffc)
        lam = np.maximum(lam, 0.0)
        ybar = y.mean(axis=0)
        proj = vec.T @ (y - ybar)
        cross = k_efc @ vec
        coef = proj[None, :, :] / (lam[None, :, None] + alphas[:, None, None])
        return np.asarray(np.einsum("ek,akl->ael", cross, coef) + ybar)

    return path


def _pm(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    values = np.unique(y)
    if len(values) > 2:
        raise ValueError(f"labels must be binary, got {values}.")
    if set(values.tolist()) <= {0, 1}:
        return 2.0 * y.astype(np.float64) - 1.0
    if set(values.tolist()) <= {-1, 1}:
        return y.astype(np.float64)
    raise ValueError(f"labels must be 0/1 or -1/+1, got {values}.")


def _ridge_path(
    x_fit: np.ndarray, y_fit: np.ndarray, x_eval: np.ndarray, alphas: np.ndarray
) -> np.ndarray:
    """Predictions of ridges with a free intercept, one per ``alpha`` and label.

    Features are standardised with the statistics of ``x_fit`` (constant
    features are dropped). One eigendecomposition serves every ``alpha`` and
    every label column.

    Returns:
        ``(len(alphas), len(x_eval))`` for 1-d ``y_fit``, otherwise
        ``(len(alphas), len(x_eval), L)``.
    """
    y2 = y_fit[:, None] if y_fit.ndim == 1 else y_fit
    mu = x_fit.mean(axis=0)
    sd = x_fit.std(axis=0)
    keep = sd > 1e-12
    ybar = y2.mean(axis=0)
    if not np.any(keep):
        out = np.broadcast_to(ybar, (len(alphas), len(x_eval), y2.shape[1])).copy()
    else:
        a = (x_fit[:, keep] - mu[keep]) / sd[keep]
        e = (x_eval[:, keep] - mu[keep]) / sd[keep]
        yc = y2 - ybar
        n, d = a.shape
        if d > n:
            lam, vec = np.linalg.eigh(a @ a.T)
            proj = vec.T @ yc  # (n, L)
            cross = e @ (a.T @ vec)  # (n_eval, n)
        else:
            lam, vec = np.linalg.eigh(a.T @ a)
            proj = vec.T @ (a.T @ yc)  # (d, L)
            cross = e @ vec  # (n_eval, d)
        lam = np.maximum(lam, 0.0)
        coef = proj[None, :, :] / (lam[None, :, None] + alphas[:, None, None])
        out = np.einsum("ek,akl->ael", cross, coef) + ybar
    return out[:, :, 0] if y_fit.ndim == 1 else out


def walsh_hadamard(v: np.ndarray) -> np.ndarray:
    """``out[..., a] = sum_i v[..., i] (-1)^(popcount(a & i))`` over the last axis."""
    v = np.array(v, dtype=np.float64)
    size = v.shape[-1]
    if size & (size - 1):
        raise ValueError(f"last axis must have length 2^N, got {size}.")
    lead = v.shape[:-1]
    h = 1
    while h < size:
        w = v.reshape(*lead, -1, 2, h)
        v = np.stack(
            [w[..., 0, :] + w[..., 1, :], w[..., 0, :] - w[..., 1, :]], axis=-2
        )
        v = v.reshape(*lead, size)
        h *= 2
    return v


def z_coordinates(
    circuit: HaarCircuit,
    records: int,
    rng: np.random.Generator,
    batch: int = 64,
    dtype: type = np.complex64,
) -> np.ndarray:
    """``c_a(m) = Tr[e_m Z_a]`` for every ``Z`` string, on Born records (mixed input).

    The records are drawn as in :func:`QELM.evaluation.born_spectrum.sample_effects`
    (Born rule of the maximally mixed input). Only the diagonal of ``e_m`` is
    needed for a ``Z`` string, so the ``4^N`` effect is never stored.

    Returns:
        ``(S, 2^N)``: column ``a`` is the string ``prod_q Z_q^(a_q)`` with
        ``a_q`` the bit ``N - 1 - q`` of ``a`` (qubit 0 the most significant
        bit); column 0 is the identity (``c = 1``).
    """
    from QELM.evaluation.born_spectrum import _evolve

    out = np.empty((records, 2**circuit.n))
    for start in range(0, records, batch):
        b = min(batch, records - start)
        k = _evolve(circuit, b, rng, dtype)  # (b, out, in), Tr k^dagger k = 1
        diag = (np.abs(k) ** 2).sum(axis=1).astype(np.float64)
        out[start : start + b] = walsh_hadamard(diag)
    return out


def z_string_mask(n: int, qubits: Sequence[int]) -> int:
    """Column index of :func:`z_coordinates` of ``prod_{q in qubits} Z_q``."""
    return sum(1 << (n - 1 - (q % n)) for q in set(qubits))
