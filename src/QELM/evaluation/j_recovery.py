"""Learning the eigenvalues and eigenvectors of J from one-shot data (#481).

``J`` is the frame operator of the POVM formed by the records of a monitored
circuit (the shadow channel of the eavesdropper, restricted to traceless
operators). The one-shot score only sees ``Tr J``; this module asks how well
its **spectrum and eigenvectors** are learned from ``S`` training pairs
(input state, record), one shot per state, with no knowledge of the circuit.

Coordinates. Operators are written in the orthonormal Hermitian basis
(diagonal entries, then ``sqrt 2 Re`` and ``sqrt 2 Im`` of the entries above
the diagonal), so ``<A, B>_HS`` is the dot product of the coordinates. With
``e_m = E_m / Tr E_m``, ``x_e(m) = e_m - I/d`` and ``p(m) = Tr E_m / d`` (Born
rule of ``I / d``),

    J = d E_m[x_e x_e^T],

which is unitarily equivalent to the Pauli form ``J_ab = E_m[Tr(P_a e_m)
Tr(P_b e_m)]`` (``P_a / sqrt d`` is another orthonormal basis), so it has the
same spectrum, ``0 <= J <= 1`` on traceless operators and ``Tr J = E_m[W(m)]``,
``W(m) = d Tr e_m^2 - 1``.

Data. For 2-design inputs, ``E[X | m] = x_e(m) / (d + 1)`` with ``X = psi
psi^dagger - I/d``, so ``J = d (d + 1)^2 E_m[E[X|m] E[X|m]^T]``. The pair
(U-statistic) estimator

    J_pair = d (d + 1)^2 / S sum_m sum_{i != j, m_i = m_j = m} X_i X_j^T / (n_m - 1)

is unbiased, up to the records seen once, which it leaves out.

Readout. The one-hot readout predicts ``A(m) = sum_{i: m_i = m} X_i / (n_m +
lambda)``. The projected readout predicts ``Pi_K A(m)``, with ``Pi_K`` the
projector on the top-``K`` eigenvectors of ``J_pair`` learned from the same
training states; ``K`` and ``lambda`` are chosen on validation states. Its
error is compared, with the exact ``E[X|m]``, to that of the one-hot readout
and of the projection on the exact eigenvectors (oracle).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from QELM.evaluation.blackbox_k1 import Circuit
from QELM.evaluation.haar_mipt import apply_pair

# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------


def herm_coords(h: np.ndarray) -> np.ndarray:
    """Orthonormal real coordinates of Hermitian matrices.

    Args:
        h: ``(..., d, d)`` Hermitian matrices.

    Returns:
        ``(..., d^2)`` real coordinates: the ``d`` diagonal entries, then
        ``sqrt 2 Re h_ij`` and ``sqrt 2 Im h_ij`` for ``i < j`` (row-major),
        so that ``Tr(A B) = coords(A) . coords(B)``.
    """
    d = h.shape[-1]
    iu, ju = np.triu_indices(d, k=1)
    diag = np.real(np.diagonal(h, axis1=-2, axis2=-1))
    up = h[..., iu, ju]
    return np.concatenate(
        [diag, np.sqrt(2.0) * up.real, np.sqrt(2.0) * up.imag], axis=-1
    )


def state_coords(psi: np.ndarray) -> np.ndarray:
    """Coordinates of ``X = |psi><psi| - I/d`` for ``(S, d)`` state vectors."""
    d = psi.shape[-1]
    x = herm_coords(psi[:, :, None] * psi[:, None, :].conj())
    x[:, :d] -= 1.0 / d
    return x


# ---------------------------------------------------------------------------
# Exact effects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Effects:
    """Effects of a set of records of one circuit.

    Attributes:
        bits: ``(R, M)`` records, outcomes in time order.
        prob: ``(R,)`` Born probability ``Tr E_m / d`` of each record under
            ``I / d``.
        x: ``(R, d^2)`` coordinates of ``e_m - I/d``.
    """

    bits: np.ndarray
    prob: np.ndarray
    x: np.ndarray


def _normalised_effects(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``Tr E`` and the coordinates of ``e - I/d`` from rows ``K|j>``."""
    d = k.shape[-1]
    mat = k.conj() @ np.swapaxes(k, -1, -2)  # E_ij = <i|K^dag K|j>
    tr = np.real(np.einsum("rii->r", mat))
    e = mat / np.maximum(tr, 1e-300)[:, None, None]
    x = herm_coords(e)
    x[:, :d] -= 1.0 / d
    return tr, x


def measured_sites(circuit: Circuit, depth: int) -> list[tuple[int, int]]:
    """``(t, site)`` of the measurements of the first ``depth`` half-layers."""
    return [(t, s) for t in range(depth) for s in circuit.measured[t]]


def enumerate_effects(
    circuit: Circuit, depth: int, tol: float = 1e-13, max_records: int = 1 << 14
) -> Effects:
    """All records of nonzero probability, with their exact effects.

    Evolves ``K_m |j>`` for every ``j`` and every branch of outcomes; a
    branch of probability below ``tol`` is dropped (Clifford circuits have
    deterministic outcomes).

    Raises:
        ValueError: If more than ``max_records`` branches survive.
    """
    n = circuit.n
    d = 2**n
    k = np.eye(d, dtype=complex)[None]
    bits = np.zeros((1, 0), dtype=np.uint8)
    for t in range(depth):
        for a, b, u in circuit.gates[t]:
            k = apply_pair(k, n, a, b, u)
        for site in circuit.measured[t]:
            both = np.concatenate([k, k], axis=0)
            r = k.shape[0]
            v = both.reshape(2 * r, d, 2**site, 2, -1)
            v[:r, :, :, 1, :] = 0.0
            v[r:, :, :, 0, :] = 0.0
            out = np.concatenate(
                [np.zeros(r, dtype=np.uint8), np.ones(r, dtype=np.uint8)]
            )
            nb = np.concatenate([bits, bits], axis=0)
            nb = np.concatenate([nb, out[:, None]], axis=1)
            prob = np.sum(np.abs(both) ** 2, axis=(1, 2)) / d
            keep = prob > tol
            k, bits = both[keep], nb[keep]
            if k.shape[0] > max_records:
                raise ValueError(f"more than {max_records} records")
    tr, x = _normalised_effects(k)
    return Effects(bits=bits, prob=tr / d, x=x)


def effects_along(
    circuit: Circuit, depth: int, bits: np.ndarray, chunk: int = 512
) -> Effects:
    """Exact effects of given records (``(R, M)`` outcomes in time order)."""
    n = circuit.n
    d = 2**n
    sites = measured_sites(circuit, depth)
    if bits.shape[1] != len(sites):
        raise ValueError(f"records have {bits.shape[1]} bits, expected {len(sites)}")
    probs, xs = [], []
    for c0 in range(0, bits.shape[0], chunk):
        bt = bits[c0 : c0 + chunk]
        r = bt.shape[0]
        k = np.tile(np.eye(d, dtype=complex)[None], (r, 1, 1))
        col = 0
        for t in range(depth):
            for a, b, u in circuit.gates[t]:
                k = apply_pair(k, n, a, b, u)
            for site in circuit.measured[t]:
                v = k.reshape(r, d, 2**site, 2, -1)
                o = bt[:, col]
                v[o == 0, :, :, 1, :] = 0.0
                v[o == 1, :, :, 0, :] = 0.0
                col += 1
        tr, x = _normalised_effects(k)
        probs.append(tr / d)
        xs.append(x)
    return Effects(bits=bits, prob=np.concatenate(probs), x=np.concatenate(xs))


def exact_j(effects: Effects, weights: np.ndarray | None = None) -> np.ndarray:
    """``J = d sum_m w_m x_e x_e^T``.

    Args:
        effects: Effects of the records.
        weights: ``w_m``; default ``p(m)`` (complete enumeration). For Born
            samples of ``I / d``, pass ``1 / R``.
    """
    d = int(round(np.sqrt(effects.x.shape[1])))
    w = effects.prob if weights is None else weights
    return d * (effects.x.T * w) @ effects.x


# ---------------------------------------------------------------------------
# Black-box statistics of the training states
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Training:
    """Sufficient statistics of one-shot training pairs.

    Attributes:
        dim: ``d``.
        size: Number of training states ``S``.
        keys: Record labels of the stored groups (sorted).
        count: ``n_m`` of each stored group.
        sums: ``(G, d^2)`` ``sum_{i: m_i = m} X_i`` of each stored group.
        j_pair: The pair estimate of ``J``.
    """

    dim: int
    size: int
    keys: np.ndarray
    count: np.ndarray
    sums: np.ndarray
    j_pair: np.ndarray

    def lookup(self, ids: np.ndarray) -> np.ndarray:
        """Index of each record in the stored groups, ``-1`` if absent."""
        pos = np.searchsorted(self.keys, ids)
        pos = np.minimum(pos, max(self.keys.size - 1, 0))
        ok = self.keys.size > 0
        hit = ok & (self.keys[pos] == ids) if ok else np.zeros(ids.shape, bool)
        return np.where(hit, pos, -1)


def train_stats(
    psi: np.ndarray,
    ids: np.ndarray,
    keep: np.ndarray | None = None,
    chunk: int = 4096,
) -> Training:
    """Group the training states by record and form ``J_pair``.

    Args:
        psi: ``(S, d)`` training input states.
        ids: ``(S,)`` record labels (common with the evaluation records).
        keep: Record labels whose group sums must be stored even if seen
            once (the evaluation records); groups seen at least twice are
            always stored.
        chunk: States per batch.
    """
    size, d = psi.shape
    dim2 = d * d
    uniq, inv, count = np.unique(ids, return_inverse=True, return_counts=True)
    store = count >= 2
    if keep is not None:
        store |= np.isin(uniq, keep)
    slot = np.full(uniq.size, -1)
    slot[store] = np.arange(int(store.sum()))
    sums = np.zeros((int(store.sum()), dim2))
    sq = np.zeros((dim2, dim2))
    own = count[inv]
    for c0 in range(0, size, chunk):
        sl = slice(c0, c0 + chunk)
        s = slot[inv[sl]]
        mask = s >= 0
        if not mask.any():
            continue
        x = state_coords(psi[sl][mask])
        np.add.at(sums, s[mask], x)
        rep = own[sl][mask] >= 2
        if rep.any():
            xr = x[rep] / np.sqrt(own[sl][mask][rep] - 1.0)[:, None]
            sq += xr.T @ xr
    c = count[store].astype(float)
    rep = c >= 2
    a = sums[rep] / np.sqrt(c[rep] - 1.0)[:, None]
    j_pair = (a.T @ a - sq) * (d * (d + 1) ** 2 / size)
    j_pair = 0.5 * (j_pair + j_pair.T)
    return Training(
        dim=d,
        size=size,
        keys=uniq[store],
        count=count[store],
        sums=sums,
        j_pair=j_pair,
    )


# ---------------------------------------------------------------------------
# Spectra and recovery metrics
# ---------------------------------------------------------------------------


def spectrum(j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (decreasing) and eigenvectors (columns) of a symmetric ``J``."""
    w, v = np.linalg.eigh(j)
    return w[::-1], v[:, ::-1]


def subspace_overlap(va: np.ndarray, vb: np.ndarray, k: int) -> float:
    """``||Va_K^T Vb_K||_F^2 / K``: 1 for equal top-``K`` spaces, ``K/D`` at random."""
    return float(np.sum((va[:, :k].T @ vb[:, :k]) ** 2) / k)


def mode_recovery(
    w_true: np.ndarray,
    v_true: np.ndarray,
    v_learn: np.ndarray,
    n_modes: int,
    rel: float = 0.9,
) -> np.ndarray:
    """Weight of each exact mode ``k`` in the learned top-``k'`` space.

    ``k'`` counts the exact eigenvalues ``>= rel * lambda_k``, so a mode
    nearly degenerate with the next ones is not penalised for mixing with
    them.

    Returns:
        ``(n_modes,)`` values in ``[0, 1]``.
    """
    out = np.zeros(n_modes)
    proj = v_learn.T @ v_true[:, :n_modes]  # (D, n_modes)
    cum = np.cumsum(proj**2, axis=0)
    for k in range(n_modes):
        kp = int(np.sum(w_true >= rel * w_true[k]))
        kp = min(max(kp, k + 1), v_learn.shape[1])
        out[k] = cum[kp - 1, k]
    return out


def support_rank(w: np.ndarray, rtol: float = 1e-8) -> int:
    """Number of eigenvalues above ``rtol * max``."""
    return int(np.sum(w > rtol * max(float(w[0]), 1e-300)))


def effective_rank(w: np.ndarray, share: float = 0.99) -> int:
    """Smallest ``K`` whose top eigenvalues carry ``share`` of ``Tr J``."""
    wp = np.clip(w, 0.0, None)
    c = np.cumsum(wp) / max(float(wp.sum()), 1e-300)
    return int(np.searchsorted(c, share) + 1)


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------


def k_grid(dim2: int) -> np.ndarray:
    """Ranks of the projected readout: ``1, 2, 3, 4, 6, 8, ...`` up to ``d^2``."""
    ks = {1, dim2}
    k = 1.0
    while k < dim2:
        ks.add(int(round(k)))
        k *= 1.5**0.5
    return np.array(sorted(ks))


def projected_errors(
    coef: np.ndarray,
    count: np.ndarray,
    target: np.ndarray,
    target_sq: np.ndarray,
    weights: np.ndarray,
    ks: np.ndarray,
    lambdas: Sequence[float],
) -> np.ndarray:
    """Weighted squared error of ``Pi_K A(m)`` against targets, on a grid.

    In an orthonormal eigenbasis ``v_1 ... v_D``:
    ``||Pi_K A / (n + lambda) - y||^2 = ||y||^2 - 2 sum_{k<=K} a_k y_k /
    (n + lambda) + sum_{k<=K} a_k^2 / (n + lambda)^2``, with ``a = V^T sum X``
    and ``y = V^T target``. Records with no training state (``count == 0``)
    are predicted by ``0``.

    Args:
        coef: ``(R, D)`` ``a`` of each evaluated item (zeros if unseen).
        count: ``(R,)`` ``n_m`` (0 if unseen).
        target: ``(R, D)`` ``y``.
        target_sq: ``(R,)`` ``||target||^2``.
        weights: ``(R,)`` weights of the items (summing to 1).
        ks: Ranks ``K``.
        lambdas: Ridge shifts.

    Returns:
        ``(len(ks), len(lambdas))`` weighted mean squared error.
    """
    cross = np.cumsum(coef * target, axis=1)[:, ks - 1]
    quad = np.cumsum(coef**2, axis=1)[:, ks - 1]
    out = np.zeros((ks.size, len(lambdas)))
    seen = count > 0
    for j, lam in enumerate(lambdas):
        den = np.where(seen, count + lam, 1.0)
        err = target_sq[:, None] - 2.0 * cross / den[:, None] + quad / (den**2)[:, None]
        out[:, j] = weights @ err
    return out


@dataclass(frozen=True)
class ReadoutResult:
    """Errors of the readouts on the exact posterior mean, one circuit and ``S``.

    All errors are ``E_m ||A(m) - E[X|m]||^2 / (1 - 1/d)``, the loss of
    ``R^2`` below the Bayes value ``bound``.
    """

    bound: float
    onehot: float
    onehot_lambda: float
    projected: float
    projected_k: int
    projected_lambda: float
    oracle: float
    oracle_k: int
    exact_support: float
    off_support_share: float
    off_effective_share: float


# Ridge shifts of the readouts, in units of d^2 (as in #442): one training
# state carries ||X||^2 ~ 1, the signal ||E[X|m]||^2 ~ W / d^3.
LAMBDA_UNITS = (0.0, *np.logspace(-3, 2, 11).tolist())


def _coef(tr: Training, idx: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``V^T sum X`` of the groups ``idx`` (zeros for ``-1``)."""
    out = np.zeros((idx.size, basis.shape[1]))
    hit = idx >= 0
    if hit.any():
        out[hit] = tr.sums[idx[hit]] @ basis
    return out


def _count(tr: Training, idx: np.ndarray) -> np.ndarray:
    if tr.count.size == 0:
        return np.zeros(idx.size)
    return np.where(idx >= 0, tr.count[np.maximum(idx, 0)], 0).astype(float)


def readout_errors(
    tr: Training,
    v_learn: np.ndarray,
    v_true: np.ndarray,
    w_true: np.ndarray,
    val_x: np.ndarray,
    val_ids: np.ndarray,
    eval_x: np.ndarray,
    eval_ids: np.ndarray,
    eval_weights: np.ndarray,
    lambda_units: Sequence[float] = LAMBDA_UNITS,
) -> ReadoutResult:
    """Errors of the one-hot, projected and oracle readouts.

    ``K`` and ``lambda`` of the one-hot and projected readouts are chosen on
    the labelled validation states (black box); the oracle takes the best
    ``K`` and ``lambda`` for the exact eigenvectors, on the exact error.

    Args:
        tr: Training statistics.
        v_learn: Eigenvectors of ``tr.j_pair`` (decreasing eigenvalues).
        v_true: Exact eigenvectors, ``w_true`` their eigenvalues.
        val_x: ``(V, d^2)`` coordinates of the validation states.
        val_ids: Their record labels.
        eval_x: ``(R, d^2)`` coordinates of ``e_m - I/d`` of the evaluation
            records; ``E[X|m] = eval_x / (d + 1)``.
        eval_ids: Their record labels.
        eval_weights: Their weights (Born probabilities, summing to 1).
        lambda_units: Ridge shifts, in units of ``d^2``.
    """
    d = tr.dim
    dim2 = d * d
    lambdas = [u * dim2 for u in lambda_units]
    norm = 1.0 - 1.0 / d
    ks = k_grid(dim2)
    # Validation (labels only).
    vi = tr.lookup(val_ids)
    grid = projected_errors(
        _coef(tr, vi, v_learn),
        _count(tr, vi),
        val_x @ v_learn,
        np.full(val_ids.size, norm),
        np.full(val_ids.size, 1.0 / val_ids.size),
        ks,
        lambdas,
    )
    kk, ll = np.unravel_index(int(np.argmin(grid)), grid.shape)
    l_oh = int(np.argmin(grid[-1]))
    # Exact error against E[X | m].
    mu = eval_x / (d + 1)
    mu_sq = np.sum(mu**2, axis=1)
    w = eval_weights / eval_weights.sum()
    ei = tr.lookup(eval_ids)
    cnt = _count(tr, ei)
    learn = projected_errors(
        _coef(tr, ei, v_learn), cnt, mu @ v_learn, mu_sq, w, ks, lambdas
    )
    c_true = _coef(tr, ei, v_true)
    y_true = mu @ v_true
    rank = support_rank(w_true)
    keff = effective_rank(w_true)
    ks_o = np.union1d(ks, [rank, keff])
    orc = projected_errors(c_true, cnt, y_true, mu_sq, w, ks_o, lambdas)
    ok, ol = np.unravel_index(int(np.argmin(orc)), orc.shape)
    sup = projected_errors(
        c_true, cnt, y_true, mu_sq, w, np.array([rank]), lambdas
    ).min()
    # Share of the one-hot error outside the exact (or effective) support.
    den = np.where(cnt > 0, cnt + lambdas[l_oh], 1.0)
    err = (c_true / den[:, None] - y_true) ** 2
    tot = float(w @ err.sum(axis=1))
    off = float(w @ err[:, rank:].sum(axis=1))
    off_eff = float(w @ err[:, keff:].sum(axis=1))
    return ReadoutResult(
        bound=float(w @ mu_sq / norm),
        onehot=float(learn[-1, l_oh] / norm),
        onehot_lambda=float(lambdas[l_oh]),
        projected=float(learn[kk, ll] / norm),
        projected_k=int(ks[kk]),
        projected_lambda=float(lambdas[ll]),
        oracle=float(orc[ok, ol] / norm),
        oracle_k=int(ks_o[ok]),
        exact_support=float(sup / norm),
        off_support_share=off / max(tot, 1e-300),
        off_effective_share=off_eff / max(tot, 1e-300),
    )


OVERLAP_K = (1, 3, 10, 30, 100, 300, 1000)


def recovery_metrics(
    w_true: np.ndarray,
    v_true: np.ndarray,
    j_learn: np.ndarray,
    j_true: np.ndarray,
    n_eig: int = 100,
    n_modes: int = 200,
    learned: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Spectrum and eigenvector recovery of a learned ``J``.

    Returns:
        ``trace`` (learned ``Tr J``), ``overlap_rank`` and
        ``overlap_effective`` (overlap of the top-``K`` spaces for ``K`` the
        rank and the 99 % rank of the exact ``J``), ``rank_estimate`` (number
        of learned eigenvalues above 1/2, the rank of a Clifford ``J``),
        ``eig`` (top learned eigenvalues),
        ``overlap`` (``K -> subspace_overlap``), ``capture`` (``K -> Tr(Pi_K
        J) / sum_{k<=K} lambda_k``, the share of the best top-``K`` weight of
        the exact ``J`` that the learned top-``K`` space holds), ``modes``
        (:func:`mode_recovery`) and ``rel_fro`` (relative Frobenius error).
        ``learned`` is the spectrum of ``j_learn`` if already computed.
    """
    w_l, v_l = spectrum(j_learn) if learned is None else learned
    dim2 = j_true.shape[0]
    ks = [k for k in OVERLAP_K if k < dim2]
    jv = j_true @ v_l
    cap_num = np.cumsum(np.einsum("ak,ak->k", v_l, jv))
    cap_den = np.cumsum(np.clip(w_true, 0.0, None))
    nm = min(n_modes, dim2)
    rank = support_rank(w_true)
    keff = effective_rank(w_true)
    return {
        "trace": float(np.trace(j_learn)),
        "overlap_rank": subspace_overlap(v_true, v_l, min(rank, dim2)),
        "overlap_effective": subspace_overlap(v_true, v_l, min(keff, dim2)),
        "rank_estimate": int(np.sum(w_l > 0.5)),
        "eig": w_l[:n_eig].tolist(),
        "overlap": {k: subspace_overlap(v_true, v_l, k) for k in ks},
        "capture": {k: float(cap_num[k - 1] / max(cap_den[k - 1], 1e-300)) for k in ks},
        "modes": mode_recovery(w_true, v_true, v_l, nm).tolist(),
        "rel_fro": float(
            np.linalg.norm(j_learn - j_true) / max(np.linalg.norm(j_true), 1e-300)
        ),
    }
