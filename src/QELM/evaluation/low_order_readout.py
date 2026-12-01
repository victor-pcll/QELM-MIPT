"""Readouts of order 1 and 2 against the full record (issue #394).

The population budget of #360 splits the error of a ridge on the parities of
at most ``k`` record bits into two orthogonal parts,

    1 = E_circuit + E_readout(k) + R^2(k),

with ``E_circuit`` set by the span ``S`` of every record parity and
``E_readout(k)`` the part of the target that is in ``S`` but not in the span
of the parities of at most ``k`` bits. This module gives the pieces needed to
compare ``k = 1`` and ``k = 2`` on circuits of
:mod:`QELM.evaluation.fourier_framework` (Haar or Clifford gates) at ``N`` up
to about 8:

- :func:`parity_rows` evolves each parity operator ``O_S`` backwards in the
  real Pauli basis (cost ``m 4^N`` per gate, instead of the ``m 8^N`` of
  :func:`QELM.evaluation.r2_budget.parity_operator_rows` with dense
  matrices). A measured bit ``j`` maps ``O -> P_0 O P_0 + s P_1 O P_1``: the
  ``X`` and ``Y`` components on the site vanish, and if ``j`` is in ``S``
  (``s = -1``) the ``I`` and ``Z`` components swap.
- :func:`span_terms` turns a set of rows into the two numbers that the flat
  and iid priors of #360 need: the rank of the whitened span on the visible
  (``Y``-free) strings, and ``sum_a w_a [Pi]_aa``.

For an isotropic target (flat prior) the mean of ``R^2(k)`` is
``rank_k / (3^N - 1)``; for the iid prior (``beta_a`` i.i.d.) it is
``sum_a w_a [Pi_k]_aa / sum_a w_a``. The full span is
:func:`QELM.evaluation.r2_budget.effect_basis`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from QELM.evaluation import effect_rank as er
from QELM.evaluation import fourier_framework as ff

_I, _Z = 0, 3


def _bit_list(circuit: ff.Circuit) -> list[tuple[int, int]]:
    """Mid-circuit bits ``(t, site)`` in the order of ``enumerate_records``."""
    return [
        (t, int(i))
        for t in range(len(circuit.gates))
        for i in np.flatnonzero(circuit.mask[t])
    ]


def parity_rows(circuit: ff.Circuit, subsets: list[tuple[int, ...]]) -> np.ndarray:
    """Pauli rows of ``O_S`` with ``E[(-1)^{m_S} | rho] = Tr[rho O_S]``.

    Same bit numbering and output as
    :func:`QELM.evaluation.r2_budget.parity_operator_rows` (mid-circuit bits
    layer by layer, then the final readout), up to the sign convention of the
    outcomes, which does not change the span.

    Returns:
        ``(len(subsets), 4^n)`` real array, column order of ``pauli_codes``.
    """
    n = circuit.n
    mid = _bit_list(circuit)
    n_mid = len(mid)
    m = len(subsets)
    sets = [set(s) for s in subsets]
    # Final readout: O_S = prod_{final bits in S} Z_site, a single string.
    rows = np.zeros((m, 4**n))
    for k, s in enumerate(sets):
        idx = 0
        for site in range(n):
            idx = 4 * idx + (_Z if n_mid + site in s else _I)
        rows[k, idx] = 1.0
    index = {tm: j for j, tm in enumerate(mid)}
    transfers = [
        [(left, er.heisenberg_transfer(gate)) for left, gate in layer]
        for layer in circuit.gates
    ]
    for t in reversed(range(len(circuit.gates))):
        for measured in np.flatnonzero(circuit.mask[t]):
            site = int(measured)
            j = index[(t, site)]
            flip = np.array([j in s for s in sets])
            left, right = 4**site, 4 ** (n - site - 1)
            v = rows.reshape(m, left, 4, right)
            a, b = v[:, :, _I, :].copy(), v[:, :, _Z, :].copy()
            v[:, :, 1:3, :] = 0.0
            v[flip, :, _I, :] = b[flip]
            v[flip, :, _Z, :] = a[flip]
            rows = v.reshape(m, 4**n)
        for left, tr in reversed(transfers[t]):
            rows = er.apply_gate(rows, n, left, tr)
    return rows


@dataclass(frozen=True)
class SpanTerms:
    """Whitened span of a set of rows on the visible strings.

    Attributes:
        rank: Dimension of the span (flat prior: ``R^2 = rank / (3^N - 1)``).
        wtrace: ``sum_a w_a [Pi]_aa`` (iid prior: ``R^2 = wtrace / sum w``).
    """

    rank: int
    wtrace: float


def projector_diagonal(
    rows: np.ndarray | None, w: np.ndarray, rel_tol: float = 1e-10
) -> np.ndarray:
    """Diagonal ``[Pi]_aa`` of the projector on the whitened span of ``rows``.

    For a target that is the single string ``a`` (whitened), ``[Pi]_aa`` is
    its population ``R^2``. Clifford spans are spanned by strings, so the
    diagonal is ``0`` or ``1``; Haar spans are not.

    Args:
        rows: ``(m, 4^n)`` Pauli rows (column 0 the identity, dropped).
        w: ``(4^n,)`` input weights; strings with ``w = 0`` are dropped.
        rel_tol: Relative cut-off on the singular values, as in
            :func:`QELM.evaluation.r2_budget.span_basis`.

    Returns:
        ``(n_visible,)`` array over the strings ``a != I`` with ``w_a > 0``,
        in the order of ``pauli_codes``.
    """
    keep = w > 0
    keep[0] = False
    if rows is None or rows.shape[0] == 0:
        return np.zeros(int(keep.sum()))
    a = rows[:, keep] * np.sqrt(w[keep])
    if not np.any(a):
        return np.zeros(a.shape[1])
    # SVD on the visible columns only (3^N of them), so the cut-off acts on
    # singular values and not on their squares.
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    good = s > max(rel_tol * s[0], 1e-12)
    return np.asarray(np.sum(vt[good] ** 2, axis=0))


def span_terms(
    rows: np.ndarray | None, w: np.ndarray, rel_tol: float = 1e-10
) -> SpanTerms:
    """Rank and weighted trace of the projector on the whitened span.

    Args:
        rows: ``(m, 4^n)`` Pauli rows (column 0 the identity, dropped).
        w: ``(4^n,)`` input weights; strings with ``w = 0`` are dropped.
        rel_tol: Relative cut-off on the singular values.
    """
    diag = projector_diagonal(rows, w, rel_tol)
    keep = w > 0
    keep[0] = False
    return SpanTerms(int(round(diag.sum())), float(np.sum(w[keep] * diag)))


def visible_total(n: int, ensemble: str = "xz") -> tuple[int, float]:
    """Number of visible strings ``a != I`` and ``sum_a w_a`` over them."""
    w = ff.input_weights(n, ensemble)[1:]
    return int(np.count_nonzero(w)), float(np.sum(w))


def budget_from_terms(
    full: SpanTerms, low: list[SpanTerms], n: int, ensemble: str = "xz"
) -> dict[str, dict[str, np.ndarray | float]]:
    """Mean budget terms for the flat and iid priors.

    Returns:
        ``{"flat" | "iid": {"circuit", "readout", "r2", "r2_full"}}`` with
        ``readout`` and ``r2`` arrays over the entries of ``low``.
    """
    count, total = visible_total(n, ensemble)
    out: dict[str, dict[str, np.ndarray | float]] = {}
    for prior, f_full, f_low, norm in (
        ("flat", float(full.rank), [float(s.rank) for s in low], float(count)),
        ("iid", full.wtrace, [s.wtrace for s in low], total),
    ):
        r2 = np.array(f_low) / norm
        r2_full = f_full / norm
        out[prior] = {
            "circuit": 1.0 - r2_full,
            "readout": r2_full - r2,
            "r2": r2,
            "r2_full": r2_full,
        }
    return out
