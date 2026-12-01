"""Order-2 readouts resolved in the spatial distance of the pairs (issue #396).

The ridge sees the single bits ``s_b`` of the record and some of the pairs
``s_b s_c``. A bit ``b`` has a site ``x_b`` (and a time, ignored here); the
distance of a pair is

- ``periodic``: ``min(|x_b - x_c|, N - |x_b - x_c|)`` (ring of #337);
- ``open``: ``|x_b - x_c|`` (open chain of ``fourier_framework``).

Distance 0 is a pair of two bits of the same site at different times. Two
families of feature sets are built from the singles and the pairs:

- ``shell(l)``: the singles and the pairs at distance exactly ``l``
  (method A: what the pairs of range ``l`` add to order 1);
- ``cut(r)``: the singles and the pairs at distance at most ``r``
  (method B: a spatial cut-off).

``record="final"`` keeps only the final readout (``N`` bits, ``N`` pairs per
distance on a ring); ``record="full"`` keeps every bit.

For Clifford circuits (:class:`QELM.evaluation.clifford_ridge.CliffordQELM`)
each parity is one Pauli string or zero, so the span of a feature set is
the set of the visible strings it produces, and the flat/iid ``R^2`` are a
count and a ``2^{-|g|}``-weighted count (:func:`clifford_shell_cut`). The
strings come from the GF(2) maps of
:func:`QELM.evaluation.readout_locality.parity_linear_maps`: a pair ``{b, c}``
is alive iff columns ``b`` and ``c`` of ``A`` are equal, and its string is
``B_b + B_c``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import low_order_readout as lo
from QELM.evaluation import r2_budget as rb
from QELM.evaluation import readout_locality as rl
from QELM.evaluation.clifford_ridge import CliffordQELM, bit_times

RECORDS = ("full", "final")


def site_distance(a: np.ndarray, b: np.ndarray, n: int, boundary: str) -> np.ndarray:
    """Distance of sites ``a`` and ``b`` on a ring or an open chain."""
    d = np.abs(np.asarray(a) - np.asarray(b))
    if boundary == "periodic":
        return np.minimum(d, n - d)
    if boundary == "open":
        return d
    raise ValueError(f"unknown boundary {boundary!r}")


def max_distance(n: int, boundary: str) -> int:
    """Largest distance between two sites."""
    return n // 2 if boundary == "periodic" else n - 1


def pair_index(sites: np.ndarray, n: int, boundary: str) -> tuple[np.ndarray, ...]:
    """All pairs ``b < c`` of bits and their distances.

    Returns:
        ``(b, c, dist)``, three ``(n_pairs,)`` integer arrays.
    """
    b, c = np.triu_indices(len(sites), k=1)
    return b, c, site_distance(sites[b], sites[c], n, boundary)


@dataclass(frozen=True)
class ShellCut:
    """Flat and iid ``R^2`` of the shell and cut feature sets of one circuit.

    Each array has one entry per distance ``l = 0 .. l_max``; the scalars
    are the singles alone, every pair (order ``<= 2``) and the full record.
    Flat: number of visible strings over ``3^N - 1``; iid: sum of
    ``2^{-|g|}`` over ``2^N - 1``.
    """

    shell_flat: np.ndarray
    shell_iid: np.ndarray
    cut_flat: np.ndarray
    cut_iid: np.ndarray
    single: tuple[float, float]
    order2: tuple[float, float]
    full: tuple[float, float]


def _keys(b_map: np.ndarray) -> np.ndarray:
    """Integer key ``sum_i x_i 2^i + z_i 2^{N + i}`` of each column."""
    weights = (1 << np.arange(b_map.shape[0], dtype=np.int64))[:, None]
    return np.asarray((b_map.astype(np.int64) * weights).sum(axis=0))


def _visible_weights(keys: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Unique visible keys and their iid weights ``2^{-|g|}``."""
    keys = np.unique(keys)
    mask = (1 << n) - 1
    x, z = keys & mask, keys >> n
    keep = (keys != 0) & ((x & z) == 0)
    keys = keys[keep]
    support = np.array([bin(int(v)).count("1") for v in (x | z)[keep]], dtype=float)
    return keys, 0.5**support


def _r2(keys: np.ndarray, n: int) -> tuple[float, float]:
    vis, w = _visible_weights(keys, n)
    return vis.size / (3.0**n - 1), float(w.sum()) / (2.0**n - 1)


def span_keys(a_map: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Keys of every string ``B S`` with ``A S = 0`` (all alive parities).

    The image of ``ker A`` is a group; it is listed by XOR closure of the
    images of a kernel basis, so its size (at most ``4^N``) sets the cost.
    """
    if a_map.shape[0] == 0:
        basis = np.eye(keys.size, dtype=bool)
    else:
        basis = rl.nullspace_gf2(a_map)
    gens = set()
    for v in basis:
        g = int(np.bitwise_xor.reduce(keys[v])) if v.any() else 0
        if g:
            gens.add(g)
    group = {0}
    for g in gens:
        if g not in group:
            group |= {h ^ g for h in group}
    return np.fromiter(group, dtype=np.int64)


def clifford_shell_cut(
    circuit: CliffordQELM, record: str = "full", full: bool = True
) -> ShellCut:
    """Exact shell and cut ``R^2`` of a Clifford circuit (periodic distance).

    With ``full=False`` and ``record="full"`` the full-record term (a
    ``4^N`` dynamic programme, the slow part at ``N = 12``) is skipped and
    set to ``nan``; it is the share of ``G`` already stored by ``run.py``.
    """
    if record not in RECORDS:
        raise ValueError(f"unknown record {record!r}")
    n = circuit.N
    a_map, b_map = rl.parity_linear_maps(circuit)
    steps, sites = bit_times(circuit)
    keep = np.ones(steps.size, dtype=bool) if record == "full" else steps == circuit.T
    idx = np.flatnonzero(keep)
    a_sub, keys_all = a_map[:, idx], _keys(b_map)[idx]
    sites = sites[idx]
    # Singles: alive iff the column of A is zero.
    alive1 = ~a_sub.any(axis=0)
    single_keys = keys_all[alive1]
    # Pairs: alive iff the two columns of A are equal.
    b, c, dist = pair_index(sites, n, "periodic")
    if a_sub.shape[0]:
        packed = np.packbits(a_sub, axis=0).T  # (bits, bytes)
        col = np.unique(packed, axis=0, return_inverse=True)[1].ravel()
        alive2 = col[b] == col[c]
    else:
        alive2 = np.ones(b.size, dtype=bool)
    pair_keys = keys_all[b] ^ keys_all[c]
    l_max = max_distance(n, "periodic")
    shell = np.zeros((2, l_max + 1))
    cut = np.zeros((2, l_max + 1))
    for ell in range(l_max + 1):
        at = alive2 & (dist == ell)
        upto = alive2 & (dist <= ell)
        shell[:, ell] = _r2(np.concatenate([single_keys, pair_keys[at]]), n)
        cut[:, ell] = _r2(np.concatenate([single_keys, pair_keys[upto]]), n)
    order2 = _r2(np.concatenate([single_keys, pair_keys[alive2]]), n)
    full_r2: tuple[float, float]
    if record == "full" and not full:
        full_r2 = (np.nan, np.nan)
    elif record == "full":
        w = rl.min_parity_weights(circuit)
        vis = rl.visible_codes(n) & (w < rl.INF)
        size = rl.string_weights(n)[vis]
        full_r2 = (
            float(vis.sum()) / (3.0**n - 1),
            float((0.5**size).sum()) / (2.0**n - 1),
        )
    else:
        full_r2 = _r2(span_keys(a_sub, keys_all), n)
    return ShellCut(
        shell_flat=shell[0],
        shell_iid=shell[1],
        cut_flat=cut[0],
        cut_iid=cut[1],
        single=_r2(single_keys, n),
        order2=order2,
        full=full_r2,
    )


def ff_bit_sites(circuit: ff.Circuit) -> tuple[np.ndarray, np.ndarray]:
    """Step (``T`` for the final readout) and site of every bit, in the order
    of :func:`QELM.evaluation.fourier_framework.enumerate_records`."""
    steps, sites = np.nonzero(np.asarray(circuit.mask, dtype=bool))
    n, t_steps = circuit.n, len(circuit.gates)
    return (
        np.concatenate([steps, np.full(n, t_steps)]),
        np.concatenate([sites, np.arange(n)]),
    )


def dense_shell_cut(
    circuit: ff.Circuit,
    record: str = "full",
    boundary: str = "open",
    ensemble: str = "xz",
) -> ShellCut:
    """Shell and cut ``R^2`` of any circuit of ``fourier_framework`` (Haar).

    Spans of the parity rows of :func:`low_order_readout.parity_rows`, flat
    ``R^2 = rank / (3^N - 1)`` and iid ``R^2 = sum_a w_a [Pi]_aa / sum w``.
    The full term is :func:`r2_budget.effect_basis` for ``record="full"``,
    and the ``2^N`` parities of the final bits for ``record="final"`` (the
    mid-circuit measurements then only dephase).
    """
    if record not in RECORDS:
        raise ValueError(f"unknown record {record!r}")
    n = circuit.n
    w = ff.input_weights(n, ensemble)
    count, total = lo.visible_total(n, ensemble)
    steps, sites = ff_bit_sites(circuit)
    idx = np.flatnonzero(steps == len(circuit.gates)) if record == "final" else None
    if idx is None:
        idx = np.arange(steps.size)
    singles: list[tuple[int, ...]] = [(int(b),) for b in idx]
    bb, cc, dist = pair_index(sites[idx], n, boundary)
    pairs: list[tuple[int, ...]] = [
        (int(idx[b]), int(idx[c])) for b, c in zip(bb, cc, strict=True)
    ]
    rows = lo.parity_rows(circuit, singles + pairs)
    r1, r2 = rows[: len(singles)], rows[len(singles) :]

    def terms(sel: np.ndarray) -> tuple[float, float]:
        t = lo.span_terms(np.concatenate([r1, r2[sel]]), w)
        return t.rank / count, t.wtrace / total

    l_max = max_distance(n, boundary)
    shell = np.array([terms(dist == ell) for ell in range(l_max + 1)]).T
    cut = np.array([terms(dist <= ell) for ell in range(l_max + 1)]).T
    if record == "full":
        tf = lo.span_terms(rb.effect_basis(circuit), w)
    else:
        all_sets = [
            tuple(int(idx[i]) for i in range(n) if (m >> i) & 1) for m in range(1, 2**n)
        ]
        tf = lo.span_terms(lo.parity_rows(circuit, all_sets), w)
    return ShellCut(
        shell_flat=shell[0],
        shell_iid=shell[1],
        cut_flat=cut[0],
        cut_iid=cut[1],
        single=terms(np.zeros(dist.size, dtype=bool)),
        order2=terms(np.ones(dist.size, dtype=bool)),
        full=(tf.rank / count, tf.wtrace / total),
    )


# ---------------------------------------------------------------------------
# Single-string targets confined in the measurement basis (issue #397)
# ---------------------------------------------------------------------------


def _xor_basis(vectors: list[int]) -> dict[int, int]:
    """Linear basis over GF(2) of integer bit vectors, keyed by leading bit."""
    basis: dict[int, int] = {}
    for v in vectors:
        while v:
            top = v.bit_length() - 1
            if top not in basis:
                basis[top] = v
                break
            v ^= basis[top]
    return basis


def _reduces(v: int, basis: dict[int, int]) -> bool:
    while v:
        top = v.bit_length() - 1
        if top not in basis:
            return False
        v ^= basis[top]
    return True


def in_effect_group(
    a_map: np.ndarray, keys: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Whether each target string is ``B S`` for some ``S`` with ``A S = 0``.

    Columns of ``[B; A]`` packed as integers (``B`` part = the string key in
    the low bits, ``A`` part above it); a target is in the group iff
    ``(key, 0)`` is in their GF(2) column span.
    """
    shift = int(
        max(int(keys.max()) if keys.size else 0, int(targets.max())).bit_length()
    )
    cols = []
    for j in range(keys.size):
        hi = 0
        for i in np.flatnonzero(a_map[:, j]):
            hi |= 1 << int(i)
        cols.append(int(keys[j]) | (hi << shift))
    basis = _xor_basis(cols)
    return np.array([_reduces(int(t), basis) for t in targets])


def z_targets(n: int, boundary: str) -> tuple[np.ndarray, np.ndarray]:
    """Keys ``[x | z]`` of ``Z_i`` (``N``) and ``Z_i Z_{i+1}`` (ring: ``N``;
    chain: ``N - 1``), in that order, and the support of each."""
    singles = [1 << (n + i) for i in range(n)]
    last = n if boundary == "periodic" else n - 1
    pairs = [(1 << (n + i)) | (1 << (n + (i + 1) % n)) for i in range(last)]
    keys = np.array(singles + pairs, dtype=np.int64)
    return keys, np.array([1] * len(singles) + [2] * len(pairs))


def clifford_targets(
    circuit: CliffordQELM, targets: np.ndarray, record: str = "full"
) -> np.ndarray:
    """``R^2`` (0 or 1) of single-string targets for each readout.

    Returns:
        ``(n_targets, 3 + l_max + 1)`` float array: columns ``full``
        (the target is in ``G``), ``single`` (order 1), ``order2``, then
        ``cut(r)`` for ``r = 0 .. l_max`` (singles + pairs at periodic
        distance ``<= r``).
    """
    if record not in RECORDS:
        raise ValueError(f"unknown record {record!r}")
    n = circuit.N
    a_map, b_map = rl.parity_linear_maps(circuit)
    steps, sites = bit_times(circuit)
    keep = np.ones(steps.size, dtype=bool) if record == "full" else steps == circuit.T
    idx = np.flatnonzero(keep)
    a_sub, keys_all = a_map[:, idx], _keys(b_map)[idx]
    sites = sites[idx]
    alive1 = ~a_sub.any(axis=0)
    b, c, dist = pair_index(sites, n, "periodic")
    if a_sub.shape[0]:
        packed = np.packbits(a_sub, axis=0).T
        col = np.unique(packed, axis=0, return_inverse=True)[1].ravel()
        alive2 = col[b] == col[c]
    else:
        alive2 = np.ones(b.size, dtype=bool)
    pair_keys = keys_all[b] ^ keys_all[c]
    l_max = max_distance(n, "periodic")
    out = np.zeros((targets.size, 3 + l_max + 1))
    one = np.isin(targets, keys_all[alive1])
    out[:, 0] = in_effect_group(a_sub, keys_all, targets)
    out[:, 1] = one
    out[:, 2] = one | np.isin(targets, pair_keys[alive2])
    for r in range(l_max + 1):
        near = pair_keys[alive2 & (dist <= r)]
        out[:, 3 + r] = one | np.isin(targets, near)
    return out


def code_index(n: int, key: int) -> int:
    """Index in ``pauli_codes`` order (site 0 most significant, ``Z = 3``,
    ``X = 1``, ``Y = 2``) of the string with key ``[x | z]``."""
    idx = 0
    for i in range(n):
        x, z = (key >> i) & 1, (key >> (n + i)) & 1
        idx = 4 * idx + {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(x, z)]
    return idx


def dense_targets(
    circuit: ff.Circuit,
    targets: np.ndarray,
    record: str = "full",
    boundary: str = "open",
    ensemble: str = "xz",
) -> np.ndarray:
    """``R^2 = [Pi]_aa`` of single-string targets ``a`` for each readout.

    Same columns as :func:`clifford_targets`; values in ``[0, 1]`` (a Haar
    span is not spanned by strings).
    """
    if record not in RECORDS:
        raise ValueError(f"unknown record {record!r}")
    n = circuit.n
    w = ff.input_weights(n, ensemble)
    keep = w > 0
    keep[0] = False
    position = np.cumsum(keep) - 1  # index among the visible strings
    tpos = np.array([position[code_index(n, int(t))] for t in targets])
    steps, sites = ff_bit_sites(circuit)
    idx = np.arange(steps.size)
    if record == "final":
        idx = np.flatnonzero(steps == len(circuit.gates))
    singles: list[tuple[int, ...]] = [(int(b),) for b in idx]
    bb, cc, dist = pair_index(sites[idx], n, boundary)
    pairs: list[tuple[int, ...]] = [
        (int(idx[b]), int(idx[c])) for b, c in zip(bb, cc, strict=True)
    ]
    rows = lo.parity_rows(circuit, singles + pairs)
    r1, r2 = rows[: len(singles)], rows[len(singles) :]

    def diag(sel: np.ndarray) -> np.ndarray:
        return lo.projector_diagonal(np.concatenate([r1, r2[sel]]), w)[tpos]

    l_max = max_distance(n, boundary)
    out = np.zeros((targets.size, 3 + l_max + 1))
    if record == "full":
        full_rows = rb.effect_basis(circuit)
    else:
        all_sets = [
            tuple(int(idx[i]) for i in range(n) if (m >> i) & 1) for m in range(1, 2**n)
        ]
        full_rows = lo.parity_rows(circuit, all_sets)
    out[:, 0] = lo.projector_diagonal(full_rows, w)[tpos]
    out[:, 1] = diag(np.zeros(dist.size, dtype=bool))
    out[:, 2] = diag(np.ones(dist.size, dtype=bool))
    for r in range(l_max + 1):
        out[:, 3 + r] = diag(dist <= r)
    return out
