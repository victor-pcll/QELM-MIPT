"""Readout of range ``r`` of the Clifford effect without final readout (#402).

Circuit and conventions of :mod:`QELM.evaluation.no_readout` and
:mod:`QELM.evaluation.weight_spectrum` (#392): periodic brickwork of random
two-qubit Cliffords, a ``Z`` measurement of each site with probability ``p``
after every half-layer, no final readout, one reference (input) qubit per
site in a Bell pair with it at ``t = 0``.

**What a readout of range r reads.** The mean of the parity of a set ``S`` of
record bits is ``Tr[rho O_S]``, with ``O_S = B S`` (one Pauli string on the
inputs) if ``S`` is alive (``A S = 0``) and zero otherwise
(:mod:`QELM.evaluation.readout_locality`). A window ``W`` is a set of ``r``
consecutive sites (periodic); its features are all the parities of the bits
measured on ``W`` (any time). They read the strings

    G_W = { B S : A S = 0, S made of bits measured on W },

and a ridge on the features of all windows of length ``r`` reads

    G_r = sum_{|W| = r} G_W.

With a population ridge (``lambda -> 0+``, infinitely many inputs) and the
flat prior on the ``4^N - 1`` non-identity input strings, every string of
``G_r`` is read exactly and every other string not at all, so

    R2_flat(r) = (2^{dim G_r} - 1) / (4^N - 1),
    c(r) = dim G_r / N = log2(1 + (4^N - 1) R2_flat(r)) / N.

``G_N = G``, the group of the effect, and ``c(N) = 1 - Delta / N``.

**How G_W is computed.** Backwards in time, with a generating set of the
strings of the alive sets of the later bits of ``W`` (at most about ``2 N``
strings, stored as Pauli codes ``x + 2 z`` per site, so that a product is a
XOR of codes):

- a measurement of site ``k`` dephases: the strings with ``x_k = 1`` are
  combined so that they cancel (one is used as pivot and dropped), whether
  or not the bit is in ``W``;
- if the site is in ``W``, its bit is recorded and adds ``Z_k``;
- a gate conjugates every string (``U^dagger P U``).

At ``t = 0`` the strings span ``G_W`` (system string = reference string up to
sign, Bell pairs). All windows are propagated together.

**The prediction of #392.** If a readout of range ``r`` reads exactly the
generators of length ``<= r`` in the clipped gauge, then

    c(r) = sum_{ell <= r} rho(ell) = k(r) - k(r - 1),

with ``k(ell)`` the rank of ``G`` inside an interval of ``ell`` sites,
averaged over the starts (:func:`QELM.evaluation.weight_spectrum.interval_ranks`).
Between the two sits an exact quantity, the span ``G^in_r`` of the elements
of ``G`` supported in some interval of ``r`` sites
(:func:`input_local_ranks`): ``dim G^in_r / N`` tests the gauge counting,
``dim G_r`` against ``dim G^in_r`` tests the locality of the record.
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
    heisenberg_table,
)
from QELM.evaluation.no_readout import _insert
from QELM.evaluation.weight_spectrum import interval_ranks
from QELM.models.circuits.stabilizer import periodic_bonds, stabilizer_matrix


def windows(n: int, ranges: Sequence[int]) -> np.ndarray:
    """Membership of the windows, shape ``(len(ranges) * N, N)``, bool.

    Row ``i * N + u`` is the window of length ``ranges[i]`` starting at site
    ``u`` (periodic); a range ``>= N`` gives the whole chain.
    """
    out = np.zeros((len(ranges) * n, n), dtype=bool)
    for i, r in enumerate(ranges):
        if r < 1:
            raise ValueError(f"Ranges must be >= 1, got {r}.")
        for u in range(n):
            out[i * n + u, (u + np.arange(min(r, n))) % n] = True
    return out


def _reduce(code: np.ndarray) -> None:
    """Batched GF(2) row reduction, in place: the non-zero rows are independent.

    ``code`` has shape ``(n_windows, rows, N)`` (Pauli codes ``x + 2 z``, so
    the product of two strings is the XOR of their codes, up to phase); each
    window is reduced on its own.
    """
    n_win, rows, n = code.shape
    used = np.zeros((n_win, rows), dtype=bool)
    idx = np.arange(n_win)
    for col in range(2 * n):
        site, mask = col % n, np.uint8(1 + col // n)
        hit = (code[:, :, site] & mask) != 0
        cand = hit & ~used
        has = cand.any(axis=1)
        if not has.any():
            continue
        piv = np.argmax(cand, axis=1)
        flip = hit.copy()
        flip[idx, piv] = False
        flip &= has[:, None]
        w = np.flatnonzero(flip.any(axis=1))
        if w.size:
            code[w] ^= flip[w][:, :, None] * code[w, piv[w]][:, None, :]
        used[idx[has], piv[has]] = True


def _compact(code: np.ndarray, slack: int) -> np.ndarray:
    """Reduce, move the non-zero rows first and keep ``max rank + slack`` rows."""
    _reduce(code)
    nonzero = code.any(axis=2)
    order = np.argsort(~nonzero, axis=1, kind="stable")
    code = np.take_along_axis(code, order[:, :, None], axis=1)
    keep = int(nonzero.sum(axis=1).max()) + slack
    if keep > code.shape[1]:
        code = np.pad(code, ((0, 0), (0, keep - code.shape[1]), (0, 0)))
    return np.ascontiguousarray(code[:, :keep])


def _pack(code: np.ndarray) -> np.ndarray:
    """``(..., N)`` codes to ``(..., 2 n_words)`` ``uint64``: x words, then z words."""
    n = code.shape[-1]
    n_bytes = 8 * ((n + 63) // 64)
    pad = [(0, 0)] * (code.ndim - 1) + [(0, 8 * n_bytes - n)]
    parts = [
        np.packbits(np.pad(bit, pad), axis=-1, bitorder="little")
        for bit in ((code & 1).astype(np.uint8), (code >> 1).astype(np.uint8))
    ]
    return np.ascontiguousarray(np.concatenate(parts, axis=-1)).view(np.uint64)


def _unpack(words: np.ndarray, n: int) -> np.ndarray:
    """Inverse of :func:`_pack`."""
    n_words = words.shape[-1] // 2
    bits = np.unpackbits(words.view(np.uint8), axis=-1, bitorder="little")
    x = bits[..., :n]
    z = bits[..., 64 * n_words : 64 * n_words + n]
    return np.ascontiguousarray(x | (z << 1))


def _measure(
    words: np.ndarray, busy: np.ndarray, members: np.ndarray, k: int, n: int, slack: int
) -> tuple[np.ndarray, np.ndarray]:
    """Dephasing by ``Z_k`` in every window, then a fresh ``Z_k`` where recorded."""
    n_words = words.shape[-1] // 2
    word, shift = k // 64, np.uint64(k % 64)
    # Dephasing: the strings with x_k = 1 must cancel in pairs.
    hit = ((words[:, :, word] >> shift) & np.uint64(1)).astype(bool)
    w = np.flatnonzero(hit.any(axis=1))
    if w.size:
        sub = hit[w]
        piv = np.argmax(sub, axis=1)
        pivot = words[w, piv]
        words[w] ^= np.where(sub[:, :, None], pivot[:, None, :], np.uint64(0))
        busy[w, piv] = False
    # Recorded bit: a fresh Z_k in the windows that contain k.
    rec = np.flatnonzero(members[:, k])
    if rec.size == 0:
        return words, busy
    full = rec[busy[rec].all(axis=1)]
    if full.size:
        # Reduce only the full windows; grow every window if one stays full.
        code = _unpack(words[full], n)
        _reduce(code)
        nonzero = code.any(axis=2)
        order = np.argsort(~nonzero, axis=1, kind="stable")
        words[full] = _pack(np.take_along_axis(code, order[:, :, None], axis=1))
        busy[full] = np.take_along_axis(nonzero, order, axis=1)
        if busy[full].all(axis=1).any():
            words = np.pad(words, ((0, 0), (0, slack), (0, 0)))
            busy = np.pad(busy, ((0, 0), (0, slack)))
    slot = np.argmin(busy[rec], axis=1)
    words[rec, slot, n_words + word] |= np.uint64(1) << shift
    busy[rec, slot] = True
    return words, busy


def window_groups(circuit: CliffordQELM, members: np.ndarray) -> np.ndarray:
    """Generators of ``G_W`` for every window, by the backward propagation.

    Args:
        circuit: Gates and mask (no final readout is used).
        members: Window membership, shape ``(n_windows, N)``, bool.

    Returns:
        ``uint8`` array ``(n_windows, rows, N)`` of Pauli codes (0 ``I``,
        1 ``X``, 2 ``Z``, 3 ``Y``); the non-zero rows of each window are
        independent and span ``G_W``.
    """
    n, t_steps = circuit.N, circuit.T
    members = np.asarray(members, dtype=bool)
    n_win = members.shape[0]
    table = heisenberg_table().astype(np.uint8)
    slack = max(4, n // 4)
    code = np.zeros((n_win, slack, n), dtype=np.uint8)
    # Rows that may be non-zero (a row zeroed by a product stays flagged
    # until the next compaction, which only wastes room).
    busy = np.zeros((n_win, slack), dtype=bool)
    for t in reversed(range(t_steps)):
        sites = np.flatnonzero(circuit.measured[t])
        if sites.size:
            # Measurements on bit-packed rows (a product is a XOR of words).
            words = _pack(code)
            for k in sites:
                words, busy = _measure(words, busy, members, int(k), n, slack)
            code = _unpack(words, n)
        # Gates of step t, all bonds at once: U^dagger P U on every string.
        bonds = np.array(periodic_bonds(n, t))
        a, b = bonds[:, 0], bonds[:, 1]
        out = table[circuit.gates[t].astype(np.int64), 4 * code[..., a] + code[..., b]]
        code[..., a] = out >> 2
        code[..., b] = out & 3
    return _compact(code, 0)


def _as_ints(code: np.ndarray) -> list[int]:
    """Non-zero rows of ``(rows, N)`` codes as Python ints ``x + z << N``."""
    n = code.shape[-1]
    w = 1 << np.arange(n, dtype=object)
    out = []
    for row in code:
        if row.any():
            out.append(int(np.sum(w[(row & 1) != 0])) | (int(np.sum(w[row >= 2])) << n))
    return out


def group_ints(group: np.ndarray, n: int) -> list[int]:
    """``[x | z]`` boolean rows as Python ints ``x + z << N`` (bit i = site i)."""
    w = 1 << np.arange(2 * n, dtype=object)
    return [int(np.sum(w[row])) for row in np.asarray(group, dtype=bool)]


def rank_of(vectors: Sequence[int]) -> int:
    """Rank over GF(2) of Python-int vectors."""
    pivots: dict[int, int] = {}
    for v in vectors:
        _insert(pivots, v)
    return len(pivots)


def readout_ranks(code: np.ndarray, n_ranges: int) -> np.ndarray:
    """``dim G_r`` for each range: rank of the span of the ``N`` windows of length r."""
    n = code.shape[-1]
    out = np.zeros(n_ranges, dtype=np.int64)
    for i in range(n_ranges):
        vecs: list[int] = []
        for w in range(i * n, (i + 1) * n):
            vecs += _as_ints(code[w])
        out[i] = rank_of(vecs)
    return out


def input_local_ranks(group: np.ndarray, n: int) -> np.ndarray:
    """``dim G^in_r``, ``r = 0..N``: elements of ``G`` inside intervals of r sites.

    For each start ``u``, the generators are brought to echelon form with the
    sites ordered ``u + N - 1, ..., u``; a row whose pivot sits on site
    ``u + j`` is then supported in ``[u, u + j]``, and these rows span the
    elements of ``G`` inside ``[u, u + j]``. Rows are added to one global
    basis by increasing ``j``.
    """
    rows = np.asarray(group, dtype=bool)
    lengths: list[tuple[int, int]] = []
    for u in range(n):
        order = [(u + n - 1 - s) % n for s in range(n)]
        cols = [c for q in order for c in (q, n + q)]
        a = rows[:, cols].copy()
        r = 0
        for c in range(a.shape[1]):
            if r == a.shape[0]:
                break
            hit = np.flatnonzero(a[r:, c])
            if hit.size == 0:
                continue
            i = r + int(hit[0])
            a[[r, i]] = a[[i, r]]
            others = np.flatnonzero(a[:, c])
            others = others[others != r]
            a[others] ^= a[r]
            # pivot on site order[c // 2] = u + (n - 1 - c // 2): length n - c // 2
            back = np.zeros(2 * n, dtype=bool)
            back[cols] = a[r]
            lengths.append((n - c // 2, group_ints(back[None], n)[0]))
            r += 1
    lengths.sort(key=lambda item: item[0])
    out = np.zeros(n + 1, dtype=np.int64)
    pivots: dict[int, int] = {}
    j = 0
    for ell in range(1, n + 1):
        while j < len(lengths) and lengths[j][0] <= ell:
            _insert(pivots, lengths[j][1])
            j += 1
        out[ell] = len(pivots)
    return out


def predicted_ranks(k: np.ndarray) -> np.ndarray:
    """``N (k(r) - k(r - 1))`` for ``r = 0..N`` (``= N sum_{ell <= r} rho(ell)``)."""
    k = np.asarray(k, dtype=float)
    n = k.shape[-1] - 1
    out = np.zeros_like(k)
    out[..., 1:] = n * (k[..., 1:] - k[..., :-1])
    return out


def draw(n: int, t_steps: int, p: float, rng: np.random.Generator) -> CliffordQELM:
    """Circuit of :func:`QELM.evaluation.weight_spectrum.clifford_interval_sample`."""
    gates = draw_circuit(n, t_steps, rng)
    measured = rng.random((t_steps, n)) < p
    return CliffordQELM(gates=gates, measured=measured)


def effect_group(circuit: CliffordQELM, seed: int = 0) -> np.ndarray:
    """``[x | z]`` generators of ``G`` from ``stim`` (references in Bell pairs)."""
    n = circuit.N
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(
        stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
    )
    sim.do_circuit(stim.Circuit(body_program(circuit, final=False)))
    return np.asarray(_reference_group(stabilizer_matrix(sim), n))


def sample(
    n: int, p: float, t_steps: int, ranges: Sequence[int], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """One circuit: ``dim G_r``, ``dim G^in_r``, prediction and ``k(ell)``.

    Returns:
        ``readout``: ``dim G_r`` for each of ``ranges``; ``input``:
        ``dim G^in_r``, ``r = 0..N``; ``predicted``: ``N (k(r) - k(r - 1))``,
        ``r = 0..N``; ``k``: ``k(ell)``, ``ell = 0..N``; ``rank``: ``dim G``.
    """
    circuit = draw(n, t_steps, p, rng)
    group = effect_group(circuit, seed=int(rng.integers(2**31)))
    code = window_groups(circuit, windows(n, ranges))
    k = interval_ranks(group, n)
    return {
        "readout": readout_ranks(code, len(ranges)),
        "input": input_local_ranks(group, n),
        "predicted": predicted_ranks(k),
        "k": k,
        "rank": np.array(group.shape[0]),
    }
