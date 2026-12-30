"""Structure of the frame ``J`` beyond its trace: what the record reads or hides.

``J = E_m[c(m) c(m)^T]``, ``c_a(m) = Tr[e_m P_a]``, sets the single-shot score
through ``Tr J`` only. This module looks at the rest of ``J``.

**Clifford circuits.** ``J`` is the orthogonal projector on the non-identity
strings of the effect group ``G`` (#413): its eigenvectors are the strings of
``G``, the input observables that every record reads exactly. For a set ``A``
of input sites, the ``2|A|`` independent Pauli generators on ``A`` split into
three parts (all ranks over GF(2), ``r = rank G``, ``s_X = rank G_X`` the rank
of the elements of ``G`` supported on ``X``, ``Abar`` the complement):

- **read**: ``s_A``, the strings of ``G`` inside ``A`` (eigenvectors of ``J``
  supported on ``A``);
- **destroyed**: ``r - s_Abar``, the rank of ``G`` restricted to ``A``; each
  such direction anticommutes with a read string, so the back-action of the
  record erases it;
- **hidden**: ``g(A) = 2|A| - r + s_Abar - s_A``, the strings on ``A`` that
  commute with ``G`` and are not in it. They are logical operators of the
  ``Delta = N - r`` unread input qubits: unread, but kept coherently in the
  output (the circuit traces nothing out).

Globally (``A`` = all sites) the split is ``r, 2 Delta, r``. Hidden strings
supported on ``A`` exist iff ``g(A) > 0``; the smallest interval with
``g > 0`` is the contiguous distance of the code of the unread qubits
(Bravyi–Terhal counting; ``g(A) + g(Abar) = 2 Delta``). The same formula on
the stabilizers of the output state alone gives the distance on the output
side.

**Symmetric circuits.** If every gate and every measured operator commutes with
a symmetry ``P`` (a Pauli string), every effect commutes with ``P``, so
``Tr[E_m Q] = 0`` for every string ``Q`` that anticommutes with ``P``:
``J`` vanishes outside the neutral sector, Clifford or not
(:func:`charged_mass`). In the Clifford case ``G`` is neutral, and the charges
themselves commute with ``G``: each one is either read (in ``G``) or hidden,
never destroyed (:func:`charge_status`).

**Haar circuits.** ``J_ab = Tr[rho2 (P_a (x) P_b)]`` with
``rho2 = E_m[e_m (x) e_m]``: ``J`` is the second moment of the ensemble of
normalised effects. If all effects commute (one measurement basis, the
Clifford case), ``J`` lives on the ``2^N - 1`` diagonal strings of that basis
and ``PR = (Tr J)^2 / Tr J^2 <= 2^N - 1``. A participation ratio above
``2^N - 1`` therefore certifies that the records read non-commuting input
observables (:func:`commuting_pr_bound`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.clifford_ridge import CliffordQELM, body_program
from QELM.evaluation.mutual_learnability import region_rank
from QELM.evaluation.symmetric_cluster import SymmetricCircuit, step_program
from QELM.models.circuits.stabilizer import gf2_rank, stabilizer_matrix

Sites = Sequence[int] | np.ndarray


# ---------------------------------------------------------------------------
# GF(2) helpers
# ---------------------------------------------------------------------------


def subgroup_on(stab: np.ndarray, keep: Sites) -> np.ndarray:
    """Generators of the stabilizers supported on the qubits ``keep`` only.

    Args:
        stab: ``[x | z]`` bits of ``n`` independent generators of a pure
            stabilizer state of ``n`` qubits, shape ``(n, 2 n)``.
        keep: Qubits of the subsystem.

    Returns:
        ``[x | z]`` bits on ``keep`` (in the order given), shape
        ``(k, 2 |keep|)``, ``k = |keep| - S(keep)``.
    """
    stab = np.asarray(stab, dtype=bool)
    n = stab.shape[0]
    keep = [int(q) for q in keep]
    other = [q for q in range(n) if q not in set(keep)]
    oc = other + [n + q for q in other]
    kc = keep + [n + q for q in keep]
    A = np.array(stab[:, oc + kc], dtype=bool)
    rank = 0
    rows = A.shape[0]
    for col in range(len(oc)):
        piv = np.flatnonzero(A[rank:, col])
        if piv.size == 0:
            continue
        p = rank + int(piv[0])
        A[[rank, p]] = A[[p, rank]]
        others = np.flatnonzero(A[:, col])
        others = others[others != rank]
        A[others] ^= A[rank]
        rank += 1
        if rank == rows:
            break
    return np.asarray(A[rank:, len(oc) :])


def symplectic(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Commutation bits ``a_x . b_z + a_z . b_x mod 2`` (1 = anticommute).

    Args:
        a: ``(..., 2 n)`` bits.
        b: ``(2 n,)`` bits.
        n: Number of qubits.
    """
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    return (a[..., :n] @ b[n:] + a[..., n:] @ b[:n]) % 2


def in_span(group: np.ndarray, bits: np.ndarray) -> bool:
    """Whether the string ``bits`` (up to sign) belongs to ``group``."""
    group = np.asarray(group, dtype=bool)
    if group.shape[0] == 0:
        return not np.asarray(bits).any()
    return gf2_rank(np.vstack([group, bits])) == gf2_rank(group)


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Basis of ``{v : M v = 0 mod 2}``, shape ``(k, cols)``."""
    A = np.array(M, dtype=bool)
    rows, cols = A.shape
    pivots: list[int] = []
    rank = 0
    for col in range(cols):
        if rank == rows:
            break
        piv = np.flatnonzero(A[rank:, col])
        if piv.size == 0:
            continue
        p = rank + int(piv[0])
        A[[rank, p]] = A[[p, rank]]
        others = np.flatnonzero(A[:, col])
        others = others[others != rank]
        A[others] ^= A[rank]
        pivots.append(col)
        rank += 1
    free = [c for c in range(cols) if c not in set(pivots)]
    basis = np.zeros((len(free), cols), dtype=bool)
    for k, f in enumerate(free):
        basis[k, f] = True
        for i, pc in enumerate(pivots):
            basis[k, pc] = A[i, f]
    return basis


# ---------------------------------------------------------------------------
# Information budget of a region
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """Split of the ``2|A|`` Pauli generators of a region ``A``.

    Attributes:
        read: ``s_A``, read by the record (eigenvectors of ``J`` on ``A``).
        hidden: ``g(A)``, unread logical directions kept in the output.
        destroyed: ``r - s_Abar``, erased by the back-action of the record.
    """

    read: int
    hidden: int
    destroyed: int

    @property
    def total(self) -> int:
        return self.read + self.hidden + self.destroyed


def budget(group: np.ndarray, n: int, region: Sites) -> Budget:
    """Read / hidden / destroyed split of ``region`` for the group ``group``.

    Args:
        group: ``[x | z]`` independent generators of ``G``, shape ``(r, 2 n)``.
        n: Number of sites.
        region: Sites of ``A``.
    """
    group = np.asarray(group, dtype=bool)
    region = np.unique(np.asarray(region, dtype=np.int64) % n)
    comp = np.setdiff1d(np.arange(n), region)
    r = int(group.shape[0])
    s_a = region_rank(group, n, region)
    s_c = region_rank(group, n, comp) if comp.size else 0
    destroyed = r - s_c
    hidden = 2 * int(region.size) - r + s_c - s_a
    return Budget(read=s_a, hidden=hidden, destroyed=destroyed)


def hidden_strings(group: np.ndarray, n: int, region: Sites) -> np.ndarray:
    """Independent hidden strings on ``region``, modulo the read ones.

    Strings supported on ``region`` that commute with every element of ``G``,
    reduced modulo ``G_region``; their number is ``g(region)``. Returned as
    ``[x | z]`` bits on all ``n`` sites, shape ``(g, 2 n)``.
    """
    group = np.asarray(group, dtype=bool)
    region = np.unique(np.asarray(region, dtype=np.int64) % n)
    cols = np.concatenate([region, n + region])
    local = group[:, cols] if group.shape[0] else np.zeros((0, cols.size), bool)
    m = region.size
    # v commutes with row h iff h_x . v_z + h_z . v_x = 0.
    swapped = np.concatenate([local[:, m:], local[:, :m]], axis=1)
    cent = gf2_nullspace(swapped) if swapped.shape[0] else np.eye(2 * m, dtype=bool)
    comp = np.setdiff1d(np.arange(n), region)
    if group.shape[0] and comp.size:
        inside = gf2_nullspace(group[:, np.concatenate([comp, n + comp])].T)
        g_a = (inside.astype(np.int64) @ group.astype(np.int64) % 2).astype(bool)
        g_a = g_a[:, cols]
    elif group.shape[0]:
        g_a = local
    else:
        g_a = np.zeros((0, 2 * m), dtype=bool)
    chosen: list[np.ndarray] = []
    base = g_a.copy()
    r0 = gf2_rank(base) if base.shape[0] else 0
    for v in cent:
        trial = np.vstack([base, v[None]]) if base.shape[0] else v[None]
        r1 = gf2_rank(trial)
        if r1 > r0:
            base, r0 = trial, r1
            chosen.append(v)
    out = np.zeros((len(chosen), 2 * n), dtype=bool)
    for k, v in enumerate(chosen):
        out[k, cols] = v
    return out


def interval(start: int, length: int, n: int, periodic: bool) -> np.ndarray:
    """Sites ``start .. start + length - 1`` (wrapped if ``periodic``)."""
    sites = start + np.arange(length)
    if periodic:
        return sites % n
    if sites[-1] >= n:
        raise ValueError("Interval runs past the open chain.")
    return sites


def contiguous_distance(group: np.ndarray, n: int, periodic: bool = True) -> int:
    """Smallest interval length that supports a hidden (logical) string.

    ``g(A) > 0`` is monotone in ``A``, so the existence of such an interval of
    length ``l`` is monotone in ``l`` and found by bisection. Returns
    ``n + 1`` when nothing is hidden (``rank G = n``).
    """
    group = np.asarray(group, dtype=bool)
    if group.shape[0] >= n:
        return n + 1

    def exists(length: int) -> bool:
        starts = range(n) if periodic else range(n - length + 1)
        return any(
            budget(group, n, interval(s, length, n, periodic)).hidden > 0
            for s in starts
        )

    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if exists(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def read_length(group: np.ndarray, n: int, periodic: bool = True) -> int:
    """Smallest interval length that contains a read string (``s_A > 0``).

    Returns ``n + 1`` if ``G`` is trivial.
    """
    group = np.asarray(group, dtype=bool)
    if group.shape[0] == 0:
        return n + 1

    def exists(length: int) -> bool:
        starts = range(n) if periodic else range(n - length + 1)
        return any(
            region_rank(group, n, interval(s, length, n, periodic)) > 0 for s in starts
        )

    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if exists(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def mean_budget(
    group: np.ndarray, n: int, length: int, periodic: bool, starts: Sites | None = None
) -> np.ndarray:
    """Mean ``(read, hidden, destroyed) / (2 l)`` over intervals of length ``l``."""
    if starts is None:
        starts = range(n) if periodic else range(n - length + 1)
    vals = []
    for s in starts:
        b = budget(group, n, interval(int(s), length, n, periodic))
        vals.append((b.read, b.hidden, b.destroyed))
    return np.mean(np.asarray(vals, dtype=float), axis=0) / (2 * length)


# ---------------------------------------------------------------------------
# Brickwork Clifford circuits: groups of the input and of the output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Groups:
    """Stabilizer groups after the record, ``[x | z]`` rows.

    Attributes:
        inputs: ``G``, supported on the references (input side), ``(N - Delta, 2 N)``.
        outputs: Stabilizers of the output state alone, ``(N - Delta, 2 N)``.
    """

    inputs: np.ndarray
    outputs: np.ndarray


def groups_of(stab: np.ndarray, n: int) -> Groups:
    """Input and output groups from the ``2 N`` qubit tableau (system first)."""
    return Groups(
        inputs=subgroup_on(stab, range(n, 2 * n)),
        outputs=subgroup_on(stab, range(n)),
    )


def brickwork_groups(circuit: CliffordQELM, seed: int = 0) -> Groups:
    """Groups of a monitored brickwork (no final readout), input maximally mixed."""
    n = circuit.N
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(
        stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
    )
    sim.do_circuit(stim.Circuit(body_program(circuit, final=False)))
    return groups_of(stabilizer_matrix(sim), n)


def symmetric_groups(
    circuit: SymmetricCircuit, depths: Sequence[int], seed: int = 0
) -> list[Groups]:
    """Groups of the symmetric cluster circuit at each depth (one reference per site).

    Same run as :func:`QELM.evaluation.symmetric_cluster.bulk_run`: every site
    starts in a Bell pair with its reference ``N + i``.
    """
    n = circuit.n
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(
        stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
    )
    wanted = set(int(d) for d in depths)
    out = {}
    for t in range(max(wanted)):
        sim.do_circuit(stim.Circuit(step_program(circuit, t)))
        if t + 1 in wanted:
            out[t + 1] = groups_of(stabilizer_matrix(sim), n)
    return [out[int(d)] for d in depths]


# ---------------------------------------------------------------------------
# Symmetry sectors
# ---------------------------------------------------------------------------


def x_string(n: int, sites: Sites) -> np.ndarray:
    """``[x | z]`` bits of ``prod_{i in sites} X_i``."""
    out = np.zeros(2 * n, dtype=bool)
    out[np.asarray(sites, dtype=np.int64)] = True
    return out


def cluster_charges(n: int) -> dict[str, np.ndarray]:
    """``P_even``, ``P_odd`` and their product ``P_even P_odd`` on ``n`` sites."""
    even = x_string(n, range(0, n, 2))
    odd = x_string(n, range(1, n, 2))
    return {"even": even, "odd": odd, "both": even ^ odd}


def charge_status(group: np.ndarray, n: int) -> dict[str, int]:
    """For each charge: 1 if read (in ``G``), 0 if not.

    Raises:
        ValueError: If a generator of ``G`` anticommutes with a charge (the
            selection rule is violated, so the circuit is not symmetric).
    """
    group = np.asarray(group, dtype=bool)
    out = {}
    for name, q in cluster_charges(n).items():
        if group.shape[0] and symplectic(group, q, n).any():
            raise ValueError(f"G is not neutral under {name}.")
        out[name] = int(in_span(group, q))
    return out


def hidden_charge_rank(group: np.ndarray, n: int, region: Sites) -> int:
    """Rank of the ``(P_even, P_odd)`` charges carried by the hidden strings.

    0: the hidden strings of ``region`` are all neutral; 2: both charges are
    carried (each edge logical qubit of the cluster SPT carries a projective
    representation of ``Z2 x Z2``).
    """
    h = hidden_strings(group, n, region)
    if h.shape[0] == 0:
        return 0
    ch = cluster_charges(n)
    m = np.stack([symplectic(h, ch["even"], n), symplectic(h, ch["odd"], n)], axis=1)
    return gf2_rank(m.astype(bool))


def charged_mass(j: np.ndarray, n: int, charge: np.ndarray) -> float:
    """Frobenius weight of ``J`` on rows or columns of charged strings.

    Args:
        j: ``(4^N - 1, 4^N - 1)`` frame in the order of
            :func:`QELM.evaluation.fisher_anatomy.pauli_coordinates` (identity
            removed).
        n: Number of qubits.
        charge: ``[x | z]`` bits of the symmetry string.

    Returns:
        ``sum_{a or b charged} J_ab^2 / sum_ab J_ab^2``.
    """
    odd = charged_strings(n, charge)
    w = j**2
    total = float(w.sum())
    neutral = float(w[np.ix_(~odd, ~odd)].sum())
    return (total - neutral) / total if total > 0 else 0.0


def charged_strings(n: int, charge: np.ndarray) -> np.ndarray:
    """Boolean mask of the non-identity strings that anticommute with ``charge``.

    Strings are indexed by base-4 digits ``I, X, Y, Z = 0..3``, qubit 0 the
    most significant digit (the convention of ``pauli_coordinates``).
    """
    digits = (np.arange(4**n)[:, None] // 4 ** np.arange(n - 1, -1, -1)) % 4
    x = (digits == 1) | (digits == 2)
    z = (digits == 2) | (digits == 3)
    bits = np.concatenate([x, z], axis=1)
    return np.asarray(symplectic(bits, charge, n)[1:], dtype=bool)


# ---------------------------------------------------------------------------
# Haar: spectral shape
# ---------------------------------------------------------------------------


def commuting_pr_bound(n: int) -> int:
    """Largest ``PR`` of ``J`` when all effects commute: ``2^N - 1``."""
    return 2**n - 1


def spectral_shape(mu: np.ndarray) -> dict[str, float]:
    """Shape of a spectrum ``mu`` beyond its trace.

    Returns:
        ``tr``, ``pr = (sum mu)^2 / sum mu^2``, ``h1 = exp(H(mu / sum mu))``
        (Shannon participation number) and ``core``, the number of eigenvalues
        above ``1 - 1e-6`` (observables read exactly by every record).
    """
    mu = np.clip(np.asarray(mu, dtype=float), 0.0, None)
    tr = float(mu.sum())
    if tr <= 0:
        return {"tr": 0.0, "pr": 0.0, "h1": 0.0, "core": 0.0}
    q = mu[mu > 0] / tr
    return {
        "tr": tr,
        "pr": tr**2 / float((mu**2).sum()),
        "h1": float(np.exp(-(q * np.log(q)).sum())),
        "core": float((mu > 1 - 1e-6).sum()),
    }
