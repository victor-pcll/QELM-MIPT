"""Product encoding followed by an unmonitored pre-scrambling block (#453).

The product (uniform Bloch / dense angle) encoding of #434 does not see the
bulk transition: with the encoding weights ``w_a = 3^-|a|`` (sphere) or
``2^-|a|`` (XZ circle) the one-shot ``R^2`` is dominated by low-weight Pauli
strings. Here a block ``V`` of ``depth`` half-layers of the periodic
brickwork, **without measurement** (the scrambled initial state of Gullans &
Huse, PRX 10, 041020, 2020), acts on the encoded product state before the
monitored circuit of :mod:`QELM.evaluation.product_encoding`. The effect of
record ``m`` becomes ``V^dagger E_m V``, so

    c_a^V(m) = Tr[V^dagger rho_m V P_a],      rho_m = E_m / Tr E_m,

and the one-shot ``R^2`` of #434 is unchanged in form,
``R^2_1 = sum_k a_k W_k^V`` (:func:`~QELM.evaluation.product_encoding.r2_coefficients`).

**2-design limit (exact).** If ``V`` is drawn from a unitary 2-design,
``E_V[(c_a^V)^2] = W(m) / (4^N - 1)`` for every ``a != I``, with
``W(m) = 2^N Tr rho_m^2 - 1`` (``V`` does not change the purity). The
normalised score ``Y = R^2 / R^2_pure`` of every encoding and prior is then
``E_m[W] / (2^N - 1)``: the isotropic reference of #407/#418 (the record
purity), whatever the encoding. For one record and one ``V`` we write

    sum_{a != I} u^|a| (c_a^V)^2 = W(m) * t_u(m),     t_u = E_{a ~ (c^V)^2}[u^|a|],

and ``t_u / t_u^design`` (``t_u^design = ((1 + 3u)^N - 1) / (4^N - 1)``) is
the **tail ratio**: 1 for a 2-design, and the only place where the drawn
``V`` and the encoding enter. ``u = 1/9`` is the uniform-Bloch ``iid``
target, ``u = 1/3`` the ``flat`` one.

Two simulations:

- :func:`haar_prescrambled_sample`: exact effects for ``N <= 12`` (Haar
  monitored circuit of #392/#407, ``V`` of Haar or Clifford gates), the
  full weight/span spectrum of ``V^dagger rho_m V``;
- :func:`clifford_prescrambled_sample`: Clifford monitored circuit and
  Clifford ``V`` on the Choi state (``N`` reference qubits), ``stim``
  tableau, any ``N``. ``rho_m`` is then ``Pi_S / 2^(N - r)`` for a stabilizer
  group ``S`` of rank ``r`` on the references: ``W = 2^r - 1`` and
  ``(c_a)^2 = 1`` on ``S \\ {I}``, 0 elsewhere, so ``t_u`` is the mean of
  ``u^|g|`` over ``g`` uniform in ``S \\ {I}``. It is enumerated exactly for
  ``r <= exact_rank`` and sampled otherwise (histogram of weights).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.haar_mipt import apply_pair, evolve_kraus
from QELM.evaluation.product_encoding import weight_span_spectrum
from QELM.models.circuits.clifford import random_clifford_gate
from QELM.models.circuits.haar import haar_gate
from QELM.models.circuits.stabilizer import clifford_gate_programs, periodic_bonds

V_GATES = ("haar", "clifford")

Gate = tuple[int, int, np.ndarray]


# ---------------------------------------------------------------------------
# Pre-scrambling block V (dense, Haar or Clifford gates)
# ---------------------------------------------------------------------------


def brickwork_gates(
    n: int, depth: int, rng: np.random.Generator, gates: str = "haar"
) -> list[Gate]:
    """Gates of ``depth`` half-layers of the periodic brickwork, in time order.

    Half-layer ``t`` acts on the bonds of :func:`periodic_bonds` ``(n, t)``.

    Args:
        n: Number of qubits, even.
        depth: Number of half-layers (0 gives the identity).
        rng: Random generator.
        gates: ``"haar"`` or ``"clifford"`` two-qubit gates.

    Returns:
        ``(a, b, gate)`` with ``gate`` a ``4 x 4`` unitary in ``|q_a q_b>``.
    """
    if gates not in V_GATES:
        raise ValueError(f"unknown gates {gates!r}")
    draw = haar_gate if gates == "haar" else random_clifford_gate
    return [(a, b, draw(rng)) for t in range(depth) for a, b in periodic_bonds(n, t)]


def dense_unitary(n: int, gates: Sequence[Gate]) -> np.ndarray:
    """``V`` as a ``2^n x 2^n`` matrix (qubit 0 the most significant bit)."""
    v = np.eye(2**n, dtype=complex)
    for a, b, g in gates:
        v = apply_pair(v.T, n, a, b, g).T  # columns are the images of the basis
    return v


def conjugate_effect(e: np.ndarray, n: int, gates: Sequence[Gate]) -> np.ndarray:
    """``V^dagger e V`` for ``V`` the product of ``gates`` (first gate first).

    Costs two batched two-qubit products per gate, not a dense ``V``.
    """
    out = np.array(e, dtype=complex)
    for a, b, g in reversed(gates):
        # E g (rows batched), then g^dagger (E g) = ((E g)^dagger g)^dagger
        out = apply_pair(out, n, a, b, g.T)
        out = apply_pair(out.conj().T, n, a, b, g.T).conj().T
    return out


def right_multiply(m: np.ndarray, n: int, gates: Sequence[Gate]) -> np.ndarray:
    """``m V`` for ``V`` the product of ``gates`` (first gate first), rows batched."""
    out = np.ascontiguousarray(m)
    for a, b, g in reversed(gates):
        out = apply_pair(out, n, a, b, g.T)
    return out


def design_tail(n: int, u: float) -> float:
    """``t_u`` of a 2-design: mean of ``u^|a|`` over the ``4^n - 1`` strings."""
    return float(((1.0 + 3.0 * u) ** n - 1.0) / (4.0**n - 1.0))


def haar_prescrambled_sample(
    n: int,
    p: float,
    t_monitored: int,
    v_gates: Sequence[Gate],
    rng: np.random.Generator,
) -> np.ndarray:
    """One Haar monitored circuit after a fixed block ``V``: weight spectrum.

    The monitored part (gates, measured sites, Born record) uses ``rng``
    exactly as :func:`QELM.evaluation.product_encoding.haar_product_sample`,
    so the same seed gives the same ``rho_m`` with and without ``V``. The Born
    record is that of the maximally mixed input, which ``V`` leaves
    unchanged.

    Args:
        n: Number of qubits, even, at least 4.
        p: Measurement probability per site and half-layer.
        t_monitored: Monitored half-layers (``4N`` in #392/#407).
        v_gates: The block ``V`` (:func:`brickwork_gates`), applied first.
        rng: Random generator of the monitored circuit.

    Returns:
        ``(N + 2, N + 1)``: rows ``0..N`` are ``ws[k, s]`` of
        :func:`weight_span_spectrum` for ``V^dagger rho_m V``, row ``N + 1`` the
        ``Y``-free sums ``xz[k]``.
    """
    if n < 4 or n % 2:
        raise ValueError(f"n must be even and >= 4, got {n}.")
    out = np.zeros((n + 2, n + 1))
    for _, k, _ in evolve_kraus(n, p, (t_monitored,), rng):
        m = k[np.flatnonzero(np.any(k != 0, axis=1))]
        m = right_multiply(m, n, v_gates)  # K V: E_V = V^dagger E V
        e = m.conj().T @ m
        e /= np.trace(e).real
        ws, xz = weight_span_spectrum(e, n)
        out[: n + 1] = ws
        out[n + 1] = xz
    return out


# ---------------------------------------------------------------------------
# Clifford: Choi state, stabilizer group of the records on the references
# ---------------------------------------------------------------------------


def draw_clifford_history(
    n: int,
    p: float,
    t_monitored: int,
    v_depth: int,
    rng: np.random.Generator,
    v_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Gates and measured sites of ``V`` followed by the monitored circuit.

    Args:
        n: Number of system qubits, even.
        p: Measurement probability per site and half-layer.
        t_monitored: Monitored half-layers.
        v_depth: Unmeasured half-layers of ``V`` (the first rows).
        rng: Random generator.
        v_indices: Gates of a fixed ``V``, shape ``(v_depth, n // 2)``, indices
            in :func:`clifford_gate_programs`; ``None`` draws a fresh ``V``.

    Returns:
        ``(gates, measured)``: shapes ``(v_depth + t_monitored, n // 2)`` and
        ``(v_depth + t_monitored, n)``; half-layer ``t`` acts on the bonds of
        :func:`periodic_bonds` ``(n, t)``, then measures ``measured[t]``.
    """
    count = len(clifford_gate_programs())
    if v_indices is None:
        v_indices = rng.integers(count, size=(v_depth, n // 2))
    v_indices = np.asarray(v_indices).reshape(v_depth, n // 2)
    gates = np.empty((v_depth + t_monitored, n // 2), dtype=np.int64)
    measured = np.zeros((v_depth + t_monitored, n), dtype=bool)
    gates[:v_depth] = v_indices
    for t in range(t_monitored):
        gates[v_depth + t] = rng.integers(count, size=n // 2)
        measured[v_depth + t] = rng.random(n) < p
    return gates, measured


def choi_group(
    gates: np.ndarray, measured: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run a history on the Choi state; group of ``rho_m`` on the references.

    Qubits ``0..n-1`` are the system, ``n..2n-1`` the references, in Bell
    pairs ``(j, n + j)``. Outcomes follow the Born rule (``stim``, ``seed``).
    The references then hold ``rho_m^T`` (``rho_m = E_m / Tr E_m``), whose
    Pauli weights are those of ``rho_m``.

    Returns:
        ``(gens, record)``: boolean ``(r, 2n)`` ``[x | z]`` bits on the
        references of ``r`` independent generators of the subgroup supported
        on the references; the measurement outcomes in time order.
    """
    programs = clifford_gate_programs()
    n = measured.shape[1]
    lines = [f"H {j}\nCX {j} {n + j}" for j in range(n)]
    for t in range(measured.shape[0]):
        for g, (a, b) in zip(gates[t], periodic_bonds(n, t), strict=True):
            lines.append(programs[int(g)].format(a=a, b=b))
        sites = np.flatnonzero(measured[t])
        if sites.size:
            lines.append("M " + " ".join(str(int(s)) for s in sites))
    sim = stim.TableauSimulator(seed=seed)
    sim.set_num_qubits(2 * n)
    sim.do_circuit(stim.Circuit("\n".join(lines)))
    tab = sim.current_inverse_tableau().inverse()
    _, _, z2x, z2z, _, _ = tab.to_numpy()
    record = np.array(sim.current_measurement_record(), dtype=bool)
    return reference_subgroup(z2x, z2z, n), record


def reference_subgroup(x: np.ndarray, z: np.ndarray, n: int) -> np.ndarray:
    """Generators of the subgroup acting trivially on the system qubits.

    Gaussian elimination over GF(2) on the system columns of the ``2n``
    stabilizer generators; the rows left with no system bit span the group.

    Args:
        x, z: ``(2n, 2n)`` X and Z bits of the generators of a pure state.
        n: Number of system qubits (the first ``n``).

    Returns:
        ``(r, 2n)`` boolean ``[x | z]`` bits on the ``n`` references.
    """
    sys_cols = np.concatenate([x[:, :n], z[:, :n]], axis=1).astype(bool)
    ref_cols = np.concatenate([x[:, n:], z[:, n:]], axis=1).astype(bool)
    a = np.concatenate([sys_cols, ref_cols], axis=1)
    rank = 0
    for col in range(2 * n):
        piv = np.flatnonzero(a[rank:, col])
        if piv.size == 0:
            continue
        pr = rank + int(piv[0])
        a[[rank, pr]] = a[[pr, rank]]
        others = np.flatnonzero(a[:, col])
        others = others[others != rank]
        a[others] ^= a[rank]
        rank += 1
    return a[rank:, 2 * n :]


def pauli_weights(rows: np.ndarray, n: int) -> np.ndarray:
    """Weights of Pauli strings given by ``[x | z]`` bits, shape ``(..., 2n)``."""
    return np.count_nonzero(rows[..., :n] | rows[..., n:], axis=-1)


def group_weight_histogram(
    gens: np.ndarray,
    n: int,
    rng: np.random.Generator,
    samples: int = 4096,
    exact_rank: int = 14,
) -> tuple[np.ndarray, bool]:
    """Distribution of ``|g|`` for ``g`` uniform in ``S \\ {I}``.

    Args:
        gens: ``(r, 2n)`` independent generators of ``S``.
        n: Number of qubits.
        rng: Random generator (sampling only).
        samples: Number of draws when ``r > exact_rank``.
        exact_rank: Enumerate all ``2^r - 1`` elements up to this rank.

    Returns:
        ``(hist, exact)``: ``hist[k]`` the fraction of elements (or of draws)
        of weight ``k``, length ``n + 1``; ``exact`` whether enumerated. All
        zeros for ``r = 0``.
    """
    r = gens.shape[0]
    hist = np.zeros(n + 1)
    if r == 0:
        return hist, True
    g8 = gens.astype(np.uint8)
    if r <= exact_rank:
        coeffs = (np.arange(1, 2**r)[:, None] >> np.arange(r)[None, :]) & 1
        exact = True
    else:
        coeffs = rng.integers(0, 2, size=(samples, r))
        zero = ~coeffs.any(axis=1)
        while zero.any():  # redraw the identity: uniform on S \ {I}
            coeffs[zero] = rng.integers(0, 2, size=(int(zero.sum()), r))
            zero = ~coeffs.any(axis=1)
        exact = False
    elems = (coeffs.astype(np.uint8) @ g8) & 1
    w = pauli_weights(elems.astype(bool), n)
    hist += np.bincount(w, minlength=n + 1)
    return hist / hist.sum(), exact


def tail_from_histogram(hist: np.ndarray, u: float) -> float:
    """``t_u = sum_k hist[k] u^k`` (0 for the empty group)."""
    return float(np.sum(hist * u ** np.arange(len(hist))))


def _gf2_rank_ints(rows: list[int]) -> int:
    """Rank over GF(2) of rows given as Python integers (bit sets)."""
    basis: dict[int, int] = {}
    for v in rows:
        while v:
            top = v.bit_length() - 1
            if top not in basis:
                basis[top] = v
                break
            v ^= basis[top]
    return len(basis)


def subset_tail(
    gens: np.ndarray,
    n: int,
    u: float,
    rng: np.random.Generator,
    samples: int = 256,
    qs: Sequence[float] | None = None,
) -> tuple[float, float]:
    """``t_u = sum_{g in S \\ {I}} u^|g| / (2^r - 1)`` from random supports.

    Exact identity: summing ``u^|A| (1 - u)^(N - |A|)`` over the supports
    ``A`` that contain ``supp g`` gives ``u^|g|``, so

        sum_{g != I} u^|g| = E_{A ~ Bern(u)^N}[ |S_A| - 1 ],

    with ``S_A`` the elements of ``S`` supported in ``A``:
    ``log2 |S_A| = r - rank(G restricted to the sites outside A)``. The
    low-weight elements that dominate ``t_u`` are rare among uniform elements
    of ``S`` (:func:`group_weight_histogram`), but the supports that hold them
    are not rare. The supports are drawn from a mixture of ``Bern(q_j)^N``
    (defensive importance sampling) and reweighted; the default ``q_j`` run
    from ``4u / (1 + 3u)`` (peak of the 2-design summand
    ``C(N, a) (4u)^a (1 - u)^(N - a)`` for a pure record) to
    ``1 - r / (2N) + 0.1`` (where ``S_A`` stops being trivial for a record of
    rank ``r``).

    Args:
        gens: ``(r, 2n)`` independent generators ``[x | z]``.
        n: Number of qubits.
        u: Weight per non-identity letter (``1/9`` iid, ``1/3`` flat).
        rng: Random generator.
        samples: Number of supports.
        qs: Inclusion probabilities of the mixture (default above).

    Returns:
        ``(t_u, standard error)``; ``(0, 0)`` for ``r = 0``.
    """
    r = gens.shape[0]
    if r == 0:
        return 0.0, 0.0
    if qs is None:
        q0 = 4 * u / (1 + 3 * u)
        q1 = min(max(q0, 1 - r / (2 * n) + 0.1), 1 - 1 / (2 * n))
        q_arr = np.linspace(q0, q1, 6)
    else:
        q_arr = np.asarray(qs, dtype=float)
    # one integer per generator: bit s for X on site s, bit n + s for Z on s
    weights2 = 1 << np.arange(2 * n, dtype=object)
    ints = [int(np.sum(weights2[row])) for row in gens.astype(bool)]
    a_all = np.arange(n + 1)
    log_target = a_all * np.log(u) + (n - a_all) * np.log1p(-u)
    log_prop = np.logaddexp.reduce(
        a_all[:, None] * np.log(q_arr)[None, :]
        + (n - a_all[:, None]) * np.log1p(-q_arr)[None, :],
        axis=1,
    ) - np.log(len(q_arr))
    log_w = log_target - log_prop - np.log(2.0**r - 1)
    vals = np.empty(samples)
    which = rng.integers(len(q_arr), size=samples)
    for i in range(samples):
        inside = rng.random(n) < q_arr[which[i]]
        out_mask = 0
        for s_ in np.flatnonzero(~inside).tolist():
            out_mask |= (1 << s_) | (1 << (n + s_))
        dim = r - _gf2_rank_ints([v & out_mask for v in ints])
        lw = log_w[int(inside.sum())]
        vals[i] = np.expm1(dim * np.log(2.0)) * np.exp(lw)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(samples))
