"""Learning the global parity of a monitored Z2-symmetric circuit (issue #433).

The Z2 analogue of the charge-sharpening protocol of Agrawal et al., PRX 14,
041012 (2024), with the Bayes-optimal decoder that knows the circuit:

1. the state starts as ``(psi_e + psi_o) / sqrt 2``, with ``psi_e`` a Haar
   state of the even-parity sector and ``psi_o`` one of the odd sector
   (:func:`initial_state`): the parity ``P = prod_i Z_i`` is a fair coin;
2. one **fixed** circuit (:func:`draw_circuit`): ``T`` steps, each a
   half-layer of the periodic brickwork of parity-conserving gates
   (:func:`QELM.models.circuits.symmetric.z2_gate`), followed by a Z
   measurement of each site with probability ``p``; the measured sites are
   drawn anew per trajectory;
3. the record ``M`` (``T x N``, ``+1``/``-1`` for an outcome, ``0`` for no
   measurement) is drawn with the Born rule (:func:`simulate`).

The gates and the Z measurements both commute with ``P``, so the two
sectors never mix: with ``K_M`` the Kraus operator of the record,
``K_M psi_e`` and ``K_M psi_o`` stay orthogonal and the Born probability of
``M`` is ``(||K_M psi_e||^2 + ||K_M psi_o||^2) / 2``. Sampling ``M`` from
the full state is therefore the same as drawing the true parity first, then
the record given that parity. The decoder that knows ``U`` and the initial
state (the "postBQP" decoder of Agrawal et al.) reads the posterior

    q(M) = P(P = +1 | M) = ||Pi_e K_M psi||^2 / ||K_M psi||^2,

the weight of the even sector in the final state of the trajectory. Its
accuracy is ``E_M[max(q, 1 - q)]``, the best any decoder of ``M`` can
reach, and the entropy ``E_M[h(q)]`` (bits) is the entropy of a reference
qubit entangled with the parity. Both are computed exactly per trajectory;
no label needs to be drawn. :func:`simulate` also draws a label from
``q`` per trajectory, for the linear readout of ``vec(M)``
(:func:`ridge_accuracy`), the circuit-agnostic QELM-M baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from QELM.models.circuits.symmetric import z2_gate

# One step: the bonds of a half-layer and their 4 x 4 gates.
Step = list[tuple[int, int, np.ndarray]]


def parity_signs(N: int) -> np.ndarray:
    """``prod_i z_i`` of every basis state ``|b_0 ... b_{N-1}>``, ``b_0`` first.

    Returns:
        ``(2**N,)`` array of ``+1`` (even number of 1s) and ``-1``.
    """
    idx = np.arange(2**N)
    ones = np.zeros(2**N, dtype=int)
    for k in range(N):
        ones += (idx >> k) & 1
    return np.where(ones % 2 == 0, 1, -1)


def initial_state(N: int, rng: np.random.Generator) -> np.ndarray:
    """``(psi_e + psi_o) / sqrt 2``, each a Haar state of its parity sector."""
    signs = parity_signs(N)
    psi = np.zeros(2**N, dtype=complex)
    for s in (1, -1):
        sector = np.flatnonzero(signs == s)
        # A normalized complex Gaussian vector is a Haar-random state.
        v = rng.normal(size=sector.size) + 1j * rng.normal(size=sector.size)
        psi[sector] = v / np.linalg.norm(v) / np.sqrt(2.0)
    return psi


def periodic_bonds(N: int, t: int) -> list[tuple[int, int]]:
    """Bonds of step ``t``: ``(0, 1), (2, 3), ...``, shifted by one for odd ``t``."""
    o = t % 2
    return [((o + 2 * k) % N, (o + 2 * k + 1) % N) for k in range(N // 2)]


def draw_circuit(N: int, T: int, rng: np.random.Generator) -> list[Step]:
    """The gates of one fixed circuit, ``T`` half-layers of :func:`z2_gate`.

    Raises:
        ValueError: If ``N`` is odd or smaller than 4.
    """
    if N < 4 or N % 2:
        raise ValueError(f"N must be even and >= 4, got {N}.")
    return [[(i, j, z2_gate(rng)) for i, j in periodic_bonds(N, t)] for t in range(T)]


def _apply_gate(psi: np.ndarray, gate: np.ndarray, i: int, j: int) -> np.ndarray:
    """``G_ij`` on a batch of states of shape ``(B, 2, ..., 2)``."""
    T = np.moveaxis(psi, (i + 1, j + 1), (1, 2))
    shape = T.shape
    T = np.matmul(gate, T.reshape(shape[0], 4, -1)).reshape(shape)
    return np.moveaxis(T, (1, 2), (i + 1, j + 1))


def _measure(
    psi: np.ndarray, site: int, rows: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Projective Z measurement of ``site`` on the trajectories ``rows``.

    Updates ``psi`` in place (projected and renormalized) and returns the
    outcomes ``+1`` (``|0>``) or ``-1`` (``|1>``) of those trajectories.
    """
    sub = np.moveaxis(psi[rows], site + 1, 1)  # (b, 2, rest...)
    b = sub.shape[0]
    w = np.sum(np.abs(sub.reshape(b, 2, -1)) ** 2, axis=2)
    p0 = w[:, 0] / w.sum(axis=1)
    zero = rng.random(b) < p0
    keep = np.where(zero, 0, 1)
    out = np.zeros_like(sub)
    ar = np.arange(b)
    out[ar, keep] = (
        sub[ar, keep]
        / np.sqrt(np.where(zero, p0, 1.0 - p0))[
            (slice(None),) + (None,) * (sub.ndim - 2)
        ]
    )
    psi[rows] = np.moveaxis(out, 1, site + 1)
    return np.where(zero, 1, -1)


@dataclass(frozen=True)
class Trajectories:
    """Output of :func:`simulate`.

    Attributes:
        q: ``(n, T + 1)`` posterior ``P(P = +1 | M_{<=t})`` after ``t``
            steps (``q[:, 0] = 1/2``).
        M: ``(n, T, N)`` record, ``+1``/``-1`` outcome, ``0`` unmeasured.
        label: ``(n,)`` parity ``+1``/``-1`` drawn from ``q[:, -1]``.
        S_half: ``(n,)`` von Neumann entropy (bits) of the first ``N // 2``
            sites in the final state.
        I3: ``(n,)`` tripartite mutual information (bits) of the final
            state, :func:`tripartite_information`.
    """

    q: np.ndarray
    M: np.ndarray
    label: np.ndarray
    S_half: np.ndarray
    I3: np.ndarray


def simulate(
    circuit: list[Step],
    psi0: np.ndarray,
    p: float,
    n_traj: int,
    rng: np.random.Generator,
    batch: int = 64,
) -> Trajectories:
    """Sample ``n_traj`` trajectories of a fixed circuit with the Born rule.

    Args:
        circuit: Output of :func:`draw_circuit`.
        psi0: Initial state ``(2**N,)``, normalized, e.g. :func:`initial_state`.
        p: Probability to measure each site after each step.
        n_traj: Number of trajectories.
        rng: Random generator (measured sites, outcomes, labels).
        batch: Trajectories simulated together.

    Returns:
        The :class:`Trajectories`.
    """
    N = int(np.log2(psi0.size))
    T = len(circuit)
    even = parity_signs(N) == 1
    qs, Ms, Ss, Is = [], [], [], []
    for start in range(0, n_traj, batch):
        B = min(batch, n_traj - start)
        psi = np.broadcast_to(psi0.reshape((1,) + (2,) * N), (B,) + (2,) * N).copy()
        q = np.empty((B, T + 1))
        M = np.zeros((B, T, N), dtype=np.int8)
        q[:, 0] = np.sum(np.abs(psi.reshape(B, -1)[:, even]) ** 2, axis=1)
        for t, step in enumerate(circuit):
            for i, j, gate in step:
                psi = _apply_gate(psi, gate, i, j)
            psi = np.ascontiguousarray(psi)
            measured = rng.random((B, N)) < p
            for site in range(N):
                rows = np.flatnonzero(measured[:, site])
                if rows.size:
                    M[rows, t, site] = _measure(psi, site, rows, rng)
            flat = np.abs(psi.reshape(B, -1)) ** 2
            q[:, t + 1] = flat[:, even].sum(axis=1) / flat.sum(axis=1)
        qs.append(q)
        Ms.append(M)
        Ss.append(half_chain_entropy(psi.reshape(B, -1)))
        Is.append(tripartite_information(psi.reshape(B, -1)))
    q_all = np.concatenate(qs)
    label = np.where(rng.random(n_traj) < q_all[:, -1], 1, -1)
    return Trajectories(
        q=q_all,
        M=np.concatenate(Ms),
        label=label,
        S_half=np.concatenate(Ss),
        I3=np.concatenate(Is),
    )


def subsystem_entropy(psi: np.ndarray, sites: list[int]) -> np.ndarray:
    """Von Neumann entropy (bits) of ``sites`` in each state of ``psi``.

    Args:
        psi: ``(B, 2**N)`` normalized states, site 0 the most significant bit.
        sites: The sites of the subsystem.

    Returns:
        ``(B,)`` entropies.
    """
    B, dim = psi.shape
    N = dim.bit_length() - 1
    k = len(sites)
    if k in (0, N):
        return np.zeros(B)
    T = np.moveaxis(psi.reshape((B,) + (2,) * N), [s + 1 for s in sites],
                    list(range(1, k + 1)))  # fmt: skip
    s = np.linalg.svd(T.reshape(B, 2**k, -1), compute_uv=False)
    lam = s**2
    lam = lam / lam.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(lam > 1e-15, -lam * np.log2(lam), 0.0)
    return np.asarray(terms.sum(axis=1))


def tripartite_information(psi: np.ndarray) -> np.ndarray:
    """``I3(A:B:C)`` (bits) of contiguous regions of ``N // 4`` sites each.

    ``A = [0, q)``, ``B = [q, 2q)``, ``C = [2q, 3q)`` with ``q = N // 4``,
    the rest ``D``: ``I3 = S_A + S_B + S_C - S_AB - S_BC - S_AC + S_ABC``.
    Negative and extensive in the volume-law phase, zero in the area-law
    phase; its curves for different ``N`` cross at the entanglement
    transition (Zabalo et al., PRB 101, 060301(R) (2020)).

    Args:
        psi: ``(B, 2**N)`` normalized states, ``N >= 4``.

    Returns:
        ``(B,)`` values.
    """
    N = psi.shape[1].bit_length() - 1
    q = N // 4
    A, Bs, C = list(range(q)), list(range(q, 2 * q)), list(range(2 * q, 3 * q))

    def S(sites: list[int]) -> np.ndarray:
        return subsystem_entropy(psi, sites)

    return np.asarray(
        S(A) + S(Bs) + S(C) - S(A + Bs) - S(Bs + C) - S(A + C) + S(A + Bs + C)
    )


def half_chain_entropy(psi: np.ndarray) -> np.ndarray:
    """Von Neumann entropy (bits) of the first ``N // 2`` sites of each state.

    Args:
        psi: ``(B, 2**N)`` normalized states.

    Returns:
        ``(B,)`` entropies.
    """
    B, dim = psi.shape
    N = dim.bit_length() - 1
    s = np.linalg.svd(psi.reshape(B, 2 ** (N // 2), -1), compute_uv=False)
    lam = s**2
    lam = lam / lam.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(lam > 1e-15, -lam * np.log2(lam), 0.0)
    return np.asarray(terms.sum(axis=1))


def binary_entropy(q: np.ndarray) -> np.ndarray:
    """``h(q) = -q log2 q - (1 - q) log2 (1 - q)``, 0 at ``q = 0, 1``."""
    q = np.clip(np.asarray(q, dtype=float), 0.0, 1.0)
    out = np.zeros_like(q)
    for x in (q, 1.0 - q):
        nz = x > 0
        out[nz] -= x[nz] * np.log2(x[nz])
    return out


def bayes_statistics(q: np.ndarray) -> dict[str, float]:
    """Bayes accuracy and entropy of final posteriors ``q`` (one per trajectory).

    Returns:
        ``acc = E[max(q, 1 - q)]``, ``S = E[h(q)]`` (bits), ``sharp``
        (share of trajectories with ``h(q) < 0.01``), their standard errors
        ``acc_err``, ``S_err``, and the variance ``S_var`` of ``h(q)``.
    """
    q = np.asarray(q, dtype=float)
    a = np.maximum(q, 1.0 - q)
    h = binary_entropy(q)
    n = max(q.size, 1)
    return {
        "acc": float(a.mean()),
        "acc_err": float(a.std(ddof=1) / np.sqrt(n)) if q.size > 1 else 0.0,
        "S": float(h.mean()),
        "S_err": float(h.std(ddof=1) / np.sqrt(n)) if q.size > 1 else 0.0,
        "S_var": float(h.var()),
        "sharp": float(np.mean(h < 0.01)),
    }


def ridge_accuracy(
    M: np.ndarray,
    label: np.ndarray,
    train_fraction: float = 0.7,
    seed: int = 0,
) -> float:
    """Test accuracy of a ridge (RidgeClassifierCV) on ``vec(M)`` for the parity.

    The circuit-agnostic linear readout of the record, the QELM-M.
    """
    from sklearn.linear_model import (  # type: ignore[import-untyped]
        RidgeClassifierCV,
    )

    n = label.size
    perm = np.random.default_rng(seed).permutation(n)
    n_tr = int(round(train_fraction * n))
    tr, te = perm[:n_tr], perm[n_tr:]
    X = M.reshape(n, -1).astype(float)
    if np.unique(label[tr]).size < 2 or te.size == 0:
        return float("nan")
    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 7)).fit(X[tr], label[tr])
    return float(np.mean(clf.predict(X[te]) == label[te]))
