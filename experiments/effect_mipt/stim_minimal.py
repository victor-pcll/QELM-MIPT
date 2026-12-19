"""Minimal stim computation of ``S_2(E_m)`` and ``W(m)`` for a Clifford record.

Self-contained (``stim`` and ``numpy`` only), as a reading aid for
:func:`QELM.evaluation.effect_mipt.dense_weight_bits`, which does the same
thing without ancilla.

For a record ``m`` of mid-circuit ``Z`` measurements, ``E_m = K_m^dagger K_m``
has the spectrum of ``K_m K_m^dagger``, the (unnormalised) output of the
maximally mixed input. With Clifford gates, that output is a stabilizer
mixed state of ``k`` independent stabilizers, so

    S_2(E_m / Tr E_m) = N - k,    1 + W(m) = 2^N Tr[E_m^2] / Tr[E_m]^2 = 2^k.

Here the maximally mixed input is purified by ``N`` ancillas (one Bell pair
per site), the circuit acts on the system half, and ``N - k`` is the
entanglement entropy between system and ancillas, read from the stabilizer
tableau. The outcomes ``m`` are drawn by stim with the Born rule; ``k`` does
not depend on them (they only flip stabilizer signs), which
``--outcome-seeds`` makes visible.

Usage::

    uv run python experiments/effect_mipt/stim_minimal.py --n 16 --p 0.16
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import stim  # type: ignore[import-untyped]


def gf2_rank(a: np.ndarray) -> int:
    """Rank over GF(2) of a boolean matrix."""
    a = a.copy()
    rank = 0
    for c in range(a.shape[1]):
        rows = np.flatnonzero(a[rank:, c]) + rank
        if rows.size == 0:
            continue
        a[[rank, rows[0]]] = a[[rows[0], rank]]
        below = np.flatnonzero(a[rank + 1 :, c]) + rank + 1
        a[below] ^= a[rank]
        rank += 1
        if rank == a.shape[0]:
            break
    return rank


def periodic_circuit(
    n: int, p: float, half_layers: int, rng: np.random.Generator
) -> list[tuple[list[tuple[int, int, stim.Tableau]], list[int]]]:
    """Literature circuit: periodic brickwork, ``Z`` on each site with prob. ``p``.

    Returns:
        Per half-layer, the gates ``(a, b, tableau)`` and the measured sites.
    """
    # stim.Tableau.random is uniform on the two-qubit Clifford group but is
    # not seeded by ``rng``: gates differ between runs, the masks do not.
    out = []
    for t in range(half_layers):
        start = t % 2
        gates = [(a, (a + 1) % n, stim.Tableau.random(2)) for a in range(start, n, 2)]
        measured = np.flatnonzero(rng.random(n) < p).tolist()
        out.append((gates, measured))
    return out


def stabilizer_count(circuit, n: int, outcome_seed: int = 0) -> int:
    """``k = log2(1 + W(m))`` of one Born-drawn record of ``circuit``."""
    sim = stim.TableauSimulator(seed=outcome_seed)
    for i in range(n):  # system i in a Bell pair with ancilla n + i
        sim.h(i)
        sim.cnot(i, n + i)
    for gates, measured in circuit:
        for a, b, tab in gates:
            sim.do_tableau(tab, [a, b])
        for j in measured:
            sim.measure(j)
    # Stabilizers of the pure 2N-qubit state, [x | z] bits.
    tab = sim.current_inverse_tableau().inverse()
    _, _, zx, zz, _, _ = tab.to_numpy()
    ancillas = list(range(n, 2 * n))
    s_sys = gf2_rank(np.concatenate([zx[:, ancillas], zz[:, ancillas]], axis=1)) - n
    return n - s_sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--p", type=float, default=0.16)
    parser.add_argument("--half-layers", type=int, default=None, help="default 2N")
    parser.add_argument("--circuits", type=int, default=200)
    parser.add_argument("--outcome-seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    n, depth = args.n, args.half_layers or 2 * args.n
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()
    ks = []
    for _ in range(args.circuits):
        circuit = periodic_circuit(n, args.p, depth, rng)
        k = {stabilizer_count(circuit, n, s) for s in range(args.outcome_seeds)}
        assert len(k) == 1, f"k depends on the outcomes: {k}"
        ks.append(k.pop())
    ks_arr = np.array(ks)
    elapsed = time.perf_counter() - start
    delta = n - ks_arr
    print(f"N = {n}, p = {args.p}, {depth} half-layers, {args.circuits} circuits")
    print(f"  k identical across {args.outcome_seeds} outcome draws: yes")
    sem = delta.std() / np.sqrt(len(delta))
    per_traj = elapsed / (args.circuits * args.outcome_seeds) * 1e3
    w_mean = np.mean(2.0**ks_arr - 1)
    print(f"  <S_2(E_m)> = <N - k> = {delta.mean():.3f} +- {sem:.3f} bits")
    print(f"  <log2(1 + W)> = <k> = {ks_arr.mean():.3f}")
    print(f"  <W> = <2^k - 1> = {w_mean:.4g} (heavy-tailed, prefer <N - k>)")
    print(f"  {per_traj:.1f} ms per trajectory")


if __name__ == "__main__":
    main()
