"""Topological (Z2 x Z2 cluster) measurement-induced transition read from the edges.

Issue #445. Open chain of ``N`` qubits, measurement-only cluster model
(Lavasani, Alavirad & Barkeshli, Nat. Phys. 17, 342 (2021); Sang & Hsieh,
PRR 3, 023200 (2021)). One step measures first the even, then the odd
sublattice; inside one sublattice all the measured operators commute. Each
site ``i`` is measured

- in ``X_i`` with probability ``p``,
- otherwise in the cluster stabilizer ``K_i = Z_{i-1} X_i Z_{i+1}`` (bulk
  sites ``1 .. N - 2``) or not at all (edge sites ``0`` and ``N - 1``, so the
  edge modes are free).

Every measured operator commutes with the two Z2 charges
``P_even = prod_{i even} X_i`` and ``P_odd = prod_{i odd} X_i``. The cluster
entangler ``U = prod CZ_{i,i+1}`` maps ``X_i <-> K_i`` in the bulk, so the bulk
is self-dual under ``p <-> 1 - p`` and ``p_c = 1/2``; the two sublattices
decouple into two measurement-only Ising chains (bond percolation,
``nu = 4/3``). ``p < 1/2``: SPT (cluster) phase, with a free logical qubit at
each edge (``Z_0, X_0 Z_1`` on the left); ``p > 1/2``: trivial phase.

**Input.** The edge sites ``0`` and ``N - 1`` are each in a Bell pair with a
reference qubit, ``R_L = N`` and ``R_R = N + 1`` (maximally mixed input of
dimension 4, no ``4^N`` wall). Three ways to put it in (``start``):

- ``"cluster"`` (main protocol): bulk in ``|+>``, edges in Bell pairs, then
  ``U`` at ``t = 0``: the input sits in the edge logical operators of the
  SPT fixed point (``Z_0 Z_RL`` and ``X_0 Z_1 X_RL`` are stabilizers);
- ``"plus"``: the same without ``U`` (input on the physical edge qubits of a
  trivial product state);
- ``"reset"``: ``|+>`` everywhere, ``burn`` steps of the dynamics, then the
  edge qubits are reset and put in Bell pairs with the references.

**Readout.** The record of all the measurements. As in
:mod:`QELM.evaluation.mutual_learnability`, the population ridge on flat
targets supported on a set ``X`` of references reads the strings of the
effect group ``G`` (stabilizers of the references alone) inside ``X``:
``k_X`` is their rank, ``W_X = 2^{k_X} - 1`` the Fourier weight, and
``R^2_X(K = 1) ∝ E[W_X] / (4^|X| - 1)`` (#418). The conditional state of the
references has ``S_X = |X| - k_X``, so ``I_2(L:R) = k_LR - k_L - k_R`` is the
mutual information of the two edge inputs left by the record.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.clifford_ridge import _reference_group
from QELM.evaluation.mutual_learnability import region_rank
from QELM.models.circuits.stabilizer import stabilizer_matrix

#: Ways to inject the edge input (see the module docstring).
STARTS = ("cluster", "plus", "reset")

#: Order of the three reference regions in the rank arrays.
EDGE_REGIONS = ("L", "R", "LR")


@dataclass(frozen=True)
class ClusterCircuit:
    """Measurement pattern of one monitored cluster chain.

    Attributes:
        x_mask: ``True`` where site ``i`` is measured in ``X`` at step ``t``,
            ``False`` where it is measured in ``K_i`` (bulk) or not at all
            (edges); shape ``(T, N)``.
    """

    x_mask: np.ndarray

    @property
    def N(self) -> int:
        return int(self.x_mask.shape[1])

    @property
    def T(self) -> int:
        return int(self.x_mask.shape[0])


def with_p(u: np.ndarray, p: float) -> ClusterCircuit:
    """The circuit with ``X`` where ``u < p`` (nested from one ``p`` to the next)."""
    return ClusterCircuit(x_mask=np.asarray(u) < p)


def step_program(x_row: np.ndarray) -> str:
    """``stim`` program of one step: even sublattice, then odd sublattice.

    Args:
        x_row: ``X`` mask of the step, shape ``(N,)``.
    """
    n = int(x_row.shape[0])
    if n < 4:
        raise ValueError(f"N must be >= 4, got {n}.")
    lines: list[str] = []
    for parity in (0, 1):
        sites = np.arange(parity, n, 2)
        xs = sites[x_row[sites]]
        ks = sites[~x_row[sites] & (sites > 0) & (sites < n - 1)]
        if xs.size:
            lines.append("MX " + " ".join(str(int(i)) for i in xs))
        if ks.size:
            lines.append(
                "MPP " + " ".join(f"Z{i - 1}*X{i}*Z{i + 1}" for i in ks.tolist())
            )
    return "\n".join(lines)


def _bell_program(n: int) -> str:
    """Bell pairs ``(0, R_L)`` and ``(N - 1, R_R)`` from ``|0>`` qubits."""
    return f"H {n}\nCX {n} 0\nH {n + 1}\nCX {n + 1} {n - 1}"


def init_program(n: int, start: str) -> str:
    """``stim`` program of the state at ``t = 0`` (or before the burn-in)."""
    if start not in STARTS:
        raise ValueError(f"Start must be one of {STARTS}, got {start!r}.")
    if start == "reset":
        return "H " + " ".join(str(i) for i in range(n))
    lines = ["H " + " ".join(str(i) for i in range(1, n - 1)), _bell_program(n)]
    if start == "cluster":
        lines.append("CZ " + " ".join(f"{i} {i + 1}" for i in range(n - 1)))
    return "\n".join(lines)


def reference_group(sim: stim.TableauSimulator, n: int) -> np.ndarray:
    """``[x_L x_R | z_L z_R]`` generators of the effect group on the references."""
    return np.asarray(_reference_group(stabilizer_matrix(sim), n))


def edge_ranks_of(group: np.ndarray) -> np.ndarray:
    """``(k_L, k_R, k_LR)`` of a group on the two references."""
    return np.array(
        [region_rank(group, 2, [0]), region_rank(group, 2, [1]), group.shape[0]],
        dtype=np.int64,
    )


def edge_ranks(
    circuit: ClusterCircuit,
    depths: Sequence[int],
    start: str = "cluster",
    burn: int = 0,
    seed: int = 0,
) -> np.ndarray:
    """``(k_L, k_R, k_LR)`` after each depth (steps counted from the injection).

    Args:
        circuit: Measurement pattern; its first ``burn`` steps are the burn-in
            (``start = "reset"`` only), ``T >= burn + max(depths)``.
        depths: Steps after the injection at which the tableau is read.
        start: One of :data:`STARTS`.
        burn: Burn-in steps before the injection (``"reset"``).
        seed: Seed of the ``stim`` outcomes (the ranks do not depend on it).

    Returns:
        ``int64`` array ``(len(depths), 3)`` in the order of :data:`EDGE_REGIONS`.
    """
    n = circuit.N
    if start != "reset" and burn:
        raise ValueError("A burn-in is only used with start = 'reset'.")
    t_end = burn + max(depths)
    if circuit.T < t_end:
        raise ValueError(f"The circuit has {circuit.T} steps, {t_end} needed.")
    sim = stim.TableauSimulator(seed=seed)
    sim.do_circuit(stim.Circuit(init_program(n, start)))
    wanted = {burn + d: j for j, d in enumerate(depths)}
    out = np.zeros((len(depths), 3), dtype=np.int64)
    for t in range(t_end):
        if start == "reset" and t == burn:
            sim.do_circuit(stim.Circuit(f"R 0 {n - 1}\n" + _bell_program(n)))
        sim.do_circuit(stim.Circuit(step_program(circuit.x_mask[t])))
        if t + 1 in wanted:
            out[wanted[t + 1]] = edge_ranks_of(reference_group(sim, n))
    return out


# ---------------------------------------------------------------------------
# Scores built from the ranks
# ---------------------------------------------------------------------------

#: Number of non-identity strings on each region (``4^|X| - 1``).
D_EDGE = np.array([3.0, 3.0, 15.0])


def edge_scores(k: np.ndarray) -> np.ndarray:
    """Flat scores ``E[W_X] / D_X`` over the first axis (``R^2_X(K = 1)`` up to K).

    Args:
        k: Ranks ``(samples, ..., 3)``.
    """
    w = 2.0 ** np.asarray(k, dtype=float) - 1.0
    return np.asarray(w.mean(axis=0) / D_EDGE)


def i2_quenched(k: np.ndarray) -> np.ndarray:
    """``I_2(L:R) = k_LR - k_L - k_R`` sample by sample, shape ``k.shape[:-1]``."""
    k = np.asarray(k, dtype=float)
    return np.asarray(k[..., 2] - k[..., 0] - k[..., 1])


def i2_annealed(k: np.ndarray) -> np.ndarray:
    """``I_2`` of ``k~_X = log2(1 + E[W_X])`` (mean over the first axis)."""
    w = (2.0 ** np.asarray(k, dtype=float) - 1.0).mean(axis=0)
    kt = np.log2(1.0 + w)
    return np.asarray(kt[..., 2] - kt[..., 0] - kt[..., 1])


def learnable_fraction(k_lr: np.ndarray) -> np.ndarray:
    """``2^{-Delta} = 2^{k_LR - 2}``, the learnable fraction of the edge input."""
    return np.asarray(2.0 ** (np.asarray(k_lr, dtype=float) - 2.0))


def depth_gain(k_lr_late: np.ndarray, k_lr_early: np.ndarray) -> tuple[float, float]:
    """``G = E[2^{k_LR - 2}](T_2) - E[2^{k_LR - 2}](T_1)`` and its standard error.

    The two arrays are paired (same circuits), so the error is that of the
    difference.
    """
    d = learnable_fraction(k_lr_late) - learnable_fraction(k_lr_early)
    d = d.ravel()
    sem = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0
    return float(d.mean()), sem
