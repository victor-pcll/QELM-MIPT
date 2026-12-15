"""Decoding the protected Z2 x Z2 edge bit from the record, one shot per state.

Empirical decoding task on the symmetric cluster circuit of
:mod:`QELM.evaluation.symmetric_cluster` (Lavasani, Alavirad & Barkeshli,
Nat. Phys. 17, 342 (2021), ``X`` basis: charges ``P_even = prod_even X_i``,
``P_odd = prod_odd X_i``; open chain of ``N`` sites, ``N`` even).

**Dataset.** For one fixed circuit (update sequence and sites drawn once by
:func:`~QELM.evaluation.symmetric_cluster.draw`):

1. prepare the open cluster state ``CZ |+>^N`` and measure the two charges.
   The outcome of ``P_odd`` is the label ``y = +-1``; the outcome of
   ``P_even`` is a nuisance bit, not shown to the decoder. The state then
   lies in the two-dimensional edge logical space with definite charges, and
   every later update (symmetric gate, ``X_i``, ``Z_{i-1} X_i Z_{i+1}``)
   commutes with both charges, so ``y`` is conserved;
2. run ``T`` time steps of ``N`` updates; record every outcome;
3. the decoder input is ``M_T`` of shape ``(T, N)``: ``+-1`` for the last
   outcome measured at site ``i`` during step ``t`` (``X_i`` or the cluster
   operator centred at ``i``), ``0`` if no measurement there.

Each trajectory is one shot (``K = 1``); ``stim`` samples many trajectories
of the same circuit at once.

**Bayes ceiling.** The circuit is Clifford and fixed, so ``y`` is either a
parity of recorded outcomes (accuracy 1 for the right decoder) or
independent of the record (accuracy 1/2 for every decoder), the same for
every trajectory. :func:`bayes_learnable` decides which by a tableau run in
which a reference qubit ``R`` copies ``P_odd`` (``X_R P_odd`` is a
stabilizer): ``y`` is in the record iff ``X_R`` is pure at the end. This is
the reference curve; the decoders below never see it.

**Decoders.** :func:`ridge_accuracy` is the linear readout of the project
(``RidgeCV`` on ``vec(M_T)``, sign of the prediction). A linear function of
the ``+-1`` outcomes can only use a parity of weight one; in the trivial
phase ``y`` is the product of the ``X`` outcomes of all odd sites, of
weight ``~ N / 2``. :func:`gf2_accuracy` is the linear decoder over GF(2):
least squares replaced by Gaussian elimination mod 2 on the outcome bits,
trained and tested on the same split. It reads any parity, so it reaches the
Bayes ceiling once the training set exceeds the dimension of the record.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim  # type: ignore[import-untyped]

from QELM.evaluation.symmetric_cluster import (
    GATE,
    MEAS_K,
    MEAS_X,
    SymmetricCircuit,
    gate_programs,
    step_program,
)


def _prep_lines(n: int) -> list[str]:
    return [
        "H " + " ".join(str(i) for i in range(n)),
        "CZ " + " ".join(f"{i} {i + 1}" for i in range(n - 1)),
    ]


def _charge(n: int, parity: int) -> str:
    return "*".join(f"X{i}" for i in range(parity, n, 2))


def _check(c: SymmetricCircuit) -> None:
    if c.n % 2:
        raise ValueError(f"N must be even, got {c.n}.")


def record_layout(c: SymmetricCircuit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step, site and kind of each recorded outcome after the two charges.

    Returns:
        ``(step, site, kind)``, ``int64`` arrays of length the number of
        measurement updates, in record order.
    """
    meas = c.kind != GATE
    idx = np.flatnonzero(meas)
    return idx // c.n, c.site[idx].astype(np.int64), c.kind[idx].astype(np.int64)


def build_circuit(c: SymmetricCircuit) -> stim.Circuit:
    """``stim`` circuit: cluster state, charges ``P_odd`` then ``P_even``, steps."""
    _check(c)
    n = c.n
    lines = _prep_lines(n)
    lines.append(f"MPP {_charge(n, 1)}")
    lines.append(f"MPP {_charge(n, 0)}")
    lines += [step_program(c, t) for t in range(c.T)]
    return stim.Circuit("\n".join(lines))


@dataclass(frozen=True)
class Dataset:
    """Trajectories of one fixed circuit.

    Attributes:
        M: ``int8`` array ``(shots, T, N)`` in ``{0, +1, -1}``.
        y: ``int8`` labels ``(shots,)``, the ``P_odd`` eigenvalue ``+-1``.
        bits: ``uint8`` full record ``(shots, n_meas)``, outcome ``1`` for
            ``-1`` (every outcome, including several at one site and step).
    """

    M: np.ndarray
    y: np.ndarray
    bits: np.ndarray


def sample_dataset(c: SymmetricCircuit, shots: int, seed: int = 0) -> Dataset:
    """Sample ``shots`` one-shot trajectories of the fixed circuit ``c``."""
    gate_programs()  # compile once before use
    raw = build_circuit(c).compile_sampler(seed=seed).sample(shots)
    y = (1 - 2 * raw[:, 0].astype(np.int8)).astype(np.int8)
    bits = raw[:, 2:].astype(np.uint8)
    step, site, _ = record_layout(c)
    M = np.zeros((shots, c.T, c.n), dtype=np.int8)
    # Later outcomes overwrite earlier ones at the same (step, site).
    M[:, step, site] = (1 - 2 * bits.astype(np.int8)).astype(np.int8)
    return Dataset(M=M, y=y, bits=bits)


def bayes_learnable(c: SymmetricCircuit, seed: int = 0) -> bool:
    """Whether the full record fixes ``y`` (Bayes accuracy 1, else 1/2)."""
    _check(c)
    n = c.n
    r = n
    lines = _prep_lines(n)
    lines.append(f"H {r}")
    lines.append("CX " + " ".join(f"{r} {i}" for i in range(1, n, 2)))
    lines.append(f"MPP {_charge(n, 0)}")
    sim = stim.TableauSimulator(seed=seed)
    sim.set_num_qubits(n + 1)
    sim.do_circuit(stim.Circuit("\n".join(lines)))
    for t in range(c.T):
        sim.do_circuit(stim.Circuit(step_program(c, t)))
    obs = stim.PauliString(n + 1)
    obs[r] = "X"
    return bool(sim.peek_observable_expectation(obs) != 0)


def split(shots: int, train_fraction: float, seed: int) -> np.ndarray:
    """Boolean training mask, ``round(train_fraction * shots)`` entries."""
    rng = np.random.default_rng(seed)
    train = np.zeros(shots, dtype=bool)
    train[rng.permutation(shots)[: int(round(train_fraction * shots))]] = True
    return train


def ridge_accuracy(
    M: np.ndarray, y: np.ndarray, train: np.ndarray
) -> tuple[float, float]:
    """Train and test accuracy of ``RidgeCV`` on ``vec(M)``, sign readout."""
    from sklearn.linear_model import RidgeCV  # type: ignore[import-untyped]

    X = M.reshape(M.shape[0], -1).astype(float)
    yf = y.astype(float)
    if np.unique(y[train]).size < 2:
        pred = np.full(y.shape, y[train][0] if train.any() else 1)
    else:
        model = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[train], yf[train])
        pred = np.where(model.predict(X) >= 0, 1, -1)
    ok = pred == y
    return float(ok[train].mean()), float(ok[~train].mean())


def gf2_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """One solution ``w`` of ``A w = b`` mod 2 (free variables 0), or ``None``.

    Args:
        A: ``(rows, cols)`` array of 0/1.
        b: ``(rows,)`` array of 0/1.
    """
    rows, cols = A.shape
    aug = np.concatenate([A, b[:, None]], axis=1).astype(bool)
    packed = np.packbits(aug, axis=1)
    pivots: list[tuple[int, int]] = []
    r = 0
    for col in range(cols):
        if r == rows:
            break
        byte, bit = divmod(col, 8)
        mask = np.uint8(0x80 >> bit)
        has = (packed[r:, byte] & mask) != 0
        if not has.any():
            continue
        p = r + int(np.argmax(has))
        if p != r:
            packed[[r, p]] = packed[[p, r]]
        hit = (packed[:, byte] & mask) != 0
        hit[r] = False
        packed[hit] ^= packed[r]
        pivots.append((r, col))
        r += 1
    full = np.unpackbits(packed, axis=1, count=cols + 1).astype(np.uint8)
    if full[r:, cols].any():
        return None
    w = np.zeros(cols, dtype=np.uint8)
    for row, col in pivots:
        w[col] = full[row, cols]
    return w


def gf2_accuracy(
    bits: np.ndarray, y: np.ndarray, train: np.ndarray
) -> tuple[float, float]:
    """Train and test accuracy of the affine GF(2) decoder on outcome bits.

    The label bit ``(1 - y) / 2`` is fitted as ``c + sum_j w_j b_j`` mod 2
    on the training trajectories. If no such parity fits the training set
    (``y`` not a parity of the record), the decoder predicts the majority
    training label.
    """
    yb = ((1 - y) // 2).astype(np.uint8)
    A = np.concatenate([np.ones((bits.shape[0], 1), np.uint8), bits], axis=1)
    w = gf2_solve(A[train], yb[train])
    if w is None:
        pred = np.full(yb.shape, int(yb[train].mean() > 0.5), dtype=np.uint8)
    else:
        pred = (A.astype(np.int64) @ w.astype(np.int64) % 2).astype(np.uint8)
    ok = pred == yb
    return float(ok[train].mean()), float(ok[~train].mean())


def mt_bits(M: np.ndarray) -> np.ndarray:
    """Outcome bits of ``M_T`` for the GF(2) decoder: ``1`` where ``M = -1``."""
    flat = M.reshape(M.shape[0], -1)
    keep = (flat != 0).any(axis=0)
    return (flat[:, keep] < 0).astype(np.uint8)


__all__ = [
    "GATE",
    "MEAS_K",
    "MEAS_X",
    "Dataset",
    "bayes_learnable",
    "build_circuit",
    "gf2_accuracy",
    "gf2_solve",
    "mt_bits",
    "record_layout",
    "ridge_accuracy",
    "sample_dataset",
    "split",
]
