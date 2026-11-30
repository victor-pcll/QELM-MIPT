"""Minimal readout order of an injected qubit (issue #398)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation import injected_qubit as iq
from QELM.evaluation import pair_distance as pd
from QELM.evaluation import readout_locality as rl
from QELM.evaluation.clifford_ridge import draw_circuit, with_mask

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "readout_locality"


def circuit(n: int, depth: int, p: float, seed: int):
    rng = np.random.default_rng(seed)
    return with_mask(draw_circuit(n, depth, rng), rng.random((depth, n)), p)


def target_keys(n: int) -> dict[str, int]:
    n1 = n + 1
    return {"X": 1 << n, "Z": 1 << (n1 + n), "Y": (1 << n) | (1 << (n1 + n))}


def brute_force(a: np.ndarray, b: np.ndarray, n: int) -> dict[str, int]:
    basis = rl.nullspace_gf2(a) if a.shape[0] else np.eye(a.shape[1], dtype=bool)
    assert len(basis) <= 16
    w = 1 << np.arange(b.shape[0], dtype=np.int64)
    want = target_keys(n)
    best = {q: rl.INF for q in want}
    for m in range(1, 2 ** len(basis)):
        s = np.zeros(a.shape[1], dtype=bool)
        for j in range(len(basis)):
            if (m >> j) & 1:
                s ^= basis[j]
        key = int(((b.astype(int) @ s.astype(int)) % 2) @ w)
        for q, k in want.items():
            if key == k:
                best[q] = min(best[q], int(s.sum()))
    return best


@pytest.mark.parametrize("seed", range(12))
def test_min_order_matches_brute_force(seed: int) -> None:
    n, t0 = 4, 4
    circ = circuit(n, 10, [0.2, 0.35, 0.5][seed % 3], seed)
    a, b, _ = iq.injection_maps(circ, t0)
    assert iq.min_order(circ, t0) == brute_force(a, b, n)


def test_min_order_matches_membership_and_pairs() -> None:
    """``k* < inf``, ``<= 1``, ``<= 2`` against GF(2) membership and pairs."""
    n, t0 = 6, 12
    seen = 0
    for seed in range(30):
        circ = circuit(n, 18, 0.3, 100 + seed)
        a, b, sites = iq.injection_maps(circ, t0)
        w = 1 << np.arange(b.shape[0], dtype=np.int64)
        keys = (b.T.astype(np.int64) * w).sum(1)
        tg = np.array(list(target_keys(n).values()))
        k = np.array(list(iq.min_order(circ, t0).values()))
        np.testing.assert_array_equal(k < rl.INF, pd.in_effect_group(a, keys, tg))
        one = np.isin(tg, keys[~a.any(0)])
        np.testing.assert_array_equal(k <= 1, one)
        col = np.unique(np.packbits(a, axis=0).T, axis=0, return_inverse=True)[1]
        bb, cc, _ = pd.pair_index(sites, n, "periodic")
        alive = col.ravel()[bb] == col.ravel()[cc]
        two = one | np.isin(tg, (keys[bb] ^ keys[cc])[alive])
        np.testing.assert_array_equal(k <= 2, two)
        seen += int((k < rl.INF).any())
    assert seen > 5


def test_unmeasured_circuit_learns_nothing() -> None:
    circ = circuit(4, 8, 0.0, 0)
    assert set(iq.min_order(circ, 4).values()) == {rl.INF}


def test_script_reproducible(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("injection", SCRIPT / "injection.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--n", "4", "--circuits", "3", "--workers", "1", "--p", "0.2", "0.4"]
    for d in ("a", "b"):
        mod.main([*args, "--out", str(tmp_path / d)])
    a = np.load(tmp_path / "a" / "injection_N4.npz")
    b = np.load(tmp_path / "b" / "injection_N4.npz")
    np.testing.assert_array_equal(a["kstar"], b["kstar"])
    assert a["kstar"].shape == (3, 2, 3)
