"""Learnability order parameter of the QELM R^2(inf), mid-circuit record."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation import pair_distance as pd
from QELM.evaluation import readout_locality as rl
from QELM.evaluation.clifford_ridge import bit_times, draw_circuit, with_mask

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "readout_locality"
    / "learnability.py"
)


def module():
    spec = importlib.util.spec_from_file_location("learnability", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("seed", range(6))
def test_dimension_matches_enumerated_group(seed: int) -> None:
    """``dim G_mid`` equals ``log2`` of the enumerated effect group."""
    n = 6
    rng = np.random.default_rng(seed)
    circ = with_mask(draw_circuit(n, 2 * n, rng), rng.random((2 * n, n)), 0.25)
    a, b = rl.parity_linear_maps(circ)
    steps, _ = bit_times(circ)
    mid = steps < circ.T
    group = pd.span_keys(a[:, mid], pd._keys(b)[mid])
    assert 2 ** module().learnable_dim(circ) == group.size


def test_no_measurement_learns_nothing() -> None:
    rng = np.random.default_rng(0)
    circ = with_mask(draw_circuit(4, 8, rng), rng.random((8, 4)), 0.0)
    assert module().learnable_dim(circ) == 0


def test_script_reproducible(tmp_path: Path) -> None:
    mod = module()
    args = ["--n", "6", "--circuits", "3", "--workers", "1", "--p", "0.1", "0.3"]
    for d in ("a", "b"):
        mod.main([*args, "--out", str(tmp_path / d)])
    x = np.load(tmp_path / "a" / "learnability_N6.npz")["delta"]
    y = np.load(tmp_path / "b" / "learnability_N6.npz")["delta"]
    np.testing.assert_array_equal(x, y)
    assert x.shape == (3, 2) and np.all(x <= 6)
