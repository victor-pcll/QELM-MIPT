"""Collapse of xi / N from xi_tail.py (issue #401)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "experiments" / "weight_spectrum" / "xi_collapse.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("xi_collapse", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["xi_collapse"] = module
    spec.loader.exec_module(module)
    return module


def _summary(p_c: float, nu: float, noise: float = 0.0) -> dict[str, dict]:
    """A fake ``xi_tail.json`` whose ``xi / N`` scales exactly with (p_c, nu)."""
    gen = np.random.default_rng(1)
    p = np.round(np.arange(0.10, 0.301, 0.01), 3)
    out = {}
    for n in (64, 128, 256):
        x = (p - p_c) * n ** (1 / nu)
        y = 0.27 / (1 + np.exp(1.2 * x))  # flat below p_c, decays above
        err = 0.003 * np.ones_like(y)
        y = y + noise * err * gen.normal(size=y.shape)
        xi = list(y * n)
        xi[0] = float("nan")  # undetected point, dropped
        out[str(n)] = {"p": list(p), "xi": xi, "err": list(err * n)}
    return out


def test_curves_window_and_nan() -> None:
    m = _load()
    curves = m.curves_from_summary(_summary(0.16, 1.3), (64, 256), (0.10, 0.20))
    assert sorted(curves) == [64, 256]
    p, y, e = curves[64]
    assert p[0] > 0.10 and p[-1] <= 0.20 + 1e-12
    assert np.all(np.isfinite(y)) and np.all(e > 0)
    assert len(p) == len(y) == len(e) == 10


def test_exact_scaling_is_recovered() -> None:
    m = _load()
    curves = m.curves_from_summary(_summary(0.16, 1.3), (64, 128, 256), (0.10, 0.30))
    row = m.analyse(curves)
    assert abs(row["p_c"] - 0.16) < 2e-3
    assert abs(row["nu"] - 1.3) < 0.05
    assert row["Q_min"] < 0.05  # no noise: the collapse is perfect


def test_noisy_scaling_within_error_bars() -> None:
    m = _load()
    curves = m.curves_from_summary(
        _summary(0.16, 1.3, noise=1.0), (64, 128, 256), (0.10, 0.30)
    )
    row = m.analyse(curves)
    assert 0.3 < row["Q_min"] < 3  # about 1 for noise of one error bar
    assert abs(row["nu"] - 1.3) < 3 * row["nu_err"] + 0.05
    assert row["p_c_err"] > 0 and row["nu_err"] > 0
