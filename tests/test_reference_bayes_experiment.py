"""Smoke tests of experiments/reference_bayes/ (issue #432)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FOLDER = REPO_ROOT / "experiments" / "reference_bayes"


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_circuit_is_reproducible() -> None:
    run = _load(FOLDER / "run.py")
    a = run.one_circuit(4, 0.2, 0, 8, 8, 64, [1, 4], seed=1)
    b = run.one_circuit(4, 0.2, 0, 8, 8, 64, [1, 4], seed=1)
    assert a == b
    assert 0.0 <= a["entropy"] <= 1.0
    assert 0.5 <= a["acc_exact"] <= a["acc_axis"] <= 1.0
    assert len(a["acc_K"]) == 2


def test_run_and_analyse(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    cmd = [sys.executable, str(FOLDER / "run.py"), "--sizes", "4", "6",
           "--circuits", "6", "4", "--records", "40", "--ks", "1", "4",
           "--ps", "0.1", "0.2", "0.3", "--workers", "1", "--chunk", "3",
           "--out", str(runs)]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, capture_output=True)
    files = sorted(runs.glob("N*_p*.json"))
    assert len(files) == 6
    payload = json.loads(files[0].read_text())
    assert payload["t0"] == 2 * payload["N"]
    out = tmp_path / "figures"
    cmd = [sys.executable, str(FOLDER / "analyse.py"), "--runs", str(runs),
           "--out", str(out), "--methodology", "entropy"]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, capture_output=True)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sizes"] == [4, 6]
    assert np.isfinite(summary["observables"]["entropy"]["p_c"])
    assert (out / "methodology_entropy.png").exists()
