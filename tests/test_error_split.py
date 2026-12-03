"""Tests of the split E_total = E_circuit + E_stat (issue #411)."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.evaluation.error_split import (
    Spectrum,
    draw_circuit,
    draw_targets,
    error_split,
    frame_matrix,
    pauli_coefficients,
    spectrum,
    string_weights,
)
from QELM.evaluation.haar_mipt import apply_pair
from QELM.models.circuits.stabilizer import periodic_bonds

PAULI = [
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1.0, -1.0]),
]


def _exact_frame(circuit: HaarCircuit) -> np.ndarray:
    """``J`` by enumerating every record (slow reference)."""
    n = circuit.n
    dim = 2**n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    j = np.zeros((4**n - 1, 4**n - 1))
    for bits in itertools.product((0, 1), repeat=len(slots)):
        out = dict(zip(slots, bits, strict=True))
        k = np.eye(dim, dtype=complex)
        for t in range(circuit.depth):
            for (a, b), gate in zip(
                periodic_bonds(n, t), circuit.gates[t], strict=True
            ):
                k = apply_pair(k.T, n, a, b, gate).T
            for site in np.flatnonzero(circuit.mask[t]):
                bit = (np.arange(dim) >> (n - 1 - site)) & 1
                k = np.diag((bit == out[(t, int(site))]).astype(float)) @ k
        e = k.conj().T @ k
        tr = np.trace(e).real
        if tr < 1e-14:
            continue
        c = pauli_coefficients((e / tr)[None])[0, 1:]
        j += (tr / dim) * np.outer(c, c)
    return j


def test_pauli_coefficients() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    a = a + a.conj().T
    c = pauli_coefficients(a[None])[0]
    ref = [
        np.trace(a @ np.kron(np.kron(PAULI[x], PAULI[y]), PAULI[z])).real
        for x, y, z in itertools.product(range(4), repeat=3)
    ]
    np.testing.assert_allclose(c, ref, atol=1e-12)
    assert string_weights(3).tolist()[:4] == [1, 1, 1, 1]  # I I X, I I Y, I I Z, I X I
    assert string_weights(3)[-1] == 3


@pytest.mark.parametrize("gate", ["haar", "clifford"])
def test_sampled_frame_matches_exact(gate: str) -> None:
    rng = np.random.default_rng(3)
    circuit = draw_circuit(4, 0.0, 4, gate, rng)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 1] = mask[1, 3] = mask[2, 0] = mask[3, 2] = mask[3, 1] = True
    circuit = HaarCircuit(n=4, gates=circuit.gates, mask=mask)
    exact = _exact_frame(circuit)
    j, j_half = frame_matrix(circuit, 20000, rng, batch=999)
    s_exact, s = spectrum(exact), spectrum(j)
    assert s.rank == s_exact.rank == spectrum(j_half).rank
    assert np.trace(j) == pytest.approx(np.trace(exact), rel=0.03)
    np.testing.assert_allclose(s.values, s_exact.values, atol=0.1)
    if gate == "clifford":  # J is the projector on the visible stabilizer strings
        np.testing.assert_allclose(s_exact.values, 1.0, atol=1e-10)


def test_split_identity_and_limits() -> None:
    rng = np.random.default_rng(4)
    d, r = 15, 6
    q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    spec = Spectrum(values=np.array([2.0, 1.0, 0.5, 0.1, 1e-3, 1e-5]), vectors=q)
    t = draw_targets(2, 50, "isotropic", rng)
    lams = np.array([1e-12, 1e-2, 1.0, 1e12])
    ec, es = error_split(spec, t, lams)
    z2 = (t @ q) ** 2
    np.testing.assert_allclose(ec, 1.0 - z2.sum(axis=1), atol=1e-12)
    r2_k = (z2[None] * (spec.values / (spec.values + lams[:, None]))[:, None, :]).sum(
        -1
    )
    np.testing.assert_allclose(ec[None] + es, 1.0 - r2_k, atol=1e-12)
    assert np.all((es >= 0) & (es <= 1 - ec[None] + 1e-12))
    np.testing.assert_allclose(es[0], 0.0, atol=1e-6)  # lambda -> 0+
    np.testing.assert_allclose(es[-1], 1.0 - ec, atol=1e-9)  # lambda -> infinity
    assert np.all(np.diff(es, axis=0) >= -1e-12)
    with pytest.raises(ValueError):
        error_split(spec, t, [0.0])


def test_targets_and_empty_spectrum() -> None:
    rng = np.random.default_rng(5)
    t = draw_targets(3, 4, "local", rng)
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0)
    assert np.all(t[:, string_weights(3) > 2] == 0)
    empty = spectrum(np.zeros((63, 63)))
    ec, es = error_split(empty, t, [0.1])
    np.testing.assert_allclose(ec, 1.0)
    np.testing.assert_allclose(es, 0.0)
    with pytest.raises(ValueError):
        draw_targets(3, 1, "dense", rng)
    with pytest.raises(ValueError):
        draw_circuit(4, 0.1, 4, "u1", rng)


def _load(name: str):  # type: ignore[no-untyped-def]
    path = Path(__file__).resolve().parents[1] / "experiments" / "error_split" / name
    spec = importlib.util.spec_from_file_location(f"error_split_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_and_plot_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _load("run.py")
    plot = _load("plot.py")
    out = tmp_path / "data"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--n",
            "4",
            "--circuits",
            "2",
            "--records",
            "256",
            "--targets",
            "3",
            "--workers",
            "1",
            "--p",
        ]
        + [str(p) for p in plot.P_SHOW]
        + ["--out", str(out)],
    )
    run.main()
    raw = np.load(out / "split_N4.npz")
    meta = json.loads(str(raw["meta"]))
    assert raw["haar_0_isotropic_stat"].shape == (len(meta["lambdas"]), 3, 2)
    monkeypatch.setattr(
        sys,
        "argv",
        ["plot.py", "--data", str(out), "--n", "4", "--fig", str(tmp_path / "fig")],
    )
    plot.main()
    summary = json.loads((tmp_path / "fig" / "split_summary_N4.json").read_text())
    assert "haar_p0.20" in summary["panels"]
    assert (tmp_path / "fig" / "split_hist_N4_K100_isotropic.png").exists()


def test_peak_helpers() -> None:
    peak = _load("plot_peak.py")
    ps = np.array([0.1, 0.2, 0.3, 0.4])
    x, y = peak.peak(ps, 1.0 - (ps - 0.22) ** 2)
    assert x == pytest.approx(0.22) and y == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    d = {
        "p": ps,
        "lambdas": np.array([0.1, 1.0]),
        "stat": [rng.random((5, 2)) * 0.1 for _ in ps],
        "r2": [np.full(5, 0.5) for _ in ps],
    }
    c = peak.curves(d, 1, rng)
    np.testing.assert_allclose(c["ratio"], c["stat"] / 0.5)
