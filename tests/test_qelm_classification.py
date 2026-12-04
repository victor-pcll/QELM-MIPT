"""Tests of the finite-shot QELM classification pipeline (issue #426)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import HaarCircuit, draw_circuit
from QELM.evaluation.haar_mipt import apply_pair
from QELM.evaluation.qelm_classification import (
    _ridge_path,
    amplitude_states,
    angle_states,
    basis_states,
    measured_sites,
    resize_images,
    ridge_classify,
    sample_records,
    shot_features,
)
from QELM.models.circuits.stabilizer import periodic_bonds

CNOT = np.eye(4, dtype=np.complex128)[[0, 1, 3, 2]]  # control: first qubit of the pair


def _circuit(n: int, depth: int, gate: np.ndarray, mask: np.ndarray) -> HaarCircuit:
    gates = tuple(tuple(gate for _ in periodic_bonds(n, t)) for t in range(depth))
    return HaarCircuit(n=n, gates=gates, mask=mask)


def test_identity_gates_read_the_basis_state() -> None:
    n = 4
    mask = np.zeros((1, n), dtype=bool)
    mask[0] = True
    c = _circuit(n, 1, np.eye(4, dtype=np.complex128), mask)
    b = np.array([[0, 1, 1, 0], [1, 0, 0, 1]])
    bits = sample_records(c, basis_states(b), 5, np.random.default_rng(0))
    assert bits.shape == (2, 5, n)
    assert np.array_equal(bits, np.repeat(b[:, None, :], 5, axis=1))


def test_cnot_orientation_on_both_bond_types() -> None:
    # Layer 0: bonds (0,1), (2,3); layer 1: bonds (1,2), (3,0). Control = first qubit.
    n = 4
    mask = np.zeros((2, n), dtype=bool)
    mask[1] = True
    c = _circuit(n, 2, CNOT, mask)
    rng = np.random.default_rng(1)
    b = rng.integers(0, 2, (16, n))
    expect = b.copy()
    expect[:, 1] ^= expect[:, 0]
    expect[:, 3] ^= expect[:, 2]
    expect[:, 2] ^= expect[:, 1]
    expect[:, 0] ^= expect[:, 3]
    bits = sample_records(c, basis_states(b), 2, rng)
    assert np.array_equal(bits[:, 0], expect)
    assert np.array_equal(bits[:, 1], expect)


def test_born_frequencies_match_the_exact_probability() -> None:
    n = 4
    rng = np.random.default_rng(2)
    full = draw_circuit(n, 0.0, 1, rng)
    mask = np.zeros((1, n), dtype=bool)
    mask[0, 1] = True
    c = HaarCircuit(n=n, gates=full.gates, mask=mask)
    psi = angle_states(rng.uniform(0, np.pi, (1, n)))[0]
    phi = psi.copy()
    for (a, b), g in zip(periodic_bonds(n, 0), c.gates[0], strict=True):
        phi = apply_pair(phi, n, a, b, g)
    p1 = float(np.sum(np.abs(phi.reshape(2, 2, -1)[:, 1]) ** 2))
    shots = 20000
    bits = sample_records(c, psi[None], shots, rng, dtype=np.complex128)
    freq = bits.mean()
    assert abs(freq - p1) < 4 * np.sqrt(p1 * (1 - p1) / shots)


def test_records_are_reproducible_and_binary() -> None:
    c = draw_circuit(6, 0.3, 12, np.random.default_rng(3))
    s = basis_states(np.random.default_rng(4).integers(0, 2, (3, 6)))
    a = sample_records(c, s, 7, np.random.default_rng(5), batch=4)
    b = sample_records(c, s, 7, np.random.default_rng(5), batch=4)
    assert np.array_equal(a, b)
    assert a.shape == (3, 7, int(c.mask.sum()))
    assert set(np.unique(a).tolist()) <= {0, 1}
    assert len(measured_sites(c)) == a.shape[2]


def test_sample_records_rejects_bad_input() -> None:
    c = draw_circuit(4, 0.5, 2, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_records(c, np.ones((2, 8)), 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_records(c, np.ones((2, 16)), 0, np.random.default_rng(0))


def test_encodings() -> None:
    theta = np.array([[0.3, 1.2, 2.5]])
    psi = angle_states(theta)[0]
    ref = np.array([1.0])
    for t in theta[0]:
        ref = np.kron(ref, [np.cos(t / 2), np.sin(t / 2)])
    assert np.allclose(psi, ref)
    assert np.allclose(
        angle_states(np.full((1, 3), np.pi))[0], basis_states([[1, 1, 1]])[0]
    )
    amp = amplitude_states(np.arange(1.0, 9.0)[None])
    assert np.isclose(np.linalg.norm(amp), 1.0)
    with pytest.raises(ValueError):
        amplitude_states(np.ones((1, 6)))
    # Qubit 0 is the most significant bit.
    assert np.argmax(np.abs(basis_states([[1, 0, 0]])[0])) == 4


def test_resize_images() -> None:
    rng = np.random.default_rng(6)
    img = rng.random((2, 28 * 28))
    half = resize_images(img, 14)
    blocks = img.reshape(2, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(2, -1)
    assert np.allclose(half, blocks)
    assert np.allclose(resize_images(np.ones((1, 784)), 64), 1.0)
    assert np.isclose(resize_images(img, 8).mean(), img.mean(), rtol=1e-12)


def test_shot_features() -> None:
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, (3, 5, 4)).astype(np.uint8)
    s = 1.0 - 2.0 * bits
    f1 = shot_features(bits, 1, 2)
    assert np.allclose(f1, s[:, :2].mean(axis=1))
    f2 = shot_features(bits, 2)
    assert f2.shape == (3, 4 + 6)
    assert np.allclose(f2[:, 4], (s[:, :, 0] * s[:, :, 1]).mean(axis=1))
    assert np.allclose(f2[:, -1], (s[:, :, 2] * s[:, :, 3]).mean(axis=1))
    with pytest.raises(ValueError):
        shot_features(bits, 3)
    with pytest.raises(ValueError):
        shot_features(bits, 1, 6)


def test_ridge_primal_and_dual_agree() -> None:
    rng = np.random.default_rng(8)
    x = rng.normal(size=(30, 12))
    y = rng.normal(size=30)
    e = rng.normal(size=(5, 12))
    alphas = np.array([0.1, 1.0, 10.0])
    primal = _ridge_path(x, y, e, alphas)
    # Duplicate the features with a tiny copy: the dual route is taken (d > n).
    wide = np.concatenate([x, x, x], axis=1)
    dual = _ridge_path(wide, y, np.concatenate([e, e, e], axis=1), 3 * alphas)
    assert np.allclose(primal, dual, atol=1e-8)


def test_ridge_classify_separable_and_chance() -> None:
    rng = np.random.default_rng(9)
    x = rng.normal(size=(400, 5))
    y = (x[:, 0] > 0).astype(int)
    fit = ridge_classify(x[:300], y[:300], x[300:], y[300:])
    assert fit.accuracy > 0.88
    noise = rng.normal(size=(400, 5))
    fit = ridge_classify(noise[:300], y[:300], noise[300:], y[300:])
    assert 0.35 < fit.accuracy < 0.65


def _load_run() -> object:
    path = (
        Path(__file__).resolve().parents[1] / "experiments/qelm_classification/run.py"
    )
    spec = importlib.util.spec_from_file_location("qelm_classification_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task", ["basis"])
def test_run_job_smoke(task: str) -> None:
    run = _load_run()
    rec = run.run_job(  # type: ignore[attr-defined]
        {
            "task": task,
            "n": 4,
            "p": 0.5,
            "circuit": 0,
            "shots": [1, 4],
            "orders": [1, 2],
            "train": 40,
            "test": 20,
            "depth_factor": 1,
            "seed": 0,
            "mnist_root": "data/mnist",
        }
    )
    assert rec["n_bits"] > 0
    assert len(rec["results"]) == 4 * 4
    for r in rec["results"]:
        assert 0.0 <= r["accuracy"] <= 1.0


def test_local_label_is_learned_at_p1() -> None:
    # Every site measured after the first half-layer: the record holds b_0's
    # information (Haar gate on (0, 1) then measurement of both qubits).
    run = _load_run()
    rec = run.run_job(  # type: ignore[attr-defined]
        {
            "task": "basis",
            "n": 4,
            "p": 1.0,
            "circuit": 0,
            "shots": [64],
            "orders": [2],
            "train": 200,
            "test": 100,
            "depth_factor": 1,
            "seed": 0,
            "mnist_root": "data/mnist",
        }
    )
    local = [r for r in rec["results"] if r["kind"] == "local"]
    assert local[0]["accuracy"] > 0.75


def test_kernel_path_equals_primal_ridge() -> None:
    from QELM.evaluation.qelm_classification import _kernel_paths

    rng = np.random.default_rng(10)
    x = rng.normal(size=(20, 50))
    e = rng.normal(size=(7, 50))
    y = rng.normal(size=(20, 2))
    alphas = np.array([0.5, 5.0])
    full = np.arange(20)
    ker = _kernel_paths(x, e)(full, None, y, alphas)
    ref = _ridge_path(x, y, e, alphas)
    assert np.allclose(ker, ref, atol=1e-8)
    # A fold: centring on the fitting rows gives the free intercept exactly.
    fit, val = np.arange(14), np.arange(14, 20)
    sub = _kernel_paths(x, e)(fit, val, y[fit], alphas)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    zf = z[fit] - z[fit].mean(axis=0)
    for a, alpha in enumerate(alphas):
        w = np.linalg.solve(
            zf.T @ zf + alpha * np.eye(50), zf.T @ (y[fit] - y[fit].mean(0))
        )
        pred = (z[val] - z[fit].mean(axis=0)) @ w + y[fit].mean(0)
        assert np.allclose(sub[a], pred, atol=1e-8)


def test_basis_labels() -> None:
    run = _load_run()
    b = np.array([[1, 0, 1, 1]])
    y = run.basis_labels(b)  # type: ignore[attr-defined]
    kinds = run.label_kinds("basis", 4)  # type: ignore[attr-defined]
    assert y.shape == (1, len(kinds)) == (1, 4 + 2 + 4 + 1)
    assert y[0, :4].tolist() == [1, 0, 1, 1]
    assert y[0, 4:6].tolist() == [1 ^ 1, 0 ^ 1]
    assert y[0, 6:10].tolist() == [1, 1, 0, 0]  # windows {0,1},{1,2},{2,3},{3,0}
    assert y[0, -1] == 1


def test_z_coordinates_match_the_pauli_coordinates() -> None:
    from QELM.evaluation.born_spectrum import sample_effects
    from QELM.evaluation.fisher_anatomy import pauli_coordinates
    from QELM.evaluation.qelm_classification import (
        walsh_hadamard,
        z_coordinates,
        z_string_mask,
    )

    n = 4
    c = draw_circuit(n, 0.3, 6, np.random.default_rng(11))
    z = z_coordinates(c, 8, np.random.default_rng(12), dtype=np.complex128)
    e = sample_effects(c, 8, np.random.default_rng(12))
    full = pauli_coordinates(e)
    for qubits in ([0], [3], [0, 2], [1, 2, 3], [0, 1, 2, 3]):
        a = z_string_mask(n, qubits)
        idx = sum(3 * 4 ** (n - 1 - q) for q in qubits)  # digit Z = 3
        assert np.allclose(z[:, a], full[:, idx], atol=1e-10)
    assert np.allclose(z[:, 0], 1.0)
    assert np.allclose(
        walsh_hadamard(walsh_hadamard(np.arange(8.0))), 8 * np.arange(8.0)
    )
