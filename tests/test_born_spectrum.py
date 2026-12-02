"""Tests of the Born-weighted Fisher frame (issue #407)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation.born_spectrum import (
    HaarCircuit,
    draw_circuit,
    effective_dimension,
    frame_moments,
    frame_spectrum,
    gram,
    sample_effects,
)
from QELM.evaluation.haar_mipt import apply_pair
from QELM.models.circuits.stabilizer import periodic_bonds


def _dense_kraus(
    circuit: HaarCircuit, outcomes: dict[tuple[int, int], int]
) -> np.ndarray:
    """Slow reference: ``K_m`` from full matrices (qubit 0 most significant)."""
    n = circuit.n
    dim = 2**n
    k = np.eye(dim, dtype=complex)
    for t in range(circuit.depth):
        for (a, b), gate in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
            k = apply_pair(k.T, n, a, b, gate).T
        for site in np.flatnonzero(circuit.mask[t]):
            bit = (np.arange(dim) >> (n - 1 - site)) & 1
            k = np.diag((bit == outcomes[(t, int(site))]).astype(float)) @ k
    return k


def _exact_frame(circuit: HaarCircuit) -> np.ndarray:
    """Exact non-zero eigenvalues of ``J`` by enumerating every record."""
    n = circuit.n
    dim = 2**n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    effects, probs = [], []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        k = _dense_kraus(circuit, dict(zip(slots, bits, strict=True)))
        e = k.conj().T @ k
        tr = np.trace(e).real
        if tr < 1e-14:
            continue
        effects.append(e / tr)
        probs.append(tr / dim)
    g = gram(np.array(effects))
    w = np.sqrt(np.array(probs))
    return np.sort(np.clip(np.linalg.eigvalsh(w[:, None] * g * w[None, :]), 0, None))[
        ::-1
    ]


def test_effects_are_normalised_hermitian() -> None:
    rng = np.random.default_rng(1)
    c = draw_circuit(4, 0.3, 8, rng)
    e = sample_effects(c, 40, rng, batch=7)
    assert e.shape == (40, 16, 16)
    np.testing.assert_allclose(np.trace(e, axis1=1, axis2=2), 1.0, atol=1e-12)
    np.testing.assert_allclose(e, np.conj(np.swapaxes(e, 1, 2)), atol=1e-12)
    assert np.all(np.linalg.eigvalsh(e) > -1e-12)


def test_unitary_and_projective_limits() -> None:
    rng = np.random.default_rng(2)
    e = sample_effects(draw_circuit(4, 0.0, 6, rng), 5, rng)
    np.testing.assert_allclose(np.diag(gram(e)), 0.0, atol=1e-10)  # W = 0
    e = sample_effects(draw_circuit(4, 1.0, 3, rng), 5, rng)
    np.testing.assert_allclose(np.diag(gram(e)), 15.0, atol=1e-9)  # pure: W = 2^N - 1


def test_seed_reproducibility() -> None:
    a = sample_effects(
        draw_circuit(4, 0.2, 6, np.random.default_rng(3)), 6, np.random.default_rng(4)
    )
    b = sample_effects(
        draw_circuit(4, 0.2, 6, np.random.default_rng(3)), 6, np.random.default_rng(4)
    )
    np.testing.assert_array_equal(a, b)


def test_born_mean_is_maximally_mixed() -> None:
    rng = np.random.default_rng(5)
    c = draw_circuit(4, 0.3, 6, rng)
    e = sample_effects(c, 4000, rng)
    np.testing.assert_allclose(e.mean(axis=0), np.eye(16) / 16, atol=0.01)


def test_sampled_frame_matches_enumeration() -> None:
    rng = np.random.default_rng(6)
    c = draw_circuit(4, 0.0, 4, rng)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 3] = mask[1, 0] = mask[2, 1] = mask[3, 3] = mask[3, 0] = True
    c = HaarCircuit(n=4, gates=c.gates, mask=mask)  # bond (3, 0) is used at odd t
    exact = _exact_frame(c)
    e = sample_effects(c, 6000, rng)
    mu = frame_spectrum(e)
    tr, tr2 = frame_moments(gram(e))
    assert tr == pytest.approx(exact.sum(), rel=0.05)
    assert tr2 == pytest.approx(np.sum(exact**2), rel=0.05)  # unbiased Tr J^2
    assert mu.sum() == pytest.approx(exact.sum(), rel=0.05)  # Tr J = E[W]
    assert (exact > 1e-10).sum() == (mu > 1e-8).sum()  # same rank
    for lam in (0.01, 0.1, 1.0):
        assert effective_dimension(mu, lam) == pytest.approx(
            effective_dimension(exact, lam), rel=0.05
        )


def test_effective_dimension() -> None:
    mu = np.array([1.0, 0.5, 0.0])
    assert effective_dimension(mu, 0.5) == pytest.approx(1 / 1.5 + 0.5)
    np.testing.assert_allclose(effective_dimension(mu, [1e-12, 1e12]), [2.0, 1.5e-12])
    with pytest.raises(ValueError):
        effective_dimension(mu, 0.0)


def test_draw_circuit_validation() -> None:
    with pytest.raises(ValueError):
        draw_circuit(5, 0.1, 4, np.random.default_rng(0))
    with pytest.raises(ValueError):
        draw_circuit(4, 0.1, 0, np.random.default_rng(0))


def _load(name: str):  # type: ignore[no-untyped-def]
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments" / "born_budget" / name
    spec = importlib.util.spec_from_file_location(f"born_budget_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_and_analyse_smoke() -> None:
    run = _load("run.py")
    analyse = _load("analyse.py")
    out = run.one_circuit((4, 0.3, 8, 32, 0, 0))
    assert len(out["mu"]) == 32 and len(out["mu_half"]) == 16
    # Tr J_S equals the mean Fourier weight of the sampled records.
    assert sum(out["mu"]) == pytest.approx(np.mean(out["weight"]), rel=1e-8)
    fake = {"n": 4, "records": 32, "runs": {"0.3000": [out, out]}}
    p, mean, err = analyse.eta_curves(fake, np.array([0.1, 1.0]))
    assert p.tolist() == [0.3] and mean.shape == (1, 2)
    np.testing.assert_allclose(err, 0.0, atol=1e-12)
    pa, ya, _ = analyse.anneal_curve(fake)
    assert ya[0] == pytest.approx((1 + np.mean(out["weight"])) / 16)


def test_gram_blocks_and_moments() -> None:
    rng = np.random.default_rng(7)
    e = sample_effects(draw_circuit(4, 0.3, 6, rng), 10, rng)
    np.testing.assert_allclose(gram(e, block=3), gram(e, block=64), atol=1e-12)
    single = gram(e.astype(np.complex64), block=4)
    np.testing.assert_allclose(single, gram(e), atol=1e-4)
    g = gram(e)
    tr, tr2 = frame_moments(g)
    assert tr == pytest.approx(np.mean(np.diag(g)))
    off = g[~np.eye(10, dtype=bool)]
    assert tr2 == pytest.approx(np.mean(off**2))
