"""Tests of the amplitude encoding, real against complex (#455)."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
import stim  # type: ignore[import-untyped]

from QELM.evaluation.amplitude_encoding import (
    clifford_amplitude_sample,
    clifford_weights,
    delta_from_weight,
    haar_amplitude_sample,
    input_weight,
    normalised_score,
    one_shot_r2,
    pure_reference,
    purity_weight,
    symmetric_weight,
    transpose_overlap,
    visible_count,
    y_even,
)
from QELM.evaluation.clifford_ridge import (
    CliffordQELM,
    _reference_group,
    body_program,
    draw_circuit,
)
from QELM.evaluation.weight_spectrum import (
    _pack,
    _span,
    clifford_weight_sample,
    haar_weight_sample,
)
from QELM.models.circuits.stabilizer import stabilizer_matrix

PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _strings(n: int) -> list[tuple[str, np.ndarray]]:
    out = []
    for letters in itertools.product("IXYZ", repeat=n):
        out.append(("".join(letters), reduce(np.kron, [PAULI[c] for c in letters])))
    return out


def _random_state(n: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    dim = 2**n
    a = rng.normal(size=(dim, rank)) + 1j * rng.normal(size=(dim, rank))
    rho = a @ a.conj().T
    return rho / np.trace(rho).real


@pytest.mark.parametrize("rank", [1, 3, 8])
def test_symmetric_and_antisymmetric_weights_match_pauli_expansion(rank: int) -> None:
    n = 3
    rho = _random_state(n, rank, np.random.default_rng(rank))
    w_sym = w_anti = 0.0
    for name, p in _strings(n):
        if name == "I" * n:
            continue
        c2 = abs(np.trace(rho @ p)) ** 2
        if name.count("Y") % 2:
            w_anti += c2
        else:
            w_sym += c2
    w, q = purity_weight(rho), transpose_overlap(rho)
    assert w == pytest.approx(w_sym + w_anti, rel=1e-10)
    assert symmetric_weight(w, q) == pytest.approx(w_sym, rel=1e-10)
    assert (w - q) / 2 == pytest.approx(w_anti, abs=1e-10)
    # transpose invariance (the Haar sampler works with rho^T)
    assert transpose_overlap(rho.T) == pytest.approx(q, rel=1e-12)


def test_real_state_has_q_equal_w_and_mixed_state_zero() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 2))
    rho = a @ a.T
    rho /= np.trace(rho)
    assert transpose_overlap(rho) == pytest.approx(purity_weight(rho))
    mixed = np.eye(8) / 8
    assert purity_weight(mixed) == pytest.approx(0.0, abs=1e-12)
    assert transpose_overlap(mixed) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("field", ["complex", "real"])
def test_input_second_moments(field: str) -> None:
    """``E[r_a r_b]`` of Gaussian amplitude inputs, Monte Carlo at ``N = 2``."""
    n, dim, samples = 2, 4, 200_000
    rng = np.random.default_rng(11)
    x = rng.normal(size=(samples, dim))
    if field == "complex":
        x = x + 1j * rng.normal(size=(samples, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    strings = [(s, p) for s, p in _strings(n) if s != "II"]
    r = np.stack([np.einsum("si,ij,sj->s", x.conj(), p, x).real for _, p in strings])
    second = r @ r.T / samples
    w = input_weight(n, field)
    for i, (name, _) in enumerate(strings):
        odd = name.count("Y") % 2 == 1
        expect = 0.0 if (field == "real" and odd) else w
        assert second[i, i] == pytest.approx(expect, abs=4e-3)
    off = second - np.diag(np.diag(second))
    assert np.max(np.abs(off)) < 4e-3
    assert np.max(np.abs(r.mean(axis=1))) < 4e-3


@pytest.mark.parametrize("field", ["complex", "real"])
def test_one_shot_r2_matches_direct_conditional_means(field: str) -> None:
    """The formula equals ``sum_m Pr(m) sum_a E[r_a | m]^2 / sum_a Var r_a``.

    The conditional means are computed exactly from fourth moments of the
    Gaussian (real or complex) inputs, for a random POVM at ``N = 2``.
    """
    n, dim = 2, 4
    rng = np.random.default_rng(3)
    # POVM from a random isometry: E_m = V_m^dagger V_m, four outcomes
    v = rng.normal(size=(4 * dim, dim)) + 1j * rng.normal(size=(4 * dim, dim))
    q_, _ = np.linalg.qr(v)
    effects = [
        q_[m * dim : (m + 1) * dim].conj().T @ q_[m * dim : (m + 1) * dim]
        for m in range(4)
    ]
    assert np.allclose(sum(effects), np.eye(dim))
    strings = [(s, p) for s, p in _strings(n) if s != "II"]
    real = field == "real"
    norm = dim * (dim + 2) if real else dim * (dim + 1)

    def moment(a: np.ndarray, b: np.ndarray) -> complex:
        # E[<x|A|x><x|B|x>] for unit Gaussian x
        val = np.trace(a) * np.trace(b) + np.trace(a @ b)
        if real:
            val += np.trace(a @ b.T)
        return val / norm

    num = 0.0
    for e in effects:
        pm = np.trace(e).real / dim
        for name, p in strings:
            if real and name.count("Y") % 2:
                continue
            num += abs(moment(p, e)) ** 2 / pm
    den = sum(
        moment(p, p).real for name, p in strings if not (real and name.count("Y") % 2)
    )
    direct = num / den
    ws, qs, probs = [], [], []
    for e in effects:
        rho = e / np.trace(e).real
        ws.append(purity_weight(rho))
        qs.append(transpose_overlap(rho))
        probs.append(np.trace(e).real / dim)
    # one_shot_r2 averages over records drawn with Pr(m): weight by hand
    vis = np.array(ws) if not real else symmetric_weight(ws, qs)
    formula = (
        input_weight(n, field) * float(np.dot(probs, vis)) / visible_count(n, field)
    )
    assert formula == pytest.approx(direct, rel=1e-10)
    # and one_shot_r2 on a sample that repeats records in proportion to Pr(m)
    counts = np.rint(np.array(probs) * 1e6).astype(int)
    w_rep = np.repeat(ws, counts)
    q_rep = np.repeat(qs, counts)
    assert one_shot_r2(w_rep, q_rep, n, field) == pytest.approx(direct, rel=1e-5)


@pytest.mark.parametrize("field", ["complex", "real"])
def test_haar_pure_records_give_score_one(field: str) -> None:
    n, dim = 3, 8
    rng = np.random.default_rng(5)
    ws, qs = [], []
    for _ in range(20_000):
        psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        psi /= np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj())
        ws.append(purity_weight(rho))
        qs.append(transpose_overlap(rho))
    assert np.mean(qs) == pytest.approx(2 * dim / (dim + 1) - 1, abs=0.02)
    assert normalised_score(np.array(ws), np.array(qs), n, field) == pytest.approx(
        1.0, abs=0.01
    )
    assert pure_reference(n, field) == pytest.approx(
        one_shot_r2(np.array(ws), np.array(qs), n, field), rel=0.01
    )


def test_real_pure_record_score() -> None:
    """A real pure record: the real encoding sees all of ``W``."""
    n, dim = 4, 16
    w, q = np.array([dim - 1.0]), np.array([dim - 1.0])
    assert normalised_score(w, q, n, "complex") == pytest.approx(1.0)
    assert normalised_score(w, q, n, "real") == pytest.approx(2 * (dim + 1) / (dim + 2))


def test_haar_sampler_matches_weight_spectrum() -> None:
    n, p, cps = 4, 0.2, (8, 16)
    for seed in range(5):
        out = haar_amplitude_sample(n, p, cps, np.random.default_rng(seed))
        ref = haar_weight_sample(n, p, cps, np.random.default_rng(seed))
        assert np.allclose(out[:, 0], ref.sum(axis=1) - 1.0, atol=1e-9)
        assert np.all(out[:, 1] >= -1.0 - 1e-9)
        assert np.all(out[:, 1] <= out[:, 0] + 1e-9)
        assert np.allclose(
            delta_from_weight(out[:, 0], n), n - np.log2(ref.sum(axis=1))
        )


def test_haar_sampler_is_reproducible() -> None:
    a = haar_amplitude_sample(6, 0.15, (24,), np.random.default_rng(42))
    b = haar_amplitude_sample(6, 0.15, (24,), np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_y_even_on_simple_groups() -> None:
    n = 2
    # generators [x | z]: XX and ZZ (Bell state, real) -> even
    g = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    assert y_even(g, n)
    # YY = XX * ZZ is even too; a single Y is odd
    g2 = np.array([[1, 0, 1, 0]], dtype=bool)
    assert not y_even(g2, n)
    assert y_even(np.zeros((0, 2 * n), dtype=bool), n)


@pytest.mark.parametrize("p", [0.05, 0.2, 0.5])
def test_clifford_sampler_matches_group_enumeration(p: float) -> None:
    """``(W, Q)`` from rank and parity equal the enumeration of the group."""
    n, cps = 8, (32,)
    for seed in range(6):
        out = clifford_amplitude_sample(n, p, cps, np.random.default_rng(seed))
        ref = clifford_weight_sample(n, p, cps, np.random.default_rng(seed))
        w, q = clifford_weights(out[:, 0], out[:, 1])
        assert np.allclose(w, ref.sum(axis=1) - 1.0)
        # replay the same circuit and enumerate the group's Y parities
        rng = np.random.default_rng(seed)
        gates = draw_circuit(n, cps[-1], rng)
        measured = rng.random((cps[-1], n)) < p
        sim = stim.TableauSimulator(seed=int(rng.integers(2**31)))
        sim.do_circuit(
            stim.Circuit("\n".join(f"H {n + i}\nCX {n + i} {i}" for i in range(n)))
        )
        seg = CliffordQELM(gates=gates, measured=measured)
        sim.do_circuit(stim.Circuit(body_program(seg, final=False)))
        group = _reference_group(stabilizer_matrix(sim), n)
        x = _span(_pack(group[:, :n]))
        z = _span(_pack(group[:, n:]))
        parity = np.bitwise_count(x & z) % 2
        q_enum = float(np.sum(1 - 2 * parity.astype(float)) - 1.0)
        assert q[0] == pytest.approx(q_enum)


def test_clifford_weights_edge_cases() -> None:
    w, q = clifford_weights(np.array([0, 3, 3]), np.array([1.0, 1.0, 0.0]))
    assert np.allclose(w, [0, 7, 7])
    assert np.allclose(q, [0, 7, -1])


def test_unknown_field_raises() -> None:
    with pytest.raises(ValueError):
        input_weight(2, "quaternion")
    with pytest.raises(ValueError):
        visible_count(2, "quaternion")
