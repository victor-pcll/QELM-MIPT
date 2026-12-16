"""Gaussian simulator of monitored Majorana circuits against dense matrices (#424)."""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm, logm

from QELM.models.circuits.majorana import (
    GaussianCircuit,
    Layer,
    haar_so4,
    kitaev_monitored,
    matchgate_brickwork,
    measure_pair,
    outcome_probability,
    polarised_mode_covariance,
    quadratic_overlap,
    random_polarised_mode,
    rotate,
    run_effect,
    run_forward,
    strength_to_m,
    upper_features,
    vacuum_covariance,
)

_I2 = np.eye(2)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0, -1.0]).astype(complex)


def _majoranas(n: int) -> list[np.ndarray]:
    """Jordan-Wigner ``gamma_{2j} = Z..Z Y_j``, ``gamma_{2j+1} = Z..Z X_j``."""
    out = []
    for j in range(n):
        for op in (_Y, _X):
            mats = [_Z] * j + [op] + [_I2] * (n - j - 1)
            out.append(reduce(np.kron, mats))
    return out


def _covariance(rho: np.ndarray, gam: list[np.ndarray]) -> np.ndarray:
    n2 = len(gam)
    g = np.zeros((n2, n2))
    for a in range(n2):
        for b in range(a + 1, n2):
            g[a, b] = np.trace(rho @ (1j * gam[a] @ gam[b])).real
    return g - g.T


def _unitary(h: np.ndarray, gam: list[np.ndarray]) -> np.ndarray:
    """``U = exp(-i H)``, ``H = (i/4) gamma^T h gamma``."""
    dim = gam[0].shape[0]
    ham = np.zeros((dim, dim), dtype=complex) + sum(
        0.25j * h[a, b] * gam[a] @ gam[b]
        for a in range(len(gam))
        for b in range(len(gam))
        if h[a, b] != 0
    )
    return np.asarray(expm(-1j * ham))


def _layer_unitary(layer: Layer, gam: list[np.ndarray]) -> np.ndarray:
    n2 = len(gam)
    h = np.zeros((n2, n2))
    if layer.dense is not None:
        h = np.real(logm(layer.dense))
    elif layer.blocks is not None:
        for k, r in enumerate(layer.blocks):
            idx = [(layer.shift + 4 * k + i) % n2 for i in range(4)]
            h[np.ix_(idx, idx)] = np.real(logm(r))
    return _unitary(h, gam)


def _kraus(a: int, b: int, s: int, m: float, gam: list[np.ndarray]) -> np.ndarray:
    p = 1j * gam[a] @ gam[b]
    dim = p.shape[0]
    if m == 1.0:
        return np.asarray((np.eye(dim) + s * p) / 2)
    theta = 0.5 * np.arctanh(m)
    return np.asarray(expm(s * theta * p) / np.sqrt(2 * np.cosh(2 * theta)))


def _dense_kraus(
    circuit: GaussianCircuit, record: tuple[np.ndarray, ...], gam: list[np.ndarray]
) -> np.ndarray:
    dim = gam[0].shape[0]
    k = np.eye(dim, dtype=complex)
    for layer, outs in zip(circuit.layers, record, strict=True):
        k = _layer_unitary(layer, gam) @ k
        for (a, b), m, s in zip(layer.pairs, layer.strengths, outs, strict=True):
            k = _kraus(int(a), int(b), int(s), float(m), gam) @ k
    return k


def _random_gaussian_rho(
    n: int, gam: list[np.ndarray], rng: np.random.Generator, mixed: bool
) -> np.ndarray:
    """Random Gaussian state: rotated product of ``(1 + l_j Z_j) / 2``."""
    lam = rng.uniform(-0.9, 0.9, size=n) if mixed else np.ones(n)
    rho = reduce(np.kron, [(_I2 + lam[j] * _Z) / 2 for j in range(n)])
    a = rng.normal(size=(2 * n, 2 * n))
    u = _unitary(a - a.T, gam)
    return np.asarray(u @ rho @ u.conj().T)


def _enumerate(circuit: GaussianCircuit):
    sizes = [len(layer.pairs) for layer in circuit.layers]
    for bits in itertools.product((1, -1), repeat=sum(sizes)):
        rec, pos = [], 0
        for sz in sizes:
            rec.append(np.array(bits[pos : pos + sz], dtype=np.int8))
            pos += sz
        yield tuple(rec)


# ---------------------------------------------------------------------------


def test_jordan_wigner_conventions() -> None:
    gam = _majoranas(3)
    for a, b in itertools.product(range(6), repeat=2):
        anti = gam[a] @ gam[b] + gam[b] @ gam[a]
        assert np.allclose(anti, 2 * np.eye(8) * (a == b))
    vac = np.zeros((8, 8))
    vac[0, 0] = 1
    assert np.allclose(_covariance(vac, gam), vacuum_covariance(3))


def test_heisenberg_rotation_sign() -> None:
    """``U^dag gamma U = expm(h) gamma`` for ``H = (i/4) gamma^T h gamma``."""
    rng = np.random.default_rng(0)
    gam = _majoranas(2)
    a = rng.normal(size=(4, 4))
    h = a - a.T
    u = _unitary(h, gam)
    r = expm(h)
    for c in range(4):
        lhs = u.conj().T @ gam[c] @ u
        rhs = sum(r[c, d] * gam[d] for d in range(4))
        assert np.allclose(lhs, rhs)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("m", [0.0, 0.37, 0.8, 1.0])
def test_measure_pair_matches_dense(mixed: bool, m: float) -> None:
    rng = np.random.default_rng(1)
    n = 3
    gam = _majoranas(n)
    rho = _random_gaussian_rho(n, gam, rng, mixed)
    gamma = _covariance(rho, gam)
    for a, b in [(0, 1), (1, 2), (0, 5), (4, 2)]:
        for s in (1, -1):
            k = _kraus(a, b, s, m, gam)
            out = k @ rho @ k.conj().T
            prob = np.trace(out).real
            assert np.isclose(outcome_probability(gamma, a, b, s, m), prob)
            assert np.allclose(
                measure_pair(gamma, a, b, s, m),
                _covariance(out / prob, gam),
                atol=1e-10,
            )


def test_strength_to_m() -> None:
    for mu in (0.0, 0.2, 0.5, 1.0):
        assert np.isclose(
            strength_to_m(mu), np.tanh(2 * np.arctanh(min(mu, 1 - 1e-15)))
        )


@pytest.mark.parametrize("shift", [0, 2])
def test_block_rotation_matches_dense(shift: int) -> None:
    rng = np.random.default_rng(2)
    n = 4
    gam = _majoranas(n)
    blocks = np.stack([haar_so4(rng) for _ in range(n // 2)])
    layer = Layer(None, blocks, shift, np.zeros((0, 2), dtype=int), np.zeros(0))
    rho = _random_gaussian_rho(n, gam, rng, mixed=True)
    u = _layer_unitary(layer, gam)
    expected = _covariance(u @ rho @ u.conj().T, gam)
    got = rotate(_covariance(rho, gam), layer)
    assert np.allclose(got, expected, atol=1e-10)
    back = rotate(got, layer, inverse=True)
    assert np.allclose(back, _covariance(rho, gam), atol=1e-10)


def test_haar_so4_is_special_orthogonal() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        r = haar_so4(rng)
        assert np.allclose(r @ r.T, np.eye(4))
        assert np.isclose(np.linalg.det(r), 1.0)


def _small_matchgate(seed: int) -> GaussianCircuit:
    """``n = 4``, three half-layers, four measured sites in all."""
    rng = np.random.default_rng(seed)
    circuit = matchgate_brickwork(4, 0.0, 3, rng)
    meas = [[0, 3], [], [1, 2]]
    layers = tuple(
        Layer(
            layer.dense,
            layer.blocks,
            layer.shift,
            np.array([(2 * j, 2 * j + 1) for j in sites], dtype=int).reshape(-1, 2),
            np.ones(len(sites)),
        )
        for layer, sites in zip(circuit.layers, meas, strict=True)
    )
    return GaussianCircuit(4, layers)


@pytest.mark.parametrize(
    "circuit",
    [
        _small_matchgate(4),
        kitaev_monitored(2, 1, 0.3),
        kitaev_monitored(2, 1, 0.7, coupling=0.0, boundary="periodic"),
        GaussianCircuit(
            2, kitaev_monitored(2, 2, 0.45, boundary="periodic").layers[:5]
        ),
    ],
    ids=["matchgate", "kitaev-open", "kitaev-measure-only-pbc", "kitaev-pbc-T2"],
)
def test_effects_match_dense_enumeration(circuit: GaussianCircuit) -> None:
    """Every record: ``Gamma`` of ``e_m``, ``p_0(m) = Tr E_m / 2^L``, total 1."""
    n = circuit.n_modes
    gam = _majoranas(n)
    dim = 2**n
    total = 0.0
    seen = 0
    for rec in _enumerate(circuit):
        k = _dense_kraus(circuit, rec, gam)
        eff = k.conj().T @ k
        p0 = np.trace(eff).real / dim
        gamma_m, _, logp = run_effect(circuit, record=rec)
        if p0 < 1e-14:
            assert logp == -np.inf or np.exp(logp) < 1e-12
            continue
        seen += 1
        assert np.isclose(np.exp(logp), p0, rtol=1e-9)
        assert np.allclose(
            gamma_m, _covariance(eff / np.trace(eff).real, gam), atol=1e-9
        )
        total += p0
    assert seen > 0
    assert np.isclose(total, 1.0)


def test_forward_matches_dense_and_linear_overlap() -> None:
    """``p(m | rho)``: forward pass, dense ``Tr[E_m rho]`` and the linear formula."""
    circuit = _small_matchgate(5)
    n = circuit.n_modes
    gam = _majoranas(n)
    rng = np.random.default_rng(6)
    g_in = random_polarised_mode(n, rng)
    rho = (
        np.eye(2**n)
        + sum(
            g_in[a, b] * 1j * gam[a] @ gam[b]
            for a in range(2 * n)
            for b in range(a + 1, 2 * n)
        )
    ) / 2**n
    assert np.allclose(_covariance(rho, gam), g_in)
    assert np.linalg.eigvalsh(rho).min() > -1e-12
    total = 0.0
    for rec in _enumerate(circuit):
        k = _dense_kraus(circuit, rec, gam)
        p_dense = np.trace(k @ rho @ k.conj().T).real
        gamma_f, _, logp = run_forward(circuit, g_in, record=rec)
        gamma_m, _, logp0 = run_effect(circuit, record=rec)
        if p_dense < 1e-14:
            continue
        total += p_dense
        assert np.isclose(np.exp(logp), p_dense, rtol=1e-9)
        assert np.isclose(np.exp(logp0) * quadratic_overlap(gamma_m, g_in), p_dense)
        out = k @ rho @ k.conj().T
        assert np.allclose(gamma_f, _covariance(out / p_dense, gam), atol=1e-9)
    assert np.isclose(total, 1.0)


def test_sampling_is_reproducible_and_replayable() -> None:
    circuit = matchgate_brickwork(8, 0.2, 16, np.random.default_rng(7))
    g1, r1, l1 = run_effect(circuit, rng=np.random.default_rng(8))
    g2, r2, l2 = run_effect(circuit, rng=np.random.default_rng(8))
    assert l1 == l2 and all(np.array_equal(a, b) for a, b in zip(r1, r2, strict=True))
    g3, _, l3 = run_effect(circuit, record=r1)
    assert np.allclose(g1, g3) and np.isclose(l1, l3)
    assert np.allclose(g1, -g1.T)
    # A Gaussian effect has ||Gamma||_op <= 1.
    assert np.abs(np.linalg.eigvalsh(1j * g1)).max() <= 1 + 1e-9


def test_sampling_frequencies_match_born_law() -> None:
    """Empirical record frequencies of the reversed sampler against ``Tr E_m / 2^L``."""
    circuit = kitaev_monitored(2, 1, 0.3)
    rng = np.random.default_rng(9)
    counts: dict[bytes, int] = {}
    shots = 20000
    for _ in range(shots):
        _, rec, _ = run_effect(circuit, rng=rng)
        key = np.concatenate(rec).tobytes()
        counts[key] = counts.get(key, 0) + 1
    chi2 = 0.0
    for rec in _enumerate(circuit):
        p0 = np.exp(run_effect(circuit, record=rec)[2])
        obs = counts.get(np.concatenate(rec).tobytes(), 0)
        chi2 += (obs - shots * p0) ** 2 / (shots * p0)
    # 16 records, 15 degrees of freedom: chi2 < 40 has p > 0.999.
    assert chi2 < 40


def test_polarised_mode_inputs() -> None:
    rng = np.random.default_rng(10)
    n = 5
    d2 = n * (2 * n - 1)
    acc = np.zeros((d2, d2))
    samples = 4000
    for _ in range(samples):
        f = upper_features(random_polarised_mode(n, rng))
        assert np.isclose(f @ f, 1.0)
        acc += np.outer(f, f)
    acc /= samples
    # E[g g^T] = I / D_2: trace exact, off-diagonal small.
    assert np.isclose(np.trace(acc), 1.0)
    assert np.abs(np.diag(acc) - 1 / d2).max() < 6 * np.sqrt(2 / samples) / d2 * 3
    with pytest.raises(ValueError):
        polarised_mode_covariance(np.ones(4), np.ones(4))


def test_matchgate_brickwork_geometry() -> None:
    circuit = matchgate_brickwork(6, 1.0, 4, np.random.default_rng(11))
    assert circuit.depth == 4
    assert [layer.shift for layer in circuit.layers] == [0, 2, 0, 2]
    for layer in circuit.layers:
        assert layer.blocks is not None and layer.blocks.shape == (3, 4, 4)
        assert np.array_equal(
            layer.pairs, [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
        )
        assert np.all(layer.strengths == 1.0)
    with pytest.raises(ValueError):
        matchgate_brickwork(5, 0.1, 2, np.random.default_rng(0))


def test_projective_record_purifies_measured_site() -> None:
    circuit = matchgate_brickwork(6, 1.0, 1, np.random.default_rng(12))
    gamma, rec, _ = run_effect(circuit, rng=np.random.default_rng(13))
    # Last layer measures every site: the effect then is rotated back, still pure.
    ev = np.abs(np.linalg.eigvalsh(1j * gamma))
    assert np.allclose(ev, 1.0)
    assert len(rec[0]) == 6


def test_joint_projection_equals_sequential() -> None:
    from QELM.models.circuits.majorana import _measure_layer

    rng = np.random.default_rng(14)
    # A mixed Gaussian state: a polarised mode evolved through a monitored circuit.
    gamma, _, _ = run_forward(
        matchgate_brickwork(8, 0.1, 6, rng), random_polarised_mode(8, rng), rng=rng
    )
    pairs = np.array([[0, 1], [6, 7], [10, 11], [12, 13]])
    layer = Layer(None, None, 0, pairs, np.ones(4))
    joint, rec, lp = _measure_layer(gamma, layer, np.random.default_rng(16), None)
    seq = gamma
    lp_seq = 0.0
    for (a, b), s in zip(pairs, rec, strict=True):
        lp_seq += np.log(outcome_probability(seq, a, b, int(s), 1.0))
        seq = measure_pair(seq, a, b, int(s), 1.0)
    assert np.allclose(joint, seq, atol=1e-12)
    assert np.isclose(lp, lp_seq)
