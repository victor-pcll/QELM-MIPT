"""Order-2 readouts resolved in the distance of the pairs (issue #396)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import low_order_readout as lo
from QELM.evaluation import pair_distance as pd
from QELM.evaluation import r2_budget as rb
from QELM.evaluation import readout_locality as rl
from QELM.evaluation.clifford_ridge import (
    bit_times,
    draw_circuit,
    parity_strings,
    with_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "experiments" / "readout_locality" / "distance.py"


def clifford(n: int, p: float, seed: int):
    rng = np.random.default_rng(seed)
    return with_mask(draw_circuit(n, 2 * n, rng), rng.random((2 * n, n)), p)


def test_site_distance() -> None:
    a, b = np.array([0, 0, 1, 5]), np.array([5, 3, 1, 2])
    np.testing.assert_array_equal(pd.site_distance(a, b, 6, "periodic"), [1, 3, 0, 3])
    np.testing.assert_array_equal(pd.site_distance(a, b, 6, "open"), [5, 3, 0, 3])
    assert pd.max_distance(6, "periodic") == 3
    assert pd.max_distance(6, "open") == 5
    with pytest.raises(ValueError):
        pd.site_distance(a, b, 6, "torus")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("p", [0.1, 0.3])
def test_clifford_order2_matches_minimal_weights(seed: int, p: float) -> None:
    """Singles and all pairs equal the strings with w <= 1 and w <= 2."""
    n = 6
    circ = clifford(n, p, seed)
    r = pd.clifford_shell_cut(circ, "full")
    w = rl.min_parity_weights(circ)
    vis = rl.visible_codes(n) & (w < rl.INF)
    assert r.single[0] == pytest.approx((vis & (w <= 1)).sum() / (3**n - 1))
    assert r.order2[0] == pytest.approx((vis & (w <= 2)).sum() / (3**n - 1))
    assert r.full[0] == pytest.approx(vis.sum() / (3**n - 1))
    # The largest cut keeps every pair.
    assert r.cut_flat[-1] == pytest.approx(r.order2[0])
    assert r.cut_iid[-1] == pytest.approx(r.order2[1])
    assert np.all(np.diff(r.cut_flat) >= -1e-15)
    assert np.all(r.shell_flat <= r.cut_flat + 1e-15)


def test_clifford_pair_strings_match_parity_strings() -> None:
    """Alive pairs and their strings agree with ``parity_strings``."""
    n = 6
    circ = clifford(n, 0.25, 4)
    a_map, b_map = rl.parity_linear_maps(circ)
    keys = pd._keys(b_map)
    nb = keys.size
    rng = np.random.default_rng(0)
    sets = [tuple(sorted(rng.choice(nb, 2, replace=False))) for _ in range(300)]
    strings, alive = parity_strings(circ, sets)
    for (b, c), al, s in zip(sets, alive, strings, strict=True):
        mine = bool(np.array_equal(a_map[:, b], a_map[:, c]))
        assert mine == bool(al)
        if al:
            want = int(pd._keys(np.asarray(s, dtype=bool)[:, None])[0])
            assert keys[b] ^ keys[c] == want


def test_clifford_final_record() -> None:
    """Final readout only: the full term is the group of the final parities."""
    n = 4
    circ = clifford(n, 0.0, 1)
    r = pd.clifford_shell_cut(circ, "final")
    # Without measurement every final parity survives: 2^n - 1 strings.
    steps, _ = bit_times(circ)
    assert np.sum(steps == circ.T) == n
    a_map, b_map = rl.parity_linear_maps(circ)
    keys = pd.span_keys(a_map[:, steps == circ.T], pd._keys(b_map)[steps == circ.T])
    assert keys.size == 2**n
    assert r.full == pd._r2(keys, n)
    assert r.cut_flat[-1] <= r.full[0] + 1e-15


def test_skip_full_term() -> None:
    r = pd.clifford_shell_cut(clifford(6, 0.2, 0), "full", full=False)
    assert np.isnan(r.full[0])


@pytest.mark.parametrize("record", ["full", "final"])
def test_dense_shell_cut_matches_low_order(record: str) -> None:
    n = 4
    rng = np.random.default_rng(3)
    circ = ff.draw_circuit(n, 2 * n, 0.3, "haar", rng)
    r = pd.dense_shell_cut(circ, record)
    w = ff.input_weights(n, "xz")
    count, total = lo.visible_total(n)
    steps, _ = pd.ff_bit_sites(circ)
    idx = np.arange(steps.size) if record == "full" else np.flatnonzero(steps == 2 * n)
    subsets = [(int(i),) for i in idx] + [
        (int(a), int(b)) for k, a in enumerate(idx) for b in idx[k + 1 :]
    ]
    t2 = lo.span_terms(lo.parity_rows(circ, subsets), w)
    assert r.order2 == pytest.approx((t2.rank / count, t2.wtrace / total))
    assert r.cut_flat[-1] == pytest.approx(r.order2[0])
    if record == "full":
        tf = lo.span_terms(rb.effect_basis(circ), w)
        assert r.full == pytest.approx((tf.rank / count, tf.wtrace / total))
    assert np.all(np.diff(r.cut_iid) >= -1e-12)
    assert r.order2[1] <= r.full[1] + 1e-12


def test_script_reproducible(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("distance", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--n", "4", "--circuits", "2", "--workers", "1", "--p", "0", "0.3"]
    for fam in ("clifford", "haar"):
        mod.main([*args, "--family", fam, "--out", str(tmp_path / "a")])
        mod.main([*args, "--family", fam, "--out", str(tmp_path / "b")])
        a = np.load(tmp_path / "a" / f"distance_{fam}_N4.npz")
        b = np.load(tmp_path / "b" / f"distance_{fam}_N4.npz")
        np.testing.assert_allclose(a["cut"], b["cut"])
        assert a["scalars"].shape == (2, 2, 2, 2, 3)


# ---------------------------------------------------------------------------
# Confined targets in the measurement basis (issue #397)
# ---------------------------------------------------------------------------

TARGETS = REPO_ROOT / "experiments" / "readout_locality" / "targets.py"


def test_z_targets() -> None:
    keys, support = pd.z_targets(4, "periodic")
    assert keys.size == 8 and list(support) == [1] * 4 + [2] * 4
    assert keys[0] == 1 << 4 and keys[-1] == (1 << 7) | (1 << 4)
    keys, support = pd.z_targets(4, "open")
    assert keys.size == 7 and support.sum() == 4 + 6


def test_code_index() -> None:
    # Z on site 0 (most significant), X on the last site.
    assert pd.code_index(3, 1 << 3) == 3 * 16
    assert pd.code_index(3, 1 << 2) == 1
    assert pd.code_index(3, (1 << 2) | (1 << 5)) == 2


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("p", [0.1, 0.3])
def test_clifford_targets_match_minimal_weights(seed: int, p: float) -> None:
    """In ``G``, order 1 and order 2 are ``w < inf``, ``w <= 1``, ``w <= 2``."""
    n = 6
    circ = clifford(n, p, seed)
    keys, _ = pd.z_targets(n, "periodic")
    out = pd.clifford_targets(circ, keys, "full")
    w = rl.min_parity_weights(circ)
    # min_parity_weights is indexed by the per-site codes (I, X, Z, Y).
    code = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}
    wt = np.array(
        [
            w[tuple(code[(int(k) >> i) & 1, (int(k) >> (n + i)) & 1] for i in range(n))]
            for k in keys
        ]
    )
    np.testing.assert_array_equal(out[:, 0], wt < rl.INF)
    np.testing.assert_array_equal(out[:, 1], wt <= 1)
    np.testing.assert_array_equal(out[:, 2], wt <= 2)
    np.testing.assert_array_equal(out[:, -1], out[:, 2])
    assert np.all(np.diff(out[:, 3:], axis=1) >= 0)
    assert np.all(out[:, 2] <= out[:, 0])


def test_in_effect_group_matches_span() -> None:
    circ = clifford(6, 0.2, 5)
    a_map, b_map = rl.parity_linear_maps(circ)
    keys = pd._keys(b_map)
    group = set(pd.span_keys(a_map, keys).tolist())
    probe = np.arange(1, 4**6, 37)
    want = np.array([int(t) in group for t in probe])
    np.testing.assert_array_equal(pd.in_effect_group(a_map, keys, probe), want)


@pytest.mark.parametrize("record", ["full", "final"])
def test_dense_targets_match_low_order(record: str) -> None:
    n = 4
    circ = ff.draw_circuit(n, 2 * n, 0.3, "haar", np.random.default_rng(7))
    keys, _ = pd.z_targets(n, "open")
    out = pd.dense_targets(circ, keys, record)
    w = ff.input_weights(n, "xz")
    vis = np.flatnonzero(w > 0)[1:]
    pos = [int(np.searchsorted(vis, pd.code_index(n, int(k)))) for k in keys]
    steps, _ = pd.ff_bit_sites(circ)
    idx = np.arange(steps.size) if record == "full" else np.flatnonzero(steps == 2 * n)
    subsets = [(int(i),) for i in idx] + [
        (int(a), int(b)) for k, a in enumerate(idx) for b in idx[k + 1 :]
    ]
    d2 = lo.projector_diagonal(lo.parity_rows(circ, subsets), w)
    np.testing.assert_allclose(out[:, 2], d2[pos], atol=1e-9)
    np.testing.assert_allclose(out[:, -1], out[:, 2], atol=1e-9)
    assert np.all(out[:, 1] <= out[:, 2] + 1e-9)
    assert np.all(out[:, 2] <= out[:, 0] + 1e-9)
    assert np.all((out >= -1e-9) & (out <= 1 + 1e-9))


def test_targets_script_reproducible(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("targets", TARGETS)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--n", "4", "--circuits", "2", "--workers", "1", "--p", "0", "0.3"]
    for fam, nt in (("clifford", 8), ("haar", 7)):
        for d in ("a", "b"):
            mod.main([*args, "--family", fam, "--out", str(tmp_path / d)])
        a = np.load(tmp_path / "a" / f"targets_{fam}_N4.npz")
        b = np.load(tmp_path / "b" / f"targets_{fam}_N4.npz")
        np.testing.assert_allclose(a["r2"], b["r2"])
        assert a["r2"].shape[:4] == (2, 2, 2, nt)
