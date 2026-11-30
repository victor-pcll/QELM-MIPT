"""Readouts of order 1 and 2 against the full record (issue #394)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import low_order_readout as lo
from QELM.evaluation import r2_budget as rb

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "experiments" / "readout_locality" / "order2.py"


def load_script():
    spec = importlib.util.spec_from_file_location("order2", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("kind", ["haar", "clifford"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parity_rows_match_dense_evolution(kind: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    circ = ff.draw_circuit(3, 4, 0.4, kind, rng)
    subsets = ff.parity_subsets(ff.n_bits(circ), 3)
    fast = lo.parity_rows(circ, subsets)
    dense = rb.parity_operator_rows(circ, subsets)
    np.testing.assert_allclose(fast, dense, atol=1e-12)


def test_parity_rows_match_records() -> None:
    """Rows reproduce the Walsh operators built from the listed records."""
    rng = np.random.default_rng(5)
    circ = ff.draw_circuit(3, 3, 0.5, "haar", rng)
    nb = ff.n_bits(circ)
    subsets = ff.parity_subsets(nb, 2)
    recs = ff.enumerate_records(circ)
    ops = ff.walsh_operators(recs, subsets)
    np.testing.assert_allclose(
        lo.parity_rows(circ, subsets), ff.pauli_vectors(ops).real, atol=1e-10
    )


@pytest.mark.parametrize("kind", ["haar", "clifford"])
def test_budget_matches_recursive_budget(kind: str) -> None:
    """Trace formulas equal the mean over many isotropic / iid targets."""
    n = 3
    rng = np.random.default_rng(11)
    circ = ff.draw_circuit(n, 2 * n, 0.3, kind, rng)
    w = ff.input_weights(n, "xz")
    nb = ff.n_bits(circ)
    full = lo.span_terms(rb.effect_basis(circ), w)
    low = [
        lo.span_terms(lo.parity_rows(circ, ff.parity_subsets(nb, k)), w) for k in (1, 2)
    ]
    out = lo.budget_from_terms(full, low, n)
    for prior in ("flat", "iid"):
        g = rb.draw_whitened_targets(n, 40000, prior, rng)
        b = rb.recursive_budget(circ, (1, 2), g)
        # Ratio of means (trace formula) against the sampled targets.
        var = np.sum(g**2, axis=1)
        ec = np.sum(b.circuit * var) / var.sum()
        er = (b.readout * var).sum(axis=1) / var.sum()
        assert out[prior]["circuit"] == pytest.approx(ec, abs=0.01)
        np.testing.assert_allclose(out[prior]["readout"], er, atol=0.01)


def test_budget_sums_to_one_and_is_nested() -> None:
    n = 4
    rng = np.random.default_rng(3)
    circ = ff.draw_circuit(n, 2 * n, 0.25, "haar", rng)
    w = ff.input_weights(n, "xz")
    nb = ff.n_bits(circ)
    full = lo.span_terms(rb.effect_basis(circ), w)
    low = [
        lo.span_terms(lo.parity_rows(circ, ff.parity_subsets(nb, k)), w) for k in (1, 2)
    ]
    assert low[0].rank <= low[1].rank <= full.rank
    out = lo.budget_from_terms(full, low, n)
    for prior in ("flat", "iid"):
        o = out[prior]
        total = o["circuit"] + np.asarray(o["readout"]) + np.asarray(o["r2"])
        np.testing.assert_allclose(total, 1.0, atol=1e-12)
        assert np.all(np.diff(np.asarray(o["readout"])) <= 1e-12)


def test_no_measurement_final_readout_only() -> None:
    """At p = 0 the parities of k final bits are the Z strings of weight <= k."""
    n = 3
    rng = np.random.default_rng(0)
    circ = ff.draw_circuit(n, 2 * n, 0.0, "clifford", rng)
    rows = lo.parity_rows(circ, ff.parity_subsets(n, 2))
    assert rows.shape == (n + n * (n - 1) // 2, 4**n)
    # Unitary evolution: each row stays a unit-norm Pauli vector.
    np.testing.assert_allclose(np.sum(rows**2, axis=1), 1.0, atol=1e-12)


def test_span_terms_empty_and_visible_total() -> None:
    w = ff.input_weights(2, "xz")
    assert lo.span_terms(None, w) == lo.SpanTerms(0, 0.0)
    assert lo.visible_total(2) == (8, pytest.approx(np.sum(w[1:])))


def test_script_reproducible(tmp_path: Path) -> None:
    mod = load_script()
    args = ["--n", "3", "--circuits", "2", "--workers", "1", "--p", "0", "0.3"]
    mod.main([*args, "--out", str(tmp_path / "a")])
    mod.main([*args, "--out", str(tmp_path / "b")])
    a = np.load(tmp_path / "a" / "order2_N3.npz")
    b = np.load(tmp_path / "b" / "order2_N3.npz")
    np.testing.assert_array_equal(a["rank"], b["rank"])
    np.testing.assert_allclose(a["wtr"], b["wtr"])
    assert a["rank"].shape == (2, 2, 2, 3)
    assert np.all(a["rank"][..., 0] <= a["rank"][..., 1])
    assert np.all(a["rank"][..., 1] <= a["rank"][..., 2])


def test_projector_diagonal_clifford_is_binary() -> None:
    rng = np.random.default_rng(7)
    circ = ff.draw_circuit(3, 6, 0.3, "clifford", rng)
    w = ff.input_weights(3, "xz")
    rows = lo.parity_rows(circ, ff.parity_subsets(ff.n_bits(circ), 2))
    d = lo.projector_diagonal(rows, w)
    assert d.shape == (3**3 - 1,)
    np.testing.assert_allclose(d * (1 - d), 0.0, atol=1e-10)
    haar = ff.draw_circuit(3, 6, 0.3, "haar", rng)
    rows = lo.parity_rows(haar, ff.parity_subsets(ff.n_bits(haar), 2))
    dh = lo.projector_diagonal(rows, w)
    assert np.all((dh > -1e-12) & (dh < 1 + 1e-12))
    assert np.any((dh > 1e-3) & (dh < 1 - 1e-3))
