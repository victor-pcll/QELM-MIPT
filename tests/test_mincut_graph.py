"""Tests of the space-time min cut with partition (QELM.evaluation.mincut_graph)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from QELM.evaluation import fourier_framework as ff
from QELM.evaluation import r2_budget as rb
from QELM.evaluation.born_spectrum import HaarCircuit
from QELM.evaluation.effect_rank import mincut_bits
from QELM.evaluation.mincut_graph import (
    SINK,
    SOURCE,
    hartley_mincut,
    input_bound,
    mincut,
    periodic_mincut,
    record_bound,
)


def _mask(depth: int, n: int, cells: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros((depth, n), dtype=bool)
    for t, s in cells:
        m[t, s] = True
    return m


def test_matches_library_with_final_readout() -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(2, 7))
        masks = rng.random((n, n)) < rng.random()
        assert mincut(masks, final=True).value == mincut_bits(masks)


def test_cut_edges_sum_to_value_and_separate() -> None:
    rng = np.random.default_rng(1)
    for final in (True, False):
        for _ in range(40):
            masks = rng.random((8, 4)) < 0.3
            cut = mincut(masks, final=final)
            assert sum(e.bits for e in cut.cut) == cut.value
            assert SOURCE in cut.source_side
            assert SINK not in cut.source_side or cut.value == 0


def test_bounds_hold() -> None:
    rng = np.random.default_rng(2)
    for final in (True, False):
        for _ in range(60):
            masks = rng.random((8, 4)) < rng.random()
            c = mincut(masks, final=final).value
            assert c <= record_bound(masks, final)
            assert c <= input_bound(masks)
            assert c <= 8


@pytest.mark.parametrize(
    ("cells", "final", "expected"),
    [
        ([], False, 0),
        ([(4, 2)], False, 1),
        ([(1, 1), (5, 3)], False, 2),
        ([(3, 0), (3, 1), (4, 0)], False, 2),  # three clicks, two bits
        ([], True, 4),
        ([(7, 0)], True, 4),  # last layer repeats the readout
        ([(1, 2)], True, 5),
    ],
)
def test_known_cases(cells: list[tuple[int, int]], final: bool, expected: int) -> None:
    assert mincut(_mask(8, 4, cells), final=final).value == expected


def test_zeno() -> None:
    for final in (True, False):
        assert mincut(np.ones((8, 4), dtype=bool), final=final).value == 4


def test_pruning_needed_without_readout() -> None:
    masks = _mask(8, 4, [(3, 0), (3, 1), (4, 0)])
    assert mincut(masks, final=False, prune=False).value == 3
    assert mincut(masks, final=False).value == 2


def test_single_and_pair_ranks_without_readout() -> None:
    """Exact Haar ranks: every single click gives 2, every pair gives 4."""
    rng = np.random.default_rng(3)
    n, depth = 3, 4
    base = ff.draw_circuit(n, depth, 0.0, "haar", rng)
    cells = [(t, s) for t in range(depth) for s in range(n)]
    for k, rank in ((1, 2), (2, 4)):
        for chosen in itertools.combinations(cells, k):
            masks = _mask(depth, n, list(chosen))
            basis = rb.effect_basis(ff.with_mask(base, masks), final=False)
            assert basis.shape[0] == rank == 2 ** mincut(masks, final=False).value


def test_rank_bounded_by_cut() -> None:
    rng = np.random.default_rng(4)
    for final in (True, False):
        for _ in range(30):
            c = ff.draw_circuit(3, 4, float(rng.uniform(0.1, 0.7)), "haar", rng)
            rank = rb.effect_basis(c, final=final).shape[0]
            cut = mincut(c.mask, final=final).value
            assert rank <= 2**cut
            if final:
                assert rank == 2**cut


def test_hartley_ends() -> None:
    rng = np.random.default_rng(5)
    assert hartley_mincut(8, 16, 0.0, rng) == 4
    assert hartley_mincut(8, 16, 1.0, rng) == 0
    assert hartley_mincut(8, 16, 1.0, rng, half_layers=False) == 0


# ---------------------------------------------------------------------------
# Periodic half-layer brickwork without readout (issue #422)
# ---------------------------------------------------------------------------


def _periodic_span_dim(circuit: HaarCircuit) -> int:
    """Dimension of the span of every effect ``E_m`` (all records enumerated)."""
    from QELM.evaluation.haar_mipt import apply_pair
    from QELM.models.circuits.stabilizer import periodic_bonds

    n = circuit.n
    dim = 2**n
    slots = [
        (t, int(s))
        for t in range(circuit.depth)
        for s in np.flatnonzero(circuit.mask[t])
    ]
    rows = []
    for bits in itertools.product((0, 1), repeat=len(slots)):
        out = dict(zip(slots, bits, strict=True))
        k = np.eye(dim, dtype=complex)
        for t in range(circuit.depth):
            for (a, b), g in zip(periodic_bonds(n, t), circuit.gates[t], strict=True):
                k = apply_pair(k.T, n, a, b, g).T
            for site in np.flatnonzero(circuit.mask[t]):
                bit = (np.arange(dim) >> (n - 1 - site)) & 1
                k = (bit == out[(t, int(site))])[:, None] * k
        rows.append((k.conj().T @ k).ravel())
    return int(np.linalg.matrix_rank(np.array(rows), tol=1e-9))


@pytest.mark.parametrize("seed", range(8))
def test_periodic_mincut_is_the_haar_rank(seed: int) -> None:
    """``dim span{E_m} = 2^C`` for Haar gates (so ``rank J = 2^C - 1``)."""
    from QELM.evaluation.born_spectrum import draw_circuit

    rng = np.random.default_rng(seed)
    while True:
        n = 4 if seed < 5 else 6
        c = draw_circuit(n, float(rng.choice([0.1, 0.2, 0.3, 0.5])), 4 + seed % 3, rng)
        if 1 <= c.mask.sum() <= 9:
            break
    assert _periodic_span_dim(c) == 2 ** periodic_mincut(c.mask)


def test_periodic_mincut_limits() -> None:
    n, depth = 6, 24
    assert periodic_mincut(np.zeros((depth, n), bool)) == 0  # no record
    full = np.ones((depth, n), bool)
    assert periodic_mincut(full) == 2 * n - n  # first layer leaves 1 bit per site
    with pytest.raises(ValueError):
        periodic_mincut(np.zeros((4, 5), bool))
