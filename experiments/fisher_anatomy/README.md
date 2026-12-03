# Anatomy of the Fisher frame `J` against `p` (issue #413)

#407 measured the spectrum of the Born-weighted Fisher frame `J` of Haar
circuits, its `d_eff(lambda)` and `mu_bar = E[Tr J^2] / E[Tr J]`. This experiment
resolves `J` itself: its exact rank, how it sits in the Pauli basis, how it
differs from circuit to circuit and from its circuit average, and how it compares
with Clifford circuits.

## Setting

- **Circuit**: periodic brickwork of :mod:`QELM.evaluation.born_spectrum`, two-qubit
  Haar gates (or uniform two-qubit Cliffords), a `Z` measurement of each site with
  probability `p` after every half-layer, **no final readout**, `T = 4N`. Gates and
  measured sites are drawn once per circuit; records are drawn from it with the Born
  rule of the maximally mixed input.
- **Frame**: `c_a(m) = Tr[e_m P_a]` (`e_m = E_m / Tr E_m`, `a` the `4^N - 1`
  non-identity strings), `J = E_m[c(m) c(m)^T]`, estimated by
  `J_S = c^T c / S` on `S` records.
- **Code**: `QELM.evaluation.fisher_anatomy`. Dense `J_S` for `N <= 6`, the `S x S`
  Gram matrices of each Pauli weight for `N = 8` (same numbers, tested).
  Quadratic quantities (`Tr J^2`, block Frobenius norms, `sum_a J_aa^2`) are unbiased
  U-statistics over pairs of distinct records. The exact span dimension `D`
  (`rank J = D - 1`) comes from the backward Heisenberg recursion of #383 with
  periodic bonds (`span_dimension`, `N <= 6`).
- **Seeds**: those of `experiments/born_budget` (seed 402, same draw order). The
  first 1024 records of the `N = 4` circuits reproduce the #407 spectra (to the
  1e-6 rounding of the stored values).

| | circuits per `p` | records `S` | `p` values | rank of `J_S` |
|---|---|---|---|---|
| Haar `N = 4` | 64 | 8192 | 14 (0.04 to 0.5) | resolved (= `D - 1`) |
| Haar `N = 6` | 32 | 16384 | 12 (0.04 to 0.4) | resolved (>= 99.9 % of `D - 1`) |
| Haar `N = 8` | 16 | 2048 | 8 (0.04 to 0.4) | **S-limited** (`<= 2048 << 65535`) |
| Clifford `N = 4` | 32 | 2048 | 14 | resolved |
| Clifford `N = 6` | 16 | 4096 | 8 | resolved |

`N = 10`: only the moments `Tr J`, `Tr J^2` of #407 (10 circuits, `S = 128`).

## Exact facts (proved in `fisher_anatomy.py`, checked in `tests/test_fisher_anatomy.py`)

1. `0 <= J <= 1`: for a unit vector `v`, `O = sum_a v_a P_a` has `Tr O^2 = 2^N`, and
   `(Tr E O)^2 <= Tr E Tr E O^2` gives `v^T J v <= 1`.
2. `Tr J = E[W]`, `rank J = D - 1`.
3. **Clifford**: `c_a(m) = ±1` on the non-identity elements of one stabilizer group
   (same support for every record), `0` elsewhere, with independent signs, so `J` is a
   **diagonal projector**: every eigenvalue is 1 and
   `rank J = Tr J = PR = E[W] = 2^(N - Delta) - 1`, `mu_bar = 1`.
4. **Circuit average**: the first half-layer is a Haar 2-design on each pair, so
   `E_circuits[J]` is **diagonal** in the Pauli basis and constant on the strings with
   the same support on the first-layer pairs. One circuit's `J` is not diagonal.
5. **Exactly learned core**: a measurement with no earlier measurement in its past
   light cone reads an input observable exactly. `k` of them give `2^k - 1`
   eigenvalues of `J` equal to 1 (`unshadowed_measurements`).

## Results

Figures in `figures/`, numbers in `summary.json`. Captions in French in the project
folder (`fisher-anatomy-413/legendes.md`).

- **Three numbers of directions** (`figures/hierarchy.png`). For Haar,
  `rank J >> PR >> Tr J`: at `N = 6`, `p = 0.17`, `rank = 1007`, `PR = 221`,
  `Tr J = 49.3`. For Clifford the three are equal (checked at `N = 4` and 6:
  `mu_bar = 1.000`, diagonal fraction 1.000). `Tr J` is within a few percent of
  `2^(N - E[Delta]) - 1` at every `p` (small Jensen gap).
- **Rank** (`figures/scalars.png` a). The exact rank is **not monotonic** in `p`: it
  peaks at `p ≈ 0.12` for `N = 6` (`D - 1 = 1227`, 30 % of `4^N - 1`) and at
  `p ≈ 0.17` to 0.22 for `N = 4`, then decreases (399 at `p = 0.4`, `N = 6`). The peak
  moves to smaller `p` with `N`: the rank does not mark `p_c`. `Tr J` is monotonic.
- **Spectrum** (`figures/spectra.png`). A core of `2^k - 1` eigenvalues at 1 (the
  bound), then a continuous tail over five decades. The largest gaps of the ordered
  spectrum sit after `k = 1, 3, 7, 15`. The core count equals `2^k - 1` with `k` the
  number of unshadowed measurements in 84 to 100 % of the circuits at `N <= 6`
  (`figures/core.png`); it carries 18 to 54 % of `Tr J` at `N = 4`, 8 to 28 % at
  `N = 6`, 4 to 15 % at `N = 8`, with a minimum near `p_c`.
- **Typical eigenvalue** `mu_bar` decreases with `N` at `p_c` (0.43, 0.25, 0.15 for
  `N = 4, 6, 8`, as in #407) and has a shallow minimum at `p ≈ 0.12` to 0.16
  (`N = 6, 8`; 0.14 at `N = 10` from #407), close to `p_c`.
  `lambda_1/2` (where `alpha = 1/2`) is 2 to 10 times smaller than `mu_bar`: the
  spectrum is too broad for one scale.
- **Pauli basis** (`figures/pauli_weight.png`). One circuit's `J` is far from
  diagonal: `sum_a J_aa^2 / Tr J^2` = 5 to 20 %, the diagonal weight blocks carry 30 to
  45 % of `Tr J^2`, neighbouring weights are coupled. The trace is spread over weights
  almost like the number of strings, nearly independently of `p`; per string, low
  weights are enriched (weight 1: ×2, ×6, ×25 for `N = 4, 6, 8`). The leading
  eigenvectors have weight 1 to 2 (the core), the tail tends to the random value
  `3N/4`.
- **Circuit average** (`figures/annealed.png`). The off-diagonal part of the averaged
  `J` equals the `1/C` averaging noise of `C` circuits at every `p` (fact 4), and its
  diagonal decreases by ×3 to ×5 per first-layer pair touched. `PR(E[J])` is 50 to
  90 % of `4^N - 1`, against 1 to 10 % for one circuit: each circuit learns a small,
  circuit-specific set of directions, and the average does not describe a circuit.
- **Fluctuations** (`figures/fluctuations.png`). `Tr J` self-averages at large `p`
  (relative spread 0.1 % at `p = 0.5`, `N = 4`), `Tr J^2` and `PR` keep a 25 to 35 %
  spread at every `p`; `log2 D` spreads by 0.6 to 0.7 bit above `p_c` and up to
  1.7 bits below.

## Limits

- Exact rank and dense `J` only up to `N = 6`. At `N = 8`, `J_S` has rank at most
  `S = 2048` out of 65535 strings: its rank, its smallest eigenvalues and its largest
  one (`mu_max(J_S)` = 1.06 to 1.25 > 1, a sampling bias) are not those of `J`; the
  moments, `mu_bar`, `PR` and the block Frobenius norms are unbiased.
- `N = 10` only through the moments of #407.
- 16 to 64 circuits per point; the circuit-average statements at `N = 6` rest on 32
  circuits (consistent with the noise floor, not a proof beyond fact 4).

## Run

    experiments/fisher_anatomy/overnight.sh     # about 9 h on 4 cores, resumable
    uv run python experiments/fisher_anatomy/analyse.py \
        --born-runs experiments/born_budget/runs

The runs (`runs/`, about 100 MB) are not committed; they are in the project folder
`fisher-anatomy-413/runs/`.
