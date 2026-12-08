# Mutual learnability `I_2` and `I_3` of quarters from ridge scores (issue #443)

#438 showed that the source → detector score `R^2_{A->B}` (input on one site,
ridge on the records of a far region) does not peak at `p_c`: it grows with `p`
at distance 1–2, is flat at distance 4, and is exactly zero at distance `>= N/4`
for `N >= 32`. The linear combination `D_{AB} R^2_{AB} - D_A R^2_A - D_B R^2_B`
is monotone too, because it counts the products of strings read on `A` and on
`B`, which the Zeno phase reads very well. This folder takes the logarithmic
form of the scores,

    k_X = log2(1 + D_X R^2_X),

the number of independent input strings on `X` that the ridge reads, and builds
from three (or seven) scores the mutual and tripartite information of the
learned inputs,

    I_2(A:C) = k_AC - k_A - k_C,
    I_3(A:B:C) = -(k_A + k_B + k_C) + k_AB + k_AC + k_BC - k_ABC,

with `A, B, C` three consecutive quarters (`A` and `C` antipodal). In Clifford
`k_X` is the rank of the effect group inside `X` and `I_2` is the mutual
information of the references after the record: the antipodal probe of Li, Chen
and Fisher (PRB 100, 134306, 2019), read off ridge scores without any density
matrix.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run_quarters.py` (`--model clifford` or `haar`), `analyse_quarters.py` (FSS and figures, `--plot-only`) |
| Library | `QELM.evaluation.mutual_learnability` (tests: `tests/test_mutual_learnability.py`) |
| Physical model | Periodic brickwork, `Z` measurement of each site with probability `p` after every half-layer, **no final readout**, maximally mixed input (Born records) |
| Clifford | `N` = 16, 24, 32, 48, 64, 96, 128 (2000, 1500, 1500, 800, 600, 400, 300 circuits), `T = 2N` and `4N` (prefixes of one circuit), 17 values of `p` from 0.06 to 0.40, 8 positions of the quarters |
| Haar | Exact Kraus operator (`haar_mipt.evolve_kraus`, `complex64`): `N = 8` (2000 samples, `T = 2N, 4N`), `N = 12` (64 samples, `T = 2N`, 6 values of `p`) |
| ML task | Haar-random inputs, flat linear targets on the Pauli strings of `X`, `K = 1` shot, ridge at the matched `lambda` (#418): `R^2_X(K = 1) ∝ E[W_X]` |
| Issues / PRs | #443; follows #438 |

## Methodology

1. **From a score to `k_X`.** For `K << 2^N`, `D_X R^2_X(K) ∝ Tr(Pi_X J) = E[W_X(m)]`,
   with `W_X(m)` the Fourier weight of the record distribution on the non-identity
   strings supported on `X` (#418). In Clifford `W_X = 2^{k_X} - 1` exactly
   (`region_rank`, GF(2) rank of the effect group restricted to `X`). In Haar,
   `1 + W_X(m) = 2^{|X|} Tr[e_X^2]`, `e = E_m / Tr E_m` (`region_weight`, partial
   trace of `K_m^dagger K_m`), so `log2(1 + W_X) = |X| - S_2(e_X)`. A test
   simulates one Clifford circuit densely and checks `log2(1 + W_X) = k_X`.
2. **Annealed** (what the circuit-averaged `R^2_X(K = 1)` gives):
   `k~_X = log2(1 + E[W_X])`, the mean over circuits, records and positions, then
   `I_2`, `I_3`. Errors: bootstrap over samples (200 resamples).
   **Quenched**: `I_2`, `I_3` of `log2(1 + W_X)` sample by sample, then averaged
   (in Clifford: one ridge per circuit; in Haar one sample is one circuit and one
   record). Errors: standard error.
3. **FSS.** `O(p, N) = F((p - p_c) N^{1/nu})` without prefactor,
   Houdayer–Hartmann `Q` (exact zeros left out), ranges `Q <= 1.3 Q_min`.
   Peak positions: parabola through the 5 top points.

## Results and discussion

- **`I_2(A:C)`, Clifford, `T = 4N`, quenched**
  (`figures/quarters_clifford_I2_quenched.png`): a peak that narrows with `N` and
  sits at **`p_max` = 0.1604, 0.1591, 0.1588, 0.1573, 0.1584, 0.1583, 0.1588** for
  `N` = 16 to 128. Height 0.46 to 0.55 bits, slowly growing. At small `p` it
  goes to 0 with `N` (no residue from `|A| + |C| = N/2`). The free collapse puts
  `p_c` lower, 0.1527 (0.150–0.156), `nu = 1.39` (1.29–1.55), `Q_min = 6.1`,
  because the height still grows with `N`; the peak position is the cleaner
  estimator.
- **`I_2(A:C)` annealed** (directly from `R^2_X(K = 1)`,
  `figures/quarters_clifford_I2_annealed.png`): same peak (`p_max` 0.152–0.167,
  0.159 at `N = 128`, height 0.35–0.47) but noisy at large `N`. The mean of
  `2^{k_X}` is dominated by rare circuits, so below `p_c` the estimate needs
  exponentially many circuits and even goes negative within large errors.
  Collapse 0.1574 (0.141–0.168), `nu = 1.15` (0.84–1.55), `Q_min = 3.4`.
- **`-I_3`** (`figures/quarters_clifford_I3_*.png`): its value at `p_c` does not
  depend much on `N` (0.42–0.55 bits quenched at `p = 0.16`), and the
  collapse gives `p_c = 0.1593` (0.156–0.163), `nu = 1.19` (1.03–1.59) quenched,
  0.1633 / 1.26 annealed. But **`-I_3` is not maximal at `p_c`**: here the
  reference state is mixed (no final readout), so `-I_3` also vanishes at
  `p -> 0`, and its maximum sits in the mixed phase, at `p` = 0.085 (`N = 16`) to
  0.134 (`N = 128`), drifting slowly up. `-I_3` is a crossing-type order
  parameter, `I_2` the peak-type one.
- **Why `I_2` peaks.** Area-law phase: the learned strings are short, `G`
  factorises between distant quarters, `k_AC = k_A + k_C`, `I_2 -> 0`. Mixed
  phase: each quarter is almost maximally mixed (`k_X ≈ 0` for regions up to
  `N/2`), so `I_2 -> 0`. At `p_c` the generators have all lengths
  (`rho(l) ~ l^{-2}`), a finite number of them join antipodal quarters, and `I_2`
  stays finite. The log turns the factorisation `1 + W_AC = (1 + W_A)(1 + W_C)`
  into `k_AC = k_A + k_C`; the linear combination keeps `W_A W_C > 0`.
- **Haar** (`figures/quarters_haar.png`, `T = 2N`, two sizes only, so no free
  collapse): annealed `I_2(A:C)` peaks at `p ≈ 0.18–0.20` for `N = 8` (2000
  samples, broad, maximum 0.30 bits) and at `p = 0.18` for `N = 12` (64 samples,
  0.33 ± 0.02 bits), and narrows: 0.23 → 0.17 bits at `p = 0.3`. Clifford at the
  same `T = 2N` peaks at 0.165–0.18 for `N` = 16 to 32, so the shift is a
  small-size and short-time effect (at `T = 4N`, `N = 8` Haar already peaks at
  0.16). `-I_3` of `N = 8` and `N = 12` cross at `p ≈ 0.17–0.18` (annealed and
  quenched), close to the Haar `p_c ≈ 0.165–0.17` of `Delta` in this circuit
  (#378, #407). Quenched and annealed agree within errors for Haar.

## Figures

![I_2 quenched](figures/quarters_clifford_I2_quenched.png)

`quarters_clifford_I2_quenched.png` (`analyse_quarters.py`, #443). (a) Quenched
`I_2(A:C)` against `p`, `N` = 16 to 128 (light to dark blue), standard errors;
grey band: `p_c` range of the collapse. (b) Collapse. (c) `Q(p_c, nu)` map,
contours `Q_min` and `1.3 Q_min`; orange: Gullans & Huse.

![I_2 annealed](figures/quarters_clifford_I2_annealed.png)

`quarters_clifford_I2_annealed.png`. Same, annealed `k~_X = log2(1 + E[W_X])`,
the version read directly from `R^2_X(K = 1)`; bootstrap errors.

![-I_3 quenched](figures/quarters_clifford_I3_quenched.png)

`quarters_clifford_I3_quenched.png`. `-I_3(A:B:C)`, quenched; inset: zoom near
`p_c`.

![-I_3 annealed](figures/quarters_clifford_I3_annealed.png)

`quarters_clifford_I3_annealed.png`. `-I_3`, annealed.

![Haar](figures/quarters_haar.png)

`quarters_haar.png`. Haar, `T = 2N`: (a) annealed `I_2(A:C)`, (b) annealed
`-I_3`, `N = 8, 12`; grey dotted: Clifford `N` = 16, 24, 32 at the same `T`.

## Run

    R=experiments/mutual_learnability/run_quarters.py
    OMP_NUM_THREADS=1 uv run python $R --model clifford --n 16 --samples 2000   # 3 min
    ...                                                  # N = 24 .. 128: 4 to 10 min each
    OMP_NUM_THREADS=1 uv run python $R --model haar --n 8 --samples 2000        # 11 min
    OMP_NUM_THREADS=1 uv run python $R --model haar --n 12 --samples 64 --ratios 2 \
        --p 0.10 0.14 0.16 0.18 0.22 0.30                                       # ~1 h 45
    uv run python experiments/mutual_learnability/analyse_quarters.py

(4 cores.)
