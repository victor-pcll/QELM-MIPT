# Amplitude encoding, real against complex: does it see the bulk MIPT without pre-scrambling? (issue #455)

Product encodings (angle, dense angle, uniform Bloch) weight the Pauli strings
by `w_a = prod_j g_{a_j}`, which decays as `3^-|a|` (uniform Bloch): the
one-shot score reads the low-weight, area-law part of the channel and sees no
transition at `p_c` (#434). PR #454 (#453) restores the transition with an
unmonitored pre-scrambling block `V` that turns the task into the isotropic
one. Here the input is instead loaded by **amplitude encoding**,
`|x> = x / |x|_2` on the `2^N` computational amplitudes, with no product
structure and no `V`. With Gaussian `x` the input states are an exact 2-design
(complex `x`) or a real 2-design (real `x`, whose states have no component on
the strings with an odd number of `Y`). The question is what each one reads
of the record state `rho_m`, through `W(m) = 2^N Tr rho_m^2 - 1` and
`Delta(m) = N - log2(1 + W(m))`, and whether the transition `(p_c, nu)` comes
out as with uniform Bloch + `V`.

**Answer: yes, both encodings see the bulk transition, without `V`, with the
`(p_c, nu)` of the record purity.** The complex encoding reads exactly
`E[W] / (2^N - 1)`, the 2-design limit of #454, for any circuit. The real
encoding reads `W_sym = (W + Q) / 2`, with
`Q(m) = 2^N Tr[rho_m rho_m^T] - 1`; it loses the odd-`Y` half `W_anti` of the
weight but its input weight `2 / (2^N + 2)` is twice as large, so
`Y_real / Y_complex = 1 + O(Q / W)`. For the circuits of the project `Q` is of
order 1 while `W ~ 2^N` near `p_c`: Haar `Y_real / Y_complex - 1 = 1.8 %, 1.3 %,
0.7 %, 0.2 %` at `p = 0.17` for `N = 4, 6, 8, 10`; Clifford `< 10^-3` at
`N = 16` and `< 10^-6` from `N = 32` (no record group is `Y`-even beyond
`N = 16`). Clifford, `N = 16-256`: `p_c = 0.1604 ± 0.0003`,
`nu = 1.43 ± 0.02` for both encodings, against `0.1610 ± 0.0003`, `1.44 ± 0.02`
for uniform Bloch + `V` (`N = 16-128`). The missing odd-`Y` strings change
nothing at large `N`; they only add a `2^-N` correction that shifts the Haar
small-size collapse (`N = 4-10`) from `p_c = 0.161` (complex) to `0.170`
(real), inside the `1.3 Q_min` region of both.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `run.py` (resumable sweep), `analyse.py` (figures, `summary.json`) |
| Library | `QELM.evaluation.amplitude_encoding` (tests: `tests/test_amplitude_encoding.py`) |
| Physical model | periodic brickwork, `T = 4N` half-layers each followed by a `Z` measurement of every site with probability `p`, no final readout (circuit of #392, #407, #434, #454); no pre-scrambling |
| Gates | Haar model: Haar 2-qubit gates, exact Kraus operator. Clifford model: uniform 2-qubit Cliffords, `stim` tableau of the Choi state |
| System sizes `N` | Haar: 4, 6, 8, 10 (2000, 1000, 600, 400 circuits per `p`). Clifford: 16, 32, 64, 128, 256 (2000, 1000, 600, 400, 200 circuits per `p`) |
| Control parameter | `p` in {0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.22, 0.25, 0.30, 0.40} (grid of #454) |
| Inputs | `|x> = x / |x|_2`, `x` with i.i.d. complex (`complex`) or real (`real`) Gaussian components, computational basis |
| ML task | linear targets `y = <x|A|x>` with `A` from the GUE (`complex`) or GOE (`real`), i.e. i.i.d. coefficients on the visible Pauli strings; exact one-shot `R^2(K = 1)` |
| Seeds | `--seed 0`; Haar uses the seeds of `product_encoding/run.py`, so the records are those of #434 and of the `V`-free runs of #454 |
| Cost | Haar: about 1 h on 4 cores (`N = 10`: 40 min); Clifford: about 30 min (`N = 256`: 20 min) |

## Method

**One-shot R^2.** For a record `m` of the maximally mixed input,
`rho_m = E_m / Tr E_m` and `c_a(m) = Tr[rho_m P_a]`. With
`r_a(x) = <x|P_a|x>`, `Pr(m | x) = p_0(m) (1 + sum_{a != I} c_a(m) r_a(x))`.
For Gaussian inputs, `E[r_a] = 0` and

- `complex`: `E[r_a r_b] = delta_ab / (d + 1)` on all `d^2 - 1` strings (`d = 2^N`);
- `real`: `E[r_a r_b] = 2 delta_ab / (d + 2)` on the `d (d + 1) / 2 - 1`
  symmetric strings (even number of `Y`), and `r_a = 0` on the antisymmetric
  ones (odd number of `Y`: `P_a` is imaginary antisymmetric, so
  `<x|P_a|x> = 0` for real `x`).

`test_input_second_moments` checks both by Monte Carlo. The best predictor
from one record is `E[y | m] = sum_a o_a w c_a(m)`, so, averaged over the
targets, `R^2(K = 1) = w E[W_vis] / D_vis` with `W_vis` the sum of `c_a^2` on
the visible strings (`test_one_shot_r2_matches_direct_conditional_means`
checks it against conditional means computed from the exact fourth moments).
The input weights are flat, so the `iid` and `flat` priors of #434 coincide.

**What the real encoding misses.** Since `P_a^T = (-1)^{#Y(a)} P_a`,

    W_sym = (W + Q) / 2,    W_anti = (W - Q) / 2,    Q = 2^N Tr[rho_m rho_m^T] - 1,

with `-1 <= Q <= W`; `Q = W` for a real `rho_m`, `Q = 0` for `I / 2^N`, and
`E[Q] = 2d / (d + 1) - 1 ≈ 1` for a Haar-random pure state.

**Normalisation.** `Y = R^2 / R^2_pure`, with `R^2_pure` the value for a
Haar-random pure record (#418, #434): `Y_complex = E[W] / (d - 1)`, the
2-design limit of #454 (mean record purity), and
`Y_real = (d + 1) E[W_sym] / D_sym`, so that

    Y_real / Y_complex = (d + 1) / (d + 2) x (1 + E[Q] / E[W]).

**Haar (exact).** `haar_amplitude_sample` evolves the Kraus operator
(`evolve_kraus`) and returns `(W, Q)` of the record state; `W` matches
`weight_spectrum` on the same seeds (`test_haar_sampler_matches_weight_spectrum`).

**Clifford (any N).** `rho_m` is the normalised projector of a stabilizer group
of rank `r` on the references: `W = 2^r - 1`. The `Y` parity is a
homomorphism on the abelian group, so either all elements are symmetric
(`Q = W`) or exactly half are (`Q = -1`); it is read from the generators
(`test_clifford_sampler_matches_group_enumeration` checks it against the
enumeration of the group at `N = 8`).

**FSS.** As in #454: crossings of neighbouring sizes with bootstrap errors,
collapse `Y = F((p - p_c) N^(1/nu))` on `0.08 <= p <= 0.30` (`fit_collapse`,
60 parametric bootstraps), Houdayer-Hartmann quality map and its
`1.3 Q_min` region (#381 style). Points where every record is identical (all
Clifford records pure at large `p`) get the error floor `Y / n_samples`.

## Results

![overview](figures/overview.png)

**Figure 1** (`analyse.py`). Top: Haar `N = 4-10`; bottom: Clifford
`N = 16-256`. (a, e) `Y_complex = E[W] / (2^N - 1)`; (b, f) `Y_real`; (c, g)
their ratio on the same records (delta-method errors); (d, h) share of the
record weight on the odd-`Y` strings, `E[W_anti] / E[W]`. Dashed line: `p_c`
of `Delta` (#385). The two encodings give the same curves; the odd-`Y` share
is 1/2 up to `O(2^-N)` (Haar 0.461, 0.486, 0.494, 0.498 at `p = 0.17`;
Clifford 0.4997 at `N = 16`, exactly 0.5 beyond).

![Clifford real](figures/collapse_clifford_real.png)

**Figure 2.** Clifford, real amplitude encoding: (a) `Y_real` against `p`,
(b) collapse at the optimum, (c) quality map with the `1.3 Q_min` contour and
the uniform Bloch + `V` value of #454 (triangle). The complex encoding
(`figures/collapse_clifford_complex.png`) is indistinguishable.

![Haar real](figures/collapse_haar_real.png)

**Figure 3.** Haar, real amplitude encoding, `N = 4-10`, same panels
(complex: `figures/collapse_haar_complex.png`).

| Collapse (`0.08 <= p <= 0.30`) | sizes | `p_c` (bootstrap / `1.3 Q_min`) | `nu` (bootstrap / `1.3 Q_min`) | `Q_min` |
| --- | --- | --- | --- | --- |
| Clifford, complex amplitude | 16-256 | 0.1604 ± 0.0002 / 0.0048 | 1.43 ± 0.02 / 0.28 | 34.3 |
| Clifford, real amplitude | 16-256 | 0.1604 ± 0.0003 / 0.0048 | 1.43 ± 0.02 / 0.28 | 34.4 |
| Clifford, complex amplitude | 16-128 | 0.1606 ± 0.0003 / 0.0030 | 1.42 ± 0.02 / 0.20 | 14.7 |
| Clifford, real amplitude | 16-128 | 0.1607 ± 0.0003 / 0.0030 | 1.42 ± 0.02 / 0.20 | 14.6 |
| Clifford, uniform Bloch + `V` (#454, `flat`) | 16-128 | 0.1610 ± 0.0003 | 1.44 ± 0.02 | 7.8 |
| Haar, complex amplitude | 4-10 | 0.1614 ± 0.0012 / 0.0055 | 1.81 ± 0.05 / 0.24 | 2.2 |
| Haar, real amplitude | 4-10 | 0.1700 ± 0.0016 / 0.0088 | 2.05 ± 0.07 / 0.37 | 2.8 |
| Haar, uniform Bloch + `V` (#454, `iid`) | 4-10 | 0.161 ± 0.002 | 1.92 ± 0.08 | 1.2 |

| Crossings | | | | |
| --- | --- | --- | --- | --- |
| Clifford (complex = real) | 16/32: 0.1610 ± 0.0016 | 32/64: 0.1598 ± 0.0021 | 64/128: 0.1618 ± 0.0018 | 128/256: 0.1582 ± 0.0008 |
| Haar, complex | 4/6: 0.149 ± 0.006 | 6/8: 0.181 ± 0.013 | 8/10: 0.164 ± 0.013 | |
| Haar, real | 4/6: 0.152 ± 0.008 | 6/8: 0.187 ± 0.011 | 8/10: 0.168 ± 0.021 | |

- **Complex amplitude = purity, exactly.** `Y_complex` is the 2-design limit
  of #454 on the same records, reached here with no `V`: Haar at `p = 0.17`,
  0.759, 0.769, 0.768, 0.773 for `N = 4-10` (uniform Bloch + fresh `V`, #454:
  0.757, 0.772, 0.770, 0.765); Clifford 0.808, 0.859, 0.899, 0.969 for
  `N = 16-128` (#454: 0.800, 0.845, 0.911, 0.972). In terms of `Delta`,
  `Y_complex = (2^N E[2^-Delta] - 1) / (2^N - 1)`.
- **Real amplitude: the missing odd-`Y` strings cost nothing in the limit.**
  `W_anti / W -> 1/2` for every record whose state has no structure under
  complex conjugation, and the doubled input weight compensates. The residual
  `E[Q] / E[W]` is `O(2^-N)`: Haar `E[Q]` grows only from 0.9 to 2.6 between
  `N = 4` and 10 at `p = 0.17` (area-law records are product-like, and
  product states are "more real" than Haar states: `E[Q] = (4/3)^N - 1` for a
  random product state), while `E[W] ≈ 0.77 x 2^N`. Clifford: `Q = -1` for every
  record except at most 5 of 2000 per `p` at `N = 16` (none beyond).
- **The correction is not uniform in `p`.** `Q` grows towards the pure phase,
  so `Y_real / Y_complex - 1` rises with `p` (Haar `N = 4`: 1.5 % at
  `p = 0.05`, 2.8 % at `p = 0.40`). At `N = 4-10` this tilts the nearly
  parallel Haar curves enough to move the collapse from 0.161 to 0.170 (more
  than the bootstrap errors, inside the `1.3 Q_min` region; the pairwise
  crossings move by 0.003-0.006, inside their errors). At `N = 10` the ratio
  stays within 0.8 % of 1 at every `p`, and the tilt vanishes as `2^-N`.
- **Raw signal.** `R^2_pure = 1 / (d + 1)^2` (complex) and
  `2 / ((d + 1)(d + 2))` (real): about `4^-N`, the same scaling as the `flat`
  target of #454 and smaller than its `iid` target (`~3^-N`). The real
  encoding has twice the raw `R^2` of the complex one (half as many target
  directions, the same total signal). Resolving `R^2` at `K = 1` needs about
  `1 / (R^2)^2` test inputs, so, as for #454, a direct measurement is out of
  reach beyond `N ~ 10`.

## Reading

Amplitude encoding of Gaussian data does what the pre-scrambling `V` of #454
does, without any extra unitary: the input ensemble is already a (real or
complex) 2-design, so the one-shot score is the mean record purity and
carries the bulk `p_c` and `nu` (Clifford `0.1604 ± 0.0003`, `1.43 ± 0.02`,
`N = 16-256`). The real version, the natural one for classical data, misses
the odd-`Y` strings, but for the complex monitored dynamics of the project
the record states have no reality structure, so this half of the weight is
compensated exactly up to `Q / W = O(2^-N)`. The real encoding would read
more than the complex one only for a circuit that keeps `rho_m` real (real
orthogonal gates, or Cliffords without phase gates); with real `rho_m`,
`Q = W` and `Y_real = 2 (d + 1) / (d + 2) Y_complex`. As with `V`, this is not
a new observable: the price of the flat weights is the `~4^-N` raw signal, and
the encoding only works as such for isotropic (whitened, randomly rotated)
data.

## Limits

- Gaussian (isotropic) inputs only; real data (MNIST) are not isotropic and
  would need whitening plus a random rotation to reach these flat weights.
- The cost of preparing an arbitrary amplitude-encoded state is ignored.
- Small `K` only (`R^2 ≈ K R^2_1`, exact at `K = 1`), linear decoders, as in
  #434 and #454.
- Haar sizes `N <= 10`; the Haar collapses carry the small-size drift of the
  isotropic task (#418). The Clifford collapse errors are statistical
  (bootstrap) or from the `1.3 Q_min` region; the crossings drift with `N` by
  more than the bootstrap errors.
- The run data (2 MB of JSON) are not committed; they are in the project
  files (`amplitude-encoding-455/runs/`).
