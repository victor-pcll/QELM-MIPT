# Does a product (angle) encoding see the Haar transition? (issue #434)

The isotropic tomography task of #407/#418 sees the Haar MIPT at small `K`
because its `R^2` reads `Tr J = E[W]`, the per-shot Fisher information
averaged over all `4^N - 1` Pauli directions. A classical ML benchmark encodes
its data in a **product state** instead. This experiment asks whether such a
benchmark still sees `p_c` at small `K`, and whether a target of intermediate
Pauli weight can keep a signature.

**Answer: no robust signature.** With the encoding weights, the one-shot `R^2`
is dominated by low Pauli weight and never crosses at `p_c`. Fixed-weight
targets (2- and 3-body correlations) do not cross at `p_c` either. A target
restricted to one weight sector crosses at a `p` that slides continuously with
`k / N` (from 0.02 to 0.20). It passes through `p_c` only near
`k / N ≈ 0.7`, the bulk of the Pauli strings, which is where `Tr J` gets its
crossing in the first place. There, the crossing `p` still drifts by more than
its error between size pairs.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `run.py` (resumable sweep), `analyse.py` (figures, `summary.json`) |
| Library | `QELM.evaluation.product_encoding` (tests: `tests/test_product_encoding.py`) |
| Physical model | periodic Haar brickwork, `Z` measurement of each site with probability `p` after every half-layer, `T = 4N`, no final readout (circuit of #392, #407) |
| System sizes `N` | 4, 6, 8, 10 (2000, 1000, 1000, 300 circuits per `p`, one Born record each); 12 (32 circuits, 6 values of `p`) |
| Control parameter | `p` in {0.02, 0.05, 0.08, 0.10, 0.12, 0.14, ..., 0.18, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 0.90} |
| Inputs | product states `rho(x) = prod_i (I + n_i . sigma) / 2`, `n_i` uniform on the Bloch sphere or on the XZ circle (angle encoding) |
| ML task | linear targets on the Bloch monomials, `iid` and `flat` priors (as in `r2_budget`, #360); fixed-weight and fixed-span sectors |
| Seeds | those of `weight_spectrum/run.py` (`--seed 0`): same circuits and records as #392 |
| Cost | about 1 h on 4 cores for `N <= 10`, about 40 min for `N = 12` |

## Method

**Encoding.** For a product input, `Pr(m | x) = p_0(m) (1 + sum_a c_a(m) B_a(x))`
with `c_a(m) = Tr[rho_m P_a]`, `rho_m = E_m / Tr E_m`, and the Bloch monomials
`B_a(x) = prod_{i in supp a} n_i^{a_i}` (#364). For `n_i` uniform on the
sphere, `E[B_a] = 0` and `E[B_a B_b] = w_a delta_ab` with `w_a = 3^-|a|`. On
the XZ circle `w_a = 2^-|a|` for `Y`-free strings and 0 otherwise.

**One-shot R^2 (exact).** For `y = sum_a o_a B_a(x)` the best predictor from one
record is `E[y | m] = sum_a o_a w_a c_a(m)`, so

    R^2(K = 1) = o^T W J W o / o^T W o,     W = diag(w_a),   J_ab = E_m[c_a c_b].

At small `K`, `R^2 ≈ K R^2(K = 1)` (the matched ridge of #418 to first order in
`K`; the #418 transition is seen at `K = 1`). Averaged over targets with
`E[o_a o_b] = v_a delta_ab`, only the diagonal of `J` enters:
`R^2_1 = sum_a v_a w_a^2 J_aa / sum_a v_a w_a`. The test
`test_one_shot_r2_monte_carlo` checks the formula against product inputs
drawn on the sphere and on the circle.

| prior | `v_a` | weight of the weight-`k` sum `W_k` in `R^2_1` |
| --- | --- | --- |
| `iid` (a plain linear function of the monomials) | 1 | `w_k^2`: `9^-k` (sphere), `4^-k` (XZ) |
| `flat` (every string carries the same variance) | `1 / w_a` | `w_k`: `3^-k` (sphere), `2^-k` (XZ) |
| Haar inputs, flat target (#418, reference) | 1 | 1 (`Tr J`) |

`W_k` is the exact sum of `c_a^2` over the strings of weight `k`. The run also
splits it by the span of the support on the ring, and keeps the `Y`-free part
for XZ. Averaged over circuits, the mean `J_aa` of a `Y`-free string of
weight `k` equals that of any string of weight `k`: the Haar first layer makes
the circuit ensemble invariant under local unitaries on the input. The runs
confirm it: at `N = 8` the difference is within 1.4 s.e. for every `k` and `p`.

**Observable.** `Y = R^2 / R^2_pure`, with `R^2_pure` the same quantity for
Haar-random pure records (`E[c_a^2] = (2^N - 1)/(4^N - 1)` for every string):
the normalisation of #418, under which the isotropic task crosses at `p_c`.
For a weight-`k` sector, `Y_k = W_k / W_k^pure` (the same for `iid` and
`flat`, and for sphere and XZ). Crossings of neighbouring sizes and their errors come from
`finite_size_scaling.crossings` and `crossing_errors`, with errors from the
s.e. over circuits.

## Results

![product encoding](figures/product_encoding.png)

**Figure 1.** (a) Reference: Haar inputs, flat target (`Y = E[W]/(2^N - 1)`,
#407/#418). (b) Sphere, `iid` target. (c) XZ circle, `flat` target. (d)
Fixed-weight sectors, `k = 2` (solid) and `k = 3` (dashed). (e) Crossing `p`
of neighbouring sizes of the weight sector at fixed `k / N` (`log Y_k`
interpolated in `k / N`). (f) Raw `R^2` at `K = 1`, `p = 0.17`. Grey band:
`p_c` of `Delta` (0.1685 ± 0.0022).

| task (10/12 pair not resolved, see below) | 4 / 6 | 6 / 8 | 8 / 10 |
| --- | --- | --- | --- |
| Haar inputs, flat target (reference) | 0.149 ± 0.006 | 0.167 ± 0.013 | 0.175 ± 0.020 |
| sphere, `iid` | none | none | none |
| XZ, `iid` | none | none | none |
| sphere, `flat` | 0.029 ± 0.012 | 0.028 ± 0.004 | none |
| XZ, `flat` | 0.030 ± 0.012 | 0.026 ± 0.005 | none |
| weight 1 or 2 | none | none | none |
| weight 3 | 0.062 | 0.026 | none |
| weight `k / N = 1/2` | 0.137 ± 0.005 | 0.102 ± 0.004 | 0.125 ± 0.014 |
| weight `k / N = 0.65` | 0.161 ± 0.010 | 0.152 ± 0.009 | 0.137 ± 0.005 |
| weight `k / N = 0.70` | 0.148 ± 0.006 | 0.159 ± 0.011 | 0.176 ± 0.023 |
| weight `k / N = 0.75` | 0.140 ± 0.005 | 0.196 ± 0.004 | 0.178 ± 0.026 |
| weight 2, span 2 (neighbours) | none | none | none |
| weight 2, span > N/2 | 0.037 ± 0.007 | 0.063 ± 0.003 | none |
| weight 3, span > N/2 | 0.075 ± 0.004 | 0.071 ± 0.004 | 0.023 ± 0.002 |

- **Encoding-weighted tasks (b, c).** With `iid` targets the larger size is
  above at every `p` (sphere, `p = 0.17`: `Y` = 1.3, 2.9, 7.5, 20.6 for
  `N = 4` to 10). The low-weight strings, which grow with `N` in the area-law
  phase (#392: `T(1)` does not depend on `N`), dominate. With `flat` targets
  the sizes coincide at small `p` (`Y ≈ 0.10-0.11` at `p = 0.02` for every
  `N`) and fan out above: the only crossings are at `p ≈ 0.03` and are not
  resolved for 8/10. Neither is a transition at `p_c`.
- **Intermediate targets (d).** 2-body correlations never cross (larger `N`
  above at every `p`). 3-body correlations cross only at small `p`, and the
  crossing moves to 0 with `N`. Split by span, contiguous strings (local
  correlations) never cross. Spread strings cross at `p ≈ 0.02-0.08`: in the
  area-law phase a nearly product record gives `c_{ij} ≈ c_i c_j`, which does
  not vanish at large distance.
- **Weight sectors (e).** The crossing `p` of a sector rises with `k / N`, from
  0.02 at `k / N = 0.25` to 0.20, and the sectors with `k / N >= 0.9` never
  cross (the top weight decreases with `N` at every `p`). Only
  `k / N ≈ 0.65-0.75`, the bulk of the `3^k C(N, k)` strings, crosses within a
  few hundredths of `p_c`. Across pairs the crossing drifts (0.137 to 0.196)
  by more than its errors. This sector is the one that makes `Tr J` cross. It
  is not a property a natural data set would select, and choosing `k / N`
  tunes the crossing.
- **`N = 12` (trend check, 32 circuits, 6 values of `p`).** The isotropic
  reference stays on the common curve at `p = 0.17` (`Y` = 0.767 ± 0.010 at
  `N = 10`, 0.765 ± 0.030 at `N = 12`). The `iid` and `flat` product tasks
  keep their ordering (sphere `iid` at `p = 0.17`: 20.6 at `N = 10`, 42.3 at
  `N = 12`), so the conclusion does not change. On this coarse grid the 10/12
  crossings of the weight sectors all fall at 0.13-0.15 with errors of 0.02 to
  0.1, including `k / N = 0.9-1`, which never cross for the smaller sizes.
  They are not resolved and are not used.
- **Variance wall (f).** The raw `R^2` of the `iid` tasks falls like about
  `3^-N` (sphere: `1.1e-2`, `3.2e-3`, `1.0e-3`, `3.3e-4`, `7.7e-5` for `N = 4` to 12) and resolving it
  needs about `9 / (R^2)^2` test inputs at `K = 1`, about
  `10^8` at `N = 10`. The `flat` tasks are another factor `2^N` below
  (`3e-6` at `N = 10`, sphere), close to the isotropic Haar task
  (`7e-7`). A weight-`k` `flat` target has `R^2_1 = W_k / d_k`, about
  `Y_k 2^-N`.

![span sectors](figures/span_sectors.png)

**Figure 2.** `Y` of the weight-2 and weight-3 strings, contiguous (solid)
against span larger than `N/2` (dashed).

## Reading

The prediction of the issue holds. A product encoding weights the Pauli
direction `a` by `w_a = 2^-|a|` or `3^-|a|`, so a linear target on such data
reads mostly low-weight learnability, which is local and grows with `N`
through the area-law phase. Putting the target's variance on high weights
(the `flat` prior, or a single weight sector) removes that bias, but then the
`R^2` is as small as the isotropic task's and the crossing `p` depends on which
sector is chosen. The isotropic task sees `p_c` because it averages over all
directions, and the directions that carry the crossing are the
`k ≈ 3N/4` bulk. A product-encoded ML benchmark only reaches them with a
target built for it, which is the tomography task again.

## Limits

- Small `K` only (`R^2 ≈ K R^2_1`, exact at `K = 1`); the rank regime of #416
  at larger `K` is not studied here.
- `N = 10` has 300 circuits per `p`, `N = 12` only 32 circuits on 6 values of
  `p`: a check of the trend, not a crossing measurement.
- The XZ encoding uses the exact `Y`-free sums; the sphere and the weight
  sectors use all strings.
- Linear decoders only. A circuit-aware Bayes decoder (#431) is a different
  question.
