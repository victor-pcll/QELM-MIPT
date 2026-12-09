# Product encoding + unmonitored pre-scrambling: does the one-shot R^2 see the bulk MIPT? (issue #453)

The product (uniform Bloch / dense angle) encoding of #434 sees no crossing of
the one-shot `R^2(K = 1)` at the bulk `p_c`: the encoding weights
`w_a = 3^-|a|` (sphere) or `2^-|a|` (XZ circle) put the target on low-weight
Pauli strings, which grow with `N` in the area-law phase. Here a block `V` of
`2N` half-layers of the same brickwork, **without measurement** (the scrambled
initial state of Gullans & Huse, PRX 10, 041020, 2020), acts on the encoded
product state before the monitored circuit. The encoding stays a standard
explicit QELM encoding.

**Answer: yes, and only through the record purity.** With `V`, the normalised
score of the uniform-Bloch encoding crosses at the bulk transition and
collapses with the bulk exponents: Clifford `N = 16-128`,
`p_c = 0.1610 ± 0.0003`, `nu = 1.44 ± 0.02` (purity of the records, same
circuits: `0.1609 ± 0.0003`, `1.43 ± 0.02`; `Delta` of #385: 0.1606). Without
`V` there is no crossing near `p_c`. The score with `V` equals the 2-design
value `E[W] / (2^N - 1)` (mean record purity) within 0.1-1 %, **for each fixed
`V` drawn**, at every `p` and `N`: `V` does not create a new signature, it
turns the product-encoding task into the isotropic task of #407/#418, which
was already known to cross at `p_c`. The price is the raw signal: about
`3^-N` (`iid` target) or `4^-N` (`flat` target), smaller than without `V`
by the same factor that removed the low-weight bias (`~10^3` at `N = 16`).

## Experiment overview

| | |
| --- | --- |
| Script(s) | `run.py` (resumable sweep), `analyse.py` (figures, `summary.json`) |
| Library | `QELM.evaluation.prescrambled_encoding` (tests: `tests/test_prescrambled_encoding.py`) |
| Physical model | periodic brickwork; `V`: `depth` unmeasured half-layers (default `2N`); then `T = 4N` half-layers each followed by a `Z` measurement of every site with probability `p`; no final readout (circuit of #392, #407, #434) |
| Gates | Haar model: Haar 2-qubit gates (monitored part and `V`), exact effects. Clifford model: uniform 2-qubit Cliffords, `stim` tableau of the Choi state |
| System sizes `N` | Haar: 4, 6, 8, 10 (2000, 1000, 600, 200 circuits per `p` for a fresh `V`; 100 for `N = 10` fixed `V` and no `V`). Clifford: 16, 32, 64, 128 (2000, 1000, 600, 400 circuits per `p`) |
| Control parameter | `p` in {0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.22, 0.25, 0.30, 0.40} |
| `V` | fresh per circuit (annealed); fixed draws used for all circuits and `p` (quenched): three for Clifford and Haar `N <= 8`, one for Haar `N = 10`; none (`depth = 0`, the #434 setting); depth sweep 0-32 half-layers at `N = 8` (fresh) |
| Inputs | product states `rho(x) = prod_i (I + n_i . sigma) / 2`, `n_i` uniform on the sphere (uniform Bloch) or on the XZ circle (dense angle) |
| ML task | linear targets on the Bloch monomials, `iid` and `flat` priors (#360, #434); exact one-shot `R^2` |
| Seeds | `--seed 0`; the monitored circuits use the same seeds for every `V` (paired comparison), and for Haar the seeds of `product_encoding/run.py` |
| Cost | Clifford: about 2.5 h on 4 cores; Haar: about 2.5 h on 4 cores |

## Method

**One-shot R^2 with V.** As in #434, for a product input
`Pr(m | x) = p_0(m) (1 + sum_a c_a(m) B_a(x))` and, for a linear target on the
Bloch monomials, `R^2(K = 1) = sum_k a_k W_k` with `W_k` the sum of `c_a^2`
over the strings of weight `k`. With `V` in front of the monitored circuit,
the effect of record `m` becomes `V^dagger E_m V`, so
`c_a(m) = Tr[V^dagger rho_m V P_a]` with `rho_m = E_m / Tr E_m`. The Born
record (maximally mixed input) does not depend on `V`.

**2-design limit (exact).** For `V` from a unitary 2-design,
`E_V[c_a^2] = W(m) / (4^N - 1)` for every `a != I`, with
`W(m) = 2^N Tr rho_m^2 - 1`; `V` does not change the purity. Then
`Y = R^2 / R^2_pure` (the normalisation of #418, #434) is `E[W] / (2^N - 1)`
for every encoding and prior: the isotropic score of #407/#418. For one
record and one `V`,

    sum_{a != I} u^|a| c_a^2 = W(m) t_u(m),    t_u = mean of u^|a| under the weights c_a^2,

and `Y = E[W t_u] / ((2^N - 1) t_u^design)` with
`t_u^design = ((1 + 3u)^N - 1) / (4^N - 1)`. The **tail ratio**
`E[W t_u] / (E[W] t_u^design)` is 1 for a 2-design and is the only place
where the drawn `V` and the encoding enter. `u = 1/9` is the uniform-Bloch
`iid` target, `u = 1/3` the `flat` one. `test_global_haar_average_is_isotropic`
checks the 2-design identity.

**Haar (exact).** `haar_prescrambled_sample` evolves the Kraus operator of the
monitored circuit (`evolve_kraus`, same stream as #434), multiplies it by `V`
gate by gate and takes the full weight/span spectrum of `V^dagger rho_m V`.
`test_depth_zero_reproduces_product_encoding` checks that `depth = 0` gives
the #434 samples.

**Clifford (any N).** The system is in Bell pairs with `N` reference qubits;
`V` and the monitored circuit act on the system (`stim`). The references end
in `rho_m^T`, a stabilizer state `Pi_S / 2^(N - r)`: `W = 2^r - 1` and
`c_a^2 = 1` on `S \ {I}`, 0 elsewhere, so `t_u` is the mean of `u^|g|` over
the group. `test_choi_group_matches_dense_effect` replays the same history
with dense matrices at `N = 4` and finds the same group and spectrum.
`t_u` is computed

- exactly by enumerating the `2^r` elements for `r <= 16` (all of `N = 16`);
- otherwise with the exact identity
  `sum_{g != I} u^|g| = E_{A ~ Bern(u)^N}[|S_A| - 1]` (`S_A`: elements
  supported in `A`, `log2 |S_A| = r - rank(G outside A)`), sampled with a
  mixture of `Bern(q)` proposals and reweighted (`subset_tail`, 256 supports
  per record; tested against enumeration at `N = 8`). Uniform draws of group
  elements fail here: the low-weight elements that dominate `t_u` are
  exponentially rare (median effective sample size 2-7 at `N = 64`).

The `flat` estimate is precise up to `N = 128` (relative error per record
`< 1 %` at `N = 128`). The `iid` one is not: for a pure record its sum is
dominated by supports of size `< N / 2` that hold an element of `S` only
with probability `~ 2^-N/3`, and the estimate falls far below the mean at
`N >= 32`. **The Clifford `iid` target is reported at `N = 16` only**; the
Haar runs cover it exactly for `N <= 10`.

**FSS.** Crossings of neighbouring sizes and their bootstrap errors
(`finite_size_scaling.crossings`, `crossing_errors`), collapse
`Y = F((p - p_c) N^(1/nu))` on `0.08 <= p <= 0.30` (`fit_collapse`, errors from
60 parametric bootstraps: statistical only, the crossings drift with `N` by
more than these errors), Houdayer-Hartmann quality map.

## Results

![Clifford](figures/clifford.png)

**Figure 1. Clifford, N = 16-128.** (a) Uniform-Bloch `flat` target without
`V` (#434 setting): `Y` grows with `N` at every `p`, no crossing near `p_c`.
(b) With a fresh `V` per circuit. (c) With one fixed `V`. (d) 2-design limit
`E[W] / (2^N - 1)` on the same circuits. (e) Tail ratio
`Y / Y_2design` (`flat`): 1 for every `V` (solid: fresh, dotted: three fixed
draws), `10^1` to `10^6` without `V` (dashed). (f) Raw `R^2(K = 1)` at
`p = 0.17` against `N`. Grey line: `p_c` of `Delta` (#385).

![collapse](figures/collapse.png)

**Figure 2. Clifford crossing and collapse.** Top: 2-design limit (record
purity). Bottom: uniform-Bloch `flat` target with one fixed `V`. Left:
`Y` against `p`; middle: collapse with the fitted `(p_c, nu)`; right:
`log10` of the Houdayer-Hartmann quality.

| Clifford, `flat` target | 16 / 32 | 32 / 64 | 64 / 128 | collapse `p_c` | `nu` |
| --- | --- | --- | --- | --- | --- |
| 2-design limit (purity) | 0.1578 ± 0.0014 | 0.1617 ± 0.0016 | 0.1631 ± 0.0017 | 0.1609 ± 0.0003 | 1.43 ± 0.02 |
| fresh `V` | 0.1581 ± 0.0015 | 0.1617 ± 0.0016 | 0.1631 ± 0.0017 | 0.1610 ± 0.0003 | 1.44 ± 0.02 |
| fixed `V` #0 | 0.1576 ± 0.0013 | 0.1620 ± 0.0015 | 0.1630 ± 0.0017 | 0.1610 ± 0.0003 | 1.44 ± 0.02 |
| fixed `V` #1 | 0.1577 ± 0.0013 | 0.1617 ± 0.0016 | 0.1631 ± 0.0017 | 0.1610 ± 0.0003 | 1.44 ± 0.02 |
| fixed `V` #2 | 0.1580 ± 0.0015 | 0.1616 ± 0.0016 | 0.1631 ± 0.0017 | 0.1610 ± 0.0003 | 1.44 ± 0.02 |
| no `V` | none | none | 0.083 ± 0.010 | no collapse | |

| Haar, uniform Bloch `iid` | 4 / 6 | 6 / 8 | 8 / 10 | collapse `p_c` | `nu` |
| --- | --- | --- | --- | --- | --- |
| 2-design limit (purity) | 0.149 ± 0.006 | 0.181 ± 0.013 | 0.175 ± 0.019 | 0.160 ± 0.001 | 1.84 ± 0.06 |
| fresh `V` | 0.149 ± 0.009 | 0.176 ± 0.009 | 0.146 ± 0.016 | 0.161 ± 0.002 | 1.92 ± 0.08 |
| fixed `V` #0 | 0.144 ± 0.007 | 0.178 ± 0.021 | 0.164 ± 0.014 | 0.154 ± 0.002 | 1.75 ± 0.07 |
| no `V` | none | none | none | no collapse | |

The Haar crossings are those of the isotropic task at these sizes (#418):
they scatter by more than their errors, and the small-size collapse gives
`nu ≈ 1.8-1.9` and `p_c ≈ 0.16`, below `p_c(Delta) = 0.1685`; with `V` the
product encoding follows them point by point. The XZ (dense angle) encoding
and the `flat` priors give the same numbers within errors
(`summary.json`). At `p = 0.17`, `Y` (`iid`, fresh `V`) = 0.757, 0.772,
0.770, 0.765 for `N = 4` to 10, against 1.26, 2.86, 7.36, 21.9 without `V`.

- **The transition is seen with V.** With any of the four `V`, the Clifford
  curves cross at 0.158, 0.162, 0.163 for the size pairs up to 64 / 128 and
  collapse at `p_c = 0.1610 ± 0.0003`, `nu = 1.44 ± 0.02`, the values of the
  record purity on the same circuits. The Haar runs give the same picture at
  small sizes (table above), with the drift of the crossings that the
  isotropic task of #418 has at these sizes.
- **It is the purity, for each V drawn.** The tail ratio
  `Y_V / Y_2design` is 1 within its errors for every fixed `V`, not only on
  average over `V`: Clifford `flat`, `p >= 0.10`, mean `|ratio - 1|` 0.12 %,
  0.18 %, 0.09 %, 0.07 % for `N = 16, 32, 64, 128` (largest single deviation
  1.9 %, at `N = 128`); Clifford `iid` at `N = 16` (exact) 4 % for a
  per-point error of 5 %; Haar `iid` 0.8 %, 0.5 %, 0.4 %, 0.4 % for `N = 4, 6, 8, 10`
  (errors 0.7 %, 0.6 %, 0.4 %, 0.5 %). The pull of the worst point is 2-4 among
  4 `V` x 11 values of `p`, consistent with noise (Haar `N = 4`: fixed `V`
  #0 sits about 1.3 % low at every `p`, a finite-size departure from a
  2-design that is gone by `N = 6`). The fixed-`V`
  differences are of order `2^-N`-small corrections to a sum over
  exponentially many strings, which self-averages: a single brickwork `V` of
  depth `2N` is enough. Only at `p <= 0.08` (very mixed records, `Y < 10^-2`
  for `N >= 32`) does the Clifford estimate deviate (up to 18 % at `N = 64`),
  where the importance sampler is least reliable; these points carry no
  weight in the collapse window and do not change it.
- **Depth of V** (Haar, `N = 8`, fresh `V`): tail ratio (`iid`) 9.6, 9.6,
  3.4, 1.74, 1.056, 1.003, 1.000 at `p = 0.17` for depth 0, 1, 2, 4, 8, 16, 32
  half-layers. One half-layer does nothing (it acts on the same bonds as the
  first monitored layer, whose Haar gates absorb it); depth `N` leaves a 5 %
  excess; `2N` reaches the 2-design value.
- **Without V** the tail ratio is large and grows exponentially with `N`
  (Clifford `flat` at `p = 0.17`: 9.7, 79, ~4·10^3, ~5·10^6 for `N = 16` to
  128; Haar `iid`: 1.7, 3.7, 9.6, 28 for `N = 4` to 10): the
  low-weight bias of #434, which hides the purity. It has a broad minimum near
  `p_c` (Figure 1e) but `Y` itself never crosses there; the only crossing
  (Clifford 64 / 128 at `p = 0.083 ± 0.010`) is far from `p_c`.
- **Raw signal.** `V` removes the low-weight bias by spreading the signal over
  all `4^N - 1` directions, so the raw one-shot `R^2` falls to
  `Y R^2_pure`: `R^2_pure = ((4/3)^N - 1) / (4^N - 1) ~ 3^-N` for the `iid`
  target and `((2^N - 1) / (4^N - 1))^2 ~ 4^-N` for `flat`
  (Figure 1f: `flat`, `p = 0.17`, `3·10^-10` at `N = 16`, `10^-38` at
  `N = 64`). Without `V` it is larger by the tail ratio. Resolving
  `R^2` at `K = 1` needs about `1 / (R^2)^2` test inputs, so the crossing is
  out of reach of an experiment beyond `N ~ 10` with either encoding.

![Haar](figures/haar.png)

**Figure 3. Haar, N = 4-10.** Panels (a)-(e) as in Figure 1, for the
uniform-Bloch `iid` target (exact for every `N`). (f) Tail ratio against the
depth of `V` at `N = 8`, for `p = 0.10, 0.17, 0.25`.

## Reading

The hypothesis of the issue holds, in the strongest form one can check: the
pre-scrambled product encoding sees the bulk MIPT, with the bulk `p_c` and
`nu`, for a single fixed `V` of depth `2N`. The analysis shows why, and what
it means. The one-shot score factorises exactly into the mean record purity
times a tail ratio; `V` sets the tail ratio to 1, so the score **is** the mean
purity `E[2^-S(rho_m)]`, the order parameter of the purification transition
(Gullans & Huse 2020) and the isotropic learnability of #407/#418. The
encoding no longer matters (sphere and XZ, `iid` and `flat` give the same `Y`).
So this is a faithful way to put a standard QELM encoding in front of the
monitored circuit without losing the transition, but it is not a new
observable: whatever `V` makes visible, it makes visible by turning the task
into the isotropic one, at an exponentially small raw signal. A product
encoding without `V` keeps an `O(1)`-bigger signal but reads the low-weight,
area-law part of the channel, which has no transition at `p_c` (#434).

## Limits

- Small `K` only (`R^2 ≈ K R^2_1`, exact at `K = 1`), linear decoders, as in
  #434.
- Clifford `iid` target only at `N = 16` (exact); for `N >= 32` neither
  uniform element sampling nor the support identity gives a reliable estimate.
  The `flat` target and the purity are reliable to `N = 128`.
- Haar `N = 10`: 200 circuits per `p` with a fresh `V`, 100 with a fixed `V`
  and without `V`; one fixed `V` only at this size. No `N = 12` run.
- The collapse errors are statistical; the crossings drift with `N`
  (0.158 to 0.163 for Clifford), as for the purity itself.
- `V` uses the same gate set as the monitored circuit (Haar with Haar,
  Clifford with Clifford).
