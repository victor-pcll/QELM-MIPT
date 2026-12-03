# Record contrast and eta_2: a Rényi-2 learnability order parameter

A proposed formula links what a decoder sees in one record `m` to the Rényi-2
purification entropy `Delta_2(m)` of its effect: the relative contrast of the
record probability over the inputs,
`kappa(m) = Var_x Pr(m|x) / E_x[Pr(m|x)]^2`, would be
`W(m) / (2^N + 1) ≈ 2^{-Delta_2(m)}`. A companion claim states that the
normalised learnability `eta = R^2_flat(inf) / R^2_max` equals
`(2^{N - Delta} - 1) / (2^N - 1)`. This folder tests both (issue #406), for Haar
and Clifford brickworks without final readout, `T = 4N`, and asks which
learnability observable shows the MIPT for Haar gates as it does for Clifford
gates.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `run.py` (scan), `eta_check.py` (exact `N = 4`), `figures.py` |
| Module | `QELM.evaluation.record_contrast` |
| Physical model | periodic brickwork of `QELM.evaluation.haar_mipt` (Haar) and `clifford_ridge` (Clifford), `Z` measurement of each site with probability `p` after every half-layer, **no final readout** |
| System sizes `N` | Haar 6, 8, 10, 12; Clifford 8, 12, 16, 20, 32, 64 |
| Control parameters | `p` in `[0.05, 0.35]`, `T = 4N` half-layers (`T = 2N` also stored) |
| Initial state | the input `rho(x)`: 2-design states, product Bloch-sphere states (`w_P = 3^-|P|`) or product XZ states (`w_P = 2^-|P|`) |
| ML task | linear readout of the record histogram, flat (isotropic) target |
| Issues / PRs | #406; related: #378 (Delta without readout), #383 (min cut), #407 (ridge `lambda > 0`, shot budget) |

## Methodology

1. **Contrast of one record.** With `rho_E = E / Tr E = 2^-N sum_P c_P P` and
   an input ensemble with `E[B_P] = 0`, `E[B_P B_Q] = w_P delta_PQ`,
   `kappa(m) = sum_{P != I} w_P c_P^2`. For a 2-design, `w_P = 1/(2^N + 1)` and
   `kappa = W/(2^N + 1) = (2^{N - Delta_2} - 1)/(2^N + 1)` exactly (Parseval).
   For product inputs, `1 + kappa = E_{A ~ Bernoulli(y)}[2^{|A| - S_2(A)}]`
   with `y = 1/3` (sphere): an average over random regions of the inputs, not a
   function of `Delta_2` alone. The `c_P^2` are exact (Walsh-Hadamard transform
   of `rho_E`, as in `no_readout`); for Clifford, `rho_E` is a stabilizer
   projector and `kappa` is a sum over the `2^r` group elements.
2. **Born average.** For these ensembles `E_x Pr(m|x) = Tr E / 2^N`, the Born
   probability of the maximally mixed input, which is how `evolve_kraus` draws
   records. So `chi2 = E_m[kappa(m)]` (sample mean over Born records) is
   `sum_m Var_x Pr(m|x) / Pr(m)`, the mean chi-square divergence between
   `Pr(.|x)` and `Pr(.)`.
3. **Link to the ridge.** `chi2 = Tr[M^+ Sigma] = sum_k mu_k`, the sum of the
   squared canonical correlations of one shot with the input
   (`fourier_framework.canonical_spectrum`, `M = diag(p) - p p^T`). For an
   isotropic target over the `D` visible modes, the single-shot population
   `R^2` of the best linear readout of the histogram is `chi2 / D` (ratio of
   means). Both identities are checked exactly in
   `tests/test_record_contrast.py`. Normalising by the value for a
   projective measurement gives
   `eta_2 = E_m[kappa] / kappa_max`, which for 2-design inputs is
   `E_m[2^{N - Delta_2(m)} - 1] / (2^N - 1)`: **the companion formula, but at
   `K = 1` shot, not at `K = inf`**.
4. **Exact check of `eta` at `K = inf`.** `eta_check.py` enumerates every
   record of 150 Haar and 150 Clifford open-chain circuits (`N = 4`, depth 4,
   at most 14 mid-circuit bits) and compares
   `eta_inf = (rank span{E_m} - 1)/(2^N - 1)` with `eta_2`.
5. **Scan.** One Born record per circuit, independent circuits; error bars
   are standard errors over circuits. Pairwise crossings of `eta_2` by linear
   interpolation, errors from 300 bootstrap resamples of the circuits.

How to run it: [`experiments/README.md`](../README.md#run-the-record-contrast-and-eta_2-issue-406).

## Results and discussion

- **The identity `kappa = W/(2^N + 1)` is exact, but only for 2-design
  inputs.** It holds to machine precision for any effect when the inputs form
  a state 2-design (tests). `≈ 2^{-Delta_2}` needs `2^{N - Delta_2} >> 1`.
  For the product encodings of the code (`w_P = 3^-|P|` or `2^-|P|`), `kappa`
  weighs each Pauli string by its weight and is not a function of `Delta_2`.
- **The Born-averaged contrast is the single-shot learnability.**
  `E_m[kappa] = sum_k mu_k = D <R^2(K = 1)>` exactly (tests, `N = 3`, all
  three ensembles). The thread on the ridge at `lambda > 0` (#407) reaches the
  same quantity as the large-`lambda` (small shot budget) limit of
  `d_eff(lambda)`.
- **`eta = R^2_flat(inf)/R^2_max = (2^{N - Delta} - 1)/(2^N - 1)` is false
  for Haar, true for Clifford.** At `N = 4` (150 circuits each, panel c),
  Clifford gives `eta_inf = eta_2` to `1e-14`; Haar gives `eta_inf` up to
  8.5 (the span of the effects exceeds `2^N` without final readout), with no
  relation to `eta_2`. The formula is right for `eta_2`, which is a `K = 1`
  quantity, not a `K = inf` one.
- **Clifford, 2-design inputs: `eta_2` crosses at `p ≈ 0.16`.** Pairwise
  crossings 0.164 ± 0.004 (8, 12), 0.146 ± 0.012 (12, 16), 0.161 ± 0.012
  (16, 20), 0.168 ± 0.004 (20, 32), 0.163 ± 0.003 (32, 64), `T = 4N`, 200 to
  600 circuits per point (panels d, f). This is the known Clifford `p_c`, as
  expected since all Rényi orders agree there.
- **Haar, 2-design inputs: `eta_2` crosses, but the crossing drifts.**
  Pairwise crossings 0.157 ± 0.006 (6, 8), 0.188 ± 0.015 (8, 10),
  0.21 ± 0.03 (10, 12); 1500, 800, 250 circuits per point for `N = 6, 8, 10`,
  24 to 72 for `N = 12` (panels a, f). The curves of `N = 8-12` agree within
  errors over `p = 0.17-0.20`, at `eta_2 ≈ 0.8`, so the crossing is shallow.
  The `Delta` crossing of #378 (0.163) and the FSS of `E[2^-Delta]` in #407
  (0.171 ± 0.002, `N = 4-12`) are compatible with the small pairs; whether the
  drift is a finite-size effect or a real shift of the annealed average needs
  more `N = 12` samples (30 s each) or larger `N`.
- **Product Bloch inputs (the encoding of the code): no crossing.**
  `E_m[kappa_sphere]/((4/3)^N - 1)` decreases with `N` at every `p`, for Haar
  and for Clifford (panels b, e); the XZ ratio behaves the same way (in the
  JSON). The ceiling `(4/3)^N - 1` is reached only by product effects, which
  purified area-law effects are not. The raw `E_m[kappa_sphere]` grows with
  `N` at every `p` (slowly for small `p`, exponentially for large `p`): an
  exponential rate, like `Delta/N`, not a scale-invariant crossing quantity.
- **Verdict.** The contrast formalism gives a Haar learnability transition
  only with 2-design inputs and at a small shot budget (`K = 1`, or
  `K << 1/mu_k`), where it reduces to the Born-averaged `2^{-Delta_2}`. At
  `K = inf` the rank (min cut) takes over, and with the product encodings of
  the code the contrast is dominated by locality and does not cross.

## Figures

![Record contrast and eta_2, Haar and Clifford](figures/record_contrast.png)

**Figure 1. Does the Born-averaged record contrast cross?** `T = 4N`, no final
readout. (a), (d): `eta_2 = E_m[2^{N - Delta_2(m)} - 1]/(2^N - 1)` against `p`
(2-design inputs), Haar `N = 6-12` and Clifford `N = 8-64` (light to dark
blue); error bars are standard errors over circuits (one Born record each).
Dashed line: Haar `Delta` crossing at `T = 4N` (#378), Clifford `p_c ≈ 0.16`.
(b), (e): the same ratio for product Bloch-sphere inputs, the encoding of the
code, `E_m[kappa_sphere]/((4/3)^N - 1)`, log scale. (c): exact `N = 4` check,
`eta_inf` (rank, `K = inf`) against `eta_2` (`K = 1`), Haar (orange) and
Clifford (blue), dashed `eta_inf = eta_2`, symlog vertical axis. (f): crossing
of `eta_2` (2-design) for consecutive sizes against `1/N_mean`, bootstrap
errors. Produced by `experiments/record_contrast/figures.py` (issue #406).
