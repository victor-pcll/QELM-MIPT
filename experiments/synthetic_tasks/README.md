# The Haar transition as a learnability transition of synthetic tasks (issue #418)

#407 and #416 showed that the transition is visible in `lambda d_eff(lambda)`, the
ridge learnability averaged over flat linear targets, once `lambda` is large compared
with `mu_bar`. This experiment makes the task explicit. Synthetic targets
`f(rho) = sum_a o_a <P_a>_rho` with Gaussian Pauli coefficients `o ~ N(0, I)` are
decoded from `K` Born shots by a ridge with `lambda` fixed by the prior:
`lambda = 1/K` (flat) or `lambda = (2^N + 1)/K` (i.i.d. Haar inputs). The test `R^2`
is measured end to end with real Haar input states, and compared with an exact
formula.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `experiments/synthetic_tasks/run.py` (Monte Carlo), `analyse.py` (figures), `reconstruction.py` (one task) |
| Library | `QELM.evaluation.synthetic_tasks` (tests: `tests/test_synthetic_tasks.py`) |
| Physical model | periodic Haar brickwork, `Z` measurement of each site with probability `p` after every half-layer, `T = 4N`, no final readout (as in #407) |
| System sizes `N` | 4, 6, 8 |
| Control parameters | `p` in {0.06, 0.10, 0.12, ..., 0.24, 0.30}; shots `K` in {1, 2, 4, ..., 64}; prior (flat, i.i.d.) |
| Inputs | Haar-random pure states (the i.i.d. prior, `sigma^2 = 1/(2^N + 1)` per Pauli coefficient) |
| ML task | flat Gaussian Pauli targets; ridge decoder `g_hat = (J_S + lambda)^-1 phi / K`; test `R^2` averaged over targets |
| Issues / PRs | #418 (builds on #407, #413, #416) |

## Method

- **Decoder.** For an input with Pauli coefficients `g` (`rho = 2^-N (I + sum g_a P_a)`)
  and `K` shots, `phi = sum_j c(m_j)` with `c_a(m) = Tr[e_m P_a]`. Since the Born
  probability is linear in `g`, `E[phi | g] = K J g` exactly, with `J` the Fisher frame
  of #407. The decoder is `g_hat = (J_S + lambda)^-1 phi / K`, with `J_S` estimated on
  `S = 1024` calibration records of the maximally mixed input, and `f_hat = o . g_hat`.
- **Exact mean `R^2`.** Only second moments enter, `E[phi g^T] = K sigma^2 J` and
  `E[phi phi^T] = K J + K (K - 1) sigma^2 J^2`, for any prior with `E[g] = 0` and
  `E[g g^T] = sigma^2 I` (Haar states are a 2-design, so this holds exactly; no Gaussian
  approximation of the likelihood). Averaged over flat targets,

      R^2 = (1/D) sum_k [2 mu_k / (mu_k + lambda) - (mu_k / (K sigma^2) + (1 - 1/K) mu_k^2) / (mu_k + lambda)^2],

  `D = 4^N - 1`. At the matched `lambda = 1/(K sigma^2)` this is
  `[d_eff(lambda) + Tr J^2 (J + lambda)^-2 / K] / D`: the Wiener value of #407 plus a
  `1/K` term.
- **Observable.** `Y = R^2 / R^2_pure`, with `R^2_pure = K sigma^2 (2^N - 1) / D` the
  shot-starved `R^2` of a circuit whose every record is pure (`Delta = 0`). At the
  matched `lambda`, `Y = lambda D R^2 / (2^N - 1)`, which tends to `E[W] / (2^N - 1)`
  as `lambda -> infinity`: the observable of #407 and #416. The raw `R^2` falls like
  `4^-N` and never crosses; only the normalised one can show a transition.
- **Monte Carlo.** Per circuit, `M` Haar states (64, 32, 16 for `N = 4, 6, 8`) receive
  64 Born shots each (records drawn with the Born rule of `|psi>`, the state evolved
  with the Kraus operator), and the first `K` are used for each `K`. The flat-target
  average is computed exactly per state: `E_o[(f - f_hat)^2] = |g|^2 - s` with
  `s = 2 g_hat . g - |g_hat|^2` and `|g|^2 = 2^N - 1`, so `R^2 = E[s] / (2^N - 1)`
  (the `R^2` of one target is too small to measure with tens of states). 512, 128 and 24
  circuits per `p` for `N = 4, 6, 8` (about 5 h on 4 cores).
- **Theory curves.** The exact formula on the spectra of #407 (`N = 4, 6, 8`, 1024, 384,
  48 circuits near `p_c`, Richardson `2 f(S) - f(S/2)`), for both priors.
- **Flat prior.** `sigma^2 = 1` is no ensemble of states (`sum_a g_a^2 <= 2^N - 1`), so
  it is not simulated with states: it uses the exact formula only. The Monte Carlo also
  applies `lambda = 1/K` to the real Haar states (a mismatched decoder).
- **FSS.** Crossings of the sizes and Houdayer-Hartmann collapse of `N = 4, 6, 8` on
  `0.10 <= p <= 0.24`, `p_c` and `nu` errors from `Q <= 1.3 Q_min`. A collapse is
  called valid only if every neighbouring pair crosses in the window.

## Results

**Validation.** The Monte Carlo agrees with the exact formula evaluated on the same
circuits (`J = J_S`): normalised differences of mean 0.46, 0.47, 0.26 and rms 0.81, 0.98,
1.08 for `N = 4, 6, 8` (70 points each, all `p` and `K`). The test
`test_monte_carlo_agrees_with_exact_r2` checks the same with the exact `J` of a small
circuit (all records enumerated). The formula, not the Gaussian approximation, is the
learnability of this decoder.

![learnability](figures/task_learnability.png)

**Figure 1.** `Y = R^2 / R^2_pure` against `p`. Panels 1-3: i.i.d. Haar inputs at
`K = 1, 8, 64` (`lambda = (2^N + 1)/K`); points: Monte Carlo (±1 s.e. over circuits),
lines: exact formula on the #407 spectra (band ±1 s.e.). Panel 4: flat prior (formula
only), `K = 1` (solid) and 64 (dotted), log scale. Grey band: `p_c` of `Delta`.
At `K = 1` the three sizes cross near `p_c`; at `K = 64` the larger size is above at
every `p` (the rank regime of #407).

![fss](figures/fss_vs_shots.png)

**Figure 2.** Against `K`: (a) `p_c` of the collapse (filled, only where valid) and the
crossings of neighbouring sizes (open triangles); grey band: `p_c` of `Delta`; dashed:
the `lambda = infinity` collapse of `N = 4-8` (#407). (b) `nu`. (c) `Q_min` (all `K`).
Dark blue: Monte Carlo, light blue: exact formula (i.i.d.), orange: flat prior (formula).

| prior, source | `K` | 4/6 | 6/8 | `p_c` (collapse) | `nu` | `Q_min` |
|---|---|---|---|---|---|---|
| i.i.d., formula | 1 | 0.158 ± 0.007 | 0.173 ± 0.022 | 0.160 ± 0.005 | 1.71 ± 0.23 | 0.84 |
| i.i.d., formula | 2 | 0.144 ± 0.006 | 0.172 ± 0.021 | 0.145 ± 0.006 | 1.36 ± 0.21 | 1.1 |
| i.i.d., formula | 4 | 0.132 ± 0.013 | 0.149 ± 0.019 | 0.130 ± 0.008 | 1.00 ± 0.18 | 2.7 |
| i.i.d., formula | 8 | none | 0.148 ± 0.011 | (invalid) | | 7.6 |
| i.i.d., Monte Carlo | 1 | 0.164 ± 0.016 | 0.106 ± 0.023 | 0.154 ± 0.012 | 0.88 ± 0.44 | 0.65 |
| i.i.d., Monte Carlo | 2 | 0.160 ± 0.023 | 0.137 ± 0.019 | 0.140 ± 0.012 | 1.00 ± 0.50 | 0.91 |
| i.i.d., Monte Carlo | 4 | 0.141 ± 0.015 | 0.146 ± 0.018 | 0.130 ± 0.010 | 0.95 ± 0.28 | 1.0 |
| i.i.d., Monte Carlo | 8 | 0.103 ± 0.004 | 0.149 ± 0.019 | 0.114 ± 0.010 | 0.68 ± 0.18 | 2.6 |
| flat, formula | 1 | 0.134 | 0.130 | 0.131 ± 0.005 | 1.04 ± 0.13 | 1.3 |
| flat, formula | >= 2 | none | 0.128 (`K <= 4`) | (invalid) | | >= 6.6 |

![methodology](figures/methodology_iid_K1.png)

**Figure 3.** Monte Carlo at `K = 1`, i.i.d. inputs: (a) `Y` against `p` and the band
`p_c ± δp_c` (inset: linear zoom); (b) collapse at the optimum; (c) Houdayer-Hartmann
quality, contour `Q = 1.3 Q_min`, optimum (dot) and `Delta` of the same circuit (#378,
triangle).

- **i.i.d. inputs, one shot per input.** The flat-task learnability has a transition
  at `p_c = 0.160 ± 0.005`, `nu = 1.71 ± 0.23` (formula, #407 spectra), equal to the
  `lambda = infinity` collapse of #407 (0.160 ± 0.005, 1.73 ± 0.25) and, at 1.5 sigma,
  to `p_c` of `Delta` (0.1685 ± 0.0022). With `K = 1`, `lambda_N = 2^N + 1` is 39, 260 and
  1700 times `mu_bar(N, p_c)`, above the level `99 mu_bar` of #416 for every size. The
  Monte Carlo gives `p_c = 0.154 ± 0.012` and a loose `nu = 0.88 ± 0.44`: with 24
  circuits and 16 states per `p`, `N = 8` is noisy (its 6/8 crossing at 0.106 ± 0.023
  is not resolved).
- **More shots move the transition down, then remove it.** `p_c` falls to 0.145
  (`K = 2`) and 0.130 (`K = 4`) with `nu` dropping to 1.0: a larger budget lowers
  `lambda` and brings the small sizes into the rank regime first (`N = 4` has the
  smallest `lambda / mu_bar` at fixed `K`). From `K = 8` the 4/6 pair no longer crosses
  near `p_c` in the formula and the collapse fails (`Q_min = 7.6`); the Monte Carlo
  still shows a 4/6 crossing at 0.103 at `K = 8` and none from `K = 16`. This is the
  boundary `K ≈ K*/9` of #416 (4.3 for `N = 4`).
- **Flat prior.** With `lambda = 1/K` and `K >= 1` the sizes are near the rank regime:
  at `K = 1` (`lambda = 1`) the curves cross at 0.13-0.14 and collapse at
  `p_c = 0.131 ± 0.005`, `nu = 1.04 ± 0.13`, the shifted values of #407 at
  `lambda ≈ 1-3`; from `K = 2` there is no valid collapse. The `Delta` transition is not
  reachable with the flat prior and an integer number of shots at `N <= 8`, as #416
  found with the Wiener formula. (The `1/K` term matters here: at `K = 1` it adds
  `Tr J^2 (J + 1)^-2` to `d_eff(1)`.)
- **Flat `lambda` on real states.** Applying `lambda = 1/K` to Haar inputs, whose true
  `sigma^2` is `1/(2^N + 1)`, makes the decoder fit the shot noise: `R^2 < 0` at every
  `p` and `K`, with `Y` from -120 to -1 (`N = 4`) and down to -5e4 (`N = 8`). The
  formula with `sigma^2 = 1/(2^N + 1)` and the mismatched `lambda` predicts this.

## What one task looks like (`figures/reconstruction_N4.png`)

![reconstruction](figures/reconstruction_N4.png)

**Figure 4.** One linear target `y = o . g` and its ridge reconstruction `y_hat` on 150
test inputs sorted by `y`, `N = 4`, one circuit at `p = 0.30` (rank `J = 63` of 255).
Top: i.i.d. prior, Haar states and Born shots, `lambda = (2^N + 1)/K`. Bottom: flat
prior, `g ~ N(0, I)` and the Gaussian shot model `phi ~ N(K J_S g, K J_S)` (no state has
this prior), `lambda = 1/K`. Left: a flat target, `K = 10^4`. Middle and right: a target
drawn in the span of the effects, `K = 100` and `10^4`. Titles: test `R^2` of this target
and the exact mean `R^2` over targets of the same kind (`reconstruction.py`).

- A flat target is capped by the span: `R^2 <= rank J / D = 63/255 ≈ 0.25` whatever
  `K` (measured 0.34 and 0.11 for this one target, mean 0.24-0.25). This is the min-cut
  limit of #383: with `T = 4N` and no final readout, the rank stays below `4^N - 1`.
- A target in the span is reconstructed: `R^2` = 0.45 (i.i.d.) and 0.95 (flat) at
  `K = 100`, 0.97 and 1.00 at `K = 10^4`. The flat prior needs fewer shots for the same
  `R^2` because its `lambda = 1/K` is `2^N + 1` times smaller.
- At `K = 1`, where the transition is seen, the same targets have mean `R^2` 0.014
  (i.i.d.) and 0.22 (flat) in the span, and 0.001-0.003 (i.i.d.) for flat targets: the
  transition lives in a small learnable fraction, which only the average over targets
  measures precisely.

## Reading

- With the matched ridge and the i.i.d. prior, the transition of `Delta` is a
  learnability transition of generic (flat) linear tasks: in the shot-starved regime
  (`K` of order 1, `lambda >> mu_bar`), the fraction of a random linear function of
  the input that can be learned per shot, relative to a perfectly purifying circuit,
  is `E[W] / (2^N - 1)`, and its curves for different `N` cross at `p_c`.
- The transition belongs to the record ensemble, not to the task: the flat average over
  targets only selects the observable `Tr J` (Rényi-2), and the prior only fixes
  `lambda(K)`.
- The fixed-`lambda` ridge is the Gaussian (Wiener) decoder. The best linear decoder
  of `phi` for the same prior (a derivation, not simulated here) is
  `sigma^2 (I + (K - 1) sigma^2 J)^-1 phi`, with
  `R^2 = K sigma^2 Tr[J (I + (K - 1) sigma^2 J)^-1] / D`: at `K = 1` this is exactly
  `sigma^2 E[W] / D` for any `sigma^2`, so one shot per input with the optimal decoder
  is always on the `Delta` side.

## Limits

- `N <= 8`, exact simulation; the Monte Carlo `N = 8` has 24 circuits per `p` and gives
  only `p_c`, not `nu`. The theory curves use the #407 spectra (`S = 1024`, Richardson),
  S-limited below `lambda ≈ 1.8` at `N = 8`.
- Flat targets only (no low-weight or local tasks); the target average is exact per
  state, the `R^2` of a single target is not measured.
- The decoder uses `J_S` from 1024 calibration records; the agreement with the formula is
  checked with `J = J_S`.

## Run

    uv run python experiments/synthetic_tasks/run.py --n 4 --circuits 512 --states 64
    uv run python experiments/synthetic_tasks/run.py --n 6 --circuits 128 --states 32
    uv run python experiments/synthetic_tasks/run.py --n 8 --circuits 24 --states 16
    uv run python experiments/synthetic_tasks/analyse.py \
        --born-runs /path/to/born-budget-407/runs
    uv run python experiments/synthetic_tasks/reconstruction.py   # a few minutes

The Monte Carlo runs (`runs/`, about 155 MB) are not committed; they are in the
project folder `synthetic-tasks-418/runs/`. `analyse.py` caches the theory curves of the
#407 spectra in `cache/`.
