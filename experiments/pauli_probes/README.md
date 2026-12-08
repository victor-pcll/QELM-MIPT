# Isotropic tomography with single-Pauli probes `(I ± P)/2^N` (issue #435)

#418 showed that the flat-task learnability `Y = R^2 / R^2_pure` of a fixed-`lambda`
ridge, with Haar-random pure inputs and `K` Born shots per input, crosses at the
Haar MIPT at small `K`. Preparing Haar states needs a deep random circuit before the
QELM. This experiment replaces them by a finite ensemble of simple mixed states: one
non-identity Pauli string `P_a` drawn uniformly among the `D = 4^N - 1`, a sign
`s = ±1` drawn uniformly, and the input `rho = (I + s P_a) / 2^N`. It checks the
hypothesis that the exact `R^2` formula and the transition carry over with only
`sigma^2` changed, and measures what the change costs.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `experiments/pauli_probes/run.py` (Monte Carlo), `analyse.py` (formula, FSS, figures) |
| Library | `QELM.evaluation.pauli_probes` (tests: `tests/test_pauli_probes.py`), with `QELM.evaluation.synthetic_tasks` |
| Physical model | periodic Haar brickwork, `Z` measurement of each site with probability `p` after every half-layer, `T = 4N`, no final readout (as in #407, #418) |
| System sizes `N` | Monte Carlo 4, 6, 8; formula 4, 6, 8 (spectra of #407) and 10 (moments of #416) |
| Control parameters | `p` in {0.06, 0.10, 0.12, ..., 0.24, 0.30} (Monte Carlo); shots `K` from 1 to 256 (Monte Carlo) and to `2^16` (formula) |
| Inputs | `(I ± P_a)/2^N`, `sigma^2 = 1/(4^N - 1)` per Pauli coefficient |
| ML task | flat Gaussian Pauli targets `f = o . g`, `o ~ N(0, I)`; ridge `g_hat = (J_S + lambda)^-1 phi / K` with the matched `lambda = (4^N - 1)/K`; test `R^2` averaged over targets |
| Issues / PRs | #435 (builds on #407, #416, #418, #420) |

## Methodology

- **Why the formula carries over.** The mean `R^2` of #418 only uses
  `E[phi g^T] = K sigma^2 J` and `E[phi phi^T] = K J + K (K - 1) sigma^2 J^2`, which
  hold for any input ensemble with `E[g] = 0` and `E[g g^T] = sigma^2 I`, because the
  Born probability is linear in `g`. For the probes `g_b = s delta_ab`: the sign gives
  `E[g] = 0`, the uniform string gives `E[g g^T] = I / D`. `J = E_0[c c^T]` belongs to
  the circuit, not to the inputs. So the formula is the same with
  `sigma^2 = 1/(4^N - 1)` (instead of `1/(2^N + 1)` for Haar states) and the matched
  ridge is `lambda = 1/(K sigma^2) = (4^N - 1)/K`. `test_ensemble_moments_are_isotropic`
  checks both moments exactly at `N = 2`.
- **Exact Born shots of a probe.** `Pr(m | rho) = p_0(m) (1 + s Tr[e_m P_a])`, with
  `p_0` the Born rule of the maximally mixed input and `|Tr[e_m P_a]| <= 1`. Records
  are drawn from `p_0` and kept with probability `(1 + s Tr[e_m P_a]) / 2` (rejection;
  half are kept on average). `test_probe_sampler_follows_born_rule_of_the_mixed_state`
  compares the frequencies of 20 000 records with `Tr[K_m rho K_m^dagger]` on every
  record of a small circuit. In an experiment, the same distribution comes from
  preparing, for each shot, a random eigenstate of `P_a` with eigenvalue `s`.
- **Monte Carlo.** As in #418: per circuit, `S = 1024` calibration records give `J_S`;
  `M` probes (64, 32, 16 for `N = 4, 6, 8`) receive `K_max` shots each (256, 256, 64),
  the first `K` are used for each `K`. Since `|g|^2 = 1`, `R^2 = E[s]` with the
  per-probe `s = 2 g_hat . g - |g_hat|^2` (exact average over flat targets). 128, 24
  and 6 circuits per `p` for `N = 4, 6, 8`.
- **Formula curves.** `task_r2` with `sigma^2 = 1/(4^N - 1)` on the spectra of #407
  (`N = 4, 6, 8`: 1024, 384, 48 circuits near `p_c`, Richardson `2 f(S) - f(S/2)`). For
  `N = 10` only the unbiased moments `Tr J`, `Tr J^2` are available (#416, 10-40
  circuits per `p`), and the expansion
  `R^2 = [Tr J / lambda - (1 - 1/K) Tr J^2 / lambda^2] / D` is used where
  `lambda >= 1.2 10^4` (`lambda / mu_max > 10^3`). On the `N = 4, 6, 8` spectra the
  expansion differs from the full formula by at most 0.4 %, 0.03 %, 0.002 % for
  `K <= 2^N`.
- **FSS.** Crossings and Houdayer-Hartmann collapse on `0.10 <= p <= 0.24`, `p_c` and
  `nu` errors from `Q <= 1.3 Q_min`; a collapse is called valid only if every pair of
  neighbouring sizes crosses (code of `synthetic_tasks/analyse.py`).

## Results

**Validation (Monte Carlo against the formula).** With real probe states and exact
Born shots, the Monte Carlo agrees with the formula evaluated on the same circuits
(`J = J_S`): normalised differences of mean 0.02, 0.04, -0.02 and rms 0.82, 0.99, 1.29
for `N = 4, 6, 8` (50, 50, 40 points: all `p` and `K`; `N = 8` has only 6 circuits per
`p`, so its circuit errors are themselves uncertain). `test_monte_carlo_agrees_with_exact_r2`
checks the same at `K = 1` and 16 with the exact `J` of a small circuit (all records
enumerated). The formula with `sigma^2 = 1/(4^N - 1)` is the learnability of this
decoder on these inputs.

**The Monte Carlo alone does not resolve the transition.** Its crossings and collapse
(light blue in Figure 2) have `δp_c` from 0.03 to 0.16: with 6-128 circuits and 16-64
probes per circuit the points carry 10-40 % errors. The noise per probe is the reason:
the standard deviation over probes of `s` divided by `R^2` (median over circuits) is

| `K` | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| `N = 4` | 9.1 | 4.8 | 2.6 | 1.6 | 1.0 |
| `N = 6` | 17.7 | 9.3 | 4.7 | 2.7 | 1.7 |
| `N = 8` | 36.2 | 17.5 | 8.7 | 4.9 | |

It doubles from one size to the next (`~ 2^{N/2}`) and falls like `K^{-1/2}`: a
relative error `ε` on `R^2` at `K = 1` needs about `(2^{N/2+1.2} / ε)^2` test probes,
i.e. `5 10^5` probes for 5 % at `N = 8`. For comparison, at `N = 4` and `K = 1` the
ratio is 3.8 for Haar inputs, and 3.9 for probes at the same `lambda = 17` (`K = 16`).

**The hypothesis holds.** At `K = 1` the formula with the probes gives, on
`N = 4, 6, 8, 10`, `p_c = 0.160 ± 0.006`, `nu = 1.70 ± 0.30`, `Q_min = 0.99`: the same
as Haar inputs at `K = 1` (`N = 4, 6, 8`: 0.160 ± 0.005, 1.71 ± 0.23) and as the
`lambda = infinity` collapse of #407 (0.160 ± 0.005, 1.73 ± 0.25), 1.4 sigma from `p_c`
of `Delta` (0.1685 ± 0.0022). With the probes the `N = 10` curve is reachable at `K = 1`
(`lambda = 4^10 - 1 ≈ 10^6`), which it is not with Haar inputs (`lambda = 1025` is not
large enough for the moment expansion).

![methodology](figures/methodology_probes_K1.png)

**Figure 1.** Exact formula with the probes, `K = 1`, `N = 4-10`. (a) `Y` against `p`,
band `p_c ± δp_c` (inset: linear zoom). (b) Collapse at the optimum. (c)
Houdayer-Hartmann quality, contour `Q = 1.3 Q_min`, optimum (dot) and `Delta` of the
same circuit (#378, triangle). Errors: ±1 s.e. over circuits.

**Same physics at the same `lambda`, not at the same `K`.** At a fixed `lambda` the
two ensembles give the same `Y` and the same raw `R^2` up to the `1/K` term
(`test_same_lambda_gives_same_r2_as_haar`), and `lambda` is what decides whether the
transition is seen (#416: `lambda >> mu_bar`). Since `lambda = (4^N - 1)/K` instead of
`(2^N + 1)/K`, the probes need `2^N - 1` times more shots to reach the same `lambda`:

| `K` | probes, `N = 4-10`: `p_c` | `nu` | `Q_min` | Haar, `N = 4-8`: `p_c` | `nu` | `Q_min` |
|---|---|---|---|---|---|---|
| 1 | 0.160 ± 0.006 | 1.70 ± 0.30 | 0.99 | 0.160 ± 0.005 | 1.71 ± 0.23 | 0.84 |
| 2 | 0.159 ± 0.006 | 1.67 ± 0.30 | 0.99 | 0.145 ± 0.006 | 1.36 ± 0.21 | 1.1 |
| 4 | 0.156 ± 0.005 | 1.57 ± 0.24 | 0.98 | 0.130 ± 0.008 | 1.00 ± 0.18 | 2.7 |
| 8 | 0.153 ± 0.006 | 1.51 ± 0.19 | 1.03 | (no 4/6 crossing) | | 7.6 |
| 16 | 0.145 ± 0.006 | 1.34 ± 0.24 | 1.3 | (invalid) | | 19 |
| 32 | 0.135 ± 0.008 | 1.18 ± 0.18 | 2.3 | (invalid) | | 40 |
| 64 | (no 4/6 crossing) | | 7.5 | (invalid) | | 92 |

The window where the transition is seen at `p_c ≈ 0.16` is `K <= 8` for the probes
(`K <= 1` for Haar inputs); in both cases `p_c` and `nu` drift down as `K` grows (the
rank regime of #407 reaches `N = 4` first), and the collapse fails when
`lambda_{N=4} = 255/K` drops to about 4 (probes, `K = 64`) or `17/K` to about 2 (Haar,
`K = 8`).

**The price is the amplitude.** At the same `K` the raw `R^2` is smaller by
`sigma^2_Haar / sigma^2_probe = 2^N - 1` in the small-`K` regime
(`R^2 ≈ K sigma^2 Tr J / D`):
at `p = 0.16` and `K = 1`, `R^2 = 1.7 10^-4, 2.7 10^-6, 4.3 10^-8, 6.9 10^-10` for
`N = 4, 6, 8, 10` (Haar inputs: 15, 63, 255, 1023 times larger).

![fss](figures/fss_vs_shots.png)

**Figure 2.** Against the shots per input `K`: (a) `p_c` of the collapse (only where
every neighbouring pair crosses), grey band `p_c` of `Delta`, dashed `lambda = infinity`
(#407); (b) `nu`; (c) `Q_min`; (d) raw `R^2` at `p = 0.16`, Haar inputs (solid) and
probes (dashed). Dark blue: probes, formula, `N = 4-10` (`N = 4-8` where the
expansion for `N = 10` does not hold); light blue: probes, Monte Carlo `N = 4-8`
(not resolved, see above);
orange: Haar inputs, formula, `N = 4-8`.

![curves](figures/probe_learnability.png)

**Figure 3.** `Y` against `p` for the probes at `K = 1, 16, 256` (points: Monte Carlo,
±1 s.e. over circuits; lines: formula, band ±1 s.e.), and at `K = 1` the formula for
Haar inputs (solid) and probes (dashed). Grey band: `p_c` of `Delta`.

## What this means for a QELM task

- The probe ensemble is a valid, much simpler input set for the isotropic tomography
  task: no deep scrambling circuit before the QELM, a finite set of `2 (4^N - 1)`
  states, and each state is a mixture of Pauli eigenstates (stabilizer states).
- What it measures is the same as with Haar inputs: in the shot-starved regime
  `Y -> E[W] / (2^N - 1)`, the mean purity of the record effects, i.e. the trace of the
  Fisher frame. It is still a tomography task (predict the Pauli vector of the probe),
  not a classification task on classical data.
- The cost moves from state preparation to sampling: `2^N - 1` times more shots per
  input for the same `lambda`, and a raw `R^2` that falls like `K / 4^N` per input.
  The statistical error per test probe relative to `R^2` grows like `2^{N/2}` at fixed
  `K` (table above), so the number of test probes needed for a given precision grows
  like `2^N`; it is the same as with Haar inputs at the same `lambda`.
