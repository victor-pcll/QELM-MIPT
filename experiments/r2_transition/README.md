# The Haar MIPT read off the ridge learnability `R^2` (issue #422)

Report figure. #418 showed that the flat-task learnability `R^2` of the matched ridge
has the transition of `Delta_2` when there are few shots per input, and loses it when
there are many (#407, #416). This folder makes one full-width figure of it for the EPFL
report: (a) the cleanest case, with `p_c` and `nu` from a crossing and a collapse of
`R^2`, (b) the same sizes with infinitely many shots, where `R^2` has no transition,
(c) the phase diagram in `(p, K)` that joins the two.

## Experiment overview

| | |
| --- | --- |
| Script | `experiments/r2_transition/figure.py` (no new circuit simulation) |
| Library | `QELM.evaluation.synthetic_tasks` (`task_r2`, `one_shot_y`, `one_shot_bias_bound`; tests in `tests/test_synthetic_tasks.py`), `QELM.evaluation.mincut_graph.periodic_mincut` (tests in `tests/test_mincut_graph.py`) |
| Physical model | periodic Haar brickwork, `Z` measurement of each site with probability `p` after every half-layer, `T = 4N`, no final readout |
| Task and readout | flat Gaussian linear targets of Haar-random pure inputs, ridge `(J + lambda)^-1 phi / K` with the matched i.i.d. prior `lambda = (2^N + 1) / K`; observable `Y = R^2 / R^2_pure` |
| Data | (b) 4000 measurement patterns per `p` and `N` (min cut); (a) Born samples of `Delta_2` of `pc_nu_no_readout` (`N = 4-12`; 8000, 8000, 6000, 6000 and 300-1000 samples per `p`); (b, c) spectra of #407 (`N = 4, 6, 8`; 1024, 384, 48 circuits near `p_c`, `S = 1024` records, Richardson `2 f(S) - f(S/2)`) |
| Issues / PRs | #422; builds on #407, #416, #418, #420 |

## Choice of the cases

- **Clean case (a): `K = 1`, i.i.d. prior, `N = 6, 8, 10, 12`, `0.12 <= p <= 0.22`.**
  With one shot per input, `lambda_N = 2^N + 1` is 39 (`N = 4`) to more than 1700 (`N >= 8`) times `mu_bar` (#416), far
  in the regime where `Y` tends to `E[W] / (2^N - 1)`. There the formula of #418 reduces
  exactly to

      Y = [Tr J - sum_k mu_k^3 / (mu_k + lambda)^2] / (2^N - 1),   Tr J = E_0[W],

  with `W(m) = 2^(N - Delta_2(m)) - 1`, and the second term is a relative bias below
  `mu_bar / lambda^2 <= 1 / (2^N + 1)^2` (2.4e-4 at `N = 6`, below 1.5e-5 from `N = 8`),
  far below the statistical errors (`one_shot_y`, tested). So `Y` at `K = 1` is measured
  without spectra from the Born samples already computed for the `Delta_2` collapse of
  the report, which gives the largest sizes (`N` up to 12). Check: on `N = 4, 6, 8`, the
  same `Y` from `task_r2` on the independent #407 spectra agrees within errors (rms pull
  0.75, 0.68, 0.91 over 11 values of `p`).
  `N = 4` is left out of the fit: with it `Q_min` rises from 1.1 to 4.1 (finite-size
  corrections), and the window `0.12-0.22` gives the lowest `Q_min` (1.38 on
  `0.10-0.24`, 2.0 on `0.10-0.30`, same `p_c` and `nu` within errors).
- **Failing case (b): `K -> infinity`, same `N = 6-12`, same layout as (a).** With the
  i.i.d. prior no moderate `K` fails at every size: `lambda_N = (2^N + 1)/K` grows like
  `2^N`, so at `K = 128` the sizes 10 and 12 (`lambda = 8` and 32, about 100 and 600
  `mu_bar`) are back on the `Delta` side and cross again; making `N = 12` fail needs
  `lambda_12` far below the spectrum of `J`. In that limit the exact formula gives
  `R^2 = (1 + 1/K) rank J / D` at the matched `lambda` (each non-zero mode contributes
  `1 + 1/K`), with `rank J = 2^C - 1` exactly for Haar, `C` the min cut of the periodic
  half-layer brickwork (`periodic_mincut`, new; `dim span{E_m} = 2^C` checked against
  every record enumerated on `N = 4, 6` circuits). So
  `Y = (1 + 1/K) (2^C - 1)(2^N + 1) / (K (2^N - 1))`: `Y -> 0` for every `N`, and
  `K Y -> (2^C - 1)(2^N + 1)/(2^N - 1)` does not depend on `K`. Panel (b) shows `K Y`
  (log scale), with the same Houdayer-Hartmann fit as (a) applied to `log10(K Y)`.
  The spectra of #407 at `K = 128` (`N = 4, 6, 8`, no crossing, `Q_min = 128`) are
  kept in `summary.json` (`k128`).
- **Phase diagram (c): `Y_8 - Y_6` against `p` and `K`** (the two largest sizes with
  spectra). To remove the circuit-to-circuit noise of `N = 8` (48 circuits), `Y(p)` of
  each size at each `K` is a weighted cubic fit in `p` on `0.08-0.30`
  (`chi^2/dof` 1.4-2.0 for `N = 6`, 1.0-1.1 for `N = 8`). The zero line is the
  crossing `p*(K)`; its error bars come from 400 parametric bootstrap redraws of the
  points.

## Results

![figure](figures/fig_r2_transition.png)

**Figure** (`figure.py`, PDF in `figures/fig_r2_transition.pdf`). (a) `Y = R^2/R^2_pure`
at `K = 1` against `p`, `N = 6-12` (light to dark blue, ±1 s.e.); grey band
`p_c ± δp_c` of the collapse; inset: collapse against `(p - p_c) N^(1/nu)`. (b) The
same sizes for `K -> infinity`: `K Y`, from the exact rank `2^C - 1` (log scale, ±1
s.e. over 4000 measurement patterns), with the band of (a); inset: the best collapse,
which fails. (c) `Y_8 - Y_6` in the plane `(p, K)` (red: the larger size learns less,
mixed phase, no inference; blue: it learns more, purifying phase, inference); black line: zero, the crossing
`p*(K)`; open dots: `p*` with bootstrap errors at `K = 1, 2, ..., 64`; dark blue dot:
`p_c` of (a).

- **`K = 1`: `p_c = 0.1693 ± 0.0018`, `nu = 1.61 ± 0.12`, `Q_min = 1.11`** (errors:
  projected half-widths of `Q <= 1.3 Q_min`). The six pairwise crossings lie between
  0.167 and 0.172. This is the `Delta_2` result of the report (same circuit,
  `N = 8-12`: `p_c = 0.1705 ± 0.0030`, `nu = 1.59 ± 0.14`) within 0.4 sigma, and
  close to Zabalo et al. 2020 (`p_c = 0.162 ± 0.003`, `nu = 1.3 ± 0.1`, Rényi-2 `I_3`).
- **`K -> infinity`: no pair of `N = 6-12` crosses on `0.10 <= p <= 0.30`**, and the
  best collapse has `Q_min = 5.6e4` (at the edge of the grid, `p_c = 0.30`). The
  curves are ordered by `N` at every `p`, by a factor 8-13 per step of 2 in `N`: the
  rank is `2^C` with `log2 E[2^C] / N` between 1.69 and 1.74 at `p = 0.10` and 1.55
  at `p = 0.30` for all four sizes: a Rényi-0 count proportional to `N`, with no
  transition (#321). (With the #407 spectra at
  `K = 128`, `N = 4, 6, 8` do not cross either, `Q_min = 128`.)
- **Between the two**, `p*(K)` of `N = 6/8` moves from 0.176 ± 0.010 (`K = 1`) to
  0.141 ± 0.006 (`K = 16`) and 0.109 ± 0.004 (`K = 64`), and leaves the window near
  `K ≈ 100`. Each factor 2 in `K` halves `lambda` and moves `p*` down, by 0.004 at
  small `K` and by 0.016 from `K = 8`.

## Reading

The ridge learnability is an order parameter of the MIPT as long as the shot budget per
input is small enough for the ridge to stay in the large-`lambda` regime
(`lambda >~ 100 mu_bar`, #416). In that regime it measures `E[W]`, the Born-averaged
purity of the records, and gives the `p_c` and `nu` of `Delta_2`. With more shots the
small sizes reach the rank regime first, the crossing drifts down and then disappears:
the transition is a property of the record ensemble, which `R^2` shows only through a
regularised readout.

## Limits

- (a) uses the exact reduction of `R^2` at `K = 1` (bias bound above), not a
  simulation of the decoder; the decoder itself was checked against the formula by
  Monte Carlo in #418.
- (c) stops at `N = 8` (spectra with `S = 1024` records); `lambda_8 >= 2` on the
  whole grid, above the `S`-limited range (`lambda <~ 1.8`) of #407.
- (b) is the `K -> infinity` limit; at finite large `K` the largest sizes recover the
  transition (see above), so the failure at fixed `K` is a finite-size effect.
- The line in (c) is that of the pair 6/8; #416 shows that the boundary in `K` grows
  quickly with `N` (`K ~ 2^(1.4 N)` for i.i.d. inputs).

## Run

    uv run python experiments/r2_transition/figure.py \
        --pc-runs /path/to/pc-nu-no-readout/runs \
        --born-runs /path/to/born-budget-407/runs
    uv run python experiments/r2_transition/figure.py --plot-only

The two folders are in the project files (`pc-nu-no-readout/runs/`,
`born-budget-407/runs/`, about 1 GB). `--plot-only` redraws from
`figures/summary.json`.
