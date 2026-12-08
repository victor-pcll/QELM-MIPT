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
  `K Y -> (2^C - 1)(2^N + 1)/(2^N - 1)` does not depend on `K`. Panel (b) shows `Y` on
  the scale of (a) at `K = 2^21` (`lambda_12 = 2e-3`), the value for which `Y(N = 12)`
  stays below 1; since each mode term is at most `1 + 1/K`, this is also an upper bound
  on `Y` at that `K`.
  The spectra of #407 at `K = 128` (`N = 4, 6, 8`, no crossing, `Q_min = 128`) are
  kept in `summary.json` (`k128`).
- **Phase diagram (c): `dY/dN` over `N = 6-12` against `p` and `K`.** At each `(p, K)`,
  the slope of a linear fit of `Y` against `N` over the four sizes; its zero line is
  the transition seen by the four sizes together, and the zero lines of each pair
  (6/8, 8/10, 10/12) are drawn too.
  - `N = 6, 8`: `Y(p, K) = Y_1(p) [Y(p, K) / Y(p, 1)]`, with `Y_1` the Born-sample
    curve of (a) and the ratio from `task_r2` on the #407 spectra (the ratio is far
    less noisy than `Y` itself with 48 circuits at `N = 8`).
  - `N = 10, 12`: `lambda_N = (2^N + 1)/K >= 8` on the grid (`K <= 128`), where the
    exact formula expands as `Y = Y_1 [1 - (1 - 1/K) mu_bar / lambda]` with a relative
    remainder below `mu_bar / lambda^2 <= 2e-3` (`large_lambda_curve`). `mu_bar(p)` of
    `N = 10` comes from the `Tr J`, `Tr J^2` moments of #416 (12 values of `p`);
    `N = 12` uses it times `mu_bar_12 / mu_bar_10 = 0.72` measured at `p = 0.17`
    (the correction is at most 0.5 % at `N = 12`, so this choice does not matter).
  - Each `Y(p)` is a weighted cubic fit in `p` on `0.08-0.30`, so the map is smooth.

## Results

![figure](figures/fig_r2_transition.png)

**Figure** (`figure.py`, PDF in `figures/fig_r2_transition.pdf`). (a) `Y = R^2/R^2_pure`
at `K = 1` against `p`, `N = 6-12` (light to dark blue, ±1 s.e.); grey band
`p_c ± δp_c` of the collapse; inset: collapse against `(p - p_c) N^(1/nu)`. (b) The
same sizes for `K -> infinity`: `K Y`, from the exact rank `2^C - 1` (log scale, ±1
s.e. over 4000 measurement patterns), with the band of (a); inset: the best collapse,
which fails. (c) `dY/dN` over `N = 6-12` in the plane `(p, K)` (red: larger sizes learn less; blue:
they learn more). At small `K` (`Delta_2` regime, `lambda >> mu_bar`) red and blue are
the mixed (`Delta_2 > 0`) and pure (`Delta_2 -> 0`) phases; at large `K` the small
sizes reach the rank / min-cut regime (`R^2 ∝ 2^C`), where `R^2` measures the rank,
not the purity, and larger sizes learn more at every `p`; thick line:
`dY/dN = 0`; thin lines: crossings of the pairs 6/8 (dotted), 8/10 (dashed), 10/12
(dash-dot); dark blue dot: `p_c` of (a).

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
- **Between the two (c)**: at `K = 1` the three pair crossings are 0.168, 0.170 and
  0.168. With more shots, the crossing of the small pair moves down first: at
  `K = 64`, 6/8 crosses at 0.108, 8/10 at 0.142 and 10/12 still at 0.163. The larger
  the sizes, the larger the `K` they tolerate (`K* ~ 2^N`, #416).

Two report figures are also drawn from the same summary:

![K=1 vs K big](figures/fig_r2_k1_vs_kbig.png)

**Panels (a) and (b) alone** (`fig_r2_k1_vs_kbig.pdf`, full width): the clean `K = 1`
crossing with its fit and collapse, and the `K = 2^21` case with no crossing, on the
same axes.

![phase diagram](figures/fig_r2_phase_diagram.png)

**Phase diagram alone** (`fig_r2_phase_diagram.pdf`): the heatmap of `dY/dN` with the
line `dY/dN = 0`, the crossing line of each size pair (6/8, 8/10, 10/12) and the
`K = 1` value of `p_c`. The left phase is labelled "Mixed, no inference" and the right
phase "Pure, inference".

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
- (c) uses spectra only for `N = 6, 8` (`lambda_8 >= 2` on the grid, above the
  `S`-limited range of #407) and the large-`lambda` expansion for `N = 10, 12`; it stops
  at `K = 128`.
- (b) is the `K -> infinity` limit; at finite large `K` the largest sizes recover the
  transition (see above), so the failure at fixed `K` is a finite-size effect.
- The line in (c) is that of the pair 6/8; #416 shows that the boundary in `K` grows
  quickly with `N` (`K ~ 2^(1.4 N)` for i.i.d. inputs).

## Run

    uv run python experiments/r2_transition/figure.py \
        --pc-runs /path/to/pc-nu-no-readout/runs \
        --born-runs /path/to/born-budget-407/runs \
        --moments /path/to/transition-map-416/moments
    uv run python experiments/r2_transition/figure.py --plot-only

The three folders are in the project files (`pc-nu-no-readout/runs/`,
`born-budget-407/runs/`, `transition-map-416/moments/`, about 1 GB). `--plot-only` redraws from
`figures/summary.json`.
