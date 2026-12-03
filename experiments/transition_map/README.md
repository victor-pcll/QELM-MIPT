# Where the Haar learnability transition is visible: shots `K` vs size `N`, flat vs i.i.d. prior (issue #416)

#407 showed that the transition of `lambda d_eff(lambda)` (`d_eff = Tr[J (J + lambda)^-1]`,
`J` the Born-weighted Fisher frame) is the one of `Delta` (Rényi-2) once `lambda` is
large, and that it disappears at small `lambda` (rank, min cut). This experiment puts
the shot budget `K` back in, for the two input priors, and maps the plane `(N, K)`.
No new circuits: the spectra of #407 (`N = 4, 6, 8`, `T = 4N`) and the moments of
`N = 10`.

## Setting

- **Priors** (`QELM.evaluation.transition_map`): `lambda = 1 / (K sigma^2)`.
  - flat: `sigma^2 = 1` per Pauli coefficient, `lambda = 1 / K`. Formal prior: no
    ensemble of states has it (a state has `sum_a g_a^2 <= 2^N - 1`, the prior gives
    `4^N - 1` on average).
  - i.i.d. Haar (2-design) pure inputs: `sum_{a != 0} <P_a>^2 = 2^N - 1` for every pure
    state, spread evenly by the 2-design, so `sigma^2 = 1 / (2^N + 1)` and
    `lambda = (2^N + 1) / K` (both identities tested).
  - The prior does not change `J` (nor `Tr J`); it only sets `lambda(K)`. At fixed `K`,
    the i.i.d. prior gives a **different `lambda` to each size**.
- **Observable**: `Y = lambda d_eff(lambda) / (2^N - 1)`, Richardson-corrected
  (`2 d_eff(S) - d_eff(S/2)`, #407), which tends to `E[W] / (2^N - 1)` as
  `lambda -> inf`. Crossings of `N = 4/6`, `6/8` and Houdayer-Hartmann collapse of
  `N = 4, 6, 8` on `0.10 <= p <= 0.24`. A point is S-limited when
  `E[d_eff(S/2)] < 0.9 E[d_eff(S)]` at some `p`.
- **Trace deficit** `eps = 1 - lambda E[d_eff] / E[Tr J]` at `p = 0.17`, with the exact
  bounds `mu_bar / (1 + lambda) <= eps <= mu_bar / lambda` (`0 <= J <= 1`,
  `mu_bar = E[Tr J^2] / E[Tr J]`). The model `eps ≈ mu_bar / (lambda + mu_bar)` (a
  spectrum at `mu_bar`) is within 14, 20 and 36 % of the measured `eps` for
  `N = 4, 6, 8` at `lambda >= 1`, so `eps` is a function of `lambda / mu_bar` to that
  accuracy: `eps = 0.1` is `lambda ≈ 9 mu_bar`, `eps = 0.01` is `lambda ≈ 99 mu_bar`.
- **`mu_bar(N, p = 0.17)`** (unbiased moments `E[Tr J^2] / E[Tr J]`, #407):
  0.440 ± 0.004, 0.246 ± 0.005, 0.150 ± 0.017 for `N = 4, 6, 8` (#407 runs,
  interpolated to `p = 0.17`), 0.077 ± 0.007 for `N = 10` (40 circuits, `S = 128`)
  and 0.055 ± 0.026 for `N = 12` (new, 8 circuits, `S = 20`; `Tr J^2` is heavy-tailed
  over circuits). Weighted fit: `mu_bar = 2^(0.48 - 0.415 N)`, slope
  `b = -0.415 ± 0.013`. The slope depends on `p`: -0.48, -0.45, -0.42, -0.33, -0.29 at
  `p = 0.10, 0.14, 0.17, 0.20, 0.24` (`N = 4` to 10; `N = 10` now has 12 values of
  `p`). The `2^(-0.43 N)` of #407 holds only near `p_c`.

## Results

![fss](figures/fss_vs_shots.png)

**Figure 1, at fixed `K`.**

- Flat prior: `K` is `1 / lambda`, the same for all sizes, so this is figure 1(c) of
  #407 read in `K`. The 4/6 crossing exists only for `K <= 0.42` (`lambda >= 2.4`); for
  any `K >= 1` shot there is no 4/6 crossing, and `N = 8` is S-limited. `p_c` of the
  collapse equals the `lambda = inf` value within its error for `K <= 0.03`.
- i.i.d. prior: `lambda_N = (2^N + 1) / K` grows with `N`, so at fixed `K` the large
  sizes are always closer to the `Delta` limit than the small ones. 4/6 crosses up to
  `K = 4.2`, 6/8 up to `K = 100` (at `p* = 0.10`, far below `p_c`), and the collapse of
  `N = 4, 6, 8` agrees with `lambda = inf` for `K <= 0.3`. Above `K ≈ 3`, `N = 4` is in
  the rank regime while `N = 8` is not, and the collapse fails (`Q_min > 3`).

![heatmap](figures/heatmap_lambda_mu_K_N.png)

**Figure 2, the heatmap** (measured sizes only, `N = 4` to 12, no extrapolation):
the three regimes of `lambda / mu_bar` in the plane `(N, K)`, with `mu_bar`
log-interpolated between measured sizes. Red: `lambda < 9 mu_bar`, no crossing (rank,
min cut). Yellow: `9` to `99 mu_bar`, a crossing with `p_c` shifted down. Blue:
`lambda > 99 mu_bar`, `p_c` of `Delta`. The two levels are calibrated on the measured
FSS (figure 4 d).

![mu_bar](figures/mu_bar_fit.png)

**Figure 3, `mu_bar(N)`.** (a) `mu_bar(N, p)`, (b) weighted fit at `p = 0.17`, (c) slope
`b(p)`.

![map](figures/transition_map.png)

**Figure 4, overview** (extrapolated beyond `N = 12` with the fitted slope from the
last measured point): (a, b) `log10(lambda / mu_bar)` with the lines `lambda = mu_bar`,
`9 mu_bar`, `99 mu_bar` and the measured status of the pairs 4/6 and 6/8 at fixed `K`;
(c) `mu_bar(N)`; (d) shift of `p_c` against `lambda / mu_bar` of `N = 4`: the 4/6
crossing appears at `lambda / mu_bar_4 ≈ 4-5` (flat) and 7-9 (i.i.d.), and `p_c`
reaches its `lambda = inf` value at 72 (flat) and 163 (i.i.d.).

Shots `K` at the boundaries (measured `mu_bar`):

| `N` | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|
| i.i.d., `K* = (2^N + 1) / mu_bar` | 39 | 264 | 1700 | 1.3e4 | 7.4e4 |
| i.i.d., crossing appears (`K* / 9`) | 4.3 | 29 | 190 | 1500 | 8200 |
| i.i.d., `p_c` of `Delta` (`K* / 99`) | 0.39 | 2.7 | 17 | 135 | 750 |
| flat, `K* = 1 / mu_bar` | 2.3 | 4.1 | 6.7 | 13 | 18 |
| flat, crossing appears | 0.25 | 0.45 | 0.74 | 1.5 | 2.0 |
| flat, `p_c` of `Delta` | 0.02 | 0.04 | 0.07 | 0.13 | 0.18 |



## Reading

- `lambda = mu_bar` is **not** where the transition appears: there `eps ≈ 0.5`, and no
  pair crosses. A crossing needs `lambda` about 5 to 10 times `mu_bar`, and the `p_c` of
  `Delta` about 100 times. In shots, the boundary is 10 and 100 times below `K*`.
- i.i.d. inputs: `K` must stay below `(2^N + 1) / (100 mu_bar) ~ 2^(1.42 N)`, which
  grows fast; with `K = 500`, the pair 6/8 does not cross (`lambda_8 / mu_bar_8 = 3.4`),
  `N = 10` crosses with a shifted `p_c` and `p_c` of `Delta` needs `N >= 12`.
- Flat prior: with `K >= 1` no pair crosses up to `N = 8`; at `N = 10, 12` a crossing
  needs `K <~ 1.5, 2`, and `p_c` of `Delta` needs `K < 1` at every measured `N`.
- At fixed `K` and i.i.d. inputs, a finite-size scaling mixes sizes in different
  regimes; it is valid only when the **smallest** size is on the `Delta` side.

## Limits

- `mu_bar` is measured up to `N = 12`, with a 47 % error at `N = 12` (8 circuits); only
  figure 4 goes beyond, with the fitted slope. `eps` is exact only where the spectra are
  resolved (`N <= 8`, `lambda >~ 1.8` for `N = 8`).
- The two levels (`9 mu_bar`, `99 mu_bar`) are calibrated on `N = 4, 6, 8`. #407 found
  that the `lambda` sufficient for a crossing does not decrease with `N` because the
  gap between the curves of neighbouring sizes also shrinks; the levels may need to
  grow at larger `N`.
- The 6/8 crossing is noisy (48 circuits at `N = 8`, #407).

## Run

    uv run python experiments/transition_map/analyse.py \
        --born-runs /path/to/born-budget-407/runs \
        --moments-runs /path/to/transition-map-416/moments

`--born-runs` holds `haar_N4.json`, `haar_N6.json`, `haar_N8.json` of
`experiments/born_budget/run.py` (project folder `born-budget-407/runs/`, about 1 GB).
`--moments-runs` holds `haar_N10.json` and `haar_N12.json` with `tr_j`, `tr_j2` per
circuit (project folder `transition-map-416/moments/`); they replace `mu_bar` of
`lambda_scale.json` where present. They are `run.py` circuits with the same seeds:

    OMP_NUM_THREADS=1 uv run python experiments/born_budget/run.py --n 10 \
        --circuits 40 --records 128 --p 0.17
    OMP_NUM_THREADS=1 uv run python experiments/born_budget/run.py --n 10 \
        --circuits 10 --records 128 --p 0.12 0.15 0.16 0.18 0.19 0.22
    uv run python experiments/born_budget/run.py --n 12 --circuits 8 --records 20 \
        --p 0.17 --workers 1

With several workers, set `OMP_NUM_THREADS=1`: threaded BLAS in each worker
oversubscribes the cores and was more than 5 times slower here. `N = 12` needs one
worker (about 8 GB of effects per circuit). The per-circuit `d_eff(lambda)` are cached
in `cache/` (not committed); `--reuse` redraws the figures from `figures/summary.json`.
