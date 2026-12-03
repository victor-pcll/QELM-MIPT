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
- **`mu_bar(N, p = 0.17)`**: 0.44, 0.25, 0.15, 0.072 for `N = 4` to 10 (#407); beyond,
  `2^(0.55 - 0.425 N)` (fit of these four points, an extrapolation).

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

![map](figures/transition_map.png)

**Figure 2, the map.** Background: `log10(lambda / mu_bar)`. Lines: `lambda = mu_bar`
(black), `0.1` and `10 mu_bar` (dotted), and the two levels calibrated on the measured
FSS (yellow): `lambda = 9 mu_bar` (crossing appears) and `lambda = 99 mu_bar` (`p_c` of
`lambda = inf`). Markers: measured `eps` (as `(1 - eps) / eps`, same colour scale) and
the measured status of the pairs 4/6 and 6/8. Panel (c): the shift of `p_c` against
`lambda / mu_bar` of `N = 4`: the 4/6 crossing appears at `lambda / mu_bar_4 ≈ 4-5`
(flat) and 7-9 (i.i.d.), and `p_c` reaches its `lambda = inf` value at 72 (flat) and
163 (i.i.d.).

| `N` | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|
| i.i.d., `K* = (2^N + 1) / mu_bar` | 39 | 264 | 1650 | 1.4e4 | 9.6e4 | 5.0e6 | 2.6e8 |
| i.i.d., crossing (`K* / 9`) | 4.3 | 29 | 183 | 1600 | 1.1e4 | 5.5e5 | 2.9e7 |
| i.i.d., `p_c` of `Delta` (`K* / 99`) | 0.39 | 2.7 | 17 | 144 | 970 | 5.0e4 | 2.6e6 |
| flat, `K* = 1 / mu_bar` | 2.3 | 4.1 | 6.4 | 14 | 23 | 76 | 250 |
| flat, crossing | 0.25 | 0.45 | 0.71 | 1.5 | 2.6 | 8.4 | 27 |
| flat, `p_c` of `Delta` | 0.02 | 0.04 | 0.06 | 0.14 | 0.24 | 0.77 | 2.5 |

`N >= 12` uses the extrapolated `mu_bar`.

## Reading

- `lambda = mu_bar` is **not** where the transition appears: there `eps ≈ 0.5`, and no
  pair crosses. A crossing needs `lambda` about 5 to 10 times `mu_bar`, and the `p_c` of
  `Delta` about 100 times. In shots, the boundary is 10 and 100 times below `K*`.
- i.i.d. inputs: `K` must stay below `(2^N + 1) / (100 mu_bar) ~ 2^(1.43 N)`, which
  grows fast; with `K = 500`, the pair 6/8 does not cross (`lambda_8 / mu_bar_8 = 3.4`),
  `N = 10` crosses with a shifted `p_c` and `p_c` of `Delta` needs `N >= 12`.
- Flat prior: with `K >= 1` the transition is invisible for `N <= 8` and `p_c` of
  `Delta` needs `N >~ 17` at `K = 1`, `N >~ 25` at `K = 10` (extrapolated `mu_bar`).
- At fixed `K` and i.i.d. inputs, a finite-size scaling mixes sizes in different
  regimes; it is valid only when the **smallest** size is on the `Delta` side.

## Limits

- `mu_bar` is measured only up to `N = 10` (10 circuits, `S = 128`) and the map beyond
  is the fit `2^(-0.425 N)`; `eps` is exact only where the spectra are resolved
  (`N <= 8`, `lambda >~ 1.8` for `N = 8`).
- The two levels (`9 mu_bar`, `99 mu_bar`) are calibrated on `N = 4, 6, 8`. #407 found
  that the `lambda` sufficient for a crossing does not decrease with `N` because the
  gap between the curves of neighbouring sizes also shrinks; the levels may need to
  grow at larger `N`.
- The 6/8 crossing is noisy (48 circuits at `N = 8`, #407).

## Run

    uv run python experiments/transition_map/analyse.py \
        --born-runs /path/to/born-budget-407/runs

`--born-runs` holds `haar_N4.json`, `haar_N6.json`, `haar_N8.json` of
`experiments/born_budget/run.py` (project folder `born-budget-407/runs/`, about 1 GB).
The per-circuit `d_eff(lambda)` are cached in `cache/` (not committed);
`--reuse` redraws the figures from `figures/summary.json` (about 4 min otherwise).
