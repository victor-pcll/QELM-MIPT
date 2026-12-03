# Haar learnability with ridge `lambda > 0` and a finite shot budget `K` (issue #407)

In Haar circuits without final readout, `R^2_flat(inf)` (ridge at `lambda -> 0+`,
infinitely many shots) is set by the rank `D = 2^C` of the span of the effects (min
cut, a Rényi-0 quantity) and has no crossing in `p` from `N = 8` to 128. This
experiment asks whether a regularised decoder (`lambda > 0`) or a finite number of
shots `K` brings the learnability transition back.

## Method

- **Circuit**: periodic Haar brickwork of `QELM.evaluation.haar_mipt`, a `Z`
  measurement of each site with probability `p` after every half-layer, no final
  readout, `T = 4N`. Gates **and** measured sites are drawn once per circuit; records
  are drawn from it with the Born rule of the maximally mixed input.
- **Fisher frame**: with `c_a(m) = Tr[E_m P_a] / Tr E_m` (non-identity Pauli strings of
  the inputs), `J = E_{m ~ Born}[c(m) c(m)^T]` is the Fisher information of one
  record about the Pauli coefficients `g` of the input (`rho = 2^-N (I + sum g_a P_a)`,
  near `g = 0`). `rank J = D` and `Tr J = E[W]`, the Fourier weight of #314.
- **Ridge and shots**: for a flat-prior linear target and a prior `g ~ N(0, sigma^2)`,
  `K` records give the posterior precision `I / sigma^2 + K J`, and the ridge (Wiener)
  `R^2` is `d_eff(lambda) / (4^N - 1)`, `d_eff(lambda) = Tr[J (J + lambda)^-1]`,
  `lambda = 1 / (K sigma^2)`. `lambda -> 0+` gives back the rank. For
  `lambda >> mu_max`, `lambda d_eff -> Tr J = E[W]`. With Haar-random (2-design)
  inputs `sigma^2 = 1 / (2^N + 1)`, so `lambda = (2^N + 1) / K`: any `K << 2^N` is
  in this limit, where the number of directions learned per shot is
  `E[W] / (2^N + 1) ≈ E[2^-Delta]`.
- **Estimator** (`QELM.evaluation.born_spectrum`): the spectrum of `J_S`, `S = 1024`
  Born records per circuit, from the `S x S` Gram matrix `2^N Tr[e_s e_t] - 1`. It is
  biased low once `lambda` is not much larger than `Tr J / S`; the spectrum of the
  first `S / 2` records is stored too, and a point is called **S-limited** when
  `d_eff(S/2) < 0.9 d_eff(S)` at some `p`.
- **Data**: `N = 4, 6, 8` with 1024, 384, 48 circuits per `p` on `0.10 <= p <= 0.24`
  (step 0.01) and 256, 128, 16 circuits on the coarse grid `0.04` to `0.40`, `S = 1024`
  records (about 4 h on 4 cores); the first 16 circuits of `N = 8` again with
  `S = 4096` records for 8 values of `p` (`runs_s4096/`, about 5 h, figure 3 only); `N = 10` with 10 circuits and `S = 128` records for 6 values of `p`
  (only the moments of `J`, about 2.5 h). The FSS of the `K << 2^N` limit uses the larger runs of
  `experiments/pc_nu_no_readout` (`N = 4` to 12, `T = 4N`).

## Results

![crossover](figures/deff_crossover.png)

**Finite-`S` bias.** `d_eff(J_S)` is biased low, and the bias halves when `S` doubles
(checked on the 16 circuits of `N = 8` with `S = 512` to 4096). Panels (b) to (d)
therefore use the Richardson value `2 d_eff(S) - d_eff(S / 2)` per circuit. On these
circuits (`p = 0.16, 0.20`), the value from `S = 1024` is below the one from
`S = 4096` by 3 % at `lambda = 1`, 0.6-0.7 % at `lambda = 3` and 0.1-0.2 % at
`lambda = 10`. The raw `S = 1024` value is 5 % below it at `lambda = 3`, even where the
`S / 2` criterion calls it resolved: larger than the gap between `N = 6` and 8
(below 1 %), so the correction is needed, and points with `lambda < 3` remain
qualitative.

**Figure 1.** (a) `eta = d_eff / (2^N - 1)` at `lambda = 0.03` (raw `S = 1024`):
rank-dominated, the larger size is above at every `p`. (b) `lambda eta` at `lambda = 3`
near `p_c`, with its exact `lambda -> infinity` limit `E[W] / (2^N - 1)` from the same
records (dotted, ±1 s.e.). (c) Crossing `p*` of neighbouring sizes and
Houdayer-Hartmann collapse `p_c` of `N = 4, 6, 8` (1.3 `Q_min`) against `lambda`, both
on `0.10 <= p <= 0.24`; at `lambda = infinity`, the same observables on the same
records, the crossings of neighbouring sizes `N = 4` to 12 (diamonds) and the collapse
of `N = 4` to 12 (band) of `E[W] / (2^N - 1)` from `pc_nu_no_readout`. (d) `nu` of the
collapse.

| `lambda` | 3 | 10 | 30 | 100 | `infinity` (same runs) | `infinity`, `N = 4` to 12 |
|---|---|---|---|---|---|---|
| `p_c`, collapse | 0.131 ± 0.006 | 0.147 ± 0.005 | 0.156 ± 0.005 | 0.159 ± 0.005 | 0.160 ± 0.005 | 0.1645 ± 0.0030 |
| `nu`, collapse | 1.05 ± 0.15 | 1.44 ± 0.21 | 1.60 ± 0.22 | 1.68 ± 0.22 | 1.73 ± 0.25 | 1.67 ± 0.15 |
| `p*`, 4/6 | 0.132 ± 0.013 | 0.146 ± 0.006 | 0.155 ± 0.007 | 0.157 ± 0.006 | 0.158 ± 0.006 | 0.155 ± 0.005 |

- `lambda eta -> Tr J / (2^N - 1) = E[W] / (2^N - 1)` as `lambda -> infinity`, for any
  spectrum of `J` (no prior enters), with `Tr J = sum_a E[c_a^2] = E[W]` (Parseval).
- `p_c(lambda)` and `nu(lambda)` rise smoothly with `lambda` and approach their
  `lambda = infinity` values for `lambda >~ 30`. There `lambda / mu_bar(N, p_c) >= 70`
  for `N = 4` to 8, so `lambda d_eff` is within 1.5 % of `Tr J` (exact bound); `p_c`
  still moves by 0.004 from `lambda = 30` to infinity, within its error. At `lambda = 3`
  the collapse sits at 0.13: a finite `lambda` (a large budget, `K = (2^N + 1)/lambda`)
  gives a **lower** `p_c`; the `Delta` value is the shot-starved limit `K << 2^N`.
- At `lambda = infinity` the collapse of `N = 4` to 8 (0.160 ± 0.005) agrees with that of
  `N = 4` to 12 (0.1645 ± 0.0030) and, at 1.5 sigma, with `p_c` of `Delta`
  (0.1685 ± 0.0022). **Normalisation:** on the same runs, `E[W] / (2^N - 1)` gives
  `p_c = 0.1645 ± 0.0030` (`Q_min = 4.8`) and `E[2^-Delta] = (1 + E[W]) / 2^N =
  f + (1 - f) / 2^N` gives `0.1707 ± 0.0018` (`Q_min = 2.0`, figure 2), on
  `0.10 <= p <= 0.24` or 0.30 alike. The two differ by a `2^-N` correction, so the gap
  (1.8 sigma) is a finite-size effect of the choice of observable. The crossings of neighbouring sizes drift with `N` (0.155, 0.168,
  0.172, 0.167 from 4/6 to 10/12): the `N <= 8` value is the small-size one.
- The 6/8 crossing is ill-defined: with 48 circuits the two curves stay within their
  error bars over most of `0.15 <= p <= 0.24` (panel b), the first sign change jumps
  between 0.15 and 0.17, and its bootstrap error is 0.01 to 0.02. The collapse uses all
  points and is the estimate to quote.

![anneal](figures/haar_anneal_T4N.png)

**Figure 2.** The shot-limited limit `E[2^-Delta] = (1 + E[W]) / 2^N` (mean over
circuits and Born records), `N = 4` to 12, `T = 4N`, `0.10 <= p <= 0.30`.
Houdayer-Hartmann optimum `p_c = 0.1707 ± 0.0018`, `nu = 1.60 ± 0.08` (half-widths of
`Q <= 1.3 Q_min`), `Q_min = 2.0`. Crossings of neighbouring sizes: 0.174, 0.169, 0.172,
0.167 (±0.002 to 0.005). The quenched `Delta` on the same data gives
`p_c = 0.1685 ± 0.0022`, `nu = 1.59 ± 0.09` (#378).

## Reading

- **Lever A (`lambda > 0`) and lever B (finite `K`) are the same knob**,
  `lambda = 1 / (K sigma^2)`, and both bring a crossing back, but not a new one: as soon
  as the curves cross, `lambda d_eff` is within about 10 % of `Tr J = E[W]`, uniformly in `p`, so the
  transition is that of the Born-averaged Rényi-2 weight, i.e. of `Delta` (lever C,
  annealed over records). Its `(p_c, nu)` equals that of `Delta` within the errors.
- **What does not hold** in the proposed text: the ghost directions of the min cut are
  not at `1e-15`; at `N <= 8` the spectrum of `J` is spread over `O(0.01 - 1)`, and a
  small `lambda` (`<= 0.3` for `N = 4, 6`) still counts them: no crossing. The
  crossover scale `mu_bar` decreases with `N` (next section). And `nu = 1.6` is the small-size value of
  `Delta`, not a confirmation of the literature `nu ≈ 1.3`.
- **Limits**: exact spectra only up to `N = 8` (48 circuits near `p_c`, S-limited
  below `lambda ≈ 1.8` with `S = 1024` after the Richardson correction); the claim `lambda d_eff ≈ E[W]` for `lambda >> mu_max` is exact, and
  `mu_max` of `J_S` is 1.0 to 1.6 here.

## When does the crossing appear? (`figures/lambda_scale.png`)

![lambda scale](figures/lambda_scale.png)

**Exact bound.** Since `lambda / (mu + lambda) >= 1 - mu / lambda`,

    0 <= 1 - lambda d_eff(lambda) / Tr J <= mu_bar / lambda,   mu_bar = Tr J^2 / Tr J,

and for the circuit average the same holds with `mu_bar = E[Tr J^2] / E[Tr J]`. `Tr J^2 =
E[(c . c')^2]` over two independent records, so `mu_bar` has an unbiased estimator
(`frame_moments`, mean of the squared off-diagonal Gram entries) that does not suffer
from the S-limitation of the spectrum: it is measured up to `N = 10`.

**Figure 3.** (a) `alpha(lambda) = -d ln E[d_eff] / d ln lambda` at `p = 0.16`: 0 when
`d_eff` counts the rank, 1 when `lambda d_eff = Tr J`; dotted: `mu_bar(N)`. (b)
`mu_bar(N, p)` (dots, `N = 4` to 10) and `lambda_alpha(N, p)`, where `alpha = 1/2`
(open squares, only where resolved). (c) Against `N`, at `p_c = 0.17`: `mu_bar`, the
measured onset of the crossing of `(N, N + 2)` (bar: last `lambda` without / first with
a crossing; triangle: upper bound, smaller `lambda` S-limited), and the `lambda` that
the exact bound proves sufficient for a crossing (diamonds; it uses
`f = E[W] / (2^N - 1)` of the `pc_nu_no_readout` runs, lowered by two error bars).

| | `N = 4` | 6 | 8 | 10 |
|---|---|---|---|---|
| `mu_bar(N, p_c)` | 0.44 | 0.25 | 0.15 | 0.072 |

| pair | 4/6 | 6/8 | 8/10 |
|---|---|---|---|
| measured onset (crossing in `0.10 <= p <= 0.24`) | 1.8 to 2.4 | <= 1.8 | not measurable |
| sufficient `lambda` (exact bound) | 9.5 | 11.6 | 8.2 |

- `mu_bar(N, p_c)` decreases like `2^(-0.43 N)` from `N = 4` to 10: at fixed `lambda`,
  `lambda d_eff` gets closer to `E[W]` as `N` grows.
- The onset is now read inside `0.10 <= p <= 0.24` and on the bias-corrected `d_eff`.
  The earlier 4/6 onset (0.32 to 0.46) was a crossing near `p = 0.06`, far from `p_c`,
  and the earlier 6/8 crossing at `lambda = 0.32` (`S = 4096` for `N = 8` against a
  biased `S = 1024` for `N = 6`, `p = 0.150 ± 0.03`) is not confirmed: 6/8 is
  S-limited below `lambda ≈ 1.8` and crosses there. Within these limits the onset
  does not grow from 4/6 to 6/8, but this rests on one upper bound.
- The sufficient `lambda` of the bound stays near 10 (it is conservative: the bound
  takes every eigenvalue at the worst place); it does not decrease, because the gap
  between the `E[W]` curves of neighbouring sizes also shrinks.
- This is a crossover in `lambda`, not a transition: nothing is singular in `lambda`.

## Run

    uv run python experiments/born_budget/run.py --n 4 --circuits 256 --records 1024
    uv run python experiments/born_budget/run.py --n 6 --circuits 128 --records 1024
    uv run python experiments/born_budget/run.py --n 8 --circuits 16 --records 1024
    P="0.10 0.11 0.12 0.13 0.14 0.15 0.16 0.17 0.18 0.19 0.20 0.21 0.22 0.23 0.24"
    uv run python experiments/born_budget/run.py --n 4 --circuits 1024 --p $P
    uv run python experiments/born_budget/run.py --n 6 --circuits 384 --p $P
    uv run python experiments/born_budget/run.py --n 8 --circuits 48 --p $P
    uv run python experiments/born_budget/run.py --n 8 --circuits 16 --records 4096 \
        --out experiments/born_budget/runs_s4096 --p 0.08 0.12 0.14 0.16 0.18 0.20 0.22 0.25
    uv run python experiments/born_budget/run.py --n 10 --circuits 10 --records 128 \
        --p 0.10 0.14 0.17 0.20 0.24 0.30
    uv run python experiments/born_budget/analyse.py \
        --runs-hi experiments/born_budget/runs_s4096 \
        --pc-nu-runs experiments/pc_nu_no_readout/runs

The spectra (`runs/`, `runs_s4096/`) are not committed; they are in the project folder
`born-budget-407/`.
