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
- **Data**: `N = 4, 6, 8` with 256, 128, 16 circuits per `p` (12 values of `p`),
  about 2 h on 4 cores. The FSS of the `K << 2^N` limit uses the larger runs of
  `experiments/pc_nu_no_readout` (`N = 4` to 12, `T = 4N`).

## Results

![crossover](figures/deff_crossover.png)

**Figure 1.** (a) `eta = d_eff / (2^N - 1)` at `lambda = 0.03`: rank-dominated, the
larger size is above at every `p` (`N = 6` is S-limited, i.e. a lower bound, and still
above `N = 4`). (b) `lambda eta` at `lambda = 5`: the sizes cross, and the curves sit
just under their `lambda -> infinity` limit `E[W] / (2^N - 1)` (dotted). (c) Crossing of
neighbouring sizes against `lambda`; shaded: S-limited range.

- `N = 4 / 6`: no crossing for `lambda <= 0.3`; from `lambda ≈ 0.5` a crossing appears
  near `p ≈ 0.06` and climbs with `lambda` (0.10 at 1.5, 0.13 at 10) to 0.17 at
  `lambda >= 30`, the value of the `E[2^-Delta]` crossing on the larger runs (0.174).
- `N = 6 / 8`: resolved only for `lambda >= 2`; the crossing is 0.18 to 0.17 there,
  flat for `lambda >= 5`, equal to the crossing of `E[W]` on the same circuits.
- The `lambda` at which a crossing appears grows with `N` (about 0.5 for 4/6, at least
  2 for 6/8). Below it the min-cut rank wins; above it the curves follow `E[W]`.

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
  crossover `lambda` grows with `N`. And `nu = 1.6` is the small-size value of
  `Delta`, not a confirmation of the literature `nu ≈ 1.3`.
- **Limits**: exact spectra only up to `N = 8` (16 circuits, S-limited below
  `lambda ≈ 2`); the claim `lambda d_eff ≈ E[W]` for `lambda >> mu_max` is exact, and
  `mu_max` of `J_S` is 1.0 to 1.6 here.

## Run

    uv run python experiments/born_budget/run.py --n 4 --circuits 256 --records 1024
    uv run python experiments/born_budget/run.py --n 6 --circuits 128 --records 1024
    uv run python experiments/born_budget/run.py --n 8 --circuits 16 --records 1024
    uv run python experiments/born_budget/analyse.py \
        --pc-nu-runs experiments/pc_nu_no_readout/runs

The spectra (`runs/`, about 80 MB) are not committed; they are in the project folder
`born-budget-407/runs`.
