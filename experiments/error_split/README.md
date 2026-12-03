# Error split E_total = E_circuit + E_stat against p, Haar and Clifford (issue #411)

For each measurement rate `p`, the distribution over circuits and target
functions of

    E_total = 1 - R²(K, λ) = E_circuit + E_stat,
    E_circuit = 1 - R²(∞),        E_stat = R²(∞) - R²(K, λ),

where `K` is the number of shots (records) per input and `λ = 1 / (K σ²)` the
ridge of the Bayesian decoder. The French legends of the figures are in
[`legendes.md`](legendes.md).

**Notation of the general budget** `1 = e_enc + e_circ + e_read(k) + R²(k)`,
`e_est = R²(k) - R̂² ≥ 0`. Here the targets are linear in the Pauli coordinates
`g` of the input, so `e_enc = 0`, and the decoder uses the whole record (through
`J`), so `e_read(∞) = 0`. Then `E_circuit = e_circ` and `E_stat` is the
estimation term `e_est` at `k = ∞`, in its population form for `K` shots per
input and ridge `λ` (Gaussian model), not the empirical gap of a fitted `R̂²`.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py`, `plot.py`, `plot_est.py`, `plot_peak.py` |
| Library | `QELM.evaluation.error_split` (circuit and Born records of `born_spectrum`, #407) |
| Circuit | periodic brickwork, `T = 4N`, a `Z` measurement of each site with probability `p` after every half-layer, **no final readout**; gates and measured sites fixed per circuit. Haar and Clifford use the same masks and the same targets |
| Targets | `y = t · g` with `rho = 2^-N (I + Σ_a g_a P_a)`. `isotropic`: `t` uniform on the sphere of the `4^N - 1` strings (flat prior). `local`: uniform on the strings of weight ≤ 2 |
| Prior, `λ` | `g ~ N(0, σ² I)`, flat `σ² = 1`, so `λ = 1/K`; `λ` grid `1e-5 … 10` stored |
| Sizes | `N = 4`: 11 values of `p`, 100 circuits × 40 targets; `N = 6`: 6 values of `p`, 12 circuits × 40 targets |
| Records | `S = 16384` Born records per circuit for `J`; the first `S/2` give the convergence check |
| Cost | `N = 4`: about 25 min on 3 cores; `N = 6`: about 2 h on 4 cores |

## Method

- **Fisher frame.** With `c_a(m) = Tr[e_m P_a]` (`e_m` the normalised effect of
  record `m`), `J = E_{m ~ Born}[c(m) c(m)^T]` (#407). It is accumulated as a
  `D x D` matrix, `D = 4^N - 1`, on `S` Born records of the maximally mixed
  input, then diagonalised: eigenvalues `s_i > 0`, eigenvectors `v_i`.
- **Split.** For a target direction `t` (unit vector), `z_i = t · v_i`,

      R²(K, λ) = Σ_i z_i² s_i / (s_i + λ),
      E_circuit = 1 - Σ_i z_i²,     E_stat = Σ_i z_i² λ / (s_i + λ).

  `R²(K, λ)` is the fraction of the prior variance of `y` removed by the
  posterior mean in the Gaussian model (posterior precision `I/σ² + K J`).
- **What is exact in the estimator.** `span J_S ⊂ span J` and the two are
  equal once the records cover the span: the rank of `J_S` equals that of
  `J_{S/2}` for every circuit, so `E_circuit` is exact. The small eigenvalues
  of `J_S` are biased, which only affects `E_stat`: the mean `E_stat` moves by
  at most `2e-4` (`N = 4`) and `3e-3` (`N = 6`) between `S/2` and `S` records. Against the
  enumeration of every record (`N = 4`, 5 measurements), the rank is exact and
  the eigenvalues agree within the sampling error (`tests/test_error_split.py`).
- **Limits of the rank.** At `N = 6`, 2 of the 144 Haar circuits have a rank
  that still grows between `S/2` and `S` (1965 → 1973, 2019 → 2021, against
  2047 = `2^11 - 1` expected): `E_circuit` is overestimated by at most 0.02 for
  them. At `N = 4`, 18 of the 1100 Haar circuits have a rank that is not of the
  form `2^C - 1` (mostly 124–126 instead of 127), equal at `S/2` and `S`: either
  exact, or directions with eigenvalues below the cut-off `1e-9 Tr J`. Either
  way they shift `E_circuit` by at most 0.01 (0.06 and 0.13 for two circuits at `p = 0.12`) and leave
  `E_total` unchanged for `K ≤ 10^4`, since such directions are cut by any
  `λ ≥ 1e-4`.
- **What is random.** Gates, mask, target. Records enter only through `J`
  (an average over records), so there is no per-record distribution of the
  split.

## Results, N = 4

![histograms K = 100](figures/split_hist_N4_K100_isotropic.png)
![mean](figures/split_mean_N4_isotropic.png)
![E_stat for several K](figures/stat_hist_N4_isotropic.png)

Mean over circuits × isotropic targets (`λ = 1/K`):

| `p` | Haar rank | Haar `E_circuit` | Haar `E_stat` K=10 / 100 / 1000 | Clifford rank | Clifford `E_circuit` | Clifford `E_stat` K=100 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.04 | 9.1 | 0.965 | 0.014 / 0.004 / 0.001 | 3.2 | 0.988 | < 1e-3 |
| 0.12 | 80.1 | 0.687 | 0.208 / 0.105 / 0.042 | 8.7 | 0.966 | < 1e-3 |
| 0.16 | 83.2 | 0.674 | 0.204 / 0.094 / 0.034 | 10.6 | 0.958 | < 1e-3 |
| 0.20 | 82.2 | 0.677 | 0.188 / 0.079 / 0.026 | 12.9 | 0.950 | < 1e-3 |
| 0.30 | 70.5 | 0.724 | 0.140 / 0.054 / 0.019 | 14.5 | 0.943 | 0.001 |
| 0.40 | 55.1 | 0.784 | 0.098 / 0.035 / 0.011 | 15.0 | 0.941 | 0.001 |
| 0.50 | 44.6 | 0.825 | 0.072 / 0.025 / 0.007 | 14.9 | 0.942 | 0.001 |

- **Clifford: `J` is a projector.** Every eigenvalue of `J` is 1 (exactly, by
  enumeration; within sampling noise from `J_S`), since every record gives
  `c_a = ±1` on each visible string of the stabilizer group and 0 elsewhere. So
  `E_stat = R²(∞) λ / (1 + λ) = R²(∞) / (K + 1)`: the shot term is negligible
  and the whole error is `E_circuit ≥ 1 - (2^N - 1)/(4^N - 1) = 0.941`. The rank
  grows monotonically with `p` up to 15 = `2^N - 1` and stays there.
- **Haar: the rank exceeds `2^N`.** Ranks up to 127 = `2^7 - 1` (the min cut
  `C` can reach `2N - 1` here), so `R²(∞)` goes up to 0.5 for single circuits,
  far above the Clifford cap 0.059. `E_circuit` is **not monotonic**: 0.99 at
  `p = 0.02` (few records), minimum 0.67 at `p ≈ 0.16`, back to 0.83 at
  `p = 0.5`. The histograms are multimodal (rank levels, as in #362).
- **Haar: `E_stat` peaks near `p ≈ 0.12–0.16`** and decreases at larger `p`
  (0.105 → 0.025 at `K = 100`). The spectrum of `J` is spread below its top
  value 1: the fraction of eigenvalues below 0.01 is 20 % at `p = 0.12` (median
  smallest eigenvalue `2e-3`) and 6 % at `p = 0.5` (median smallest `5e-2`).
  `E_stat` therefore decays much more slowly than `1/K` (0.105 → 0.042 from
  `K = 100` to 1000 at `p = 0.12`), unlike Clifford where it is exactly
  `R²(∞)/(K + 1)`.
- **Local targets** (weight ≤ 2) give the same picture with broader
  `E_circuit` histograms (`split_hist_N4_K100_local.png`).

## Results, N = 6

![histograms K = 100, N = 6](figures/split_hist_N6_K100_isotropic.png)
![mean, N = 6](figures/split_mean_N6_isotropic.png)

12 circuits × 40 isotropic targets per `p` (so the histograms show the
individual circuits, one bar per rank level):

| `p` | Haar rank | Haar `E_circuit` | Haar `E_stat` K=10 / 100 / 1000 | Clifford rank | Clifford `E_circuit` | Clifford `E_stat` K=100 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.04 | 56 | 0.986 | 0.010 / 0.005 / 0.001 | 4.8 | 0.999 | < 1e-3 |
| 0.12 | 1145 | 0.720 | 0.234 / 0.140 / 0.056 | 40.3 | 0.990 | < 1e-3 |
| 0.20 | 978 | 0.762 | 0.178 / 0.091 / 0.034 | 57.7 | 0.986 | < 1e-3 |
| 0.30 | 703 | 0.828 | 0.116 / 0.057 / 0.022 | 63 | 0.985 | < 1e-3 |
| 0.40 | 506 | 0.876 | 0.080 / 0.038 / 0.014 | 63 | 0.985 | < 1e-3 |
| 0.50 | 330 | 0.919 | 0.043 / 0.018 / 0.007 | 63 | 0.985 | < 1e-3 |

- **Clifford.** Same as `N = 4`: `E_circuit` sits on its cap
  `1 - 63/4095 = 0.985` from `p = 0.3` on, `E_stat` is negligible.
- **Haar.** Ranks up to `2047 = 2^11 - 1` (`C = 2N - 1`). `E_circuit` has its
  minimum (0.72) at `p = 0.12` (neighbours on the grid: 0.04 and 0.20) and rises to 0.92 at `p = 0.5`, higher than at `N = 4` (0.83):
  the circuit term grows with `N` at large `p`. `E_stat` is also largest at
  `p = 0.12` and larger than at `N = 4` (0.140 against 0.105 at `K = 100`).
- The grid is coarse (6 values of `p`, 12 circuits), so the position of the
  minimum is known only to within `±0.08`.


## E_stat against p: is there a signature of the transition?

`plot_est.py`, Haar, mean over circuits × isotropic targets:

![E_stat vs p](figures/estat_vs_p.png)

- **(a) `E_stat` has a maximum, not a crossing.** The maximum sits at
  `p ≈ 0.12` for both sizes and every `K` (0.105 at `N = 4`, 0.140 at `N = 6`,
  `K = 100`). The `N = 4` and `N = 6` curves do cross, but at a `p` that moves
  with `K` (about 0.16 at `K = 10`, 0.43 at `K = 100`, near 0.5 at `K = 1000`), so
  this is not a size-independent point.
- **(b) `E_stat / R²(∞)`**, the share of the learnable part lost to the shots,
  also peaks at `p ≈ 0.12`, and is larger at `N = 6` for every `p` and `K`: no
  crossing.
- **(c) A crossing comes back** in the rescaled learned part
  `λ (2^N + 1) R²(K, λ) = λ (2^N + 1) (R²(∞) - E_stat)` at large `λ`: at
  `λ = 10` the two sizes meet near `p ≈ 0.12` (0.576 and 0.578), with `N = 6`
  below for smaller `p` and above for larger `p`. For large `λ` this variable
  tends to `E[W]/(2^N - 1)`, the Rényi-2 (`Δ`) quantity of #407, whose
  crossing on larger sizes is at `p_c ≈ 0.17`.
- **Limits.** Two sizes, and `N = 6` has 12 circuits on 6 values of `p`
  (0.04, 0.12, 0.20, …): the position of the maximum and of the crossing is
  known only to `±0.08`. A finer grid at `N = 6` and `N = 8` is needed to say
  more.

## Fine grid: does the peak of E_stat follow the transition?

`plot_peak.py` on `p = 0.06 … 0.26` (step 0.02), Haar, `N = 4` (100 circuits)
and `N = 6` (16 circuits). For isotropic targets the target average is taken
exactly from the spectrum (`E[E_stat] = (1/D) Σ_i λ/(s_i + λ)`,
`E[R²(∞)] = rank/D`). Bars: bootstrap over circuits.

![peak of E_stat](figures/estat_peak.png)

| | `N = 4` | `N = 6` |
| --- | --- | --- |
| maximum of `E_stat / R²(∞)`, `K = 100` | `p = 0.105 ± 0.009`, height 0.35 | `p = 0.081 ± 0.007`, height 0.67 |
| maximum of `E_stat`, `K = 100` | `p = 0.125 ± 0.015` | `p = 0.094 ± 0.025` |
| position of the maximum of the ratio, `K = 1 … 10^4` | 0.105 – 0.114 | 0.081 – 0.085 |

- The growth of `E_stat` when `K` decreases is automatic: `E_stat` increases
  with `λ = 1/K` at every `p` (also in Clifford, where it is `R²(∞)/(K + 1)`).
- The position of the maximum does not depend on `K`, and its height grows
  with `N` (0.35 → 0.67 at `K = 100`): a susceptibility-like peak of the
  conditioning of `J`.
- **But the peak moves away from the transition as `N` grows**: 0.105 → 0.081,
  while `p_c ≈ 0.17` (Rényi-2 `Δ`, #407 / #378). `p* N` is roughly constant
  (0.42, 0.49), which points to the onset of the records (enough measured bits
  to open many badly conditioned directions) rather than to the MIPT. With two
  sizes this scaling is not established.
- So the peak of `E_stat` is **not** a signature of the transition at these
  sizes. The rank still grows between `S/2` and `S` for 22 of the 176 `N = 6`
  circuits; it moves the ratio by less than 0.01.

## What holds and what does not in the proposed reading

- **Exact.** `E_total = E_circuit + E_stat` is an identity, both terms lie in
  `[0, 1]`, `E_circuit` depends only on `span J` (the effects) and `E_stat` only on
  the spectrum of `J` and on `λ`. The Wiener formula `Σ z_i² s_i/(s_i+λ)` is exact
  **within the Gaussian model** (Gaussian prior, Fisher approximation of the
  likelihood near the maximally mixed state).
- **`λ ≈ 1/K` needs `σ² = 1`.** With a flat prior `σ² = 1`, `g` is not a
  density matrix (positivity bounds `|g|`), so this is a formal choice. For
  2-design inputs `σ² = 1/(2^N + 1)` (#407) and `λ = (2^N + 1)/K`: `K = 100`
  with `σ² = 1` corresponds to `K ≈ 1700` at `N = 4`.
- **"`E_circuit → 1` in the scrambling phase, `→ 0` in the purifying phase" does
  not hold.** `E_circuit` is a rank (Rényi-0) quantity. At small `p` it is close to
  1 because there are few records, not because of an extensive purification
  deficit. At large `p` it does not go to 0: in Clifford it is capped below by
  `1 - (2^N - 1)/(4^N - 1)` at every `p`; in Haar it rises again beyond
  `p ≈ 0.16`, because first-layer measurements cut the min cut (#362). `Δ`
  (Rényi-2) sets `Tr J = E[W]`, i.e. the large-`λ` limit of `E_stat` (#407), not
  `E_circuit`.
- **"The rate at which the ceiling is reached is set by the spectrum of `J`"**
  holds, and the data show where it matters: Haar only. In Clifford the spectrum
  is flat (all ones), so the speed in `K` carries no information about `p`.

## Tests (`tests/test_error_split.py`)

- `pauli_coefficients` against explicit traces (`N = 3`);
- `J_S` against the enumeration of every record (Haar and Clifford, `N = 4`):
  same rank, eigenvalues within 0.1, Clifford eigenvalues exactly 1;
- identity, bounds, `λ → 0+` (`E_stat → 0`), `λ → ∞` (`E_stat → R²(∞)`),
  monotonicity in `λ`, empty spectrum, target ensembles;
- smoke test of `run.py` and `plot.py`.

## Run

    uv run python experiments/error_split/run.py --n 4 --circuits 100 --workers 3
    uv run python experiments/error_split/plot.py --data outputs/error_split --n 4
    uv run python experiments/error_split/run.py --n 6 --circuits 12 --gates haar \
        --p 0.04 0.12 0.20 0.30 0.40 0.50 --out outputs/error_split/N6_haar
    uv run python experiments/error_split/run.py --n 6 --circuits 12 --gates clifford \
        --p 0.04 0.12 0.20 0.30 0.40 0.50 --out outputs/error_split/N6_clifford
    uv run python experiments/error_split/plot.py --n 6 \
        --data outputs/error_split/N6_haar outputs/error_split/N6_clifford

`figures/` holds the PNG and the JSON summaries (per-`p` histograms on 40 bins,
means, quantiles, ranks, the `S/2` check). The `.npz` samples are not committed.
