# A QELM score that peaks at the MIPT: the depth gain of the shot-limited R² (issue #438)

The isotropic QELM score at small shot budget, `R^2(K) ~ K sigma^2 Tr J / D`
(#407, #418), is proportional to `E[2^-Delta(T)]`, the mean learnable fraction of
the input after `T` half-layers. It is **monotone** in `p`: more measurements
always reveal more. This folder asks which QELM task has a score that is
**maximal at `p_c`**, and tests the candidates proposed in the project thread
(far readout `R^2_{A->B}`, `Var[Delta]`, susceptibility, spectral means of `J`)
together with a new one, the **depth gain**

    G(p) = R^2(K; T_2) - R^2(K; T_1)  ∝  E[2^-Delta(T_2)] - E[2^-Delta(T_1)],   T_i = alpha_i N,

what the layers between `T_1 = 2N` and `T_2 = 4N` add to the score. It is the
only candidate with a peak that sharpens with `N` and sits at `p_c`; its
finite-size scaling gives `p_c = 0.1586`, `nu = 1.36` (Clifford, `N` = 16 to 128).

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (Clifford samples of `Delta(T)`), `far_readout.py` (control `R^2_{A->B}`), `analyse.py` (FSS and figures, `--plot-only`), `controls.py` |
| Library | `QELM.evaluation.depth_gain` (tests: `tests/test_depth_gain.py`) |
| Physical model | Periodic brickwork (Clifford gates, or Haar gates for the runs of #348), `Z` measurement of each site with probability `p` after every half-layer, **no final readout**, one reference qubit per site (inputs) |
| System sizes `N` | Clifford 16, 32, 64, 128 (4000, 2000, 1000, 300 circuits per `p`); Haar 6, 8, 10 (3000, 3000, 2000 samples, data of #348) |
| Control parameter | `p` from 0.06 to 0.32, step 0.01 (Clifford); 0.04 to 0.36, step 0.02 (Haar) |
| Depths | `T = N, 2N, 3N, 4N, 6N` on the same circuit (truncated, nested masks `u < p`) |
| ML task | Haar-random inputs, flat linear Pauli targets, `K << 2^N` shots of the record, ridge at the matched `lambda` (#418): `R^2 ∝ E[2^-Delta(T)]` |
| Issues / PRs | #438; builds on #346, #348, #398, #402, #407, #418 |

## Methodology

1. **Score.** For `K << 2^N`, `R^2(K; T) = K/(2^N+1) * Tr J / (4^N-1)` with
   `Tr J = E[W(m)] = 2^N E[2^-Delta] - 1` (#407). In Clifford,
   `Delta = N - log2(1 + W(m))` is the entropy of the references, computed with
   `stim` (`delta_profile`: one run, the tableau is read at each depth).
2. **Depth gain.** `G = E[2^-Delta(4N)] - E[2^-Delta(2N)]` on the same circuits
   (paired, so the standard error over circuits is that of the difference).
   `Delta` never increases with `T`, so `G >= 0` circuit by circuit (tested).
3. **Haar.** The runs of #348 store `E[W]` at `T = N, 2N, 4N`;
   `E[2^-Delta] = (1 + E[W]) / 2^N`. The two depths come from the same
   samples; the error bars are the sum in quadrature (an upper bound).
4. **FSS.** `G(p, N) = F((p - p_c) N^{1/nu})`, no power of `N` in front (the peak
   height does not depend on `N`). Houdayer–Hartmann quality `Q`
   (`finite_size_scaling.fit_collapse`, `quality_map`); ranges are the
   `Q <= 1.3 Q_min` region.
5. **Control `R^2_{A->B}`.** Input on one site `A`, ridge on all parities of the
   records of the sites at distance `>= N/4` (any time; the other measurements
   dephase), `T = 4N`. With a Haar input on `A`,
   `R^2_{A->B}(K) = K/(3(K+2)) * P(A learnable from B)`. The other inputs are
   unknown (`I/2`, "mixed rest") or `|0>` ("pure rest"). Exact GF(2) counting
   with `range_readout.window_groups`.

## Results and discussion

- **Depth gain, Clifford** (`figures/depth_gain_clifford.png`): a single peak
  of height 0.31–0.34 for every `N` that narrows as `N` grows. Peak position
  (parabola through the 5 top points): 0.1659, 0.1639, 0.1618, 0.1610 for
  `N` = 16, 32, 64, 128. Collapse: **`p_c = 0.1586` (0.1570–0.1600),
  `nu = 1.36` (1.32–1.41), `Q_min = 3.7`**; without `N = 16`: 0.1592 ± 0.0004,
  1.36 ± 0.01. Gullans & Huse: 0.1598, 1.3; `Delta` of this circuit (#346):
  0.161, 1.30.
- **Robust to the window.** `(T_1, T_2)` = `(N, 2N)`, `(2N, 3N)`, `(3N, 4N)`,
  `(4N, 6N)`, `(2N, 6N)`: `p_c` = 0.1594, 0.1584, 0.1589, 0.1597, 0.1590 and
  `nu` = 1.38, 1.33, 1.37, 1.39, 1.37 (`Q_min` 2.2–5.1). Early windows peak
  above `p_c` at small `N`, late windows below, and both drift to `p_c`.
- **Depth gain, Haar** (`figures/depth_gain_haar.png`): peak at `p = 0.16` for
  `N` = 6, 8, 10, height 0.27–0.28, narrowing with `N`. Collapse
  `p_c = 0.153` (0.141–0.164), `nu = 2.0` (1.8–2.2), `Q_min = 2.3`: compatible
  with `Delta` of the same circuit (0.1685, #378) only at the edge; three small
  sizes.
- **Physical reason.** `E[2^-Delta(T)]` grows with `T` only while the input
  is being learned, so `G` measures how much learning happens at times of
  order `N`. The learning (purification) time is `O(log N)` in the pure phase
  (finished before `2N`: `G -> 0`), `exp(N)` in the mixed phase (nothing learned
  by `4N`: `G -> 0`), and `∝ N` at `p_c` (`z = 1`), so only there do the
  layers between `2N` and `4N` add a finite amount. `G` is critical slowing
  down seen through the score. Since `E[2^-Delta(alpha N)]` is scale invariant
  at `p_c` for every `alpha`, `G` is a difference of two scaling functions,
  zero on both sides: a peak that converges to `p_c` with width `N^{-1/nu}`.
- **Controls** (`figures/controls_clifford.png`):
  - (a) `R^2(K=1) ∝ E[2^-Delta(T)]` is monotone at both depths (the curves
    cross at `p_c`: the known crossing of #346).
  - (b) Susceptibility `dE[2^-Delta(4N)]/dp`: peak at 0.14, 0.14, 0.15, 0.16,
    height 10, 16, 27, 35 for `N` = 16 to 128. It works as a derivative of a
    crossing quantity, but it is not a task score.
  - (c) `Var[Delta(4N)]` over circuits is **largest in the mixed phase**
    (maximum at the smallest `p`, 0.06–0.07, growing as 1.5, 1.8, 2.5, 3.6),
    because `Delta ∝ N` there has extensive fluctuations; the curves of all `N`
    cross at `p_c`. No peak at `p_c`.
  - (d) `R^2_{A->B}`: `P(A learnable from B)` is at most 0.012 at `N = 16`
    (pure rest; 0.001 with mixed rest), and **exactly 0** in 100 × 32 samples
    at `N = 32`, at every `p` including `p_c`. The strings that far records
    read and that touch `A` also cover the gap, so they never isolate `A`. No
    power-law transfer at `p_c` is visible.
  - Spectral means of `J` (Haar, `N = 8`, spectra of #407): the harmonic and
    geometric means of the active eigenvalues depend on the cut-off and the
    spectra are limited by the `S = 1024` records; no robust minimum at `p_c`.
    In Clifford `J` is a projector, so they only count the rank (monotone).
  - Pre-scrambled injection (#398 protocol) with a readout delayed by `N/4`:
    the probability to learn the injected qubit from the late records alone is
    below 0.09 at `N = 12, 16` (scratch run, not in this folder).

## Figures

![depth gain, Clifford](figures/depth_gain_clifford.png)

`depth_gain_clifford.png` (`analyse.py`, #438). (a) `G` against `p`, `N` = 16
to 128 (light to dark blue), standard errors over circuits; grey band: `p_c`
range `Q <= 1.3 Q_min`; inset: zoom near the peak. (b) Collapse at the optimum.
(c) `Q(p_c, nu)` map, contours `Q_min` and `1.3 Q_min`, optimum with the
`1.3 Q_min` ranges, Gullans & Huse point in orange.

![depth gain, Haar](figures/depth_gain_haar.png)

`depth_gain_haar.png` (`analyse.py`, data of #348). Same panels, `N` = 6, 8, 10;
orange: `Delta` collapse of the same circuit (#378).

![controls](figures/controls_clifford.png)

`controls_clifford.png` (`controls.py`). The candidates that do not peak at
`p_c`, Clifford, `T = 4N` unless stated. (a) `E[2^-Delta(T)]` at `T = 2N`
(open, dashed) and `4N` (filled). (b) Its derivative in `p`. (c) Variance of
`Delta(4N)` over circuits. (d) `P(A learnable from B)`, `B` at distance
`>= N/4`, mixed (open) and pure (filled) rest, `N` = 16, 32.

## Run

    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/run.py --n 16 --circuits 4000   # 3 min
    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/run.py --n 32 --circuits 2000   # 4 min
    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/run.py --n 64 --circuits 1000   # 9 min
    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/run.py --n 128 --circuits 300   # 17 min
    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/far_readout.py --n 16 --circuits 300
    OMP_NUM_THREADS=1 uv run python experiments/depth_gain/far_readout.py --n 32 --circuits 100
    uv run python experiments/depth_gain/analyse.py
    uv run python experiments/depth_gain/controls.py

(4 cores.)
