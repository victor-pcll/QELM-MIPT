# Reference qubit read by a Bayesian decoder that knows the circuit (issue #432)

PRs #428 and #429 showed that a linear readout that does not know the circuit
sees no MIPT on structured tasks. This experiment keeps **generic Haar circuits
without symmetry** and changes two things: the target is a **reference qubit**
entangled with the system (the purification probe of Gullans & Huse 2020,
Dehghani et al. 2023), and the decoder is the **exact Bayesian decoder that
knows the gates `U`**. It computes the likelihood `P(m | Q, U)` of the record
for both values of the hidden bit, as in the optimal decoders of Agrawal et al.
2022 and Barratt et al. 2022. The question is whether this decoder, given a
finite number `K` of records, shows a learnability transition at the Haar
`p_c ≈ 0.17`.

**Short answer: yes, but the finite sizes make the estimate rough.** All the
observables cross: the entropy of `R`, its purity, and the Bayes accuracy for
`K = 1` to 32 records. The crossing of neighbouring sizes moves up to
`p* = 0.164 ± 0.020` (`S_R`) and `0.167 ± 0.022` (accuracy, `K = 4`) for
`N = 12/14`, which agrees with `p_c = 0.168 ± 0.005` (Zabalo et al. 2020). The
collapse of all sizes gives a lower `p_c`, set by the small sizes: `0.136 ±
0.008` (`S_R`, `N = 4` to 14), then `0.146 ± 0.014` with `N >= 8`. `ν` is
poorly fixed, between 1.6 and 2.5 (literature: 1.24). Without the scrambling
phase (`t0 = 0`, the protocol of Dehghani et al.) the crossings are not stable.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `experiments/reference_bayes/run.py` (sweep), `analyse.py` (crossings, collapse, figures) |
| Code | `QELM.evaluation.reference_bayes` (decoder and `K`-shot accuracy), `QELM.evaluation.born_spectrum` (circuit, `apply_half_layer`) |
| Physical model | periodic brickwork of Haar two-qubit gates (#407), a `Z` measurement of each site with probability `p` after every half-layer, no final readout; gates **and** measured sites fixed per circuit |
| System sizes `N` | 4, 6, 8, 10, 12 (16 values of `p`, 0.05 to 0.38), 14 (11 values, 0.11 to 0.25) |
| Circuits per `p` | 1000, 600, 400, 200, 64, 24 for `N = 4` to 14; 512 records per circuit |
| Time | `t0 = 2N` scrambling half-layers, then `T = 2N` half-layers (control: `t0 = 0`) |
| Initial state | `|0...0>`; at `t0` the middle site `N / 2` is measured and reset to `|Q>`, with `Q` uniform |
| ML task | guess `Q` from `K` records of the same circuit with the same `Q`; exact Bayes decoder |
| Issues / PRs | #432; context #407, #418, #428, #429, #430 |

## Methodology

1. **Circuit.** For each `(N, p, c)`, `born_spectrum.draw_circuit` draws the gates
   and the measured sites of `t0 + T` half-layers (seed `(432, N, p, c)`).
2. **Hidden bit.** For each record a bit `Q ∈ {0, 1}` is drawn. The system runs
   `t0` half-layers from `|0...0>`. Then the middle site is measured, and it is
   reset to `|Q>`. The circuit runs `T` more half-layers. This is equivalent to a
   reference qubit `R` in a Bell pair with the site, measured in `Z` at the end.
3. **Decoder.** Both branches `|A_0>` and `|A_1>` (site reset to `|0>` or `|1>`)
   are evolved with the same gates and projected on the same outcomes. The
   outcomes are drawn from the branch of the true `Q`. Then
   `P(m | Q, U) ∝ |A_Q|²`, the log-odds of the record are
   `llr = log |A_0|² − log |A_1|²`, and `ρ_R = A A†` is the state of `R`
   conditioned on `m`. Its Bloch vector `r` gives `S_R`, and `z = tanh(llr / 2)`.
   The test compares every record with a full `N + 1`-qubit simulation.
4. **Observables per circuit.** `S_R` (von Neumann, bits), `|r|²`, the Bayes
   accuracy of the `Z` bit for `K = 1` (`(1 + |z|) / 2`, without the noise of `Q`)
   and for `K = 2` to 64 (`sign(Σ_k llr_k)`, 1000 resamples of `K` records among
   the ~256 of each `Q`), and `(1 + |r|) / 2`, the accuracy along the posterior
   axis (the label of Dehghani et al.).
5. **Fits.** Mean and standard error over circuits. Crossings of neighbouring
   sizes are computed on their shared `p`, with errors from a bootstrap over
   circuits. The collapse uses the exact Houdayer-Hartmann quality, and its
   error bars are the projected half-widths of `Q <= 1.3 Q_min`.

How to run it:
[experiments/README.md, "reference_bayes/"](../README.md#reference_bayes--reference-qubit-read-by-a-bayesian-decoder-that-knows-the-circuit-432).
The runs are in the project folder `reference-bayes-432/runs` and `runs_t0zero`.

## Results and discussion

Crossings of neighbouring sizes (`t0 = 2N`, `T = 2N`):

| observable | 4/6 | 6/8 | 8/10 | 10/12 | 12/14 |
|---|---|---|---|---|---|
| `S_R` | 0.137 ± 0.014 | 0.151 ± 0.024 | 0.139 ± 0.020 | 0.115 ± 0.011 | 0.164 ± 0.020 |
| `\|r\|²` | 0.128 ± 0.015 | 0.150 ± 0.017 | 0.138 ± 0.017 | 0.115 ± 0.011 | 0.165 ± 0.019 |
| `(1 + \|r\|)/2` | 0.061 ± 0.020 | 0.147 ± 0.018 | 0.137 ± 0.015 | 0.116 ± 0.011 | 0.165 ± 0.021 |
| accuracy `K = 1` | 0.064 ± 0.021 | 0.125 ± 0.012 | 0.148 ± 0.027 | 0.119 ± 0.023 | 0.166 ± 0.025 |
| accuracy `K = 4` | none | 0.135 ± 0.014 | 0.143 ± 0.020 | 0.120 ± 0.027 | 0.167 ± 0.022 |
| accuracy `K = 16` | none | 0.118 ± 0.010 | 0.141 ± 0.020 | 0.128 ± 0.029 | 0.167 ± 0.022 |

Houdayer-Hartmann collapse:

| observable | `N = 4` to 14: `p_c` | `ν` | `Q_min` | `N = 8` to 14: `p_c` | `ν` | `Q_min` |
|---|---|---|---|---|---|---|
| `S_R` | 0.136 ± 0.008 | 1.78 ± 0.22 | 1.71 | 0.146 ± 0.014 | 1.66 ± 0.40 | 1.25 |
| `\|r\|²` | 0.132 ± 0.010 | 1.76 ± 0.20 | 1.91 | 0.145 ± 0.014 | 1.63 ± 0.38 | 1.30 |
| accuracy `K = 1` | 0.118 ± 0.016 | 1.99 ± 0.52 | 2.09 | 0.156 ± 0.023 | 2.35 ± 1.00 | 0.72 |
| accuracy `K = 4` | 0.114 ± 0.018 | 1.91 ± 0.54 | 2.87 | 0.159 ± 0.024 | 2.55 ± 1.16 | 0.90 |

- **The transition is visible to the decoder that knows `U`.** Every observable
  decreases with `N` at small `p` and increases with `N` at large `p`, and the
  sizes cross. With a finite budget (`K = 1` to 16), the Bayes accuracy crosses
  at the same `p` as the entropy of `R`. The crossing is set by the purification
  of `R`, not by `K`.
- **Toward 0.17.** The largest pair, 12/14, crosses at 0.164 to 0.167 for every
  observable, within errors of `p_c = 0.168 ± 0.005` (Zabalo et al. 2020) and of
  the first crossing of the parity decoder of #430 (`0.174 ± 0.016` for 4/6,
  `0.161 ± 0.007` for 6/8). The smaller pairs cross lower, at 0.12 to 0.15. So the
  collapse `p_c` rises when the small sizes are dropped: from 0.136 to 0.146
  (`S_R`) and from 0.114 to 0.159 (accuracy, `K = 4`).
- **`ν` is not measured well.** The collapses give 1.6 to 2.5, with half-widths of
  0.2 to 1.2. That is above 1.24, and the gap is about the size of the error.
  `Q_min < 1` for the accuracy on `N >= 8` means that the error bars are larger
  than the spread between sizes. The accuracy curves of different `N` differ by
  only 0.01 to 0.03, so this observable is noise-limited at these sample sizes.
- **Finite `K`.** As `K` grows, the accuracy saturates at 1 on both sides of
  `p_c` (for `K = 32` to 64 it is above 0.96 for `p >= 0.13`), and the crossing
  vanishes. `K -> ∞` is the Rényi-0 limit: every circuit with any information
  becomes learnable. A small budget (`K <= 16`) keeps the transition, as in the
  frame of #407/#418.
- **The `Z` bit and the axis.** When `R` is fully purified, it is purified along
  a random axis, so the accuracy on the `Z` bit for `K = 1` saturates near
  `(1 + E|z|)/2 ≈ 0.75`, not 1. The accuracy along the posterior axis,
  `(1 + |r|)/2`, reaches 1, and it crosses at the same `p`.
- **Scrambling is needed.** With `t0 = 0`, the bit is written in a product state.
  The measurements can then read it before it spreads, and the crossings drift
  over the whole range. For `S_R` they are 0.05, 0.12, then 0.15. For the
  accuracy (`K >= 1`) they go back down to 0.08 for 8/10 (`figures/t0_zero/`).
  The scalable probe of Gullans & Huse, which entangles after `2N` half-layers,
  is the one that works.
- **Limits.** `N = 14` has only 24 circuits per `p`, and 11 values of `p`. The
  10/12 crossing (0.115) falls below its neighbours. At `p = 0.13`, `N = 12` is
  lower than the trend by about 2σ, so this crossing is partly noise. Times are
  fixed at `t0 = T = 2N`, and the effect of the aspect ratio `T / N` was not
  studied.

## Figures

![S_R methodology](figures/methodology_entropy.png)

**`methodology_entropy.png`** (`analyse.py`, #432). (a) Mean entropy of `R`
against `p`, for `N = 4` to 14 (light to dark blue), ± one standard error over
circuits. The grey band is `p_c ± δp_c` of the collapse, and the inset zooms on
the crossing. (b) Collapse against `(p − p_c) N^{1/ν}`. (c) Houdayer-Hartmann
quality over `(p_c, ν)`, with the contour `Q = 1.3 Q_min` that defines the error
bars, and the Haar value of Zabalo et al. The variant with `N >= 8` is in
`figures/min_size_8/`.

![K = 4 methodology](figures/methodology_acc_K4.png)

**`methodology_acc_K4.png`**. The same, for the Bayes accuracy on `Q` from
`K = 4` records of the same circuit.

![accuracy](figures/accuracy_vs_p.png)

**`accuracy_vs_p.png`**. Bayes accuracy against `p`, one panel per `K` (`K = 1`
is the exact average `(1 + |z|)/2`), one curve per `N`. The grey band is the
Haar `p_c` of Zabalo et al. The sizes cross for small `K`, and the curves
saturate at 1 for large `K`.

![crossings](figures/crossings.png)

**`crossings.png`**. Crossing `p*` of each pair of neighbouring sizes against
`1 / N̄` of the pair, for every observable (shifted slightly in `x` for
readability), with bootstrap errors over circuits. The grey band is
`p_c = 0.168 ± 0.005`.

`figures/t0_zero/`: the same analysis for `t0 = 0` (no scrambling), `N = 4` to
10.

## References

- M. J. Gullans and D. A. Huse, *Dynamical purification phase transition induced
  by quantum measurements*, PRX 10, 041020 (2020); *Scalable probes of
  measurement-induced criticality*, PRL 125, 070606 (2020).
- H. Dehghani, A. Lavasani, M. Hafezi and M. J. Gullans, *Neural-network decoders
  for measurement induced phase transitions*, Nat. Commun. 14, 2918 (2023).
- U. Agrawal et al., *Entanglement and charge-sharpening transitions in U(1)
  symmetric monitored quantum circuits*, PRX 12, 041002 (2022).
- F. Barratt et al., *Transitions in the learnability of global charges from
  local measurements*, PRL 129, 200602 (2022).
- A. Zabalo et al., *Critical properties of the measurement-induced transition in
  random quantum circuits*, PRB 101, 060301(R) (2020).
