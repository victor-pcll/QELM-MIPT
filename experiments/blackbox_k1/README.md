# Black-box one-shot training of the QELM readout against the exact `R^2(K=1)` (issue #442)

The one-shot score `R^2(K=1)`, proportional to `E[2^-Delta]` (#407, #418), and the
depth gain `G(p) = R^2(K; 4N) - R^2(K; 2N)` (#438) were computed from the exact
effects `E_m` of the circuit. This folder asks whether a decoder **trained as an
experiment would train it** reaches these values: `S` input states, one shot (one
record) each, readout fitted from the pairs `(rho_i, m_i)` only, never `E_m`, `W(m)`
or `J`. It also measures how many states `S` that takes. Answer: yes where the
training set covers the records, with `S* ≈ 30-100 x 4^N x 2^{H_2(m)}` states for the
trained readout (`H_2` the Rényi-2 entropy of the record), and `≈ 20 x 2^{H_2}` for a
pair estimate of the same score. Both are exponential in the number of measurements
`~ p N T`, so the black-box check is only possible at `N = 4` (and `N = 6` at small
`p T`), and an under-trained readout gives a **spurious** depth-gain peak at small
`p`. Readouts on parities of at most `k` record bits generalise across records but
saturate far below `R^2(K=1)` and show no peak at `p_c`.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (training and scores), `analyse.py` (figures, `summary.json`) |
| Library | `QELM.evaluation.blackbox_k1` (tests: `tests/test_blackbox_k1.py`) |
| Physical model | periodic brickwork of #348/#407 (Haar gates; Clifford gates for the control), `Z` measurement of each site with probability `p` after every half-layer, no final readout, records read at `T = 2N` and `4N` on the same circuit |
| System sizes `N` | Haar 4 (`S` up to `2^20`), Haar 6 (`S` up to `2^19`, 4 values of `p`); Clifford 4 (`S` up to `2^18`) |
| Control parameter | `p` = 0.04 to 0.40, step 0.04 (`N = 4`); 0.08, 0.16, 0.24, 0.32 (`N = 6`) |
| Circuits | `N = 4` Haar: 12 per `p` for `p <= 0.20`, 5-6 above (88 in all); Clifford: 4; `N = 6`: 4 |
| Inputs | Haar-random pure states; Clifford control: random stabilizer states (2-design) |
| ML task | all `4^N - 1` Pauli targets at once (flat prior), one shot per state, leave-one-out pooled `R^2` |
| Issues / PRs | #442; builds on #407, #418, #438 |

## Methodology

1. **Experiment.** For one circuit, `2^s_max` input states are evolved as state
   vectors; each gives one record drawn with the Born rule. Nothing else is kept.
2. **One-hot readout, state-prior online training.** Romancino et al., "How to train
   quantum models with a single shot per state" (arXiv:2611.35093), estimate the
   effect of outcome `m` from one shot per state as
   `mu_m = sum_{i: m_i = m} F^-1(rho_i)`, with the Haar inverse frame
   `F^-1(A) = [d(d+1) A - d Tr(A) I] / S`, `d = 2^N`. The one-shot predictor of a
   traceless target is the posterior mean `Tr(O e_m) / (d + 1)`; with
   `Tr E_m ≈ d n_m / S` the estimate is exactly the mean of the training labels over
   the states that gave `m`, i.e. the least-squares readout of the one-hot vector of
   the record (the `K = 1` feature vector). We add the ridge shrinkage
   `A(m) = sum_{i: m_i = m} X_i / (n_m + lambda)`, `X = rho - I/d` (`lambda = 0` is
   state-prior OT), `lambda` in `{0} ∪ d^2 x [0.01, 100]`, best leave-one-out value
   per circuit.
3. **Bounded-parity readout.** Ridge on the parities `(-1)^{sum_{j in s} m_j}` of all
   sets of at most `k = 1, 2` record bits (one ridge for all Pauli targets).
4. **Score.** Leave-one-out pooled `R^2 = 1 - E||A_{-i}(m_i) - X_i||^2 / (1 - 1/d)`,
   the mean `R^2` of the flat Pauli targets (the `R^2` of one target is `O(4^-N)` and
   not measurable alone). Closed forms from the sufficient statistics
   `G_m = sum |psi_i><psi_i|` (one-hot) and the hat matrix (parities); both checked
   against brute-force refits in the tests.
5. **Pair estimate.** `sum_{i != j, m_i = m_j} <X_i, X_j> / (n_m - 1)`, summed over
   records and divided by `S`, is an unbiased estimate of the `S -> infinity` one-hot
   score, minus the records seen once. Black-box too (it uses only the inputs and the
   records). The share of states whose record was seen once (Good-Turing missing
   mass) is stored as the coverage diagnostic.
6. **Exact reference (analysis only).** For 2-design inputs `E[rho | m] = (I + e_m) /
   (d + 1)`, so the Bayes value of the one-hot readout is
   `R^2_exact(K=1) = E_m[W(m)] / ((d + 1)^2 (d - 1))`, the `K = 1` value of
   `K Tr J / ((2^N + 1)(4^N - 1))`; computed from the Kraus operator of the same
   circuit along 1000 (`N = 4`) or 200 (`N = 6`) Born records. Scores are shown in
   `E[2^-Delta] = (1 + E[W]) / d` units, the units of #438 (`1/d` = nothing learned).

## Results and discussion

- **Convergence** (`figures/convergence_haar_haar_N4.png`). At `T = 2N` the trained
  one-hot readout climbs to the exact value as `S` grows (`p = 0.08`: 0.24 against
  0.25 at `S = 2^20`); at `T = 4N` and `p >= 0.16` it is still far below at `2^20`. The
  pair estimate converges as soon as the records are covered (`p <= 0.16` at both
  depths, `p <= 0.24` at `T = 2N`), within the error bars of the exact value.
- **Scaling of the training set** (`figures/scaling_haar_haar_N4.png`). The relative
  deficit `1 - R^2_one-hot / R^2_exact` of all `p` and both depths falls on one curve
  of `S / (d^2 2^{H_2(m)})`: it is 50 % at `x ≈ 3` and 10 % at `x ≈ 30-100`. So the
  readout needs `n_m ≳ d^2 2^Delta` states per record: the signal of a record,
  `||E[X | m]||^2 = W(m) / (d (d + 1)^2) ≈ 2^-Delta / d^2`, must beat the noise of
  `n_m` one-shot labels, `(1 - 1/d) / n_m`. This is the detector tomography of each
  effect from single shots, `d^2` parameters per record.
- **N = 6** (`figures/*_haar_haar_N6.png`, `figures/scaling_haar_all.png`). At
  `S = 2^19` the trained readouts learn nothing (one-hot 0.016-0.043 and parities
  `k = 1` at most 0.03, against exact 0.26-1.0; `1/d = 0.016`), as the scaling
  predicts: `S / (d^2 2^{H_2}) <= 1.6` at every point, and the `N = 6` deficits sit on
  the `N = 4` curve. The pair estimate is right where the records are covered: `T = 2N`
  for `p <= 0.16` (0.256 / 0.422 against exact 0.260 / 0.425) and `T = 4N` at
  `p = 0.08`; elsewhere 66-100 % of the records are seen once and it falls.
- **What it means for larger sizes.** Measured `H_2` at `p = 0.16`, `T = 4N`: 9.7
  bits (`N = 4`), 20.3 bits (`N = 6`). With `S* ≈ 50 d^2 2^{H_2}`: `N = 4`: `≈ 10^7`;
  `N = 6`: `≈ 2 x 10^11`; `N = 8` and Clifford `N = 16` (`≈ 160` measurements at
  `T = 4N`): out of reach. The pair estimate drops the `d^2` but keeps `2^{H_2}`
  (`≈ 3 x 10^7` at `N = 6`, `T = 4N`, `p = 0.16`). Even a decoder
  that knew the right low-dimensional features would need `S ≳ d^2 = 4^N` one-shot
  states, since each shot carries `O(1/d^2)` of the pooled score: about `4 x 10^9`
  at `N = 16`.
- **Depth gain** (`figures/depth_gain_haar_haar_N4.png`, `S = 2^20`). Exact `G` is a
  broad bump at `N = 4` (0.19-0.22 for `0.08 <= p <= 0.28`, 0.09-0.11 for `p >= 0.32`). The
  pair estimate follows it up to `p ≈ 0.28`. The trained one-hot readout gives
  `G > 0` only for `p <= 0.12` and large negative values above: its score at `T = 4N`
  collapses because the records of `T = 4N` are not covered. Its "peak" at
  `p ≈ 0.08` is an artefact of the training budget, not the transition: a
  finite-`S` black-box `G` is biased towards small `p`.
- **Bounded parities.** `k = 1` saturates at 0.16-0.27 and `k = 2` at 0.21-0.55
  (exact 0.23-0.99), with a small positive `G` only for `p <= 0.12` and no peak near
  `p_c`. They learn from fewer states (no record has to repeat) but miss most of the
  learnable weight, which sits in high-order parities of the record.
- **Clifford gates, stabilizer inputs** (`figures/*_clifford_stabilizer_N4.png`). With
  a Clifford 2-design as inputs, the pair estimate equals the exact value at `T = 2N`
  for every `p` (circuit by circuit, 4 circuits per `p`), as the 2-design identity
  requires; the trained readouts show the same coverage limit as in Haar.

## Figures

![convergence](figures/convergence_haar_haar_N4.png)

`convergence_haar_haar_N4.png` (`analyse.py`, #442). Score of the one-shot readouts
against the number `S` of training states, Haar `N = 4`, left `T = 2N`, right `T = 4N`,
four values of `p` (colors). Dots with error bars: trained one-hot readout (state-prior
OT with ridge shrinkage, leave-one-out, mean ± s.e. over circuits); dotted: pair
estimate; dashed and dash-dotted: parities `k = 1, 2`; bands: exact value of the same
circuits ± s.e.; grey line `1/d` (nothing learned).

![scaling](figures/scaling_haar_haar_N4.png)

`scaling_haar_haar_N4.png`. Relative deficit of the trained one-hot readout against
`S / (d^2 2^{H_2(m)})`, every `p` (dark to light) and both depths (circles `2N`,
squares `4N`), circuit-averaged. The curves collapse: the training set needed is
`d^2 2^{H_2}` times a constant (10 % deficit at 30-100).

![scaling, all N](figures/scaling_haar_all.png)

`scaling_haar_all.png`. The same deficit for `N = 4` (blue) and `N = 6` (red, 4
circuits per `p`, `S <= 2^19`): the `N = 6` points start to drop at the same
`S / (d^2 2^{H_2})` as `N = 4`, so the `d^2` factor holds across sizes.

![depth gain](figures/depth_gain_haar_haar_N4.png)

`depth_gain_haar_haar_N4.png`. Left: scores at `T = 2N` (dashed) and `4N` (solid)
against `p`, `S = 2^20`. Right: `G = score(4N) - score(2N)`, mean ± s.e. over circuits.
Black: exact; blue: trained one-hot readout; orange: pair estimate; green, red:
parities `k = 1, 2`.

## Run

    OMP_NUM_THREADS=1 uv run python experiments/blackbox_k1/run.py --n 4 --circuits 12 \
        --s-max 20 --parity 1 2 --workers 3                         # about 3 h on 4 cores
    OMP_NUM_THREADS=1 uv run python experiments/blackbox_k1/run.py --n 4 --gate clifford \
        --inputs stabilizer --circuits 4 --s-max 18 --parity 1 2   # about 20 min
    OMP_NUM_THREADS=1 uv run python experiments/blackbox_k1/run.py --n 6 \
        --p 0.08 0.16 0.24 0.32 --circuits 4 --s-min 10 --s-max 19 --parity 1 --records 200
    uv run python experiments/blackbox_k1/analyse.py

`run.py` resumes: circuits already in the output file are skipped. At `p >= 0.24` the
`N = 4` runs used `--circuits 6`.

## Report figure (#471)

    uv run python experiments/blackbox_k1/report_figure.py --runs <runs> \
        --trace-summary <trace-cost summary.json> --out figures/report

`fig_bound_cost.pdf`, one column of the report. (a) Samples per circuit against `N`
(Haar `p = 0.16`, `T = 4N`): records needed to evaluate the bound to 10 % from the
effects `E_m` (trace-cost runs of #465, `p = 0.15`; Clifford: exact from one record)
against the training states a one-hot readout needs to reach 90 % of the bound
(open markers: largest `S` run and the fraction reached, measured; stars: `S_90`
derived from the master curve of (b) and the measured `H_2`). (b) Fraction of the
bound reached by the trained readout against `S / (d^2 2^{H_2(m)})`, every `p` and
both depths (filled `T = 4N`, open `T = 2N`), with the logistic fit
`x^a / (x^a + x_0^a)` of the `N = 4` points (`x_0 = 3.8`, `a = 0.71`, `x_90 = 83`).
`fig_bound_cost.json` holds every number of the figure.
