# Parity of a basis input decoded with the circuit: does it see the MIPT? (issue #430)

#429 found that the QELM readout (record spins and their pairwise products)
stays at chance for global labels, although the records hold them: only a
decoder that knows the circuit can compute the right function of the record.
This experiment gives the QELM such a decoder, the **exact Bayes posterior** of
the input, and asks whether the accuracy of a global label, the parity of a
basis-state input, crosses between sizes at the Haar transition
(`p_c ≈ 0.16-0.17`).

**Answer.** With the circuit as in #407 (measurements from the first
half-layer) the parity is learned through the input bits that early
measurements read directly, and it does not cross. Once the input is
**scrambled by unmeasured layers** before the monitored ones (the reference
qubit protocol of Gullans and Huse, with the decoder knowing those layers),
the Bayes accuracy of the parity from `K = 2N` records crosses between sizes at
`p = 0.174 ± 0.016` (`N = 4, 6`) and `0.161 ± 0.007` (`N = 6, 8`), with the
sizes clearly ordered on each side. The information of one record about the
input, `I_1`, and the normalised learnability `Y` of the `Z` strings cross at
the same place.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (one pool of records per circuit, all scores), `analyse.py` (curves, crossings, `summary.json`, figures), `collapse.py` (crossing / collapse / `(p_c, nu)` map) |
| Library | `QELM.evaluation.parity_decoder` (tests: `tests/test_parity_decoder.py`) |
| Physical model | periodic Haar brickwork of `born_spectrum` (#407), gates and measured sites drawn once per circuit; `scrambled2`: `2N` half-layers without measurement, then `T = 4N` half-layers with a `Z` measurement of each site with probability `p`; `plain`: the `T = 4N` monitored half-layers only; no final readout |
| Sizes | `N = 4, 6` (64 circuits per `p`), `8` (24), `10` (5 circuits, 6 values of `p` from 0.10 to 0.30, pool `R = 512`); `plain`: `N = 6` (64) |
| Control parameter | `p` = 0.05, 0.10, 0.13, 0.15, 0.17, 0.19, 0.21, 0.25, 0.30, 0.40 |
| Input | basis state `\|x>`, `x` uniform over the `2^N` bit strings |
| Task | parity `y = (-1)^{\|x\|}` (the eigenvalue of `Z^{⊗N}`), from `K` records of the same input |
| Decoders | Bayes optimal (posterior of `x`), linear decoder of #418 restricted to the `Z` subspace |
| Score | accuracy of `sign(y_hat)`, `R^2 = 1 - mean((y - y_hat)^2)`; per circuit 1000 test inputs per `K`; error bars are standard errors over circuits |
| Issues / PRs | #430; context #407, #418, #428, #429 |

## Methodology

1. **Posterior of one record.** For a record `m` with normalised effect
   `e_m = E_m / Tr E_m`, Bayes' rule with the uniform prior gives
   `q_m(x) = Pr(x | m) = <x|e_m|x>`: the squared column norms of the Kraus
   operator, computed by evolving the whole `2^N x 2^N` operator along the
   record (`born_spectrum._evolve`), so no `4^N` effect is stored. Its
   Walsh-Hadamard transform gives the `Z` coordinates `c_a(m) = Tr[e_m Z_a]`;
   `c_parity(m)` is the posterior mean of the parity after one record.
2. **Pool and resampling.** Per circuit, a pool of `R` records is drawn with the
   Born rule of the maximally mixed input (`R = 2048` for `N = 4, 6`, 1024 for
   `N = 8`, 512 for `N = 10`). Since `Pr(m | x) / Pr(m) = 2^N q_m(x)`, the `K` records of a test
   input `x` are drawn from the pool with weights `q_m(x)`, without
   replacement (Gumbel top-`K`); `K` is kept below `R/8`.
3. **Bayes decoder.** `Pr(x | m_1..m_K) ∝ prod_k q_{m_k}(x)`; `y_hat` is the
   posterior mean of the parity. No decoder of the records does better. At
   `K = 1` its mean `R^2` equals `J_par = E_m[c_parity(m)^2]`, the per-shot
   Fisher information of #429 (checked exactly in the tests).
4. **Linear decoder (#418).** `z_hat = (J_S + 1/K)^-1 phi / K`, `phi` the summed
   `Z` coordinates of the `K` records, `J_S` the `Z` block of the frame
   estimated on the first quarter of the pool (the test records come from the
   rest); `y_hat` is its parity component. Its exact mean `R^2` (second
   moments only, as in #418) is also stored.
5. **Per-circuit observables.** `Y_w = (2^N + 1) J_aa` averaged over the `Z`
   strings of weight `w` (1 for a Haar-random pure record, the per-direction
   version of the #407 observable); `Y_Z` its mean over all `2^N - 1` strings;
   `I_1 = N - E_m[H(q_m)]`, the Shannon information (bits) of one record about
   `x`.
6. **Numbers of records.** `K = 1`, `K = N/2, N, 2N`, and `K = 2^N/16, 2^N/4`.
   `K ∝ N` is the natural scale of the Bayes decoder: a scrambled pure record
   carries `I_1 ≈ (1 - γ)/ln 2 ≈ 0.61` bit about `x` (Porter-Thomas posterior),
   so about `N / 0.61 ≈ 1.6 N` records identify the input. A linear readout of
   one direction instead needs `K ∝ 2^N`.

How to run it: [`experiments/README.md`](../README.md#parity_decoder--parity-of-a-basis-input-with-a-circuit-aware-decoder-430).

## Results and discussion

![main](figures/parity_scrambled2.png)

**Figure 1** (`analyse.py`). Scrambled circuit. (a) `Y` of the parity; (b) `Y`
averaged over all `Z` strings; (c) `I_1`; (d) Bayes accuracy of the parity at
`K = 2N`; (e) at `K = N`; (f) linear decoder (#418) at `K = 2^N/16` (for
`N = 4` this is `K = 1`). Grey band: `p = 0.16-0.18`. Error bars: standard
error over circuits.

- **Bayes accuracy at `K = 2N` crosses** (panel d): `N = 4` above `N = 6` at
  small `p` (`-5.1 sigma` at `p = 0.05`), below at large `p` (`+7 sigma` at
  `p = 0.30`), crossing at `p = 0.174 ± 0.016`; `N = 6, 8` cross at
  `0.161 ± 0.007` (`-6 sigma` at 0.05, `+4.6 sigma` at 0.40). At `p = 0.05` the
  accuracy falls from 0.64 (`N = 4`) to 0.59 and 0.54; at `p = 0.40` it rises
  from 0.874 to 0.892 and 0.901. `N = 10` (5 circuits) changes sign against
  `N = 8` between `p = 0.10` (`-2.5 sigma`) and `p = 0.30` (`+2.9 sigma`); its
  error bars (±0.02-0.04 below `p_c`) are too large to place the crossing
  (linear estimate `0.25 ± 0.06`). This is a **learnability transition for
  identifying the input**: `2N` records carry about `2N I_1` bits, enough for
  the `N` bits of `x` when `I_1` stays near 0.6 (pure phase), not when `I_1`
  decays with `N` (mixed phase).
- **`I_1` crosses** (panel c) at `0.142 ± 0.027` (`N = 4, 6`) and
  `0.151 ± 0.036` (`N = 6, 8`), `0.176 ± 0.043` (`N = 8, 10`), from 0.144, 0.110, 0.075 at `p = 0.05` to
  0.563, 0.595, 0.608 at `p = 0.40` (Porter-Thomas limit 0.61). `I_1` is the
  Rényi-1 (Shannon) counterpart of the Rényi-2 learnability `Y`.
- **`Y` crosses** (panels a, b): `Y_Z` at `0.180 ± 0.020`, `0.155 ± 0.038` and
  `0.189 ± 0.045` (`N = 8, 10`),
  the parity alone at `0.180 ± 0.019` and `0.156 ± 0.039`. With scrambling all
  weights have the same `Y_w` (Figure 3), so the parity is a typical direction
  and its `Y` follows the direction average of #407. The differences between
  sizes are small (both phases tend to 1 or 0 slowly at these `N`), so these
  crossings are about `±2-3 sigma` on each side only.
- **`K = N` and `K ∝ 2^N` do not cross** (panels e, f): at `K = N`,
  `N I_1 < N` bits is never enough and the larger size is below everywhere; at
  `K = 2^N/16` the Bayes decoder of the larger size has exponentially more
  records and is above everywhere. The linear decoder at `K = 2^N/16` is flat
  in `N` (its small-signal accuracy depends on `K J ≈ Y/16` only) with no
  resolved crossing.

![collapse](figures/collapse_scrambled2_bayes_acc_2N.png)

**Figure 2** (`collapse.py`). Bayes accuracy at `K = 2N`, scrambled circuit:
(a) crossing, (b) collapse at the Houdayer-Hartmann optimum, (c) quality
map, `N = 4` to 10. Optimum `p_c = 0.152 ± 0.014`, `nu = 0.75 ± 0.19`, `Q_min = 3.5`
(error bars: half-widths of the `Q = 1.3 Q_min` region). `p_c` agrees with
the Haar value; the collapse is mediocre (`Q_min ≈ 4`) and `nu` is below the
literature (1.2-1.3): the accuracy saturates at a size-dependent value in the
pure phase (0.87-0.90), so it is not a pure scaling function at these sizes.
`collapse_scrambled2_Y_Z.png` gives `p_c = 0.155 ± 0.032`, `nu = 2.2 ± 1.1`,
`Q_min = 1.7` (the `1.3 Q_min` region touches the edge of the map: `nu` is not
constrained); `collapse_scrambled2_I1.png` gives `p_c = 0.130 ± 0.022`,
`nu = 0.85 ± 0.27`, `Q_min = 5.8`.

![weights](figures/y_by_weight.png)

**Figure 3** (`analyse.py`). `Y_w` against the weight of the `Z` string at
`p = 0.17`, scrambled (left) and plain (right) circuits.

- **Why the plain circuit fails.** Without scrambling `Y_w` falls steeply with
  the weight (`N = 6`, `p = 0.17`: `Y_1 = 5.2`, `Y_6 = 0.69`): early
  measurements read nearby input bits directly (the learned core of #413) and
  the pulled-back effect of a deep record is an area-law state with little
  weight on global strings. The Bayes decoder then learns the parity bit by
  bit, `I_1` grows with `p` well beyond 0.61 (1.11 bits at `p = 0.40`,
  `N = 6`), and nothing singles out `p_c`. Scrambling spreads every input bit
  over the system before the first measurement, so the only way to learn `x`
  is through the global purification of the circuit, which is what changes at
  `p_c`.

### Reading for the QELM framework

- The transition of #407/#418 is a property of the learnability **averaged over
  directions**. A task anchors it when (i) its directions are typical, which
  the scrambling layers enforce here, and (ii) the readout can use the whole
  record, which needs the circuit (Bayes posterior or `c_a(m)` features).
- At fixed `K` per direction the scale is `K ∝ 2^N` (linear readout, Rényi-2
  `Y`); for the Bayes decoder of the whole input it is `K ∝ N` (Shannon
  `I_1`). Both cross near `p_c`; the Bayes accuracy at `K = 2N` gives the
  largest, cleanest separation between sizes.

### Limits

- `N = 8` has 24 circuits and `N = 10` only 5 (the sweep stopped after 30 of
  its 36 jobs; about 20 min per circuit and per `p` on one core). `N = 12` costs about 36 s per record with this
  method (`2^N x 2^N` operator) and is out of reach.
- The importance resampling needs `K << R`; at `K = 2N` it is `K/R <= 1/64`.
- The scrambling layers are known to the decoder: the decoder is a simulation
  of the circuit, not an experimentally affordable readout.
- The plain control was not run at `N = 8` (planned in `run.sh`).
- The drift of the crossings (0.174, 0.161) and the low `nu` of the collapse
  say that these sizes are not yet in the scaling regime.

## Run

    experiments/parity_decoder/run.sh
    uv run python experiments/parity_decoder/analyse.py
    uv run python experiments/parity_decoder/collapse.py --quantity "bayes_acc|2N" I1 Y_Z
