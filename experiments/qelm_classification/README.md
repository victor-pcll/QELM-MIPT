# Does a finite-shot QELM classifier see the MIPT? (issue #426)

#407, #416 and #418 found the Haar transition (`p_c ≈ 0.17`, `nu ≈ 1.6`) in the
learnability of **flat** synthetic targets read from `K << K*` shots, once it is
normalised by the value of a circuit with pure records. This experiment asks
whether it shows up in the accuracy of **concrete classification tasks**, with
the readout an experimentalist would use, and with a negative control on the same
pipeline.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (classification sweep), `fisher_z.py` (exact per-shot Fisher information of the control labels), `analyse.py` (figures, crossings), launcher `run.sh` |
| Library | `QELM.evaluation.qelm_classification` (tests: `tests/test_qelm_classification.py`) |
| Circuit | periodic Haar brickwork of `born_spectrum` (#407): gates and measured sites drawn once per circuit, `Z` measurement of each site with probability `p` after every half-layer, `T = 4N`, **no final readout** |
| Shots | one shot = one trajectory from the encoded input, outcomes drawn with the Born rule; the record is the vector of outcomes at the circuit's measured sites |
| Readout | shot averages of the record spins `s = 1 - 2m` (order 1) and of their products `s_i s_j` (order 2, appended); standardised; ridge on the labels `±1`, `alpha` by 5-fold CV on the training set (17 values, `1e-3` to `1e5`); class = sign |
| Data per circuit | 1000 training and 500 test inputs, drawn afresh for each circuit; `K = 1, 4, 16, 64` (the first `K` of 64 shots) |
| Tasks | see below |
| Sizes, circuits | see the table in Results |

### Tasks

- **MNIST 3 vs 5, angle encoding** (`mnist-angle`): PCA of the images to `N`
  components (fitted once on the 11 552 training images of the two digits),
  each mapped to an angle in `[0, pi]`, input `prod_i R_y(theta_i)|0>`. A product
  state: the class information sits in the single-qubit Bloch components, i.e.
  in **low-weight** Pauli strings.
- **MNIST 3 vs 5, amplitude encoding** (`mnist-amplitude`): the image resized to
  `2^(N/2) x 2^(N/2)` pixels (area averaging) and used as the `2^N` amplitudes.
  The class information is spread over Pauli strings of every weight.
- **Negative control, basis states** (`basis`): `|b>` with `b` uniform, several
  labels fitted on the **same records**: `local` = `b_i` (weight 1, all `i`),
  `pair` = `b_i xor b_(i+N/2)` (weight 2, all `N/2` pairs), `half` = parity of
  `N/2` neighbouring sites (all `N` windows), `parity` = parity of all of `b`
  (weight `N`). The accuracy of a kind is averaged over its labels, which removes
  most of the circuit-to-circuit lottery of one site.

### Exact reference: per-shot Fisher information of a label

For the basis task with label `z_a(b)` (eigenvalue of a `Z` string `Z_a`), the two
class means are `(I ± Z_a)/2^N`, and a record `m` moves the log-likelihood ratio
by about `c_a(m) = Tr[e_m Z_a]`. The per-shot signal-to-noise of the **ideal**
linear readout of the whole record is therefore the diagonal entry

    J_aa = E_m[c_a(m)^2],   0 <= J_aa <= 1,

of the Fisher frame `J` of #407/#413, and with `K` shots the ideal accuracy is
about `Phi(sqrt(K J_aa))` while `K J_aa << 1`. For a Haar-random pure record
`E[c_a^2] = 1/(2^N + 1)`, so `Y_a = (2^N + 1) J_aa` is the per-direction version of
the #407 observable: averaged over all `4^N - 1` strings it is exactly
`E[W]/(2^N - 1)`, the quantity whose curves cross at `p_c`. `fisher_z.py`
estimates `J_aa` for every `Z` string from `S = 512` records per circuit (only the
diagonal of `e_m` is needed, through a Walsh-Hadamard transform).

## Results

| task | `N` (circuits per `p`) | `p` values |
|---|---|---|
| MNIST, angle | 6, 8 (24), 10 (8), 12 (4) | 10 values from 0.05 to 0.40; 5 at `N = 12` |
| MNIST, amplitude | 6, 8 (16), 10 (4) | same 10 |
| basis-state control | 6, 8 (24), 10 (6) | same 10 |
| exact `J_aa` (`fisher_z.py`) | 4, 6 (64), 8 (16) with `S = 512`; 10 (3, `S = 128`, 5 values of `p`) | same 10 |

Errors are standard errors over circuits (each circuit has its own training and
test sets). Classical reference: a ridge on the same 1000/500 images reaches
0.92 on the Bloch components `cos theta_i, sin theta_i` of the angle encoding
(`N = 6` to 12) and 0.94 to 0.96 on the resized pixels.

![accuracy, order 1](figures/accuracy_order1.png)

**Figure 1.** Test accuracy against `p`, readout of order 1 (record spins); one row
per task, one column per `K`. `figures/accuracy_order2.png` is the same with the
pairwise products added; `score_order*.png` show the margin `mean(y y_hat)`.

- **No crossing in any task.** Of 104 neighbouring-size tests (every task, order
  and `K`), 2 pass the `±2 sigma` criterion, about what chance gives with that many
  tests; neither is seen for the other pair of sizes or at the other `K`
  (`summary.json`, `crossings`).
- **MNIST, angle encoding.** The sizes coincide within errors at every `p` and
  `K`. At `K = 64` (order 1) the accuracy rises from 0.61-0.62 at `p = 0.05` to
  0.67-0.73 for `p >= 0.17` and then stays flat; at `K = 1` it is 0.53 to 0.56.
  `N = 12` (4 circuits, 5 values of `p`) is lower at both ends (0.55 at `p = 0.05`,
  0.62 at `p = 0.4`, ±0.02 to ±0.05) and on the others at `p = 0.1` to 0.25
  (0.65-0.69); with 4 circuits this shape is not resolved. Order 2 is lower than order 1 for `N >= 8` (more features than the 1000 images
  support). The QELM recovers less than half of the margin of the classical
  ridge (0.92).
- **MNIST, amplitude encoding.** Flat in `p` (0.58-0.67 at `K = 64`), `N = 6`
  above `N = 8` at every `p`, `N = 10` (4 circuits) on `N = 8` within its errors.
- **Control, local label `b_i`.** Increases monotonically with `p` (0.57-0.61 at
  `p = 0.05` to 0.77-0.78 at `p = 0.4`, `K = 64`, order 1). The smaller size is
  above at small `p` and the sizes merge above `p ≈ 0.2`: no sign change.
- **Control, global labels** (`b_i xor b_(i+N/2)`, parity of `N/2` sites, parity
  of all `N`). At chance (0.49 to 0.52) for `N >= 8` at every `p` and every
  `K <= 64`; at `N = 6`, 0.52 to 0.58 at `K = 64`, flat in `p`.

![Fisher](figures/fisher_z.png)

**Figure 2.** Exact per-shot Fisher information of the control labels,
normalised to `Y_a = (2^N + 1) J_aa` (1 for a Haar-random pure record).

- **Low weight (local, pair, `N/2` neighbours).** `Y_a` grows with `N` at every
  `p >= 0.1` (local at `p = 0.17`: 1.6, 4.6, 14 for `N = 4, 6, 8`), so `J_aa` itself
  stays of order `0.01-0.1`: a measurement with no earlier measurement in its past
  light cone reads a nearby input bit (the exactly learned core of #413). The
  curves cross only at `p ≈ 0.07-0.1` for the pair and half labels, where `Y_a`
  is below 1 for every size, far from `p_c`, and the larger size then runs away:
  not a scale-invariant crossing.
- **Parity (weight `N`).** `Y_a` is the only one of order 1 at every size. At
  `p = 0.05` the smaller size is above (0.23, 0.13, 0.07 for `N = 4, 6, 8`), as in
  the mixed phase of `E[2^-Delta]`; from `p ≈ 0.13` to 0.21 the three sizes agree
  within errors (0.47 to 0.71); for `p >= 0.25` `N = 4` is above `N = 6, 8` again.
  No sign change, so no crossing, but the parity is the one label whose
  normalised learnability behaves like the direction average of #407 at small
  `p`. The `N = 10` points (3 circuits, 128 records) spread too much (1.17 at
  `p = 0.17`, 0.08 at `p = 0.4`) to be used.

![ideal vs readout](figures/ideal_vs_readout.png)

**Figure 3.** Global labels at `K = 64`: the small-signal accuracy of the best
linear readout of the **whole** record, `Phi(sqrt(K J_aa))` (dashed, from the exact
`J_aa`; for `pair` and `half` from `J_aa` averaged over the labels), against the
QELM readout of Figure 1.

- The records hold the global labels: the ideal readout reaches 0.64-0.93 at
  `N = 6` and 0.55-0.89 at `N = 8`, and for the parity at `N = 8` it is 0.61 at
  `p = 0.1` to 0.67 at `p = 0.25`. The QELM readout (parities of at most two record
  bits) stays at 0.50-0.52 at `N = 8`. **The bottleneck of the global tasks is the
  readout, not the circuit**: `c_a(m) = Tr[e_m Z_a]` is a high-order function of
  the record bits that only a decoder knowing the circuit can compute (it needs
  the effect `e_m`, i.e. a simulation).
- `Phi(sqrt(K J))` assumes `K J << 1` and uses the mean `J_aa` of a label kind;
  where `K J ≈ 1` (the pair and half labels at `N = 6`) it is an upper estimate.

## Reading

- **What the hypothesis needs, and what a task gives.** The finite-`K` argument
  ("`K << K* ~ 2^N / mu_bar`, so the ridge sees the Rényi-2 weight") is about the
  learnability **averaged over all `4^N - 1` directions** with a flat prior
  (`Tr J = E[W]`, #407), normalised by its pure-record value. A classification
  task is **one** direction `delta g` (the difference of the class-mean states),
  and its per-shot learnability is `delta g^T J delta g`, not `Tr J / (4^N - 1)`.
  For a local direction this is set by the unshadowed early measurements and grows
  smoothly with `p` (no transition: MNIST with angle encoding is such a task, its
  class information being in single-qubit Bloch components). For a global
  direction it is of order `2^-N` and, at `K <= 64` with 1000 inputs, the QELM
  readout cannot see it at all.
- **`K << K*` means "near chance".** In the regime where the transition is
  visible in #407/#418, the learnability of any fixed task is a small fraction
  `~ K J_aa` of the label variance; the accuracy is `0.5 + O(sqrt(K J_aa))`. Raw
  accuracies cannot cross there: like `R^2` in #418, only a quantity normalised by
  the pure-record value can.
- **Answer to the question of #426.** With the readout an experiment can afford
  (shot averages of record parities of order `<= 2`), no classification task tried
  here (MNIST 3/5 with angle or amplitude encoding, local and global labels of
  basis states) shows the MIPT in its accuracy, for `N = 6` to 12 and `K = 1` to
  64. The negative control does not separate "local" from "global" the way it was
  expected to: the local label shows no transition, and the global ones show
  none because they are not learned.
- **Where to look next.** (1) A decoder with access to the circuit
  (`c_a(m)` features, as in #418) applied to a global label, e.g. the parity: the
  record holds it (Figure 3), and its normalised `Y_a` is the one that behaves like
  the transition at small `p`; more circuits at `N = 8` and some at 10 would decide
  whether it crosses. (2) Task families whose class difference is spread over many
  Pauli directions (random global observables of Haar-random inputs), where the
  direction average of #407 applies by construction.

## Limits

- Circuits per point are few at `N = 10` (4 to 8) and `N = 12` (4); the
  circuit-to-circuit spread of the accuracy (±0.03 to ±0.09 for one site) dominates
  the error. The training set (1000 inputs) limits the order-2 readout.
- `T = 4N` and no final readout, as in #407/#418; a final readout of the state
  would add a strong local signal to every task.
- The first 17 of the `N = 10` basis-state jobs were fitted before the dual ridge used one
  Gram matrix (per-fold rather than whole-training-set standardisation for the
  order-2 features); the two choices differ only in the `alpha` selected.


## Run

    experiments/qelm_classification/run.sh            # about 6 h on 4 cores, resumable
    uv run python experiments/qelm_classification/fisher_z.py --n 4 6 8 \
        --p 0.05 0.10 0.13 0.15 0.17 0.19 0.21 0.25 0.30 0.40 --circuits 16 --records 512
    uv run python experiments/qelm_classification/analyse.py --data outputs/qelm_classification

MNIST is downloaded to `data/mnist/` on first use. The per-circuit JSON lines
(`*.jsonl`) are not committed; they are in the project folder
`qelm-classification-426/runs/`. `figures/summary.json` holds every curve and
every crossing test.
