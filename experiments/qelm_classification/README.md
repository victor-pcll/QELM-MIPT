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

RESULTS

## Run

    experiments/qelm_classification/run.sh            # about 6 h on 4 cores, resumable
    uv run python experiments/qelm_classification/fisher_z.py --n 4 6 8 \
        --p 0.05 0.10 0.13 0.15 0.17 0.19 0.21 0.25 0.30 0.40 --circuits 16 --records 512
    uv run python experiments/qelm_classification/analyse.py --data outputs/qelm_classification

MNIST is downloaded to `data/mnist/` on first use. The per-circuit JSON lines
(`*.jsonl`) are not committed; they are in the project folder
`qelm-classification-426/runs/`. `figures/summary.json` holds every curve and
every crossing test.
