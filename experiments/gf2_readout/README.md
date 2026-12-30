# A trainable one-shot readout that reaches the Bayes bound in Clifford circuits (issue #479)

The one-shot score `R^2(K=1)` of the report is a bound, computed from the
effects `E_m` of the circuit. A one-hot readout trained black-box, from pairs
(input, one record), reaches 90 % of it only with
`S ~ 83 x 4^N x 2^{H_2(m)}` input states (#442, #471), and readouts on
parities of at most `k` record bits saturate far below it. This experiment
asks whether a readout **in the function class of the Bayes decoder** closes
the gap. In a Clifford circuit, the Bayes decoder of a Pauli target `P` is an
affine function of the record over GF(2): `(-1)^{a·m+b}` (times a
constant) if `P` is visible, 0 otherwise. Answer: yes. Trained by Gaussian
elimination mod 2, one shot per product state, the readout equals the Bayes
decoder on every single-site Pauli target of every circuit tested
(`N = 16, 32, 64`, `p = 0.05` to `0.4`, 0 false positives, 0 misses) once each
of its three training batches holds `S ≥ 1.25 (n_bits + 1)` states. The cost
is therefore **linear in the number of measurements** (about 7000 states at
`N = 64`, `p = 0.14`), against `4^N 2^{H_2}` for the one-hot readout.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (one `(N, p)` point), `analyse.py` (figure, `summary.json`) |
| Library | `QELM.evaluation.gf2_readout` (tests: `tests/test_gf2_readout.py`) |
| Physical model | periodic brickwork of uniform two-qubit Cliffords, `Z` measurement of each site with probability `p` after every half-layer, no final readout, `T = 4N` (the circuits of #407/#442, Clifford gates), simulated with `stim` |
| System sizes `N` | 16 (12 circuits per `p`), 32 (8), 64 (3) |
| Control parameter | `p` = 0.05, 0.08, 0.11, 0.14, 0.16, 0.18, 0.21, 0.25, 0.30, 0.40 |
| Training inputs | product states, each qubit a random-sign eigenstate of `X`, `Y` or `Z`, prepared by a measurement whose outcome `s_j` is the label; one record per state |
| ML task | the `3N` single-site Pauli targets; affine GF(2) readout of the record bits; test on 30 fresh batches of 20 states with mixed random bases |
| Reference | exact visibility from a tableau run with `N` Bell-pair references (analysis only) |
| Issues / PRs | #479; builds on #386 (GF(2) structure of the effect group), #442/#471 (black-box cost), #459 (GF(2) edge decoder) |

## Methodology

1. **Circuit.** One circuit per seed: gates and measured sites drawn once
   (`draw_circuit`). `n_bits` is the number of mid-circuit measurements.
2. **Exact reference.** The input qubits start maximally entangled with `N`
   references. A string `P` is visible iff `P^T` on the references is a
   stabilizer of the final state. The single-site Bayes score, normalised to
   its maximum, is the fraction of the `3N` single-site strings that are
   visible. `k = dim G = N - S(system)` is the dimension of the full effect
   group (the pooled `R^2(K=1)` is `∝ 2^k - 1`).
3. **Training.** Three batches, with all qubits in the `X`, `Y` and then the `Z` basis,
   `S` states each, one record per state. For each batch,
   `solve_affine` eliminates `[m, 1]` mod 2 with the `N` sign bits as
   right-hand sides. Site `j` gets a decoder for `B_j` iff `s_j` is an affine
   function of the record on the training set. A chance fit has probability
   `2^{rank - S}`, and the fit found is unique up to parities that are
   constant for every input, so it holds for inputs in any basis.
4. **Test.** On fresh mixed-basis inputs, a target counts as learned if it
   was declared and predicts `s_j` with accuracy ≥ 0.99 (it is always 1
   here). Budgets `S = f (n_bits + 1)`, `f = 0.25` to `1.25`.
5. **Generic strings.** For a batch with bases `B`, the sign combinations `v`
   with `v·s` affine in the record give the visible strings
   `prod_j B_j^{v_j}`. Their span over the three uniform batches and `16`
   (`N = 16`: 24, `N = 64`: 8) random-basis batches is `G' ⊂ G`, of
   dimension `k'`.

## Results and discussion

![gf2 readout](figures/gf2_readout.png)

- **Trained = Bayes** (panel b). On all 230 circuits, the declared targets are
  exactly the visible ones (0 false positives, 0 misses at
  `S = 1.25 (n_bits + 1)`), and every declared decoder is exact on the test
  inputs. The single-site score grows smoothly with `p`, from 0.01 at `p = 0.05`
  to 0.15 at `p = 0.4`, and does not depend on `N`. **These local targets do
  not see the MIPT**: at `T = 4N`, a single-site string is visible with an
  `N`-independent probability.
- **Budget** (panel a). Nothing is learned below `S ≈ 0.75 (n_bits + 1)` (the system is
  underdetermined, every target is declared, and the false positives are
  caught by the test). The transition to exact learning happens between
  `0.9` and `1.25 (n_bits + 1)`, the same for `N = 16, 32, 64`: the cost is
  set by the rank of the record (`0.83–1.0 n_bits` here, lower at large `p`), not by `4^N` or
  `2^{H_2}`.
- **Generic strings** (panel c). `k/N` is the exact code dimension, and `k'/N` is the part
  of it that product-state training reaches with a fixed number of batches.
  Above `p_c`, `k'` is close to `k` (`N = 16, 32`). In the mixed phase it is a small
  part (`k' = 2.6` against `k = 9.3` at `N = 16`, `p = 0.05`), because the
  visible strings there are non-local and rarely lie in a random product
  basis. The number of batches differs between sizes, so the curves of
  different `N` cannot be compared directly. A crossing of `k'/k` is not claimed.
- **Caveats.** Noiseless Clifford circuits only. With a readout error rate
  `q`, a parity of `w` bits survives with bias `(1-2q)^w`, and the minimal weight
  grows like `N^{1.6–1.85}` below `p_c` (#386). Learning then becomes
  learning parity with noise. The pooled score over all `4^N - 1` strings is not
  reached from product states in the mixed phase (panel c).

## Run

    for p in 0.05 0.08 0.11 0.14 0.16 0.18 0.21 0.25 0.3 0.4; do
      uv run python experiments/gf2_readout/run.py --n 16 --p $p --circuits 12 --batches 24
      uv run python experiments/gf2_readout/run.py --n 32 --p $p --circuits 8 --batches 16
      uv run python experiments/gf2_readout/run.py --n 64 --p $p --circuits 3 --batches 8
    done
    uv run python experiments/gf2_readout/analyse.py

About 1 h 30 on 3 cores. The `N = 64` points dominate. The runs go to
`outputs/gf2_readout/runs/` (not committed); a copy is in the project folder
`trainable-readout/gf2/runs/`.
