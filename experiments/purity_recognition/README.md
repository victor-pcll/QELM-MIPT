# Recognising pure from mixed input states: does the task see the MIPT? (issue #427)

Task 2 of the QELM task survey (sibling of #426, tasks 1 and 4). A QELM receives
an input state of `N` qubits that is either **Haar-random pure** or **maximally
mixed**, sends it `K` times through one fixed monitored Haar circuit and must
say which it was from the `K` records alone. This is the most direct QELM
version of the purification question: in the mixed phase the record should hide
the purity of the input, in the pure phase reveal it.

**Short answer.** The task is learnable on both sides of `p_c`, the accuracy
rises smoothly with `p` at every `N` and falls with `N` at every `p`: no crossing
between sizes, at fixed `K` or at `K` scaled with the collision bound
`2^{N/2}`. The task is governed by `Tr J^2`, a collision moment of the Fisher
frame of #407, and not by `Tr J / (2^N - 1) = E[2^-Delta]`, the quantity that
crosses at `p_c ≈ 0.17` in #407/#416/#418. The shot-complexity exponent `a_K`
(`K_75 ~ 2^{a_K N}`) drifts smoothly from about 0.83 at small `p` to 0.60 at
`p = 0.4`, with no visible singularity at `p_c` for `N = 4` to 10. The link with
the MIPT is therefore **indirect**: the purification phase changes the cost of
the task by a smooth factor, it does not switch the task on or off.

## Experiment overview

| | |
| --- | --- |
| Script(s) | `run.py` (Monte Carlo), `analyse.py` (figure, summary, extraction of the #407 moments) |
| Library | `QELM.evaluation.purity_test` (tests: `tests/test_purity_test.py`), with `born_spectrum` (#407) and `synthetic_tasks` (#418) |
| Physical model | periodic Haar brickwork, `Z` measurement of each site with probability `p` after every half-layer, `T = 4N`, no final readout; gates and measured sites drawn once per circuit (as in #407, #418) |
| System sizes `N` | Monte Carlo 4, 6, 8; frame moments 4 to 10 (circuits of `experiments/born_budget`) |
| Control parameters | `p` in {0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.30, 0.40}; shots `K` in {2, 4, ..., 128} |
| Inputs | class 1: Haar-random pure states; class 0: `I / 2^N` |
| ML task | binary classification; readout: threshold on the pair statistic `S_K`, fitted by 2-fold cross-validation per circuit; balanced test accuracy |
| Statistics | `N = 4`: 64 circuits x 64 inputs per class; `N = 6`: 32 x 32; `N = 8`: 8 x 12; 256 calibration records per circuit (192 at `N = 8`) |
| Issues / PRs | #427; builds on #407, #418 |

## Methodology

**A linear readout is at chance, exactly.** Write `rho = 2^-N (I + sum_a g_a P_a)`
and `c_a(m) = Tr[e_m P_a]` for the normalised effect `e_m` of a record. Every
first-order feature of the `K` shots has the conditional mean `E[phi | g] = K J g`
(#418), linear in `g`. Both classes have `E[g] = 0` and a law symmetric under
`g -> -g`, so `w . phi` has mean zero in both classes for every `w`: no linear
QELM, at any `p`, `N` or `K`, does better than 1/2. The label sits in the second
moment of `g`, the purity.

**Pair statistic.** The weak-signal optimal test (the first term of the
likelihood ratio) is a linear readout of the shot *pairs*:

    S_K = 1 / (K (K - 1)) sum_{i != j} k(m_i, m_j),   k(m, m') = 2^N Tr[e_m e_m'] - 1.

Since `E[c(m) | g] = J g`:

- `E[S_K | g] = g^T J^2 g`, hence `E[S_K | mixed] = 0` and
  `E[S_K | Haar pure] = Tr J^2 / (2^N + 1)` (2-design);
- under the mixed input, `E[k(m, m') | m] = 0` and `E[k^2] = Tr J^2`, so
  `Var[S_K | mixed] = 2 Tr J^2 / (K (K - 1))`.

With equal spreads in both classes this gives the accuracy `Phi(SNR / 2)`,
`SNR = sqrt(K (K - 1) / 2) sqrt(Tr J^2) / (2^N + 1)`, and the shots for 75 %,
`K_75 ≈ 1.9 (2^N + 1) / sqrt(Tr J^2)`. The pure class is in fact wider (the
spread of `g^T J^2 g` over Haar states), so this formula is optimistic by a
factor 1.4 to 1.9 in `K` (panel d); the Monte Carlo is the measured value.

`Tr J^2 <= Tr J <= 2^N - 1`. For a complete projective measurement of the input
`J` is a projector of rank `2^N - 1`, `Tr J^2 = 2^N - 1` and `K_75 ~ 2^{N/2}`
(the collision bound of purity testing).

**Monte Carlo.** Per circuit: `S` calibration records of `I / 2^N` give the
unbiased `Tr J`, `Tr J^2` (`born_spectrum.frame_moments`); then `M` pure and `M`
mixed inputs receive 128 Born shots each (the state is evolved with the Kraus
operator, `synthetic_tasks.sample_effects_for_state`), and `S_K` is computed
from the shot Gram matrix for the first `K` shots.

**Frame moments up to `N = 10`.** `analyse.py --extract` reads the spectra of
the #407 circuits (`S = 1024` records, `N = 10`: 128) and stores the per-circuit
`Tr J` and unbiased `Tr J^2 = (S^2 sum mu^2 - sum W^2) / (S (S - 1))` in
`figures/born_moments.json`. The exponent `a_K(p) = 1 - (1/2) d log2 Tr J^2 / dN`
is the least-squares slope over the sizes, error by bootstrap of the circuits.

## Results and discussion

![purity recognition](figures/purity_recognition.png)

**(a), (b) Accuracy.** At fixed `K` the accuracy grows with `p` and falls with
`N` at every `p`: at `K = 32`, `N = 4` goes from 0.71 (`p = 0.04`) to 0.86
(`p = 0.4`), `N = 6` from 0.57 to 0.73, `N = 8` stays between 0.53 and 0.62; at
`K = 128`, `N = 8` goes from 0.60 to 0.91 (`N = 6`: 0.75 to 0.97). At
`K = 2 * 2^{N/2}` the curves of `N = 4` and 6 come closer at large `p` (the
collision scale becomes the right one when the records purify) but do not
cross; the `N = 8` points (8 circuits, 12 inputs per class, error bars of
about 0.04) overlap both and cannot resolve a crossing either way, and the
equal-spread prediction from their `Tr J^2` (line) stays below `N = 6` except
at `p = 0.3`, where 8 circuits give a high `Tr J^2`.

**(c) Which moment.** `Tr J / (2^N - 1)` (lines) crosses near `p_c` (the result
of #407/#416). `Tr J^2 / (2^N - 1)` (points), the moment that sets this task,
decreases with `N` at every `p`: the purified records are pure, but their
Fisher frame is spread over more than `2^N` directions (`mu_max < 1`), and the
spread grows with `N`.

**(d) Shot budget.** `K_75` (Monte Carlo) is 18-50 at `N = 4`, 35-130 at `N = 6`, 75-120
at `N = 8` where it is reached within 128 shots (`p >= 0.16`), and the formula gives
60-360 at `N = 10`: between about 20 and 400 for `N <= 10` on both sides of
`p_c`. The difference between the two phases is a factor 2 to 3 at fixed `N`,
not an exponential gap: a realistic budget `K in [10, 1000]` solves the task in
the volume-law phase too. Note that this contradicts the picture "finite `K`
puts the QELM in a Rényi-2 regime where the MIPT is visible": for this task it
does not.

**(e) Exponent.** `a_K` stays near 0.83 for `p <= 0.08`, near 0.74 for
`0.10 <= p <= 0.14`, then decreases through `p_c` to about 0.63 at `p = 0.3`
and 0.60 at `p = 0.4`, above the collision bound 1/2. The change is a smooth
crossover over `0.12 <= p <= 0.22`; four sizes (three for most `p`) cannot tell
a kink at `p_c` from a smooth drift, and we do not claim one.

**Verdict.** Pure-versus-mixed recognition is the cleanest task whose
learnability depends on purification, and the dependence is real (a factor in
`K`, a drift of the exponent), but it shows **no transition** in the accuracy:
no crossing and nothing to collapse. The MIPT enters only through the
normalised first moment `E[2^-Delta]`, which a pure-versus-mixed test does not
read. A task whose accuracy crosses would have to read `Tr J` itself, as the
flat linear targets of #418 do; the price is that their raw accuracy is at
`1/2 + O(4^-N)` and only the normalised learnability crosses.

## Figures

| File | Content |
| --- | --- |
| `figures/purity_recognition.png` | (a) accuracy vs `p` at `K = 32`; (b) at `K = 2 * 2^{N/2}`; (c) `Tr J / (2^N - 1)` and `Tr J^2 / (2^N - 1)` vs `p`, `N = 4` to 10; (d) `K_75` vs `p` (formula and Monte Carlo); (e) exponent `a_K` |
| `figures/summary.json` | accuracies per `p`, `K`, `N`, predictions, `K_75`, moments, exponents |
| `figures/born_moments.json` | per-circuit `Tr J`, `Tr J^2` of the #407 circuits |

## How to run

    uv run python experiments/purity_recognition/run.py --n 4 --circuits 64 --inputs 64
    uv run python experiments/purity_recognition/run.py --n 6 --circuits 32 --inputs 32
    uv run python experiments/purity_recognition/run.py --n 8 --circuits 8 --inputs 12 --records 192
    uv run python experiments/purity_recognition/analyse.py --data outputs/purity_recognition

About 6 min (`N = 4`), 25 min (`N = 6`) and 1.5 h (`N = 8`) on 4 cores. The raw
runs (`outputs/purity_recognition/haar_N*.json`, about 40 MB) are not in the
repository.
