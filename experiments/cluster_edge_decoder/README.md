# Decoding the Z2×Z2 edge bit from one shot of the record (issue #459)

Can a decoder trained on simulated data, one shot per state (`K = 1`), read
the bit stored in the protected edge of the symmetric cluster circuit of
Lavasani, Alavirad & Barkeshli (Nat. Phys. 17, 342 (2021))? The task is fully
empirical: labelled pairs `(M_T, y)`, an 80/20 split, a test accuracy; no
`W(m)` and no `J`. It complements the learnability probes of
`symmetric_cluster/` (#448), which compute the same information from the
stabilizer group.

**Short answer.** The protocol works: the edge bit is the symmetry charge
`y = P_odd`, conserved by every update, so there is no dilution with `N`. But
**the linear readout of the project (Ridge on `vec(M_T)`) stays at 0.50 test
accuracy in every phase**, the trivial one included, for every `N`. In the
trivial phase `y` is the product of the `X` outcomes of all odd sites, a
parity of weight about `N / 2`, and a linear function of `±1` outcomes only
reads parities of weight one. The **linear decoder over GF(2)** (least
squares replaced by Gaussian elimination mod 2 on the outcome bits) reads it:
its test accuracy is 1/2 in the SPT phase, 1 in the trivial phase, and its
step collapses at **`p_c = 0.4977 ± 0.0019`, `ν = 1.40 ± 0.10`**
(`N` = 16 to 128), close to the exact `(1/2, 4/3)` of self-duality and
percolation. In the volume-law phase the accuracy is above 1/2 at small `N`
and falls to 1/2 as `N` grows.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (`--cut pu0`, `pu0f`, `vol`, `grid`), `analyse.py` (figures, `summary.json`) |
| Library | `QELM.evaluation.cluster_edge_decoder` (tests: `tests/test_cluster_edge_decoder.py`), circuit of `QELM.evaluation.symmetric_cluster` (#448) |
| Physical model | Open chain, `N` even, `X` basis of #445/#448 (the paper's `Z_i` is our `X_i`). One time step = `N` updates: random symmetric 3-qubit Clifford (`p_u`), `X_i` measurement (`p_s`), `Z_{i-1} X_i Z_{i+1}` measurement (`p_t = 1 - p_u - p_s`) |
| Edge bit | Open cluster state `CZ \|+>^N`, then the charges `P_odd = prod_odd X_i` (label `y`) and `P_even` (hidden nuisance bit) are measured |
| Record | `M_T ∈ {0, ±1}^{T×N}`, last outcome at site `i` during step `t` (`X_i` or cluster operator centred at `i`), `0` if none; `T = 2N` |
| Dataset | One fixed circuit (updates and sites drawn once), 4000 trajectories (6000 at `N = 64`), 80/20 split; repeated over many circuits |
| Decoders | Ridge (`RidgeCV` on `vec(M_T)`, sign of the prediction, as in #287); affine GF(2) decoder on the full record and on `M_T` |
| Reference | Exact Bayes accuracy of each circuit (1 or 1/2), from a tableau run with a reference qubit that copies `P_odd` |
| Issues / PRs | #459; builds on #448 (PR #449) |

## Methodology

1. **Edge bit.** In the open cluster state, `P_odd` equals `Z_0` times a
   product of cluster stabilizers, so its outcome is a fair coin; after it is
   measured, the state has charge `y` and lies in the edge logical space.
   Symmetric gates, `X_i` and the cluster operators all commute with both
   charges, so `y` is conserved for all `T` (tested).
2. **One shot per state.** The circuit is fixed and compiled once by `stim`;
   each trajectory gives one record and its label. No trajectory is repeated.
3. **Bayes ceiling.** The circuit is Clifford and fixed, so `y` is either a
   parity of recorded outcomes, for every trajectory (accuracy 1), or
   independent of the record (accuracy 1/2). `bayes_learnable` decides which
   with a reference qubit `R` such that `X_R P_odd` is a stabilizer. The
   decoders never use it.
4. **Decoders.** Ridge: `RidgeCV(alphas = 10^-2 .. 10^4)` on `vec(M_T)`,
   prediction `sign`. GF(2): bits `b_j = (1 - s_j) / 2`, fit
   `y_bit = c + sum_j w_j b_j mod 2` on the training set by Gaussian
   elimination, predict on the test set (majority label if no parity fits).
5. **Sweeps.** `pu0`: `p_u = 0`, `p_s` 0 to 1 step 0.05, `N` = 8, 16, 32
   (40 circuits) and 64 (20 circuits; Ridge on 40, 40, 10, 3 circuits).
   `pu0f`: `p_s` 0.36 to 0.64 step 0.02, `N` = 16 to 128, Bayes on 400
   circuits, GF(2) on 40 (`N` ≤ 32) and 20 (`N` = 64). `vol`: five points
   off the `p_u = 0` line, `N` = 16 to 128, 200 circuits. `grid`: the
   triangle at step 0.05, `N` = 16 (Bayes 100, GF(2) 20, Ridge 5 circuits
   per point) and 32 (100, 10, 2). Error bars: standard error over circuits.
6. **FSS.** `acc(p_s, N) = F((p_s - p_c) N^{1/ν})`, exact Houdayer–Hartmann
   `Q`, error bars from `Q ≤ 1.3 Q_min`.

How to run it: see the `cluster_edge_decoder/` section of
[`experiments/README.md`](../README.md).

## Results and discussion

- **Ridge sees nothing** (`figures/pu0_accuracy.png`, a). Over the whole
  cut `p_u = 0` and `N` = 8 to 64, the Ridge test accuracy stays within
  0.49–0.51 (training accuracy up to 0.55–0.71: it fits noise). The same
  holds over the triangle (0.47–0.53 at `N = 16`, 0.45–0.54 at `N = 32`
  with only 2 circuits per point). This is structural: at
  fixed circuit, every single outcome is a fair coin independent of `y`, so
  any linear function of `vec(M_T)` is uncorrelated with `y`. The only
  information on `y` is a parity of many outcomes, as in #287.
- **The GF(2) decoder reaches the Bayes ceiling** (`figures/pu0_accuracy.png`,
  a). It is 0.50 for `p_s ≤ 0.25`, 1.00 for `p_s ≥ 0.6`, and on the same
  circuits it differs from the Bayes ceiling by at most 0.005 for `N` = 16
  and 32 and 0.03 for `N = 64`, where 4800 training shots are close to the
  dimension of the record near `p_c`.
- **SPT ↔ trivial at `p_s = 1/2`** (`figures/pu0_collapse.png`). The
  accuracy curves of `N` = 16, 32, 64, 128 cross near `p_s = 0.5` and
  collapse with `p_c = 0.4977 ± 0.0019`, `ν = 1.40 ± 0.10`, `Q_min = 0.82`.
  The exact point `(1/2, 4/3)` has `Q = 1.46`, just outside the
  `1.3 Q_min` contour; #445 found `p_c = 0.5008 ± 0.0039`,
  `ν = 1.40 ± 0.10` from `I_2(L:R)`. The accuracy is the one-shot,
  data-driven version of that edge probe: `acc = (1 + f) / 2`, with `f` the
  fraction of circuits whose record fixes `P_odd`.
- **What the `T × N` grid loses** (`figures/pu0_accuracy.png`, b). Several
  updates can hit the same site in one step; `M_T` keeps the last outcome.
  The GF(2) decoder on `M_T` loses accuracy near `p_c` (0.59 instead of 0.89
  at `p_s = 0.5`, `N = 32`) and shifts the step to larger `p_s`. A record
  with one row per update, or with separate `X` and cluster channels, would
  avoid this.
- **Volume law** (`figures/vol_accuracy.png`). At `p_u = 0.5, p_s = 0`, the
  Bayes accuracy is 0.69, 0.56, 0.50, 0.50 for `N` = 16, 32, 64, 128: the
  charge is scrambled, and the expected 1/2 holds asymptotically. Near the
  volume-law / trivial boundary (`p_u = 0.3, p_s = 0.2`) it falls more
  slowly (0.81, 0.77, 0.70, 0.58). In the SPT phase it is 1/2 at every `N`.
- **Triangle** (`figures/grid_accuracy.png`). Ridge is flat at 1/2. The
  GF(2) decoder and the Bayes ceiling are 1/2 in the SPT corner, 1 in the
  trivial phase, and in between in the volume-law region at `N = 16` and
  32, where they decrease with `N` (previous point).

**Caveat.** The prediction "accuracy above 1/2 in the trivial phase" holds
only for a decoder that can compute parities. The project's Ridge cannot,
at any `N`; a nonlinear decoder (CNN, LSTM) would have to learn a parity of
`~N/2` bits, which is known to be hard for gradient methods as `N` grows.

## Figures

![Edge bit accuracy on the p_u = 0 cut](figures/pu0_accuracy.png)

**Figure 1. Test accuracy on the measurement-only cut `p_u = 0`.** `x`:
`p_s` (`p_t = 1 - p_s`); `y`: test accuracy (80/20 split, one shot per
state, `T = 2N`). Blues: `N` = 8, 16, 32, 64 (light to dark). (a) GF(2)
decoder on the full record (filled circles), Bayes ceiling (thick light
line, on top of it) and Ridge on `vec(M_T)` (open squares, dashed): Ridge
stays at 1/2. (b) GF(2) decoder on the full record (circles) and on `M_T`
(open diamonds, dotted). Error bars: standard error over circuits.
Produced by `experiments/cluster_edge_decoder/analyse.py` (#459).

![Crossing, collapse and quality map](figures/pu0_collapse.png)

**Figure 2. SPT ↔ trivial transition from the accuracy.** (a) Bayes
accuracy (400 circuits per point; crosses: empirical GF(2) decoder on 40 or
20 circuits) against `p_s` for `N` = 16, 32, 64, 128, band
`p_c ± δp_c`, inset: zoom on the crossing. (b) Collapse against
`(p_s - p_c) N^{1/ν}` at the optimum. (c) Houdayer–Hartmann `Q(p_c, ν)`,
contour `1.3 Q_min`, optimum with its error bars, triangle: `(1/2, 4/3)`.
Produced by `experiments/cluster_edge_decoder/analyse.py` (#459).

![Volume law](figures/vol_accuracy.png)

**Figure 3. Accuracy against `N` off the `p_u = 0` line.** Bayes accuracy
of the edge bit (200 circuits, `T = 2N`) at two SPT points, two volume-law
points and one volume-law point near the trivial boundary. Produced by
`experiments/cluster_edge_decoder/analyse.py` (#459).

![Triangle](figures/grid_accuracy.png)

**Figure 4. Accuracy over the triangle `(p_s, p_u)`.** Rows: `N` = 16, 32.
Columns: Ridge on `vec(M_T)`, GF(2) decoder on the full record, Bayes
ceiling. Colour: test accuracy from 0.45 to 1. Produced by
`experiments/cluster_edge_decoder/analyse.py` (#459).
