# Learnability of the global parity in monitored Z2-symmetric circuits

PRs #428 and #429 showed that a circuit-agnostic linear QELM readout does not
see the MIPT on image classification or on pure/mixed state recognition. This
experiment asks the opposite question: with the **best possible decoder**, one
that knows the circuit `U` (the "postBQP" decoder of Agrawal et al., PRX 14,
041012 (2024)), is there a size-independent point `p` where the **global
parity** `P = prod_i Z_i` goes from hidden to learnable from the record `M`?

The parity is a valid target only if the dynamics does not destroy it. With
Haar gates it is scrambled at the first layer, so the circuit here is a
brickwork of **parity-conserving gates** (Z2 symmetry), and the Z measurements
commute with `P` too: `P` is a QND observable. What is probed is therefore the
**Z2 analogue of the U(1) charge-sharpening (learnability) transition**
(Agrawal et al. 2022, 2024; Barratt et al., PRL 129, 120604 (2022)), not the
generic Haar MIPT without symmetry. To place it, the same trajectories also
give the entanglement transition of the same Z2 circuits (tripartite mutual
information `I3`).

## Experiment overview

| | |
| --- | --- |
| Script(s) | `experiments/z2_parity/run.py` (sweep), `analyse.py` (fits and figures) |
| Library | `QELM.evaluation.z2_parity` (simulation, exact posterior, entropies, ridge) |
| Physical model | periodic brickwork of two-qubit gates `z2_gate` (Haar `2 x 2` blocks on `{|00>, |11>}` and `{|01>, |10>}`, as in `Z2BrickworkCircuit`); one step = one half-layer, then a Z measurement of each site with probability `p` (the convention of #407 and of the Haar parity test #430/#431); `T = 4N` steps; one **fixed** circuit per seed, measured sites drawn anew per trajectory |
| System sizes `N` | 4, 6, 8, 10, 12 (8 circuits), 14 (8 circuits), 16 (6 circuits) |
| Trajectories | 1000 per circuit and `p` (`N <= 10`), 500 (`N = 12`), 300 (`N = 14`), 160 (`N = 16`) |
| Control parameter | `p`, 15 values from 0.05 to 0.6, dense between 0.25 and 0.4 |
| Initial state | `(psi_e + psi_o)/sqrt 2`, `psi_e` (`psi_o`) a Haar state of the even (odd) sector: the parity is a fair coin |
| Target | the parity `P = prod_i Z_i` |
| Decoders | exact Bayes posterior with `U` known; ridge (`RidgeClassifierCV`) on `vec(M)`, 70/30 split (the linear QELM-M) |
| Issues / PRs | #433; context #428, #429; Haar parity test #430 / PR #431 |

## Methodology

1. **Why sampling the full state is exact.** Gates and Z measurements commute
   with `P`, so the two sectors never mix: with `K_M` the Kraus operator of a
   record, `K_M psi_e` and `K_M psi_o` stay orthogonal and the Born probability
   of `M` is `(||K_M psi_e||^2 + ||K_M psi_o||^2)/2`. Drawing `M` from the full
   state is the same as drawing the true parity first, then the record given
   that parity.
2. **Bayes decoder that knows `U`.** The posterior is the weight of the even
   sector in the final state of the trajectory,
   `q(M) = ||Pi_e K_M psi||^2 / ||K_M psi||^2`. It is computed exactly after
   every step `t`. Per trajectory: `h(q_t)` (binary entropy, bits) and
   `max(q_T, 1 - q_T)`. The **order parameter** is
   `S = E_M[h(q_T)]`: the entropy of a reference qubit entangled with the
   parity (1 bit = parity hidden, 0 = learned); the **Bayes accuracy** is
   `E_M[max(q, 1 - q)]`, the best any decoder of `M` can reach.
3. **Learning time.** `t_1/2(N, p)`: the first step (interpolated) where the
   circuit-averaged `S(t)` drops below 1/2. In a charge-sharp phase the
   learning time grows slower than `N`, in a charge-fuzzy phase faster.
4. **Entanglement of the same circuits.** From the final state of each
   trajectory: half-chain entropy and `I3(A:B:C)` of three contiguous quarters
   (`N = 8, 12, 16`), whose crossing marks the entanglement transition
   (Zabalo et al., PRB 101, 060301(R) (2020)).
5. **Linear baseline.** Labels drawn from `q_T`; ridge on `vec(M)` (`T x N`
   entries `+1, -1, 0`), trained on 70 % of the trajectories of one circuit and
   `p`, tested on the other 30 %.
6. **Errors and fits.** Error bars: standard deviation of the per-circuit means
   divided by the square root of the number of circuits (trajectory noise and
   circuit-to-circuit spread). Crossing of successive sizes by linear
   interpolation. Collapse `S = F((p - p_c) N^(1/nu))` with the exact
   Houdayer-Hartmann quality `Q` (grid, then Nelder-Mead), error bars the
   projected half-widths of `Q <= 1.3 Q_min`. `S(t)` is stored at every step,
   so `T = N` and `T = 2N` are read from the same runs.

Tests: `tests/test_z2_parity.py` (parity conservation of the circuit, batched
gates against `apply_two_qubit_gate`, `p = 0` and `p = 1` limits, the posterior
against an exhaustive enumeration of every record of a small circuit, Born
frequencies, seed reproducibility, entropies and `I3` of GHZ / Bell / product
states, the ridge on a linear and a parity label).

How to run it: [experiments/README.md, "Learnability of the parity in Z2
circuits"](../README.md#z2_parity--learnability-of-the-parity-in-z2-symmetric-circuits-433).

## Results and discussion

Sizes `N = 4` to 16, 8 circuits per size (6 at `N = 16`), `T = 4N` unless
stated; numbers from `figures/summary.json`.

- **The parity has a learnability crossing.** `S = E[h(q_T)]` grows with `N`
  at small `p` and falls with `N` at large `p`, with a sign change between
  (Figure 1a). Significance of `S(N') - S(N)` for the largest pairs:
  `N = 12 -> 16`: `+27σ` at `p = 0.05`, `+6.8σ` at 0.15, `+2.2σ` at 0.2,
  within `±1σ` from 0.25 to 0.32, then `-1.6σ` (0.34), `-3.2σ` (0.38),
  `-3.7σ` (0.4 to 0.45). `N = 10 -> 14`: sign change between 0.32 and 0.34.
  `N = 8 -> 12`: between 0.36 and 0.38. So the crossing is at
  **`p_# ≈ 0.33 ± 0.02`** for the largest sizes, drifting down slowly from
  ~0.37 (small sizes). The same holds at `T = 2N` and `T = N` (read from the
  same trajectories): `N = 12 -> 16` changes sign between 0.32 and 0.34 at
  `T = 2N` and between 0.34 and 0.36 at `T = N`.
- **The collapse is mediocre and `nu` is not reliable.** Houdayer-Hartmann
  optimum `p_c = 0.320 ± 0.026`, `nu = 3.4 ± 0.6`, `Q_min = 11.1` (all sizes);
  with `N >= 8`, `p_c = 0.348 ± 0.038` and `nu` runs to the edge of the grid
  (4). `T = N` gives the best collapse (`p_c = 0.340 ± 0.018`,
  `nu = 2.6 ± 0.4`, `Q_min = 4.7`). The crossing angle is shallow: between
  0.25 and 0.34 the curves of `N = 12, 14, 16` agree within errors. A large,
  drifting `nu` is what a slow (for instance logarithmic) approach to the
  limit looks like at these sizes; these data do not fix the universality
  class.
- **Learning time** (Figure 2e). `t_1/2 / N` decreases with `N` for
  `p >= 0.4` (`p = 0.5`: 0.72, 0.63, 0.57, 0.55, 0.51, 0.47, 0.45 from
  `N = 4` to 16; `p = 0.4`: 1.17 down to 0.94): the parity is learned in a time that grows slower than `N`
  (charge-sharp side). For `p <= 0.3` it grows up to `N = 12` (`p = 0.3`:
  2.06, 2.05, 2.17, 2.25, 2.43) and is then flat within the noise (2.35 at
  `N = 14`, 2.48 at 16), so these sizes do not show whether it keeps growing; for `p <= 0.2`, `S` stays above 1/2 up to `T = 4N` at every
  `N >= 6`.
- **Entanglement of the same circuits** (Figure 3). `I3` of quarters
  (`N = 8, 12, 16`) is extensive and negative at small `p`, and `N = 16` is
  below `N = 12` (more entangled) up to `p ≈ 0.34` (`-5σ` at 0.3); from 0.36
  on they agree within `2σ`. `N = 8 / 12` cross at 0.27. Collapse optimum
  `p_c^ent = 0.38 ± 0.07`, `nu = 2.3 ± 0.8`, `Q_min = 10.9`. So the
  entanglement transition of this Z2 circuit is near 0.3 to 0.45, much higher
  than the Haar `p_c ≈ 0.17` of the same convention.
- **Where `p_#` sits.** The parity becomes learnable at `p_# ≈ 0.33`, at or
  slightly below the entanglement transition of the same circuits
  (`0.38 ± 0.07`). This is the ordering expected for charge sharpening
  (`p_# <= p_c`, as for U(1), where `p_# ≈ 0.09` lies well inside the
  volume-law phase), but the two cannot be separated at these sizes.
- **The circuit-agnostic linear readout is blind.** The ridge on `vec(M)` is
  at chance for `N >= 8` at every `p` (0.46 to 0.54, within its noise; Figure 2a), while the
  Bayes decoder reaches 0.9 at `p = 0.3` and 1 at `p >= 0.45`: the parity is
  a product of all outcomes, a degree-`N` function of the record, which a
  linear readout cannot represent (the mechanism of #287 and #288). Only
  `N = 4` gets above chance (0.56 to 0.63).

**Comparison with the parity test in Haar circuits (#430, PR #431).** There,
the parity of a scrambled basis-state input, read by a Bayes decoder that
knows the Haar circuit from `K = 2N` records, crosses at `p ≈ 0.16 - 0.17`
(`N = 4` to 8), the generic Haar MIPT. Here the gates conserve the parity, the
crossing is at `p ≈ 0.33`, twice higher, and it follows the entanglement
transition of the Z2 circuit, not the Haar one. **This is the Z2 analogue of
the U(1) charge-sharpening transition, not the Haar MIPT without symmetry.**
For the project, it is a clean positive control of a learnability transition
for a decoder that knows `U`, and a second negative point for a linear,
circuit-agnostic QELM: the transition is invisible to the ridge on `M`.

Caveats: `N <= 16`; 6 to 8 circuits at the largest sizes (circuit-to-circuit
spread dominates the error bars at `N = 16`); one measurement convention
(after every half-layer, periodic chain); `T` proportional to `N` only.

## Figures

![Crossing and collapse of the parity entropy](figures/parity_collapse_T4N.png)

**Figure 1. Learnability of the parity, `T = 4N`.** (a) `S = E[h(q_T)]`, the
entropy of the parity given the record for the Bayes decoder that knows `U`
(bits), against `p`, `N = 4` (light) to 16 (dark); grey band and dashed line:
collapse optimum `p_c ± δp_c`; inset: linear zoom. (b) `S` against
`(p - p_c) N^(1/nu)` at the optimum. (c) exact Houdayer-Hartmann quality
`Q(p_c, nu)` (log scale, light = good), black contour `Q = 1.3 Q_min`, which
defines the error bars. The sizes cross near `p ≈ 0.33`; the collapse has
`Q_min = 11` and a large `nu`. `parity_collapse_TN.png` and
`parity_collapse_T2N.png` are the same at `T = N` and `T = 2N`. Produced by
`experiments/z2_parity/analyse.py` (#433).

![Overview](figures/parity_overview.png)

**Figure 2. Overview.** (a) Accuracy on the parity: Bayes decoder (filled
circles) and ridge on `vec(M)` (open squares), `T = 4N`; the ridge stays at
chance for `N >= 8`. (b) Crossing of `S(p, N)` and `S(p, N')` for successive
sizes against `(N + N')/2`, at `T = N, 2N, 4N` (the crossing angle is shallow,
so single crossings scatter by about ±0.04; see the significance in the text).
(c) `I3(A:B:C)` of the final state of the same trajectories. (d) `S(t)` against
`t/N` at `N = 16` for four `p`. (e) Learning time `t_1/2/N` against `N` (log
scale), falling for `p >= 0.4`, rising or flat below. Produced by
`experiments/z2_parity/analyse.py` (#433).

![Entanglement transition of the same circuits](figures/entanglement_I3_collapse.png)

**Figure 3. Entanglement transition of the same Z2 circuits.** As Figure 1 for
`I3(A:B:C)` of three contiguous quarters, `N = 8, 12, 16`, `T = 4N`. Optimum
`p_c = 0.38 ± 0.07`, `nu = 2.3 ± 0.8`, `Q_min = 10.9`. Produced by
`experiments/z2_parity/analyse.py` (#433).
