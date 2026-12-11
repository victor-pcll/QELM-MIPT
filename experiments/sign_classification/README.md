# One-shot sign classification of an isotropic observable: Sheppard's formula and the depth gain of the accuracy (issue #451)

Can the MIPT be read directly in a **binary classification accuracy** at one shot
(`K = 1`)? The inputs are pure states of a global 2-design on all `N` qubits, the
label is the sign of an isotropic observable, `y = sgn <psi|O|psi>`, and the record of
one run of the monitored circuit is read by the optimal linear decoder. The
hypothesis under test was that the accuracy follows Sheppard's formula,
`Acc = 1/2 + arcsin(sqrt(R^2(K=1))) / pi`, from the one-shot regression score of
#407 / #418 / #442, and that its depth gain `G_acc(p) = Acc(4N) - Acc(2N)` peaks at
`p_c`, as the depth gain `G(p)` of `R^2` does (#438).

**Verdict.**

1. Sheppard's formula does **not** hold in general. The exact accuracy is
   `Acc - 1/2 = E_m[sqrt(W(m))] / (pi (2^N + 1) sqrt(2^N - 1))`, while Sheppard on the
   mean `R^2` gives `sqrt(E_m[W(m)])` in the numerator (`W(m) = d Tr e_m^2 - 1`, the
   purity of the record's effect). The two agree in the area-law phase, where
   `W` hardly fluctuates. In the volume-law phase Sheppard **overestimates**
   the accuracy, and the gap grows with `N`: exact / Sheppard = 0.89, 0.85, 0.81,
   0.67 for `N` = 16, 32, 64, 128 (Clifford, `p = 0.06`, `T = 2N`). At `p_c` the ratio
   does not depend on `N` (0.94 at `T = 2N`, 0.97 at `T = 4N`).
2. The direct simulation of the experiment (`N = 4`, 800 000 shots per `p`, Haar
   **and** stabilizer inputs) agrees with the exact accuracy within its error
   bars. Where the two predictions differ by more than the error bars, it sides
   with the `E sqrt(W)` formula, not with Sheppard.
3. The accuracy gain is **exponentially small in every phase**: `R^2(K=1) <=
   1 / (2^N + 1)^2`, so `Acc - 1/2 <= 1 / (pi (2^N + 1))`. In the area-law phase too,
   `Acc -> 1/2` as `N` grows. `R^2(K=1)` does not become finite there. The MIPT shows up
   only in the advantage rescaled by its maximum, `a(T) = pi (2^N + 1) (Acc - 1/2)`, which
   lies in `[0, 1]`. Measuring a raw gain of `~0.25 / (pi 2^N)` takes `~4^N` test inputs.
4. With that rescaling, the depth gain `pi (2^N + 1) G_acc` has a peak that narrows with
   `N` and sits at `p_c`. Its finite-size scaling (Clifford, `N` = 16 to 128) gives
   **`p_c = 0.1598 ± 0.0009`, `nu = 1.39 ± 0.02`** (`Q_min = 2.2`). The Sheppard
   version gives 0.1598 ± 0.0009 and 1.37 ± 0.03, and `G(p)` of `R^2` on the same samples
   gives 0.1599 ± 0.0012 and 1.38 ± 0.03. The square root does not move the critical
   point. In Clifford, `a(T) ~ E[2^{-Delta/2}]`: it is the depth gain of a Rényi-1/2
   version of the purification fraction of #438.

## Report figures

PDF, made by `report.py` in the style of the report figures of #422.

![classification, Clifford](figures/classification_clifford.png)

**`figures/classification_clifford.pdf`.** Normalised one-shot advantage
`Ã = pi (2^N + 1) [Acc(K=1) - 1/2] = E sqrt(W(m)) / sqrt(2^N - 1)` against `p` at `T = 4N`,
Clifford brickwork, `N` = 16, 32, 64, 128 (light to dark blue), averaged over `O`,
from `stim` samples of `Delta`, with standard errors over circuits. Ã runs from 0
(volume law) to 1 (area law, fully purified record). The step sharpens with `N` and
the curves cross at `p_c` (grey band and dashed line: `p_c ± δp_c`). Inset: collapse
of `G_acc = Ã(4N) - Ã(2N)` against `(p - p_c) N^{1/nu}` at the optimum,
`p_c = 0.1598(9)`, `nu = 1.391(22)`, `Q_min = 2.2` (full analysis in Figure 3). The raw
accuracy is not plotted: `Acc - 1/2 <= 1 / (pi (2^N + 1))` is below `5·10^-6` at
`N = 16`.

![classification, Haar](figures/classification_haar.png)

**`figures/classification_haar.pdf`.** Same observable for the Haar brickwork,
`N` = 4 to 12, from the Born samples of `Delta_2` of the no-readout runs (#378:
8 000, 8 000, 6 000, 6 000, 300 trajectories per `p` for `N` = 4 to 12), with
`W(m) = 2^{N - Delta_2(m)} - 1` per record. The `E sqrt(W)` formula was checked
against the exact accuracy for Haar gates at `N` = 4-8 (Figure 2). The curves cross
near `p_c`. Inset: collapse of `Ã(4N)` itself, fitted on `N` = 6-12 and `p` in
0.12-0.22 as for `R^2(K=1)` in #422 (`N = 4` does not cross the larger sizes and is
not fitted): `p_c = 0.1686(18)`, `nu = 1.61(12)`, `Q_min = 1.2`. These agree with the
`Delta_2` collapse of the same circuit (0.1705(30), 1.59(14)). At these sizes the
depth gain `G_acc` does not pin `p_c` well. Its peak is broad, the `p` grid starts at
0.10, and its collapse gives 0.182(9), 1.5(3) (`classification_report.json`). The
Haar figure therefore uses the crossing of Ã.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (`exact` and `direct` modes, `N` = 4-8), `analyse.py` (figures, FSS); step 2 uses `experiments/depth_gain/run.py --ratios 2 4` |
| Library | `QELM.evaluation.sign_classification` (tests: `tests/test_sign_classification.py`); circuits, inputs and Kraus evolution of `QELM.evaluation.blackbox_k1` (#442), `delta_profile` of `QELM.evaluation.depth_gain` (#438) |
| Physical model | Periodic brickwork, uniform two-qubit Clifford or Haar gates, `Z` measurement of each site with probability `p` after every half-layer, no final readout |
| System sizes `N` | Step 1: 4, 6, 8 (10 000, 4 000, 1 200 records per `p`, Clifford; 10 000, 4 000, 800, Haar gates). Step 2: Clifford 16, 32, 64, 128 (4 000, 2 000, 1 000, 300 circuits per `p`) |
| Control parameter | `p` = 0.03 to 0.39, step 0.03 (step 1); 0.06 to 0.32, step 0.01 (step 2) |
| Depths | `T = 2N` and `4N` on the same run |
| ML task | `y = sgn <psi|O|psi>`, `O = sum_{alpha != 0} o_alpha P_alpha`, `o_alpha ~ N(0, 1)` (one fixed `O` per `N`); one shot; `y_hat = sgn f(m)`, `f(m) = E[<O> \| m] = Tr(O e_m) / (d + 1)` (LMMSE = one-hot readout, #442) |
| Issues / PRs | #451; builds on #407, #418, #438, #442 |

## Methodology

1. **Observable.** `O` with i.i.d. Gaussian Pauli coefficients is a GUE matrix,
   `O = sqrt(d) (H - Tr H / d)`, because the normalised Paulis are an orthonormal basis
   (`isotropic_observable`; the test checks that the Pauli coefficients have unit
   variance). `Var <O> = Tr O^2 / (d (d + 1))` for any 2-design.
2. **Exact accuracy (Haar inputs).** With `M = E_psi[sgn(<O>) |psi><psi|]`,
   `Acc = 1/2 + 1/2 sum_m sgn f(m) Tr(M E_m)`. `M` commutes with `O`, and its eigenvalues
   `E[sgn(sum_j lambda_j e_j) e_i / sum_j e_j]` (`e_j` i.i.d. exponential) are computed
   by Monte Carlo with 4·10^6 samples (`sign_kernel`). The sum over records is sampled
   with the Born rule of `I / d` along the Kraus operator (`record_terms`), so each
   record has an O(1) relative variance. A direct Monte Carlo of `y_hat == y` has an
   O(1) absolute variance for a signal below `1/d`. The Bayes classifier
   `sgn Tr(M E_m)` is also recorded.
3. **Direct experiment.** `run.py direct`: each input state (Haar, or uniform
   stabilizer state) is run once, its record is drawn with its own Born rule, and
   `y_hat = sgn f(m)` is compared with `y` (`direct_accuracy`). Clifford, `N = 4`,
   1 600 circuits × 500 states per `p`.
4. **Ties.** A record that carries no information (`W = 0`, for example no
   measurement yet) has `f(m) = 0`, but floating point leaves a residue of about
   `1e-16` whose sign is set by `O`, not by the record. Taken literally, that residue
   always picks the same class and turns the class imbalance of the fixed `O`
   (about 1 % at `N = 4`) into a spurious shift of the accuracy. Such records are
   ties: `zero_ties` sets `f = 0` below `1e-9 sigma`, and a tie scores 1/2.
5. **Predictions.** Sheppard: `1/2 + arcsin(sqrt(R^2)) / pi` with
   `R^2 = E f^2 / Var <O>` on the same records. Gaussian target only:
   `E[sgn(<O>) <A>] = sqrt(2/pi) Cov / sigma` gives `1/2 + E|f| / (sqrt(2 pi) sigma)`,
   which equals Sheppard only if `f(m)` is itself Gaussian over the records.
   Averaged over `O`: `Tr(O e_m)` is Gaussian with variance `W(m)`, which gives the
   `E sqrt(W)` formula above, and `E sqrt(W) <= sqrt(E W)` (Jensen).
6. **Step 2 (Clifford).** `W = 2^{N - Delta} - 1` does not depend on the record, so
   `a(T) = E_circuits sqrt((2^{N - Delta(T)} - 1) / (2^N - 1))`
   (`clifford_advantage`). The samples of `Delta(2N)`, `Delta(4N)` come from `stim` on the
   same circuits with nested masks (`depth_gain/run.py`, paired differences). FSS
   follows `G_acc(p, N) = F((p - p_c) N^{1/nu})` with no prefactor, using the exact
   Houdayer–Hartmann quality on an 81 × 81 grid. The error bars are the half-widths of
   `Q <= 1.3 Q_min`. Points where the gain is exactly 0 with a zero error (every
   circuit already pure at `2N`) are left out of the fit.

How to run it: see the `sign_classification/` section of `experiments/README.md`.

## Results and discussion

- **Exact accuracy against Sheppard, `N` = 4-8** (`figures/sheppard_clifford.png`,
  `figures/sheppard_haar.png`). Exact / Sheppard at `T = 2N` (Clifford):
  `p = 0.03`: 0.75 ± 0.01, 0.86 ± 0.01, 0.87 ± 0.05 (`N` = 4, 6, 8); `p = 0.15`: 0.94,
  0.95, 0.93; `p = 0.27`: 0.98, 0.99, 1.00. The `O`-averaged ratio
  `E sqrt(W) / sqrt(E W)` reproduces each value within the error bars, so the Jensen
  gap accounts for all the deviation. Haar gates: same picture (0.75, 0.87, 0.89 at
  `p = 0.03`; 0.98-1.01 for `p >= 0.15`).
- **Gaussianity of the target.** The Gaussian-target value
  `1/2 + E|f| / (sqrt(2 pi) sigma)` and the exact value differ by at most 1-2 % at
  `N = 4` and 0.2 % at `N = 6`. At `N = 8` the median difference is 0.8 % (largest
  5 %, within the larger kernel and record noise). The non-Gaussian corrections to
  `<psi|O|psi>` are small. The main correction to Sheppard is the record- and
  circuit-to-circuit fluctuation of `W`, not the shape of the target.
- **Direct experiment, `N = 4`.** Normalised advantage at `p = 0.03`, `T = 2N`:
  0.197 ± 0.024 (Haar inputs), 0.214 ± 0.023 (stabilizer inputs). The exact value is
  0.200 and Sheppard gives 0.265 (2.9 and 2.2 standard errors away). Over the 24
  points (2 ensembles × 6 `p` × 2 depths) the direct value is within 1.2 standard
  errors of the exact one everywhere. It sits 1.6-2.9 standard errors below Sheppard
  at `p <= 0.09` (8·10^5 shots, error 0.030 in these units). Stabilizer inputs give
  the same accuracy as Haar inputs to this precision. The exact computation itself
  is for Haar inputs only, because the kernel `M` uses Haar invariance.
- **Bayes classifier.** `sgn Tr(M E_m)` beats `sgn f(m)` only through the class
  imbalance of the fixed `O`: it predicts the majority class on uninformative
  records. The gain is up to +0.19 in normalised units at `N = 4`, 0.00 at `N = 6`
  (an almost balanced `O`) and +0.12 at `N = 8`, largest at small `p`. Apart from the
  class prior, the sign of the LMMSE prediction is as good as the Bayes classifier.
- **Large `N`, Clifford** (`figures/gacc_scale_clifford.png`). (b): exact / Sheppard
  `= E sqrt(W) / sqrt(E W)` tends to 1 in the area-law phase (`p >= 0.18`) for every
  `N`. It falls with `N` in the volume-law phase, to 0.89, 0.85, 0.81, 0.67 at `p = 0.06`,
  `T = 2N`. At `p_c` it stays at 0.94 (`T = 2N`) and 0.974 (`T = 4N`) for every `N`. It is
  itself a scale-invariant quantity at the transition. (c): the raw peak gain
  `max_p G_acc` follows `0.23-0.25 / (pi (2^N + 1))`, about `4·10^-21` at `N = 64`.
- **FSS of the normalised `G_acc`** (`figures/gacc_collapse_clifford.png`). Peak
  heights are 0.228, 0.232, 0.236, 0.249 at `p` = 0.15, 0.15, 0.16, 0.16 for
  `N` = 16 to 128. The collapse gives `p_c = 0.1598 ± 0.0009`, `nu = 1.39 ± 0.02`
  (bootstrap 0.0003, 0.009), `Q_min = 2.2`, a single connected `1.3 Q_min` region away from
  the grid edges. This agrees with Gullans & Huse (0.1598, 1.3) and with `G(p)` of
  #438 (0.1586, 1.36; the same analysis on the present samples gives
  0.1599 ± 0.0012, 1.38 ± 0.03). The physical reason is that of #438: the layers
  between `2N` and `4N` add information only at `p_c`, where the purification time
  is `∝ N`.
- **Caveats.** One fixed `O` per `N` (its class imbalance is real for this
  task, but the `E sqrt(W)` and Sheppard predictions are `O`-averaged).
  `N = 8` has 800-1 200 records per `p`, so its ratios are only good to 3-6 %. The
  `p = 0.03` point is not in the large-`N` set. Between `N = 4` and 8 the small-`p`
  deviation shrinks, because most records carry nothing at small `p T`. The growth with
  `N` appears from `N = 16` on.

## Figures

![exact accuracy vs Sheppard, Clifford](figures/sheppard_clifford.png)

**Figure 1. Exact one-shot accuracy against Sheppard, Clifford brickwork, Haar
inputs, `N` = 4, 6, 8 (columns).** Top: normalised advantage
`pi (2^N + 1) (Acc - 1/2)` (1 is the maximum, a fully purified record) against `p`,
`T = 2N` (open) and `4N` (filled). Dark blue: exact accuracy of `sgn f(m)`; orange:
Sheppard on `R^2(K=1)` of the same records; green dashed: `E sqrt(W)` formula
(`T = 4N`); black diamonds and grey triangles (`N = 4`): direct experiment with Haar
and stabilizer inputs, `T = 4N`. The column title gives the factor back to the raw
`Acc - 1/2`. Middle: exact / Sheppard (dark blue) and `E sqrt(W) / sqrt(E W)` (green).
Bottom: normalised depth gain `G_acc`, exact (paired over records), Sheppard and
`E sqrt(W)`. Dotted line: `p = 0.16`. Standard errors over records. Sheppard
overestimates the accuracy in the volume-law phase, by the Jensen factor of the
purity fluctuations. `analyse.py` (#451).

![exact accuracy vs Sheppard, Haar gates](figures/sheppard_haar.png)

**Figure 2.** Same as Figure 1 for Haar two-qubit gates (`W(m)` now depends on
the record, not only on the circuit).

![G_acc collapse](figures/gacc_collapse_clifford.png)

**Figure 3. Finite-size scaling of the normalised accuracy gain, Clifford,
`N` = 16 to 128.** (a) `pi (2^N + 1) G_acc = a(4N) - a(2N)` against `p`, standard errors
over circuits (paired depths). Grey band: `p_c ± δp_c`; inset: linear zoom.
(b) Collapse against `(p - p_c) N^{1/nu}` at the optimum. (c) Houdayer–Hartmann quality
`Q(p_c, nu)`, contour `Q = 1.3 Q_min` (defines the error bars), optimum in dark blue,
`G(p)` of `R^2` (#438) as the open triangle. `analyse.py` (#451).

![scale](figures/gacc_scale_clifford.png)

**Figure 4. Exact against Sheppard at large `N`, Clifford.** (a) Normalised
`G_acc`, exact (`O`-averaged, solid) and Sheppard on the mean `R^2` (dashed), `N` = 16
to 128. (b) Exact / Sheppard `= E sqrt(W) / sqrt(E W)` at `T = 2N` (open) and `4N`
(filled). It equals 1 in the area-law phase, falls with `N` in the volume-law
phase and does not depend on `N` at `p_c`. (c) Raw peak gain `max_p G_acc` against `N`,
with the bound `1 / (pi (2^N + 1))` on `Acc - 1/2`. `analyse.py` (#451).
