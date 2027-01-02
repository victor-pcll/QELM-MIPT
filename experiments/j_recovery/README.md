# Learning the eigenvalues and eigenvectors of J from one-shot data (issue #481)

The one-shot score only sees `Tr J`. To reconstruct what the circuit does to its
input (the channel `J`, the shadow channel of the eavesdropper restricted to
traceless operators), a learner must also find the **spectrum** and the
**eigenvectors** of `J`. This folder measures how many training states `S`
(one shot each, Haar inputs) that takes, with no knowledge of the circuit, in Haar
and Clifford brickworks at `N = 4` and `N = 6`, `T = 4N`. It also tests whether
projecting the one-hot readout on a support of `J` learned from the data reduces
its error.

**Answer.** Without a model of the circuit, the cost has two parts. The first is a
floor set by the dimension, which grows with `N` even when every record repeats:
`≈ 2^12` states for `Tr J` and `≈ 2^15` (Clifford) to `2^17` (Haar) for 90 % of the
weight of the modes at `N = 4`, and more than `2^18` for the modes at `N = 6`. The
second part grows like `2^{H_2}`, with `H_2` the collision entropy of the record,
because only repeated records inform the estimate. Per mode, `S_{1/2}(k) ∝
λ_k^{-α}` with `α = 1.09, 1.08, 0.94` at `p = 0.04, 0.08, 0.12` (Haar, `N = 4`),
the same `1/λ_k` law as the model-based readout of the trainable-readout study.
In the mixed phase, 70 to 98 % of the error of the one-hot readout lies outside the
support of `J` (the 84 % of the earlier note), and projecting on the top-`K`
eigenvectors of the learned `J` removes much of it in Clifford circuits, less in
Haar.

## Method

| | |
| --- | --- |
| Module | `QELM.evaluation.j_recovery` |
| Circuits | periodic brickwork, Haar or uniform two-qubit Cliffords, `Z` measurements with probability `p`, depth `T = 4N` |
| Exact `J` | `J = d E_m[x_e x_e^T]`, `x_e` the coordinates of `e_m - I/d` in an orthonormal Hermitian basis (same spectrum as the Pauli form, `Tr J = E[W]`). By enumeration of all records when there are at most `2^16` (`N = 4`) or `2^12` (`N = 6`), otherwise from 20 000 (`N = 4`) or 6 000 (`N = 6`) Born records |
| Data | `S = 2^8 ... 2^20` (`N = 4`) or `2^18` (`N = 6`) Haar input states, one record each; `S/4` validation states (at most `2^14`) |
| Learned `J` | pair (U-statistic) estimate `J_pair = d (d+1)^2 / S sum_m sum_{i≠j in m} X_i X_j^T / (n_m - 1)`, unbiased up to the records seen once |
| Recovery | overlap of the top-`K_99` eigenspaces (`K_99` the 99 % rank of the exact `J`; random value `K_99 / 4^N`); recovery `q_k` of each exact mode in the learned top-`k'` space (`k'` the number of exact eigenvalues `≥ 0.9 λ_k`); J-weighted recovery `sum λ_k q_k / Tr J`; learned rank `#{λ̂ > 1/2}` (Clifford) |
| Readouts | one-hot `A(m) = sum X_i / (n_m + λ)`; projected `Π_K A(m)` on the learned top-`K` eigenvectors, `K` and `λ` chosen on the validation states; oracle, the same projection on the exact eigenvectors with the best `K` and `λ`. Errors are measured against the exact `E[X|m] = x_e / (d+1)` and reported as `R^2 / R^2_Bayes` |
| Circuits per point | 8 (`N = 4`, 8 values of `p`), 2 (`N = 6`, `p ≤ 0.16` Haar, `0.08, 0.16, 0.3` Clifford) |

## Results

Figures in `figures/`; raw runs (13 MB) in the project files, folder
`j-recovery-481/runs/`. Medians over circuits, bands from the 25th to the 75th
percentile.

### 1. Eigenvectors and eigenvalues (`recovery_N4.png`, `recovery_N6.png`)

- **Haar, `N = 4`.** The top-`K_99` eigenspace is learned (overlap > 0.9) at
  `S ≈ 2^18` for `p ≤ 0.08`, `2^19-2^20` at `p = 0.12`. At `S = 2^20` the J-weighted
  mode recovery is 0.99, 0.98, 0.96, 0.90, 0.81, 0.78, 0.73, 0.37 for
  `p = 0.04 ... 0.4`. Larger `p` means longer records that repeat less.
- **Per-mode cost.** The training size at which mode `k` is half recovered follows
  `S_{1/2} ∝ λ_k^{-α}`, `α = 1.09, 1.08, 0.94` for `p = 0.04, 0.08, 0.12` (82 to
  318 modes). At larger `p`, many modes are not recovered by `S = 2^20`, and the
  fit is biased by this censoring (`α = 0.5-0.7`). It is the same `1/λ_k` law as
  the model-based readout (`S_k ∝ λ_k^{-α}`, `α ≈ 1.0-1.15`), with a much larger
  prefactor.
- **Clifford, `N = 4`.** `J` is a projector on the group of effects (all
  eigenvalues 1), so the whole support is learned at once: 90 % of it at
  `S ≈ 2^15.4` for every `p ≤ 0.16`. The learned rank (`λ̂ > 1/2`) overestimates the
  rank at small `S` (noise eigenvalues) and reaches the exact rank at
  `S ≈ 2^14-2^18`.
- **`N = 6`.** Within `S ≤ 2^18`, the eigenvectors are not learned except in part
  for Clifford `p = 0.08` (overlap 0.43) and Haar `p = 0.04` (J-weighted recovery
  0.14). `Tr J` itself is learned (within 10 %) at `S ≈ 2^14-2^17` for the circuits
  with short records.

### 2. The real cost (`cost_vs_entropy.png`, `cost.json`)

For each circuit, `S_90` is the training size from which a quantity stays above
90 %. Plotted against `2^{H_2}` of the record:

- **`Tr J`**: flat at `≈ 2^12` (`N = 4`) up to `2^{H_2} ≈ 2^8`, then grows about
  like `2^{H_2}`; `≈ 2^16-2^17` at `N = 6` for the same entropies.
- **Modes**: flat at `≈ 2^15.4` (Clifford) and `2^17-2^18` (Haar) at `N = 4`, then
  growing with `2^{H_2}` (Clifford reaches `2^19` at `2^{H_2} ≈ 2^18`; most Haar
  circuits beyond `2^{H_2} ≈ 2^12` are not learned by `2^20`).
- **Readouts at 90 % of the bound**: the projected readout costs the same as the
  modes in Clifford, 2.6 to more than 8 times less than the one-hot readout; in Haar
  the two are close.

Reading: the cost of model-free reconstruction is `S ≈ max(A_N, B 2^{H_2})`. The
floor `A_N` is fixed by the dimension: from `N = 4` to `N = 6` it grows from `2^12`
to `2^16-2^17` for `Tr J` (Haar), and from `2^15-2^17` to more than `2^18` for the
modes. The second term is the coverage of the records. Both are exponential. For comparison, the
model-based readout of the trainable-readout study (fit of the gates, Haar,
`N = 4`) reaches a top-10 overlap of 0.96 at `S = 2^14` and `p = 0.16`, where a
pair estimate gives about 0.4: learning the circuit is two to three orders of magnitude
cheaper than learning `J` directly.

### 3. Projection on the support (`readout_N4.png`, `readout_N6.png`)

- **Error outside the support.** The share of the one-hot error outside the exact
  support of `J` grows with `S`: at `S = 2^20`, 0.88, 0.83, 0.72, 0.38 (Haar,
  `p = 0.04 ... 0.16`) and 0.98, 0.92, 0.92, 0.73 (Clifford). At small `S` the
  error is dominated by records not yet seen, which lie in the support.
- **Projection learned from the data.** Clifford: at `S = 2^16`, `R^2 / R^2_Bayes`
  goes from 0.63 to 0.91 (`p = 0.08`) and from 0.28 to 0.84 (`p = 0.16`); at
  `S = 2^20`, `p = 0.2`: 0.18 to 0.81. Haar: at `S = 2^20`, 0.54 to 0.76
  (`p = 0.16`), 0.24 to 0.42 (`p = 0.2`); no gain at `p ≤ 0.08`, where the learned
  eigenvectors are not yet good enough when the readout needs them.
  At `N = 6`, Clifford `p = 0.08`, `S = 2^18`: 0.03 to 0.30.
- **Oracle.** The projection on the exact eigenvectors gives 0.98 at `S = 2^16`
  (Haar `p = 0.04-0.08`) and 0.75 at `S = 2^18` for Haar `N = 6`, `p = 0.04`
  (one-hot: 0.08). Knowing the support is worth a lot; learning it costs as much as
  learning the eigenvectors.

## Limits

- Model-free learner only (pair estimator). The model-based learner is in the
  trainable-readout study (`N = 4`, 1 to 8 circuits per point).
- Exact spectra up to `N = 6`; at `N = 6` only 2 circuits per point and
  `S ≤ 2^18`, so the `N = 6` costs are lower bounds.
- `S_90` and `S_{1/2}` are censored at the largest `S`; the fits of `α` use only
  `p ≤ 0.12`.
- Born-sampled `J` (long records) has a sampling floor, reported in the runs
  (`exact.floor`).

## Reproduce

```bash
uv run python experiments/j_recovery/run.py --n 4 --gate haar \
    --p 0.04 0.08 0.12 0.16 0.2 0.25 0.3 0.4 --seeds 0 1 2 3 4 5 6 7 \
    --s-min 8 --s-max 20 --max-records 65536 --out runs/N4
uv run python experiments/j_recovery/run.py --n 6 --gate haar --p 0.04 0.08 0.12 0.16 \
    --seeds 0 1 --s-min 8 --s-max 18 --max-records 4096 --records 6000 --out runs/N6
# same with --gate clifford
uv run python experiments/j_recovery/analyse.py --runs runs --out figures --n 4 6
```

One `N = 4` circuit takes 1 to 4 minutes on one core, one `N = 6` circuit 10 to
20 minutes and about 3 GB of memory.
