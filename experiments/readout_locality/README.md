# Locality of the readout: `E_readout(k)` against `p` and `k` (issue #386)

The population budget of #360 is `1 = E_circuit + E_readout(k) + R²_pop(k)`
(`K = ∞`, `λ → 0+`). `E_readout(k) = ‖(Π_C − Π_C^(k)) β‖²_W / ‖β‖²_W` is the
part of the target that the circuit transmits but that a ridge on the parities
of at most `k` record bits cannot read. For dense random targets it is crushed
by `E_circuit` (below 0.003 for Clifford at `N = 12`, #360). This study
therefore uses the **relative readout error**

    ε(k) = E_readout(k) / (1 − E_circuit) = 1 − R²(k) / R²(∞),

the fraction of the transmitted information that the k-local decoder misses,
for every `k`. The French legends of the figures are in
[`legendes.md`](legendes.md).

## Experiment overview

| | |
| --- | --- |
| Library | `QELM.evaluation.readout_locality` (new), uses `clifford_ridge` (#337) |
| Scripts | `run.py` (Clifford, exact `w(g)`), `haar.py` (Haar and Clifford, `N = 4`), `plot.py`, launcher `run.sh` |
| Clifford | Periodic brickwork of #337, final `Z` readout, `T = 2N`. N = 6 and 8: 400 circuits; N = 10: 300; N = 12: 100. 17 values of `p` in `[0, 0.5]`. Gates and mask numbers `u` are drawn once per circuit, with nested masks `u < p` |
| Depth control | `N = 8`: `T = N, 4N, 8N`; `N = 10`: `T = N, 4N`. 200 circuits each |
| Haar | Open brickwork of `fourier_framework`, `N = 4`, `T = 8`, XZ inputs. 48 circuits, 8 values of `p`, `k = 1 .. 4`. Haar and Clifford gates on the same masks |
| Priors | flat (equal power per visible string) and iid (`w_a = 2^{-|a|}`), as in #360 |
| Cost | Clifford about 1 h 15 on 4 cores (`N = 12` dominates, about 5 s per circuit and `p`); Haar about 1 h |

## Method: the minimal parity weight `w(g)`

In the Clifford QELM, the mean of the parity `∏_{j∈S} (−1)^{m_j}` is
`Tr[ρ O_S]`, where `O_S` is one Pauli string or zero. Two facts make this
**linear over GF(2)** in the indicator vector of `S`, and the tests check both
against `parity_strings`:

- Without dephasing, the back-propagated string of `S` is the sum `B S` of the
  strings of its bits.
- `O_S` survives iff, at every mid-circuit measurement `(t, k)`, the string of
  the later bits of `S` commutes with `Z_k`. That is one linear constraint
  per measurement, written `A S = 0`.

So the effect group is `G = B ker A`. Each `g ∈ G` has a minimal parity weight
`w(g) = min{|S| : A S = 0, B S = g}`, and `g` is read by the `k`-parity ridge
iff `w(g) ≤ k`. Hence:

- flat prior: `ε(k)` is the fraction of the visible strings of `G` with `w > k`;
- iid prior: the same fraction, with each string weighted by `2^{-|g|}`.

`min_parity_weights` computes `w` exactly for all `4^N` strings by dynamic
programming backwards in time. The table `D[o]` holds the fewest bits of an
alive set of later bits whose string is `o`. The steps are:

- the final readout seeds `D[z] = |z|`;
- a measurement drops the strings with `x_k = 1`, then relaxes
  `D[o] ← min(D[o], D[o Z_k] + 1)`;
- a gate permutes the table.

The cost is `O((n_mid + NT) 4^N)`, with no record or set listed. Brute force
over `ker A` (`N = 4, 6`) and `r2_budget.clifford_masks` (`k ≤ 3`) agree
exactly.

For Haar there is no `w`. `haar.py` uses traces instead: for an isotropic
target, `E[ε(k)] = (rank Π_C − rank Π_C^(k)) / rank Π_C`. For the iid prior,
it uses `Σ_a w_a [·]_aa` in place of the ranks.

## Results

![profile](figures/readout_profile.png)
![vs p](figures/readout_vs_p.png)
![mean weight](figures/mean_weight.png)
![depth](figures/depth.png)
![Haar vs Clifford](figures/haar_vs_clifford.png)

- **`p = 0`.** `w(g)` is the number of `Z` factors of the preimage of `g`,
  binomial with mean `N/2`. The profile `ε(k)` is a sharp step at `k ≈ N/2`.
- **`ε(k)` at fixed small `k` is close to 1 and rises with `N` at every `p`**
  (flat, `k = 3`: 0.40 at `N = 6` and 0.81 at `N = 12`, `p = 0.5`). A decoder
  with fixed `k` reads a vanishing share of `G`. The relevant scale is
  `k ∝ N` or more.
- **The mean weight `⟨w⟩` is non-monotonic in `p`, with a maximum near
  `p_c`.** Peak of `⟨w⟩` at `T = 2N` (bootstrap over circuits):

  | N | p_max | ⟨w⟩ at max | ⟨w⟩/N |
  | --- | --- | --- | --- |
  | 6 | 0.18 ± 0.05 | 5.14 | 0.86 |
  | 8 | 0.165 ± 0.006 | 8.21 | 1.03 |
  | 10 | 0.152 ± 0.005 | 12.2 | 1.22 |
  | 12 | 0.141 ± 0.007 | 16.6 | 1.39 |

  The peak height grows faster than `N`: the local exponent
  `d ln⟨w⟩ / d ln N` is between 1.6 and 1.85 for `0.07 ≤ p ≤ 0.17`, and
  between 0.7 and 1 at `p ≥ 0.35`. `p_max` drifts down with `N`. At these
  sizes it is not a converged estimate of `p_c`.
- **The two phases differ in how `w` depends on the support and on the
  depth.**
  - At `p ≤ 0.2`, `⟨w | |g|⟩` saturates at `|g| ≈ 4` to a value set by the
    system: a string of support 4 costs as many bits as one of support `N`.
    `⟨w⟩` grows with `T` at fixed `N` (`N = 8`, `p = 0.1`: 5.6, 7.7, 11.2 and
    16.3 for `T = N, 2N, 4N, 8N`). Reading an input operator requires
    cancelling the dephasing of the measurements along its history, so the
    cost scales with the number of mid-circuit bits on the way.
  - At `p ≥ 0.3`, `⟨w | |g|⟩` grows steadily with `|g|` (local reading).
    `⟨w⟩` does not depend on `T` (`N = 8`, `p = 0.3`: 6.7, 6.9 and 6.9 for
    `T = 2N, 4N, 8N`): the information is read from the early bits near each
    site.

  The peak at fixed `T = 2N` sits between the two regimes. Its downward
  drift with `N` is consistent with `T = 2N` growing with `N`: the `T`
  dependence is strongest at small `p`.
- **Fluctuations over circuits.** The standard deviation of `⟨w⟩/N` over
  circuits is largest at `p = 0.35, 0.3, 0.275, 0.2` for `N = 6, 8, 10, 12`.
  It moves towards `p_c` as `N` grows.
- **Crossings.** Some `ε(k = αN)` curves cross between consecutive `N`, but
  the crossings drift and have not converged. For example, iid prior,
  `k = N`: 0.30 (6/8), 0.24 (8/10), 0.18 (10/12). No (`p_c`, `ν`) is claimed
  from them.
- **Haar, `N = 4`.** The Haar span saturates fast in `k`: `ε(3) ≤ 0.15` and
  `ε(4) ≤ 0.03` at every `p`. Clifford on the same masks has
  `ε(3)` between 0.2 and 0.36.
  One Haar parity spans many Pauli modes, while one Clifford parity is one
  string. `ε(1)` and `ε(2)` are non-monotonic for both, with a maximum at
  `p ≈ 0.1–0.15`. For Haar, `ε(2)` falls from 0.51 (`p = 0.1`) to 0.03
  (`p = 0.5`).

**Reading.** `E_readout(k)` is not small because the circuit hides
information, but because the information it transmits is non-local in the
record. In the volume-law phase, `w` grows with the system and with the
depth: about `N^{1.7}` at `T = 2N`. In the area-law phase it is set by the
support of the target and does not depend on `T`. The order needed by a
linear decoder, `k_{1/2} ≈ median w`, is thus a readout-side signature of the
transition. It needs larger `N`, or a `T`-independent definition (for
example `∂⟨w⟩/∂T`), before an FSS estimate of `p_c` can be made.

## Tests (`tests/test_readout_locality.py`)

- `A`, `B` reproduce `parity_strings` (aliveness and string) on 2000 random
  sets.
- The DP equals brute force over `ker A` (`N = 4, 6`).
- `G` and `D_k` from the DP equal `clifford_masks` for `k = 1, 2, 3`.
- `relative_readout` equals `E_readout / (1 − E_circuit)` from
  `counting_budget` (flat and iid).
- At `p = 0` the weights are binomial.
- `nullspace_gf2` is checked.
- `run.py` is reproducible with the seed, and `haar.py` passes a smoke test.

## Run

    experiments/readout_locality/run.sh
    uv run python experiments/readout_locality/haar.py --n 4 --circuits 48 --k-max 4 \
        --p 0 0.05 0.1 0.15 0.2 0.3 0.4 0.5
    uv run python experiments/readout_locality/plot.py

`figures/summary.json` holds every curve drawn. The `.npz` files are in
`outputs/`, which is not tracked.

---

# Order 1 against order 2 across the transition (issue #394)

Question: with a ridge restricted to the parities of at most 2 record bits,
does the transition show up as `E_readout(2)` switching from about 1
(volume law) to about 0 (area law), smoothly for Haar and in a binary way
for Clifford, with an FSS collapse? And do the flat and iid priors give
opposite trends of `R²(∞)` in `p`? French legends:
[`legendes_order2.md`](legendes_order2.md).

## What is computed

| | |
| --- | --- |
| Library | `QELM.evaluation.low_order_readout` (new) |
| Scripts | `order2.py` (Haar and Clifford, same masks), `plot_order2.py`; Clifford `N = 6 .. 12` reuses `run.py` |
| Clifford, exact | periodic brickwork of #337, `T = 2N`, 17 values of `p`; 400, 400, 300 and 100 circuits at `N = 6, 8, 10, 12`. From the `w(g)` histograms: `R²(k)` = share of the visible strings with `w ≤ k` (flat: `/(3^N − 1)`; iid: weight `2^{-|g|}`, `/(2^N − 1)`); `R²(∞)` = share of `G` |
| Haar and Clifford | open brickwork of `fourier_framework`, `T = 2N`, 9 values of `p`, Haar and Clifford gates on the same nested masks. `N = 4`: 128 circuits; `N = 6`: 48. Spans of the parities of 1 bit, of at most 2 bits, and of the full record (`effect_basis`) |
| Budget | population limit of #360: `1 = E_circuit + E_readout(k) + R²(k)`, averaged over targets by trace formulas (flat: ranks, iid: `Σ_a w_a [Π]_aa`) |
| Cost | Clifford about 1 h 15 on 3 cores (`N = 12`: 67 min); Haar `N = 4`: 2 min; `N = 6`: about 45 min on 1 core |

`low_order_readout.parity_rows` evolves every parity operator backwards in
the real Pauli basis. A measured bit kills the `X`, `Y` components of its
site and, if the bit is in `S`, swaps the `I` and `Z` components; a gate is
its `16 × 16` transfer matrix. This is `m 4^N` per gate instead of the
`m 8^N` dense `einsum` of `r2_budget.parity_operator_rows`: 2 s instead of
more than 10 minutes for one `N = 6` circuit. The tests check it entry by
entry against the dense evolution and against the Walsh operators of the
listed records. Run Haar with `OMP_NUM_THREADS=1`: the BLAS threads of
parallel workers otherwise slow it down by a factor of about 30.

## Results

![vs p](figures/order2_vs_p.png)
![budget Clifford](figures/order2_budget_clifford.png)
![budget Haar](figures/order2_budget_haar.png)
![local](figures/order2_local.png)
![priors](figures/r2_priors.png)
![single strings](figures/order2_single_strings.png)

Values below are `ε(k) = E_readout(k) / (1 − E_circuit)`, the share of the
transmitted information that the order-`k` ridge misses (flat prior unless
stated).

**Clifford: the order-2 readout stays blind in both phases.**

| N | ε(2), p = 0.05 | ε(2), p = 0.15 | ε(2), p = 0.5 | ε(2) iid, p = 0.5 |
| --- | --- | --- | --- | --- |
| 6 | 0.82 | 0.81 | 0.63 | 0.46 |
| 8 | 0.93 | 0.90 | 0.78 | 0.55 |
| 10 | 0.98 | 0.94 | 0.89 | 0.66 |
| 12 | 0.99 | 0.97 | 0.94 | 0.72 |

`ε(2)` decreases slowly with `p` but rises with `N` at every `p`, also deep in
the area-law phase. The absolute `E_readout(2)` is tiny (below 0.002 at
`N = 10`) only because `E_circuit` is close to 1 for dense targets: `R²(∞)`
is `3 × 10^{-4}` to `6 × 10^{-4}` (flat) at `N = 12`. For targets of support
1, `ε(2)` lies between 0.16 and 0.5 for `p ≥ 0.05`, with no trend in `N`
above `p_c` (0.23 to 0.26 at `p = 0.5`): most surviving single-site strings
are read at order 2, but not all.

**Haar: the order-2 readout catches up at large `p`, but less as `N` grows.**

| N | ε(2), p = 0.05 | ε(2), p = 0.15 | ε(2), p = 0.3 | ε(2), p = 0.5 |
| --- | --- | --- | --- | --- |
| 4 | 0.58 | 0.46 | 0.13 | 0.05 |
| 6 | 0.90 | 0.78 | 0.41 | 0.17 |

The order-2 share `(R²(2) − R²(1)) / R²(∞)` is smallest at `p = 0.05`
(0.30 and 0.09 at `N = 4, 6`) and saturates at 0.6 to 0.7 for `p ≥ 0.3`. The
rise is smooth and its midpoint moves from `p ≈ 0.17` (`N = 4`) to
`p ≈ 0.24` (`N = 6`), away from `p_c ≈ 0.17`.

**Single targets.** For a target that is one Pauli string `a`, the order-2
`R²` is `[Π₂]_aa`. For Clifford it is exactly 0 or 1 (all strings, every
`p`). For Haar at `N = 4` it lies strictly between 0.02 and 0.98 for 89 to
99 % of the strings.

**Priors.** `R²(∞)` grows with `p` for both priors in Clifford (flat,
`N = 10`: 0.0010 at `p = 0`, 0.0020 at `p = 0.5`; iid: 0.0010 to 0.0084).
In Haar it rises steeply from `p = 0` (0.09 at `N = 6`) to a maximum at
`p ≈ 0.1–0.2` (0.87 at `N = 4`, 0.93 at `N = 6`), then decreases (0.44 at `p = 0.5`), with the same
shape for both priors. The mid-circuit bits are part of the record: more
measurements add readout channels, which a cut through the circuit alone
does not count.

## Verdict on the claims of the issue

| Claim | Verdict |
| --- | --- |
| `E_readout(2)` large in the volume-law phase | **Confirmed** (Haar `ε(2)` 0.9 at `N = 6`; Clifford above 0.8) |
| `E_readout(2) → 0` in the area-law phase | **Not confirmed.** Clifford: `ε(2)` grows with `N` (0.94 at `N = 12`, `p = 0.5`). Haar: small at `N = 4` (0.05) but three times larger at `N = 6` (0.17). The absolute value is small only where `E_circuit ≈ 1` |
| Order-2 capacity switches on at `p_c` | **Not confirmed.** Haar: smooth rise whose midpoint moves to larger `p` with `N`. Clifford: order-2 share 0.01 to 0.2, decreasing with `N` (flat) |
| Haar smooth, Clifford binary | **Per string target only:** `[Π₂]_aa ∈ {0, 1}` for Clifford, continuous for Haar. Averaged over targets and circuits, both curves are smooth in `p` |
| FSS collapse with the MIPT exponents | **Not testable / not seen.** Haar has two sizes; the Clifford `ε(2)` curves do not cross |
| `R²_flat(∞)` decreases with `p`, → 0 above `p_c` | **Not confirmed.** Clifford: increases with `p`. Haar: increases up to `p ≈ 0.1–0.2`, then decreases, also for iid |
| `R²_iid(∞)` increases with `p` | **Clifford: yes**, smoothly, no feature at `p_c`. **Haar: no**, same shape as flat |

## Tests (`tests/test_low_order_readout.py`)

- `parity_rows` equals `r2_budget.parity_operator_rows` (Haar and Clifford,
  3 seeds) and the Walsh operators of the listed records.
- The trace formulas equal the mean budget of 40 000 sampled targets of
  `recursive_budget` (flat and iid, Haar and Clifford).
- The budget sums to 1, spans are nested (`k = 1 ⊂ k = 2 ⊂ full`).
- `projector_diagonal` is 0 or 1 for Clifford, not for Haar.
- `order2.py` is reproducible with the seed.

## Run

    uv run python experiments/readout_locality/run.py --n 12 --circuits 100   # and N = 6, 8, 10 (run.sh)
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/order2.py --n 4 --circuits 128 --workers 1
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/order2.py --n 6 --circuits 48 --workers 1
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/plot_order2.py

`figures/summary_order2.json` holds every curve drawn.

---

# Order 2 resolved in the distance of the pairs (issue #396)

Question: keep `k ≤ 2`, but sort the pairs `s_b s_c` by the spatial
distance `ℓ` of their sites (the scalable on-chip readout, `O(N r_cut)`
features). (A) Does the information of the pairs at distance `ℓ`, `C(ℓ, p)`,
decay as `exp(−ℓ/ξ(p))` above `p_c` with `ξ` diverging at `p_c`, and as a
power law at `p_c`? (B) Does `R²(r_cut)` saturate at `r_cut ≈ 1–2` in the
area-law phase and keep rising to `N/2` in the volume-law phase? French
legends: [`legendes_distance.md`](legendes_distance.md).

## What is computed

| | |
| --- | --- |
| Library | `QELM.evaluation.pair_distance` (new) |
| Scripts | `distance.py`, `plot_distance.py` |
| Features | all single bits, plus pairs at distance `= ℓ` (shell) or `≤ r` (cut). Distance: periodic ring for Clifford (#337), open chain for Haar (`fourier_framework`). Time is ignored: two bits of the same site at different times have `ℓ = 0` |
| Records | full record (mid-circuit bits and final readout), or final readout alone (`N` bits) |
| Clifford | exact string counting; the circuits of `run.py` (400, 400, 300, 100 at `N = 6 .. 12`), 17 values of `p`; full-record term at `N = 12` read from `locality_N12.npz` (same circuits) |
| Haar | the circuits of `order2.py` (128 at `N = 4`, 48 at `N = 6`), 9 values of `p` |
| Observables | `C(ℓ, p) = [R²(shell ℓ) − R²(singles)] / R²(∞)`; `R²(cut r) / R²(∞)`; exponential and power-law fits of `C` over `ℓ ≥ 1`; `r_90`, the cut-off reaching 90 % of the gain of all pairs. iid prior in the figures (flat in the summary) |
| Cost | Clifford about 11 min (`N = 10` dominates through the `4^N` DP); Haar `N = 6` about 40 min on 2 cores |

## Results

![shells](figures/distance_shells.png)
![cut](figures/distance_cut.png)
![scales](figures/distance_scales.png)

**Clifford, full record.** `C(ℓ)` decreases with `ℓ` at every `p > 0`, and an
exponential fits slightly better than a power law (fit `R²` 0.9–0.98 against
0.8–0.94, on 3 to 6 points). But the decay length does not behave like a
correlation length of the area-law phase: above `p_c` it grows with the
system, `ξ(p = 0.5) = 1.3, 1.9, 2.4, 2.8` at `N = 6, 8, 10, 12`, and it shows
no peak at `p_c`. The cut-off curves rise up to `r = N/2` at every `p`; their
90 % radius is `r_90 ≈ 2.0, 2.8, 3.6, 4.5`, about `0.37 N`, and almost
independent of `p` for `p ≥ 0.1`.

**Clifford, final readout alone.** For `p ≥ 0.1` (`N = 6`) or `p ≥ 0.05`
(`N ≥ 8`), fewer than a quarter of the circuits transmit anything through
the final bits: with `T = 2N` the measurements purify the final state, and
the input survives only in the mid-circuit bits. No profile can be measured
there.

**Haar, full record.** Here `p` matters: `r_90` falls from 2.4 to 1.0
(`N = 4`) and from 3.7 to 1.9 (`N = 6`) between `p = 0` and `0.5`, so pairs
of short range become enough at large `p`. But `r_90` still grows with `N` at
`p = 0.5` (1.0 to 1.9), and `ξ` from the shells *increases* with `p`
(2.5 to 4.3 at `N = 6`), the opposite of a shrinking correlation length.
With two sizes, no divergence or exponent can be extracted.

**Haar, final readout alone.** Nearly independent of `p`: `R²_flat(∞)` is
`(2^N − 1)/(3^N − 1)` at every `p` (0.188 and 0.087), because the
mid-circuit measurements only dephase and a generic span of the `2^N` final
parities keeps its dimension. The flat prior then counts dimensions; iid
moves by 10 %.

## Verdict on the claims of the issue

| Claim | Verdict |
| --- | --- |
| A: `C(ℓ) ~ exp(−ℓ/ξ)` above `p_c` | **Partly.** An exponential fits a little better than a power law, at every `p`, not only above `p_c`. With `ℓ ≤ N/2 ≤ 6` the two forms are hard to tell apart |
| A: `ξ(p)` diverges at `p_c` | **Not seen.** Clifford: no peak, and `ξ` grows with `N` deep in the area-law phase. Haar: `ξ` grows with `p` |
| A: power law at `p_c` | **Not seen.** No change of the fit quality at `p_c` |
| A: small short-range signal in the volume-law phase | **Partly.** `C` is smallest at small `p` (except `p = 0`), but at every `ℓ`, not only at short range |
| B: saturation at `r_cut ≈ 1–2` in the area-law phase | **Not confirmed.** Clifford: `r_90 ≈ 0.37 N` at every `p`. Haar: `r_90` decreases with `p` (1.0 at `N = 4`, `p = 0.5`) but grows with `N` |
| B: keeps rising to `N/2` in the volume-law phase | **Yes**, but so it does above `p_c` in Clifford |
| B: the elbow traces the phase boundary | **Not seen**: no feature of `r_90(p)` at `p_c` |

## Tests (`tests/test_pair_distance.py`)

- Distances on a ring and a chain.
- Clifford: singles and all pairs give exactly the strings with `w ≤ 1` and
  `w ≤ 2` of the DP of #386, the full term is `G`, the largest cut keeps
  every pair, cuts are nested and above the shells.
- Clifford: the alive pairs and their strings equal `parity_strings` (300
  random pairs).
- Final readout alone: `2^N` strings without measurement.
- Haar: shell/cut spans agree with `low_order_readout` and `effect_basis`.
- `distance.py` is reproducible with the seed (both families).

## Run

    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/distance.py --family clifford --n 10 --circuits 300
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/distance.py --family clifford --n 12 --circuits 100 --no-full
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/distance.py --family haar --n 6 --circuits 48
    uv run python experiments/readout_locality/plot_distance.py

(`N = 6, 8` Clifford with 400 circuits, `N = 4` Haar with 128.)
`figures/summary_distance.json` holds every curve and fit.

# Confined targets in the measurement basis (issue #397)

Question: keep the strict order-`≤ 2` linear readout, but give it a target
suited to it: one input string, local and diagonal in the measurement basis,
`Z_i` or `Z_i Z_{i+1}`. How much of it is transmitted, how much does order 2
read, and how far apart must the pairs be? French legends:
[`legendes_targets.md`](legendes_targets.md).

A target equal to the parity of two *recorded* bits is itself an order-2
feature (`R²(2) = 1` by construction); the input string `Z_i Z_{i+1}` is the
non-trivial version studied here. For a single-string target `R² = [Π]_aa`,
independent of the prior.

## What is computed

| | |
| --- | --- |
| Library | `pair_distance.clifford_targets`, `in_effect_group`, `dense_targets`, `z_targets` |
| Scripts | `targets.py`, `plot_targets.py` |
| Clifford | exact 0/1 per circuit by GF(2) membership (no `4^N` DP), circuits of `run.py`, 2000 circuits at `N = 6, 8, 10, 12, 14, 16, 20`, 17 values of `p`, periodic distance |
| Haar | `[Π]_aa` from the Pauli-basis backward evolution, circuits of `order2.py` (128 at `N = 4`, 48 at `N = 6`), open distance |
| Columns | full record, order 1, order 2, cut `r = 0 .. l_max`; full record and final readout alone |
| Cost | Clifford `N = 20`: 5 min for 2000 circuits; Haar `N = 6`: 20 min on 3 cores |

## Results

![clifford](figures/targets_clifford.png)
![haar](figures/targets_haar.png)
![cut](figures/targets_cut.png)

**Clifford.** `R²(2)` is independent of `N` from 6 to 20 at every `p`: the
order-2 readout of a local target is local. `R²(∞)` decreases with `N` below
`p_c` and converges (`N = 12` to 20 overlap), with no crossing. Above
`p ≈ 0.25`, `R²(2)/R²(∞) ≈ 0.6–0.75` for every `N`; below `p_c` it rises
towards 1 with `N` (0.96 at `N = 20`, `p = 0.05`). Pairs at distance 1 give
89–98 % of the gain of all pairs, distance 2 gives 97–100 %. But the absolute
level is low, `R²(∞) ≤ 0.17` (`Z_i`) and `≤ 0.10` (`Z_i Z_{i+1}`), and the
final readout alone transmits nothing for `p ≥ 0.05`.

The cap comes from the first gate layer, which acts before the first
measurements in #337: a random two-qubit Clifford maps `Z_i` to one of 15
strings, 3 of them diagonal (`3/15 = 0.2`). At `N = 12`, `T = 1` gives
`R²(∞) = R²(2) = 0.206` at every `p`; `T = 2, 4, 8, 24` give 0.107, 0.035,
0.004, 0.000 at `p = 0` and 0.17 at `p = 0.5`. The bottleneck is
`E_circuit`, not the readout.

**Haar.** The local target is almost fully transmitted: `R²(∞) = 0.95–0.98`
(`Z_i`) and `0.90–0.97` (`Z_i Z_{i+1}`) at `p = 0.1–0.15`, decreasing slowly
to 0.79 and 0.68 at `p = 0.5` (`N = 6`). The share read at order 2 grows with
`p`: 0.73, 0.93, 0.98 at `p = 0.15, 0.3, 0.5` for `Z_i` (`N = 6`); it drops a
little from `N = 4` to 6 below `p ≈ 0.3` and not above. The best absolute
`R²(2)` is at `p ≈ 0.3`: 0.86 (`Z_i`) and 0.76 (`Z_i Z_{i+1}`) at `N = 6`,
against 0.89 and 0.79 at `N = 4`. Pairs at distance `≤ 1` give 60–98 % of
the gain of all pairs (more at large `p`).

## Tests (`tests/test_pair_distance.py`)

- `z_targets` and `code_index` on small cases.
- Clifford: in `G`, order 1 and order 2 equal `w < ∞`, `w ≤ 1`, `w ≤ 2` of
  the DP of #386; cuts are nested and the largest is order 2.
- `in_effect_group` equals membership in the span of `span_keys`.
- Haar: order 2 equals `projector_diagonal` of all pairs, for both records.
- `targets.py` is reproducible (both families).

## Run

    for n in 6 8 10 12 14 16 20; do
        OMP_NUM_THREADS=1 uv run python experiments/readout_locality/targets.py --family clifford --n $n --circuits 2000
    done
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/targets.py --family haar --n 6 --circuits 48
    uv run python experiments/readout_locality/plot_targets.py

(`N = 4` Haar with 128 circuits; depth test with `--depth T --n 12
--circuits 1000`.) `figures/summary_targets.json` holds every curve.

# Minimal readout order to learn an injected qubit (issue #398)

Question: without final readout, is there a learnability transition visible
to a QELM of fixed order `k`? Protocol (QELM analogue of the Gullans–Huse
local probe), on the periodic Clifford brickwork:
- `t0 = 2N` monitored layers reach the steady state;
- a fresh input qubit then replaces site 0;
- the record is the mid-circuit bits of `T = 3N` layers.

The target is a Pauli of the injected qubit. `k*` is the fewest record bits
whose parity reveals one of them, computed exactly. French legends:
[`legendes_injection.md`](legendes_injection.md).

| | |
| --- | --- |
| Library | `QELM.evaluation.injected_qubit` (`injection_maps`, `min_order`): the DP of #386 extended to the injection (walk down to `t0`, keep the strings with `Q` on the injected site, drop that component, walk down to `t = 0` where the old-qubit string must be `I`) |
| Scripts | `injection.py`, `plot_injection.py` |
| Runs | 2000 circuits at `N = 6, 8`, 600 at `N = 10`, 160 at `N = 12` (`N = 12`: 90 min on 4 cores) |

![orders](figures/injection_orders.png)
![kstar](figures/injection_kstar.png)

**Result: no transition at fixed order.** For every `k ≤ 6`, `P(k* ≤ k)` is
independent of `N` and smooth in `p`. Only the full record (`k = ∞`) grows
with `N` above `p ≈ 0.13`. In the area-law phase, the information learned
late requires a parity over a number of bits that grows with `N`: at
`p = 0.25` the cumulative curve keeps rising up to `k ≈ 20`, and `⟨k*⟩` of
the learnable cases grows from 3.8 to 6.9 between `N = 6` and 12 at `p = 0.3`.
A fixed-order QELM reads only the part learned right after the injection,
which is `N`-independent. The order needed to see the transition must
therefore grow with the system size.

Tests (`tests/test_injected_qubit.py`):
- `min_order` matches brute-force enumeration of the alive sets;
- `k* < ∞`, `≤ 1` and `≤ 2` match GF(2) membership and alive pairs;
- a circuit without measurement learns nothing;
- `injection.py` is reproducible.

# Learnability transition of the QELM `R²(∞)` (mid-circuit record only)

Same circuit as #346 (periodic Clifford brickwork, `Z` measurements,
`T = 2N`), but read through the QELM: record = mid-circuit bits only,
population `R²` of the full record with the flat prior on all `4^N − 1` Pauli
strings. In Clifford `R²_flat(∞) = (|G_mid| − 1)/(4^N − 1)` with
`dim G_mid = rank[B; A] − rank A` over GF(2), and the order parameter is the
number of input bits the QELM cannot learn,

    Δ = N − log2[1 + (4^N − 1) R²_flat(∞)] = N − dim G_mid,

the entropy left in the system started from `I/2^N` (Gullans–Huse
purification), here as a learnability of the input.

![learnability](figures/learnability_transition.png)

`N = 16, 32, 64, 128` (2000, 1000, 400, 100 circuits), 23 values of `p`. The
curves cross and collapse at `p_c = 0.1616 ± 0.0012`, `ν = 1.32 ± 0.04`
(`Q_min = 2.2`, error bars from the `1.3 Q_min` region), compatible with
Gullans & Huse (`0.1598 ± 0.0005`, `1.30 ± 0.05`). Scripts `learnability.py`
and `plot_learnability.py`; tests in `tests/test_learnability.py`
(`dim G_mid` against the enumerated group).

The same data as a learning efficiency in `[0, 1]`:
`η = R²_flat(∞) / R²_max = (2^(N−Δ) − 1)/(2^N − 1) ≈ 2^(−Δ)`, with
`R²_max = (2^N − 1)/(4^N − 1)` the value reached when the record learns a
full stabilizer group of the input. `η → 0` below `p_c` and `→ 1` above;
the sizes cross and collapse at `p_c = 0.1600 ± 0.0011`, `ν = 1.36 ± 0.04`
(`Q_min = 2.0`; `plot_learnability.py --observable eta`).

![efficiency](figures/learning_efficiency.png)

**Flat against iid prior** (`learnability_priors.py`, `plot_priors.py`,
`N = 8` to 24, listing `G_mid`). With iid weights `3^(−|g|)` on the Pauli
strings, normalized by the single-site `Z` group (`((4/3)^N − 1)/(2^N − 1)`),
`η_iid` falls with `N` at every `p` and its rate `−log2(η_iid)/N` converges
smoothly, with no crossing and no feature at `p_c`. The record of the
area-law phase learns a full group, but of strings of extent `~ξ`, which the
iid weights penalize exponentially. The transition is a property of the
number of learnable strings, which only the flat weights count.

![priors](figures/learning_efficiency_priors.png)

**Haar against Clifford** (`learnability_haar.py`, `plot_learnability_haar.py`,
open brickwork, `N = 3` to 6, same masks for both gate sets; the effect span
of the mid-circuit record is built exactly, cost `~4^N`).

![haar](figures/learnability_haar.png)

- Clifford (open, small `N`) reproduces the periodic picture: `η_flat`
  crosses (near `p ≈ 0.2–0.25` at these sizes), `η_iid` falls with `N`.
- Haar effects do not commute, so their span is not bounded by `2^N`:
  `R²(∞)` is of order 0.1–0.5, not exponentially small. Flat and iid behave
  alike. `R²(∞)` grows with `N` below `p ≈ 0.15` and falls with `N` at large
  `p`, with a maximum that moves from `p ≈ 0.4` (`N = 3`) to `p ≈ 0.2`
  (`N = 6`). The crossing points drift (`p ≈ 0.3` for `N = 3, 4`, `≈ 0.17`
  for `N = 5, 6`), so no `p_c` can be read at these sizes.

**Haar at large `N`** (`learnability_haar_mincut.py`,
`plot_learnability_haar_mincut.py`, same masks, `N = 3` to 128, 400
circuits). For Haar gates the dimension `D` of the effect span depends on
the mask only and is bounded by `2^C`, `C` the minimum cut between the input
and the mid-circuit records (`effect_rank.mincut_bits(masks, final=False)`:
no readout legs, and gates with no record in their future are traced out,
since they contract to the identity). A max-flow gives `C` for any `N`.
Against the exact span at `N = 3` to 6 (same masks), `D = 2^C` on 99% of the
circuits, otherwise `0.75·2^C ≤ D < 2^C`; the mean `R²` is biased up by at
most 1.3%. At `N = 7` (`haar_rank_exact.py`, rank alone, 24
circuits × 12 values of `p`, up to 9 min and 6 GB per task) the exact rank
equals `2^C` on all 288 cases. Beyond, the exact rank is out of reach near
the transition (`N = 8`: `D ≈ 10^4` vectors of size `4^8`). Only the flat prior is accessible this way (iid needs the
projector on the span).

![haar large N](figures/learnability_haar_large_n.png)

- With `δ = (2N − log2 D)/N` the missing bits per qubit,
  `R²_flat(∞) ≈ 2^(−Nδ)` and `η ≈ 2^(N(1−δ))`. At large `N`, `δ(p)`
  converges to a smooth curve, `≈ 0.09` at `p = 0.02` rising linearly to
  `≈ 0.4` at `p = 0.32`: `R²` falls and `η` grows exponentially at every
  `p`, with no crossing and no feature near `p_c`.
- The non-monotonic `R²` at `N ≤ 6` is a finite-depth crossover: the record
  holds `K ≈ 2pN²` bits and fills the `2N` bits of the operator space only
  for `p ≳ 1/N`. The minimum of `δ` sits at `p* ≈ 1.3/N` (inset), which is
  the drifting maximum of `R²` and the drifting crossings of the small sizes.
- `C` is set by the first measurements (each turns a 2-bit operator leg into
  1 bit), not by the bulk of the circuit: without the final readout the Haar
  `R²(∞)` carries no signature of the transition at large `N`.

    for n in 3 4 5 6 7 8 12 16 24 32 48 64 96 128; do
      OMP_NUM_THREADS=1 uv run python experiments/readout_locality/learnability_haar_mincut.py --n $n --out outputs/order2
    done
    OMP_NUM_THREADS=1 uv run python experiments/readout_locality/haar_rank_exact.py --n 7 --circuits 24 --workers 3 \
      --p 0.05 0.08 0.1 0.12 0.14 0.16 0.18 0.2 0.25 0.3 0.4 0.5 --out outputs/order2
    uv run python experiments/readout_locality/plot_learnability_haar_mincut.py --data outputs/order2

**Order infinity against order 2** (`learnability_order2.py`,
`plot_learnability_order2.py`, same circuits, `N = 16` to 128). The order-2
readout reads the distinct strings of the alive singles and pairs, `D_2` of
them, so `η(2) = D_2/(2^N − 1)`. `D_2` grows only like the number of pairs
(`~10^2–10^3`), so `η(2)` falls as `2^(−N)` at every `p` (`4·10^-4`,
`2·10^-8`, `2·10^-17`, `10^-36` at `p = 0.08`) and depends only weakly on `p`.
The learnable bits per site `log2(1 + D_2)/N` halve when `N` doubles, at
every `p`. The transition seen at `k = ∞` does not carry over to `k = 2`.

![order2](figures/learnability_order2.png)
