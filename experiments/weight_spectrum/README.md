# Pauli-weight spectrum of the effect across the MIPT (#392)

Question: is the decomposition of the Fourier weight of the effect by Pauli
weight `k = |a|` a signature of the MIPT? And is the Pauli weight a measure of
locality?

## Setup

Circuit of `pc_nu_no_readout` (#378): periodic brickwork, a Z measurement of
each site with probability p after every half-layer, no final readout, one
reference qubit per site, read at T = 4N. For one circuit and record m,
`rho = E_m / Tr E_m` is the state of the references, `c_a = Tr[rho P_a]`, and

    W = sum_{a != 0} c_a^2 = sum_k W_k,   W_k = sum_{|a| = k} c_a^2,
    Delta = S_2 = N - log2(1 + W).

| Quantity | Definition |
| --- | --- |
| `T(k)` | `E_m[W_k] / d_k`, `d_k = C(N, k) 3^k`: the mean `c_a^2` over the strings of weight k (single-shot R^2 of a weight-k Pauli target, up to `w_a`) |
| `P(k)` | `E[W_k] / E[W]`: where the Fourier weight sits |
| `<k>/N` | `E[sum k W_k] / E[W] / N` |
| `Delta_K` | `N - log2(1 + sum_{k <= K} W_k)`: entropy left when only the orders `k <= K` are kept |
| `k(ell)` | `log2(1 + W_A)` averaged over the intervals A of ell consecutive sites (`= ell - S_2(A)`) |
| `rho(ell)` | `k(ell) - 2 k(ell-1) + k(ell-2)`: Clifford, number of generators of length ell per site in the clipped gauge (Li, Chen & Fisher, PRB 100, 134306 (2019)) |

Two exact bounds: for a pure `rho`, the weight on one site is at most 1, so
`T(1) <= 1/3`; a product state has `W_k = C(N, k)`, `T(k) = 3^-k` and `P(k)`
peaked at `k = N/2`, although it is perfectly local.

`W_k` is exact: Haar from the support-resolved weights
(`no_readout.support_weights`), Clifford by enumerating the `2^r` elements of
the group of the effect (`weight_spectrum.group_weight_spectrum`, N <= 30).
`k(ell)` for Clifford needs only GF(2) ranks, so N goes to 256.

| Run | N | Circuits per p |
| --- | --- | --- |
| Clifford, `W_k` | 8, 12, 16, 20, 24 | 2000 (1000 at N = 24) |
| Haar, `W_k` | 6, 8, 10 | 1000, 1000, 300 |
| Clifford, `k(ell)` | 6 to 12, 16, 24, 32, 64, 128, 256, 512 | 1000 (N <= 32), 500, 300, 300, 200 (N = 512: 23 values of p, T = 4N only); p from 0 to 1 (45 values, 131 at N = 256) |
| Haar, `k(ell)` | 6, 8, 10 | 1000, 1000, 150 (N = 10: 300 at p = 0) |

p in {0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.22,
0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 0.90}; p_c = 0.1606 (Clifford) and 0.168
(Haar) from Delta at T = 4N (#385).

## Results

Numbers from `figures/summary_<model>.json`.

**Spectrum (`spectrum_*.png`).** `T(k)` decreases with k at every p. The
volume-law side has the smallest `T(k)` at all k (the references are mixed);
the area-law side the largest at small k, but `T(1)` stays below 0.2
(ceiling 1/3). At
large p the profile is close to the product-state law `3^-k` at small k. `P(k)`
sits at `k/N ≈ 0.75` (uniform pure state) for p < p_c and moves to
`k/N ≈ 0.6` at p = 0.9: the weight stays extensive in the area-law phase.

**Power law at p_c.** A fit of `log T` on `log k` (1 <= k <= N/2) gives
`eta` = 1.9, 2.9, 3.8, 4.6, 5.4 for N = 8 to 24 (Clifford), with a residual
growing with N; the exponential fit is not better. There is no
size-independent power law of `T(k)`.

**FSS (`fss_*.png`).** `T(1)` does not depend on N (0.054 at p_c, 0.20 at
p = 0.9): no crossing. `<k>/N` grows with N below p ≈ 0.2 (towards 3/4) and
does not depend on N above; the pairwise crossings (0.30, 0.24, 0.17, 0.22 ±
0.05) scatter and are not a clean crossing at p_c. `T(2)/T(1)` falls like 1/N:
only neighbouring pairs survive, a sign of spatial locality.

**Purification (`purification_*.png`).** `Delta_K` decreases smoothly with K.
The share of the purification carried by `k <= 2` grows with p but decreases
with N (0.54 at N = 8, 0.29 at N = 24, p = 0.9): the low orders do not
saturate the purification.

**Locality (`locality_clifford.png`).** The spatial length of the generators
is what the transition confines, not the weight of the operators. At p = 0.9
`P(k)` peaks at `k/N ≈ 0.6` while `rho(ell)` vanishes beyond ell ≈ 3. The mean
length at N = 256 is 15.0 (p = 0.05), 7.9 (p_c), 2.7 (p = 0.25), 1.4
(p = 0.9). At p_c, `rho(ell) ~ ell^-a` on 4 <= ell <= N/4 with
a = 2.04 ± 0.03, 2.07 ± 0.03, 2.05 ± 0.02 (N = 64, 128, 256), the `ell^-2` of
Li, Chen & Fisher. Above p_c, `rho` decays exponentially; below, the tail is
heavier (slope -1.6 at p = 0.05) and the sum of `rho` over ell <= N/2 is the
purified fraction `1 - Delta/N` (0.55 at p = 0.05).

**Correlation length (`lengths_rho.png`, `lengths_xi.png`, from `lengths.py`).**
Lengths are averaged in pairs (ell, ell + 1) to remove the even/odd zigzag of
the brickwork. At p_c, `ell^2 rho(ell)` is flat for 4 <= ell <= N/4 at
N = 64, 128, 256 (beyond N/4 the ring bends it up). Above p_c, a fit of
`log(ell^2 rho) = c - ell / xi` (weighted, from ell >= 4 while the signal is
above 3 sigma, bootstrap errors over circuits) gives xi = 28.9 ± 1.2 (p = 0.18),
12.9 ± 0.4 (0.20), 8.8 ± 0.3 (0.22), 5.3 ± 0.2 (0.25), 3.5 ± 0.1 (0.30) at N = 256; xi does
not depend on N for p >= 0.20 (N = 64 at p = 0.18 has xi > N/2). The fit
`xi ~ (p - p_c)^-nu` gives nu = 1.05 ± 0.03 (statistical only), below the
nu = 1.31 of the collapse of Delta (#385): these points have xi <= 29, far
from p_c, where corrections to scaling are large, and the result depends on
the ansatz `ell^-2 exp(-ell / xi)`. Treat it as an estimate, not a measurement
of nu. The link between `sum_{ell <= r} rho(ell)` and the capacity of a readout
of range r is not tested here.

**Heatmap (`lengths_heatmap.png`).** `rho(ell, p)` at N = 256, linear p
and ell axes, log colour scale, 131 values of p (step 0.01 from 0 to 1, step
0.005 from 0.1 to 0.4), 300 circuits for every p, one row per pair of lengths
(ell, ell + 1), cells below three standard errors left white. Below p_c the generators
reach ell ~ N/2; above p_c the detected lengths shrink to a few sites (at
p = 0.9, ell <= 4). At p = 0 the references stay maximally mixed and
`rho = 0` (white column); at p = 1 only ell <= 2 survives.

**xi(p) (`lengths_xi_curve.png`).** How xi is computed: (1) `k(ell)` from the
GF(2) ranks of the effect restricted to each interval, averaged over the N
starts; (2) `rho(ell)` by the second difference, per circuit; (3) mean over
circuits and over the pair (ell, ell + 1); (4) weighted fit of
`ln(ell^2 rho) = c - ell / xi` from ell = 5 while the points stay above
3 sigma (at least 3 points); (5) error by bootstrap over circuits. Panel (a)
shows the fit at p = 0.18, 0.22, 0.30. Panel (b): xi is defined only above
p_c (below, `rho` has no cutoff and xi >= N/2); the three sizes overlap. Past
p ≈ 0.47 the tail from ell = 5 has fewer than 3 points, so the fit starts at
ell = 3 (open squares); past p ≈ 0.63 xi is below one site and nothing is left
to fit.

**xi(p) without a fit window (`xi_tail.png`, `xi_tail_simple.png`, `xi_tail.py`).** The window fit
above works only for p_c < p < 0.5. A moment of the tail gives xi at every p
and N with one rule: average `rho` over circuits and over the pairs
(ell, ell + 1), take `w = ell^2 rho` on the lengths ell >= 3 up to N/2, let
`m` be the mean distance into that tail, and set `xi = 2 / ln(1 + 2/m)`. If
`rho ~ ell^-2 exp(-ell / xi)`, this is exactly the xi of the ansatz. xi is
drawn while the tail weight is above 3 standard errors and its bootstrap
error is below 30 %.
- Clifford, N = 16 to 256, p from 0 to 1 (45 values of p for N <= 128, 107 at
  N = 256). It agrees with the window fit at N = 256 (15.6 against 12.9 at
  p = 0.20, 5.9 against 5.3 at 0.25, 3.7 against 3.5 at 0.30) and goes on to
  p ≈ 0.85, where xi ≈ 0.5 site. At p = 1 the tail is empty (xi = 0).
- Below p_c, xi ≈ 0.27 N (no cutoff). The last crossing of `xi / N` between
  consecutive sizes is at p = 0.219, 0.188, 0.172, 0.164, 0.160, 0.160
  (16/24 to 256/512), converging to p_c = 0.1606. N = 512: 200 circuits at
  23 values of p (dense near p_c, 0.05 to 0.9).
- Haar is limited to N <= 10 (ell <= 5). Without the pair average, Haar and
  Clifford give the same xi at N = 8 and N = 10 at every p: at these sizes the
  tail is set by the box, and no asymptotic xi can be measured for Haar.

**Collapse of xi / N (`xi_collapse.png`, `xi_collapse_windows.png`, `xi_collapse.py`, #401).**
`xi_tail` / N is flat (about 0.27) below p_c and falls to 0 above, so it is
a dimensionless order parameter. The collapse `xi / N = F((p - p_c) N^(1/nu))`
uses the exact Houdayer-Hartmann quality `Q` and the projected half-widths of
`Q <= 1.3 Q_min` as error bars, as for Delta (#385).
- Main fit, N = 64, 128, 256, 0.15 <= p <= 0.25: p_c = 0.1625 ± 0.0011,
  nu = 1.12 ± 0.05, Q_min = 0.85 (the curves collapse within their bootstrap
  errors). Larger than the 1.05 of the window fit, but 1.31 is outside the
  1.3 Q_min region.
- Robustness: over 7 windows and 3 size sets nu goes from 1.06 to 1.38. The
  windows with Q_min near 1 give 1.09 to 1.14 (N = 64-256), 1.13 to 1.18
  (64-512) and 1.17 to 1.21 (128-512): nu grows when N = 64 is dropped, and
  p_c moves from 0.1625 towards 0.1606. With N = 128, 256, 512 the main
  window gives nu = 1.21 ± 0.07, 1.5 bars from 1.31. Windows that start at
  p = 0.10 have Q_min of 2 to 4 (the bump of `xi / N` near p = 0.15 does not
  scale) and are not used.
- Reading: `xi / N` gives the same p_c as Delta, and a nu that is 1.1 to 1.2
  at these sizes, drifting up with N. That is consistent with corrections to
  scaling and with nu ≈ 1.3, but it does not confirm it: N = 512 has only 23
  values of p and 200 circuits, and the 1.3 Q_min bars are not a statistical
  confidence interval. `xi` itself depends on the ansatz
  `ell^-2 exp(-ell / xi)` that defines `xi_tail`.

**Mass, length and the decoder (`bridge.png`, `bridge.py`).** One figure from
the runs above.
- (a) The mass of an element of length ell is `2 + 3/4 (ell - 2)` at every p:
  being heavy means being long.
- (b) Mean mass of a generator, `sum rho(ell) k(ell) / sum rho(ell)`. Above
  p_c it is bounded and does not depend on N (2.2 at p = 0.3, 1.4 at
  p = 0.9; the floor is 1, one-site generators), below `3/4 xi` up to
  p ≈ 0.35. Below p_c it grows with N, but slowly (7.1, 9.2, 11.7 at p = 0.05
  for N = 64, 128, 256), not like `3/4 N`.
- (c) Below p_c the number of generators longer than N/4 in the whole system
  is about 5 at every N: only a handful span the box. The volume law is the
  missing generators (the purified fraction `sum rho` is 0.55 at p = 0.05),
  not long ones.
- (d) The decoder mass `k*` (fewest record bits, final Z readout, N = 8) is
  not the generator mass: it counts bits in space-time, needs a final readout,
  and in the volume law it grows with T, not with N. Above p ≈ 0.3 both are
  O(1) and independent of N (and `k*` of T), with `k*` above the generator
  mass (3.1 against 2.2 at p = 0.3) and equal to it at p = 0.9 (1.4).

**k\* in the record (`kstar.png`, `kstar_freeze.png`, `kstar.py`, `kstar_figure.py`).** Circuit
of #386 (final Z readout, T = 2N). For an input Pauli `P_i` on one site,
`k* = w(P_i)`, the fewest record bits whose parity reads it
(`readout_locality.min_parity_weights`, exact, N <= 12), or unreadable when
`P_i` is not in the effect group. N = 6, 8, 10, 12 with 400, 400, 300, 100
circuits; depth scan T = N, 2N, 4N, 8N at N = 8 (400 circuits).
- The effect group is abelian, so `X_i` and `Z_i` are never both readable:
  the full input qubit is never read from one record.
- P(one of `X_i, Z_i, Y_i` readable) follows the random-Clifford value
  `3(2^N - 1)/(4^N - 1)` at p = 0, decreases with N below p_c (0.104, 0.066,
  0.052, 0.045 at p = 0.05) and does not depend on N above (0.40 at
  p = 0.35, 0.61 at p = 0.9).
- When the qubit is readable, `k*` is 2 to 4 bits for p < 0.3 and falls to
  1.4 at p = 0.9. It does not grow like N.
- Depth: above p ≈ 0.3, `k*` does not depend on T (3.1, 3.1, 3.1, 3.2 at
  p = 0.3 for T = N to 8N). Below p_c it grows with T (2.9, 3.4, 5.4, 6.7 at
  p = 0.1). The space-time picture `k* ~ p xi T` holds in the volume-law
  phase, not in the area-law phase.
- Mid-circuit bits only (`kstar.py --no-final`, `kstar_freeze.png`;
  `min_parity_weights(final=False)` seeds the table with the identity only,
  checked against brute force). At p = 0 nothing is readable. `k*` rises
  from 1.2 at p = 0.05 to a maximum of about 3 near p = 0.25 to 0.3, then
  falls to 1.4 at p = 0.9; it is below 2 only for p < 0.12 and p > 0.55. For
  p >= 0.35 it does not depend on N or on T (2.8 at p = 0.35 for T = 2N to
  8N); below, it grows with T (1.3, 1.6, 2.8, 4.3 at p = 0.1 for T = N to 8N).

**Mass of a generator (`mass.png`, `mass.py`, `mass_figure.py`).** For an
interval A of ell sites, the elements of the effect group supported in A
that touch both ends are `G_A` minus the group of its two sub-intervals of
ell - 1 sites. Their mean weight `<k>_ell` is exact from GF(2) ranks (no
gauge choice). N = 64, T = 4N, 200 circuits per p. `<k>_ell` is close to
`2 + 3/4 (ell - 2)` at every p (slope of a linear fit for ell >= 4: 0.74 at
p = 0.05, 0.71 at p_c, 0.68 at p = 0.3). The mass of the generators is set by
their length; what the transition changes is the length distribution
`rho(ell)`.

Why: the Pauli expansion of `rho` holds every product of the local
generators. In the area-law phase there are about N independent local
generators, and a product of j distant ones has weight ~ j ξ: the weight is
extensive even though every generator is short. The bound "m <= ξ" holds for
one generator, not for the elements of the group.

## How to run

    uv run python experiments/weight_spectrum/run.py --model clifford --n 16
    uv run python experiments/weight_spectrum/run.py --model haar --n 8
    uv run python experiments/weight_spectrum/run.py --intervals --model clifford --n 128
    uv run python experiments/weight_spectrum/figures.py
    uv run python experiments/weight_spectrum/lengths.py
    uv run python experiments/weight_spectrum/xi_tail.py
    uv run python experiments/weight_spectrum/xi_collapse.py
    uv run python experiments/weight_spectrum/kstar.py --n 10 --circuits 300
    uv run python experiments/weight_spectrum/kstar_figure.py
    uv run python experiments/weight_spectrum/mass.py --n 64 --samples 200 --ell-max 32
    uv run python experiments/weight_spectrum/mass_figure.py
    uv run python experiments/weight_spectrum/bridge.py

The runs (`runs/`, 116 MB) are not in git; they are in the project files
under `weight-spectrum-392/runs/`.
