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
| Clifford, `k(ell)` | 16, 24, 32, 64, 128, 256 | 1000, 1000, 1000, 500, 300, 150 (300 for the 23 extra p of N = 256) |
| Haar, `k(ell)` | 6, 8 | 1000 |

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
a = 2.04 ± 0.03, 2.07 ± 0.03, 2.05 ± 0.03 (N = 64, 128, 256), the `ell^-2` of
Li, Chen & Fisher. Above p_c, `rho` decays exponentially; below, the tail is
heavier (slope -1.6 at p = 0.05) and the sum of `rho` over ell <= N/2 is the
purified fraction `1 - Delta/N` (0.55 at p = 0.05).

**Correlation length (`lengths_rho.png`, `lengths_xi.png`, from `lengths.py`).**
Lengths are averaged in pairs (ell, ell + 1) to remove the even/odd zigzag of
the brickwork. At p_c, `ell^2 rho(ell)` is flat for 4 <= ell <= N/4 at
N = 64, 128, 256 (beyond N/4 the ring bends it up). Above p_c, a fit of
`log(ell^2 rho) = c - ell / xi` (weighted, from ell >= 4 while the signal is
above 3 sigma, bootstrap errors over circuits) gives xi = 27.6 ± 1.7 (p = 0.18),
12.2 ± 0.5 (0.20), 9.1 ± 0.5 (0.22), 5.1 ± 0.2 (0.25), 3.7 ± 0.2 (0.30) at N = 256; xi does
not depend on N for p >= 0.20 (N = 64 at p = 0.18 has xi > N/2). The fit
`xi ~ (p - p_c)^-nu` gives nu = 1.03 ± 0.04 (statistical only), below the
nu = 1.31 of the collapse of Delta (#385): these points have xi <= 28, far
from p_c, where corrections to scaling are large, and the result depends on
the ansatz `ell^-2 exp(-ell / xi)`. Treat it as an estimate, not a measurement
of nu. The link between `sum_{ell <= r} rho(ell)` and the capacity of a readout
of range r is not tested here.

**Heatmap (`lengths_heatmap.png`).** `rho(ell, p)` and `ell^2 rho(ell, p)` at
N = 256, 42 values of p (300 circuits for the 23 added ones, 150 for the
others), lengths in 25 classes of geometric width holding as many even as odd
lengths, cells below three standard errors in grey, xi fitted at every p
where xi < N/8. Below
p_c the generators reach ell ~ N/2 (and `ell^2 rho` grows with ell); at p_c the
column of `ell^2 rho` stays near 2 from ell ≈ 4 to N/4; above p_c the detected
lengths stop at a few xi (the border of the grey region is at about 3 to 5 xi,
since xi is a decay length, not a maximal length).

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

The runs (`runs/`, 116 MB) are not in git; they are in the project files
under `weight-spectrum-392/runs/`.
