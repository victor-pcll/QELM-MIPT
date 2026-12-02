# Error bars on (p_c, nu) comparable to the literature

Our previous `(p_c, nu)` errors (#346, #348, #358) are statistical only: a
parametric bootstrap of the collapse, about 0.001 on `p_c`. The literature
quotes errors of about 0.005 that include the systematic part. This
experiment computes both parts with the exact Houdayer-Hartmann quality,
and places our three estimators of `(p_c, nu)` next to the literature on the
same circuit.

## What is added

| File | Role |
| --- | --- |
| `src/QELM/evaluation/finite_size_scaling.py` | `hh_terms`, `hh_quality`: the exact quality of Houdayer & Hartmann, PRB 70, 014418 (2004), appendix A |
| `tests/test_finite_size_scaling.py` | hand-computed case, `S ~ 1` for noisy exact scaling, minimum at the true pair |
| `error_budget.py` | every error estimator for Haar `Delta` (`T = 2N`, `4N`) |
| `pc_nu_plane.py` | the two `(p_c, nu)` planes, Clifford and Haar |
| `figures/` | outputs of both scripts |

### Exact quality versus `collapse_quality`

For each point, Houdayer-Hartmann fit **one** weighted straight line through
the bracketing points of **all** the other sizes and read it at the point
(eqs. A2, A3). `collapse_quality` interpolates each other size on its own
and averages over pairs. The optimum barely moves (Haar `T = 2N`: 0.1805,
1.59 against 0.1803, 1.61), but the value does (`Q = 1.98` against
`S = 3.35`), so only the exact version has the reference value `S ~ 1`.

## Error budget, Haar Delta (`error_budget.py`)

| Estimator | What it measures | p_c, T = 2N | nu, T = 2N | p_c, T = 4N | nu, T = 4N |
| --- | --- | --- | --- | --- | --- |
| Parametric bootstrap (200) | circuit noise | 0.0008 | 0.017 | 0.0007 | 0.017 |
| Bootstrap x sqrt(S_min) | same, for an imperfect ansatz | 0.0015 | 0.032 | 0.0019 | 0.047 |
| Region S <= 1.3 S_min (Zabalo et al.) | valley width | 0.0045 | 0.080 | 0.0070 | 0.19 |
| S_min + 1, one parameter (Melchert) | valley width | 0.0045 | 0.088 | 0.0035 | 0.089 |
| Half range over 24 (18) analysis variants | systematic | 0.0043 | 0.053 | 0.0056 | 0.20 |
| Drop large sizes, line in 1/N_max (Skinner et al.) | finite size | 0.0032 | 0.018 | 0.0030 | 0.22 |

Proposed quote: `p_c = 0.180 ± 0.002 (stat) ± 0.004 (syst)`,
`nu = 1.61 ± 0.03 ± 0.05` at `T = 2N` (`N = 4-12`), and
`p_c = 0.163 ± 0.002 ± 0.006`, `nu = 1.86 ± 0.05 ± 0.20` at `T = 4N`
(`N = 4-10`). The gap between `T = 2N` and `T = 4N` (0.017) is larger than
every error bar and is shown separately, not hidden in the error.

The variants are fixed in advance: `N_min` (smallest or second smallest
size), `N_max` (largest or second largest), window in `p` (all,
0.10-0.26, 0.12-0.24), `Delta` or `log Delta`, at least three sizes.

## (p_c, nu) planes (`pc_nu_plane.py`)

Error bars and contours: the region `Q <= 1.3 Q_min`, the rule of Zabalo
et al., PRB 101, 060301(R) (2020). Literature: only the same circuit.

| Circuit | Observable | Sizes | p_c | nu | Q_min |
| --- | --- | --- | --- | --- | --- |
| Clifford | Delta | N = 16-128 | 0.1615 ± 0.0007 | 1.32 ± 0.03 | 5.4 |
| Clifford | I3 of quarters, 0.10 <= p <= 0.24 | N = 16-256 | 0.1582 ± 0.0009 | 1.27 ± 0.05 | 1.5 |
| Clifford | S(N/2) - S(p_c, N), 0.10 <= p <= 0.24 | N = 16-256 | 0.1639 ± 0.0031 | 1.17 ± 0.09 | 6.5 |
| Clifford | Gullans & Huse PRX 2020, I3 | N = 128-512 | 0.1593(5) | 1.28(2) | |
| Clifford | Gullans & Huse PRL 2020, S_Q | N = 64-256 | 0.1598(5) | 1.30(5) | |
| Haar | Delta, T = 2N | N = 4-12 | 0.1803 ± 0.0048 | 1.61 ± 0.10 | 3.3 |
| Haar | Delta, T = 4N | N = 4-10 | 0.1629 ± 0.0072 | 1.86 ± 0.18 | 7.5 |
| Haar | I3 of quarters, n = 1 | N = 8-20 | 0.1909 ± 0.0084 | 1.07 ± 0.13 | 9.6 |
| Haar | S(N/2) - S(p_c, N), 0.10 <= p <= 0.30 | N = 8-20 | unconstrained | | 1.6 |
| Haar | Zabalo et al. 2020, I3, n = 1, T = 4N | N = 8-24 | 0.168(5) | 1.2(2) | |
| Haar | Zabalo et al. 2020, I3, Renyi-2, T = 4N | N = 8-24 | 0.162(3) | 1.3(1) | |

For Haar `S(N/2)`, the region `Q <= 1.3 Q_min` breaks into islands
(`p_c` 0.13 to 0.18, `nu ~ 0.6`): this collapse does not constrain
`(p_c, nu)` at `N <= 20`, as #358 found.

## How the literature quotes its errors

- Zabalo et al. 2020: half-width of the region `O <= 1.3 O_min` of the
  Kawashima-Ito cost (supplement, eqs. S1-S4).
- Choi, Bao, Qi, Altman 2020: standard deviation of `nu` over 100 fits on
  80 of the 100 values of `p`; the authors say it is statistical only.
- Skinner, Ruhman, Nahum 2019: refits without the sizes above `L0`, line in
  `1 / L0`, error = gap between `L0 = L_max / 2` and `L0 -> inf`.
- Gullans & Huse 2020: not described.

## How to run

From the repository root:

    uv run python experiments/collapse_error_budget/error_budget.py --ratio 2
    uv run python experiments/collapse_error_budget/error_budget.py --ratio 4
    uv run python experiments/collapse_error_budget/pc_nu_plane.py \
        --bipartite-runs outputs/bipartite_entropy
    # redraw only, from figures/pc_nu_plane_full.json:
    uv run python experiments/collapse_error_budget/pc_nu_plane.py --plot-only

The Haar and Clifford `Delta` runs are in git
(`experiments/haar_collapse_map/runs`, `experiments/clifford_collapse_map/sources`).
The #358 runs (14 MB, per-sample values) are not; `--bipartite-runs` points
to them.

## Clifford methodology figure (`clifford_methodology.py`)

One figure that explains the method on Clifford, from the mode measurement
`W(m)` only: `Delta = N - log2(1 + W(m))` of #346, `T = 2N`,
`N = 16, 32, 64, 128`, all 23 values of `p` from 0.08 to 0.30. `I3` and
`S(N/2)` (#358) are left out on purpose: they come from the state of the
references, not from `W(m)`.

    uv run python clifford_methodology.py

![Clifford methodology](figures/clifford_methodology_delta.png)

**(a)** `Delta` against `p`, one shade of blue per `N` (light for small
`N`): the curves cross at `p_c` (grey band `p_c ± δp_c`, linear zoom in
the inset). **(b)** the collapse against `(p - p_c) N^(1/nu)` at the
optimum. **(c)** the exact Houdayer-Hartmann quality `Q` over
`(p_c, nu)` (red, log scale, light near `Q_min`, dark for high `Q`): the optimum `Q_min = 5.4` at
`p_c = 0.1615 ± 0.0007`, `nu = 1.32 ± 0.03`, the contour
`Q = 1.3 Q_min` whose projections give these bars, and Gullans & Huse
(PRL 2020, entropy of a reference qubit: `0.1598 ± 0.0005`, `1.30 ± 0.05`).
All `p` are kept because they give the lowest `Q_min`: the cuts
`p <= 0.23` and `p <= 0.21` (`--p-max`) give `Q_min = 6.0` and `6.2`. Same
values as `pc_nu_plane.py`. A few seconds.

## No-readout methodology figures (`no_readout_methodology.py`, #385)

Same style, for the provisional `(p_c, nu)` fits of the no-readout runs
of #378 (PR #380) at `T = 4N`: one PNG per model and observable in
`figures/no_readout/`. Every observable is a Renyi-2 entropy from the
Fourier weights `W_A`. The fits are read from `figures/no_readout/fits_T4N.json`
(the analysis JSON of #378), not redone; the runs are not in git.

    uv run python experiments/collapse_error_budget/no_readout_methodology.py \
        --runs <runs folder> --fits experiments/collapse_error_budget/figures/no_readout/fits_T4N.json \
        --out experiments/collapse_error_budget/figures/no_readout

## One depth convention for Haar (`depth_convention.py`, #403)

The Haar `p_c` of `Delta` moves from 0.180 (`T = 2N`) to 0.163 (`T = 4N`),
more than its error bars. `I3` and `S(N/2)` of the references (#358) existed
only at `T = 2N`. They are now run at `T = 4N` too (`N = 8-20`, same `p`
grid, independent circuits), and every Haar observable with the full final
readout is fitted at both depths with the same method: exact
Houdayer-Hartmann `Q`, bars from the region `Q <= 1.3 Q_min`, and a check
that this region is closed and in one piece
(`finite_size_scaling.quality_region`).

![depth convention](figures/depth_convention_haar.png)

| Observable | T | N | p_c | nu | Q_min | Region Q <= 1.3 Q_min |
| --- | --- | --- | --- | --- | --- | --- |
| Delta | 2N | 4-12 | 0.1803 ± 0.0048 | 1.61 ± 0.10 | 3.3 | closed |
| Delta | 2N | 4-10 | 0.1803 ± 0.0046 | 1.61 ± 0.10 | 3.7 | closed |
| Delta | 4N | 4-10 | 0.1629 ± 0.0072 | 1.86 ± 0.18 | 7.5 | closed |
| I3, n = 1 | 2N | 8-20 | 0.1909 ± 0.0084 | 1.07 ± 0.13 | 9.6 | closed |
| I3, n = 1 | 4N | 8-20 | 0.1908 ± 0.0080 | 1.01 ± 0.11 | 8.6 | closed |
| I3, Rényi-2 | 2N | 8-20 | 0.1843 ± 0.0096 | 1.06 ± 0.13 | 11.0 | closed |
| I3, Rényi-2 | 4N | 8-20 | 0.1848 ± 0.0096 | 1.05 ± 0.16 | 10.6 | closed |
| S(N/2), n = 1 | 2N | 8-20 | 0.152 (not constrained) | 0.63 | 1.6 | islands |
| S(N/2), n = 1 | 4N | 8-20 | 0.175 (not constrained) | 0.70 | 1.9 | islands |
| Zabalo et al. 2020, I3, n = 1 | 4N | 8-24 | 0.168 ± 0.005 | 1.2 ± 0.2 | | |
| Zabalo et al. 2020, I3, Rényi-2 | 4N | 8-24 | 0.162 ± 0.003 | 1.3 ± 0.1 | | |

Without final readout (#378, `T = 4N` only, read from
`figures/no_readout/fits_T4N.json`, not refitted): `Delta` 0.168 ± 0.003,
`nu = 1.61 ± 0.10` (`N = 4-10`); `S_2(N/2)` 0.22 ± 0.02; `I3` only `N = 4, 8`;
`S_2(1)` not constrained. The learnability `eta` of #398 has no Haar `p_c`
(no crossing at `N <= 6` exact, nor with the min-cut bound up to `N = 128`).

**Reading.**

- `I3` and `S(N/2)` of the references are already stationary at `T = 2N`:
  size by size, the raw curves at the two depths agree within the errors
  (`chi2/dof` = 0.8 to 1.6, `stationarity_T2N_vs_T4N` in
  `figures/depth_convention.json`). Their `(p_c, nu)` does not move.
- `Delta` does move. It measures the purification of a maximally mixed
  input, which in the mixing phase is not finished at `T = 2N`; the curves at
  `2N` and `4N` differ by far more than the errors. Cutting `T = 2N` to the
  same sizes (`N <= 10`) leaves `p_c = 0.180`, so the shift is the depth, not
  the sizes.
- At `T = 4N`, `Delta` (0.163 ± 0.007) agrees with Zabalo et al., but `I3`
  (0.191 and 0.185) does not (0.168 and 0.162), and its `Q_min` of 9-11 says
  the collapse is poor at `N = 8-20`. The gap between `I3` and the
  literature is therefore not a depth effect. Not settled here: the
  remaining candidates are the sizes (only four multiples of 4), the cost
  function (Kawashima-Ito in Zabalo et al.) and the state itself (references
  after the full readout, drawn with the weight `Tr(E_m) / 2^N`).
- `S(N/2)` does not constrain `(p_c, nu)` at these sizes at either depth.

Proposed convention for the report: `T = 4N` everywhere, the time of
Zabalo et al.; for `I3` and `S(N/2)` this changes nothing.

    uv run python experiments/collapse_error_budget/depth_convention.py \
        --runs-2n outputs/bipartite_entropy_T2N --runs-4n outputs/bipartite_entropy_T4N
    uv run python experiments/collapse_error_budget/depth_convention.py --plot-only

The `T = 4N` runs (`N = 8-20`, 2000 samples per `p` up to `N = 14`, then
1000, 300 and 120 at `N = 16`, 18, 20; about 5 h on 4 cores) are not in git:

    R="uv run python experiments/bipartite_entropy/run.py haar"
    OUT=outputs/bipartite_entropy_T4N
    for s in 0 1 2 3; do $R --n 20 --t 80 --samples 30 --stride 5 --seed $s --out $OUT; done
    for s in 0 1; do $R --n 18 --t 72 --samples 150 --stride 2 --seed $s --out $OUT; done
    for s in 1 2 3 4; do $R --n 16 --t 64 --samples 250 --stride 3 --seed $s --out $OUT; done
    for n in 14 12 10 8; do $R --n $n --t $((4*n)) --samples 2000 --out $OUT; done
