# Three phases of the symmetric Z2×Z2 cluster circuit from QELM probes (issue #448)

#445 studied the measurement-only cluster chain, the `p_u = 0` edge of the
phase diagram of Lavasani, Alavirad & Barkeshli (Nat. Phys. 17, 342 (2021)),
where the SPT / trivial transition at `p_s = 1/2` is a tricritical point.
Symmetric unitaries (`p_u > 0`) open a volume-law phase between the two
area-law phases. This folder maps the three phases with two QELM probes, the
edge mutual learnability `I_2(L:R)` of #445 and the bulk `Delta` (#346), and
checks them against the critical points of the paper.

**Short answer.** Both probes find the three phases, and the edge probe alone
recovers the paper's critical points on all three cuts: the peak of
`I_2(L:R)` sits at `p_u = 0.353` on `p_s = 0` (paper 0.355(3)) and at
`p_s = 0.104` on `p_u = 0.3` (paper 0.102(3)), and its step collapses at
`p_u = 0.6671 ± 0.0054` on `p_t = 0` (paper 0.663(4)).

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (`--cut ps0`, `pt0`, `pu03` or `grid`), `analyse.py` (FSS, figures, `summary.json`) |
| Library | `QELM.evaluation.symmetric_cluster` (tests: `tests/test_symmetric_cluster.py`) |
| Physical model | Open chain, `X` basis of #445 (the paper's `Z_i` is our `X_i`). One time step = `N` sequential updates; each update is, with probability `p_u`, a random symmetric three-qubit Clifford on `(i-1, i, i+1)`, `i` in `1 .. N-2`; with `p_s`, a measurement of `X_i`, `i` in `0 .. N-1`; with `p_t = 1 - p_u - p_s`, a measurement of `Z_{i-1} X_i Z_{i+1}`, `i` in `1 .. N-2` |
| Symmetric gates | The 12288 Cliffords that fix `X_0 X_2` and `X_1` exactly (`768` symplectic classes × 16 Paulis), drawn uniformly |
| Sizes, samples | Cuts: `N` = 16, 24, 32, 48, 64, 128 (1000, 800, 600, 400, 300, 100 circuits per point); grid: `N` = 32 (400), 64 (200) |
| Cuts | `p_s = 0`: `p_u` 0.20–0.60; `p_t = 0`: `p_u` 0.50–0.85; `p_u = 0.3`: `p_s` 0–0.70 (step 0.025); grid: step 0.05 on the triangle |
| Depths | `T = N, 2N, 4N` time steps (`2N` for the grid); results at `T = 2N` |
| Probes | Edge: input in the edge logical qubits (cluster start of #445), `I_2(L:R) = k_LR - k_L - k_R`. Bulk: one reference per site, `Delta = N - rank(G)` |
| Issues / PRs | #448; follows #445 |

## Methodology

1. **Gates.** `symmetric_gates()` is the closure of the `pi/4` rotations and
   Pauli gates of the 15 strings that commute with `X_0 X_2` and `X_1`. Its
   size, 12288, is the full count `|Sp(6, 2)| / (63 · 30) · 16` (tested), so
   the closure is the whole symmetric group. Each gate is compiled once into
   a `stim` program (tested against its tableau).
2. **One circuit, two runs.** The same update sequence runs twice: with the
   edge inputs (`k_L, k_R, k_LR` of #445) and with one reference per site
   (`Delta`). Both are outcome independent and monotone in `T` (tested);
   `Delta` matches the dense entropy of the references for `N = 5` (tested).
3. **Signatures.** Trivial: `Delta -> 0`, `I_2 = 2` bits (the two charges are
   read). SPT: `Delta -> 2` (edge logical qubits), `I_2 = 0`. Volume law:
   `Delta ∝ N`, `I_2 = 0`. The grid classifies a point as volume law when
   `Delta(64) / Delta(32) > 1.4` and `Delta(64) > 3`, otherwise trivial if
   `I_2 > 1`, SPT if not.
4. **FSS.** `O(p, N) = F((p - p_c) N^{1/nu})`, exact Houdayer–Hartmann `Q`,
   error bars from `Q <= 1.3 Q_min`. Peak positions: parabola through the five
   top points.

## Results and discussion

- **Phase diagram** (`figures/triangle.png`, right triangle `p_s`, `p_u`).
  The volume law fills the top, from `p_u ≈ 0.35` on the SPT side
  (`p_s = 0`) and `p_u ≈ 0.65` on the trivial side (`p_t = 0`), narrowing
  towards the tricritical point at `p_u = 0`, `p_s = 1/2`, as in Fig. 1b of the
  paper. `I_2(L:R) = 2` bits fills the trivial phase. A few points on the
  volume-law / trivial boundary come out "SPT": they are critical, and
  neither probe has decided at `N = 64`.
- **`p_t = 0`, volume law → trivial** (`figures/pt0_*_collapse.png`).
  `Delta`: `p_c = 0.6634 ± 0.0052`, `nu = 1.23 ± 0.07`, `Q_min = 3.3`.
  `I_2(L:R)` (a step from 2 to 0 bits): `p_c = 0.6671 ± 0.0054`,
  `nu = 1.28 ± 0.12`, `Q_min = 2.2`. Paper: `0.663(4)`.
- **`p_s = 0`, SPT → volume law** (`figures/ps0_*_collapse.png`).
  `I_2(L:R)` has a peak whose position is stable: 0.352, 0.359, 0.353, 0.354,
  0.353 for `N` = 24, 32, 48, 64, 128 (paper `0.355(3)`); its height falls
  slowly (0.81 → 0.57). On either side the edges are not read: the SPT phase
  protects them, the volume law scrambles them. Only near `p_c` does the
  record learn the two charges. The free collapses sit lower, `p_c = 0.335`
  (`I_2`) and `0.339` (`Delta`): a peak whose height drifts, and a `Delta`
  that holds the two edge bits on the SPT side, do not collapse without a
  prefactor. The peak position is the clean estimator here.
- **`p_u = 0.3`: three phases on one cut** (`figures/cuts.png`, right). At
  `N = 128`, `I_2` peaks at `p_s = 0.104` (paper SPT → volume law
  `0.102(3)`), dips over the volume-law window `0.15–0.30` (where `Delta / N`
  stays at 0.03 for every `N`), then steps to 2 bits. Collapse of the step:
  `p_c = 0.3506 ± 0.0078`, `nu = 1.42 ± 0.23`; linear interpolation of the
  paper's values at `p_u = 0.2` and `0.4` gives `≈ 0.366`.
- **Scores and gains** (`figures/scores_gains.png`). One-shot scores at
  `T = 2N`, edge `R^2_LR ∝ E[W_LR] / 15` and bulk `R^2 ∝ E[2^{-Delta}]`
  (#407, #438), and depth gains `G` between `2N` and `4N`. On `p_t = 0` both
  scores cross at `p_u ≈ 0.663`, the paper's value; both `G` peak on the
  volume-law side (0.675 at `N = 128`). On `p_s = 0` all four peak at
  0.35–0.375 (0.35 at `N = 128`); the bulk score tends to `1/4 = 2^{-2}` on
  the SPT side (two unread edge bits). On `p_u = 0.3` at `N = 128`, a peak
  near `p_s ≈ 0.10–0.12` and a dip over the volume-law window; at smaller `N`
  `G` is a plateau. Not collapsed (peaks still drifting, 100 circuits at
  `N = 128`).
- **Larger sizes, fine windows** (`figures/fine_*.png`, `N` = 64 to 256,
  steps of 0.01). On `p_t = 0`: `I_2` gives `p_c = 0.6636 ± 0.0022`,
  `nu = 1.22 ± 0.11`, `Q_min = 1.5`; `Delta` gives `p_c = 0.6629 ± 0.0017`,
  `nu = 1.15 ± 0.07`, `Q_min = 1.4` (paper `0.663(4)`). `p_c` errors shrink
  by a factor 2.5; `nu` stays below 4/3, which falls outside the
  `1.3 Q_min` region for `Delta`. On `p_s = 0` the `I_2` peak sits at
  0.3526, 0.3520, 0.3529, 0.3501, 0.3518 (bootstrap errors ±0.002) for
  `N` = 64, 96, 128, 192, 256, with no drift in `1/N` (paper `0.355(3)`);
  its height falls from 0.76 to 0.60. The bulk score peak sits lower, at
  0.342 for every `N`. On `p_u = 0.3` the low peak (SPT → volume law) is at
  0.124, 0.091, 0.095, 0.098, 0.092 (errors 0.009 → 0.003): from `N = 96`
  on it is stable at `0.094 ± 0.003`, slightly below the paper's
  `0.102(3)`. The high step (volume law → trivial) collapses with
  `p_c = 0.3600 ± 0.0027`, `nu = 1.06 ± 0.12`, `Q_min = 1.3`, a bit below the
  `≈ 0.366` interpolated from the paper.
- **Triangle at `N = 128`** (`figures/triangle.png`, 150 circuits per point,
  phases from `N = 64` and 128). The three phases separate with no
  "SPT" artefacts left on the volume-law / trivial boundary.
- **Phases and boundaries from learnability only** (`figures/phase_map.png`,
  `triangle_r2.png`, `triangle_gain.png`, `phase_boundaries_r2_bulk.png`).
  The bulk score `R^2 ∝ E[2^{-Delta}]` has three plateaus, 1 (trivial),
  1/4 (SPT: the two edge bits are hidden) and 0 (volume law); the edge score
  `R^2_LR` is 0.2 in the trivial phase (both charges read) and 0 elsewhere.
  These two scores label the whole triangle at `N = 128`. The depth gain
  `G` (2N → 4N) is zero inside every phase and lights up only on the
  critical lines, so it draws the boundaries by itself. On the fine cuts
  (`N` up to 256) the step of the bulk score to 1 collapses at `p_s` =
  0.337 ± 0.002 (`p_t = 0`), 0.345, 0.350, 0.360, 0.380, 0.418 (±0.001 to
  0.004) for `p_u` = 0.5, 0.4, 0.3, 0.2, 0.1, ending at the exact point
  `p_s = 1/2`, `p_u = 0`: the boundary to the trivial phase is almost
  vertical near `p_s ≈ 0.34` above `p_u = 0.3`. The bulk score peaks on the
  SPT / volume-law line: `p_u = 0.342 ± 0.001` on `p_s = 0` and
  `p_s = 0.090 ± 0.002` on `p_u = 0.3` at `N = 256`, a bit below the
  paper's 0.355(3) and 0.102(3) (the `I_2` peak sits closer). At
  `p_u = 0.2` the bulk score has only a shoulder above 1/4 up to `N = 128`;
  a peak appears at `N = 192` (`p_s = 0.254 ± 0.017`) and sharpens at
  `N = 256` (`0.264 ± 0.006`): the volume-law pocket reaches down there,
  narrow (to the step at 0.380). The `I_2` half rise still drifts (0.207,
  0.223, 0.227, 0.241 for `N` = 64, 128, 192, 256) towards it. New
  horizontal fine cuts at `p_u` = 0.1, 0.2, 0.4, 0.5 (`run.py --cut
  pu01f` …, `N` = 64, 128, 192, 256) give these points.
- **Caveats.** The `p_u = 0.3` volume-law phase is weak at these sizes
  (`Delta / N ≈ 0.03`). The peak only separates from the step at
  `N >= 64`. 80 circuits per point at `N = 256`.

## Figures

![Phase map](figures/phase_map.png)

`phase_map.png`. Phases and boundaries from learnability objects only.
Background (`N = 128`, `T = 2N`): trivial where `R^2_LR > 0.1`, volume law
where bulk `R^2 < 1/8`, SPT otherwise. Red contours: `max(G_edge, G_bulk)`
= 0.05, 0.15, 0.25 (4N grid). Points: boundaries from the bulk `R^2` on the
fine cuts (peak: SPT / volume law; collapse of the step: to trivial).
Triangles: paper. `triangle_r2.png`: the `R^2` maps; `triangle_gain.png`:
the `G` maps; `phase_boundaries_{r2_bulk,i2}.png`: boundaries from either
observable; `bound_*_collapse.png`: the collapses behind them.

![Triangle](figures/triangle.png)

`triangle.png` (`analyse.py`, #448). Right triangle `p_s` (horizontal),
`p_u` (vertical), `p_t = 1 - p_u - p_s`. (a) `Delta / N`, (b) `I_2(L:R)` at
`N = 128`, `T = 2N`; (c) phase from `N = 64` and `128` (rule in Methodology).

![Fine peaks](figures/fine_peaks.png)

`fine_peaks.png`. Peak positions against `1/N` (parabola through the five
top points, bootstrap errors): `I_2` and bulk `R^2(K = 1)` on `p_s = 0`,
`I_2` on `p_u = 0.3`; grey band: paper. `fine_cuts.png`: the fine windows.
`fine_pt0_{i2,delta}_collapse.png`, `fine_pu03_i2_collapse.png`: collapses
for `N` = 64 to 256.

![Cuts](figures/cuts.png)

`cuts.png`. Top: `Delta / N`; bottom: `I_2(L:R)`; columns `p_s = 0`,
`p_t = 0`, `p_u = 0.3`; `N` = 16 to 128 (light to dark blue), standard errors.

![p_t = 0, I_2](figures/pt0_i2_collapse.png)

`pt0_i2_collapse.png`. `I_2(L:R)` on `p_t = 0`: (a) against `p_u` (grey band
`p_c ± δp_c`, dotted: paper), (b) collapse, (c) `Q(p_c, nu)` map, triangle:
paper value with `nu = 4/3`. `pt0_delta_collapse.png`: same for `Delta`.

![p_s = 0, I_2](figures/ps0_i2_collapse.png)

`ps0_i2_collapse.png`. `I_2(L:R)` on `p_s = 0`, same panels.
`ps0_delta_collapse.png`: `Delta`.

![p_u = 0.3, I_2](figures/pu03_i2_collapse.png)

`pu03_i2_collapse.png`. `I_2(L:R)` on `p_u = 0.3`; collapse on
`0.25 <= p_s <= 0.5` (volume law → trivial).

![Scores and gains](figures/scores_gains.png)

`scores_gains.png`. Rows: edge `R^2_LR(K = 1)`, bulk `R^2(K = 1)` (`T = 2N`),
edge `G`, bulk `G` (`4N` minus `2N`); columns: the three cuts; dotted: the
paper's critical points.

## Precise map at N = 256

`map256.py` (`--n`, default 256) reads `outputs/symmetric_cluster_N256`:
`grid` (step 0.05, 231 points, 40 circuits), `band` (step 0.025 within 0.05
of the boundaries, 136 points, 50 circuits), `fill` (the other step-0.025
points, 494 points, 40 circuits; `grid + band + fill` is the full step-0.025
triangle), `band2` (step 0.0125 within 0.03 of the boundaries, 332 points,
30 circuits): 1193 points in all; `cut0` and `cut03` (`p_u` = 0
and 0.3, step 0.01, 50 circuits), all at `T = N` and `2N` (`G` from `N` to
`2N`). About 6 h, 5 h, 2.7 h, 2.3 h and 7.5 h on 4 cores for grid, band,
cut03, cut0 and band2; fill took 6.5 h on 8 cores.

- **Scalar Φ.** `Phi = 5 R'_edge - 4 R_bulk` with `R'_edge = 5 R_edge`
  (1 in the trivial phase): +1 trivial, -1 SPT (`R_bulk = 1/4`), 0 volume
  law. Equivalently `Phi = R'_edge - 4 D`, `D = R_bulk - R'_edge` being the
  bulk learnability the edges do not explain.
- **Cuts.** `p_u = 0`: Φ jumps from -1 to +1 at `p_s = 0.50`, where `G`
  peaks. `p_u = 0.3`: SPT up to `p_s ≈ 0.1`, volume law (Φ = 0) from 0.12
  to 0.35, trivial above; `G` peaks at 0.10 and 0.36.

![N = 256 Phi](figures/n256_phi.png)

`n256_phi.png`: Φ on the triangle. `n256_maps_r.png`: `R_bulk`, `R_edge`;
`n256_maps_g.png`: bulk and edge `G`; `n256_combination.png`: phase weights
and phase of largest weight with `G` contours; `n256_cuts.png`: `R`, `G`
and Φ on the two cuts. PDF copies next to each.

## Run

    R=experiments/symmetric_cluster/run.py
    for cut in ps0 pt0 pu03; do
        OMP_NUM_THREADS=1 uv run python $R --cut $cut --n 32 --samples 600   # 1.5–3 min
    done   # N = 16 .. 64: about 1 h in all; N = 128, 100 circuits: 13, 10, 26 min
    OMP_NUM_THREADS=1 uv run python $R --cut grid --n 64 --samples 200 --ratios 2   # 20 min
    # large sizes, fine windows: circuits per point 1000, 600, 300, 120, 80
    # for N = 64, 96, 128, 192, 256 (N = 256: 18, 26, 75 min for pt0f, ps0f, pu03f)
    for spec in "64 1000" "96 600" "128 300" "192 120" "256 80"; do
        set -- $spec
        for cut in ps0f pt0f pu03f; do
            OMP_NUM_THREADS=1 uv run python $R --cut $cut --n $1 --samples $2 --ratios 1 2
        done
    done
    OMP_NUM_THREADS=1 uv run python $R --cut grid --n 128 --samples 150 --ratios 2 \
        --out outputs/symmetric_cluster_grid128   # 1 h 45
    # horizontal fine cuts and the 4N grid for G (outputs/symmetric_cluster_gridG)
    for spec in "64 600" "128 240" "192 120" "256 80"; do
        set -- $spec
        for cut in pu01f pu04f pu05f pu02f; do
            OMP_NUM_THREADS=1 uv run python $R --cut $cut --n $1 --samples $2 --ratios 1 2
        done
    done
    OMP_NUM_THREADS=1 uv run python $R --cut grid --n 64 --samples 200 --ratios 2 4 \
        --out outputs/symmetric_cluster_gridG   # 37 min
    OMP_NUM_THREADS=1 uv run python $R --cut grid --n 128 --samples 100 --ratios 2 4 \
        --out outputs/symmetric_cluster_gridG   # about 3 h
    uv run python experiments/symmetric_cluster/analyse.py
    # precise map at N = 256 (map256.py)
    for spec in "cut03 50" "cut0 50" "grid 40" "band 50" "fill 40" "band2 30"; do
        set -- $spec
        OMP_NUM_THREADS=1 uv run python $R --cut $1 --n 256 --samples $2 --ratios 1 2 \
            --out outputs/symmetric_cluster_N256
    done
    uv run python experiments/symmetric_cluster/map256.py

`run.py` saves after every 20 circuits and resumes from the file if it is
stopped. (4 cores.) Data in `outputs/symmetric_cluster/` (git-ignored).
