# Topological (Z2×Z2 cluster) MIPT read from edge inputs (issue #445)

Every probe of the project so far used the Gullans–Huse brickwork, which has no
symmetry and a volume-law / area-law transition. This folder asks whether the
QELM readout also sees a **symmetry-protected topological (SPT) transition**,
and does it with an input of dimension 4 put on the **edges only**, so there is
no `4^N` wall and Clifford sizes up to `N = 128` are cheap. The model is the
measurement-only cluster chain (Lavasani, Alavirad & Barkeshli, Nat. Phys. 17,
342 (2021); Sang & Hsieh, PRR 3, 023200 (2021)): `p_c = 1/2` by self-duality,
`nu = 4/3` (percolation). The prediction tested was: in the SPT phase the edge
input is hidden from the record (`R^2_edge ≈ 0`) and the two edges stay
correlated (`I_2(L:R) > 0`); in the trivial phase the edges are read quickly.

**Short answer.** The first half holds, the second is reversed. With the input
in the edge logical qubits, the record reads nothing of it in the SPT phase,
for times that grow exponentially with `N`. In the trivial phase it reads
2 bits, but **only jointly**: no circuit ever reads one edge alone, and
`I_2(L:R) = 2` bits in the trivial phase, 0 in the SPT phase. The score itself
is a step with no crossing and does not collapse. The depth gain `G_edge`
peaks and gives **`p_c = 0.5008 ± 0.0039`, `nu = 1.40 ± 0.10`** (`Q_min = 2.4`,
`N` = 16 to 128), consistent with `1/2` and `4/3`.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run.py` (Clifford edge ranks, `--start cluster`, `plus` or `reset`), `analyse.py` (FSS, figures, `summary.json`) |
| Library | `QELM.evaluation.cluster_spt` (tests: `tests/test_cluster_spt.py`) |
| Physical model | Open chain of `N` qubits. One step = even sublattice, then odd sublattice (operators inside a sublattice commute). Each site: `X_i` with probability `p`, otherwise `K_i = Z_{i-1} X_i Z_{i+1}`; edge sites `0` and `N - 1`: `X` with probability `p`, nothing otherwise (free edge modes). No unitary gates. |
| Symmetry | `P_even = prod_{even} X_i`, `P_odd = prod_{odd} X_i` commute with every measurement |
| Sizes, samples | `N` = 16, 24, 32, 48, 64, 96, 128 (2000, 1500, 1500, 1000, 800, 500, 400 circuits); controls `N` = 16, 32, 64 (1000, 600, 300) |
| Control parameter | 18 values of `p` from 0.30 to 0.70, dense near 1/2; nested masks `u < p` on one set of uniforms per circuit |
| Depths | `T = N, 2N, 3N, 4N` steps after the injection (prefixes of one run) |
| Input | Edge sites in Bell pairs with two references `R_L`, `R_R` (maximally mixed input of dimension 4) |
| ML task | Flat linear targets on the references, `K = 1` shot, ridge at the matched `lambda`: `R^2_X(K = 1) ∝ E[W_X] / (4^|X| - 1)`, `W_X = 2^{k_X} - 1` (#418, #443) |
| Issues / PRs | #445; builds on #438 (`G`), #443 (`k_X`, `I_2`) |

## Methodology

1. **Injection** (`start`):
   - `cluster` (main): bulk in `|+>`, edges in Bell pairs, then `CZ` on every
     bond. This is the SPT fixed point with the input in the edge logical
     operators (`Z_0 Z_RL` and `X_0 Z_1 X_RL` are stabilizers; tested).
   - `plus` (control): same without the `CZ` layer (input on the physical
     edge qubits of a trivial product state).
   - `reset` (control): `|+>` everywhere, `2N` steps of the dynamics, then the
     edge qubits are reset and put in Bell pairs with the references.
2. **Ranks.** `stim` tableau of `N + 2` qubits; at each depth the stabilizers
   supported on the references alone give the effect group `G`, and
   `k_L, k_R, k_LR` are its GF(2) ranks inside `{R_L}`, `{R_R}`, `{R_L, R_R}`
   (`mutual_learnability.region_rank`). They do not depend on the outcomes
   (tested), and a test checks `k_X = |X| - S_X` against the dense state
   vector for `N` = 4, 5, 6 and the three starts.
3. **Probes.** Edge score `R^2_X = E[W_X] / (4^|X| - 1)` (one edge: max 1/3,
   two edges: max 3/15 = 0.2). Depth gain
   `G_edge = E[2^{k_LR - 2}](4N) - E[2^{k_LR - 2}](2N)` (paired over circuits).
   Mutual learnability `I_2(L:R) = k_LR - k_L - k_R`, quenched (per circuit)
   and annealed (`log2(1 + E[W_X])`). Errors: standard error over circuits.
4. **FSS.** `O(p, N) = F((p - p_c) N^{1/nu})`, exact Houdayer–Hartmann `Q`,
   grid then Nelder–Mead; error bars are the projected half-widths of
   `Q <= 1.3 Q_min`. Points with a zero error bar (all circuits saturated) are
   left out.

## Results and discussion

- **SPT phase: the edge input is hidden** (`figures/edge_memory.png`, (a),
  (c)). With the `cluster` start, the two-edge score at `T = 4N` falls
  exponentially with `N` at fixed `p < 1/2`: at `p = 0.42`, 0.17, 0.13, 0.087,
  0.033, 0.0091, 0.0011, 0 for `N` = 16 to 128; at `p = 0.46`, 0.197 → 0.024.
  The memory time of the edge logical qubits grows exponentially with `N`.
- **Only the two edges together are read.** `k_L = k_R = 0` in every circuit,
  every `p` and every depth (about 7,700 circuits × 18 `p` × 4 depths), so
  `R^2_L = R^2_R = 0` in both phases. In the trivial phase the record reads the
  two Z2 charges, and with this input each charge is tied to a string of
  *both* references: `P_even X_RL Z_RR` and `P_odd Z_RL X_RR` stay stabilizers
  for any record (tested). Hence `k_LR = 2` and **`I_2(L:R) = 2` bits in the
  trivial phase, 0 in the SPT phase** (`edge_memory.png` (b); the annealed
  curve rises a little earlier, pulled by rare circuits, as in #443).
  This is the reverse of the predicted "`I_2 > 0` in the topological phase": the end-to-end entanglement
  of the SPT phase is a property of the system edges, and the record cannot
  see it; what the record learns, it learns through the global charges.
- **The score is a step, not a crossing** (`figures/edge_score_collapse.png`).
  `R^2_LR(4N)` is saturated at 0.2 for `p >= 1/2` for every `N` (at
  `p = 1/2`: 0.1997–0.2000), and the rise sits at `p < 1/2`, drifting up with
  `N`. There is no crossing, and the collapse fails (`Q_min = 297`, noisy
  map); shown as a negative result.
- **The depth gain peaks and collapses at `p_c = 1/2`**
  (`figures/edge_gain_collapse.png`). `G_edge` has one peak, of height
  0.18–0.26 for every `N`, at `p_max` = 0.402, 0.429, 0.444, 0.456, 0.464,
  0.474, 0.479 for `N` = 16 to 128, approaching 1/2 from the SPT side. The
  collapse gives **`p_c = 0.5008 ± 0.0039`, `nu = 1.40 ± 0.10`, `Q_min = 2.4`**;
  the exact point `(1/2, 4/3)` has `Q = 2.8`, inside the `1.3 Q_min` region.
  Other windows: `(N, 2N)` 0.4987 / 1.38, `(2N, 3N)` 0.5011 / 1.40,
  `(3N, 4N)` 0.5000 / 1.41, `(N, 4N)` 0.4993 / 1.38 (`Q_min` 1.5–2.5). As for
  the brickwork (#438), `G` is critical slowing down seen through the score:
  the learning time is `O(1)` to `O(log N)` in the trivial phase, exponential
  in `N` in the SPT phase, so the layers between `2N` and `4N` add something
  only in a window of width `N^{-1/nu}` on the SPT side of `p_c`.
- **The protection needs the logical encoding** (`edge_memory.png` (d)). With
  the input on the physical edge qubit, the SPT phase does not hide it:
  `R^2_L(4N)` at `p = 0.30` is 0.17, 0.15, 0.12 (`plus`, `N` = 16, 32, 64; an
  early-time read before the cluster order forms, slowly decreasing) and
  about 0.30 (`reset`, flat in `N`; the reset breaks the edge logical and the
  next `X_0` reads it). Each edge is then read alone and `I_2 = 0`
  everywhere. Neither control sharpens into a transition.
- **Caveats.** Measurement-only model (no symmetric unitaries); the sublattice
  order inside a step breaks the exact `p <-> 1 - p` duality at finite size,
  and the edges are not self-dual. `nu = 1.40 ± 0.10` is compatible with 4/3
  but this data does not separate it from nearby values.

## Figures

![Depth gain](figures/edge_gain_collapse.png)

`edge_gain_collapse.png` (`analyse.py`, #445). (a) `G_edge` against `p`,
`N` = 16 to 128 (light to dark blue), standard errors; grey band: `p_c ± δp_c`
of the collapse; dotted: `p = 1/2`; inset: zoom near 1/2. (b) Collapse at the
optimum. (c) `Q(p_c, nu)`, contour `1.3 Q_min`; triangle: self-duality and
percolation `(1/2, 4/3)`.

![Edge score](figures/edge_score_collapse.png)

`edge_score_collapse.png`. Same panels for the two-edge score
`R^2_LR = E[W_LR] / 15` at `T = 4N`: a step saturated for `p >= 1/2`, no
crossing, no collapse (`Q_min = 297`).

![What the record reads](figures/edge_memory.png)

`edge_memory.png`. (a) Two-edge score (blue) and one-edge scores (red, zero
for all `N`), `cluster` start, `T = 4N`. (b) `I_2(L:R)`, quenched (solid) and
annealed (dashed). (c) Two-edge score against `N` at fixed `p` in the SPT
phase (log scale; zeros not drawn). (d) Controls: one-edge score for the
`plus` (squares) and `reset` (triangles) injections.

## Run

    R=experiments/cluster_spt/run.py
    OMP_NUM_THREADS=1 uv run python $R --n 16 --samples 2000 --ratios 1 2 3 4   # 1 min
    ...   # N = 24, 32, 48, 64, 96: 1 to 4 min each; N = 128, 400 circuits: 15 min
    OMP_NUM_THREADS=1 uv run python $R --start plus --n 32 --samples 600 --ratios 1 2 3 4
    OMP_NUM_THREADS=1 uv run python $R --start reset --n 32 --samples 600 --ratios 1 2 3 4
    uv run python experiments/cluster_spt/analyse.py

(4 cores.) Data in `outputs/cluster_spt/` (git-ignored).
