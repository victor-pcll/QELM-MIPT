# Structure of the frame `J` beyond its trace (issue #477)

The single-shot score of the QELM is `σ² Tr J / M`, so it sees only the trace
of the frame `J = E_m[c(m) c(m)^T]`, which is the purification observable
`E[2^{N - S_2}] - 1`. This folder asks what the rest of `J` says (question of
Yuki's review of the EPFL report): its eigenvalue spectrum in Haar circuits,
and its eigenvectors and symmetry sectors in Clifford and `Z2 x Z2` SPT
circuits. The eigenvectors of `J` are the input observables that the record
reads. In Clifford circuits they are the strings of the effect group `G`, and
the rest of the input splits into what the record hides (kept coherently in
the output) and what it destroys.

**Short answer.**

1. **Haar spectrum.** If all the effects commute (one measurement basis, as in
   any Clifford circuit), `PR = (Tr J)^2 / Tr J^2 <= rank J <= 2^N - 1`. In Haar
   circuits `PR / (2^N - 1)` reaches 2.2, 3.7, 6.5 and 15 at `N = 4, 6, 8, 10`,
   with its maximum near `p_c` and above it: the records spread their
   information over exponentially more directions than any commuting
   measurement, `PR_max ≈ 2^{1.26 N}` to `2^{1.39 N}`. `Tr J` does not see this
   structure.
2. **Clifford brickwork.** In the mixed phase, the hidden information is
   **not local**: an interval of 4 input sites holds 0.5, 0.17, 0.05 and 0.015
   (`N = 16` to 128, `p = 0.06`) of its fair share `Δ/N` of hidden directions,
   and the contiguous distance of the hidden code grows with `N` (median 2, 3,
   4, 5.5 at `p = 0.06`). Locally, almost everything that is not read is
   destroyed. This is the error-correcting structure of the mixed phase seen
   in the eigenvectors of `J`.
3. **Symmetry.** For any circuit whose gates and measurements commute with a
   symmetry (Clifford or not), `J` vanishes outside the neutral sector
   (proved, and tested with non-Clifford symmetric gates). In the symmetric
   cluster circuit, whether the charges `P_even`, `P_odd` belong to `G` is an
   order parameter for the trivial phase (read with probability 1 for
   `p_s > 0.4` at `p_u = 0.1, 0.3`, never in the SPT phase). In the SPT phase
   the hidden information is exactly 2 directions at each edge, it carries
   **both** charges (charge rank 2: the projective representation of the edge
   qubit), and the bulk hides nothing. Deep in the SPT phase (`p_u = 0.1`,
   `p_s = 0`, `N = 64`) this holds up to `T = 64 N`; closer to the boundary
   the edges are eventually read, at times that grow quickly with `N`.

## Experiment overview

| | |
| --- | --- |
| Scripts | `run_clifford.py` (`brickwork`, `cluster`, `longtime`), `analyse.py` (figures, `summary.json`) |
| Library | `QELM.evaluation.j_structure` (tests: `tests/test_j_structure.py`) |
| Haar data | single-circuit spectra of #413 (`N = 4, 6, 8`; 64, 32, 16 circuits; `S` = 8192, 16384, 2048 records) and unbiased moments of #407 (`N = 10`, 10 circuits, `S = 128`); periodic brickwork, `T = 4N`, no final readout |
| Clifford brickwork | periodic, `Z` measurement of each site with probability `p` after every step, `T = 4N`, no final readout; `N` = 16, 32, 64, 128 (300, 160, 64, 16 circuits), 11 values of `p` from 0.04 to 0.30 with nested masks |
| Symmetric cluster | open chain of #448 (`p_u` symmetric 3-site Cliffords, `p_s` `X_i`, `p_t` `Z X Z`), cuts `p_u = 0.3` (`N` = 32, 64, 128; 100, 48, 16 circuits) and `p_u = 0.1` (`N` = 32, 64; 100, 48), `p_s` = 0 to 0.6, `T = 2N`; long times at `(p_u, p_s)` = (0.1, 0), (0.2, 0), (0.2, 0.05), (0.5, 0.2), `N` = 16, 32, 64, 48 circuits, `T = N` to `64 N` |
| Input | one reference qubit per site (maximally mixed input), as in #346 and #448 |
| Seeds | 2026 (`numpy` generator keyed by seed, `N` and circuit index) |
| Issues / PRs | #477; builds on #407, #413, #445, #448 |

## Methodology

1. **Haar.** `PR` of each circuit from the unbiased `Tr J` and `Tr J^2`, then
   averaged over circuits. The spectra of `J_S` come from #413 (resolved at
   `N <= 6`, rank limited by `S` at `N = 8`).
2. **Clifford groups.** After the record, the stabilizers of the
   `2N`-qubit pure state (system and references) give `G` (supported on the
   references, the input side) and the stabilizers of the output alone
   (`subgroup_on`). Both have rank `N - Δ`.
3. **Budget of a region `A`.** With `r = rank G` and `s_X` the rank of the
   elements of `G` inside `X`: read `s_A`, destroyed `r - s_Ā`, hidden
   `g(A) = 2|A| - r + s_Ā - s_A` (`budget`). The three add to `2|A|`, the
   whole chain gives `(r, 2Δ, r)`, and `g(A) + g(Ā) = 2Δ` (tested). The
   hidden strings themselves are built by `hidden_strings` (tested to commute
   with `G` and to lie outside it).
4. **Distances.** `g(A) > 0` is monotone in `A`, so the smallest interval that
   holds a hidden string (contiguous distance) is found by bisection
   (`contiguous_distance`), on the input group and on the output group.
5. **Symmetry.** `charge_status` checks that `G` is neutral (an error if not)
   and whether each charge is in `G`; `hidden_charge_rank` is the rank of the
   `(P_even, P_odd)` charges carried by the hidden strings of a region.
   `charged_mass` measures the weight of a dense `J` on charged strings (used
   in the non-Clifford test).

Run: see the docstrings of `run_clifford.py` and `analyse.py`. The runs (about
7 MB of JSON) are in the project folder `j-structure/runs/`.

## Results and discussion

- **Haar: more directions than any commuting record**
  (`figures/haar_spectrum.png`). Panel (b) is the known purification
  transition of `Tr J`. Panel (c): `PR/(2^N - 1)` is below 1 only deep in the
  mixed phase (`p = 0.04`); its maximum is 2.19 (`p = 0.22`, `N = 4`), 3.71
  (`0.18`, `N = 6`), 6.48 (`0.22`, `N = 8`), 14.9 ± 2.8 (`0.17`, `N = 10`).
  The peak position drifts but stays in `0.17–0.22`. Panel (a): the ordered
  spectrum has the exact core at 1 (#413), then a tail that extends far
  beyond `k = 2^N - 1`. Since `PR > 2^N - 1` is impossible for commuting
  effects, this is a direct certificate that the records read
  **non-commuting** input observables, each only partially, a structure
  that Clifford circuits (and `Tr J`) cannot show. Note that
  `J = Tr[ρ₂ (P_a ⊗ P_b)]`, `ρ₂ = E_m[e_m ⊗ e_m]`, is the second moment of the
  ensemble of effects (the measurement channel of classical shadows); a flat
  spectrum, `PR = 4^N - 1`, would mean a 2-design, and the data stay far from
  it (`PR/(4^N - 1)` at most 13 % at `N = 4` and 2.5 % at `N = 8`).
- **Clifford brickwork: what the record does to a small region**
  (`figures/brickwork_budget.png`, `brickwork_profile.png`). Locally, the
  record mostly destroys: at `N = 128`, an interval of 4 sites has 5 to 11 %
  of its generators read for `p ≤ 0.08`, the rest destroyed, and almost
  nothing hidden. The hidden share appears only in intervals of 16 sites or
  more at `p = 0.06` (profile, a Page-like curve). Normalised by its mean
  `Δ/N`, the local hidden share falls by a factor 3 to 4 each time `N`
  doubles, in the whole mixed phase (panel b), and the median contiguous
  distance grows from 2 to 6 between `N = 16` and 128 (panel c, roughly
  `N^{1/2}`), on the input and the output side alike. The read share of a
  4-site interval rises smoothly with `p` and has no crossing (panel d).
- **Symmetric cluster: selection rule and charges**
  (`figures/cluster_symmetry_pu0.1.png`, `_pu0.3.png`). On `p_u = 0.1`
  (SPT then trivial, boundary `p_s ≈ 0.418` from #448): `Δ = 2`, no charge
  read, `g = 2` on each edge quarter and 0 in the bulk, charge rank 2, up to
  `p_s ≈ 0.25` at `N = 64`; then the charges are read (probability 0.94 at
  `p_s = 0.45`, 1 beyond). On `p_u = 0.3` (SPT, volume law, trivial):
  the charges are never read in the volume-law window either (0 at
  `N = 128` for `p_s = 0.15` to 0.25), but there the hidden information moves
  to the bulk (central half up to 4.5 hidden directions at `N = 128`) and the
  edge charge rank drops below 1. Charge readability separates trivial from
  the rest, and the charge carried by the hidden edge separates SPT from the
  volume law.
- **Long times** (`figures/cluster_longtime.png`). At `p_u = 0.1, p_s = 0`,
  `N = 64`: `Δ = 2` and no charge read up to `T = 64 N` in all 48 circuits.
  At `p_u = 0.2` the edges are eventually read (`Δ → 0`, charges read), at a
  time that grows quickly with `N` (half of the circuits read `P_even` at
  `T ≈ 10 N`, `45 N` and beyond `64 N` for `N = 16, 32, 64`, at `p_s = 0`).
  The volume-law point purifies too, also with a time growing with `N`. The
  SPT protection holds for long times but is finite-size: in a finite open
  chain, the edges are learned once correlations cross the chain.

**Limits.** Haar `N ≤ 10` (exact spectra only up to `N = 6`; `N = 10` from
10 circuits with `S = 128`). Clifford `N = 128` from 16 circuits. The SPT
results are for Clifford gates only; the selection rule holds for any
symmetric circuit (test), but the edge structure beyond Clifford is not
tested at large `N`. The distances are medians over circuits with `Δ > 0`
and are noisy at `N = 128`.

## Figures

![Haar spectrum](figures/haar_spectrum.png)

*`haar_spectrum.png` (`analyse.py`, #477, data of #407 and #413).* (a) Ordered
spectrum of `J` (median over circuits) against `k/(2^N - 1)`, at the `p`
closest to 0.17. (b) `Tr J/(2^N - 1)`. (c) `PR/(2^N - 1)`, mean over circuits
with standard error; dashed line: the bound of commuting effects.

![Brickwork budget](figures/brickwork_budget.png)

*`brickwork_budget.png`.* Periodic Clifford brickwork, `T = 4N`. (a) `Δ/N`.
(b) Hidden share of a 4-site interval divided by `Δ/N` (full: input side,
dashed: output side). (c) Median contiguous distance of the hidden code
(circuits with `Δ > 0`). (d) Read share of a 4-site interval.

![Brickwork profile](figures/brickwork_profile.png)

*`brickwork_profile.png`.* Read (blue), hidden (orange) and destroyed (grey)
shares of the `2l` generators of an interval of length `l`, `N = 128`.

![Cluster p_u = 0.1](figures/cluster_symmetry_pu0.1.png)

![Cluster p_u = 0.3](figures/cluster_symmetry_pu0.3.png)

*`cluster_symmetry_pu*.png`.* Symmetric cluster circuit, `T = 2N`, against
`p_s`. (a) `Δ`. (b) Probability that `P_even` is in `G`. (c) Hidden rank of
an edge quarter (mean of left and right, full) and of the central half
(dashed). (d) Rank of the charges carried by the hidden strings of the left
quarter. Dotted lines: phase boundaries of #448.

![Long times](figures/cluster_longtime.png)

*`cluster_longtime.png`.* `Δ` (top) and probability that `P_even` is read
(bottom) against `T/N` at four points of the phase diagram.
