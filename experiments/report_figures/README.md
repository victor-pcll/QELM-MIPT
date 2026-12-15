# Report figures on one homogeneous data set (#461)

Every Haar and Clifford figure of the report, and every `(p_c, ν)` quoted in
its text, is computed here from **exactly 1000 circuits per point**, on one
fixed grid of `p` per model, with all observables of a model taken from the
same circuits.

| Model | Sizes | Grid of `p` | Circuits per point | Source |
| --- | --- | --- | --- | --- |
| Haar | N = 4, 6, 8, 10, 12 | 13 values, 0.10–0.30 | 1000 (seeds 0–999) | `pc-nu-no-readout/i2/haar_N*_i2.json` |
| Clifford | N = 16, 32, 64, 128, 256, 512 | 18 values, 0.10–0.24 (step 0.0025 in 0.15–0.17) | first 1000 (seeds 0–999) | `pc-nu-no-readout/runs/clifford_N*.json` |

The data are read only through `QELM.evaluation.homogeneous` (tested in
`tests/test_homogeneous.py`): it keeps the first 1000 circuits of every point
and raises `HomogeneityError` if a size, a value of `p` or a circuit is
missing, instead of silently drawing a point on fewer circuits or another grid.
The Haar `i2` records use the same seeds as the first records of
`runs/haar_N*.json` (checked: `Δ₂` identical to 5e-7 at every N and p).

## Run

From the repository root, with `uv sync` and a LaTeX installation (`latex`,
`cm-super`, `dvipng`):

```bash
D=experiments/report_figures
uv run python $D/audit.py                      # counts per point, exits 1 if the set is incomplete
uv run python $D/fig_pc_nu_all.py              # all (p_c, nu) fits -> fig_pc_nu_all.json (run first)
uv run python $D/fig_haar_delta.py             # Haar Delta_2 (fit from fig_pc_nu_all.json)
uv run python $D/fig_haar_r2k1.py              # Haar R^2(K=1) (fit from fig_pc_nu_all.json)
uv run python $D/fig_haar_classification.py    # Haar one-shot classification
uv run python $D/fig_haar_i3.py                # Haar I_3, N = 4, 8, 12
uv run python $D/fig_clifford_delta.py
uv run python $D/fig_clifford_i3.py
uv run python $D/fig_clifford_classification.py
uv run python $D/fig_sm_haar_sheppard.py       # needs fig_haar_delta.json
uv run python $D/fig_fss_summary.py            # SM: (p_c, nu) points and Q maps
```

Outputs go to `$QELM_REPORT` (default `/mnt/project-files/rapport-epfl/figures_report`);
the runs are read from `$QELM_RUNS` (default `/mnt/project-files/pc-nu-no-readout`).
A first argument overrides the output folder. `overlap.py` reports overlapping
labels, insets and data; every figure above prints `ISSUES []`, except the Q
maps, where the colorbar is counted as an inset (expected).

## Not covered

Figures built on other experiments keep their own sample counts: the min-cut
panels (measurement masks, not circuits), the shot-budget panels and the
`(p, K)` map (spectra of #407: 1024, 384 and 48 circuits at N = 4, 6, 8) and
the error split of the SM (256 or 1024 circuits at N = 4).
