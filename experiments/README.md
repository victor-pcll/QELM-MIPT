# Experiment scripts

Bash scripts that launch QELM runs from the terminal. Each script fixes a set of
parameters, calls the Hydra entry point once per combination, and writes every
run to its own folder under `outputs/`, which git ignores (see `.gitignore`).

**Qubit counts (issue #235).** `N` is the number of system qubits, the
ancilla excluded: `N=6` with one ancilla simulates `N_total = 7` qubits, and
`N_VALUES` of the launchers lists system sizes. Before issue #235, `N`
counted the ancilla too; the sizes quoted below for results obtained then
(figures, timings, the sweeps of past issues) are in that old convention,
one more than the new `N` with one ancilla. The plot scripts read old run
folders in the new convention (`documentation/configuration.md`, "Runs
written before issue #235").

Next to `metrics.json`, every Python experiment script (`projective/`,
`QELM_Z/`, `QELM_M/`, `QELM_Q/`, `QELM_S/`, `charge_sharpening/`,
`purification/`, `learnability/`, `double_descent/`, `haar_readouts/`,
`per_p_convergence/`, `charge_variance/`) writes
`resolved_config.json`, the config of the run with every interpolation
evaluated (`QELM.utils.save_config`, issue #85). `.hydra/config.yaml` keeps the
formulas as written in `conf/`, such as `depth: ${int:${div:${N},2}}`;
`resolved_config.json` holds the values they gave, here `"depth": 3`, and is
written after the run, so a value the script sets in the config is included:

```python
import json
from pathlib import Path

cfg = json.loads(Path("outputs/.../resolved_config.json").read_text())
cfg["N"], cfg["N_total"], cfg["samples"]["train_size"]
```

## One README per experiment folder (issue #250)

Every experiment folder has its own `README.md`, a short scientific report
written from [`README_TEMPLATE.md`](README_TEMPLATE.md): the physical model
and the ML task, the protocol, the results with their numbers, and the
figures (in the folder's `figures/`) with captions. This file keeps the run
commands and every option of the launchers.

| Folder | Experiment | Role in the project |
| --- | --- | --- |
| [`QELM_Z/`](QELM_Z/README.md) | unitary QELM, ancilla from `<O_k>` | baseline, `p = 0` |
| [`projective/`](projective/README.md) | ancilla from a projective record | prototype of `QELM_M` |
| [`QELM_M/`](QELM_M/README.md) | charge sector from the record `M`, TFIM / Haar / Clifford | charge learning, double descent in the ratio |
| [`QELM_Q/`](QELM_Q/README.md) | charge `Q` from `<Z_k>` and `M` over `(p, h)`, Bayes ceilings, Bayes-Ridge FSS | charge learning (task 1A) |
| [`learnability/`](learnability/README.md) | Barratt et al. (2022), Fig. 2 | benchmark of charge learning |
| [`charge_sharpening/`](charge_sharpening/README.md) | Agrawal et al. (2024), Fig. 7 | benchmark of purification |
| [`haar_readouts/`](haar_readouts/README.md) | sector of a purifying reference qubit, many decoders | purification decoding (task 1B) |
| [`dehghani_decoder/`](dehghani_decoder/README.md) | Dehghani et al. (2023): purified reference qubit of a fixed Clifford circuit, ridge vs MLP vs Bayes on `M`, `M` + final readout, `M` + `<P_k>` + `<P_i P_j>` | why a linear readout of `M` fails (parities), purification decoding (task 1B) |
| [`nonlinear_M/`](nonlinear_M/README.md) | local label of a reference qubit from non-linear maps of `M` (XOR, `\|M\|`, pairs), Haar U(4) | why the linear QELM-M fails (#269) |
| [`early_layers/`](early_layers/README.md) | which rounds of `M` the linear QELM-M reads: weights, signal share, windows, ablation, exact bounds, Haar U(4) and U(1) | the early-layers hypothesis, with proofs (#288) |
| [`bloch_purity/`](bloch_purity/README.md) | Bloch vector and purity of a reference qubit from `M` and the state, Haar U(4) | tomography and purity of the local encoding (#277), size dependence, nonlinear readouts and variance probe (#282) |
| [`characteristic_p/`](characteristic_p/README.md) | crossing of the QELM with Bayes on `M` and minimum of the QELM, against `p N T`, four encodings | where the state readout hands over to the record (#285) |
| [`pnt_decay/`](pnt_decay/README.md) | exact signal of the record-averaged state, light-cone volume `V_feat`, sampled noise, oracle linear readout and Gaussian prediction, Haar U(4) | why the state readout decays with `p N T` (#305) |
| [`fourier_expressivity/`](fourier_expressivity/README.md) | exact Fourier coefficients of the record and readout features on the `3^N` Bloch monomials: rank, degree profile, `d_eff`, selection rules; Haar, U(1), Z2, Clifford | which functions of the input the QELM can read across the MIPT (#309) |
| [`operator_cones/`](operator_cones/README.md) | operator light cones of monitored Haar U(4) circuits: outcome-averaged Pauli weight (N = 41), exact trajectory-resolved Pauli weight of a reference qubit and purification (N = 8, 10), Krylov chain of the Floquet channel, Parker et al. `b_n`, one operator in the circuits of #314 (exact span N <= 7, one sampled branch N = 10, 12) | does operator growth (OTOC, Krylov) see the MIPT (#315) |
| [`pauli_bloch/`](pauli_bloch/README.md) | pedagogical figures, no simulation campaign: Pauli strings as Bloch/Fourier monomials of the dense encoding, change-of-basis and Gram matrices, numerical check, reconstruction of a feature, Pauli weight = frequency | the dictionary behind the Fourier framework (#364), the PTM as the Fourier kernel (#369) |
| [`effect_rank/`](effect_rank/README.md) | exact rank of the effect space against `p`, one fixed circuit and mask per seed, Haar / U(1) / Z2 / Clifford, angle and dense encodings | which functions of the input the record can reach at all (#313) |
| [`mincut_pedagogy/`](mincut_pedagogy/README.md) | pedagogical drawings of the min cut on the circuit (`N = 4`, with and without final readout), mean `C` against `p` up to `N = 32` with exact Haar ranks, `S_0` of Skinner, Ruhman and Nahum by min cut | how `rank <= 2^C` works before large campaigns (#383) |
| [`per_p_convergence/`](per_p_convergence/README.md) | accuracy of the QELM ridge against the trajectories per `p`, 20 Haar circuits | statistics of the readout, sizing of the scaling campaign |
| [`clifford_state_readout/`](clifford_state_readout/README.md) | `S_R` and purity of the reference qubit from the final Clifford state, ridge / quadratic / MLP | can a readout of the state probe purification (#292) |
| [`clifford_collapse_map/`](clifford_collapse_map/README.md) | heat map of the collapse quality of `Delta` over `(p_c, nu)`, Clifford runs up to `N = 128` | which `(p_c, nu)` collapse the Clifford MIPT best (#346) |
| [`haar_collapse_map/`](haar_collapse_map/README.md) | exact `W(m)` and `Delta` on the periodic Haar brickwork, `N = 4` to 12: crossings, collapse and `(p_c, nu)` quality map | does `Delta` recover the literature Haar `p_c` and `nu` (#348) |
| [`bipartite_entropy/`](bipartite_entropy/README.md) | entanglement profile `S(l)` and `I3` of the references after the full readout (Clifford `N = 16`-256, Haar backward trajectories `N = 8`-20): crossings, collapse, `(p_c, nu)` quality map, `alpha(p)` | does the bipartite entropy of the effect dictionary give the same `p_c`, `nu` as `Delta` (#358) |
| [`symmetry_regimes/`](symmetry_regimes/README.md) | QELM on the state, on `M` and on both, and Bayes on `M`, for six gate families (Haar, Clifford, U(1), Z2, dipole, diagonal), four encodings and the Z or X label of `R` | which tasks put the label in the state, which in the record (#311) |
| [`z2_parity/`](z2_parity/README.md) | global parity of a monitored Z2-symmetric brickwork, exact Bayes decoder that knows `U` vs ridge on `M`, `N = 4` to 16, crossings, collapse, learning time, `I3` of the same circuits | Z2 analogue of charge sharpening: does a decoder that knows the circuit see a transition (#433) |
| [`charge_variance/`](charge_variance/README.md) | per-trajectory `Var(Q)` from the final U(1) state, linear / two-point / quadratic readouts | can a readout of the state probe charge sharpening (#299) |
| [`QELM_S/`](QELM_S/README.md) | entanglement entropy and phase label, TFIM vs Floquet / Haar / U(1) | Floquet vs continuous, phase classification (task 1C) |
| [`diagnostics/`](diagnostics/README.md) | chaos and locality of every reservoir | why a reservoir shows the MIPT or not |
| [`double_descent/`](double_descent/README.md) | MNIST with a QELM readout | statistics of the readout |
| [`purity_recognition/`](purity_recognition/README.md) | pure vs maximally mixed input from `K` shots, pair statistic, Haar `N` = 4-8 (moments to 10) | does a state-phase recognition task see the MIPT (task 2, #427) |
| [`example/`](example/README.md) | test sweep and template script | smoke test |

## Run the test experiment

From the repository root, after `uv sync`:

```bash
./experiments/example/test_experiment.sh
```

It runs `main.py` on the TFIM for `N` in `4 6` and `seed` in `0 1`, four runs in
a few seconds. Each run lands in
`outputs/test_experiment/<date_time>/N<N>_seed<seed>/` with:

- `checkpoint.npz`: the checkpoint written by the pipeline;
- `main.log`: the run log;
- `.hydra/config.yaml`: the full composed config, so the run can be reproduced;
- `.hydra/overrides.yaml`: the overrides given on the command line.

Set `OUT_ROOT` to write elsewhere: `OUT_ROOT=/tmp/qelm ./experiments/example/test_experiment.sh`.

## Run the projective-readout experiment

```bash
./experiments/projective/projective_readout.sh
```

It runs `experiments/projective/projective_readout.py` for `N` in `4 6` with `seed=0` and
200 samples (`L=1000 ./experiments/projective/projective_readout.sh` for more).
Each run lands in `outputs/projective_readout/<date_time>/N<N>_seed<seed>/` with
`projective_readout.npz` (`Phi`, `Y`, `M`, `X`, `y_test`, `y_pred`, `W`),
`metrics.json` (NMSE, R2) and `.hydra/config.yaml`.

## Run the simple QELM experiment

```bash
./experiments/QELM_Z/exp_QELM_Z.sh
```

It runs `experiments/QELM_Z/exp_QELM_Z.py` for `N` in `4 6` with `seed=42`, 500 samples and
the default `training.alpha=1e-3` of `conf/training/regression/ridge.yaml` (`L=1000 ALPHA=1e-2 ./experiments/QELM_Z/exp_QELM_Z.sh`
to change them). No measurement during the evolution: the readout learns the
ancilla `<Z_0>` from the system observables `<Z_k>, <Y_k>, <X_k>` after
`U(t)`. Each run lands in `outputs/exp_QELM_Z/<date_time>/N<N>_seed<seed>/` with
`exp_QELM_Z.npz` (`X`, `Y`, `y_test`, `y_pred`, `W`), `metrics.json` (NMSE, R2)
and `.hydra/config.yaml`.

## Run the QELM experiment on the measurement record (work in progress)

```bash
./experiments/QELM_M/exp_QELM_M.sh
```

It runs `experiments/QELM_M/exp_QELM_M.py` for every combination of
`N_VALUES` (default `4`), `SEEDS` (default `42`) and `P_VALUES`
(`projective_measurement.p`, default `0.1 0.3 0.5 0.8 1.0`), with `L=12`
samples per run by default. Each list is an environment variable:

```bash
L=500 SEEDS="42 43 44" P_VALUES="0.0 0.2 0.5 1.0" ./experiments/QELM_M/exp_QELM_M.sh
```

The evolution time is split into `projective_measurement.nbr_time_evolution`
steps (default 5, set in `conf/training/measurements/projective.yaml`,
independent of `N`), and the system
qubits are measured after each step. The features are this measurement record
`M`, of shape `(nbr_time_evolution, N)` per
sample, instead of the observables; an unmeasured qubit (`p < 1`) counts as 0.
The target is the outcome ±1 of the ancilla `R` measured in Z at the end.
`R` is a reference qubit that the TFIM does not act on, so this label is the
charge sector the system started in, ±1 with probability 1/2 whatever `p`
(issue #104). No Bayes ceiling is reported (issue #195): the former
`accuracy_optimal`, `sign(<Z_0>)` on the exact state of `R`, used
`P(Y | rho_R)` while the readout only sees `M`, so it was removed with `<Z_0>`.
Each run lands in `outputs/exp_QELM_M/<date_time>/N<N>_seed<seed>_p<p>/`.

`H_VALUES` sweeps the transverse field `TFIM.h`, in units of `TFIM.J = 1`
(issue #174); each run then lands in `N<N>_h<h>_seed<seed>_p<p>/`. Unset, the
field of the config applies (`h = 10 J`). It needs `MODEL=TFIM`: a circuit has
no field, and the launcher stops before any run.

```bash
H_VALUES="1 10" N_VALUES="4 6" L=500 ./experiments/QELM_M/exp_QELM_M.sh
```

Besides the ancilla and system entropies, every run records `S_half`, the von
Neumann entropy of the first `N // 2` system qubits in the final state, and
its mean `S_half_mean` in `metrics.json` (issue #174).

`notebooks/results/02_QELM_M_analysis.ipynb` runs this sweep in its own
folder, `outputs/QELM_M/<date_time>/` (issue #151), with one progress bar for the whole sweep (`QELM.utils.run_with_progress`), reads the
run folders back with `QELM.utils.load_sweep` and plots the metrics against
`p`, averaged over the seeds with the standard error as error bars, in two
figures (issue #174): the performance of the readout (`performance_vs_p.png`
and `.json`) and the entanglement of the final state (`entanglement_vs_p.png`
and `.json`), both in the sweep folder. Its last section sweeps `p` again for
`h = J` and `h = 10 J` and `N = 4, 6`, in `outputs/QELM_M_h/<date_time>/`, and
plots the accuracy, the R2 and `S_half` against `p` (`scaling_vs_p.png`).

### Sample-to-parameter ratio sweep (issue #96)

```bash
./experiments/QELM_M/exp_QELM_M_ratio.sh
```

It runs `experiments/QELM_M/exp_QELM_M_ratio.py`, the same experiment with
the number of training samples set by the ratio
`alpha_ratio = n_train / n_params` (`experiment.alpha_ratio`, config
`conf/QELM_M_ratio.yaml`), where `n_params = nbr_time_evolution * N + 1` is
the number of weights of the ridge readout (21 at `N = 4`, 5 steps). The script sets
`samples.train_size = round(alpha_ratio * n_params)` and
`samples.L = train_size + n_test`, with a test set of fixed size
`experiment.n_test` (default 200), checks that `X` has `n_params` columns,
then runs `exp_QELM_M.run`. `alpha_ratio < 1` is underdetermined and needs a
ridge penalty `training.alpha > 0` (the script stops otherwise);
`alpha_ratio` and `training.alpha` are independent keys. The launcher sweeps
`ALPHA_RATIOS` (default `0.5 1.0 1.5 2.0 5.0 10.0`), `P_VALUES`, `SEEDS` and
`N_VALUES`:

```bash
SEEDS="42 43 44" P_VALUES="0.2 0.5 1.0" ./experiments/QELM_M/exp_QELM_M_ratio.sh
```

Each run lands in
`outputs/exp_QELM_M_ratio/<date_time>/N<N>_seed<seed>_p<p>_a<alpha_ratio>/`
with the files of `exp_QELM_M`, `metrics.json` adding `alpha_ratio`,
`n_train`, `n_params` and `train_ratio`, and `config_used.yaml`, the config
with the sample counts actually used (Hydra writes `.hydra/config.yaml`
before the script sets them). `notebooks/results/03_QELM_M_alpha_ratio.ipynb`
runs the sweep in `outputs/QELM_M_ratio/<date_time>/` and plots the test
NMSE, R2 and balanced accuracy against the ratio, one row of panels per `N`,
with the interpolation threshold `alpha_ratio = 1` dashed
(`metrics_vs_alpha_ratio.png` and `.json` in the sweep folder). Its default
grid is `p` from 0 to 1 and `alpha_ratio` from 0.25 to 10 on a log scale, and
its last section draws one heatmap per metric (NMSE, R2, accuracy, balanced
accuracy) and per `N`, `alpha_ratio` on the x axis and `p` on the y axis, with
`alpha_ratio = 1` dashed (`heatmaps_p_alpha_ratio.png` and `.json`, issues
#164 and #167).

A run that fails (a segmentation fault is exit code 139) does not stop the
sweep (issue #168): it is tried again, up to `MAX_ATTEMPTS` times
(default 2), then listed in `failed_runs.txt` in the sweep folder. A run
whose folder already holds `config_used.yaml`, the last file a run writes, is
skipped, so launching again with the same `OUT_DIR` (`RESUME` in the
notebook) completes an interrupted sweep without redoing the finished runs.

### Haar and Clifford dynamics (issue #171)

`models=haar_circuit` and `models=clifford_circuit` replace the TFIM of
`exp_QELM_M` (and so of `exp_QELM_M_ratio`) by a brickwork circuit on the
system qubits: Haar-random two-qubit gates of U(4), or two-qubit Clifford
gates drawn uniformly from the 11 520 elements of the group
(`QELM.models.circuits`). Each time-evolution step applies `layers_per_step`
brickwork layers (default 1, each a full period, even then odd bonds), each
with its own gates, and every sample gets new gates, as every TFIM sample
gets a new disorder (`fixed_instance: false`). The initial state, the
measurements, the record, the target and the scores are those of the TFIM
run. Both launchers take the model from `MODEL`:

```bash
MODEL=clifford_circuit P_VALUES="0.2 0.5 1.0" ./experiments/QELM_M/exp_QELM_M_ratio.sh
```

`notebooks/results/05_QELM_M_circuits.ipynb` runs the ratio sweep once per
model in `outputs/QELM_M_circuits/<date_time>/<model>/`, draws the curves
and heatmaps of notebook 03 for each, and compares the three dynamics
(`comparison_models.png`): the balanced accuracy of the readout against
`p`, and the NMSE against the ratio. Its last section runs the same sweep of the two circuits with one
fixed draw of their gates per seed (`EXTRA_OVERRIDES="<model>.fixed_instance=true"`,
any Hydra overrides added to every run of the ratio launcher), in
`<model>_fixed/`, and compares the two (`comparison_fixed_circuit.png`).

## Run the QELM experiment on the charge Q under intermediate measurements (issue #163)

```bash
./experiments/QELM_Q/exp_QELM_Q.sh
```

It runs `experiments/QELM_Q/exp_QELM_Q.py` for every combination of
`N_VALUES` (default `4`), `H_VALUES` (the transverse field `TFIM.h`, default
`10`, i.e. `10 J`), `T_VALUES` (the total time `evolution.t`, default `10`,
i.e. `10 / J`), `SEEDS` (default `42`) and `P_VALUES`
(`projective_measurement.p`, default `0.0 0.2 0.5 0.8 1.0`) and `FINAL_VALUES`
(`projective_measurement.final_measurement`, default `false`), with `L=200`
samples per run by default. The ancilla `R` is measured in Z first, which
fixes the charge sector of the system: the target is that charge,
`Y = Q` (`N // 2` or `N // 2 - 1`). The system evolves in
`projective_measurement.nbr_time_evolution` steps (default 5), and **between**
two steps each system qubit is measured in Z with probability `p`; by
default there is no measurement after the last step, and
`final_measurement=true` adds one, so that the features are read right after
a collapse. The features are only the final
`<Z_k> = Tr(Z_k rho)` of the system qubits, never the outcomes. The primary
metric is `accuracy` (the prediction on the right side of the midpoint of the
two charges), with `accuracy_baseline` and `balanced_accuracy` as in
`exp_QELM_M`, plus `S_half_mean`, the mean half-system entanglement entropy of
the final state. The readout is also fitted, separately, on five other
feature sets of the same final states, `<X_k>`, `<Y_k>` and the correlators
`<X_i X_j>`, `<Y_i Y_j>`, `<Z_i Z_j>` and the cross correlators
`<X_i Y_j>`, `<Y_i X_j>` (set `XY`) (`accuracy_<name>`, `r2_<name>` in
`metrics.json`). Three more readouts add the record `M` of the intermediate
measurements (±1 for a measured qubit, 0 otherwise, as in `exp_QELM_M`) to
the input: `M` alone, and `phi = [M, X]` with `X` the `<Z_k>` (`M_Z`) or the
`<X_i X_j>` (`M_XX`) (issue #179); the record is saved as `M` in the `.npz`. The measurements draw from their own generator, so at
`p = 0` the run is exactly the standard QELM, one unitary `exp(-i H t)` per
sample. Each run lands in
`outputs/exp_QELM_Q/<date_time>/N<N>_h<h>_t<t>_final<final>_seed<seed>_p<p>/`.

Every run also logs two K-NN accuracies on the same `<Z_k>` and split
(issue #213): `bayes_estimate_knn_euclidean` (Euclidean, with `CustomKNN`;
the `bayes_estimate_knn` ceiling below is the same rule from scikit-learn) and
`bayes_estimate_knn_mahalanobis` (the metric is the pseudo-inverse of the
covariance `Sigma` of the training `<Z_k>`), with `knn_covariance_rank` and
`knn_covariance_cond` (largest / smallest kept eigenvalue of `Sigma`).
`experiments/QELM_Q/plot_knn_metrics.py` compares them with the ridge readout
on a sweep of one `N`, against `p` (one panel per `h`) and against `h` (one
panel per `p`), and plots `knn_covariance_cond`; the runs with
`final_measurement=true` are open squares:

```bash
OUT_DIR=outputs/QELM_Q_knn N_VALUES=8 H_VALUES="0.5 1 2 5 10" SEEDS="42 43" \
    P_VALUES="0.0 0.2 0.4 0.6 0.8 1.0" L=300 ./experiments/QELM_Q/exp_QELM_Q.sh
OUT_DIR=outputs/QELM_Q_knn N_VALUES=8 H_VALUES="0.5 1 2 5 10" SEEDS="42 43" \
    P_VALUES=1.0 FINAL_VALUES=true L=300 ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/plot_knn_metrics.py outputs/QELM_Q_knn
```

`notebooks/results/04_QELM_Q_measurements.ipynb` checks the `p = 0` baseline,
runs the sweep in `outputs/QELM_Q/<date_time>/` and plots the accuracy, R2
and `S_half` against `p` for each `N` and `h`, one row of panels without and
one with the final round, then the accuracy of each feature set
(`accuracy_by_observable_<setting>.png`), and finally sweeps the evolution
time at `N = 6` in its own folder `outputs/QELM_Q_time/<date_time>/`
(`accuracy_vs_p_time.png`) (`accuracy_vs_p.png` and
`.json` in the sweep folder).

`notebooks/results/06_QELM_Q_observables_p_h.ipynb` (issue #179) runs the
same launcher over a 2D grid of `P_VALUES` (0 to 1) and `H_VALUES` (0 to
3 J), for `N = 4, 6`, in `outputs/QELM_Q_p_h/<date_time>/`, and plots the
accuracy and R2 of the readouts on `<Z_k>` and on `<X_i X_j>` against `p`
(`metrics_vs_p.png`), against `h` (`metrics_vs_h.png`) and as heatmaps over
the `(p, h)` plane (`heatmaps_p_h.png`), then the same three figures for the
readouts on `M`, `[M, <Z_k>]` and `[M, <X_i X_j>]` (`*_record.png`). Each run is small enough to be
fastest on a single thread: the notebook sets `OMP_NUM_THREADS=1`, which
made a run at `N = 6` about 6 times faster.

`notebooks/results/08_QELM_Q_linear_observables.ipynb` (issue #191) calls
`exp_QELM_Q.run` in its own process at `p = 0` with one evolution step, the
unitary QELM, for datasets of increasing size (`samples.L` = 100, 500, 2000,
5000, one seed per size) at `h = 10 J` and `h = J`, in
`outputs/QELM_Q_linear/<date_time>/h<h>_n<L>/`. It splits the features into
`<Z_k>`, `<Y_k>`, `<X_k>`
(`QELM.evaluation.feature_distribution.linear_observables`), refits the
ridge readout of `Q` on each Pauli alone, and superimposes the histograms of
one `<Z_k>` for the different sizes (`QELM.utils.plots.draw_histograms`),
separately for the samples of charge `Q1`, of charge `Q2` and for both, each
panel with its Gaussian fit. It also measures the convergence of the
empirical laws (Kolmogorov-Smirnov distance to the largest dataset) and
their shape. `H` conserves the parity of the system and each sector has a
definite parity, so `<X_k>` and `<Y_k>` are exactly 0.

`experiments/QELM_Q/plot_knn.py` (issue #214) fits K-NN classifiers of `Q`
on the `<Z_k>` of every run of a sweep, with the split of the ridge readout,
and writes two figures in the sweep folder: `knn_parity_vs_p.png`, the
accuracy of scikit-learn's `KNeighborsClassifier(round(sqrt(n_train)),
weights="distance")` and of the NumPy `CustomKNN` against `p`, with the
fraction of test points they classify the same way and the fraction with a
tie at the `K`-th neighbor; and `knn_K_vs_p.png`, the accuracy of `CustomKNN`
for several `K` (`--K`, default `1 5 sqrt 3sqrt`) with the ridge readout.
The accuracies of every run go to `knn_runs.json`; the sweep must hold a
single field `TFIM.h`. The figures of the PR come from:

```bash
OMP_NUM_THREADS=1 N_VALUES="4 6 8" H_VALUES=1 FINAL_VALUES="false true" \
  SEEDS="42 43 44" L=500 \
  P_VALUES="0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0" \
  ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/plot_knn.py outputs/exp_QELM_Q/<date_time>
```

### Bayes-Ridge on the record `M`, finite-size scaling (issue #233)

Every run of `exp_QELM_Q.py` also reads the charge from the record `M` alone
with a two-step pipeline (`QELM.evaluation.bayes_ridge`): for each charge the
log-likelihood `log P(M | Q)` of a generative model, the fully scrambled limit
of the symmetric exclusion process of Barratt et al. 2022 (before each round
the configuration is uniform on charge `Q`, with a leak `epsilon = 1e-3` per
round), then a ridge on the two log-likelihoods. It logs
`accuracy_M_bayes_ridge` (with its balanced accuracy and R2) and
`accuracy_M_bayes`, the Bayes rule of the model alone on the same test
samples. `BALANCED=true` (`samples.balanced=true`) imposes the outcome of the
ancilla, `Q1, Q2, Q1, ...`, so that each sector gets exactly half of the
samples. `experiments/QELM_Q/plot_bayes_ridge_fss.py` draws the accuracy
against `p` for every `N`, next to the SEP Bayes accuracy of the random U(1)
circuit of `experiments/learnability/` at the same `N` (no ancilla there), and tests an
asymptotic behavior in `N` (fits `A_N = A_inf + c / N`, gaps between sizes,
crossings of the curves, steepest slope against `N`). The figures of the PR
come from the commands below, written in the convention of issue #235 (`N`
the number of system qubits; the PR ran `N_VALUES="12 10 8 6"` when `N`
still counted the ancilla, the same systems):

```bash
OMP_NUM_THREADS=1 OUT_DIR=outputs/fss233/tfim N_VALUES="11 9 7 5" \
  SEEDS="42 43" P_VALUES="0.0 0.05 0.1 0.2 0.3 0.4 0.6 0.8 1.0" \
  FINAL_VALUES=true BALANCED=true STATE=vector L=2000 MAX_JOBS=4 \
  ./experiments/QELM_Q/exp_QELM_Q.sh
# The SEP reference at the same N, with the 5 rounds of the TFIM run
# (sep_matched) and with the t_f = N steps of the paper (sep_paper).
for N in 5 7 9 11; do for P in 0.0 0.05 0.1 0.2 0.3 0.4 0.6 0.8 1.0; do
  uv run python experiments/learnability/learnability.py N=$N samples.L=8000 learnability.n_boot=50 \
    learnability.p=$P learnability.depth=5 learnability.measure_every=period \
    hydra.run.dir=outputs/fss233/sep_matched/N${N}_p$P
  uv run python experiments/learnability/learnability.py N=$N samples.L=8000 learnability.n_boot=50 \
    learnability.p=$P hydra.run.dir=outputs/fss233/sep_paper/N${N}_p$P
done; done
uv run python experiments/QELM_Q/plot_bayes_ridge_fss.py outputs/fss233/tfim \
  --sep outputs/fss233/sep_matched outputs/fss233/sep_paper
```

With 5 rounds at every `N` the accuracy falls toward 1/2 as `N` grows, as
`N**-1/2`: the scrambled model predicts `d'^2 ~ 4 R p / ((1 - p) N)`. With
`R = N` rounds at a fixed step `dt = 2 / J` (so `evolution.t = 2 N`),
`d'` no longer depends on `N` and the accuracy reaches a limit,
`Phi(sqrt(p / (1 - p)))`; the follow-up sweep of the PR:

```bash
for N in 11 9 7 5; do for SEED in 42 43; do
  for P in 0.0 0.05 0.1 0.2 0.3 0.4 0.6 0.8 1.0; do
    uv run python experiments/QELM_Q/exp_QELM_Q.py N=$N seed=$SEED \
      samples.L=2000 samples.balanced=true \
      projective_measurement.final_measurement=true \
      projective_measurement.p=$P projective_measurement.nbr_time_evolution=$N \
      TFIM.h=10 evolution.t=$((2 * N)) state_representation=vector \
      hydra.run.dir=outputs/fss233/tfim_rN/N${N}_seed${SEED}_p$P
done; done; done   # seed 42 only at N = 11, for time
uv run python experiments/QELM_Q/plot_bayes_ridge_fss.py outputs/fss233/tfim_rN \
  --sep outputs/fss233/sep_paper --out outputs/fss233/figures_rN
```

#### Effect of the step `dt` on the collapse (issue #253)

The collapse on `Phi(d' / 2)` assumes that the reservoir forgets the previous
round before the next one. At a fixed number of rounds `R = 5`, the sweep below
changes the step `dt = t / 5` through `T_VALUES`, from far below the scrambling
time (`t_scr ~ 2.25 / J`, issue #243) to about it. `STEP=haar_u1`
(`unitary_step=haar_u1`) replaces the TFIM step by a Haar U(1) unitary, an
independent Haar block on each charge sector drawn anew at each step: the
scrambled model realized exactly, the control. `plot_dt_collapse.py` draws the
accuracy against `p` and against `d' / 2` for each `dt`, and the gap to the
control.

```bash
OMP_NUM_THREADS=1 OUT_DIR=outputs/dt253/tfim N_VALUES="5 7 9 11" \
  T_VALUES="0.5 1.5 5 10" SEEDS="42 43" P_VALUES="0.1 0.2 0.4 0.6 0.8" \
  FINAL_VALUES=true BALANCED=true STATE=vector L=2000 MAX_JOBS=4 \
  ./experiments/QELM_Q/exp_QELM_Q.sh
OMP_NUM_THREADS=1 OUT_DIR=outputs/dt253/haar STEP=haar_u1 N_VALUES="5 7 9 11" \
  T_VALUES=10 SEEDS="42 43" P_VALUES="0.1 0.2 0.4 0.6 0.8" \
  FINAL_VALUES=true BALANCED=true STATE=vector L=2000 MAX_JOBS=4 \
  ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/plot_dt_collapse.py outputs/dt253/tfim \
  --haar outputs/dt253/haar --out outputs/dt253/figures
```

### Run many runs at once: `MAX_JOBS` (issue #199)

By default the launcher runs one run after the other. `MAX_JOBS=n` puts the
whole grid in a bounded queue (`xargs -P n`): the runs start in the order of
the loops, and a new one starts only when one of the `n` running ones ends,
so there are never more than `n` alive. `JOBS`, the former name, still works
when `MAX_JOBS` is not set.

```bash
OMP_NUM_THREADS=1 MAX_JOBS=6 N_VALUES=11 STATE=vector \
  ./experiments/QELM_Q/exp_QELM_Q.sh
```

- **Memory sets `n`, not the cores.** With the density matrix
  (`STATE=density`, the default), a run at `N = 11` (`N_total = 12` with
  the ancilla) holds `4096 x 4096`
  complex matrices, about 1 to 1.5 GB: on 16 GB of RAM, use at most 6 to 8
  jobs. The state vector (`STATE=vector`) needs far less, and there the
  number of cores is the limit. Set `OMP_NUM_THREADS=1` so that each run
  uses one core.
- **A failed run does not stop the sweep.** A Python error, or a run killed
  by the kernel when the machine runs out of memory (exit 137, `SIGKILL`),
  is written to `<sweep folder>/failed_runs.txt` (`exit <code>: N h t final
  seed p`) and the other runs go on. At the end the launcher prints that
  list and exits with 1; if nothing failed, the file is removed. Rerun only
  the failed points, with a smaller `MAX_JOBS` if they ran out of memory.
- **No two runs write the same file.** Each run writes only into its own
  folder `N<N>_h<h>_t<t>_final<final>_seed<seed>_p<p>/` (`hydra.run.dir`):
  its `.npz`, `metrics.json`, `resolved_config.json`, log and `.hydra/`. The
  only shared file is `failed_runs.txt`, where each failure appends one
  short line, which the system writes in one piece. A grid that lists the
  same value twice (`P_VALUES="0.5 0.5"`) would give two runs one folder,
  so the launcher refuses it.

**On a cluster (Slurm).** The queue maps to a job array: one array task per
line of the grid, and `%n` plays the role of `MAX_JOBS`. A sketch, for one
`N` and `h`, with the grid over `seed x p`:

```bash
#!/usr/bin/env bash
#SBATCH --array=0-104%8          # 5 seeds x 21 p = 105 tasks, 8 at a time
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G                 # per task, N = 11 with the density matrix
SEEDS=(42 43 44 45 46)
P_VALUES=($(seq 0 0.05 1))
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 21))]}
p=${P_VALUES[$((SLURM_ARRAY_TASK_ID % 21))]}
OMP_NUM_THREADS=1 N_VALUES=12 H_VALUES=1 SEEDS=$SEED P_VALUES=$p \
  OUT_DIR=outputs/exp_QELM_Q/$SLURM_ARRAY_JOB_ID \
  FAILED_LOG=logs/failed_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt \
  ./experiments/QELM_Q/exp_QELM_Q.sh
```

Each task runs the launcher on a grid of one point, into the same
`OUT_DIR`, so the folders land side by side as with `MAX_JOBS` and the
notebooks read them the same way. The tasks share that folder, so each one
gets its own `FAILED_LOG` (by default `<sweep folder>/failed_runs.txt`, which
a task that succeeds removes); Slurm also tracks the failures itself
(`sacct -j <job id>`).

### Bayes ceilings of the accuracy on `<Z_k>` (issue #202)

Every run of `exp_QELM_Q.py` also writes three ceilings of the ridge
`accuracy`, on the same split and the same `<Z_k>`
(`src/QELM/evaluation/bayes_optimal.py`): `bayes_estimate_qda`, a quadratic
discriminant analysis written in NumPy (one Gaussian per charge sector,
checked against scikit-learn in `tests/test_bayes_optimal.py`),
`bayes_estimate_gmm`, the Bayes rule with a mixture of 3 Gaussians per
sector (`GaussianMixtureBayes`, seeded with the seed of the run), and
`bayes_estimate_knn`, `sqrt(train_size)` nearest neighbors weighted by
distance. Where the ridge accuracy falls to 0.5, ceilings at 0.5 mean the
two sectors overlap (decoherence), ceilings well above 0.5 mean the charge
is still in `<Z_k>` but not linearly (learnability transition). At high `p`
the measured qubits split a sector into several clusters, which one
Gaussian blurs: there the QDA can fall below the ridge readout, and the
mixture and the K-NN are the ceilings to read. After a sweep over `N` and
`p`, with 500 samples per run so that these clusters are dense enough to
see,

```bash
N_VALUES="4 6" H_VALUES=1 P_VALUES="0 0.5 1" L=500 ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/plot_bayes_ceiling.py outputs/exp_QELM_Q/<date_time>
```

writes, each with its `.json`:

- `bayes_ceiling.png`: the ridge accuracy against `p` per `N`, with the QDA
  ceiling dashed, the GMM one dotted and the K-NN one dash-dotted in the
  same color (`--no-ceilings` draws the ridge alone);
- on the PCA plane of the test `<Z_k>`, one panel per `(N, p)`, the samples
  colored by sector and: `qda_contours.png`, the 1 and 2 sigma ellipses of
  the QDA Gaussians; `gmm_contours.png`, the contour lines of the mixture
  density of each sector and the 1 sigma ellipse of each component;
  `ridge_regions.png` and `knn_regions.png`, the decision regions of the
  ridge readout and of the K-NN on the plane, with their misclassified test
  samples crossed. The regions are the slice of a classifier of all `N`
  coordinates by the plane through the mean of the samples, so a sample far
  from the plane can lie in the region of the other class and still be
  right; the crosses are the true mistakes.

### PCA of the feature spaces `[M]`, `[M, Z]` and `[Z]` (issue #225)

`experiments/QELM_Q/plot_pca.py` shows how the geometry of three feature
spaces of `exp_QELM_Q.py` changes with `p`, for one size (`--N`, default 8):
the measurement record `M` (`features_M`), the record next to the final
`<Z_k>` (`features_M_Z`) and the `<Z_k>` alone (`features_Z`). For each run
the principal axes are fitted on the training samples only
(`QELM.evaluation.pca.fit_pca`, bias column dropped, no standardization) and
the test samples are projected on them (`--samples all` for every sample).
At `p = 0` the record is all zeros: the PCA has no direction at all, and the
panel says so and draws every sample at the origin instead of arbitrary axes.

```bash
N_VALUES=8 P_VALUES="0.0 0.5 1.0" DELTA=200 STATE=vector MAX_JOBS=3 \
    ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/plot_pca.py outputs/exp_QELM_Q/<date_time>
```

writes `pca_feature_spaces.png` and its `.json` (the projected samples of
each panel, the variances, explained shares and rank of its PCA, and the
ridge accuracy of that feature set): one row per feature space, one column
per `p`, colored by charge sector, each panel titled with the ridge accuracy
of its feature set. `--components 3` draws the first three components in 3D
(`pca_feature_spaces_3d.png`). The PCA keeps the directions of largest
variance, not those that separate the sectors: a feature set can be
linearly separable (ridge accuracy 1) along a direction of small variance
that the plane does not show, which is what `[M]` does at `p = 1`, where
the charge is the sum of the outcomes of a round.

Two more figures, from the same command, show where a ridge accuracy of 1
comes from when the PCA plane is a blur. `record_sum_direction.png` draws
`[M]` and `[M, Z]` against the unit vector `u` that sums the record
(`sum_direction`), with the share of the training variance along `u` and
the cosine between `u` and the ridge weights: at `p = 1` every qubit is
measured in every round, each round sums to `N - 2 Q`, and the sectors fall
on two vertical lines of a direction holding about 2 % of the variance.
`ridge_outputs.png` draws the histogram of the ridge output `phi . W` on the
test samples, by sector, with the decision threshold: an accuracy of 1 is
two histograms on both sides of the line. The readouts of `[M]` and
`[M, Z]` are refitted from the `.npz` with the `alpha` of the run
(`refit_ridge`), and give the accuracies logged by the run.

### Heatmaps of the ridge accuracy over `(p, h)` (issue #225)

`experiments/QELM_Q/plot_ridge_heatmap.py` draws the test accuracy of the
ridge readout of `Q` over `(p, h)` for one size, one panel per feature space
(`accuracy_M`, `accuracy_M_Z`, `accuracy`), averaged over the seeds, with
the value of each cell and contour lines at 0.6, 0.75 and 0.9. It maps the
wall of the linear readout only, not the Bayes ceilings.

```bash
N_VALUES=8 H_VALUES="0.3 0.5 0.7 1 1.5 2 3 5 7 10" \
    P_VALUES="0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0" \
    DELTA=200 STATE=vector MAX_JOBS=4 ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/plot_ridge_heatmap.py outputs/exp_QELM_Q/<date_time>
```

writes `ridge_heatmap_p_h.png` and its `.json` (`--no-values` leaves the
numbers out of the cells).

`--h`, `--t`, `--final` pick one setting of a sweep that holds several,
`--p` the columns of the PCA figures.

### Is the QDA ceiling enough? QDA against GMM, SVM and K-NN (issue #200)

The QDA models each charge sector by one Gaussian. If the measured
trajectories make a sector multimodal (several bundles of points), the QDA
can miss a separation, and its accuracy is then not the Bayes ceiling.
`experiments/QELM_Q/bayes_benchmark.py` checks it on a sweep of
`exp_QELM_Q.sh`: for every run it reads `<Z_k>` and `Q` back from
`exp_QELM_Q.npz`, keeps the split of the run and fits on it, with the seed of
the run, the QDA, a Bayes classifier with a mixture of 3 and of 5 Gaussians
per sector (`GaussianMixtureBayes`), an SVM with an RBF kernel and the K-NN
(`benchmark_bayes_estimators` in `src/QELM/evaluation/bayes_optimal.py`).

```bash
N_VALUES="8 10" H_VALUES="1 2" SEEDS="42 43" L=300 \
  P_VALUES="0.0 0.1 0.2 0.3 0.5 0.7 1.0" ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/bayes_benchmark.py outputs/exp_QELM_Q/<date_time>
```

writes `bayes_benchmark.json` (accuracy and fit + prediction time of every
estimator per run, and their means per `(N, h)`),
`accuracy_vs_p_bayes_benchmark.pdf` (and `.png`, `.json`: one panel per
`(h, N)`, every estimator against `p` with the ridge readout and chance) and
`time_bayes_benchmark.png` (time of every estimator against `N`).

### The mixture ceiling over the (p, h) plane at N = 8 (issue #215)

`bayes_estimate_gmm` fixes 3 Gaussians per sector. To check that it is a
ceiling everywhere on the plane of the measurement probability `p` and the
field `h`, `gmm_phase_diagram.py` refits every run of one size on its own
split and seed (`src/QELM/evaluation/gmm_scan.py`): the mixture rule for
`K = 1, 2, 3, 4, 6, 8` Gaussians per sector, the mixture whose `K` is chosen
in each sector by BIC (`BICGaussianMixtureBayes`), and the K-NN. It stops if
the refitted `K = 3` and K-NN do not give the logged ceilings.

```bash
N_VALUES=8 H_VALUES="0.5 1 2 5 10" P_VALUES="0 0.1 0.2 0.3 0.5 0.7 1" \
    SEEDS="42 43 44" L=500 ./experiments/QELM_Q/exp_QELM_Q.sh
uv run python experiments/QELM_Q/gmm_phase_diagram.py outputs/exp_QELM_Q/<date_time>
```

writes, averaged over the seeds and each with its `.json`:
`gmm_heatmaps_p_h.png` (maps of the ridge, QDA, BIC mixture and K-NN
accuracies, of the gap mixture minus ridge, the learnability wall, and of
mixture minus K-NN, which should be about 0), `gmm_components_p_h.png` (the
`K` that BIC selects in each sector: how many bundles of trajectories the
data support), `gmm_vs_K.png` (the mixture accuracy against `K`, one panel
per `h`: a ceiling must have saturated in `K`), `gmm_vs_p.png` (every
accuracy against `p`, one panel per `h`) and the table
`gmm_phase_diagram.json`. `--N`, `--t`, `--final` pick one setting of a
sweep that holds several.

## Run the entanglement-entropy prediction (issue #230)

Can a linear readout of local measurements predict a global, nonlinear
quantity, the half-chain entanglement entropy, across the
measurement-induced transition? `experiments/QELM_S/exp_QELM_S.py` simulates,
for every `p` of `entropy_task.p_values` (`conf/QELM_S.yaml`),
`entropy_task.samples_per_p` trajectories of `N` qubits without ancilla
(`Nr=0`): the Néel state, then `2 N` rounds (`entropy_task.n_rounds`) of a
unitary step (Haar or Clifford brickwork, or the TFIM with
`entropy_task.dt`) followed by a measurement in Z of each qubit with
probability `p`. The target is the von Neumann entropy `S` (bits) of the
first `N // 2` qubits of the final state. All `p` are pooled into one
dataset and split with the same training share at each `p`.

A ridge readout is fitted on each feature set: the record `M`, the final
`<Z_k>` (`Z`), one single-shot measurement of each qubit (`Zshot`), their
concatenations, and two baselines, the indicators of `p` (`p`, the training
mean of `S` at each `p`) and the number of measurements (`n_meas`). `S`
depends mostly on `p`, which can be read from `M`, so a pooled `R2` alone
can mean that the readout only guessed `p`. Each set therefore also gets
`r2_within_<set>`, the `R2` at fixed `p`: about 0 for the `p` baseline,
positive only when the features carry the trajectory-to-trajectory
fluctuations of the entanglement. A readout without the indicators of `p`
also pays there for its offset errors at each `p`, so the sets
`p_n_meas`, `p_absM`, `p_M_Z` and `p_M_Z_even` put the indicators of `p`
next to the features: their `r2_within` is what the features add to `p`. `S` is even in the signs of the outcomes
and a linear readout of `M` is odd, so `M_Z_even` adds the squares (`|M|`,
`<Z_k>**2`), and `absM` keeps only where the measurements happened. A K-NN
regression on the same features is reported too (`r2_knn_<set>`); with
hundreds of features, most of them random signs, it does worse than the
ridge readout, so it is not a ceiling here.
With `entropy_task.p_c` set, a ridge classifier of the phase label (+1 below
`p_c`, -1 above) is fitted too (`accuracy_phase_<set>`); the label is a
function of `p`, so the `p` baseline reaches 1.

```bash
uv run python experiments/QELM_S/exp_QELM_S.py models=haar_circuit N=8 entropy_task.p_c=0.17
MAX_JOBS=4 ./experiments/QELM_S/exp_QELM_S.sh   # haar_circuit and TFIM, N = 6 8 10
uv run python experiments/QELM_S/plot_QELM_S.py outputs/exp_QELM_S/<date_time>
```

The launcher sweeps `MODELS`, `N_VALUES` and `SEEDS` (`PER_P`, `P_VALUES`,
`P_C_HAAR=0.17`, `P_C_TFIM`, `ALPHA`, `MAX_JOBS` change the defaults) and
writes one folder per run, `<model>_N<N>_seed<seed>/`. The plot script
writes `entropy_vs_p` (`S / (N/2)` against `p`, one curve per `N`, to locate
the transition), `r2_summary` (pooled and fixed-`p` `R2` of every set),
`r2_within_vs_p` and `predicted_vs_exact` (test trajectories colored by
`p`), each with its JSON. The TFIM at `N = 10` builds a dense `exp(-i H dt)`
per trajectory and is the slow part of the sweep.

### The local Floquet chain of Skinner et al. (2019) (issue #239)

`models=floquet_circuit` runs the nearest-neighbour model of the numerics of
Skinner, Ruhman and Nahum, PRX 9, 031009 (2019), their Eq. (1)
(`QELM.models.circuits.floquet`): every brick of a running-bond circuit is
the same two-qubit unitary

    U = exp{-i [phi_xx X X + theta_x (X 1 + 1 X)]} exp{-i [phi_zz Z Z + theta_z (Z 1 + 1 Z)]}

with the paper's `phi_xx = 0.3`, `phi_zz = 0.6`, `theta_x = 0.2`,
`theta_z = 0.4`: Ising couplings in a transverse and a longitudinal field,
chaotic, with no conserved charge (neither `sum_i Z_i` nor its parity, so the
charge task of `exp_QELM_Q` is not defined for it). One round is one layer of
bricks, on the even bonds or on the odd ones in turn, followed by the
measurement of each qubit with probability `p`: the protocol of the paper.
By default a run lasts `4 N` rounds, `2 N` periods, by when the entropy at
`p = 0` has saturated, plus one round when `N / 2` is odd, so that the last
layer always holds the bond across the cut of `S`. The entropy read right
after the measurements depends on whether the cut bond got its gate in the
last layer or one layer earlier: at `p = 0.2`, `S_A / (N/2)` is 0.175 (ending
on the cut) against 0.123 (not) at `N = 6`. Without this choice the curves of
`N / 2` even and odd form two families that do not cross where they should. `models=U1_circuit` (`conf/models/U1_circuit.yaml`)
adds the random U(1) brickwork of Agrawal et al. and Barratt et al. (2022)
as the charge-conserving reference.

```bash
MODELS="floquet_circuit haar_circuit U1_circuit" N_VALUES="6 8 10 12" SEEDS="42 43 44" \
  P_VALUES="0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.6" MAX_JOBS=4 \
  ./experiments/QELM_S/exp_QELM_S.sh
uv run python experiments/QELM_S/plot_entropy_fss.py outputs/exp_QELM_S/<date_time>
```

`P_C_FLOQUET` (default `0.21`, `S_1` of the Floquet model in Table I of the
paper) and `P_C_U1` (default none) set the phase label, `N_ROUNDS` the number
of rounds. `plot_entropy_fss.py` writes `entropy_fss.png` and its JSON: per
model, `S_A / (N/2)` and `S_A` against `p` with the crossings of consecutive
sizes, and the collapse `S(p, N) - S(p_c, N)` against `(p - p_c) N^(1/nu)` at
the `(p_c, nu)` that minimizes the mismatch of the rescaled curves
(`QELM.evaluation.finite_size`, the method of Sec. IV of the paper), fitted
on the seed average and on each seed (the spread gives the error bars).
A fourth column draws the cost of the collapse in the `(p_c, nu)` plane.

#### Closer to the paper: late-time averages and the `I_3` crossing (issue #251)

At `N <= 12`, with the final entropy alone and steps of 0.05 in `p`, the
collapse gives `p_c = 0.25`, `nu = 2.2`, against `0.21 +- 0.16` and
`1.74 +- 0.45` in the paper. The cost of the collapse has a long diagonal
valley in the `(p_c, nu)` plane, so the window, the sizes and the noise move
the minimum along it. `AVERAGE_FROM=0.5` averages, over the second half of
each run, the Rényi entropies `S_1`, `S_2`, `S_inf` of the half chain and,
when 4 divides `N`, the tripartite mutual information `I_3` of the four
quarters (`entropy_task.average_from`). `plot_entropy_fss.py` then collapses
one of them (`--entropy S1_avg`, `S2_avg` or `Sinf_avg`, the rows of Table I)
on the sizes `N >= --min-N` and the points `p >= --p-min`. It also writes
`i3_crossings.png`: `I_3` against `p` and the crossings of every pair of
sizes, an estimate of `p_c` without a fit (Zabalo et al., PRB 101, 060301
(2020)).

```bash
MODELS=floquet_circuit N_VALUES="16 14 12 10 8 6" SEEDS="42 43 44 45" PER_P=150 \
  P_VALUES="0 0.025 0.05 0.075 0.1 0.125 0.15 0.175 0.2 0.225 0.25 0.275 0.3 0.35 0.4" \
  AVERAGE_FROM=0.5 MAX_JOBS=4 ./experiments/QELM_S/exp_QELM_S.sh
uv run python experiments/QELM_S/plot_entropy_fss.py outputs/exp_QELM_S/<date_time> \
  --entropy S1_avg --min-N 8 --p-min 0.05
```

The title and the JSON give two errors for the collapse. The statistical
one (`p_c_stat`, `nu_stat`) comes from a bootstrap: each point of `S(p, N)` is
redrawn with its standard error, from the spread of the trajectories, and
the collapse is fitted again. The systematic one (`p_c_sys`, `nu_sys`) is
half the range of the fits over the choices of the data
(`collapse_choices`): the smallest size kept (`--min-N` or one of the next
two sizes), `p_min` or `p_min + 0.05`, and all `p` or only `p <= 0.3`.
`p_c_total` and `nu_total` add the two in quadrature. The spread of the
seeds alone (`p_c_err`, `nu_err`, the error bars of PR #240) misses the
systematic part, which dominates at these sizes.

A scratch run of this protocol (N = 6 to 16, 400 to 600 trajectories per
`p`, `--min-N 8 --p-min 0.05`) gave, for `S_1`, `p_c = 0.209 +- 0.008 (stat)
+- 0.024 (sys)` and `nu = 2.03 +- 0.12 (stat) +- 0.26 (sys)`, in line with
Table I (`0.21 +- 0.16`, `1.74 +- 0.45`). `S_2` and `S_inf` give the same
`p_c`. The systematic part is a drift: with `N >= 10` the minimum moves
along the valley to `p_c = 0.17`, `nu = 1.6`. The `I_3` curves of `N = 8, 12, 16` cross at
`p = 0.11` to `0.13`.

### The same chain in continuous time (issue #241)

`models=continuous_tfim_1d` replaces the Floquet bricks by the Hamiltonian
of an open Ising chain in a tilted field
(`QELM.models.continuous_tfim_1d.ContinuousTFIMChain`):

    H = - sum_i J_i Z_i Z_{i+1} - h_x sum_i X_i - h_z sum_i Z_i

with `h_x = 1.05`, `h_z = 0.5` (the chaotic point of Kim and Huse, PRL 111,
127205 (2013)) and each `J_i` uniform in `[0.5, 1.5]`, so that no bond is
ever cut. The mean ratio of consecutive level spacings is 0.54 at `N = 10`,
the GOE value: the chain is chaotic. The record is cut into `4 N` windows of
length `tau = 0.3 / J`, each in `n_sub = 3` micro-steps `exp(-i H dt)`; after
each micro-step every qubit is measured in Z with probability
`1 - exp(-gamma dt)`, a Poisson process of rate `gamma = -ln(1 - p) / tau`
(`QELM.training.measurements.poisson`). A qubit is then measured at least once
in a window with probability `p`, as after a layer of the Floquet chain, so
the two models share the same `p` axis. Row `j` of `M` holds the last outcome
of each qubit in window `j`. `tau = 0.3` matches the entanglement growth of
the two models at `p = 0` from the Néel state (about 0.15 bit per layer of
the Floquet chain, 0.5 bit per unit time here). `n_disorder = 12` chains are
drawn per run, trajectory `i` evolving under chain `i % 12`; the trajectories
of a chain run as one batch, a matrix product per micro-step.

```bash
MODELS="continuous_tfim_1d" N_VALUES="12 10 8 6" SEEDS="42 43 44" \
  P_VALUES="0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.6" MAX_JOBS=4 \
  ./experiments/QELM_S/exp_QELM_S.sh
```

`P_C_CONTINUOUS` sets its phase label (default none). The energy is
conserved here, unlike in the Floquet chain: the Néel state has a finite
temperature for this `H`, so the entropy saturates below the Page value.

## Run the purification decoding (issue #247)

Task 1B, after the scalable probes of Gullans & Huse (arXiv:1905.05195,
arXiv:1910.00020). A reference qubit `R` (the ancilla, qubit 0, `Nr=1`) is
maximally entangled with the central system qubit, then left alone. As in
Gullans & Huse, the system first runs alone from the Néel state, at the same
`p`, for `purification_task.scramble_rounds` rounds (default `4 N`); then the
central qubit is measured, reset to `|0>` and paired with `R` in a Bell
state (`QELM.evaluation.purification.entangle_reference`). Without this
phase (`scramble_rounds=0`), `R` is paired with the Néel state at `t = 0`
and hidden in a product state, which local measurements read at once: the
crossing of `S_R` moves to smaller `p`. `purification_task.protocol=paper`
runs the protocol of the paper instead, as reproduced for Clifford circuits
in `experiments/purification` (issue #185): `R` is paired at `t = 0` with
the central qubit of `|0...0>`, then the gates scramble for
`scramble_rounds` rounds (default `2 N`) without measurement;
`purification_task.periodic=true` closes the chain (even `N`). After the
pairing, only the `N`
system qubits run `n_rounds` recorded rounds (default `2 N`) of one half-layer of two-qubit gates (even bonds, then odd
bonds) followed by a Z measurement of each system qubit with probability
`p`, the time step of Skinner et al. (2019) and of the diagnostics of PR
#244. In the mixed (volume-law) phase the system hides `R`, whose entropy
`S_R` stays near 1 bit; in the pure (area-law) phase the measurements
purify it, `S_R -> 0`.

Two local, chaotic reservoirs are compared, by `purification_task.dynamics`
(`conf/QELM_R.yaml`):

- `haar`: Haar-random U(4) gates, new for every bond and every round, drawn
  once per run (`purification_task.fixed_instance`, the fixed reservoir of
  the QELM; `false` draws a new circuit per trajectory);
- `floquet`: the Floquet Ising brick of Skinner, Ruhman & Nahum, PRX 9,
  031009 (2019), the same everywhere and at every round
  (`QELM.evaluation.chaos_locality.floquet_ising_gate`, couplings in
  `purification_task.floquet`, the paper's values by default).

`experiments/QELM_R/exp_QELM_R.py` fits, at each `p` of
`purification_task.p_values`, two `sklearn.linear_model` ridge decoders of
the flattened record `M`: a classifier of a single Z shot of `R` and a
regression of `<Z_R>`. With `training.alpha=null` (default) each picks its
regularization on its training set by leave-one-out cross-validation
(`RidgeCV`, 1e-2 to 1e4), written as `alpha_shot` and `alpha_z`: the record
has `2 N**2` features, as many as the training trajectories at large `N`.

Per `p`, `metrics.json` holds `accuracy` (on the test shots),
`accuracy_expected` (the mean probability `(1 + s z) / 2` that the guesses
`s` are right, free of shot noise), the Bayes ceiling `bayes_accuracy`
(`(1 + |z|) / 2`, the best any decoder of the record can do),
`bloch_accuracy` (`(1 + |r|) / 2`, measuring `R` along its own Bloch
vector), the chance level `majority_accuracy`, `r2_z` and `mse_z` of the
`<Z_R>` regression (`r2_z` is NaN at `p = 0`, where `<Z_R> = 0`), and
`S_R_mean`, `S_R_std`, `purified` (share with `S_R < 0.1` bit).

```bash
uv run python experiments/QELM_R/exp_QELM_R.py N=8 purification_task.dynamics=floquet
MAX_JOBS=4 ./experiments/QELM_R/exp_QELM_R.sh   # haar and floquet; N = 6 8 10 12
uv run python experiments/QELM_R/plot_QELM_R.py outputs/exp_QELM_R/<date_time>
```

The launcher sweeps `DYNAMICS`, `N_VALUES` and `SEEDS` (`PER_P`, `P_VALUES`,
`P_C_HAAR=0.17`, `P_C_FLOQUET`, `SCRAMBLE`, `PROTOCOL`, `ALPHA`, `MAX_JOBS`
change the defaults) and writes one folder per run, `<dynamics>_N<N>_seed<seed>/`
(`..._scr<SCRAMBLE>` when `SCRAMBLE` is set, `..._paper` with
`PROTOCOL=paper`, which also closes the chain). The plot script gives the
runs with and without scrambling, and with the paper protocol, their own
panels. The plot script
writes `purification_vs_p` (`S_R` against `p`, one curve per `N`),
`accuracy_vs_p` (expected accuracy of the ridge decoder and the Bayes
ceiling) and `r2_z_vs_p`, each with its JSON.

## Run the double-descent experiment on MNIST (issue #181)

```bash
./experiments/double_descent/double_descent.sh
```

A static, non-linear task where the readout shows the double descent: MNIST
digits 3 against 5 by default, or any two or more digits (`CLASSES="3 5 8"`)
for a harder task. The protocol follows the QELM image classification of
"Harnessing quantum extreme learning machines for image classification",
Phys. Rev. Applied (2025): PCA, angle encoding, a fixed reservoir and a
linear readout of local observables. The first run downloads MNIST
to `data/mnist/` (about 11 MB, gitignored), checked against the SHA-256 of
the published files; `DATASET=digits` uses scikit-learn's 8x8 digits
instead, with no download. The config is `conf/double_descent.yaml`; each
run of `experiments/double_descent/double_descent.py` is one seed:

1. Each image is reduced to `N` principal components (default `N = 8`),
   fitted on the training images of the chosen digits, and each component is
   mapped to an angle in `[0, pi]` (`QELM.datasets.AngleEncoder`).
2. Qubit `i` starts in `R_y(theta_i)|0>` (`QELM.encoding.RotationEncoding`),
   with no ancilla (`Nr = 0`).
3. One fixed quench `U = exp(-i H t)` acts on every image: a single TFIM,
   drawn once per seed, with `h = J` (not the `10 J` of the TFIM config, at
   which the field dominates) and `t = 10 / J`.
4. The features are `<X_i>, <Y_i>, <Z_i>` and `<X_i X_j>, <Y_i Y_j>,
   <Z_i Z_j>` of the final state, plus a bias column: 109 columns at
   `N = 8`.
5. The readout is `RidgeReadout` (`training/regression=ridge`) with
   `training.alpha = 0` (`RIDGE_ALPHA`): no penalty, the limit `alpha -> 0`
   of ridge regression, `W = pinv(Phi) @ Y`, least squares above
   `n_train = rank(Phi)` and the minimum-norm interpolation below, so that
   the peak is not smoothed; `RIDGE_ALPHA=0.1` regularizes it. The targets
   are one-hot, `Y` of shape `(n, K)` for `K` digits, and the predicted
   digit is the largest output. It is fitted on
   `n_train = round(alpha * n_features)` images drawn from a pool of
   `n_pool = 2000` training images, `n_repeats = 20` times per `alpha`, for
   `alpha` from 0.1 to 10 (`double_descent.alpha_ratios`), and scored on the
   whole MNIST test split of the chosen digits (1902 images for 3 and 5).
   The MSE is averaged over the samples and the `K` outputs.

`n_features` is the **rank** of the feature matrix of the pool, not its
number of columns: two dependent observables would otherwise move the peak
away from `alpha = 1`. With `alpha = n_train / n_features`, `alpha < 1` is
the over-parameterized side (the readout interpolates the training set,
train error 0) and `alpha > 1` the under-parameterized one (least squares).

The same run computes the three checks of the issue, each with the same
readout and the same images:

- `elm`: a classical ELM, one fixed random ReLU layer with as many neurons
  as the QELM has observables (`QELM.evaluation.double_descent.random_features`;
  the hyperplane of each neuron goes through a training image, otherwise
  many ReLUs are always on, affine in the input, and the rank collapses);
- `qelm_t0`: the same observables at `t = 0`. Its simulated features are
  checked against their closed form on the product state
  (`t0_max_deviation`, about `1e-15`): at `t = 0` the readout is a linear
  regression on fixed functions of the encoded input. `<Y_i>` and
  `<Y_i Y_j>` vanish for a real state, so its rank is 73, not 109;
- `peak_alpha_<model>`: the `alpha` of the largest median test MSE.

`linear` (a readout on the `N` angles) and `accuracy_pixels` (a readout on
the 784 pixels fitted on every training image, the classical reference of
the task) complete the picture. The launcher sweeps `SEEDS` (default
`0 1 2`), `CLASSES` (default `3 5`) and `RIDGE_ALPHA` (default `0.0`):

```bash
SEEDS="0 1 2 3 4" N=8 ./experiments/double_descent/double_descent.sh
CLASSES="3 5 8" ./experiments/double_descent/double_descent.sh
```

Each run lands in
`outputs/double_descent/<date_time>/N<N>_c<classes>_seed<seed>/` (`c35` for
3 and 5) with `double_descent.npz` (per model `<m>_alpha`, `<m>_n_train` and
the train and test MSE and classification error and `||W||`, shape
`(n_ratios, n_repeats)`, and `confusion_<m>`, the `(K, K)` confusion matrix
on the test set of the readout fitted on the whole pool, rows the true
digit, from `sklearn.metrics.confusion_matrix`), `metrics.json` and the
config. At the end, `plot_double_descent.py` draws the test MSE, train MSE,
test error and train error against `alpha` (`double_descent.png` and
`.json`), the confusion matrices summed over the seeds and normalized by row
(`confusion_matrices.png` and `.json`), and writes `summary.json`, in the
sweep folder. `notebooks/results/07_double_descent_mnist.ipynb` runs the
sweep in `outputs/double_descent/<date_time>/`, prints the checks and shows
both figures. Three seeds take about 40 s.

The state encoding is `double_descent.encoding` (`ENCODING` for the
launcher, issue #196): `rotation_encoding` by default, or one of the
tensor-product encodings of the same paper, `angle_encoding`,
`dense_angle_encoding`, `uniform_bloch_encoding` and `general_encoding`
(`QELM.encoding.ProductEncoding`). The last three put two features on each
qubit, so the image is reduced to `2 N` principal components, each mapped
onto the interval its encoding expects (`[0, pi]` for an angle or a phase,
`[0, 1]` for a population or an amplitude). The notebook runs one sweep
per encoding in `outputs/double_descent_encodings/<date_time>/<encoding>/`,
and `plot_double_descent.py --encodings <that folder>` draws the test MSE
and test error of the QELM against `alpha`, one curve per encoding
(`encodings.png`, `.json` and `encodings_summary.json`):

```bash
ENCODING=dense_angle_encoding ./experiments/double_descent/double_descent.sh
```

## Run the charge-sharpening benchmark (issue #137)

```bash
./experiments/charge_sharpening/charge_sharpening.sh
```

A test of the library on a published result: it reproduces Fig. 7 of
Agrawal et al., "Observing quantum measurement collapse as a learnability
phase transition", PRX 14, 041012 (2024), at the paper's `L = 6` system
qubits, i.e. `N = 6` here (`N` counts the system qubits only, issue #235;
the state has `N_total = 7` qubits with the ancilla `R`). The
config is `conf/charge_sharpening.yaml`, which composes `conf/config.yaml`
and changes:

- the initial state, Eq. (B1): `(|0>_R |010101> + |1>_R |010100>) / sqrt(2)`
  (`ancilla_charge_sector.initial=product`), scrambled by 5 all-to-all
  layers of random U(1) gates;
- the dynamics: `U1_circuit.depth = N / 2 = 3` brickwork layers of random
  charge-conserving gates (`QELM.models.circuits`), each a full period of
  the brickwork (even then odd bonds), open boundaries, one fixed circuit
  instance per seed (`U1_circuit.fixed_instance=true`);
- the measurement: between two layers (`t - 1 = 2` rounds), every system
  qubit is measured weakly with strength `weak_measurement.gamma`
  (`QELM.training.measurements.weak`), `gamma = 0` learning nothing and
  `gamma = 1` being projective.

The paper does not spell out the timing of the layers and measurements;
this one was chosen against the digitized curves, which it matches within
about 0.01 nats for `S_R` (measuring after every layer, or taking a layer as
half a brickwork period, sharpens the charge about 0.1 too early in `gamma`).

Each run computes the ancilla entropy `S_R` (nats, as in the paper) of `samples.L = 10000`
trajectories and its mean, variance and Binder ratio
`B = 1 - mu_4 / (3 mu_2**2)` (`QELM.evaluation.charge_sharpening`), with
bootstrap errors. The launcher sweeps `GAMMA_VALUES` (default
`0.0 0.1 ... 1.0`), `SEEDS` (default `0`) and `N_VALUES` (default `6`):

```bash
SEEDS="0 1 2 3 4" L=10000 ./experiments/charge_sharpening/charge_sharpening.sh
```

Each run lands in `outputs/charge_sharpening/<date_time>/N<N>_seed<seed>_g<gamma>/`
with `charge_sharpening.npz` (`S_R`, the click record `M`, the charge check
`charge_leakage` and `kept`), `metrics.json` and
`.hydra/config.yaml`. At the end, `plot_charge_sharpening.py` draws the three
panels of Fig. 7 in `charge_sharpening.png`, with the plotted data in
`charge_sharpening.json`, over the curves digitized from the paper in
`experiments/charge_sharpening/reference/` (see the README there), and
writes the deviation at the reference points to `comparison.json`. The
paper counts the system sites only, as our `N` does: its curves `L = 6` and
`L = 20` are renamed `N = 6` and `N = 20`.

`notebooks/benchmarks/03_charge_sharpening.ipynb` runs this sweep from
Jupyter, in `outputs/charge_sharpening_fig7/<date_time>/` (issue #151), with one progress bar for the whole sweep, then shows the three
panels over the paper's curves, prints the deviation from its `N = 6` curve,
and plots the distribution of `S_R` over the trajectories at a few values of
`gamma` (`S_R_distribution.png` and `.json` in the sweep folder).

Two exact limits are checked by the tests: `S_R = 1` in every trajectory at
`gamma = 0` (gates on the system cannot change the ancilla's entropy) and
`S_R = 0` at `gamma = 1` (a projective record of every qubit reveals the
charge).

## Run the reference-qubit purification benchmark (issue #185)

```bash
MAX_JOBS=4 ./experiments/purification/purification.sh
```

A test of the library on a published result: the reference-qubit probe of
Gullans & Huse, "Scalable probes of measurement-induced criticality", PRL
125, 070606 (2020), arXiv:1910.00020, Fig. 1. The paper's chain length `L`
is our `N` (issue #235). The config is `conf/purification_gullans_huse.yaml`:

- the encoding: the reference qubit `R` in a Bell pair with the middle
  system site, the other system qubits in `|0>`
  (`QELM.encoding.AncillaBellPairEncoding`, block `ancilla_bell_pair`);
- `probe.scramble_steps = 2N` steps without measurement (the paper's
  `t0 = 2L`), then `probe.steps = 2N` steps each followed by a Z
  measurement of every system qubit with probability `probe.p`;
- a step is one half-layer of two-qubit gates drawn uniformly from the
  Clifford group on the periodic brickwork (every site gets one gate per
  step, the paper's time unit), with new gates for every trajectory: the
  paper averages over circuits.

The state is a stabilizer state, simulated with the tableaux of `stim`
(`QELM.models.circuits.stabilizer`), which reaches the paper's sizes in
polynomial time. The gates are the elements of the library's
`clifford_group_2q`, and `tests/test_stabilizer_probe.py` replays the same
gates and measured sites on the state vector and finds the same entropy of
`R` at every step. In each trajectory `S_Q` is 0 or 1 bit and does not
depend on the measurement outcomes.

The launcher sweeps `N_VALUES` (default `8 16 32 64`, even), `P_VALUES`
(default `0.10` to `0.22`, finer near `0.16`) and `SEEDS` (default `0`;
several seeds split the trajectories of a point, which the plot pools), with
`L = 2000` trajectories per run. `MAX_JOBS=n` runs `n` runs at once. Timing
on one core: about 0.07 s per trajectory at `N = 64` and 0.35 s at
`N = 128`.

Each run lands in `outputs/purification_gullans_huse/<date_time>/N<N>_p<p>_seed<seed>/`
with `purification.npz` (`S_Q` after each step of each trajectory),
`metrics.json` (`S_Q_mean` at `t = 4N`, its error, the mean `S_Q_t` after
each step) and the config. At the end, `plot_purification.py` writes
`purification_gullans_huse.png` (and `.json`): (a) `S_Q` against `p`, (b) the
data collapse against `(p - p_c) N^(1/nu)` fitted on `N >= 16`
(`QELM.evaluation.finite_size_scaling`), (c) the crossing of consecutive
sizes against `1 / N`, (d) `S_Q(t)` near `p_c`; and `fss.json` with the
crossings and the collapses, next to the paper's `p_c = 0.1598(5)`,
`nu = 1.30(5)`.

`notebooks/benchmarks/04_reference_qubit_purification.ipynb` runs this sweep
from Jupyter, in `outputs/purification_gullans_huse/<date_time>/`.

### Do all the estimators of `p_c` agree? (issue #257)

```bash
MODES="reference steady" MAX_JOBS=4 ./experiments/purification/purification.sh
DYNAMICS=haar MODES="reference steady" N_VALUES="8 12 16" L=600 \
  P_VALUES="0.05 0.11 0.15 0.17 0.19 0.24 0.33" MAX_JOBS=4 \
  ./experiments/purification/purification.sh
```

`MODES=steady` adds `steady_state.py` next to the reference-qubit runs: the
same circuit, step and boundaries, without reference qubit, monitored from
`|0...0>` for `4N` steps, with the half-chain entropy `S_half` and the
tripartite mutual information `I3` of three quarters of the chain at the end
(`QELM.models.circuits.stabilizer.steady_state_entropies`, GF(2) rank of the
stabilizer tableau). `DYNAMICS=haar` replaces the Clifford gates by Haar
`U(4)` gates on the state vector (`QELM.models.circuits.monitored`, `N <= 16`)
and writes the Renyi-2 values too (`S_Q2`, `S_half2`, `I3_2`).

`plot_estimators.py` then compares the estimators in `pc_estimators.png` and
`estimators.json`: crossings of `S_Q` and `I3` for consecutive sizes, with
bootstrap errors, and collapses of `S_Q`, `I3` and
`S_half(p, N) - S_half(p_c, N)` (`QELM.evaluation.finite_size_scaling`,
`subtract=True` for `S_half`).

## Charge conservation check (issue #134)

Both U(1) benchmarks (charge sharpening and learnability) check along every
trajectory or record that the global charge is conserved. After each step,
`QELM.physics.charge_leakage` gives the weight of the state outside the
sector of its starting charge (the total charge of `R + S`, `N // 2`, for
charge sharpening; the charge `Q` of the record for learnability). The
largest value over the evolution is saved per run as `charge_leakage`; it is
exactly 0 for a correct simulation, because every gate and measurement is
block-diagonal in the charge. `metrics.json` reports `max_charge_leakage`,
`n_non_conserved` (runs with a leakage above `charge_conservation.atol`,
default `1e-10`), `n_discarded` and `discarded_fraction`.

The filter is off by default, so the baseline results do not change. Turn it
on to drop the non-conserving runs before the statistics:

```bash
uv run python experiments/charge_sharpening/charge_sharpening.py \
    charge_conservation.filter_non_conserved_charge=true
```

The `.npz` keeps every run; its boolean `kept` marks the ones the statistics
used.

## Run the charge-learnability benchmark (issue #113)

```bash
./experiments/learnability/learnability.sh
```

A second test of the library on a published result: Fig. 2b of Barratt,
Agrawal, Potter, Gopalakrishnan and Vasseur, "Transitions in the learnability
of global charges from local measurements", PRL 129, 200602 (2022). The
config is `conf/learnability.yaml`; the simulation is
`QELM.evaluation.learnability`.

- A chain of `L = N` qubits (no ancilla, `Nr = 0`) starts in the uniform
  superposition of the bitstrings of charge `Q0 = L // 2` (half of the
  records) or `Q1 = L // 2 - 1` (the other half).
- It evolves for `t_f = L` time steps (`learnability.depth`), each a full
  period of a random U(1) brickwork (`QELM.models.circuits`), with a new
  circuit for every record. After each layer of the brickwork (so twice per
  step, `learnability.measure_every=layer`) every site is measured in Z with
  probability `learnability.p`, by the Born rule. The paper does not say
  when within a step the sites are measured; this choice matches the
  digitized Fig. 2c within 0.02 nats, while measuring once per step
  (`measure_every=period`) learns the charge about twice too slowly in `p`.
- Eve sees the record but not the gates. Her optimal classifier is the Bayes
  posterior `P(Q | m)` computed with the Haar-averaged dynamics, a symmetric
  exclusion process. `P_corr = P(Q* | m)` is the posterior of the true charge.
- The accuracy of Fig. 2b is `P(P_corr > 1/2)`, a tie counting 1/2 so that
  a blind guess scores 1/2 (`accuracy_strict` counts it 0). The inset is the
  Binder ratio `1 - mu_4 / (3 mu_2**2)` of `P_corr`, whose curves for
  several `L` cross at `p_tails ~ 0.1` in the paper. The same run also writes
  the mean binary entropy `H(P_corr)` of Fig. 2c (issue #115).

The launcher sweeps `P_VALUES`, `SEEDS` and `N_VALUES` (default `6`) with
`L = 40000` records per run, as in the paper:

```bash
N_VALUES="6 8 10" SEEDS="0 1 2" ./experiments/learnability/learnability.sh
```

Each run lands in `outputs/learnability/<date_time>/N<N>_seed<seed>_p<p>/`
with `learnability.npz` (`P_corr`, `charge`, the records `outcomes`, the
charge check `charge_leakage` and `kept`),
`metrics.json` and `.hydra/config.yaml`. At the end,
`plot_learnability.py` draws the accuracy and the Binder ratio against `p`
in `learnability.png` (data in `learnability.json`), over the curves
digitized from the paper in
`experiments/learnability/reference/`, and writes to `comparison.json` the
deviation at the reference points and the `p` where the Binder curves of
two sizes cross. `notebooks/benchmarks/01_learnability_accuracy.ipynb` runs
the same sweep, in `outputs/learnability_fig2b/<date_time>/` with
`FIGURES=2b` (issue #151), and plots it.

Two exact limits are checked by the tests: at `p = 0` every `P_corr` is 1/2
and the accuracy is 1/2; at `p = 1` the first record gives the charge and
the accuracy is 1.

### Fig. 2c: the mean entropy (issue #115)

The same runs give Fig. 2c, the success transition: `plot_learnability.py`
also draws the mean entropy `E[H(P_corr)]` of the binary distribution
`{P_corr, 1 - P_corr}` (in nats, as in the paper: `learnability.entropy_base`)
and, from the inset, the Binder ratio of `H(P_corr)`, whose curves for
several sizes `N` cross at `p_success ~ 0.2` in the paper. The figure is
`learnability_fig2c.png` and the comparison `comparison_fig2c.json`, against
`reference/barratt2022_fig2c_entropy.csv` (`N = 6` and `N = 20`) and
`reference/barratt2022_fig2c_binder.csv` when present. The mean entropy is
`ln 2` at `p = 0` (Eve knows nothing) and 0 at `p = 1`.
`notebooks/benchmarks/02_learnability_entropy.ipynb` runs the sweep, in
`outputs/learnability_fig2c/<date_time>/` with `FIGURES=2c`, and plots
Fig. 2c.

## Run the charge of a random Haar or Clifford circuit with several readouts

`experiments/haar_readouts/haar_readouts.py` (config `conf/haar_readouts.yaml`)
asks the question of `QELM_M` (can a readout of the measurement record `M`
tell the initial charge sector of the system, `N // 2` or `N // 2 - 1`?) for
gates that conserve nothing: a brickwork of Haar-random U(4) gates, or of
random two-qubit Clifford gates with `models=clifford_circuit`. With the
TFIM of `QELM_M` (`h = 10 J`) or U(1) gates, the charge is (almost)
conserved and a sum of outcomes, so a linear readout reads it; here it is
not. The reference qubit `R` holds the charge sector
(`AncillaChargeSectorEncoding`), the `N` system qubits run
`readouts_task.n_rounds` rounds (default 5) of one brickwork layer followed
by a Z measurement of each system qubit with probability `p`, and the
label is the Z outcome of `R`. The state stays pure and is simulated as a
state vector.

At each `p` of `readouts_task.p_values`, `readouts_task.samples_per_p`
trajectories (default 2000) are split into training and test sets, and each
readout of `readouts_task.readouts` is fitted on the flattened record and
scored on the test set by its accuracy (`accuracy_<readout>_p<p>`) and
the `R2` of its output against the label (`r2_<readout>_p<p>`; a
classifier outputs `2 P(Y = +1) - 1`):

- `ridge`: the linear readout, `RidgeCV` with leave-one-out alpha;
- `logistic`: a logistic regression on the standardized features, `C` by
  5-fold cross-validation;
- `ridge_pairs`: the same ridge on the features and the products of every
  pair of them;
- `knn`: `sqrt(n_train)` nearest neighbors, weighted by distance;
- `mlp`: a neural network with two hidden layers of 64 units;
- `gradient_boosting`: gradient-boosted trees.

`readouts_task.features` sets what the readouts read, each set on its own:
`M`, the record (default); `X`, `Y`, `Z`, the `<P_k>` of the system qubits in
the final state after `R` is measured; `XX`, `YY`, `ZZ`, the `<P_i P_j>` on
every pair; `all`, the six observable sets side by side (the QELM);
`M_all`, the record and the six sets (the QELM-M). The scores of a set
other than `M` are named `<readout>_<set>` (`accuracy_ridge_ZZ_p<p>`).
`S_R_mean_p<p>` is the mean entropy of `R` (bits), the purification curve.
`haar_circuit.fixed_instance=false` (the default) draws new gates for every
trajectory; `true` keeps one circuit for the run.

```bash
uv run python experiments/haar_readouts/haar_readouts.py N=6 readouts_task.samples_per_p=500
MAX_JOBS=4 ./experiments/haar_readouts/haar_readouts.sh
uv run python experiments/haar_readouts/plot_haar_readouts.py outputs/haar_readouts/<date_time>
```

The launcher sweeps `MODELS` (`haar_circuit`, add `clifford_circuit`),
`GATES` (`random fixed`), `N_VALUES` (`8`) and `SEEDS`
(`PER_P`, `P_VALUES`, `READOUTS`, `FEATURES`, `MAX_JOBS` change the defaults), one folder per run,
`<circuit>_<gates>_N<N>_seed<seed>/`. The plot script writes one figure per readout,
`<readout>.png` with its JSON: the purification curve `S_R(p)` on the left,
the accuracy of the readout in the middle, with the chance level 1/2, and
its `R2` on the right (`<circuit>_<readout>.png` when the sweep holds both
circuits). With `READOUTS=ridge FEATURES="M all M_all"`,
`compare_<circuit>.png` draws the ridge on `M`, on the QELM features and on
the QELM-M features on the same panels, one per circuit.

### Benchmark of QELM readouts

More feature maps of the final state benchmark what a readout of the QELM
can read: `local2` (every one- and two-site Pauli string, cross terms
included), `born` (the `2**N` Z-basis probabilities of the system),
`reservoir` (the same after one fixed Haar unitary on the system, drawn once
per run), `shot` (one Z-basis bitstring, what one run of the experiment
gives), `M_shot` (the record and that bitstring) and `M_x_all` (the record,
the six observable sets and their products: weights of the observables that
depend on the record). They draw from their own generators, so the
trajectories stay those of a run without them. The ridge quadratic in the
observables is `READOUTS=ridge_pairs FEATURES=all`; run it as a second
sweep and give both folders to the plot script, which merges the runs that
share circuit, gate draw, `N` and seed:

```bash
OUT_DIR=outputs/haar_readouts/linear READOUTS="ridge logistic" \
  FEATURES="all local2 born reservoir shot M_shot M_all M_x_all" \
  MAX_JOBS=4 ./experiments/haar_readouts/haar_readouts.sh
OUT_DIR=outputs/haar_readouts/pairs READOUTS=ridge_pairs FEATURES=all \
  MAX_JOBS=4 ./experiments/haar_readouts/haar_readouts.sh
uv run python experiments/haar_readouts/plot_haar_readouts.py \
  outputs/haar_readouts/linear outputs/haar_readouts/pairs
```

`benchmark_<circuit>_<gates>_<readout>.png` then draws, for one gate draw and
the `ridge` (with the quadratic ridge) or the `logistic` readout, every
benchmark set on the same panels, with the purification curve.

### Statistical convergence in `PER_P` (issue #267)

How many trajectories per `p` (`PER_P`) the QELM ridge of the section
above needs before its accuracy stops moving, averaged over independent
fixed Haar circuits:

```bash
uv run python experiments/per_p_convergence/per_p_convergence.py \
  hydra.run.dir=outputs/per_p_convergence/N8
uv run python experiments/per_p_convergence/plot_per_p_convergence.py \
  outputs/per_p_convergence/N8
```

The defaults (`conf/per_p_convergence.yaml`, block `convergence`) are those
of the issue: `N = 8`, `T = n_rounds = 8`, 20 circuits, `PER_P` in 500,
1000, ..., 32 000, 11 values of `p` from 0.02 to 0.4, an 80 / 20 split and
the tolerance 0.005. All the trajectories of one fixed circuit share its
gates, so they are simulated together as one array of state vectors; each
circuit runs in its own process (`convergence.n_jobs`, 0 for every core).
On 4 cores the defaults take about 25 minutes. For the projection of
`PER_P*` with `N`, run other sizes at the three regimes, with `T = N`:

```bash
uv run python experiments/per_p_convergence/per_p_convergence.py N=10 \
  convergence.n_rounds=10 'convergence.p_values=[0.05,0.18,0.4]' \
  hydra.run.dir=outputs/per_p_convergence/N10
uv run python experiments/per_p_convergence/plot_per_p_convergence.py \
  outputs/per_p_convergence/N8 outputs/per_p_convergence/N6 \
  outputs/per_p_convergence/N10 --out outputs/per_p_convergence/figures
```

Each run folder holds `per_p_convergence.npz` (test and training accuracy,
chosen `alpha`, spectrum of `X^T X` and its effective rank, axes circuit,
`p`, `PER_P`), `summary.json` (mean, spread and standard error over the
circuits, `PER_P*` per `p` and for every `p`) and `resolved_config.json`.
The notebook `notebooks/results/09_per_p_convergence.ipynb` runs the same
sweeps and draws the figures.

## Run the Dehghani decoder experiment (issue #287)

The protocol of Dehghani et al., Nat. Commun. 14, 2918 (2023), on a fixed
periodic Clifford brickwork, simulated with stim
(`QELM.evaluation.dehghani_decoder`). Results:
[`dehghani_decoder/README.md`](dehghani_decoder/README.md).

```bash
# Cases 1 and 2: the record M, and M plus a final readout of every site.
uv run python experiments/dehghani_decoder/dehghani_decoder.py \
    --N 6 8 10 12 --seeds 6 --n-traj 30000 --jobs 4 --out outputs/dehghani_decoder
# Case 3: M plus the QELM features <P_k>, <P_i P_j> of the final state.
uv run python experiments/dehghani_decoder/dehghani_decoder.py --case qelm \
    --N 6 8 10 --seeds 6 --n-traj 15000 --jobs 4 --out outputs/dehghani_decoder
uv run python experiments/dehghani_decoder/plot_dehghani_decoder.py \
    outputs/dehghani_decoder
```

Each `(N, seed)` writes `N<N>_seed<seed>.json` (or `qelm_N<N>_seed<seed>.json`),
one row per `p`. A rerun skips the files already there. The plot script
writes the figures and `summary.json` (mean and standard error over the
circuits) into the same folder. Set `OMP_NUM_THREADS=1` when `--jobs` uses
every core.

## Run the characteristic p of the QELM against `N T` (issue #285)

[`characteristic_p/`](characteristic_p/README.md) runs
`experiments/nonlinear_M/nonlinear_M.py` (fixed Haar U(4) circuits, one per
seed) over encodings, sizes `N` and depths `T`, with a `p` grid dense in the
expected number of measurements `p N T`, then locates `p_cross` (the QELM on
`<P_k>`, `<P_i P_j>` and `M` meets the Bayes decoder of `M`) and `p_min` (the
minimum of that QELM):

```bash
# N = 8, T = 8, 10 circuits, 8000 trajectories per p, the four encodings
OUT_DIR=outputs/characteristic_p/N8T8 SIZES="8:8" SEEDS="$(seq -s ' ' 42 51)" \
  PER_P=8000 MAX_JOBS=4 ./experiments/characteristic_p/characteristic_p.sh

# the N T scan
OUT_DIR=outputs/characteristic_p/scan SIZES="4:2,4,8,16 6:3,6,12 8:4,8,16 10:5" \
  SEEDS="$(seq -s ' ' 42 51)" PER_P=2000 MAX_JOBS=4 \
  ./experiments/characteristic_p/characteristic_p.sh

# figures and summary.json (several sweep folders are merged)
uv run python experiments/characteristic_p/characteristic_p.py plot \
  outputs/characteristic_p/scan --out outputs/characteristic_p/figures

# only the scaling figures (p* N T, p* T against N and T, exponents),
# from a saved summary.json, without simulation
uv run python experiments/characteristic_p/characteristic_p.py scaling \
  experiments/characteristic_p/figures/scan_summary.json \
  --out experiments/characteristic_p/figures
```

Options of the launcher (environment variables): `ENCODINGS` (default
`"ghz w bell charge"`), `SIZES` (`N:T1,T2,...` pairs), `SEEDS`, `PER_P`,
`MAX_JOBS`, `SKIP_DONE=1`, `OUT_ROOT` / `OUT_DIR`. Each run writes
`<OUT_DIR>/<encoding>/N<N>_T<T>/seed<seed>/metrics.json`; a failed run leaves
its log next to it and is listed in `failed_runs.txt`. The `p` grid of a run
is `python experiments/characteristic_p/characteristic_p.py grid N T`.

## Run why the QELM state readout decays with `p N T` (issue #305)

[`pnt_decay/`](pnt_decay/README.md) runs `experiments/pnt_decay/pnt_decay.py`
(one fixed Haar U(4) circuit per seed) over encodings, sizes `N` and depths
`T`, with `p` on a grid in `p N T`: the exact signal of the record-averaged
state, the first-order volumes `V_eff` and `V_feat`, and, from sampled
trajectories, the noise, the ridge, the oracle linear readout and the
Gaussian prediction of the accuracy:

```bash
# the campaign of the README: N = 4 to 10, T = N/2 to 4N, 8 circuits
ENCODINGS="charge bell" SEEDS="$(seq -s ' ' 42 49)" MAX_JOBS=4 \
  OUT_DIR=outputs/pnt_decay/main ./experiments/pnt_decay/pnt_decay.sh

# only the exact part (signal, V_eff, V_feat), no trajectories: cheap
SAMPLE=0 PNT_VALUES="0" ENCODINGS="charge bell" SEEDS="$(seq -s ' ' 42 49)" \
  MAX_JOBS=4 OUT_DIR=outputs/pnt_decay/volumes ./experiments/pnt_decay/pnt_decay.sh

# on the cluster: N = 12 (16 times the exact cost of N = 10)
SIZES="12:6,12,24,48" ENCODINGS="charge bell" SEEDS="$(seq -s ' ' 42 49)" \
  MAX_JOBS=16 OUT_ROOT=/scratch/$USER/qelm ./experiments/pnt_decay/pnt_decay.sh

# figures and pnt_summary.json; --volumes fills V_feat of runs that lack it
uv run python experiments/pnt_decay/plot_pnt_decay.py outputs/pnt_decay/main \
  --volumes outputs/pnt_decay/volumes --out outputs/pnt_decay/figures
```

Options of the launcher (environment variables): `ENCODINGS` (default
`charge`), `SIZES` (`N:T1,T2,...` pairs, default
`"4:2,4,8,16 6:3,6,12,24 8:4,8,16,32 10:5,10,20,40"`), `SEEDS` (default 42 to
51), `PER_P` (trajectories per `p`, default 3000), `PNT_VALUES` (grid in
`p N T`), `SAMPLE=0` (exact part only), `MAX_JOBS` (one BLAS thread each when
above 1), `SKIP_DONE=1` (resume), `OUT_ROOT` / `OUT_DIR`. Each run writes
`<OUT_DIR>/<encoding>_N<N>_T<T>_seed<seed>/metrics.json`; a failed run keeps
its log next to it and is listed in `failed_runs.txt`. Cost per run at
`N = 10`, `T = 40`: about 4 minutes of exact evolution and 15 minutes of
trajectories.

## Run the effect-space rank against p (issue #313)

[`effect_rank/`](effect_rank/README.md) runs
`experiments/effect_rank/effect_rank.py` once per size `N` and seed: one
circuit per class (Haar, U(1), Z2, Clifford), depth `T = N`, and one fixed
mask per seed, nested across `p` = 0, 0.05, ..., 1. Each run writes
`N<N>_seed<seed>.json` (or `N<N>_seed<seed>_<classes>.json` with `--kinds`):

```bash
# the campaign of the README: N = 3 to 7 for all classes, N = 8 for U(1)
# and Clifford, 10 seeds, then the figures in outputs/effect_rank/figures
./experiments/effect_rank/effect_rank.sh

# one run by hand
uv run python experiments/effect_rank/effect_rank.py --n 6 --seed 0 \
  --out outputs/effect_rank
uv run python experiments/effect_rank/effect_rank.py --n 8 --seed 0 \
  --kinds u1 clifford --out outputs/effect_rank

# figures and summaries only
uv run python experiments/effect_rank/plot_effect_rank.py outputs/effect_rank \
  --out outputs/effect_rank/figures
```

Options of the launcher (environment variables): `OUT_DIR` (default
`outputs/effect_rank`), `SIZES` (all classes, default `"3 4 5 6 7"`), `SEEDS`
(default 0 to 9), `LARGE_SIZES` (default `8`) and `LARGE_KINDS` (classes run
at those sizes, default `"u1 clifford"`). Runs that have their JSON are
skipped. Options of the script: `--depth` (default `T = N`), `--p-step`
(default 0.05), `--kinds`. Cost on 4 cores, per seed: seconds up to `N = 6`,
about 10 minutes at `N = 7` (Haar), about 20 minutes at `N = 8` (U(1)).

## Check the chaos and the locality of the reservoirs (issue #243)

```bash
uv run python experiments/diagnostics/diagnostics_physiques.py
```

A measurement-induced transition needs a chaotic unitary dynamics (to keep a
volume law at `p > 0`) and a local one (a light cone, for the competition
between the spreading and the measurements). The script measures both, with
the diagnostics of `QELM.evaluation.chaos_locality`, on two families of
reservoirs (`--families`):

| family | key | reservoir | step |
| --- | --- | --- | --- |
| continuous | `tfim_all_to_all` | TFIM of `conf/models/TFIM.yaml`, `h = 10` (`--tfim-h`) | `exp(-i H 0.25)` |
| continuous | `ising_hz0` | open Ising chain of #241, `h_x = 1.05`, `h_z = 0`, `J_i` in `[0.5, 1.5]` | `exp(-i H 0.3)` |
| continuous | `ising_hz05` | the same chain with `h_z = 0.5`, the reservoir of #241 | `exp(-i H 0.3)` |
| continuous | `xxz` | clean Heisenberg chain of #236, `J = Delta = 1`, `h = 0` | `exp(-i H 0.1)` |
| continuous | `xxz_disorder` | the same chain with fields `h_i` in `[-1, 1]` (`--xxz-h`) | `exp(-i H 0.1)` |
| discrete | `floquet` | Floquet Ising chain of Skinner et al. (2019), #239 | one half-layer |
| discrete | `haar` | Haar-random two-qubit gates, as `haar_circuit` | one half-layer |
| discrete | `clifford` | random two-qubit Clifford gates, as `clifford_circuit` | one half-layer |

The Haar and Clifford circuits draw new gates at every step, as in the
experiments, and their dynamics is averaged over `--circuit-draws` draws. A
circuit with new gates at every step has no spectrum, so part A uses their
Floquet version: one draw of the gates of a period, repeated in time.

The 1D Hamiltonians and the Floquet bricks are rebuilt in
`QELM.evaluation.chaos_locality` with the conventions of their pull requests
(#238, #240, #242), so that the diagnostics run on `main`. It writes seven
figures per family, each with its JSON, in
`outputs/diagnostics_physiques/<date_time>/<family>/`, and `summary.json`
(`--out` to change the folder):

- `level_spacing.png` (part A): histogram of the unfolded level spacings of
  the central third of every symmetry sector (parities, charge, reflection),
  pooled over `--realisations` disorder draws, against Poisson `exp(-s)`, the
  GOE `(pi/2) s exp(-pi s^2/4)` and the GUE. The mean gap ratio `<r>` in each
  title reads without unfolding: 0.386 for Poisson, 0.531 for the GOE, 0.600
  for the GUE.
- `entropy_growth.png` (part B1): half-chain `S_A(t)` at `p = 0` from the
  Néel state (top row) and from `|+y>^N` (bottom row), one curve per `N`
  (`--N-growth`). `|+y>^N` has zero energy for the TFIM and the Ising chains
  (infinite temperature), so `S_A` saturates near the Page value; the Néel
  state is an extreme of the `- J Z Z` couplings and saturates lower; for the
  SU(2)-symmetric XXZ chain `|+y>^N` is an eigenstate and nothing grows. A local
  model grows linearly at a rate that does not depend on `N` (`max_rate` in
  the JSON).
- `otoc.png` (part B2): `C(x, t) = (1/2) <|[Z_x(t), Z_x0]|^2>` at infinite
  temperature, `x0 = N/2`: a "V" for a local model.
- `reference_qubit_delta.png` (part B3a): a reference qubit `R` in a Bell pair
  with `x0`, the rest of the chain in the Néel state; the mean entropy
  `-<Delta S_Q(x, t)>` that one extra measurement at `(x, t)` would remove from
  `R` (averaged over its outcome, not applied), at `--p-volume` and
  `--p-area`, on a log color scale. It is exactly zero until the information
  on `R` reaches `x`.
- `reference_qubit_cutoff.png` (part B3b): `<S_Q(t)>` when the outcomes of
  the measurements at `|x - x0| > l` are not recorded (the state is averaged
  over them), for `l` in `--cutoffs` (`-1`: nothing recorded, `S_Q = 1`).
- `velocities.png` (part B2b, local models only): the entanglement velocity
  `v_E`, slope of the half-chain `S_A(t) ~ v_E t` (`N = 12`) from random
  product states (infinite temperature, 1 bit per site at equilibrium),
  averaged over `--velocity-draws` states (`--velocity-circuit-draws` draws
  of a random circuit); the butterfly velocity `v_B`, slope
  of the front `C(r, t*) = 0.5` of the spreading of `Z_0(t)` from the edge of
  the chain (`N = 11`); and the Lieb-Robinson velocity `v_LR`, 1 site per
  half-layer for a circuit and the Nachtergaele-Sims bound `7.57 ||h_bond||`
  for a Hamiltonian. A chaotic local model has `v_E <= v_B <= v_LR`.
- `scrambling.png` (part B2c, every model): the scrambling time at fixed
  `N = 11` (`--N-scrambling`). `Z_x0` starts at the centre, and the time is
  the first one at which `C(x, t) = (1/2) <|[Z_x0(t), Z_x]|^2>` reaches
  `0.5` (`--scrambling-threshold`) on every site: `~ (N/2) / v_B` for a local
  model.

The default sizes (`N = 12` for the continuous spectra and 10 for the
quasi-energies, 6 to 12 for the growth, 10 for the OTOC, 8 for the reference
qubit, 11 and 12 for the velocities, 11 for the scrambling time) take about
two hours; `--quick` runs tiny sizes in seconds, `--models ising_hz05 haar` a
subset of the reservoirs and `--parts spectra growth otoc reference
velocities scrambling` a subset of the diagnostics (each part of each family
has its own random generator, so a part run alone gives the same figure as in
the full run).

## Learn S_R of the reference qubit from the final Clifford state (issue #292)

`experiments/clifford_state_readout/clifford_state_readout.py` (config
`conf/clifford_state_readout.yaml`) simulates, at one size `N` and for every
`p` of `task.p_values`, `task.samples_per_p` trajectories of the Clifford
brickwork of `QELM.models.circuits.stabilizer` (reference qubit `R` in a Bell
pair with the middle site, `task.scramble_steps` unmeasured steps, then
`task.steps = 2N` measured steps), and fits readouts of the final state of the
system to the entropy `S_R` of `R` (0 or 1 bit; the purity is `1 - S_R / 2`).
Physics, readouts and results: [`clifford_state_readout/README.md`](clifford_state_readout/README.md).

```bash
uv run python experiments/clifford_state_readout/clifford_state_readout.py N=8
MAX_JOBS=4 ./experiments/clifford_state_readout/clifford_state_readout.sh
SCRAMBLE=2N MAX_JOBS=4 ./experiments/clifford_state_readout/clifford_state_readout.sh
uv run python experiments/clifford_state_readout/plot_clifford_state_readout.py \
  outputs/clifford_state_readout/<date_time>
```

Options of the launcher (environment variables): `OUT_ROOT`, `OUT_DIR`,
`N_VALUES` (default `6 8 10 12 16 20`), `SEEDS` (`42 43 44`), `PER_P`
(`2000`), `SCRAMBLE` (`0`, or `2N` for the scrambling of Gullans & Huse),
`READOUTS` (Hydra list, default every readout), `SAVE_ARRAYS` (`false`),
`SKIP_DONE` (`true`), `MAX_JOBS` (`1`). A run at `N = 20` takes about 4 GB
of memory (the pooled quadratic ridge): keep `MAX_JOBS <= 2` for it on a
16 GB machine.

Each run writes `N<N>_seed<seed>/metrics.json` (per `p`: the oracle
`<S_R>`, the `R2` and mean absolute error of each readout trained at that
`p`, and of each readout trained on all `p` at once with its mean
prediction), its log and its config. The plot script writes
`order_parameter.png`, `r2_per_p.png`, `r2_pooled.png`, their data and
`summary.json` (averages over seeds and crossings of consecutive sizes) in
the sweep folder.

## Run the early-layers study of the linear QELM on M (issue #288)

Which rounds of the record does the ridge on `vec(M)` read? One fixed circuit
per seed (Haar U(4), or U(1) as a control), the reference qubit of
`nonlinear_M`, `T = 2N`. Per `p`: the weights and the signal share of each
round, windows and ablations of `M`, and the exact bounds of
[`documentation/notes/early-layers-proof.md`](../documentation/notes/early-layers-proof.md).

```bash
uv run python experiments/early_layers/early_layers.py N=8 seed=42 early_task.encoding=ghz
MAX_JOBS=4 ./experiments/early_layers/early_layers.sh      # 5 configurations x 10 seeds
uv run python experiments/early_layers/plot_early_layers.py outputs/early_layers/<date_time> \
    --out experiments/early_layers/figures
```

Launcher options: `N_VALUES`, `SEEDS`, `CONFIGS` (`gates:encoding` pairs),
`PER_P`, `DEPTH`, `P_VALUES`, `MAX_JOBS`, `SKIP_DONE`, `OUT_DIR`, `OUT_ROOT`.
At `N = 8` and `T = 16` a run of 8 values of `p` and 4000 trajectories per `p`
takes 5 to 15 minutes on one core.

## Run the tomography and purity of the reference qubit (issue #277)

The task of `nonlinear_M/` (reference qubit `R` in a Bell pair with the
middle site, Haar U(4) gates, one fixed circuit per seed), with two
continuous targets instead of the Z label: the Bloch vector
`(<X_R>, <Y_R>, <Z_R>)` of `R` given the record, and its purity
`Tr(rho_R^2)`. One run, from the repository root:

```bash
uv run python experiments/bloch_purity/bloch_purity.py N=8 seed=42
```

The sweep of the figures (`N = 8`, `T = 2N`, 8000 trajectories per `p`,
10 circuits), then the two figures:

```bash
MAX_JOBS=4 ./experiments/bloch_purity/bloch_purity.sh
uv run python experiments/bloch_purity/plot_bloch_purity.py \
    outputs/bloch_purity/<date_time> --out outputs/bloch_purity/<date_time>/figures
```

On the cluster, larger sizes and more circuits:

```bash
OUT_ROOT=/scratch/qelm N_VALUES="8 10 12" SEEDS="$(seq 42 61)" \
    SAVE_ARRAYS=false MAX_JOBS=16 ./experiments/bloch_purity/bloch_purity.sh
```

Options of the launcher (`PER_P`, `DEPTH`, `P_VALUES`, `ENCODING`, `FIXED`,
`SAVE_ARRAYS`, `MAX_JOBS`, `SKIP_DONE`) are listed at the top of
`bloch_purity.sh`. Each run writes `metrics.json` (and `bloch_purity.npz`) to
`<OUT_DIR>/N<N>_seed<seed>/`; the plot script writes `bloch_vector_N<N>.png`,
`purity_N<N>.png` and `summary.json`. Results:
[`bloch_purity/README.md`](bloch_purity/README.md).

Finite-size comparison, nonlinear readouts and variance probe (#282):

```bash
N_VALUES="10 8 6" NONLINEAR=abs SAVE_ARRAYS=false MAX_JOBS=4 \
    ./experiments/bloch_purity/bloch_purity.sh
uv run python experiments/bloch_purity/plot_bloch_fss.py \
    outputs/bloch_purity/<date_time> --out outputs/bloch_purity/<date_time>/figures
```

`plot_bloch_fss.py` writes `bloch_fss.png`, `purity_variance.png`,
`bloch_nonlinear.png` (runs with `NONLINEAR=true`) and `fss_summary.json`;
`readout_learning_curve.py` draws the learning curves of the readouts from
one `bloch_purity.npz`.

## Learn the per-trajectory charge variance of a U(1) circuit (issue #299)

`experiments/charge_variance/charge_variance.py` (config
`conf/charge_variance.yaml`) simulates, at one size `N` and for every `p` of
`task.p_values`, `task.samples_per_p` trajectories of the random U(1)
brickwork of Barratt et al. (2022) (`QELM.evaluation.charge_variance`: the
chain starts in `(|N//2> + |N//2 - 1>) / sqrt(2)`, `T = N` steps, every site
measured in Z with probability `p` after each layer), and fits readouts of
`<Z_i>` and `<Z_i Z_j>` of the final state (exact, and from `task.n_shots`
bitstrings) to the exact `Var(Q)`. Physics, readouts and results:
[`charge_variance/README.md`](charge_variance/README.md).

```bash
uv run python experiments/charge_variance/charge_variance.py N=8
MAX_JOBS=4 ./experiments/charge_variance/charge_variance.sh
uv run python experiments/charge_variance/plot_charge_variance.py \
  outputs/charge_variance/<date_time>
```

Options of the launcher (environment variables): `OUT_ROOT`, `OUT_DIR`,
`N_VALUES` (default `6 8 10 12`), `SEEDS` (`42 43 44`), `PER_P` (`2000`),
`N_SHOTS` (Hydra list, default `[100,1000]`), `READOUTS` (Hydra list,
default every readout), `SAVE_ARRAYS` (`false`), `SKIP_DONE` (`true`),
`MAX_JOBS` (`1`). The state vectors are dense: a run at `N = 12` takes about
1 GB of memory and twenty minutes on one core.

Each run writes `N<N>_seed<seed>/metrics.json` (per `p`: the exact
`4 <Var(Q)>` and the ratio `1 - <Var^2> / (3 <Var>^2)` with bootstrap
errors, and for each feature set the `R2` and mean absolute error of each
readout trained at that `p`, and of each readout trained on all `p` with its
mean prediction), its log and its config. The plot script writes
`order_parameter.png`, `r2_per_p.png`, `r2_pooled.png`, `shots.png`, their
data and `summary.json` (averages over seeds and crossings of consecutive
sizes) in the sweep folder.

## Run the Fourier expressivity of the QELM (issue #309)

[`fourier_expressivity/`](fourier_expressivity/README.md) runs
`experiments/fourier_expressivity/fourier_expressivity.py` once per dynamics,
size `N` and fixed circuit, with depth `T = N`. Each run computes the exact
transfer matrix `C(p)` of the record and readout features onto the Bloch
monomials, for every `p`, and writes its measures:

```bash
# the default grid: N = 4, 6, 8 (10 circuits), N = 10 (2 circuits), 4 dynamics
MAX_JOBS=4 ./experiments/fourier_expressivity/fourier_expressivity.sh

# a quick look, without N = 10
SIZES="4:10 6:10 8:10" MAX_JOBS=4 ./experiments/fourier_expressivity/fourier_expressivity.sh

# figures and summary_table.json, in the sweep folder
uv run python experiments/fourier_expressivity/plot_fourier_expressivity.py \
  outputs/fourier_expressivity/<date_time>
```

Options of the launcher (environment variables):

- `MODELS`: the dynamics, default `"haar u1 z2 clifford"`.
- `SIZES`: `N:circuits` pairs, default `"4:10 6:10 8:10 10:2"`. The seeds are 42, 43, and so on.
- `T_FACTOR`: sets the depth `T = T_FACTOR * N`, default 1.
- `P_VALUES`: the `p` grid, default 0 to 1 by 0.05.
- `TASK_SAMPLES`: number of inputs used to score the QELM (R2, accuracy), default 3000. Set it to 0 to skip the scores.
- `DEGREES`: Fourier degrees of the targets, default `"1 2 3"`.
- `PAIRS`: correlator features added to the linear ones, `none` (default),
  `same-time` (`M_{t,i} M_{t,j}` and the final `Z_i Z_j`) or `all` (every
  pair `M_k M_l`, records and final readout).
- `MAX_JOBS`: number of runs at once, default 4. Each run gets one BLAS thread.
- `SKIP_DONE=1`: resume a sweep.
- `OUT_ROOT` / `OUT_DIR`: where the sweep is written.

Each run writes `<OUT_DIR>/<model>_N<N>_T<T>_seed<seed>/metrics.json`. A run that fails leaves its log next to that folder and is listed in `failed_runs.txt`.

## Run the effect spectrum and ridge bias/variance (issue #334)

[`ridge_spectrum/`](ridge_spectrum/README.md) measures, on the Haar circuits
of `effect_mipt`, the spectrum of the effects of the full record (`level1`)
and the bias/variance of the ridge readout of the local features (`level2`):

```bash
# one run of each level
uv run python experiments/ridge_spectrum/ridge_spectrum.py level1 --n 6 --seed 0 --records 6000
uv run python experiments/ridge_spectrum/ridge_spectrum.py level2 --n 8 --seed 0 --kmax 256

# the full sweep of the README (about 3 hours on 4 cores)
JOBS=4 ./experiments/ridge_spectrum/ridge_spectrum.sh

# figures and summary.json, in outputs/ridge_spectrum/figures
uv run python experiments/ridge_spectrum/plot_ridge_spectrum.py outputs/ridge_spectrum
```

Options of the script: `--p` (grid), `--records` (level I, Born records per
point), `--kmax` (level II, shots per input), `--sizes` (train, validation
and test inputs), `--max-reps` (cap on the `K`-shot repetitions), `--out`,
`--tag`. The launcher reads `JOBS` (parallel runs, default 4) and `OUT_ROOT`
(default `outputs`). Each run writes
`outputs/ridge_spectrum/level<1|2>_N<n>_seed<s>.json`.

## Map the MIPT in the ridge readout at K = infinity (issue #337)

Clifford QELM (stim): the group of the effect `G` gives the ridge with
infinitely many shots exactly (span, `E_perp` of each monomial, spectrum of
the covariance, locality). Run and plot:

```bash
experiments/clifford_ridge/population.sh
uv run python experiments/clifford_ridge/plot_population.py outputs/clifford_ridge
```

The transition probes alone: `clifford_ridge.py transition --n 32 --t 64`.
Follow-up (issue #339), Haar against Clifford and the entropy profile `S(l)`:
`experiments/clifford_ridge/haar_locality.sh`, then `plot_locality.py` and
`plot_haar_span.py`.
Follow-up (issue #341), the ridge on record features as an exact Fourier
filter: `experiments/clifford_ridge/fourier_filter.sh`, then
`plot_fourier_filter.py`.
Follow-up (issue #349), the two-filter split
`E_perp = E_circuit + E_readout(k)`: `experiments/clifford_ridge/two_filters.sh`,
then `plot_two_filters.py outputs/two_filters`.
Follow-up (issue #352), Haar trajectories against Haar ridge locality:
`experiments/clifford_ridge/haar_order.sh`, then `plot_haar_order.py`.
Results and reading in `experiments/clifford_ridge/README.md`.

## Plot the spectrum of the effect dictionary (issue #356)

[`dictionary_spectrum/`](dictionary_spectrum/README.md) plots the weight
histogram `N(l)` of the Clifford effect group (`N = 12` to 24, with and
without the final readout) and the sorted spectrum of the record covariance
`F` with Haar gates (`N = 4, 6`). Reading in French:
[`documentation/notes/spectre-du-dictionnaire.md`](../documentation/notes/spectre-du-dictionnaire.md).

```bash
experiments/dictionary_spectrum/run.sh
uv run python experiments/dictionary_spectrum/plot_clifford_weights.py outputs/dictionary_spectrum
uv run python experiments/dictionary_spectrum/plot_haar_spectrum.py outputs/dictionary_spectrum
```

## Draw the Pauli <-> Bloch/Fourier figures (issue #364)

[`pauli_bloch/`](pauli_bloch/README.md) draws six pedagogical figures of the
isomorphism between Pauli strings and the Bloch/Fourier monomials of the dense
encoding. Everything is exact and runs in about 15 s on a laptop.

```bash
uv run python experiments/pauli_bloch/plot_pauli_bloch.py experiments/pauli_bloch/figures
```

Options: `--seed` (circuits and random inputs), `--n` (qubits of the last
figure, default 6), `--circuits` (Haar circuits averaged, default 20),
`--depth` (largest number of layers, default 6).

The two figures of the Pauli transfer matrix as the Fourier kernel (issue
#369), options `--seed` and `--p` (dephasing probability, default 0.5):

```bash
uv run python experiments/pauli_bloch/plot_ptm_kernel.py experiments/pauli_bloch/figures
```

## Map the bipartite entropy S(l) of the effect dictionary (issue #358)

```bash
experiments/bipartite_entropy/run_all.sh          # OUT=..., JOBS=4; about 5 h
uv run python experiments/bipartite_entropy/analyse.py --runs outputs/bipartite_entropy
```

One size by hand: `run.py haar --n 12 --samples 2000` or
`run.py clifford --n 64 --samples 600` (options `--t`, `--p`, `--seed`,
`--stride` for the Haar interval starts, `--out`). A run resumes from the
`p` already written. Results and reading in
`experiments/bipartite_entropy/README.md`.

## Draw the QELM verdict figures (issue #303)

`experiments/qelm_verdict/plot_verdict.py` runs no simulation. It reads
`experiments/dehghani_decoder/figures/summary.json` and the figure data copied
into `experiments/qelm_verdict/sources/` (#292, #299). It then applies the same
crossing criterion (resolved crossings of consecutive sizes, the Bayes share
`g`, the shrinkage of pooled readouts) to every curve. Results and the French
argument map: [`qelm_verdict/README.md`](qelm_verdict/README.md),
[`documentation/notes/qelm-voit-il-la-mipt.md`](../documentation/notes/qelm-voit-il-la-mipt.md).

```bash
uv run python experiments/qelm_verdict/plot_verdict.py
```

It writes `fig1_meme_circuit.png`, `fig2_controles_u1.png`,
`fig3_retrecissement.png`, `fig4_critere_fss.png` and `verdict_summary.json`
to `experiments/qelm_verdict/figures/` (option `--out`), in a few seconds.

The Clifford run to `N = 32` (calcul 6.A of the note) simulates; it resumes
where it stopped (finished `(N, seed)` files are skipped):

```bash
uv run python experiments/qelm_verdict/clifford_fss.py --regime scrambled \
    --N 12 16 24 32 --seeds 20 --n-traj 6000 --n-parity 40 --jobs 4 \
    --out outputs/qelm_verdict/clifford_fss
uv run python experiments/qelm_verdict/clifford_fss.py --regime T2N \
    --N 12 16 24 32 --seeds 40 --n-traj 10000 --n-parity 60 --jobs 4 \
    --out outputs/qelm_verdict/clifford_fss
uv run python experiments/qelm_verdict/plot_clifford_fss.py \
    outputs/qelm_verdict/clifford_fss --out experiments/qelm_verdict/figures
```

On 4 cores, the scrambled sweep takes about 1.6 h; a `T = 2N` circuit at
`N = 32` takes about 17 min.

## Find the state and record regimes across gate symmetries (issue #311)

`experiments/symmetry_regimes/symmetry_regimes.sh` runs
`experiments/nonlinear_M/nonlinear_M.py` on the grid gate family
(`nonlinear_task.circuit`) x encoding x target (`nonlinear_task.target`, Z or
X of `R`) x seed, and `plot_symmetry_regimes.py` draws the figures. Results:
[`symmetry_regimes/README.md`](symmetry_regimes/README.md).

```bash
MAX_JOBS=4 OUT_DIR=outputs/symmetry_regimes/run \
    ./experiments/symmetry_regimes/symmetry_regimes.sh
MAX_JOBS=4 OUT_DIR=outputs/symmetry_regimes/run TARGETS=x SEEDS="42 43 44" \
    SKIP_DONE=1 ./experiments/symmetry_regimes/symmetry_regimes.sh
uv run python experiments/symmetry_regimes/plot_symmetry_regimes.py \
    outputs/symmetry_regimes/run --out experiments/symmetry_regimes/figures
```

At `N = 8`, `T = 16`, 3000 trajectories per `p` and 16 values of `p`, a run
takes about 3 min on one core; the Z grid (120 runs) takes about 1.5 h on 4
cores, the X grid (72 runs) about 1 h.

## Check the general Fourier framework at small N (issue #353)

`experiments/fourier_framework/small_n_table.py` builds, for each seed, one
Haar and one Clifford circuit with the same mask (open brickwork, `T = N`),
enumerates every record, expands every effect on the `4^N` Pauli strings, and
prints the structure of the span (dimension, commutators, purification Renyi
entropies) and the population ridge errors (with the two-filter split). It is
exact; it backs section 9 of
[`documentation/notes/cadre-fourier-general.md`](../documentation/notes/cadre-fourier-general.md).
Results: [`fourier_framework/README.md`](fourier_framework/README.md).

```bash
uv run python experiments/fourier_framework/small_n_table.py \
    --n 4 --seeds 10 --out outputs/fourier_framework
```

About 1 min at `N = 4` on 4 cores (circuits with more than 14 bits are
skipped).

## Write your own

1. Copy the test script and make the copy executable:

   ```bash
   cp experiments/example/test_experiment.sh experiments/example/my_sweep.sh
   chmod +x experiments/example/my_sweep.sh
   ```

2. Edit the `Parameters` block: `EXPERIMENT` names the output folder, and the
   bash arrays (`N_VALUES=(4 6 8)`) hold the values to sweep. Add a loop for any
   new swept parameter.
3. Edit the overrides passed to `uv run`. Any key in `conf/` takes a
   `key=value` override, as on the command line, for example
   `"training/regression=linear"`, `"TFIM.J=2.0"` or
   `"projective_measurement.p=0.5"`. Group choices use `/`, values use `.`.
4. To run your own experiment logic instead of the pipeline, copy
   `experiments/example/run_experiment.py`, put the logic in its `main`, and call that
   file instead of `main.py`. It accepts the same overrides.

Rules that keep runs clean:

- Folder names passed in `hydra.run.dir` must not contain `=`: Hydra's override
  parser rejects it inside a value. Use `N4_seed0`, not `N=4_seed=0`.
- `set -euo pipefail` at the top stops the script at the first failing run, so
  a sweep never continues silently past an error.
- A script that should be shared goes in a pull request; a personal one can
  stay untracked.

## Hydra multirun

Hydra can also sweep on its own with `-m`, without a bash loop:

```bash
uv run python main.py -m N=4,6 seed=0,1 \
  hydra.sweep.dir=outputs/multirun
```

Each combination goes to a numbered subfolder of `hydra.sweep.dir`. The bash
loop is easier to read and to extend (for example to chain a plotting step
after the runs), which is why the scripts here use it.

## Run the pedagogical min-cut figures (issue #383)

[`mincut_pedagogy/`](mincut_pedagogy/README.md), from that folder:

```bash
cd experiments/mincut_pedagogy
uv run python fig_circuits.py figures                 # figures 1 and 2, seconds
uv run python data.py figures/mincut_data.json        # about 3 minutes
uv run python fig_curves.py figures/mincut_data.json figures   # figures 3 and 4
uv run python ecircuit_data.py figures/ecircuit_data.json      # about 1 minute
uv run python fig_ecircuit.py figures/ecircuit_data.json figures  # figure 5
uv run python rank_data.py figures/rank_data.json              # about 1 minute
uv run python fig_mirror.py figures/rank_data.json figures/ecircuit_data.json figures
uv run python sk_profile_data.py figures/sk_profile_data.json   # about 6 minutes, 4 cores
uv run python fig_sk_profile.py figures/sk_profile_data.json figures
uv run python fig_trace_pi.py figures/haar_dense_data.json figures
uv run python fig_overlap.py figures/haar_dense_data.json figures/sk_profile_data.json figures
uv run python fig_priors.py figures
```

## Run the record contrast and eta_2 (issue #406)

[`record_contrast/`](record_contrast/README.md): Born-averaged relative
contrast `Var_x Pr(m|x) / E_x[Pr(m|x)]^2` of the records for 2-design and
product Bloch inputs, Haar and Clifford, no final readout, `T = 2N` and `4N`.

```bash
export OMP_NUM_THREADS=1
R="uv run python experiments/record_contrast/run.py --out outputs/record_contrast"
$R --model clifford --n 8 --samples 600 --seed 11      # N = 12, 16, 20 alike
$R --model clifford --n 64 --samples 200 --seed 16 --max-rank 0   # design only
$R --model haar --n 10 --samples 250 --seed 3          # about 15 minutes, 4 cores
$R --model haar --n 12 --samples 24 --seed 4 --p 0.1 0.125 0.15 0.175 0.2 0.225 0.25
uv run python experiments/record_contrast/eta_check.py --out outputs/record_contrast
uv run python experiments/record_contrast/figures.py \
    --runs outputs/record_contrast --out outputs/record_contrast
```

`--max-rank r` skips the product contrasts of Clifford groups of rank above
`r` (their `2^r` elements are enumerated). Haar `N = 12` costs about 30 s per
sample (the evolution of the `4096 x 4096` Kraus operator).

## `fisher_anatomy/` — anatomy of the Fisher frame J against p (#413)

Spectrum, exact rank, Pauli-weight structure, circuit average and fluctuations of
the Born-weighted Fisher frame `J = E_m[c(m) c(m)^T]` of Haar circuits (Clifford as
a reference), periodic brickwork, `T = 4N`, no final readout. See
`fisher_anatomy/README.md`.

```bash
experiments/fisher_anatomy/overnight.sh          # about 9 h on 4 cores, resumable
uv run python experiments/fisher_anatomy/analyse.py \
    --born-runs experiments/born_budget/runs
```

## `synthetic_tasks/` — the transition as a learnability transition of flat tasks (#418)

Flat Gaussian Pauli targets decoded from `K` Born shots of Haar input states by
the ridge `(J_S + lambda)^-1 phi / K`, with `lambda = (2^N + 1)/K` (i.i.d.) or
`1/K` (flat); test `R^2` against `p` and its exact second-moment formula. See
`synthetic_tasks/README.md`.

```bash
uv run python experiments/synthetic_tasks/run.py --n 4 --circuits 512 --states 64
uv run python experiments/synthetic_tasks/run.py --n 6 --circuits 128 --states 32
uv run python experiments/synthetic_tasks/run.py --n 8 --circuits 24 --states 16  # about 3 h
uv run python experiments/synthetic_tasks/analyse.py \
    --born-runs experiments/born_budget/runs
```

## `reference_bayes/` — reference qubit read by a Bayesian decoder that knows the circuit (#432)

Periodic Haar brickwork of #407 (gates and measured sites fixed per circuit),
a hidden bit `Q` written on the middle site after `t0 = 2N` scrambling
half-layers, then `T = 2N` more; the exact decoder computes
`P(m | Q, U)` for both `Q` (the Bell-pair reference qubit `R`). Outputs: entropy
and purity of `R`, Bayes accuracy from `K` records. See
`reference_bayes/README.md`.

```bash
uv run python experiments/reference_bayes/run.py --sizes 4 6 8 10 12 \
    --circuits 1000 600 400 200 64 --chunk 8 --out RUNS        # about 1 h on 4 cores
uv run python experiments/reference_bayes/run.py --sizes 14 --circuits 24 --chunk 2 \
    --ps 0.11 0.13 0.15 0.16 0.17 0.18 0.19 0.20 0.21 0.23 0.25 --out RUNS  # about 1 h 15
uv run python experiments/reference_bayes/run.py --sizes 4 6 8 10 \
    --circuits 600 400 200 100 --t0 0 --out RUNS_T0ZERO          # Dehghani protocol
uv run python experiments/reference_bayes/analyse.py --runs RUNS \
    --out experiments/reference_bayes/figures
```

`run.py` skips the `(N, p)` files already written, so an interrupted sweep
resumes where it stopped.

## `z2_parity/` — learnability of the parity in Z2-symmetric circuits (#433)

Global parity `prod_i Z_i` of a monitored brickwork of parity-conserving gates,
read by the exact Bayes decoder that knows the circuit, and by a ridge on
`vec(M)`. See `z2_parity/README.md`. Each run writes one JSON per circuit
(resumable); `analyse.py` writes the figures and `summary.json`.

```bash
uv run python experiments/z2_parity/run.py --N 4 6 8 10 --seeds 8 --n-traj 1000
uv run python experiments/z2_parity/run.py --N 12 --seeds 8 --n-traj 500
uv run python experiments/z2_parity/run.py --N 14 --seeds 8 --n-traj 300   # ~20 min on 4 cores
uv run python experiments/z2_parity/run.py --N 16 --seeds 6 --n-traj 160   # ~70 min on 4 cores
uv run python experiments/z2_parity/analyse.py --runs outputs/z2_parity
```

## `parity_decoder/` — parity of a basis input with a circuit-aware decoder (#430)

Parity of a uniform basis-state input decoded from `K` records by the exact Bayes
posterior `prod_k <x|e_{m_k}|x>` (and by the linear decoder of #418 in the `Z`
subspace), with and without unmeasured scrambling layers before the monitored
ones; crossings of the Bayes accuracy at `K = 2N`, of the Shannon information of
one record and of `Y` of the `Z` strings. See `parity_decoder/README.md`.

```bash
experiments/parity_decoder/run.sh            # about 6 h on 4 cores, resumable
uv run python experiments/parity_decoder/analyse.py
uv run python experiments/parity_decoder/collapse.py --quantity "bayes_acc|2N" I1 Y_Z
## `pauli_probes/` — isotropic tomography with single-Pauli probes (#435)

The flat-task learnability of `synthetic_tasks/` with the Haar pure inputs replaced
by the finite ensemble of mixed states `(I ± P_a) / 2^N` (uniform non-identity Pauli
string, uniform sign), matched ridge `lambda = (4^N - 1)/K`; Monte Carlo with exact
Born shots of the probes and the exact formula with `sigma^2 = 1/(4^N - 1)`. See
`pauli_probes/README.md`.

```bash
uv run python experiments/pauli_probes/run.py --n 4 --circuits 128 --probes 64
uv run python experiments/pauli_probes/run.py --n 6 --circuits 24 --probes 32
uv run python experiments/pauli_probes/run.py --n 8 --circuits 6 --probes 16 \
    --shots 1 4 16 64                                    # about 1 h on 4 cores
uv run python experiments/pauli_probes/analyse.py --runs outputs/pauli_probes/runs \
    --born-runs /path/to/born-budget-407/runs \
    --moments /path/to/transition-map-416/moments
## `product_encoding/` — does a product (angle) encoding see the transition? (#434)

Exact Pauli spectrum of the effect of the #392/#407 Haar circuit (`T = 4N`, no
final readout), split by weight and by span on the ring, plus its `Y`-free part.
It gives the one-shot `R^2` of linear targets on product inputs (Bloch sphere or
XZ circle, `iid` or `flat` target prior) and of fixed-weight sectors. Answer: no
robust signature of `p_c`. See `product_encoding/README.md`.

```bash
for n in 4 6 8 10; do uv run python experiments/product_encoding/run.py --n $n; done  # about 1 h on 4 cores
uv run python experiments/product_encoding/run.py --n 12 --samples 40 \
    --p 0.05 0.10 0.14 0.17 0.20 0.25 0.35 0.50                              # about 1 h
uv run python experiments/product_encoding/analyse.py
```

## `cluster_spt/` — topological (Z2×Z2 cluster) MIPT read from edge inputs (#445)

Measurement-only cluster chain (open, `X_i` with probability `p`, otherwise
`Z_{i-1} X_i Z_{i+1}`), input on the edge logical qubits, Clifford ranks of the
effect group on two references. The SPT phase hides the input for times
exponential in `N`; the trivial phase reads it only jointly (`I_2(L:R) = 2`
bits). The depth gain `G_edge` collapses at `p_c = 0.5008 ± 0.0039`,
`nu = 1.40 ± 0.10`. See `cluster_spt/README.md`.

```bash
R=experiments/cluster_spt/run.py
OMP_NUM_THREADS=1 uv run python $R --n 16 --samples 2000 --ratios 1 2 3 4   # N up to 128, about 30 min in all
OMP_NUM_THREADS=1 uv run python $R --start plus --n 32 --samples 600 --ratios 1 2 3 4
uv run python experiments/cluster_spt/analyse.py
```

## `symmetric_cluster/` — three phases of the symmetric cluster circuit (#448)

Lavasani–Alavirad–Barkeshli circuit (random symmetric three-qubit Cliffords
`p_u`, `X_i` measurements `p_s`, cluster measurements `p_t`), edge probe
`I_2(L:R)` and bulk probe `Delta`. Three calibration cuts (`N` up to 128) and
the triangle (`N` = 32, 64). The edge probe recovers the paper's critical
points (0.355, 0.663, 0.102). See `symmetric_cluster/README.md`.

```bash
R=experiments/symmetric_cluster/run.py
for cut in ps0 pt0 pu03; do OMP_NUM_THREADS=1 uv run python $R --cut $cut --n 32 --samples 600; done
OMP_NUM_THREADS=1 uv run python $R --cut grid --n 64 --samples 200 --ratios 2
uv run python experiments/symmetric_cluster/analyse.py
```

## `cluster_edge_decoder/` — one-shot decoding of the Z2×Z2 edge bit (#459)

Empirical task on the circuit of `symmetric_cluster/`: label `y = P_odd`
(the edge bit, a conserved charge), input `M_T ∈ {0, ±1}^{T×N}`, 80/20
split. Ridge on `vec(M_T)` stays at 1/2 everywhere (the bit is a parity of
`~N/2` outcomes); the linear decoder over GF(2) reaches the Bayes ceiling
and locates the SPT ↔ trivial transition at `p_c = 0.4977 ± 0.0019`,
`nu = 1.40 ± 0.10`. See `cluster_edge_decoder/README.md`.

```bash
R=experiments/cluster_edge_decoder/run.py
export OMP_NUM_THREADS=1
for n in 8 16 32; do uv run python $R --cut pu0 --n $n --circuits 40; done
uv run python $R --cut pu0 --n 64 --circuits 20 --ridge-circuits 3 --shots 6000
for n in 16 32; do uv run python $R --cut pu0f --n $n --circuits 400 --gf2-circuits 40 --ridge-circuits 0; done
uv run python $R --cut pu0f --n 64 --circuits 400 --gf2-circuits 20 --ridge-circuits 0 --shots 6000
uv run python $R --cut pu0f --n 128 --circuits 400 --gf2-circuits 0 --ridge-circuits 0
for n in 16 32 64 128; do uv run python $R --cut vol --n $n --circuits 200 --gf2-circuits 0 --ridge-circuits 0; done
uv run python $R --cut grid --n 16 --circuits 100 --gf2-circuits 20 --ridge-circuits 5
uv run python $R --cut grid --n 32 --circuits 100 --gf2-circuits 10 --ridge-circuits 2
uv run python experiments/cluster_edge_decoder/analyse.py
```

## `blackbox_k1/` — black-box one-shot training against the exact `R^2(K=1)` (#442)

The QELM readout trained from `S` input states with one shot each (state-prior online
training of Romancino et al., one-hot record readout; ridge on parities of at most `k`
record bits; pair estimate), never using `E_m` or `J`, against the exact one-shot
score and the depth gain `G` of #438. It reaches the exact value only for
`S ≈ 30-100 x 4^N x 2^{H_2(record)}` (pair estimate: `≈ 20 x 2^{H_2}`), so the check
is possible at `N = 4` (and `N = 6` at small `p T`). See `blackbox_k1/README.md`.

```bash
OMP_NUM_THREADS=1 uv run python experiments/blackbox_k1/run.py --n 4 --circuits 12 \
    --s-max 20 --parity 1 2 --workers 3                       # about 3 h on 4 cores
OMP_NUM_THREADS=1 uv run python experiments/blackbox_k1/run.py --n 6 \
    --p 0.08 0.16 0.24 0.32 --circuits 4 --s-min 10 --s-max 19 --parity 1 --records 200
uv run python experiments/blackbox_k1/analyse.py
```

## `amplitude_encoding/` — real against complex amplitude encoding, no pre-scrambling (#455)

Record purity `W(m)` and transpose overlap `Q(m) = 2^N Tr[rho_m rho_m^T] - 1` of the
#392/#407 circuit (`T = 4N`, no final readout), Haar `N = 4-10` and Clifford
`N = 16-256`. The complex amplitude encoding reads `E[W] / (2^N - 1)` (the 2-design
limit of #454) and the real one `(W + Q) / 2`. Answer: both see the bulk transition
without `V`, with the `(p_c, nu)` of the purity; the missing odd-`Y` strings of the real
encoding cost only `O(2^-N)`. See `amplitude_encoding/README.md`.

```bash
for n in 4 6 8; do uv run python experiments/amplitude_encoding/run.py --model haar --n $n; done
uv run python experiments/amplitude_encoding/run.py --model haar --n 10 --samples 400   # about 40 min on 4 cores
for n in 16 32 64 128; do uv run python experiments/amplitude_encoding/run.py --model clifford --n $n; done
uv run python experiments/amplitude_encoding/run.py --model clifford --n 256 --samples 200  # about 20 min
uv run python experiments/amplitude_encoding/analyse.py
## `prescrambled_encoding/` — product encoding + unmonitored pre-scrambling `V` (#453)

The uniform-Bloch (or dense-angle) product encoding of #434, followed by `2N`
unmeasured half-layers `V` before the monitored circuit. With `V` the one-shot
`R^2` crosses and collapses at the bulk transition (Clifford `N = 16-128`:
`p_c = 0.1610 ± 0.0003`, `nu = 1.44 ± 0.02`), but it equals the mean record purity
within 0.1-1 % for each fixed `V`: `V` turns the task into the isotropic one, at a raw
signal `~3^-N`. See `prescrambled_encoding/README.md`.

```bash
R="uv run python experiments/prescrambled_encoding/run.py"
for n in 16 32 64 128; do                                    # about 2.5 h on 4 cores
  X=""; [ $n = 16 ] && X="--exact-rank 16"
  $R --model clifford --n $n $X                              # fresh V per circuit
  for s in 0 1 2; do $R --model clifford --n $n --v fixed --v-seed $s $X; done
  $R --model clifford --n $n --depth 0 $X                    # no V
done
for n in 4 6 8; do                                           # Haar, exact effects
  $R --model haar --n $n
  for s in 0 1 2; do $R --model haar --n $n --v fixed --v-seed $s; done
  $R --model haar --n $n --depth 0
done
for d in 1 2 4 8 32; do $R --model haar --n 8 --depth $d --p 0.10 0.17 0.25; done
$R --model haar --n 10
$R --model haar --n 10 --v fixed --v-seed 0 --samples 100
$R --model haar --n 10 --depth 0 --samples 100
uv run python experiments/prescrambled_encoding/analyse.py
## `sign_classification/` — one-shot sign classification of an isotropic observable (#451)

Binary task `y = sgn <psi|O|psi>`, global 2-design inputs (Haar or stabilizer), one
shot, sign of the LMMSE prediction. Exact accuracy from the Kraus operator along Born
records, compared with Sheppard's formula on `R^2(K=1)` and with the direct
experiment (`N` = 4-8). Then the depth gain of the accuracy, rescaled by
`pi (2^N + 1)`, from Clifford samples of `Delta` with FSS (`N` = 16-128). See
`sign_classification/README.md`.

```bash
R="uv run python experiments/sign_classification/run.py"; export OMP_NUM_THREADS=1
$R exact --n 4 --circuits 10000; $R exact --n 6 --circuits 4000         # 1 + 4 min
$R exact --n 4 --gate haar --circuits 10000; $R exact --n 6 --gate haar --circuits 4000
$R direct --n 4 --inputs haar --circuits 1600 --states 500 --p 0.03 0.09 0.15 0.21 0.3 0.39
$R direct --n 4 --inputs stabilizer --circuits 1600 --states 500 --p 0.03 0.09 0.15 0.21 0.3 0.39
$R exact --n 8 --circuits 1200; $R exact --n 8 --gate haar --circuits 800   # 20 + 14 min
for spec in 16:4000 32:2000 64:1000 128:300; do                              # 3, 5, 10, 17 min
  uv run python experiments/depth_gain/run.py --n ${spec%%:*} --circuits ${spec##*:} \
      --ratios 2 4 --workers 2 --out outputs/sign_classification/stim
done
uv run python experiments/sign_classification/analyse.py
# report figures (PDF): Clifford N = 16-128, Haar N = 4-12 from the Delta_2 samples of #378
uv run python experiments/sign_classification/report.py \
    --haar-runs /mnt/project-files/pc-nu-no-readout/runs
```

## `trace_cost/` — shots, tasks and circuits needed to reconstruct `Tr J` (#465)

Cost of `Tr J_S = mean of W(m)` for one task x `S` shots, `S` tasks x one shot
and the splits in between, Haar and Clifford, plus the task-based estimator
`(2^N + 1) X`. See `trace_cost/README.md`.

```bash
O=outputs/trace_cost
uv run python experiments/trace_cost/run.py haar --n 4 --circuits 128 --out $O
uv run python experiments/trace_cost/run.py haar --n 6 --circuits 64 --out $O
uv run python experiments/trace_cost/run.py haar --n 8 --circuits 24 --mixed 256 --out $O  # about 75 min
for n in 4 8 16 32; do uv run python experiments/trace_cost/run.py clifford --n $n --circuits 256 --out $O; done
uv run python experiments/trace_cost/run.py clifford --n 64 --circuits 128 --out $O
uv run python experiments/trace_cost/run.py haar-long --n 4 --circuits 64 --tasks 4 --shots 1024 --p 0.10 0.20 0.30 --out $O/long
uv run python experiments/trace_cost/run.py haar-long --n 6 --circuits 32 --tasks 4 --shots 1024 --p 0.10 0.20 0.30 --out $O/long
uv run python experiments/trace_cost/run.py haar-long --n 8 --circuits 8 --tasks 2 --shots 512 --p 0.10 0.30 --batch 64 --out $O/long
uv run python experiments/trace_cost/analyse.py --runs $O --out $O/figures
```
