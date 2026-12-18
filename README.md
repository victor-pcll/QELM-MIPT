# QELM-MIPT

**Seeing the measurement-induced phase transition with a linear readout of the measurement record.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

When local unitary gates scramble quantum information while local measurements, applied at rate `p`, keep extracting it, a monitored circuit goes through a measurement-induced phase transition (MIPT) at a critical rate `p_c`. Its usual order parameters are nonlinear functions of the state of one trajectory, so measuring them needs post-selection on the measurement record, at a cost exponential in the number of measurements.

This repository treats the monitored circuit as a **quantum extreme learning machine (QELM)**: an eavesdropper sees only the classical record and tries to learn the input state from it with the simplest decoder there is, a linear readout. For inputs drawn from a 2-design, the best linear readout of a single record is also Bayes-optimal, so its score measures learnability itself, and the transition shows up as a learnability transition. The code simulates Haar and Clifford brickwork circuits, computes the Pauli weights of the effects of every record, and extracts `(p_c, ν)` by finite-size scaling.

The figures below are those of the EPFL report.

## The circuit

<p align="center">
  <img src="documentation/figures/readme/fig_circuit.png" width="520" alt="Monitored brickwork circuit used as a quantum extreme learning machine">
</p>

The input is an `N`-qubit state `ρ(x)`. Each half-layer of the periodic brickwork of two-qubit gates `U` is followed by a `Z` measurement of each site with probability `p` (red dots). The outcomes `s_j = ±1` form the record `m`; gates and outcomes define the Kraus operator `K_m`, and `m` occurs with probability `Tr[E_m ρ(x)]`, with `E_m = K_m† K_m`. A linear readout of the records gives the prediction `ŷ`, compared with the target `y` through `R²`.

## Results

### Purification of the input

<table>
  <tr>
    <td align="center" width="50%"><img src="documentation/figures/readme/fig_haar_delta.png" alt="Purification entropy Delta_2 in Haar circuits"></td>
    <td align="center" width="50%"><img src="documentation/figures/readme/fig_clifford_i3.png" alt="Tripartite information I_3 in Clifford circuits"></td>
  </tr>
  <tr>
    <td><b>Haar circuits.</b> Born and circuit average of the Rényi-2 entropy left in the references, <code>Δ₂(m) = N − log₂(1 + W(m))</code>, at <code>T = 4N</code> for <code>N = 4–12</code>. Below <code>p_c</code> the references stay mixed; above it they purify. Inset: data collapse.</td>
    <td><b>Clifford circuits.</b> Tripartite information <code>I₃</code> of the references for three contiguous quarters, read from the same Pauli weights, at <code>T = 4N</code> for <code>N = 16–512</code>. The curves cross near <code>I₃ ≃ −0.5</code>. Inset: data collapse.</td>
  </tr>
</table>

### Single-shot learnability

<table>
  <tr>
    <td align="center" width="50%"><img src="documentation/figures/readme/fig_haar_r2k1.png" alt="Single-shot learnability R^2(K=1) in Haar circuits"></td>
    <td align="center" width="50%"><img src="documentation/figures/readme/R2_heatmap_N256_green.png" alt="Phase diagram of the Z2xZ2 symmetric circuit read from R^2(K=1)"></td>
  </tr>
  <tr>
    <td><b>Learnability transition.</b> Bayes-optimal single-shot score <code>R²(K=1)/R²_max</code> for all <code>4^N − 1</code> Pauli targets, 2-design inputs, Haar circuits at <code>T = 4N</code>. The score rises from the mixed phase, where the record says almost nothing about the input, to saturation in the pure phase, and the curves cross at <code>p_c</code>.</td>
    <td><b>Phases of a symmetric circuit.</b> The same score over the phase diagram of the <code>Z₂×Z₂</code>-symmetric monitored Clifford circuit at <code>N = 256</code>. It has three plateaus: <code>0</code> (volume law), <code>1/4</code> (SPT, two edge qubits that no local measurement reads) and <code>1</code> (trivial).</td>
  </tr>
</table>

All Haar and Clifford points use 1000 circuits per point, with every observable of a model computed on the same circuits (see [`experiments/report_figures/`](experiments/report_figures/README.md)).

### Critical point and exponent

| Circuit | Observable | Sizes | `p_c` | `ν` |
| --- | --- | --- | --- | --- |
| Clifford | `Δ₂` | 64–512 | 0.1603(3) | 1.30(2) |
| Clifford | `I₃` | 64–512 | 0.1597(3) | 1.18(9) |
| Clifford | `R²(K=1)` | 64–512 | 0.1600(7) | 1.26(7) |
| Haar | `Δ₂` | 8–12 | 0.170(5) | 1.54(19) |
| Haar | `R²(K=1)` | 8–12 | 0.171(5) | 1.60(20) |

The Clifford values agree with the literature (`p_c = 0.1593(5)`, `ν = 1.28(2)`, Gullans and Huse 2020), and the Haar `p_c` agrees with `p_c = 0.17(1)` (Zabalo et al. 2020). With `N ≤ 12`, the Haar exponents are not converged.

## Quick start

The project is managed with [uv](https://docs.astral.sh/uv/) and needs Python 3.12 or newer.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
uv sync                                            # create .venv with all dependencies
cp .env.example .env                               # local secrets and paths
uv run python main.py models=TFIM N=12 evolution.dt=0.05
```

Scientific parameters live in the Hydra configuration under `conf/` and can be overridden from the command line. The report figures are rebuilt with the scripts of [`experiments/report_figures/`](experiments/report_figures/README.md).

## Layout

| Path | Role |
| --- | --- |
| `src/QELM/models/` | Hamiltonians and random brickwork circuits: Haar, U(1), Clifford and Floquet gates (`circuits/`) |
| `src/QELM/encoding/` | Initial-state encodings of the input |
| `src/QELM/training/` | Measurements, features and readouts (closed-form ridge regression) |
| `src/QELM/evaluation/` | Entropies, learnability scores, purification, finite-size scaling and data collapse |
| `src/QELM/utils/plots/` | Shared plotting style, including the report style |
| `conf/` | Hydra configuration, mirroring `src/QELM/` |
| `experiments/` | One folder per experiment, each with its script, launcher and README |
| `notebooks/` | Benchmarks against published figures, and result notebooks |
| `documentation/` | Setup, configuration, layout, checkpoints, code quality, and the algorithms (in French) |
| `main.py` | Entrypoint of the Hydra pipeline |

More detail is in [`documentation/`](documentation/README.md), and the algorithms (simulation, measurements, ridge readout, Fourier framework, finite-size scaling) are described in [`documentation/algorithmes.md`](documentation/algorithmes.md).

## Tests and code quality

```bash
uv run pytest
uv run ruff format --check
uv run ruff check
uv run mypy
```

Data and outputs (`data/`, `outputs/`, `wandb/`, `*.h5`, `*.npy`, ...) are not committed. See [`documentation/checkpoints.md`](documentation/checkpoints.md) for where runs and checkpoints are written.

## License

This project is released under the [MIT License](LICENSE).
