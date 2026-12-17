# Cost of reconstructing `Tr J`: shots, tasks and circuits (issue #465)

**Question.** The MIPT signal of the QELM sits in `Tr J`, the trace of the
Born-weighted Fisher frame `J` (#407, #418). Its empirical version on `S`
records is `Tr J_S = (1/S) sum_s W(m_s)`, with

    W(m) = d Tr[e_m^2] - 1 = 2^(N - S_2(m)) - 1,     d = 2^N,

`e_m` the normalised effect of record `m` and `S_2(m)` its Rényi-2 entropy.
How many records does `Tr J_S` need, and should the budget go into many shots
of **one task** (one input state) or **one shot of many tasks**?

## Setting

- Haar: periodic brickwork of `born_spectrum` (Haar gates, `Z` measurement of
  each site with probability `p` after every half-layer, `T = 4N`, no final
  readout). Tasks: Haar-random pure inputs.
- Clifford: same brickwork with random two-qubit Cliffords (`clifford_ridge`),
  `T = 4N`. Tasks: random stabilizer inputs (`4N` random Clifford layers on
  `|0>`).
- Three random levels: the **circuit** `C` (gates and measured sites), the
  **task** `psi`, the **shot** `m ~ Born(psi)`.

Code: `QELM.evaluation.trace_cost`; `run.py` (simulations), `analyse.py`
(summary and figures). Tests: `tests/test_trace_cost.py`.

## Exact statements (derived, checked by the tests)

1. **S tasks x 1 shot is exact Born(I/d) sampling.** `Pr(m | psi) = Tr[E_m psi]`
   is linear in `psi` and a 2-design (even a 1-design) averages to `I / d`, so
   a record drawn with a fresh random input is a sample of `Born(I / d)`. The
   mean of `W` over `S` tasks x 1 shot is unbiased for `Tr J_C` with variance
   `V_0 / S`, `V_0 = Var_{Born(I/d)}[W]`.
2. **1 task x S shots is biased.** With a fixed input,
   `E[W | psi] = Tr J + u . g(psi)` (`u_a = E_0[W c_a]`, `g` the Pauli
   coefficients of `psi`). The estimator converges to `E[W | psi]`, not to
   `Tr J`: its error has a floor `V_task = Var_psi E[W | psi]`.
3. **Intermediate splits.** `n` tasks x `k` shots, `S = n k`:
   `Var = V_shot / S + V_task / n = [V_0 + (k - 1) V_task] / S`. At fixed `S`
   one shot per task is always best; the loss of `k` shots per task is the
   factor `1 + (k - 1) V_task / V_0`.
4. **Clifford: the shots carry no noise.** Whether a measurement is random and
   the entropy of the references depend on the unsigned stabilizer group only.
   So `W(m) = 2^(N - S_2) - 1` is **the same for every record of a circuit**:
   `Tr J_C` is known from one record (in fact from the circuit alone,
   one stabilizer run on Bell pairs), whatever the task. All the cost is
   circuit to circuit.
5. **Task-based estimator.** Using the known input as a learning task does,
   `X = d <psi|e_m|psi> - 1` gives `E[(d + 1) X] = Tr J` (2-design). For an
   effect of rank `2^{S_2}` its relative variance per sample is about
   `(d - 1) / Tr J + 1 ≈ 2^{S_2} + 1`: exponential in `S_2`, so in `N` in the
   volume-law phase (derived for projector effects, `r << d`; checked below).

## Data (measured)

| family | N | circuits per p | per circuit |
|---|---|---|---|
| Haar | 4, 6, 8 | 128, 64, 24 | 32 tasks x 16 shots + 512 (N = 8: 256) Born(I/d) records |
| Haar, long | 4, 6, 8 | 64, 32, 8 | 4 (N = 8: 2) tasks x 1024 (512) shots, 1024 (512) one-shot tasks, 1024 (512) Born(I/d) records, independent |
| Clifford | 4, 8, 16, 32, 64 | 256 (N = 64: 128) | one Bell-pair run (`S_2`, `r_0`) + 32 stabilizer tasks (`r_psi`) |

`p` in {0.05, 0.10, 0.15, 0.20, 0.30, 0.40} (long runs: 0.10, 0.20, 0.30;
N = 8: 0.10, 0.30). `p_c ≈ 0.16-0.17` for both families.

Figures and `summary.json`: project folder `trace-cost-465/` (not committed).
Reproduce: the commands at the top of `run.py`, then
`uv run python experiments/trace_cost/analyse.py --runs DIR --out DIR`.

## Results

All variances are relative, `Var / (Tr J)^2`; `10^-4` is a relative error of 1 %.

**1. One record already gives `Tr J_C` to ~20 % (Haar, measured).** The
variance of `W(m)` over the records of one circuit is `0.01-0.04 (Tr J)^2` for
`N = 4, 6, 8` at every `p <= 0.2`, and smaller above (`variance_levels.png`,
panel 1). 16 records give 5 %, 400 records 1 %.

**2. One task x S shots vs S tasks x 1 shot (Haar, measured, `designs_haar.png`).**
Both follow `V_shot / (n k) + V_task / n` (lines) within errors. They are equal
up to `S ~ S* = V_shot / V_task`, after which one task stops improving:

| N, p | `V_task` | floor of one task | `S*` |
|---|---|---|---|
| 4, 0.10 | `(1.9 ± 0.3) 10^-4` | 1.4 % | 130 |
| 4, 0.20 | `(6.4 ± 1.6) 10^-5` | 0.8 % | 350 |
| 4, 0.30 | `(5 ± 3) 10^-6` | 0.2 % | 900 |
| 6, 0.10 | `(9 ± 8) 10^-6` | 0.3 % | ~4000 |
| 6, 0.20 | `(5 ± 2) 10^-6` | 0.2 % | ~3000 |
| 8, 0.10 / 0.30 | `< 3 10^-5` (2 sigma, 8 circuits) | not resolved | `> 1000` |

The task-to-task part falls by about 20 from `N = 4` to 6: in Haar circuits a
single input state is a good proxy of the maximally mixed one, and the
difference only shows at sub-percent precision.

**3. Clifford: zero shot noise, zero task noise (exact, tested).** `Tr J_C` is
read from one record of any task. Only the circuits fluctuate.

**4. The circuits dominate the MIPT signal (measured).** The signal is the
circuit average `E[W] = E_C[Tr J_C]`. Circuit-to-circuit variance:
Haar `0.1-0.4` below `p_c` (`N = 4-8`), Clifford `0.4-2.2`, growing with `N`
below `p_c` (`N = 64`: 2.0 at `p = 0.05`, 2.2 at 0.10, 0.43 at 0.15). At `p <= 0.10` the Haar circuit
variance is 4 to 36 times the one-record variance, comparable to it at
`p = 0.15-0.20`, and 2 to 7 times below it at `p = 0.3`. So **one task x one
shot per circuit is the efficient design in the volume-law phase**; a few
records per circuit help near and above `p_c` (Haar). In Clifford one record
per circuit is always enough. Circuits needed for 1 % on `E[W]` with one
record each (`budget_circuits.png`): Haar 600 to 4000 at `p <= 0.15`
(`N = 4-8`); Clifford `2 10^3-4 10^3` at `p = 0.15` and up to `2 10^4` at
`p = 0.05-0.10` (`N = 64`).
The Clifford values at small `p` and large `N` are themselves estimated from
128-256 circuits of a heavy-tailed `2^{-S_2}`: inferred lower bounds.

**5. The task-based estimator is exponentially costlier (measured + derived,
`estimators.png`).** Its relative variance per sample follows
`(d - 1) / Tr J + 1 ≈ 2^{S_2} + 1` over four decades for Haar and Clifford:
`~2` in the area-law phase, `~140` at Clifford `N = 16, p = 0.05`. The direct
estimator is at `0.01-0.04` (Haar) or 0 (Clifford). Points with
`2^{S_2} > 32` tasks are under-sampled (grey crosses): the rare large `X` are
not seen, and only the derived law is quoted there.

## Total cost: circuits, records and classical time (follow-up)

`timing.py` measures the classical time of one record's `W(m)` (one core,
`T = 4N`, `p = 0.10`); `fss_budget.py` measures how many circuits per point a
finite-size-scaling analysis needs (Clifford, literature circuit, `2N`
half-layers, `E[S_2]` curves, `p = 0.12-0.20`, 400-600 circuits per point,
150 resamplings); `cost_figure.py` draws both.

**Cost per record: complexity (derived) and time (measured).** The
machine-independent cost of an analysis is the number of records, 9 values
of `p` x `C` circuits per size (one record per circuit), times the cost of
one record. Times are one core of an Intel Xeon at 2.30 GHz (cloud VM),
NumPy and stim 1.16, `T = 4N`, `p = 0.10`; they only give the scale.

| | cost of one record (derived) | growth (measured) | time per record (measured) | memory |
|---|---|---|---|---|
| Haar, Kraus operator | `O(N^2 4^N)` for the `2 N^2` gates on a `2^N x 2^N` matrix, plus `O(8^N)` for `K K^dagger` | x4.5-4.6 per added qubit (`N = 6-10`), x6.4 (`10 -> 12`) | `5e-5 s` (`N = 4`), `1.3e-3` (6), `0.028` (8), `0.57` (10), `23 s` (12) | `16 4^N` B: 64 GB at `N = 16` |
| Clifford, stim on Bell pairs | `O(N^3)` bit operations for the `2 N^2` gates, plus `O(p N^4)` for the measurements, on 64-bit words | `N^1.8` (16-32), `N^2.7` (32-64), `N^3.2` (128-256) | `4e-4 s` (`N = 4`), `2.9e-3` (16), `0.066` (64), `0.47` (128), `4.4 s` (256) | `O(N^2)` bits |

| target | records per size (Clifford, measured `C`) | records per size (Haar, inferred `C`) | Clifford `N = 16-128` | Haar `N = 6-10` |
|---|---|---|---|---|
| `p_c` to `± 0.005` | 9 x 50 = 450 | 9 x 20 = 180 | ~4 min | ~2 min |
| `nu` to `± 0.1` | 9 x 200 = 1800 | 9 x 53 = 477 | ~16 min | ~5 min |

**Circuits per point for `p_c` and `nu` (measured, Clifford, `figures/fss_budget.json`).**
Spread over resamplings of `C` circuits per `(N, p)`:

| sizes | `C` | `p_c` (collapse) | `nu` | crossing of the two largest |
|---|---|---|---|---|
| 16, 32, 64 | 50 | 0.161 ± 0.007 | 1.24 ± 0.15 | 0.163 ± 0.005 |
| 16, 32, 64 | 200 | 0.158 ± 0.005 | 1.20 ± 0.11 | 0.162 ± 0.004 |
| 16, 32, 64, 128 | 20 | 0.165 ± 0.004 | 1.43 ± 0.17 | 0.162 ± 0.004 |
| 16, 32, 64, 128 | 50 | 0.165 ± 0.004 | 1.41 ± 0.13 | 0.162 ± 0.003 |
| 16, 32, 64, 128 | 100 | 0.164 ± 0.003 | 1.41 ± 0.11 | 0.162 ± 0.002 |
| 16, 32, 64, 128 | 200 | 0.164 ± 0.002 | 1.40 ± 0.08 | 0.162 ± 0.001 |
| 16, 32, 64, 128 | 400 | 0.163 ± 0.002 | 1.38 ± 0.06 | 0.162 ± 0.001 |

- `p_c` to `± 0.005` takes 20-50 circuits per point; `nu` to `± 0.1` about
  100 (four sizes) to 200 (three sizes). Below about 20 circuits the crossing is biased low (0.150 at
  `C = 5`, sizes 16-64).
- Adding `N = 128` moves the full-data collapse from `p_c = 0.157`,
  `nu = 1.17` (sizes 16-64) to `0.163`, `nu = 1.36` (sizes 16-128): the shift is larger than
  the statistical spread at `C = 400`. Beyond a few hundred circuits the
  error on `nu` is set by the sizes and the window in `p`, not by `C`.
- A relative error of 1 % on `E[W]` (about `5 10^3` circuits per point) is
  not needed: `C = 100` is about 7 % on `E[W]`.

![cost](figures/cost_C_S.png)

`cost_C_S.png` (`cost_figure.py`). (a) `N = 8`, `p = 0.10`: pairs `(C, S)`
that give 5 % on `E[W]`, from the variances of the runs above; dots: optimum
`S = 1` when a new circuit is free; stars: optimum `S* = sqrt(kappa V_shot /
V_circ)` if a new circuit costs `kappa = 10^3` records (assumed, a hardware
job). (b) Classical time of one size of an FSS analysis, 9 values of `p` ×
`C` circuits × one record, with `C` from the table (Clifford, measured) and
for Haar the Clifford `C` times 0.26, the measured ratio of the
circuit-to-circuit variance of `S_2` at `N = 8` (inferred), at least 20.
Totals: Clifford `N = 16-128`, about 16 min (`nu`) and 4 min (`p_c`); Haar
`N = 6-10`, about 5 min (`nu`), where finite-size drift, not `C`, limits
`nu`.

```bash
uv run python experiments/trace_cost/timing.py --out DIR/timing.json
uv run python experiments/trace_cost/fss_budget.py run --out DIR/fss.json
uv run python experiments/trace_cost/fss_budget.py analyse --data DIR/fss.json --out DIR/fss_budget.json
uv run python experiments/trace_cost/cost_figure.py --runs DIR --timing DIR/timing.json --out DIR/cost_C_S.png
```

## What is measured and what is inferred

- Measured: every variance, design error and number in the tables above, on
  the stated circuits, sizes and `p`.
- Exact (derived and tested): statements 1-4 of the previous section.
- Derived, checked on the data: the law `(d - 1) / Tr J + 1` of the
  task-based estimator (exact derivation only for rank-`2^{S_2}` projector
  effects with `2^{S_2} << d`).
- Inferred: the trend of `V_task` with `N` (two resolved sizes), the
  extrapolation of the circuit counts to larger `N`.

## Limits

- `T = 4N`, no final readout, one geometry; Haar `N <= 8` (8 circuits only for
  the long runs at `N = 8`).
- `W(m)` needs the effect of the record: a classical computation exponential
  in `N` for Haar (one stabilizer run in Clifford), timed in the follow-up
  section above.
- Only the trace. The full `J_S` (spectrum, `d_eff`) needs `S` above the rank
  `2^C` and is biased at finite `S` (#407).
