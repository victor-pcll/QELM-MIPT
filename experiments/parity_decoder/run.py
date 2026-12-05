"""Parity of basis-state inputs decoded with knowledge of the circuit (issue #430).

For each circuit (periodic Haar brickwork, optional unmeasured scrambling
half-layers, then ``T = depth_factor * N`` monitored half-layers, no final
readout), one pool of Born records of the maximally mixed input is drawn and
:func:`QELM.evaluation.parity_decoder.evaluate_circuit` gives the normalised
learnability ``Y`` of every ``Z`` weight and the accuracy and ``R^2`` of the
Bayes-optimal and of the linear (#418) parity decoders for ``K = 1`` and
``K = kappa * 2^N`` and ``K = c * N``. One JSON line per circuit in
``<out>/<variant>_N<N>.jsonl``; finished circuits are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from QELM.evaluation.parity_decoder import (  # noqa: E402
    draw_scrambled_circuit,
    evaluate_circuit,
)


def ks_for(
    n: int,
    records: int,
    kappas: list[float],
    per_qubit: list[float],
    max_fraction: float,
) -> list[int]:
    """``K = 1``, ``kappa 2^N`` and ``c N``, at most ``max_fraction`` of the pool."""
    ks = {1}
    cand = [kappa * 2**n for kappa in kappas] + [c * n for c in per_qubit]
    for value in cand:
        k = max(1, int(round(value)))
        if k <= max_fraction * records:
            ks.add(k)
    return sorted(ks)


def variant_name(scramble_factor: int) -> str:
    return "plain" if scramble_factor == 0 else f"scrambled{scramble_factor}"


def run_job(a: dict) -> dict:
    n, p, c = a["n"], a["p"], a["circuit"]
    tag = f"parity|{a['scramble_factor']}|{n}|{p:.4f}|{c}|{a['seed']}"
    rng = np.random.default_rng(zlib.crc32(tag.encode()))
    circuit = draw_scrambled_circuit(
        n, p, a["depth_factor"] * n, a["scramble_factor"] * n, rng
    )
    t0 = time.time()
    r = evaluate_circuit(circuit, a["records"], a["ks"], a["inputs"], rng)
    r.update(
        n=n,
        p=p,
        circuit=c,
        records=a["records"],
        depth=a["depth_factor"] * n,
        scramble=a["scramble_factor"] * n,
        inputs=a["inputs"],
        seconds=time.time() - t0,
    )
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--p", type=float, nargs="+", required=True)
    ap.add_argument("--circuits", type=int, default=16)
    ap.add_argument("--records", type=int, default=1024, help="pool size R")
    ap.add_argument("--kappa", type=float, nargs="+", default=[1 / 64, 1 / 16, 1 / 4])
    ap.add_argument(
        "--per-qubit",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
        help="also K = c N records (the Bayes decoder needs K ∝ N)",
    )
    ap.add_argument(
        "--max-fraction",
        type=float,
        default=0.125,
        help="largest K as a fraction of the pool (importance resampling)",
    )
    ap.add_argument("--inputs", type=int, default=1000, help="test inputs per K")
    ap.add_argument("--depth-factor", type=int, default=4)
    ap.add_argument(
        "--scramble-factor",
        type=int,
        default=2,
        help="unmeasured half-layers per qubit before the monitored ones (0: none)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="outputs/parity_decoder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = variant_name(a.scramble_factor)
    jobs = []
    for n in a.n:
        path = out / f"{name}_N{n}.jsonl"
        done = set()
        if path.exists():
            done = {
                (r["circuit"], f"{r['p']:.4f}")
                for r in map(json.loads, path.read_text().splitlines())
            }
        ks = ks_for(n, a.records, a.kappa, a.per_qubit, a.max_fraction)
        jobs += [
            {
                "n": n,
                "p": p,
                "circuit": c,
                "records": a.records,
                "ks": ks,
                "inputs": a.inputs,
                "depth_factor": a.depth_factor,
                "scramble_factor": a.scramble_factor,
                "seed": a.seed,
            }
            for c in range(a.circuits)
            for p in a.p
            if (c, f"{p:.4f}") not in done
        ]
    print(f"{len(jobs)} jobs ({name})", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            with open(out / f"{name}_N{r['n']}.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(
                f"[{i + 1}/{len(jobs)}] N={r['n']} p={r['p']:.2f} c={r['circuit']} "
                f"Y_par={r['y_parity']:.2f} Y_Z={r['y_z']:.2f} "
                f"I1={r['info_bits']:.2f} "
                f"({r['seconds']:.0f} s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
