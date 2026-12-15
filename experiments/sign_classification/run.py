#!/usr/bin/env python3
"""One-shot sign classification of an isotropic observable (#451): simulations.

Two modes, depths ``T = 2N`` and ``4N`` read on the same run:

- ``exact``: for each ``p``, ``--circuits`` circuits (gates and measured sites
  drawn afresh) and one Born record of ``I / d`` each; per record ``f(m)``,
  ``q(m) = d Tr(M e_m)`` and ``W(m)`` (``record_terms``). Exact accuracies for
  Haar inputs follow from their means (``analyse.py``).
- ``direct``: the experiment itself, ``--states`` input states per circuit
  (Haar or stabilizer), one shot each; labels ``y`` and predictions ``f(m)``.

One observable ``O`` per run (``--obs-seed``), shared by all ``p``.

Output: ``<out>/<mode>_<gate>[_<inputs>]_N<N>.npz``.

Examples::

    OMP_NUM_THREADS=1 uv run python experiments/sign_classification/run.py exact \\
        --n 6 --circuits 3000
    OMP_NUM_THREADS=1 uv run python experiments/sign_classification/run.py direct \\
        --n 4 --inputs stabilizer --circuits 1600 --states 500
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from QELM.evaluation import blackbox_k1 as bb
from QELM.evaluation import sign_classification as sc

P_DEFAULT = [round(0.03 * i, 2) for i in range(1, 14)]

_OBS: np.ndarray | None = None
_KER: np.ndarray | None = None


def _init(obs: np.ndarray, ker: np.ndarray | None) -> None:
    global _OBS, _KER
    _OBS, _KER = obs, ker


def exact_task(task: tuple) -> tuple:
    n, p, gate, n_circ, seed = task
    assert _OBS is not None
    rng = np.random.default_rng(seed)
    out = np.zeros((3, n_circ, 2))
    for i in range(n_circ):
        c = bb.draw_circuit(n, p, 4 * n, rng, gate=gate)
        r = sc.record_terms(c, [2 * n, 4 * n], _OBS, _KER, 1, rng)
        out[0, i], out[1, i], out[2, i] = r.fhat[0], r.q[0], r.weight[0]
    return p, out


def direct_task(task: tuple) -> tuple:
    n, p, gate, inputs, n_circ, n_states, seed = task
    assert _OBS is not None
    rng = np.random.default_rng(seed)
    ys, fs = [], []
    for _ in range(n_circ):
        c = bb.draw_circuit(n, p, 4 * n, rng, gate=gate)
        psi = bb.sample_inputs(n, n_states, rng, inputs)
        y, f = sc.direct_accuracy(c, psi, _OBS, [2 * n, 4 * n], rng)
        ys.append(y.astype(np.int8))
        fs.append(f.astype(np.float32))
    return p, np.concatenate(ys), np.concatenate(fs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["exact", "direct"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gate", choices=list(bb.GATES), default="clifford")
    ap.add_argument("--inputs", choices=list(bb.INPUTS), default="haar")
    ap.add_argument("--circuits", type=int, default=1000, help="per p")
    ap.add_argument("--states", type=int, default=500, help="per circuit (direct)")
    ap.add_argument("--chunks", type=int, default=8, help="tasks per p")
    ap.add_argument("--kernel-samples", type=int, default=4_000_000)
    ap.add_argument("--p", type=float, nargs="+", default=P_DEFAULT)
    ap.add_argument("--obs-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("outputs/sign_classification"))
    args = ap.parse_args(argv)
    n = args.n
    t0 = time.time()
    obs = sc.isotropic_observable(n, np.random.default_rng((args.obs_seed, n, 451)))
    ker = None
    if args.mode == "exact":
        ker = sc.sign_kernel(
            obs, args.kernel_samples, np.random.default_rng((args.obs_seed, n, 7))
        )
    per = -(-args.circuits // args.chunks)
    tasks: list[tuple] = []
    for ip, p in enumerate(args.p):
        for j in range(args.chunks):
            seed = (args.seed, n, ip, j, 0 if args.mode == "exact" else 1)
            if args.mode == "exact":
                tasks.append((n, p, args.gate, per, seed))
            else:
                tasks.append((n, p, args.gate, args.inputs, per, args.states, seed))
    fn = exact_task if args.mode == "exact" else direct_task
    with Pool(args.workers, initializer=_init, initargs=(obs, ker)) as pool:
        res = pool.map(fn, tasks, chunksize=1)
    ps = np.array(args.p)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    args.out.mkdir(parents=True, exist_ok=True)
    common = {
        "p": ps,
        "depths": np.array([2 * n, 4 * n]),
        "sigma2": sc.target_variance(obs),
        "config": json.dumps(config),
    }
    if args.mode == "exact":
        arr = np.stack(
            [np.concatenate([r[1] for r in res if r[0] == p], axis=1) for p in ps]
        )  # (n_p, 3, n_records, 2)
        name = f"exact_{args.gate}_N{n}.npz"
        np.savez_compressed(
            args.out / name,
            fhat=arr[:, 0],
            q=arr[:, 1],
            weight=arr[:, 2],
            **common,  # type: ignore[arg-type]
        )
    else:
        y = np.stack([np.concatenate([r[1] for r in res if r[0] == p]) for p in ps])
        f = np.stack([np.concatenate([r[2] for r in res if r[0] == p]) for p in ps])
        name = f"direct_{args.gate}_{args.inputs}_N{n}.npz"
        np.savez_compressed(args.out / name, y=y, fhat=f, **common)  # type: ignore[arg-type]
    print(f"{name}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
