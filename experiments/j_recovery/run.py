#!/usr/bin/env python3
"""Learning the eigenvalues and eigenvectors of J from one-shot data (#481).

For each gate set, ``p`` and circuit (periodic brickwork, depth ``T = 4N``):

1. The exact ``J`` of the circuit, by enumeration of all records of nonzero
   probability when there are at most ``--max-records`` of them, otherwise
   from ``--records`` Born records of ``I / d`` (with a split-half floor).
2. ``2^s_max`` Haar input states and ``2^s_max / 4`` validation states,
   **one shot each**. For each prefix of ``S = 2^s`` training states (and the
   first ``S / 4`` validation states):
   - the pair estimate of ``J`` and its recovery metrics (eigenvalues,
     overlap of the top-``K`` eigenspaces, recovery of each exact mode);
   - the error of the one-hot readout, of the same readout projected on the
     top-``K`` learned eigenvectors (``K`` and the ridge chosen on the
     validation states), of the projection on the exact support and of the
     best exact projection (oracle), all measured against the exact
     posterior mean ``E[X | m]``.

Output: ``<out>/<gate>_N<N>_p<p>_s<seed>.json``.

Example::

    uv run python experiments/j_recovery/run.py --n 4 --gate haar \\
        --p 0.08 0.16 0.3 --seeds 0 1 --s-min 8 --s-max 18
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from QELM.evaluation import blackbox_k1 as bb
from QELM.evaluation import j_recovery as jr


def exact_part(
    c: bb.Circuit, depth: int, rng: np.random.Generator, args: argparse.Namespace
) -> tuple[jr.Effects, np.ndarray, np.ndarray, dict]:
    """Exact (or Born-sampled) effects, their weights and ``J``."""
    n = c.n
    try:
        eff = jr.enumerate_effects(c, depth, max_records=args.max_records)
        w = eff.prob / eff.prob.sum()
        info: dict = {"mode": "enumeration", "records": int(eff.prob.size)}
        j = jr.exact_j(eff, w)
        info["floor"] = None
    except ValueError:
        psi = bb.sample_inputs(n, args.records, rng)
        bits = bb.run_shots(c, psi, rng, [depth])[depth]
        eff = jr.effects_along(c, depth, bits)
        r = bits.shape[0]
        w = np.full(r, 1.0 / r)
        j = jr.exact_j(eff, w)
        h = r // 2
        ja = jr.exact_j(
            jr.Effects(eff.bits[:h], eff.prob[:h], eff.x[:h]), np.full(h, 1 / h)
        )
        jb = jr.exact_j(
            jr.Effects(eff.bits[h:], eff.prob[h:], eff.x[h:]),
            np.full(r - h, 1 / (r - h)),
        )
        wt, vt = jr.spectrum(j)
        info = {"mode": "born", "records": r}
        info["floor"] = jr.recovery_metrics(wt, vt, ja, jb, n_eig=0, n_modes=0)
        info["floor"].pop("modes")
    return eff, w, j, info


def record_entropies(eff: jr.Effects, mode: str) -> dict[str, float]:
    """Shannon and collision (Renyi-2) entropies of the record, in bits.

    With Born samples, ``E_m[p(m)]`` and ``E_m[-log2 p(m)]`` are averages of
    the exact probabilities of the sampled records.
    """
    p = eff.prob
    if mode == "enumeration":
        q = p / p.sum()
        return {
            "entropy": float(-q @ np.log2(q)),
            "collision": float(-np.log2(q @ q)),
        }
    return {
        "entropy": float(-np.mean(np.log2(p))),
        "collision": float(-np.log2(np.mean(p))),
    }


def one_circuit(n: int, gate: str, p: float, seed: int, args: argparse.Namespace):
    rng = np.random.default_rng([seed, int(round(1000 * p)), n, gate == "clifford"])
    depth = 4 * n
    c = bb.draw_circuit(n, p, depth, rng, gate=gate)
    t0 = time.time()
    eff, w_eval, j_true, info = exact_part(c, depth, rng, args)
    w_true, v_true = jr.spectrum(j_true)
    s_max = 2**args.s_max
    psi = bb.sample_inputs(n, s_max, rng)
    bits = bb.run_shots(c, psi, rng, [depth])[depth]
    psi_v = bb.sample_inputs(n, min(s_max // 4, 2**args.val_max), rng)
    bits_v = bb.run_shots(c, psi_v, rng, [depth])[depth]
    ids, ids_v, ids_e = bb.record_ids(bits, bits_v, eff.bits)
    x_v = jr.state_coords(psi_v)
    out: dict = {
        "n": n,
        "gate": gate,
        "p": p,
        "seed": seed,
        "depth": depth,
        "bits": c.n_measured(depth),
        "exact": info,
        "trace": float(np.trace(j_true)),
        "eig": w_true[:100].tolist(),
        "rank": jr.support_rank(w_true),
        **record_entropies(eff, info["mode"]),
        "effective_rank": jr.effective_rank(w_true),
        "runs": [],
    }
    for s in range(args.s_min, args.s_max + 1):
        size = 2**s
        nv = min(max(size // 4, 16), psi_v.shape[0])
        tr = jr.train_stats(
            psi[:size], ids[:size], keep=np.concatenate([ids_v[:nv], ids_e])
        )
        w_learn, v_learn = jr.spectrum(tr.j_pair)
        rec = jr.recovery_metrics(
            w_true, v_true, tr.j_pair, j_true, learned=(w_learn, v_learn)
        )
        ro = jr.readout_errors(
            tr, v_learn, v_true, w_true, x_v[:nv], ids_v[:nv], eff.x, ids_e, w_eval
        )
        seen = tr.count >= 2
        run = {
            "S": size,
            "repeated_share": float(tr.count[seen].sum() / size),
            "recovery": rec,
            "readout": ro.__dict__,
        }
        out["runs"].append(run)
        print(
            f"{gate} N={n} p={p} seed={seed} S=2^{s}: trJ {out['trace']:.2f} "
            f"pair {rec['trace']:.2f} O10 {rec['overlap'].get(10, float('nan')):.2f} "
            f"R2/bound: onehot {1 - ro.onehot / ro.bound:.2f} "
            f"proj {1 - ro.projected / ro.bound:.2f} (K={ro.projected_k}) "
            f"oracle {1 - ro.oracle / ro.bound:.2f} (K={ro.oracle_k}) "
            f"off {ro.off_support_share:.2f} [{time.time() - t0:.0f}s]",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gate", choices=bb.GATES, default="haar")
    ap.add_argument("--p", type=float, nargs="+", default=[0.08, 0.16, 0.3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--s-min", type=int, default=8)
    ap.add_argument("--s-max", type=int, default=16)
    ap.add_argument("--val-max", type=int, default=14)
    ap.add_argument("--records", type=int, default=20000)
    ap.add_argument("--max-records", type=int, default=1 << 15)
    ap.add_argument("--out", type=Path, default=Path("experiments/j_recovery/runs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for p in args.p:
        for seed in args.seeds:
            f = args.out / f"{args.gate}_N{args.n}_p{p}_s{seed}.json"
            if f.exists():
                continue
            res = one_circuit(args.n, args.gate, p, seed, args)
            f.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
