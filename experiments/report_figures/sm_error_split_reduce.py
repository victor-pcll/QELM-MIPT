"""Error split of the SM (fig_sm_error_split): N = 4, T = 4N, the first 1000 circuits
at p = 0.08, 0.17, 0.30 (#461), spectra of J from born_budget/run.py:

    uv run python experiments/born_budget/run.py --n 4 --circuits 1000 \
        --p 0.08 0.17 0.30 --out /mnt/project-files/homog-runs/born_N4_1000

Run with OMP_NUM_THREADS=1 (the workers otherwise oversubscribe BLAS threads)."""

import json

import numpy as np

d = json.load(open("/mnt/project-files/homog-runs/born_N4_1000/haar_N4.json"))
N = 4
M = 4**N - 1
s2 = 1 / (2**N + 1)
Ks = [1, 17, 100, 1000, 10000, np.inf]
out = {}
for pk, circs in d["runs"].items():
    p = float(pk)
    rows = []
    for c in circs[:1000]:
        s = np.array(c["mu"])
        tr = s.sum()
        s = s[s > max(1e-9 * tr, 1e-12)]
        r = len(s)
        row = []
        for K in Ks:
            R2 = (
                r / M
                if np.isinf(K)
                else np.sum(K * s2 * s / (1 + (K - 1) * s2 * s)) / M
            )
            row.append((R2, r / M - R2, 1 - r / M))
        rows.append((row, r, tr, np.mean(c["weight"])))
    A = np.array([x[0] for x in rows])  # circ x K x 3
    out[p] = dict(
        mean=A.mean(0).tolist(),
        sem=(A.std(0, ddof=1) / np.sqrt(len(A))).tolist(),
        rank=float(np.mean([x[1] for x in rows])),
        trJ=float(np.mean([x[2] for x in rows])),
        W=float(np.mean([x[3] for x in rows])),
        smax=float(np.mean([max(c["mu"]) for c in circs])),
        n=len(circs),
    )
    print(
        p,
        len(circs),
        "rank {:.1f} trJ {:.2f} W {:.2f}".format(
            out[p]["rank"], out[p]["trJ"], out[p]["W"]
        ),
        " ".join(
            "K={:g}:R2={:.4f},est={:.3f}".format(K, *A.mean(0)[i][:2])
            for i, K in enumerate(Ks)
        ),
    )
json.dump(
    dict(Ks=[str(k) for k in Ks], N=N, data=out),
    open("/mnt/project-files/rapport-epfl/sm_bayes/figures/split_N4.json", "w"),
    indent=1,
)
