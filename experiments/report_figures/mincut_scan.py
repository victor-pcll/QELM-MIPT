"""Min cut of Haar circuits without final readout, T = 4N, on 1000 measurement
masks per point (#461): the data of the min-cut figures of the SM.

For each N = 4-12 and each p of the previous scan, draws 1000 masks
(``rng([461, N, round(10^4 p)])``), computes the periodic min cut ``C``
(:func:`QELM.evaluation.mincut_graph.periodic_mincut`), the record bound ``|m|``,
the input bound ``2N - N_1`` and whether ``C`` lies strictly below both.

Run: ``uv run python experiments/report_figures/mincut_scan.py OLD.json NEW.json``
(``OLD.json`` gives the grid of p).
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from QELM.evaluation.mincut_graph import periodic_mincut

MASKS = 1000
SIZES = (4, 6, 8, 10, 12)


def point(args: tuple[int, float]) -> dict[str, float]:
    n, p = args
    rng = np.random.default_rng([461, n, round(p * 10_000)])
    c, rec, inp = [], [], []
    for _ in range(MASKS):
        mask = rng.random((4 * n, n)) < p
        c.append(periodic_mincut(mask))
        rec.append(int(mask.sum()))
        inp.append(2 * n - int(mask[0].sum()))
    c, rec, inp = (np.array(x, dtype=float) for x in (c, rec, inp))
    return {
        "p": p,
        "C": float(c.mean()),
        "C_sem": float(c.std(ddof=1) / np.sqrt(MASKS)),
        "m": float(np.minimum(rec, inp).mean()),
        "record": float(rec.mean()),
        "input": float(inp.mean()),
        "below_both": float(np.mean(c < np.minimum(rec, inp))),
    }


def main() -> None:
    old = json.loads(open(sys.argv[1]).read())
    ps = [r["p"] for r in old["data"]["4"]]
    jobs = [(n, p) for n in SIZES for p in ps]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(point, jobs, chunksize=4))
    data = {str(n): [r for (m, _), r in zip(jobs, rows) if m == n] for n in SIZES}
    out = {"model": "haar", "final_readout": False, "T": "4N"}
    out.update(masks_per_point=MASKS, data=data)
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
