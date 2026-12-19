"""Classical time per record of ``W(m)``, Haar and Clifford (issue #465).

Haar: :func:`QELM.evaluation.trace_cost.haar_records` (Kraus operator,
memory ``~16 4^N`` bytes per record). Clifford:
:func:`QELM.evaluation.trace_cost.clifford_trace` (one stim run on Bell
pairs). ``T = 4N``, ``p = 0.10``, one core.

    uv run python experiments/trace_cost/timing.py --out DIR/timing.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from QELM.evaluation import trace_cost as tc
from QELM.evaluation.born_spectrum import draw_circuit as draw_haar
from QELM.evaluation.clifford_ridge import draw_circuit as draw_clifford
from QELM.evaluation.clifford_ridge import with_mask

HAAR = {4: (256, 2), 6: (64, 2), 8: (8, 2), 10: (1, 3), 12: (1, 1)}  # batch, reps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--p", type=float, default=0.10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out: dict[str, dict[int, float]] = {"haar": {}, "cliff": {}}
    for n, (batch, reps) in HAAR.items():
        circuit = draw_haar(n, a.p, 4 * n, rng)
        psi = tc.haar_states(n, batch, rng)
        tc.haar_records(circuit, psi[:1], rng)
        start = time.perf_counter()
        for _ in range(reps):
            tc.haar_records(circuit, psi, rng, born="mixed")
        out["haar"][n] = (time.perf_counter() - start) / (reps * batch)
        print("haar", n, out["haar"][n], flush=True)
    for n in (4, 8, 16, 32, 64, 128, 256):
        times = []
        for _ in range(max(3, 256 // n)):
            c = with_mask(draw_clifford(n, 4 * n, rng), rng.random((4 * n, n)), a.p)
            start = time.perf_counter()
            tc.clifford_trace(c)
            times.append(time.perf_counter() - start)
        out["cliff"][n] = float(np.median(times))
        print("clifford", n, out["cliff"][n], flush=True)
    a.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
