"""Circuits per point in the runs behind the report figures (#461).

Prints, for every model and size, the number of circuits stored at each value
of p, and checks that the homogeneous set (``N_CIRCUITS`` circuits on the fixed
grid) can be read for every observable of the figures. Exits with status 1 if
any point is missing or short.

Run: ``uv run python experiments/report_figures/audit.py``
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RUNS  # noqa: E402

from QELM.evaluation.homogeneous import (  # noqa: E402
    CLIFFORD_GRID,
    CLIFFORD_SIZES,
    HAAR_GRID,
    HAAR_SIZES,
    N_CIRCUITS,
    HomogeneityError,
    clifford_samples,
    count_table,
    haar_samples,
)


def stored(path: Path, grid: tuple[float, ...]) -> str:
    counts = count_table(path)
    on = sorted({c for p, c in counts.items() if any(abs(p - g) < 1e-9 for g in grid)})
    extra = [p for p in counts if not any(abs(p - g) < 1e-9 for g in grid)]
    return f"{len(counts)} p, circuits on the grid {on}, p off the grid {extra}"


def main() -> int:
    ok = True
    print(f"homogeneous set: {N_CIRCUITS} circuits per point")
    print(f"Haar grid ({len(HAAR_GRID)} p): {HAAR_GRID}")
    for n in HAAR_SIZES:
        full = stored(RUNS / "runs" / f"haar_N{n}.json", HAAR_GRID)
        homog = stored(RUNS / "i2" / f"haar_N{n}_i2.json", HAAR_GRID)
        print(f"  Haar N={n:3d} runs/: {full}")
        print(f"  Haar N={n:3d} i2/  : {homog}")
    print(f"Clifford grid ({len(CLIFFORD_GRID)} p): {CLIFFORD_GRID}")
    for n in CLIFFORD_SIZES:
        path = RUNS / "runs" / f"clifford_N{n}.json"
        print(f"  Clifford N={n:3d} runs/: {stored(path, CLIFFORD_GRID)}")
    checks = [
        ("haar", k, r, HAAR_SIZES)
        for k in ("delta", "w", "s_half", "w_a", "w_c", "w_ac")
        for r in (2, 4)
    ]
    checks += [("haar", "i3", r, (4, 8, 12)) for r in (2, 4)]
    checks += [
        ("clifford", k, r, CLIFFORD_SIZES)
        for k in ("delta", "s_half", "i3")
        for r in (2, 4)
    ]
    for model, key, ratio, sizes in checks:
        try:
            if model == "haar":
                s = haar_samples(RUNS / "i2", key, ratio=ratio, sizes=sizes)
            else:
                s = clifford_samples(RUNS / "runs", key, ratio=ratio, sizes=sizes)
            shapes = {v.values.shape for v in s.values()}
            print(f"OK   {model:8s} {key:6s} T={ratio}N sizes={list(s)} shape={shapes}")
        except HomogeneityError as err:
            ok = False
            print(f"FAIL {model:8s} {key:6s} T={ratio}N: {err}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
