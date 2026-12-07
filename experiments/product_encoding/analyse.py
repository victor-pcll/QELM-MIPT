#!/usr/bin/env python3
"""Figures and summary of the product-encoding learnability (#434).

Reads ``runs/haar_N<N>.json`` (``run.py``) and writes, in ``figures/``:

- ``product_encoding.png``: normalised one-shot ``R^2`` against ``p`` for the
  isotropic Haar inputs of #407/#418 (reference) and the four product
  encodings (sphere / XZ, ``iid`` / ``flat`` targets), the fixed-weight
  sectors, the crossing ``p`` of the weight sectors against ``k / N``, and the
  raw ``R^2`` with the test-set size it needs;
- ``span_sectors.png``: local against spread strings at fixed weight;
- ``summary.json``: every curve, crossing and error.

``Y = R^2 / R^2_pure`` with ``R^2_pure`` the value for Haar-random pure records
(:func:`~QELM.evaluation.product_encoding.haar_pure_reference`), the
normalisation of #418. Crossings between neighbouring sizes and their errors
come from :mod:`QELM.evaluation.finite_size_scaling` (errors: s.e. over
circuits, Gaussian bootstrap of the points).

    uv run python experiments/product_encoding/analyse.py --runs runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.finite_size_scaling import crossing_errors, crossings  # noqa: E402
from QELM.evaluation.product_encoding import (  # noqa: E402
    haar_pure_reference,
    r2_coefficients,
    ring_span,
)

HERE = Path(__file__).resolve().parent
P_C = 0.1685  # Delta of the same circuit (#378, #385)
P_C_ERR = 0.0022
TASKS = {
    "isotropic": "Haar inputs, flat target (#407/#418)",
    "sphere_iid": "sphere, iid target",
    "sphere_flat": "sphere, flat target",
    "xz_iid": "XZ circle, iid target",
    "xz_flat": "XZ circle, flat target",
}
COLORS = {4: "#9ecae1", 6: "#4292c6", 8: "#08519c", 10: "#08306b", 12: "#e6550d"}


def load(runs: Path) -> dict[int, dict[float, np.ndarray]]:
    """``{N: {p: samples (S, N + 2, N + 1)}}``."""
    out: dict[int, dict[float, np.ndarray]] = {}
    for path in sorted(runs.glob("haar_N*.json")):
        d = json.loads(path.read_text())
        out[d["n"]] = {row["p"]: np.array(row["samples"]) for row in d["per_p"]}
    return dict(sorted(out.items()))


def span_counts(n: int) -> np.ndarray:
    """Number of supports of each (weight, span) on the ring of ``n`` sites."""
    c = np.zeros((n + 1, n + 1))
    for m in range(2**n):
        c[bin(m).count("1"), ring_span(m, n)] += 1
    return c


def task_values(n: int, s: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Per circuit ``(R^2(K = 1), Y)`` of one task, from samples ``s``."""
    w_all = s[:, : n + 1].sum(axis=2)  # W_k, all strings
    if task == "isotropic":
        r2 = w_all[:, 1:].sum(axis=1) / ((2.0**n + 1) * (4.0**n - 1))
        return r2, w_all[:, 1:].sum(axis=1) / (2.0**n - 1)
    encoding, prior = task.split("_")
    wk = w_all if encoding == "sphere" else s[:, n + 1]
    a = r2_coefficients(n, encoding, prior)
    r2 = wk @ a
    return r2, r2 / float(a @ haar_pure_reference(n, encoding))


def curve(values: dict[float, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = np.array(sorted(values))
    y = np.array([values[q].mean() for q in p])
    e = np.array([values[q].std(ddof=1) / np.sqrt(len(values[q])) for q in p])
    return p, y, e


def neighbour_crossings(
    curves: dict[int, Any], rng: np.random.Generator
) -> list[dict[str, Any]]:
    sizes = sorted(curves)
    cr = crossings(curves)
    err = crossing_errors(curves, n_boot=300, rng=rng)
    return [
        {
            "pair": [a, b],
            "p": cr[(a, b)],
            "err": err[(a, b)] if cr[(a, b)] is not None else None,
        }
        for a, b in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def sector_curves(
    data: dict[int, dict[float, np.ndarray]],
) -> dict[int, dict[int, Any]]:
    """``{N: {k: curve of Y_k = W_k / W_k(Haar pure)}}``."""
    out: dict[int, dict[int, Any]] = {}
    for n, per_p in data.items():
        ref = haar_pure_reference(n, "sphere")
        out[n] = {
            k: curve({p: s[:, k].sum(axis=1) / ref[k] for p, s in per_p.items()})
            for k in range(1, n + 1)
        }
    return out


def fraction_crossings(
    sectors: dict[int, dict[int, Any]], kappas: np.ndarray, rng: np.random.Generator
) -> dict[str, list[dict[str, Any]]]:
    """Crossing of neighbouring sizes of ``Y`` at fixed ``k / N``.

    ``log Y_k`` is interpolated linearly in ``k / N`` (errors interpolated the
    same way, relative), so non-integer ``k`` are allowed.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for kappa in kappas:
        curves = {}
        for n, by_k in sectors.items():
            ks = np.array(sorted(by_k))
            if kappa < ks[0] / n:
                continue
            p = by_k[ks[0]][0]
            logy = np.array([np.log(np.maximum(by_k[k][1], 1e-300)) for k in ks])
            rel = np.array([by_k[k][2] / np.maximum(by_k[k][1], 1e-300) for k in ks])
            ly = np.array([np.interp(kappa, ks / n, logy[:, j]) for j in range(len(p))])
            re = np.array([np.interp(kappa, ks / n, rel[:, j]) for j in range(len(p))])
            curves[n] = (p, np.exp(ly), np.exp(ly) * re)
        out[f"{kappa:.3f}"] = neighbour_crossings(curves, rng)
    return out


def span_curves(
    data: dict[int, dict[float, np.ndarray]], k: int
) -> dict[int, dict[str, Any]]:
    """Weight-``k`` strings split into local (span ``k``) and spread (span > N/2)."""
    out: dict[int, dict[str, Any]] = {}
    for n, per_p in data.items():
        if k > n:
            continue
        counts = span_counts(n)[k] * 3.0**k
        base = (2.0**n - 1) / (4.0**n - 1)
        local = [k]
        spread = [s for s in range(n + 1) if s > n // 2 and counts[s] > 0]
        out[n] = {}
        for name, sel in (("local", local), ("spread", spread)):
            if not sel or counts[sel].sum() == 0:
                continue
            ref = base * counts[sel].sum()
            out[n][name] = curve(
                {p: s[:, k, sel].sum(axis=1) / ref for p, s in per_p.items()}
            )
    return out


def as_list(c: Any) -> dict[str, list[float]]:
    return {
        "p": list(map(float, c[0])),
        "y": list(map(float, c[1])),
        "err": list(map(float, c[2])),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.runs)
    rng = np.random.default_rng(0)
    summary: dict[str, Any] = {
        "sizes": list(data),
        "circuits": {
            n: {str(p): len(s) for p, s in d.items()} for n, d in data.items()
        },
        "p_c_delta": [P_C, P_C_ERR],
        "tasks": {},
    }

    # ------------------------------------------------------------------ tasks
    task_curves: dict[str, dict[int, Any]] = {}
    raw_at_pc: dict[str, dict[int, list[float]]] = {}
    for task in TASKS:
        task_curves[task], raw_at_pc[task] = {}, {}
        for n, per_p in data.items():
            vals = {p: task_values(n, s, task) for p, s in per_p.items()}
            task_curves[task][n] = curve({p: v[1] for p, v in vals.items()})
            near = 0.17
            if near not in vals:
                continue
            r2 = vals[near][0]
            raw_at_pc[task][n] = [
                float(r2.mean()),
                float(r2.std(ddof=1) / np.sqrt(len(r2))),
            ]
        summary["tasks"][task] = {
            "label": TASKS[task],
            "curves": {n: as_list(c) for n, c in task_curves[task].items()},
            "crossings": neighbour_crossings(task_curves[task], rng),
            "raw_r2_K1_at_p0.17": raw_at_pc[task],
        }

    # ---------------------------------------------------------------- sectors
    sectors = sector_curves(data)
    kappas = np.round(np.arange(0.1, 1.0001, 0.05), 3)
    frac = fraction_crossings(sectors, kappas, rng)
    fixed_k = {}
    for k in (1, 2, 3, 4):
        curves_k = {n: by_k[k] for n, by_k in sectors.items() if k in by_k}
        fixed_k[k] = curves_k
        summary.setdefault("fixed_weight", {})[k] = {
            "curves": {n: as_list(c) for n, c in curves_k.items()},
            "crossings": neighbour_crossings(curves_k, rng),
        }
    summary["fraction_crossings"] = frac
    spans = {k: span_curves(data, k) for k in (2, 3)}
    summary["span_sectors"] = {
        k: {n: {name: as_list(c) for name, c in d.items()} for n, d in by_n.items()}
        for k, by_n in spans.items()
    }
    for k, by_n in spans.items():
        for name in ("local", "spread"):
            cs = {n: d[name] for n, d in by_n.items() if name in d}
            summary["span_sectors"][k][f"crossings_{name}"] = neighbour_crossings(
                cs, rng
            )

    # ----------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), constrained_layout=True)
    panels = [
        ("isotropic", axes[0, 0]),
        ("sphere_iid", axes[0, 1]),
        ("xz_flat", axes[0, 2]),
    ]
    for letter, (task, ax) in zip("abc", panels, strict=True):
        for n, (p, y, e) in task_curves[task].items():
            ax.errorbar(
                p,
                y,
                e,
                color=COLORS[n],
                marker="o",
                ms=3,
                lw=1.2,
                capsize=2,
                label=f"N = {n}",
            )
        ax.axvspan(P_C - P_C_ERR, P_C + P_C_ERR, color="0.8", zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel("p")
        ax.set_ylabel(r"$Y = R^2_{K=1} / R^2_{\rm pure}$")
        ax.set_title(f"({letter}) {TASKS[task]}", fontsize=10)
        if task != "isotropic":
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=8)

    ax = axes[1, 0]
    styles = {2: "-", 3: "--"}
    for k, ls in styles.items():
        for n, (p, y, e) in fixed_k[k].items():
            ax.errorbar(
                p,
                y,
                e,
                color=COLORS[n],
                ls=ls,
                marker="o",
                ms=2.5,
                lw=1.1,
                capsize=1.5,
                label=f"N = {n}" if k == 2 else None,
            )
    ax.axvspan(P_C - P_C_ERR, P_C + P_C_ERR, color="0.8", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p")
    ax.set_ylabel(r"$Y_k = W_k / W_k^{\rm pure}$")
    ax.set_title("(d) fixed weight: k = 2 (solid), k = 3 (dashed)", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    markers = {0: "o", 1: "s", 2: "^", 3: "D"}
    pairs = sorted({tuple(c["pair"]) for v in frac.values() for c in v})
    for i, pair in enumerate(pairs):
        xs, ys, es = [], [], []
        for kappa, lst in frac.items():
            for c in lst:
                if tuple(c["pair"]) == pair and c["p"] is not None:
                    xs.append(float(kappa))
                    ys.append(c["p"])
                    es.append(c["err"] if c["err"] == c["err"] else 0.0)
        ax.errorbar(
            xs,
            ys,
            es,
            marker=markers[i % 4],
            ms=4,
            lw=1,
            capsize=2,
            color=COLORS[pair[1]],
            label=f"{pair[0]} / {pair[1]}",
        )
    ax.axhspan(P_C - P_C_ERR, P_C + P_C_ERR, color="0.8", zorder=0)
    ax.set_xlabel("k / N")
    ax.set_ylabel("crossing p of $Y_k$")
    ax.set_title(
        "(e) crossing p of each weight sector (10/12: 32 circuits, coarse p grid)",
        fontsize=10,
    )
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    for task, mk in zip(TASKS, "osD^v", strict=True):
        ns = sorted(raw_at_pc[task])
        r2 = np.array([raw_at_pc[task][n][0] for n in ns])
        ax.plot(ns, r2, marker=mk, label=TASKS[task])
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel(r"raw $R^2$ at K = 1, p = 0.17")
    ax.set_title("(f) raw signal: test inputs needed ~ $9 / (R^2)^2$", fontsize=10)
    ax.legend(fontsize=7)
    fig.savefig(args.out / "product_encoding.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, k in zip(axes, (2, 3), strict=True):
        for n, d in spans[k].items():
            for name, ls in (("local", "-"), ("spread", "--")):
                if name in d:
                    p, y, e = d[name]
                    ax.errorbar(
                        p,
                        y,
                        e,
                        color=COLORS[n],
                        ls=ls,
                        marker="o",
                        ms=2.5,
                        lw=1.1,
                        capsize=1.5,
                        label=f"N = {n}" if name == "local" else None,
                    )
        ax.axvspan(P_C - P_C_ERR, P_C + P_C_ERR, color="0.8", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("p")
        ax.set_ylabel(r"$Y_{k,\,{\rm span}}$")
        ax.set_title(
            f"weight {k}: contiguous (solid) vs span > N/2 (dashed)", fontsize=10
        )
        ax.legend(fontsize=8)
    fig.savefig(args.out / "span_sectors.png", dpi=150)
    plt.close(fig)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for task in TASKS:
        cr = summary["tasks"][task]["crossings"]
        txt = ", ".join(
            f"{c['pair'][0]}/{c['pair'][1]}: "
            + (f"{c['p']:.3f}±{c['err']:.3f}" if c["p"] is not None else "none")
            for c in cr
        )
        print(f"{task:12s} {txt}")
    for k in (1, 2, 3, 4):
        cr = summary["fixed_weight"][k]["crossings"]
        print(f"k={k}", [(c["pair"], c["p"]) for c in cr])
    for kappa, lst in frac.items():
        print(
            "k/N",
            kappa,
            [(c["pair"], None if c["p"] is None else round(c["p"], 3)) for c in lst],
        )


if __name__ == "__main__":
    main()
