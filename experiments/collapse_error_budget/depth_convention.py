#!/usr/bin/env python3
"""Haar (p_c, nu) at T = 2N and T = 4N for every observable (#403).

The depth ``T`` (half-layers of the periodic brickwork, ``Z`` measurements
with probability ``p``) moves the Haar ``p_c`` by more than the error bars
(``Delta``: 0.180 at ``T = 2N``, 0.163 at ``T = 4N``, #377). This script
puts every Haar observable with the full final readout on both depths, with
the same fit and the same error rule:

- ``Delta = N - log2(1 + W(m))`` (purification, #348), ``N = 4-12`` at
  ``T = 2N``, ``N = 4-10`` at ``T = 4N``, plus ``T = 2N`` cut to ``N = 4-10``
  so that the depth and the sizes can be told apart;
- ``I3`` of the four quarters of the references, von Neumann (``n = 1``) and
  Renyi-2, ``N = 8, 12, 16, 20`` (#358);
- ``S(N/2) - S(p_c, N)`` of the references, ``n = 1``, ``0.10 <= p <= 0.30``
  (#358).

The runs without final readout (#378, ``T = 4N`` only) are read from
``figures/no_readout/fits_T4N.json`` and listed, not refitted.

Optimum: exact Houdayer-Hartmann quality ``Q`` (grid, then Nelder-Mead).
Error bars: projected half-widths of the region ``Q <= 1.3 Q_min`` (Zabalo
et al., PRB 101, 060301(R), 2020). The region is also checked for touching
the grid border and for breaking into several islands: either means that the
pair is not constrained.

Run from the repository root:

    uv run python experiments/collapse_error_budget/depth_convention.py \\
        --runs-2n outputs/bipartite_entropy_T2N --runs-4n outputs/bipartite_entropy_T4N
    # redraw only:
    uv run python experiments/collapse_error_budget/depth_convention.py --plot-only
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
from error_budget import GRID, HAAR_RUNS, fit, load_curves  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    hh_quality,
    quality_region,
)

HERE = Path(__file__).resolve().parent
FACTOR = 1.3
ZABALO = {  # Zabalo et al. 2020, same circuit, T = 4N, N = 8-24
    "I3, n = 1": (0.168, 0.005, 1.2, 0.2),
    "I3, Rényi-2": (0.162, 0.003, 1.3, 0.1),
}
MINE = "#1f77b4"
LITC = "#ff7f0e"


def sample_curves(
    folder: Path,
    ratio: int,
    key: str,
    window: tuple[float, float],
    multiple: int = 1,
) -> tuple[dict[int, Curve], dict[int, int]]:
    """Mean and SEM per ``(N, p)`` of the per-sample values of #358 runs.

    Only the files with ``T = ratio * N`` are read; seeds of one ``N`` are
    pooled. Also returns the number of samples per ``p`` for each ``N``.
    """
    acc: dict[int, dict[float, list[float]]] = {}
    for path in sorted(folder.glob("haar_N*_T*_s*.json")):
        r = json.loads(path.read_text())
        n, t = int(r["n"]), int(r["t"])
        if t != ratio * n or n % multiple:
            continue
        for row in r["per_p"]:
            acc.setdefault(n, {}).setdefault(float(row["p"]), []).extend(row[key])
    out: dict[int, Curve] = {}
    count: dict[int, int] = {}
    for n, per in sorted(acc.items()):
        ps = np.array(
            sorted(q for q in per if window[0] - 1e-9 <= q <= window[1] + 1e-9)
        )
        v = [np.asarray(per[q], float) for q in ps]
        y = np.array([x.mean() for x in v])
        e = np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in v])
        keep = e > 0
        out[n] = (ps[keep], y[keep], e[keep])
        count[n] = min(len(x) for x in v)
    return out, count


def region(
    curves: dict[int, Curve],
    subtract: bool,
    best: tuple[float, float, float],
    half: tuple[float, float] = (0.02, 0.6),
    n: int = 51,
) -> tuple[Any, dict[str, Any]]:
    """Region ``Q <= 1.3 Q_min`` on a grid widened or narrowed to its extent."""
    for _ in range(4):
        pcs = np.linspace(best[0] - half[0], best[0] + half[0], n)
        nus = np.linspace(max(best[1] - half[1], 0.2), best[1] + half[1], n)
        q = np.array([[hh_quality(curves, a, b, subtract) for b in nus] for a in pcs])
        reg = quality_region(pcs, nus, q, best[2], FACTOR)
        if reg.touches_edge:
            half = (half[0] * 2, half[1] * 2)
        elif reg.p_c_half < half[0] / 6 or reg.nu_half < half[1] / 6:
            half = (
                max(3 * reg.p_c_half, 4 * half[0] / n),
                max(3 * reg.nu_half, 4 * half[1] / n),
            )
        else:
            break
    return reg, {"p_c": pcs.tolist(), "nu": nus.tolist(), "Q": q.tolist()}


def cases(runs_2n: Path, runs_4n: Path) -> list[dict[str, Any]]:
    """Every ``(observable, depth)`` pair: curves, subtraction, samples."""
    out: list[dict[str, Any]] = []
    for ratio, n_max in ((2, 12), (2, 10), (4, 10)):
        curves = load_curves(HAAR_RUNS, ratio, n_max=n_max)
        out.append(
            {
                "observable": "Delta",
                "ratio": ratio,
                "curves": curves,
                "subtract": False,
                "window": [0.0, 1.0],
                "samples": None,
            }
        )
    for ratio, folder in ((2, runs_2n), (4, runs_4n)):
        for name, key in (("I3, n = 1", "i3"), ("I3, Rényi-2", "i3_2")):
            curves, cnt = sample_curves(folder, ratio, key, (0.0, 1.0), multiple=4)
            out.append(
                {
                    "observable": name,
                    "ratio": ratio,
                    "curves": curves,
                    "subtract": False,
                    "window": [0.0, 1.0],
                    "samples": cnt,
                }
            )
        curves, cnt = sample_curves(folder, ratio, "half_s1", (0.10, 0.30))
        out.append(
            {
                "observable": "S(N/2), n = 1",
                "ratio": ratio,
                "curves": curves,
                "subtract": True,
                "window": [0.10, 0.30],
                "samples": cnt,
            }
        )
    return out


def analyse(runs_2n: Path, runs_4n: Path) -> list[dict[str, Any]]:
    rows = []
    for c in cases(runs_2n, runs_4n):
        curves = c.pop("curves")
        if len(curves) < 2:
            print(f"{c['observable']} T={c['ratio']}N: fewer than two sizes, skipped")
            continue
        best = fit(curves, None, GRID, subtract=c["subtract"])
        reg, grid = region(curves, c["subtract"], best)
        row = {
            **c,
            "sizes": list(curves),
            "p_c": best[0],
            "nu": best[1],
            "Q_min": best[2],
            "p_c_err": reg.p_c_half,
            "nu_err": reg.nu_half,
            "touches_edge": reg.touches_edge,
            "islands": reg.islands,
            "region": grid,
        }
        rows.append(row)
        print(
            f"{c['observable']:14s} T={c['ratio']}N N={list(curves)}  "
            f"p_c = {best[0]:.4f} ± {reg.p_c_half:.4f}  nu = {best[1]:.2f} ± "
            f"{reg.nu_half:.2f}  Q_min = {best[2]:.2f}  edge={reg.touches_edge} "
            f"islands={reg.islands}",
            flush=True,
        )
    return rows


def constrained(row: dict[str, Any]) -> bool:
    return not row["touches_edge"] and row["islands"] == 1


def no_readout_rows() -> list[dict[str, Any]]:
    fits = json.loads((HERE / "figures" / "no_readout" / "fits_T4N.json").read_text())
    names = {
        "delta": "Delta",
        "i3": "I3, Rényi-2",
        "s_half": "S_2(N/2)",
        "s_one": "S_2(1)",
    }
    out = []
    for key, f in fits.items():
        model, obs = key.split("/")
        if model != "haar":
            continue
        out.append(
            {
                "observable": f"{names[obs]} (no readout)",
                "ratio": 4,
                "sizes": f["sizes"],
                "p_c": f["p_c"],
                "nu": f["nu"],
                "Q_min": f["Q_min"],
                "p_c_err": f["region_1.3Q"][0],
                "nu_err": f["region_1.3Q"][1],
                "touches_edge": f["region_touches_edge"],
            }
        )
    return out


def markdown(rows: list[dict[str, Any]], extra: list[dict[str, Any]]) -> str:
    lines = [
        "| Observable | T | N | p_c | nu | Q_min | Region Q <= 1.3 Q_min |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows + extra:
        n = f"{r['sizes'][0]}-{r['sizes'][-1]}"
        if r.get("touches_edge") or r.get("islands", 1) > 1:
            note = "islands" if r.get("islands", 1) > 1 else "touches the grid edge"
            pc, nu = f"{r['p_c']:.3f} (not constrained)", f"{r['nu']:.2f}"
        else:
            note = "closed"
            pc, nu = (
                f"{r['p_c']:.4f} ± {r['p_c_err']:.4f}",
                f"{r['nu']:.2f} ± {r['nu_err']:.2f}",
            )
        lines.append(
            f"| {r['observable']} | {r['ratio']}N | {n} | {pc} | {nu} | "
            f"{r['Q_min']:.1f} | {note} |"
        )
    return "\n".join(lines) + "\n"


def plot(rows: list[dict[str, Any]], out: Path) -> None:
    """(a) p_c per observable and depth; (b) the (p_c, nu) plane with contours."""
    order = ["Delta", "I3, n = 1", "I3, Rényi-2", "S(N/2), n = 1"]
    marker = {"Delta": "o", "I3, n = 1": "s", "I3, Rényi-2": "D", "S(N/2), n = 1": "^"}
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    ypos: dict[str, float] = {}
    labels = []
    for k, obs in enumerate(order):
        sel = [r for r in rows if r["observable"] == obs]
        for r in sel:
            tag = f"T = {r['ratio']}N"
            if obs == "Delta":
                tag += f", N ≤ {r['sizes'][-1]}"
            y = len(ypos)
            ypos[f"{obs}|{tag}"] = y
            labels.append(f"{obs}\n{tag}")
            face = MINE if r["ratio"] == 2 else "white"
            ok = constrained(r)
            ax.errorbar(
                r["p_c"],
                y,
                xerr=r["p_c_err"] if ok else None,
                fmt=marker[obs],
                ms=8,
                color=MINE,
                mfc=face if ok else "none",
                mec=MINE if ok else "0.6",
                capsize=3,
                lw=1.4,
            )
            if not ok:
                ax.annotate(
                    "not constrained",
                    (r["p_c"], y),
                    xytext=(8, -3),
                    textcoords="offset points",
                    fontsize=8,
                    color="0.4",
                )
        for name, (pc, dpc, _, _) in ZABALO.items():
            if name == obs:
                y = max(v for key, v in ypos.items() if key.startswith(obs))
                ax.errorbar(
                    pc, y + 0.35, xerr=dpc, fmt="v", ms=7, color=LITC, capsize=3, lw=1.2
                )
    ax.set_yticks(list(ypos.values()), labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("p_c")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(
        "(a) p_c per observable: filled T = 2N, open T = 4N,\n"
        "orange: Zabalo et al. 2020 (T = 4N, N = 8-24)",
        fontsize=10,
    )

    handles, texts = [Line2D([], [], ls="none")], ["This work (blue)"]
    for r in rows:
        if not constrained(r) or (
            r["observable"] == "Delta" and r["sizes"][-1] == 10 and r["ratio"] == 2
        ):
            continue
        reg = r["region"]
        face = MINE if r["ratio"] == 2 else "white"
        ls = "-" if r["ratio"] == 2 else "--"
        bx.contour(
            reg["p_c"],
            reg["nu"],
            np.array(reg["Q"]).T,
            levels=[FACTOR * r["Q_min"]],
            colors=[MINE],
            linewidths=1,
            linestyles=[ls],
            alpha=0.5,
        )
        m = marker[r["observable"]]
        bx.errorbar(
            r["p_c"],
            r["nu"],
            xerr=r["p_c_err"],
            yerr=r["nu_err"],
            fmt=m,
            ms=8,
            color=MINE,
            mfc=face,
            mec=MINE,
            capsize=3,
            lw=1.3,
        )
        handles.append(Line2D([], [], ls="none", marker=m, ms=8, color=MINE, mfc=face))
        texts.append(
            f"{r['observable']}, T = {r['ratio']}N, N = {r['sizes'][0]}-"
            f"{r['sizes'][-1]}: p_c = {r['p_c']:.3f} ± {r['p_c_err']:.3f}, "
            f"ν = {r['nu']:.2f} ± {r['nu_err']:.2f}, Q_min = {r['Q_min']:.1f}"
        )
    handles.append(Line2D([], [], ls="none"))
    texts.append("Literature, same circuit (orange)")
    for name, (pc, dpc, nu, dnu) in ZABALO.items():
        bx.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="v", ms=7, color=LITC, capsize=3)
        handles.append(Line2D([], [], ls="none", marker="v", ms=8, color=LITC))
        texts.append(
            f"Zabalo et al. 2020, {name}, T = 4N: p_c = {pc} ± {dpc}, ν = {nu} ± {dnu}"
        )
    bx.set_xlabel("p_c")
    bx.set_ylabel("ν")
    bx.grid(alpha=0.3)
    bx.set_title(
        "(b) (p_c, ν) of the constrained collapses;\n"
        "bars and contours: region Q ≤ 1.3 Q_min (Houdayer-Hartmann)",
        fontsize=10,
    )
    leg = bx.legend(
        handles,
        texts,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        labelspacing=0.9,
    )
    for text in leg.get_texts():
        if text.get_text().startswith(("This work", "Literature")):
            text.set_fontweight("bold")
    fig.suptitle(
        "Haar periodic brickwork, Z measurements, full final readout: "
        "depth T = 2N against T = 4N",
        fontsize=11,
    )
    fig.savefig(out / "depth_convention_haar.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--runs-2n", type=Path, default=Path("outputs/bipartite_entropy_T2N")
    )
    ap.add_argument(
        "--runs-4n", type=Path, default=Path("outputs/bipartite_entropy_T4N")
    )
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    full = a.out / "depth_convention_full.json"
    if a.plot_only:
        plot(json.loads(full.read_text()), a.out)
        return
    rows = analyse(a.runs_2n, a.runs_4n)
    full.write_text(json.dumps(rows) + "\n")
    slim = [{k: v for k, v in r.items() if k != "region"} for r in rows]
    extra = no_readout_rows()
    (a.out / "depth_convention.json").write_text(
        json.dumps(
            {"full_readout": slim, "no_readout_T4N": extra, "zabalo_2020_T4N": ZABALO},
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    (a.out / "depth_convention.md").write_text(markdown(slim, extra))
    print(markdown(slim, extra))
    plot(rows, a.out)


if __name__ == "__main__":
    main()
