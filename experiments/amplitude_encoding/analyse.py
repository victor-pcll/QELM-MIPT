#!/usr/bin/env python3
"""Figures and summary of the amplitude encoding, real against complex (#455).

Reads ``runs/*.json`` (``run.py``) and ``reference_454.json`` (uniform Bloch
+ ``V`` of PR #454) and writes in ``figures/``:

- ``overview.png``: for Haar (top) and Clifford (bottom), the normalised
  one-shot score ``Y = R^2 / R^2_pure`` of the complex and real amplitude
  encodings against ``p``, their ratio, and the share of the record weight
  ``W`` that sits on the odd-``Y`` strings (invisible to the real encoding);
- ``collapse_<model>_<field>.png`` (+ ``.json``): crossing, collapse and
  Houdayer-Hartmann quality map of ``Y`` (style of #381), with the
  uniform Bloch + ``V`` value of #454 as the reference point;
- ``summary.json``: every curve, crossing and collapse.

    uv run python experiments/amplitude_encoding/analyse.py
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
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from QELM.evaluation.amplitude_encoding import (  # noqa: E402
    clifford_weights,
    delta_from_weight,
    visible_count,
)
from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    Curve,
    crossing_errors,
    crossings,
    fit_collapse,
    hh_quality,
    quality_region,
)

HERE = Path(__file__).resolve().parent
P_C = {"haar": 0.1685, "clifford": 0.1606}  # Delta at T = 4N (#378, #385)
FIELDS = ("complex", "real")
WINDOW = (0.08, 0.30)  # collapse window of #454
FACTOR = 1.3
DARK = "#08306b"
NU = r"$\nu$"
STYLE = {"ms": 3.2, "lw": 0.9, "elinewidth": 0.8, "capsize": 0}
Runs = dict[str, dict[int, dict[float, np.ndarray]]]


def load(runs: Path) -> Runs:
    """``{model: {N: {p: (W, Q) per record}}}``."""
    out: Runs = {}
    for path in sorted(runs.glob("*.json")):
        d = json.loads(path.read_text())
        n = d["n"]
        per_p: dict[float, np.ndarray] = {}
        for row in d["per_p"]:
            s = np.array(row["samples"], dtype=float)
            if d["model"] == "clifford":
                w, q = clifford_weights(s[:, 0], s[:, 1])
                s = np.stack([w, q], axis=1)
            per_p[row["p"]] = s
        out.setdefault(d["model"], {})[n] = per_p
    return out


def per_record(n: int, s: np.ndarray, field: str) -> np.ndarray:
    """Per-record ``Y`` (its mean over records is the normalised score)."""
    w, q = s[:, 0], s[:, 1]
    dim = 2.0**n
    if field == "complex":
        return w / (dim - 1.0)
    return (dim + 1.0) * 0.5 * (w + q) / visible_count(n, "real")


def ratio(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio of means and its delta-method error (paired samples)."""
    a, b = num.mean(), den.mean()
    if b == 0:
        return float("nan"), float("nan")
    cov = np.cov(num, den, ddof=1) / len(num)
    r = a / b
    var = (cov[0, 0] - 2 * r * cov[0, 1] + r**2 * cov[1, 1]) / b**2
    return float(r), float(np.sqrt(max(var, 0.0)))


def curves_of(per_n: dict[int, dict[float, np.ndarray]], fn: Any) -> dict[int, Curve]:
    """``{N: (p, mean, error)}`` of a per-record function, or of a ratio."""
    out: dict[int, Curve] = {}
    for n, per_p in sorted(per_n.items()):
        p = np.array(sorted(per_p))
        ys, es = [], []
        for q in p:
            v = fn(n, per_p[q])
            if isinstance(v, tuple):
                ys.append(v[0])
                es.append(v[1])
            else:
                ys.append(float(np.mean(v)))
                # floor: all records equal (e.g. every Clifford record pure)
                err = float(np.std(v, ddof=1) / np.sqrt(len(v)))
                es.append(max(err, abs(ys[-1]) / len(v)))
        out[n] = (p, np.array(ys), np.array(es))
    return out


def neighbour_crossings(curves: dict[int, Curve]) -> list[dict[str, Any]]:
    sizes = sorted(curves)
    cr = crossings(curves)
    err = crossing_errors(curves, n_boot=300, rng=np.random.default_rng(0))
    return [
        {"pair": [a, b], "p": cr[(a, b)], "err": err[(a, b)] if cr[(a, b)] else None}
        for a, b in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def window(curves: dict[int, Curve]) -> dict[int, Curve]:
    lo, hi = WINDOW
    return {
        n: (
            p[(p >= lo) & (p <= hi)],
            y[(p >= lo) & (p <= hi)],
            e[(p >= lo) & (p <= hi)],
        )
        for n, (p, y, e) in curves.items()
    }


def collapse(curves: dict[int, Curve], p_c0: float) -> dict[str, Any]:
    """Optimum (Nelder-Mead), bootstrap errors and the ``1.3 Q_min`` region."""
    cw = window(curves)
    fit = fit_collapse(cw, p_c0, 1.4, n_boot=60, rng=np.random.default_rng(1))
    q_min = hh_quality(cw, fit.p_c, fit.nu)
    pcs = np.linspace(fit.p_c - 0.02, fit.p_c + 0.02, 81)
    nus = np.linspace(max(fit.nu - 1.0, 0.3), fit.nu + 1.0, 81)
    q = np.array([[hh_quality(cw, a, b) for b in nus] for a in pcs])
    reg = quality_region(pcs, nus, q, q_min, FACTOR)
    return {
        "p_c": fit.p_c,
        "nu": fit.nu,
        "p_c_err_boot": fit.p_c_err,
        "nu_err_boot": fit.nu_err,
        "Q_min": q_min,
        "p_c_err_1.3": reg.p_c_half,
        "nu_err_1.3": reg.nu_half,
        "region_touches_edge": reg.touches_edge,
        "window": list(WINDOW),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def blues(n: int) -> list[Any]:
    return [plt.get_cmap("Blues")(v) for v in np.linspace(0.38, 0.95, n)]


def _curves_panel(
    ax: Any, curves: dict[int, Curve], p_c: float, title: str, ls: str = "-"
) -> None:
    cols = blues(len(curves))
    for col, (n, (p, y, e)) in zip(cols, sorted(curves.items()), strict=True):
        ax.errorbar(p, y, yerr=e, fmt="o" + ls, color=col, label=f"N = {n}", **STYLE)
    ax.axvline(p_c, color="0.6", ls="--", lw=0.8)
    ax.set_xlabel("$p$")
    ax.set_title(title, fontsize=10)


def overview(data: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for row, model in enumerate(("haar", "clifford")):
        if model not in data:
            continue
        d = data[model]
        pc = P_C[model]
        a, b, c, e = axes[row]
        _curves_panel(a, d["curves"]["complex"], pc,
                      f"({'ae'[row]}) {model}: complex amplitude, "
                      r"$Y = E[W]/(2^N-1)$")  # fmt: skip
        _curves_panel(b, d["curves"]["real"], pc,
                      f"({'bf'[row]}) {model}: real amplitude, "
                      r"$Y \propto E[W_{sym}]$")  # fmt: skip
        for ax in (a, b):
            ax.set_yscale("log")
            ax.set_ylabel(r"$Y = R^2(K{=}1) / R^2_{pure}$")
        _curves_panel(c, d["curves"]["ratio"], pc,
                      f"({'cg'[row]}) " r"$Y_{real} / Y_{complex}$")  # fmt: skip
        c.axhline(1.0, color="k", lw=0.6)
        c.set_ylabel(r"$Y_{real} / Y_{complex}$")
        _curves_panel(e, d["curves"]["anti_share"], pc,
                      f"({'dh'[row]}) share of $W$ on odd-$Y$ strings")  # fmt: skip
        e.axhline(0.5, color="k", lw=0.6)
        e.set_ylabel(r"$E[W_{anti}] / E[W] = E[W - Q] / (2 E[W])$")
        a.legend(fontsize=7)
    fig.suptitle("Amplitude encoding without pre-scrambling: periodic brickwork, "
                 "Z measurements with probability p, T = 4N, no final readout",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def collapse_figure(
    curves: dict[int, Curve], fit: dict[str, Any], ref: dict[str, Any],
    title: str, ylabel: str, path: Path,
) -> None:  # fmt: skip
    """Crossing, collapse and quality map (style of #381)."""
    cw = window(curves)
    pc, dpc, nu, dnu = fit["p_c"], fit["p_c_err_1.3"], fit["nu"], fit["nu_err_1.3"]
    qmin = fit["Q_min"]
    sizes = sorted(cw)
    cols = blues(len(sizes))
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.12]}
    )
    ins = a.inset_axes([0.57, 0.08, 0.4, 0.4])
    lo, hi = pc - 0.02, pc + 0.02
    zoom = []
    for col, n in zip(cols, sizes, strict=True):
        p, y, e = curves[n]
        a.errorbar(p, y, yerr=e, fmt="o-", color=col, **STYLE)
        m = (p >= lo) & (p <= hi)
        ins.errorbar(p[m], y[m], yerr=e[m], fmt="o-", color=col, **STYLE)
        zoom.append(y[m])
    for ax in (a, ins):
        ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
        ax.axvline(pc, color="0.35", lw=0.8, ls="--")
    ys = np.concatenate(zoom)
    if ys.size:
        pad = 0.08 * np.ptp(ys) + 1e-12
        ins.set_ylim(ys.min() - pad, ys.max() + pad)
    ins.set_xlim(lo, hi)
    ins.set_title("zoom near $p_c$ (linear)", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.set_yscale("log")
    a.set_xlabel("$p$")
    a.set_ylabel(ylabel)
    a.set_title(r"(a) $Y$ vs $p$: the sizes cross at $p_c$", fontsize=10.5)

    for col, n in zip(cols, sizes, strict=True):
        p, y, e = cw[n]
        b.errorbar((p - pc) * n ** (1 / nu), y, yerr=e, fmt="o-", color=col, **STYLE)
    b.axvline(0, color="0.35", lw=0.8, ls="--")
    b.set_yscale("log")
    b.set_xlabel(rf"$x = (p - p_c)\,N^{{1/\nu}}$,  $p_c$ = {pc:.4f}, {NU} = {nu:.2f}")
    b.set_ylabel(ylabel)
    b.set_title(rf"(b) collapse at the optimum ($Q_{{min}}$ = {qmin:.2f})",
                fontsize=10.5)  # fmt: skip

    rc = ref["collapse"]
    hp = max(4 * dpc, 1.6 * abs(rc["p_c"] - pc) + rc["p_c_err"], 0.002)
    hn = max(4 * dnu, 1.6 * abs(rc["nu"] - nu) + rc["nu_err"], 0.08)
    pcs = np.linspace(pc - hp, pc + hp, 81)
    nus = np.linspace(max(nu - hn, 0.3), nu + hn, 81)
    q = np.array([[hh_quality(cw, x, v) for x in pcs] for v in nus])
    vmax = float(np.percentile(q[np.isfinite(q)], 98))
    im = c.pcolormesh(pcs, nus, q, cmap="Reds", shading="auto",
                      norm=LogNorm(vmin=qmin, vmax=max(vmax, 1.01 * qmin)),
                      rasterized=True)  # fmt: skip
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label("Houdayer-Hartmann quality $Q$ (log scale)")
    c.contour(pcs, nus, q, levels=[FACTOR * qmin], colors=["k"], linewidths=1.2)
    c.errorbar(pc, nu, xerr=dpc, yerr=dnu, fmt="o", ms=5, color=DARK, mec="white",
               mew=0.8, capsize=3, lw=1.3, zorder=4)  # fmt: skip
    c.errorbar(rc["p_c"], rc["nu"], xerr=rc["p_c_err"], yerr=rc["nu_err"], fmt="^",
               ms=5, color="k", mfc="white", capsize=3, lw=1.0, zorder=4)  # fmt: skip
    c.set_xlim(pcs[0], pcs[-1])
    c.set_ylim(nus[0], nus[-1])
    c.set_xlabel("$p_c$")
    c.set_ylabel(NU)
    c.set_title(r"(c) optimization map $Q(p_c, \nu)$", fontsize=10.5)
    c.ticklabel_format(axis="x", useOffset=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=9)

    handles: list[Any] = [Line2D([], [], color=col, marker="o", ms=3.2, lw=0.9)
                          for col in cols]  # fmt: skip
    labels = [f"N = {n}" for n in sizes]
    handles += [
        Patch(color="0.6", alpha=0.35),
        Line2D([], [], color=DARK, marker="o", ms=5, mec="white", ls="none"),
        Line2D([], [], color="k", lw=1.2),
        Line2D([], [], color="k", marker="^", mfc="white", ms=5, ls="none"),
    ]
    labels += [
        r"$p_c \pm \delta p_c$",
        rf"optimum, $Q_{{min}}$ = {qmin:.2f}"
        f"\n$p_c$ = {pc:.4f} ± {dpc:.4f}\n{NU} = {nu:.2f} ± {dnu:.2f}",
        f"$Q$ = {FACTOR} $Q_{{min}}$\n(defines the error bars)",
        f"uniform Bloch + V (#454)\n$p_c$ = {rc['p_c']:.4f} ± {rc['p_c_err']:.4f}"
        f"\n{NU} = {rc['nu']:.2f} ± {rc['nu_err']:.2f}",
    ]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False, fontsize=8.8, labelspacing=0.9)  # fmt: skip
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    parser.add_argument("--ref", type=Path, default=HERE / "reference_454.json")
    parser.add_argument("--min-n", type=int, default=0,
                        help="drop sizes below this N from the FSS")  # fmt: skip
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = load(args.runs)
    ref = json.loads(args.ref.read_text())
    summary: dict[str, Any] = {"p_c_reference": P_C, "window": list(WINDOW)}
    data: dict[str, Any] = {}
    for model, per_n in runs.items():
        per_n = {n: v for n, v in per_n.items() if n >= args.min_n}
        cur: dict[str, dict[int, Curve]] = {
            f: curves_of(per_n, lambda n, s, f=f: per_record(n, s, f)) for f in FIELDS
        }
        cur["ratio"] = curves_of(
            per_n,
            lambda n, s: ratio(per_record(n, s, "real"), per_record(n, s, "complex")),
        )
        cur["anti_share"] = curves_of(
            per_n, lambda n, s: ratio(0.5 * (s[:, 0] - s[:, 1]), s[:, 0])
        )
        cur["delta"] = curves_of(per_n, lambda n, s: delta_from_weight(s[:, 0], n))
        cur["q"] = curves_of(per_n, lambda n, s: s[:, 1])
        if model == "clifford":
            cur["y_even_share"] = curves_of(
                per_n, lambda n, s: (s[:, 1] == s[:, 0]).astype(float)
            )
        entry: dict[str, Any] = {
            "samples": {n: {p: len(s) for p, s in v.items()} for n, v in per_n.items()},
            "curves": {
                k: {
                    n: [c[0].tolist(), c[1].tolist(), c[2].tolist()]
                    for n, c in v.items()
                }
                for k, v in cur.items()
            },  # fmt: skip
        }
        for f in FIELDS:
            entry[f] = {
                "crossings": neighbour_crossings(cur[f]),
                "collapse": collapse(cur[f], P_C[model]),
            }
            entry[f]["collapse"]["file"] = f"collapse_{model}_{f}.png"
            name = "Haar" if model == "haar" else "Clifford"
            collapse_figure(
                cur[f], entry[f]["collapse"], ref[model],
                f"{name}: {f} amplitude encoding, one-shot score Y, no pre-scrambling "
                "(periodic brickwork, Z measurements, T = 4N)",
                rf"$Y_{{{f}}} = R^2(K{{=}}1)/R^2_{{pure}}$",
                args.out / f"collapse_{model}_{f}.png",
            )  # fmt: skip
            (args.out / f"collapse_{model}_{f}.json").write_text(
                json.dumps({**entry[f], "sizes": sorted(per_n),
                            "reference_454": ref[model]["collapse"]}, indent=2) + "\n"
            )  # fmt: skip
        data[model] = {"curves": cur}
        summary[model] = entry
    overview(data, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for model in runs:
        for f in FIELDS:
            c = summary[model][f]
            print(model, f, [(x["pair"], x["p"], x["err"]) for x in c["crossings"]])
            keys = ("p_c", "p_c_err_1.3", "nu", "nu_err_1.3", "Q_min")
            print("   collapse", {k: c["collapse"][k] for k in keys})


if __name__ == "__main__":
    main()
