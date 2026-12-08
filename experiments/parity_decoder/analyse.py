"""Figures and crossings of the circuit-aware parity decoder (issue #430).

Reads ``<data>/<variant>_N<N>.jsonl`` written by ``run.py``, averages every
score over circuits (error: standard error over circuits), locates the
crossings of neighbouring sizes with bootstrap errors, fits a
Houdayer-Hartmann collapse of the normalised learnability, and writes
``<out>/summary.json`` and the figures.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    crossing_errors,
    crossings,
    fit_collapse,
)

KAPPAS = {"1/64": 1 / 64, "1/16": 1 / 16, "1/4": 1 / 4}


def load(data: Path, variant: str) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for path in sorted(data.glob(f"{variant}_N*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if rows:
            out[rows[0]["n"]] = rows
    return dict(sorted(out.items()))


PER_QUBIT = {"N/2": 0.5, "N": 1.0, "2N": 2.0}


def k_keys(n: int, k: int) -> list[str]:
    """Names of the ``K`` choices that give ``k`` records at size ``n``."""
    keys = ["K=1"] if k == 1 else []
    keys += [name for name, kappa in KAPPAS.items() if k == max(1, round(kappa * 2**n))]
    keys += [name for name, c in PER_QUBIT.items() if k == max(1, round(c * n))]
    return keys


def curves(rows_by_n: dict[int, list[dict]]) -> dict[str, dict[int, tuple]]:
    """``{quantity: {N: (p, mean, sem, circuits)}}``."""
    acc: dict[str, dict[int, dict[float, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for n, rows in rows_by_n.items():
        for r in rows:
            p = r["p"]
            acc["Y_parity"][n][p].append(r["y_parity"])
            acc["Y_Z"][n][p].append(r["y_z"])
            for w, y in enumerate(r["y_by_weight"], start=1):
                acc[f"Y_w{w}"][n][p].append(y)
            if "info_bits" in r:
                acc["I1"][n][p].append(r["info_bits"])
                acc["I1/N"][n][p].append(r["info_bits"] / n)
            for k, v in r["k"].items():
                for key in k_keys(n, int(k)):
                    for name, value in v.items():
                        acc[f"{name}|{key}"][n][p].append(value)
    out: dict[str, dict[int, tuple]] = {}
    for q, by_n in acc.items():
        out[q] = {}
        for n, by_p in by_n.items():
            ps = np.array(sorted(by_p))
            vals = [np.array(by_p[p]) for p in ps]
            out[q][n] = (
                ps,
                np.array([v.mean() for v in vals]),
                np.array(
                    [
                        v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                        for v in vals
                    ]
                ),
                np.array([len(v) for v in vals]),
            )
    return out


def crossing_table(c: dict[int, tuple]) -> dict[str, dict]:
    sizes = sorted(c)
    pairs = {N: (p, y, e) for N, (p, y, e, _) in c.items()}
    out = {}
    for a, b in zip(sizes, sizes[1:], strict=False):
        sub = {a: pairs[a], b: pairs[b]}
        x = crossings(sub)[(a, b)]
        err = crossing_errors(sub, n_boot=300)[(a, b)]
        # Sign of N_b - N_a at each shared p, in units of the joint error.
        pa, ya, ea = pairs[a]
        pb, yb, eb = pairs[b]
        shared = sorted(set(pa) & set(pb))
        z = [
            float(
                (yb[list(pb).index(p)] - ya[list(pa).index(p)])
                / np.hypot(eb[list(pb).index(p)], ea[list(pa).index(p)])
            )
            for p in shared
        ]
        out[f"{a}-{b}"] = {"p_cross": x, "err": err, "p": shared, "z_diff": z}
    return out


def plot_panel(
    ax, c: dict[int, tuple], title: str, ylabel: str, ref: float | None = None
) -> None:
    cmap = plt.get_cmap("viridis")
    sizes = sorted(c)
    for i, n in enumerate(sizes):
        p, y, e, nc = c[n]
        ax.errorbar(
            p,
            y,
            yerr=e,
            marker="o",
            ms=3.5,
            lw=1.3,
            capsize=2,
            color=cmap(i / max(1, len(sizes) - 1) * 0.85),
            label=f"N={n} ({int(np.median(nc))} circ.)",
        )
    ax.axvspan(0.16, 0.18, color="0.85", zorder=0)
    if ref is not None:
        ax.axhline(ref, color="0.5", ls=":", lw=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("p")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


def figure_main(cv: dict, variant: str, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    plot_panel(
        axes[0, 0], cv["Y_parity"], "(a) parity: Y = (2^N+1) J_par", "Y_parity", 1.0
    )
    plot_panel(axes[0, 1], cv["Y_Z"], "(b) mean over all Z strings", "Y_Z", 1.0)
    plot_panel(
        axes[0, 2],
        cv.get("I1", {}),
        "(c) information of one record about x",
        "I_1 (bits)",
    )
    plot_panel(
        axes[1, 0],
        cv.get("bayes_acc|N", {}),
        "(d) Bayes accuracy, K = N",
        "accuracy",
        0.5,
    )
    plot_panel(
        axes[1, 1],
        cv.get("bayes_acc|1/16", {}),
        "(e) Bayes accuracy, K = 2^N/16",
        "accuracy",
        0.5,
    )
    plot_panel(
        axes[1, 2],
        cv.get("linear_acc|1/16", {}),
        "(f) linear decoder (#418), K = 2^N/16",
        "accuracy",
        0.5,
    )
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Parity of a basis input, decoder that knows the circuit ({variant})")
    fig.savefig(out / f"parity_{variant}.png", dpi=160)
    plt.close(fig)


def figure_weights(cvs: dict[str, dict], out: Path, p_show: float = 0.17) -> None:
    fig, axes = plt.subplots(
        1, len(cvs), figsize=(5.5 * len(cvs), 4), constrained_layout=True, squeeze=False
    )
    cmap = plt.get_cmap("viridis")
    for ax, (variant, cv) in zip(axes[0], cvs.items(), strict=True):
        sizes = sorted(cv["Y_Z"])
        for i, n in enumerate(sizes):
            ws, ys, es = [], [], []
            for w in range(1, n + 1):
                p, y, e, _ = cv[f"Y_w{w}"][n]
                j = int(np.argmin(np.abs(p - p_show)))
                ws.append(w)
                ys.append(y[j])
                es.append(e[j])
            ax.errorbar(
                ws,
                ys,
                yerr=es,
                marker="o",
                ms=3.5,
                capsize=2,
                color=cmap(i / max(1, len(sizes) - 1) * 0.85),
                label=f"N={n}",
            )
        ax.axhline(1.0, color="0.5", ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("weight w of the Z string")
        ax.set_ylabel("Y_w (mean over strings of weight w)")
        ax.set_title(f"{variant}, p = {p_show}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(out / "y_by_weight.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="outputs/parity_decoder")
    ap.add_argument("--out", default="experiments/parity_decoder/figures")
    ap.add_argument("--variants", nargs="+", default=["scrambled2", "plain"])
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    cvs = {}
    for variant in a.variants:
        rows = load(data, variant)
        if not rows:
            continue
        cv = curves(rows)
        cvs[variant] = cv
        figure_main(cv, variant, out)
        s: dict = {"curves": {}, "crossings": {}, "collapse": {}}
        for q, c in cv.items():
            s["curves"][q] = {
                str(n): {
                    "p": v[0].tolist(),
                    "mean": v[1].tolist(),
                    "sem": v[2].tolist(),
                    "circuits": v[3].tolist(),
                }
                for n, v in c.items()
            }
            if len(c) >= 2 and not q.startswith("Y_w"):
                s["crossings"][q] = crossing_table(c)
        for q in ("Y_Z", "Y_parity", "I1", "bayes_acc|N", "bayes_acc|1/16"):
            c = cv.get(q, {})
            if len(c) >= 3:
                try:
                    col = fit_collapse(
                        {n: v[:3] for n, v in c.items()}, 0.17, 1.6, n_boot=30
                    )
                    s["collapse"][q] = {
                        "p_c": col.p_c,
                        "nu": col.nu,
                        "quality": col.quality,
                        "p_c_err": col.p_c_err,
                        "nu_err": col.nu_err,
                    }
                except Exception as exc:  # noqa: BLE001
                    s["collapse"][q] = {"error": str(exc)}
        summary[variant] = s
    if cvs:
        figure_weights(cvs, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for variant, s in summary.items():
        print(f"== {variant}")
        for q in (
            "Y_parity",
            "Y_Z",
            "I1",
            "I1/N",
            "bayes_r2|K=1",
            "bayes_acc|N/2",
            "bayes_acc|N",
            "bayes_acc|2N",
            "bayes_acc|1/16",
            "bayes_acc|1/4",
            "linear_acc|1/16",
        ):
            for pair, t in s["crossings"].get(q, {}).items():
                z = " ".join(f"{v:+.1f}" for v in t["z_diff"])
                print(
                    f"  {q:16s} {pair:6s} cross={t['p_cross']} "
                    f"±{t['err']:.3f}  z(Nb-Na): {z}"
                )
        for q, col in s["collapse"].items():
            print(f"  collapse {q}: {col}")


if __name__ == "__main__":
    main()
