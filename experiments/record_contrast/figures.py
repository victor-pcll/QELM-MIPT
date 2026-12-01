#!/usr/bin/env python3
"""Figure of the record contrast: does eta_2 cross in Haar and in Clifford?

Reads the JSON files of ``run.py`` (``<model>_N*.json``, searched
recursively and pooled by ``N``) and of
``eta_check.py`` (``eta_check.json``) from ``--runs`` and writes
``record_contrast.png`` and ``record_contrast.json`` (the plotted values) in
``--out``. Six panels, ``T = 4N``:

(a) Haar, ``eta_2 = E_m[kappa_design] / kappa_max = E_m[2^{N-Delta} - 1] /
    (2^N - 1)`` against ``p`` (2-design inputs);
(b) Haar, the same ratio for product Bloch-sphere inputs (the encoding of the
    code, ``w_P = 3^-|P|``), ``E_m[kappa_sphere] / ((4/3)^N - 1)``;
(c) exact ``N = 4`` check: ``eta_inf`` (rank, ``K = inf``) against ``eta_2``
    (``K = 1``) for Haar and Clifford circuits;
(d), (e) as (a), (b) for Clifford;
(f) crossing ``p_x`` of ``eta_2`` (design) for consecutive sizes, against
    ``1 / N_mean``, with bootstrap errors.

    uv run python experiments/record_contrast/figures.py \
        --runs outputs/record_contrast --out outputs/record_contrast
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

from QELM.evaluation.record_contrast import ENSEMBLES, contrast_ceiling  # noqa: E402
from QELM.utils.plots.style import apply_style, style_axes  # noqa: E402

T_INDEX = 1  # T = 4N
P_C = {"haar": (0.163, "Δ crossing, T=4N (#378)"), "clifford": (0.16, "flat R², p_c")}


def load(runs: Path, model: str) -> dict[int, dict[str, Any]]:
    """Runs of ``model`` under ``runs`` (recursively), merged by ``N``.

    Several files of the same ``N`` (different seeds) are pooled: their
    samples are concatenated ``p`` by ``p``.
    """
    out: dict[int, dict[str, Any]] = {}
    for f in sorted(runs.rglob(f"{model}_N*.json")):
        d = json.loads(f.read_text())
        n = int(d["N"])
        if n not in out:
            out[n] = d
            continue
        base = out[n]
        for p in d["p"]:
            if str(p) in base["samples"]:
                base["samples"][str(p)] += d["samples"][str(p)]
            else:
                base["samples"][str(p)] = d["samples"][str(p)]
                base["p"] = sorted([*base["p"], p])
    return dict(sorted(out.items()))


def eta_curve(
    d: dict[str, Any], ensemble: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """``p``, mean ``eta``, its standard error, and the per-sample ``eta``."""
    n = int(d["N"])
    col = 1 + ENSEMBLES.index(ensemble)
    ceil = contrast_ceiling(n, ensemble)
    ps, mean, sem, raw = [], [], [], []
    for p in d["p"]:
        a = np.array(d["samples"][str(p)])[:, T_INDEX, col] / ceil
        a = a[np.isfinite(a)]
        if len(a) < 10:
            continue
        ps.append(p)
        mean.append(a.mean())
        sem.append(a.std(ddof=1) / np.sqrt(len(a)))
        raw.append(a)
    return np.array(ps), np.array(mean), np.array(sem), raw


def crossing(p: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> float:
    """First ``p`` where ``y2 - y1`` changes sign from - to + (linear)."""
    diff = y2 - y1
    for i in range(len(p) - 1):
        if diff[i] < 0 <= diff[i + 1]:
            return float(p[i] - diff[i] * (p[i + 1] - p[i]) / (diff[i + 1] - diff[i]))
    return float("nan")


def crossings(
    runs: dict[int, dict[str, Any]], rng: np.random.Generator, boots: int = 300
) -> list[tuple[int, int, float, float]]:
    out = []
    sizes = list(runs)
    for a, b in zip(sizes, sizes[1:], strict=False):
        pa, ma, _, ra = eta_curve(runs[a], "design")
        pb, mb, _, rb = eta_curve(runs[b], "design")
        common = np.intersect1d(pa, pb)
        ia = [list(pa).index(x) for x in common]
        ib = [list(pb).index(x) for x in common]
        best = crossing(common, ma[ia], mb[ib])
        bs = []
        for _ in range(boots):
            ya = np.array([rng.choice(ra[i], len(ra[i])).mean() for i in ia])
            yb = np.array([rng.choice(rb[i], len(rb[i])).mean() for i in ib])
            bs.append(crossing(common, ya, yb))
        err = float(np.nanstd(bs))
        out.append((a, b, best, err))
    return out


def blues(k: int) -> list[Any]:
    return [plt.get_cmap("Blues")(x) for x in np.linspace(0.35, 1.0, k)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    apply_style()
    rng = np.random.default_rng(0)
    data: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    for row, model in enumerate(("haar", "clifford")):
        runs = load(args.runs, model)
        data[model] = {}
        for col, ens in enumerate(("design", "sphere")):
            ax = axes[row, col]
            for color, (n, d) in zip(blues(len(runs)), runs.items(), strict=True):
                p, m, s, _ = eta_curve(d, ens)
                if len(p) == 0:
                    continue
                ax.errorbar(p, m, s, color=color, marker="o", ms=4, lw=1.4,
                            capsize=0, label=f"N = {n}")  # fmt: skip
                data[model].setdefault(ens, {})[n] = {
                    "p": p.tolist(), "eta": m.tolist(), "sem": s.tolist()
                }  # fmt: skip
            pc, lab = P_C[model]
            ax.axvline(pc, color="0.4", ls="--", lw=1, label=lab)
            ax.set_xlabel("p")
            name = "Haar" if model == "haar" else "Clifford"
            if ens == "design":
                ax.set_ylabel(r"$\eta_2=\mathbb{E}_m[2^{N-\Delta_2(m)}-1]/(2^N-1)$")
                ax.set_title(f"({'ad'[row]}) {name}, 2-design inputs")
            else:
                ax.set_ylabel(r"$\mathbb{E}_m[\kappa_{\rm sphere}]/((4/3)^N-1)$")
                ax.set_title(f"({'be'[row]}) {name}, product Bloch inputs")
                ax.set_yscale("log")
            ax.legend(loc="lower right" if ens == "design" else "upper left",
                      fontsize=9)  # fmt: skip
        data[model]["crossings"] = crossings(runs, rng)

    # (c) exact N = 4 check
    ax = axes[0, 2]
    check = json.loads((args.runs / "eta_check.json").read_text())
    for kind, color in (("haar", "#eb6834"), ("clifford", "#2a78d6")):
        a = np.array(check[kind])
        ax.scatter(a[:, 2], a[:, 1], s=14, color=color, alpha=0.7,
                   label=f"{kind.capitalize()} ({len(a)} circuits)")  # fmt: skip
    ax.plot([0, 1], [0, 1], color="0.3", lw=1, ls="--", label="η∞ = η₂")
    ax.set_xlabel(r"$\eta_2$ (K = 1 shot, Rényi-2)")
    ax.set_ylabel(r"$\eta_\infty=({\rm rank}-1)/(2^N-1)$ (K = ∞)")
    ax.set_title("(c) N = 4 exact: K = ∞ vs K = 1")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.legend(loc="upper left", fontsize=9)
    data["eta_check"] = check

    # (f) crossings
    ax = axes[1, 2]
    for model, color, mk in (("haar", "#eb6834", "s"), ("clifford", "#2a78d6", "o")):
        cr = [c for c in data[model]["crossings"] if np.isfinite(c[2])]
        if not cr:
            continue
        x = [2 / (a + b) for a, b, _, _ in cr]
        ax.errorbar(x, [c[2] for c in cr], [c[3] for c in cr], color=color,
                    marker=mk, ls="-", lw=1.2, capsize=2,
                    label=f"{model.capitalize()}: "
                    + ", ".join(f"({a},{b})" for a, b, _, _ in cr))  # fmt: skip
    for model, ls in (("haar", ":"), ("clifford", "--")):
        ax.axhline(P_C[model][0], color="0.4", ls=ls, lw=1,
                   label=f"{model.capitalize()} ref. {P_C[model][0]}")  # fmt: skip
    ax.set_xlabel(r"$1/\bar N$ of the pair")
    ax.set_ylabel(r"crossing $p_\times$ of $\eta_2$")
    ax.set_title("(f) Pairwise crossings of η₂ (2-design)")
    ax.set_xlim(left=0)
    ax.legend(fontsize=8, loc="upper left")
    style_axes(axes)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "record_contrast.png", dpi=150)
    (args.out / "record_contrast.json").write_text(json.dumps(data, default=float))
    for model in ("haar", "clifford"):
        print(model, data[model]["crossings"])


if __name__ == "__main__":
    main()
