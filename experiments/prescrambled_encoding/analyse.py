#!/usr/bin/env python3
"""Figures and summary of the pre-scrambled product encoding (#453).

Reads ``runs/*.json`` (``run.py``) and writes in ``figures/``:

- ``haar.png``: normalised one-shot ``R^2`` (``Y = R^2 / R^2_pure``) of the
  uniform-Bloch encoding against ``p`` without ``V``, with a fresh ``V`` per
  circuit and with a fixed ``V``, the 2-design limit (record purity), the tail
  ratio ``t_u / t_u^design`` and its dependence on the depth of ``V``;
- ``clifford.png``: the same for the Clifford circuit (``N = 16`` to 128);
- ``collapse.png``: crossing, collapse and quality map of the 2-design limit
  and of the uniform-Bloch flat target with a fixed ``V`` (Clifford);
- ``summary.json``: every curve, crossing, collapse and the spread over ``V``.

    uv run python experiments/prescrambled_encoding/analyse.py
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

from QELM.evaluation.finite_size_scaling import (  # noqa: E402
    crossing_errors,
    crossings,
    fit_collapse,
    quality_map,
)
from QELM.evaluation.prescrambled_encoding import design_tail  # noqa: E402
from QELM.evaluation.product_encoding import (  # noqa: E402
    haar_pure_reference,
    r2_coefficients,
)

HERE = Path(__file__).resolve().parent
P_C = {"haar": 0.1685, "clifford": 0.1606}  # Delta at T = 4N (#378, #385)
U = {"iid": 1 / 9, "flat": 1 / 3}  # uniform Bloch (sphere) targets
Curve = tuple[np.ndarray, np.ndarray, np.ndarray]


def load(runs: Path) -> dict[tuple[str, str, int], dict[int, dict[float, Any]]]:
    """``{(model, v_tag, depth): {N: {p: samples}}}``."""
    out: dict[tuple[str, str, int], dict[int, dict[float, Any]]] = {}
    for path in sorted(runs.glob("*.json")):
        d = json.loads(path.read_text())
        tag = "fresh" if d["v"] == "fresh" else f"fixed{d['v_seed']}"
        if d["depth"] == 0:
            key = (d["model"], "none", 0)
        elif d["depth"] == 2 * d["n"]:
            key = (d["model"], tag, -1)
        else:
            key = (d["model"], tag, int(d["depth"]))
        per_p = {row["p"]: row["samples"] for row in d["per_p"]}
        out.setdefault(key, {})[d["n"]] = per_p
    return out


# ---------------------------------------------------------------------------
# Per-sample observables
# ---------------------------------------------------------------------------


def haar_values(n: int, samples: list[Any], task: str) -> np.ndarray:
    """Per circuit ``Y`` of one task (``iso``, ``sphere_iid``, ...)."""
    s = np.array(samples)
    w_all = s[:, : n + 1].sum(axis=2)
    if task == "iso":
        return w_all[:, 1:].sum(axis=1) / (2.0**n - 1)
    encoding, prior = task.split("_")
    wk = w_all if encoding == "sphere" else s[:, n + 1]
    a = r2_coefficients(n, encoding, prior)
    return (wk @ a) / float(a @ haar_pure_reference(n, encoding))


def haar_tail(n: int, samples: list[Any], prior: str) -> tuple[float, float]:
    """``E[W t_u] / (E[W] t_u^design)``: Y_sphere / Y_iso, with its error."""
    s = np.array(samples)
    w_k = s[:, : n + 1].sum(axis=2)[:, 1:]
    u = U[prior]
    num = w_k @ (u ** np.arange(1, n + 1))
    den = w_k.sum(axis=1) * design_tail(n, u)
    return _ratio(num, den)


def _clifford_t(n: int, d: dict[str, Any], prior: str) -> float:
    """``t_u`` of one record: exact histogram if enumerated, else the
    importance-sampled estimate of ``subset_tail``."""
    if d["exact"] or prior not in d.get("sub", {}):
        return float(np.sum(np.array(d["hist"]) * U[prior] ** np.arange(n + 1)))
    return float(d["sub"][prior][0])


def clifford_values(n: int, samples: list[Any], task: str) -> np.ndarray:
    """Per circuit ``Y``: ``iso`` or ``sphere_iid`` / ``sphere_flat``."""
    w = np.array([2.0 ** d["r"] - 1 for d in samples])
    if task == "iso":
        return w / (2.0**n - 1)
    prior = task.split("_")[1]
    t = np.array([_clifford_t(n, d, prior) for d in samples])
    return w * t / ((2.0**n - 1) * design_tail(n, U[prior]))


def clifford_tail(n: int, samples: list[Any], prior: str) -> tuple[float, float]:
    w = np.array([2.0 ** d["r"] - 1 for d in samples])
    t = np.array([_clifford_t(n, d, prior) for d in samples])
    return _ratio(w * t, w * design_tail(n, U[prior]))


def clifford_reliable(n: int, per_p: dict[float, Any], prior: str) -> bool:
    """iid (``u = 1/9``) is only trusted where enumerated exactly (``N = 16``):
    its importance-sampled estimate is dominated by rare supports beyond."""
    if prior == "flat":
        return True
    return all(d["exact"] for s in per_p.values() for d in s)


def _ratio(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio of means and its delta-method error."""
    a, b = num.mean(), den.mean()
    if b == 0:
        return float("nan"), float("nan")
    cov = np.cov(num, den, ddof=1) / len(num)
    r = a / b
    var = (cov[0, 0] - 2 * r * cov[0, 1] + r**2 * cov[1, 1]) / b**2
    return float(r), float(np.sqrt(max(var, 0.0)))


def curve(per_p: dict[float, Any], fn: Any) -> Curve:
    p = np.array(sorted(per_p))
    vals = [np.asarray(fn(per_p[q])) for q in p]
    y = np.array([v.mean() for v in vals])
    e = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in vals])
    return p, y, e


def neighbour_crossings(curves: dict[int, Curve]) -> list[dict[str, Any]]:
    sizes = sorted(curves)
    cr = crossings(curves)
    err = crossing_errors(curves, n_boot=300, rng=np.random.default_rng(0))
    return [
        {"pair": [a, b], "p": cr[(a, b)], "err": err[(a, b)] if cr[(a, b)] else None}
        for a, b in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def collapse(curves: dict[int, Curve], p_c0: float) -> dict[str, float]:
    window = {
        n: tuple(x[(c[0] >= 0.08) & (c[0] <= 0.30)] for x in c)
        for n, c in curves.items()
    }
    fit = fit_collapse(window, p_c0, 1.3, n_boot=60, rng=np.random.default_rng(1))
    return {
        "p_c": fit.p_c,
        "p_c_err": fit.p_c_err,
        "nu": fit.nu,
        "nu_err": fit.nu_err,
        "quality": fit.quality,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _colors(sizes: list[int]) -> dict[int, Any]:
    cmap = plt.get_cmap("viridis")
    return {
        n: cmap(0.1 + 0.8 * i / max(1, len(sizes) - 1)) for i, n in enumerate(sizes)
    }


def _panel(
    ax: Any, curves: dict[int, Curve], title: str, p_c: float, log: bool
) -> None:
    col = _colors(sorted(curves))
    for n, (p, y, e) in sorted(curves.items()):
        ax.errorbar(p, y, e, marker="o", ms=3, lw=1.2, capsize=2, color=col[n],
                    label=f"N = {n}")  # fmt: skip
    ax.axvline(p_c, color="0.6", ls="--", lw=1)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("p")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.runs)
    summary: dict[str, Any] = {"p_c_reference": P_C}

    for model in ("haar", "clifford"):
        values = haar_values if model == "haar" else clifford_values
        tail = haar_tail if model == "haar" else clifford_tail
        tags = sorted({t for (m, t, d) in data if m == model and d in (-1, 0)})
        if not tags:
            continue
        res: dict[str, Any] = {}
        curves: dict[str, dict[str, dict[int, Curve]]] = {}
        tasks = ["iso", "sphere_iid", "sphere_flat"]
        if model == "haar":
            tasks += ["xz_iid", "xz_flat"]
        for tag in tags:
            key = (model, tag, 0 if tag == "none" else -1)
            by_n = data[key]
            curves[tag] = {}
            res[tag] = {}
            for task in tasks:
                c = {
                    n: curve(per_p, lambda s, n=n, task=task: values(n, s, task))
                    for n, per_p in sorted(by_n.items())
                    if model == "haar"
                    or task == "iso"
                    or clifford_reliable(n, per_p, task.split("_")[1])
                }
                curves[tag][task] = c
                entry: dict[str, Any] = {
                    "curves": {str(n): [x.tolist() for x in cv] for n, cv in c.items()},
                    "crossings": neighbour_crossings(c) if len(c) > 1 else [],
                }
                if len(c) >= 3:
                    try:
                        entry["collapse"] = collapse(c, P_C[model])
                    except ValueError:
                        pass
                res[tag][task] = entry
            res[tag]["tail"] = {
                prior: {
                    str(n): {
                        str(p): tail(n, s, prior) for p, s in sorted(per_p.items())
                    }
                    for n, per_p in sorted(by_n.items())
                    if model == "haar" or clifford_reliable(n, per_p, prior)
                }
                for prior in U
            }
        # tail ratio Y_V / Y_2design of each V (fresh and each fixed draw): the
        # circuits are the same for every V, so the ratio isolates the V
        spread: dict[str, Any] = {}
        v_tags = [t for t in tags if t != "none"]
        for prior in U:
            spread[prior] = {}
            for n in sorted({int(k) for t in v_tags for k in res[t]["tail"][prior]}):
                if model == "clifford" and not clifford_reliable(
                    n,
                    data[(model, v_tags[0], 0 if v_tags[0] == "none" else -1)][n],
                    prior,
                ):
                    continue
                per_v = {
                    t: res[t]["tail"][prior][str(n)]
                    for t in v_tags
                    if str(n) in res[t]["tail"][prior]
                }
                # p >= 0.10: below, the records are very mixed and the
                # estimate of t_u is dominated by rare purified records
                keep = [k for k in next(iter(per_v.values())) if float(k) >= 0.10]
                r = np.array([[d[k][0] for k in keep] for d in per_v.values()])
                e = np.array([[d[k][1] for k in keep] for d in per_v.values()])
                spread[prior][str(n)] = {
                    "tags": list(per_v),
                    "mean_abs_dev": float(np.nanmean(np.abs(r - 1))),
                    "max_abs_dev": float(np.nanmax(np.abs(r - 1))),
                    "max_pull": float(np.nanmax(np.abs(r - 1) / e)),
                    "median_err": float(np.nanmedian(e)),
                }
        res["fixed_v_spread"] = spread
        summary[model] = res
        _figure(model, curves, res, data, args.out)
        if model == "clifford":
            _collapse_figure(curves, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


def _figure(
    model: str,
    curves: dict[str, dict[str, dict[int, Curve]]],
    res: dict[str, Any],
    data: dict[tuple[str, str, int], dict[int, dict[float, Any]]],
    out: Path,
) -> None:
    p_c = P_C[model]
    fixed = sorted(t for t in curves if t.startswith("fixed"))
    # Haar: iid target (exact for every N); Clifford: flat target (the iid
    # one is only exact at N = 16, see clifford_reliable)
    prior = "iid" if model == "haar" else "flat"
    main = f"sphere_{prior}"
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    ax = axes.ravel()
    if "none" in curves:
        _panel(ax[0], curves["none"][main],
               f"(a) uniform Bloch, {prior}, no V (#434)", p_c, True)  # fmt: skip
    if "fresh" in curves:
        _panel(ax[1], curves["fresh"][main],
               "(b) + fresh V per circuit (2N half-layers)", p_c, True)  # fmt: skip
    if fixed:
        _panel(ax[2], curves[fixed[0]][main],
               f"(c) + one fixed V ({fixed[0]})", p_c, True)  # fmt: skip
    if "fresh" in curves:
        _panel(
            ax[3],
            curves["fresh"]["iso"],
            "(d) 2-design limit E[W]/(2^N - 1) (record purity)",
            p_c,
            True,
        )
    for a in ax[:4]:
        a.set_ylabel("Y = R^2(K=1) / R^2_pure")
    # (e) tail ratio
    sizes = sorted(curves.get("fresh", curves[next(iter(curves))])["iso"])
    col = _colors(sizes)
    for tag, ls in [("fresh", "-"), *[(t, ":") for t in fixed], ("none", "--")]:
        if tag not in res:
            continue
        for n in sizes:
            tl = res[tag]["tail"][prior].get(str(n))
            if not tl:
                continue
            p = np.array([float(k) for k in tl])
            r = np.array([v[0] for v in tl.values()])
            e = np.array([v[1] for v in tl.values()])
            lab = f"N={n}" if tag == "fresh" else None
            ax[4].errorbar(p, r, e, ls=ls, color=col[n], lw=1, capsize=1.5,
                           label=lab)  # fmt: skip
    ax[4].axhline(1, color="k", lw=0.8)
    ax[4].axvline(p_c, color="0.6", ls="--", lw=1)
    ax[4].set_yscale("log")
    ax[4].set_xlabel("p")
    ax[4].set_ylabel(f"tail ratio t_u / t_u^design ({prior})")
    ax[4].set_title("(e) solid: fresh V, dotted: fixed V, dashed: no V", fontsize=9)
    ax[4].legend(fontsize=7)
    # (f) depth sweep (Haar) or raw R^2 (Clifford)
    depth_keys = sorted(
        (d, k) for k in data if k[0] == model and (d := k[2]) > 0 and k[1] == "fresh"
    )
    if model == "haar" and depth_keys:
        n = 8
        pts: dict[float, list[tuple[int, float, float]]] = {}
        for d, k in depth_keys:
            for p, s in data[k].get(n, {}).items():
                pts.setdefault(p, []).append((d, *haar_tail(n, s, "iid")))
        for tag, d0 in (("none", 0), ("fresh", 2 * n)):
            for p, v in (
                res.get(tag, {}).get("tail", {}).get("iid", {}).get(str(n), {}).items()
            ):
                if float(p) in pts:
                    pts[float(p)].append((d0, *v))
        for p, v in sorted(pts.items()):
            v.sort()
            ax[5].errorbar([x[0] + 0.5 for x in v], [x[1] for x in v],
                           [x[2] for x in v], marker="o", ms=3, capsize=2,
                           label=f"p = {p}")  # fmt: skip
        ax[5].set_xscale("log")
        ax[5].set_yscale("log")
        ax[5].axhline(1, color="k", lw=0.8)
        ax[5].set_xlabel("depth of V (half-layers) + 0.5")
        ax[5].set_ylabel("tail ratio (u = 1/9)")
        ax[5].set_title("(f) N = 8: convergence to the 2-design value", fontsize=9)
        ax[5].legend(fontsize=7)
    else:
        _raw_panel(ax[5], model, curves, main)
    fig.suptitle(
        f"{model.capitalize()} monitored circuit, T = 4N: product encoding + "
        "unmonitored pre-scrambling V (#453)"
    )
    fig.tight_layout()
    fig.savefig(out / f"{model}.png", dpi=150)
    plt.close(fig)


def _raw_panel(
    ax: Any, model: str, curves: dict[str, dict[str, dict[int, Curve]]], task: str
) -> None:
    """Raw one-shot R^2 = Y R^2_pure near p_c, against N, with and without V."""
    encoding, prior = task.split("_")
    p0 = 0.17
    for tag, style in (("none", "s--"), ("fresh", "o-")):
        if tag not in curves:
            continue
        ns, vals = [], []
        for n, (p, y, _) in sorted(curves[tag][task].items()):
            if p0 not in p:
                continue
            a = r2_coefficients(n, encoding, prior)
            ns.append(n)
            vals.append(
                y[list(p).index(p0)] * float(a @ haar_pure_reference(n, encoding))
            )
        lab = "no V" if tag == "none" else "fresh V (2N)"
        ax.plot(ns, vals, style, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel(f"raw R^2(K=1) at p = {p0}")
    ax.set_title(f"(f) raw one-shot R^2, uniform Bloch {prior} target", fontsize=9)
    ax.legend(fontsize=7)


def _collapse_figure(curves: dict[str, dict[str, dict[int, Curve]]], out: Path) -> None:
    rows = [("fresh", "iso", "2-design limit (purity)")]
    fixed = sorted(t for t in curves if t.startswith("fixed"))
    if fixed:
        rows.append((fixed[0], "sphere_flat", f"uniform Bloch flat, {fixed[0]}"))
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 4.2 * len(rows)), squeeze=False)
    for i, (tag, task, label) in enumerate(rows):
        if tag not in curves:
            continue
        c = curves[tag][task]
        _panel(axes[i, 0], c, f"crossing: {label}", P_C["clifford"], False)
        fit = collapse(c, P_C["clifford"])
        col = _colors(sorted(c))
        for n, (p, y, e) in sorted(c.items()):
            x = (p - fit["p_c"]) * n ** (1 / fit["nu"])
            axes[i, 1].errorbar(x, y, e, marker="o", ms=3, ls="none", color=col[n],
                                label=f"N = {n}")  # fmt: skip
        axes[i, 1].set_xlabel("(p - p_c) N^(1/nu)")
        axes[i, 1].set_title(
            f"collapse: p_c = {fit['p_c']:.4f} ± {fit['p_c_err']:.4f}, "
            f"nu = {fit['nu']:.2f} ± {fit['nu_err']:.2f}",
            fontsize=9,
        )
        axes[i, 1].legend(fontsize=7)
        window = {
            n: tuple(x[(cv[0] >= 0.08) & (cv[0] <= 0.30)] for x in cv)
            for n, cv in c.items()
        }
        pcs = np.linspace(0.12, 0.20, 41)
        nus = np.linspace(0.6, 3.0, 41)
        q = quality_map(window, pcs, nus)
        im = axes[i, 2].pcolormesh(pcs, nus, np.log10(q).T, shading="auto")
        axes[i, 2].plot(fit["p_c"], fit["nu"], "r+", ms=10)
        axes[i, 2].set_xlabel("p_c")
        axes[i, 2].set_ylabel("nu")
        axes[i, 2].set_title("log10 Houdayer-Hartmann quality", fontsize=9)
        fig.colorbar(im, ax=axes[i, 2])
    fig.tight_layout()
    fig.savefig(out / "collapse.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
