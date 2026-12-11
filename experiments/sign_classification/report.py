#!/usr/bin/env python3
"""Report figures of the one-shot sign classification (#451), PDF.

Style of the report figures of ``experiments/r2_transition/figure.py`` (the
Haar ``Delta_2`` / ``R^2(K=1)`` figure of #422): serif Computer Modern fonts,
single-column size, one marker per ``N``, collapse in an inset.

Observable: the normalised one-shot advantage

    A = pi (2^N + 1) [Acc(K=1) - 1/2] = E_m sqrt(W(m)) / sqrt(2^N - 1),

the exact accuracy of the sign of the LMMSE prediction, averaged over the
isotropic observable (validated against the exact accuracy and the direct
experiment at ``N`` = 4-8, ``analyse.py``), ``W(m) = 2^(N - Delta_2(m)) - 1``.

- ``classification_clifford``: Clifford brickwork, ``N`` = 16-128, from the
  ``stim`` samples of ``Delta`` (``depth_gain/run.py --ratios 2 4``). Inset:
  collapse of the depth gain ``G_acc = A(4N) - A(2N)`` (fit of ``analyse.py``).
- ``classification_haar``: Haar brickwork, ``N`` = 4-12, from the Born samples
  of ``Delta_2`` of the no-readout runs (#378, same trajectories at ``T = 2N``
  and ``4N``). Inset: collapse of ``A(4N)`` itself (crossing quantity),
  ``N`` = 6-12, ``p`` in 0.12-0.22, as for ``R^2(K=1)`` in #422. ``N = 4`` does
  not cross the larger sizes and is shown but not fitted.

    uv run python experiments/sign_classification/report.py \\
        --haar-runs /mnt/project-files/pc-nu-no-readout/runs
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation import sign_classification as sc  # noqa: E402
from QELM.evaluation.finite_size_scaling import Curve, crossings  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
HAAR_SIZES = (4, 6, 8, 10, 12)
HAAR_FIT = (6, 8, 10, 12)
HAAR_WINDOW = (0.12, 0.22)
MARKERS = {4: "v", 6: "o", 8: "s", 10: "^", 12: "D",
           16: "o", 32: "s", 64: "^", 128: "D"}  # fmt: skip
STY = {"ms": 2.6, "lw": 0.8, "elinewidth": 0.7, "capsize": 0}
YLABEL = r"$\tilde A=\pi(2^N+1)\,[\mathrm{Acc}(K{=}1)-\frac{1}{2}]$"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
    }
)


def pc_nu_module() -> Any:
    """``pc_nu_no_readout/figures.py``: HH optimum and the 1.3 Q_min region."""
    name = "pc_nu_figures"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE.parent / "pc_nu_no_readout" / "figures.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def blues(sizes: tuple[int, ...]) -> dict[int, Any]:
    cmap = plt.get_cmap("Blues")
    vals = np.linspace(0.38, 0.95, len(sizes))
    return {n: cmap(v) for n, v in zip(sizes, vals, strict=True)}


def fmt(v: float, e: float) -> str:
    """``v(e)`` with one or two significant digits on the error."""
    k = max(0, -int(math.floor(math.log10(e))))
    k += 1 if round(e * 10**k) < 3 else 0
    return f"{v:.{k}f}({round(e * 10**k)})"


def window(c: Curve, lo: float, hi: float) -> Curve:
    m = (c[0] >= lo - 1e-9) & (c[0] <= hi + 1e-9)
    return (c[0][m], c[1][m], c[2][m])


def mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def clifford_curves(folder: Path) -> tuple[dict[int, Curve], dict[int, Curve]]:
    """``A(4N)`` and ``G_acc`` per ``N`` from ``Delta`` samples (paired depths)."""
    a4: dict[int, Curve] = {}
    g: dict[int, Curve] = {}
    for f in sorted(folder.glob("depth_gain_N*.npz"), key=lambda f: int(f.stem[12:])):
        z = np.load(f)
        n = int(json.loads(str(z["config"]))["n"])
        a = sc.clifford_advantage(z["delta"].astype(float), n)
        a4[n] = (z["p"], a[..., 1].mean(0), a[..., 1].std(0, ddof=1) / np.sqrt(len(a)))
        g[n] = (z["p"], *sc.accuracy_gain(z["delta"].astype(float), n, 0, 1))
    return a4, g


def haar_curves(runs: Path) -> tuple[dict[int, Curve], dict[int, Curve]]:
    """``A(4N)`` and ``G_acc`` from the Born samples of ``Delta_2`` (#378)."""
    a4: dict[int, Curve] = {}
    g: dict[int, Curve] = {}
    for n in HAAR_SIZES:
        run = json.loads((runs / f"haar_N{n}.json").read_text())
        rows = sorted(
            (r for r in run["per_p"] if "samples_delta_T4N" in r),
            key=lambda r: r["p"],
        )
        p, y, ey, gg, eg = [], [], [], [], []
        for r in rows:
            x2 = sc.clifford_advantage(np.array(r["samples_delta_T2N"]), n)
            x4 = sc.clifford_advantage(np.array(r["samples_delta_T4N"]), n)
            m, s = mean_se(x4)
            dm, ds = mean_se(x4 - x2)  # same trajectories at both depths
            p.append(r["p"])
            y.append(m)
            ey.append(s)
            gg.append(dm)
            eg.append(ds)
        a4[n] = (np.array(p), np.array(y), np.array(ey))
        g[n] = (np.array(p), np.array(gg), np.array(eg))
    return a4, g


def drop_zero_errors(curves: dict[int, Curve]) -> dict[int, Curve]:
    return {n: (p[e > 0], y[e > 0], e[e > 0]) for n, (p, y, e) in curves.items()}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def report_figure(
    main: dict[int, Curve],
    inset: dict[int, Curve],
    fit: dict[str, float],
    title: str,
    inset_label: str,
    xlim: tuple[float, float],
    path: Path,
    ylim: tuple[float, float] = (-0.02, 1.04),
    legend: dict[str, Any] | None = None,
) -> None:
    """Single-column figure: ``A(p)`` for every ``N``, collapse in an inset."""
    sizes = tuple(sorted(main))
    cols = blues(sizes)
    pc, dpc, nu, dnu = fit["p_c"], fit["p_c_err"], fit["nu"], fit["nu_err"]
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    for n in sizes:
        p, y, e = window(main[n], *xlim)
        ax.errorbar(p, y, e, fmt=MARKERS[n] + "-", color=cols[n], label=f"$N={n}$",
                    **STY)  # fmt: skip
    ax.axvspan(pc - dpc, pc + dpc, color="0.6", alpha=0.35, lw=0)
    ax.axvline(pc, color="0.35", lw=0.7, ls="--")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("$p$")
    ax.set_ylabel(YLABEL)
    ax.set_title(title, fontsize=8, loc="left")
    ax.legend(**(legend or {"loc": "upper left"}), frameon=False, handlelength=1.6,
              labelspacing=0.2)  # fmt: skip
    ins = ax.inset_axes([0.56, 0.12, 0.41, 0.36])
    for n in sorted(inset):
        p, y, e = inset[n]
        x = (p - pc) * n ** (1 / nu)
        k = np.abs(x) <= 1.6
        ins.errorbar(x[k], y[k], e[k], fmt=MARKERS[n] + "-", color=cols[n],
                     ms=1.5, lw=0.5, elinewidth=0.5, capsize=0)  # fmt: skip
    ins.axvline(0, color="0.35", lw=0.6, ls="--")
    ins.set_xlabel(r"$(p-p_c)\,N^{1/\nu}$", fontsize=6, labelpad=1)
    ins.set_ylabel(inset_label, fontsize=6, labelpad=1)
    ins.tick_params(labelsize=5.5, pad=1.5)
    ins.locator_params(axis="both", nbins=3)
    ax.text(0.56, 0.52, rf"$p_c={fmt(pc, dpc)}$" + "\n" + rf"$\nu={fmt(nu, dnu)}$"
            + "\n" + rf"$Q_{{\min}}={fit['Q_min']:.1f}$", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.5)  # fmt: skip
    fig.tight_layout(pad=0.3)
    fig.savefig(path.with_suffix(".pdf"), dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=250)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("outputs/sign_classification"))
    ap.add_argument(
        "--haar-runs",
        type=Path,
        default=Path("/mnt/project-files/pc-nu-no-readout/runs"),
        help="runs/ of experiments/pc_nu_no_readout (Born samples of Delta_2)",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mod = pc_nu_module()
    summary: dict[str, Any] = {}

    # Clifford: the FSS of G_acc from analyse.py (summary.json).
    s = json.loads((args.out / "summary.json").read_text())["step2"]["acc"]
    c_fit = {k: s[k] for k in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")}
    ca, cg = clifford_curves(args.data / "stim")
    report_figure(ca, cg, c_fit, r"Clifford, $T=4N$",
                  r"$G_{\rm acc}=\tilde A(4N)-\tilde A(2N)$", (0.05, 0.33),
                  args.out / "classification_clifford")  # fmt: skip
    summary["clifford"] = {
        "sizes": sorted(ca),
        "observable_main": "A(4N), O-averaged, from stim samples of Delta",
        "inset": "collapse of G_acc = A(4N) - A(2N)",
        **c_fit,
    }

    # Haar: crossing and collapse of A(4N), N = 6-12, as R^2(K=1) in #422.
    ha, hg = haar_curves(args.haar_runs)
    fit_c = {n: window(ha[n], *HAAR_WINDOW) for n in HAAR_FIT}
    best = mod.fit(fit_c, False)
    wp, wn = mod.region(fit_c, False, best)
    h_fit = {"p_c": best[0], "p_c_err": wp, "nu": best[1], "nu_err": wn,
             "Q_min": best[2]}  # fmt: skip
    report_figure(ha, {n: ha[n] for n in HAAR_FIT}, h_fit, r"Haar, $T=4N$",
                  r"$\tilde A(4N)$", (0.095, 0.305),
                  args.out / "classification_haar", ylim=(0.2, 1.04),
                  legend={"loc": "lower left", "ncol": 2,
                          "columnspacing": 0.8})  # fmt: skip
    # The depth gain at these sizes, for the record (not in the figure).
    gfit = drop_zero_errors({n: hg[n] for n in HAAR_FIT})
    gb = mod.fit(gfit, False)
    gwp, gwn = mod.region(gfit, False, gb)
    summary["haar"] = {
        "sizes": list(HAAR_SIZES),
        "fit_sizes": list(HAAR_FIT),
        "p_window": list(HAAR_WINDOW),
        "source": "Born samples of Delta_2, pc-nu-no-readout runs (#378), "
        "A = mean sqrt((2^(N - Delta_2) - 1) / (2^N - 1))",
        "samples_per_p": {
            str(n): len(
                json.loads((args.haar_runs / f"haar_N{n}.json").read_text())["per_p"][
                    0
                ]["samples_delta_T4N"]
            )
            for n in HAAR_SIZES
        },  # fmt: skip
        **h_fit,
        "crossings": {f"{x}/{y}": v for (x, y), v in crossings(ha).items()},
        "gacc_fit_N6_12": {
            "p_c": gb[0],
            "p_c_err": gwp,
            "nu": gb[1],
            "nu_err": gwn,
            "Q_min": gb[2],
        },  # fmt: skip
        "gacc_peak": {
            str(n): [float(c[0][np.argmax(c[1])]), float(np.max(c[1]))]
            for n, c in hg.items()
        },
        "curves_A4N": {str(n): [v.tolist() for v in c] for n, c in ha.items()},
        "curves_gacc": {str(n): [v.tolist() for v in c] for n, c in hg.items()},
    }
    (args.out / "classification_report.json").write_text(
        json.dumps(summary, indent=1) + "\n"
    )
    for k in ("clifford", "haar"):
        r = summary[k]
        print(k, {x: r[x] for x in ("p_c", "p_c_err", "nu", "nu_err", "Q_min")})
    print("haar G_acc", summary["haar"]["gacc_fit_N6_12"])


if __name__ == "__main__":
    main()
