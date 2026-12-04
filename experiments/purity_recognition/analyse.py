"""Figures of the pure-versus-mixed recognition task.

Two sources:

- the Monte Carlo of ``run.py`` (``N = 4, 6, 8``): the cross-validated test
  accuracy of a threshold on the pair statistic ``S_K``, per circuit, and the
  prediction ``Phi(SNR / 2)`` from the ``Tr J^2`` of the same circuit;
- the frame moments ``Tr J`` and ``Tr J^2`` of the circuits of
  ``experiments/born_budget`` (``N = 4`` to 10, ``S = 1024`` records, 128 for
  ``N = 10``), extracted once by ``--extract`` into ``figures/born_moments.json``.

Figure ``purity_recognition.png``:
(a) accuracy against ``p`` at fixed ``K``; (b) accuracy at ``K = 2 * 2^{N/2}``
(the collision scale); (c) ``Tr J / (2^N - 1)`` and ``Tr J^2 / (2^N - 1)``
against ``p``; (d) the shots ``K_75`` needed for 75 % accuracy, against ``p``.

    uv run python experiments/purity_recognition/analyse.py \
        --extract /path/to/born-budget-407/runs
    uv run python experiments/purity_recognition/analyse.py \
        --data outputs/purity_recognition
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.purity_test import (  # noqa: E402
    predicted_accuracy,
    shots_for_accuracy,
    threshold_accuracy,
)
from QELM.utils.plots.style import apply_style  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
P_C = 0.1685  # p_c of Delta, T = 4N (#378, #407)
DARK = "#08306b"
COLORS = {4: "#9ecae1", 6: "#4292c6", 8: "#08519c", 10: "#08306b"}
PANEL_K = 32


def extract(runs: Path) -> dict[str, Any]:
    """Per-circuit ``Tr J`` and unbiased ``Tr J^2`` of the #407 runs."""
    out: dict[str, Any] = {}
    for n in (4, 6, 8, 10):
        f = runs / f"haar_N{n}.json"
        if not f.exists():
            f = runs / f"haar_N{n}.json.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rt") if f.suffix == ".gz" else f.open() as fh:
            d = json.load(fh)
        res = {}
        for p, lst in d["runs"].items():
            t1, t2 = [], []
            for c in lst:
                if "tr_j2" in c:
                    t1.append(c["tr_j"])
                    t2.append(c["tr_j2"])
                    continue
                w = np.asarray(c["weight"])
                mu = np.asarray(c["mu"])
                s = w.size
                t1.append(float(w.mean()))
                # sum_{s,t} G_st^2 = S^2 sum mu^2; remove the diagonal W^2
                t2.append(float((s * s * np.sum(mu**2) - np.sum(w**2)) / (s * (s - 1))))
            res[p] = {
                "tr_j": np.round(t1, 6).tolist(),
                "tr_j2": np.round(t2, 6).tolist(),
            }
        out[str(n)] = {"records": d["records"], "depth": d["depth"], "runs": res}
    return out


def mc_summary(path: Path, rng: np.random.Generator) -> dict[str, Any]:
    """Accuracy per ``p`` and ``K``: threshold (CV) and prediction, mean and s.e."""
    d = json.loads(path.read_text())
    n, shots = d["n"], d["shots"]
    rows = []
    for key in sorted(d["runs"], key=float):
        circ = d["runs"][key]
        acc = np.array(
            [
                [
                    threshold_accuracy(
                        np.asarray(c["s_mixed"])[:, i],
                        np.asarray(c["s_pure"])[:, i],
                        rng,
                    )
                    for i in range(len(shots))
                ]
                for c in circ
            ]
        )
        t2 = np.array([c["tr_j2"] for c in circ])
        t1 = np.array([c["tr_j"] for c in circ])
        pred = np.array([predicted_accuracy(t2, n, k) for k in shots]).T
        m = len(circ)
        mean_acc = acc.mean(0)
        rows.append(
            {
                "p": float(key),
                "circuits": m,
                "acc": acc.mean(0).tolist(),
                "acc_se": (acc.std(0, ddof=1) / np.sqrt(m)).tolist(),
                "pred": pred.mean(0).tolist(),
                "tr_j": float(t1.mean()),
                "tr_j2": float(t2.mean()),
                "k75": k_at(shots, mean_acc),
                "k75_pred": float(np.median(shots_for_accuracy(t2, n))),
            }
        )
    return {"n": n, "shots": shots, "rows": rows}


def k_at(shots: list[int], acc: np.ndarray, target: float = 0.75) -> float | None:
    """``K`` where the mean accuracy first reaches ``target`` (log-linear in ``K``)."""
    above = np.flatnonzero(acc >= target)
    if above.size == 0:
        return None
    i = int(above[0])
    if i == 0:
        return float(shots[0])
    x0, x1 = np.log(shots[i - 1]), np.log(shots[i])
    y0, y1 = acc[i - 1], acc[i]
    return float(np.exp(x0 + (target - y0) * (x1 - x0) / (y1 - y0)))


def moment_curves(born: dict[str, Any]) -> dict[int, dict[str, np.ndarray]]:
    """Mean and s.e. of the normalised moments and ``K_75`` per ``p``, per ``N``."""
    out = {}
    for ns, v in born.items():
        n = int(ns)
        dd = 2**n - 1
        ps = sorted(v["runs"], key=float)
        cols: dict[str, list[float]] = {
            k: [] for k in ("p", "q1", "q1e", "q2", "q2e", "k75")
        }
        for p in ps:
            t1 = np.asarray(v["runs"][p]["tr_j"]) / dd
            t2 = np.asarray(v["runs"][p]["tr_j2"]) / dd
            cols["p"].append(float(p))
            cols["q1"].append(float(t1.mean()))
            cols["q1e"].append(float(t1.std(ddof=1) / np.sqrt(t1.size)))
            cols["q2"].append(float(t2.mean()))
            cols["q2e"].append(float(t2.std(ddof=1) / np.sqrt(t2.size)))
            # median over circuits of the shots needed for 75 %
            cols["k75"].append(float(np.median(shots_for_accuracy(t2 * dd, n))))
        out[n] = {k: np.asarray(x) for k, x in cols.items()}
    return out


def shot_exponent(
    born: dict[str, Any], rng: np.random.Generator, boot: int = 400
) -> dict[str, list[float]]:
    """``a_K(p) = 1 - (1/2) d log2 Tr J^2 / dN``: ``K_75 ~ 2^{a_K N}`` at fixed ``p``.

    Least-squares slope over the sizes that have the ``p`` (``N = 4, 6, 8``, and
    10 where it exists), error from a bootstrap of the circuits of each size.
    """
    ps = sorted(
        set.intersection(*(set(v["runs"]) for k, v in born.items() if k != "10")),
        key=float,
    )
    out: dict[str, list[float]] = {"p": [], "a": [], "a_se": [], "sizes": []}
    for p in ps:
        ns = [int(k) for k, v in born.items() if p in v["runs"]]
        data = [np.asarray(born[str(n)]["runs"][p]["tr_j2"]) for n in ns]
        a0 = 1 - 0.5 * np.polyfit(ns, [np.log2(x.mean()) for x in data], 1)[0]
        bs = [
            1
            - 0.5
            * np.polyfit(ns, [np.log2(rng.choice(x, x.size).mean()) for x in data], 1)[
                0
            ]
            for _ in range(boot)
        ]
        out["p"].append(float(p))
        out["a"].append(float(a0))
        out["a_se"].append(float(np.std(bs)))
        out["sizes"].append(len(ns))
    return out


def plot(
    mc: list[dict[str, Any]],
    mom: dict[int, dict[str, np.ndarray]],
    expo: dict[str, list[float]],
    path: Path,
) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.1))
    ax = axes[0]
    for s in mc:
        n = s["n"]
        i = s["shots"].index(PANEL_K)
        p = [r["p"] for r in s["rows"]]
        ax.errorbar(
            p,
            [r["acc"][i] for r in s["rows"]],
            [r["acc_se"][i] for r in s["rows"]],
            fmt="o",
            ms=4,
            color=COLORS[n],
            label=f"N = {n}",
        )
        ax.plot(p, [r["pred"][i] for r in s["rows"]], "-", lw=1, color=COLORS[n])
    ax.set_title(f"(a) K = {PANEL_K} shots")
    ax = axes[1]
    for s in mc:
        n = s["n"]
        k = 2 * 2 ** (n // 2)
        if k not in s["shots"]:
            continue
        i = s["shots"].index(k)
        p = [r["p"] for r in s["rows"]]
        ax.errorbar(
            p,
            [r["acc"][i] for r in s["rows"]],
            [r["acc_se"][i] for r in s["rows"]],
            fmt="o",
            ms=4,
            color=COLORS[n],
            label=f"N = {n}, K = {k}",
        )
        ax.plot(p, [r["pred"][i] for r in s["rows"]], "-", lw=1, color=COLORS[n])
    ax.set_title(r"(b) $K = 2\cdot 2^{N/2}$")
    for ax in axes[:2]:
        ax.axvline(P_C, color="0.6", lw=0.8, ls=":")
        ax.axhline(0.5, color="0.8", lw=0.8)
        ax.set_xlabel("p")
        ax.set_ylabel("test accuracy (pure vs mixed)")
        ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    for n, c in sorted(mom.items()):
        ax.errorbar(
            c["p"], c["q1"], c["q1e"], fmt="-", lw=1, color=COLORS[n], alpha=0.5
        )
        ax.errorbar(
            c["p"],
            c["q2"],
            c["q2e"],
            fmt="o-",
            ms=3,
            lw=1,
            color=COLORS[n],
            label=f"N = {n}",
        )
    ax.text(0.30, 0.9, r"$\mathrm{Tr}\,J/(2^N-1)$ (lines)", fontsize=8)
    ax.text(0.22, 0.03, r"$\mathrm{Tr}\,J^2/(2^N-1)$ (points)", fontsize=8)
    ax.axvline(P_C, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("p")
    ax.set_title("(c) frame moments (#407 circuits)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[3]
    for n, c in sorted(mom.items()):
        ax.plot(c["p"], c["k75"], "o-", ms=3, lw=1, color=COLORS[n], label=f"N = {n}")
    for s in mc:
        pts = [(r["p"], r["k75"]) for r in s["rows"] if r["k75"] is not None]
        if pts:
            ax.plot(*zip(*pts), "s", ms=5, mfc="white", color=COLORS[s["n"]])
    ax.text(
        0.02,
        0.97,
        "lines: equal-spread formula\nsquares: Monte Carlo",
        fontsize=8,
        transform=ax.transAxes,
        va="top",
    )
    ax.axhspan(10, 1000, color="0.92", zorder=0)
    ax.axvline(P_C, color="0.6", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("p")
    ax.set_ylabel(r"$K_{75}$ (shots for 75 %)")
    ax.set_title("(d) shot budget of the task")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[4]
    pe, ae, se, sz = (np.asarray(expo[k]) for k in ("p", "a", "a_se", "sizes"))
    for full, mfc, lab in ((True, DARK, "N = 4-10"), (False, "white", "N = 4-8")):
        sel = (sz == 4) == full
        ax.errorbar(
            pe[sel], ae[sel], se[sel], fmt="o", ms=4, color=DARK, mfc=mfc, label=lab
        )
    ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
    ax.text(0.30, 0.51, "collision bound 1/2", fontsize=8)
    ax.axvline(P_C, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("p")
    ax.set_ylabel(r"$a_K$ in $K_{75} \sim 2^{a_K N}$")
    ax.set_title("(e) shot-complexity exponent")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extract", type=Path, help="born_budget runs folder")
    parser.add_argument("--data", type=Path, default=Path("outputs/purity_recognition"))
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    moments_path = FIG / "born_moments.json"
    if a.extract is not None:
        moments_path.write_text(json.dumps(extract(a.extract)))
        print(f"wrote {moments_path}")
        return
    rng = np.random.default_rng(a.seed)
    mc = [
        mc_summary(f, rng)
        for f in sorted(a.data.glob("haar_N*.json"), key=lambda f: int(f.stem[6:]))
    ]
    mom = moment_curves(json.loads(moments_path.read_text()))
    born = json.loads(moments_path.read_text())
    expo = shot_exponent(born, rng)
    plot(mc, mom, expo, FIG / "purity_recognition.png")
    summary = {
        "monte_carlo": mc,
        "moments": {
            str(n): {k: v.tolist() for k, v in c.items()} for n, c in mom.items()
        },
        "shot_exponent": expo,
        "p_c": P_C,
    }
    (FIG / "summary.json").write_text(json.dumps(summary, indent=1))
    for p, a_, e_, z in zip(
        expo["p"], expo["a"], expo["a_se"], expo["sizes"], strict=True
    ):
        print(f"a_K(p={p:.2f}) = {a_:.3f} +- {e_:.3f} ({z} sizes)")
    for s in mc:
        print(f"N = {s['n']}")
        for r in s["rows"]:
            print(
                f"  p={r['p']:.2f} TrJ2={r['tr_j2']:.2f} "
                f"K75={r['k75']} pred={r['k75_pred']:.1f} "
                + " ".join(
                    f"K{k}:{a:.3f}/{q:.3f}"
                    for k, a, q in zip(s["shots"], r["acc"], r["pred"])
                )
            )


if __name__ == "__main__":
    main()
