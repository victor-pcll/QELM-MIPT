"""Figures and crossing table of the QELM classification sweep (issue #426).

Reads ``<data>/<task>_N<N>.jsonl`` (``run.py``), averages each metric over
circuits (error = standard error over circuits) and

- draws the accuracy against ``p``: one row per task kind, one column per
  shot budget ``K``, one curve per size (``accuracy_order<o>.png``);
- looks for crossings of neighbouring sizes on their common ``p`` values. A
  crossing is *resolved* when the difference of the two curves is below
  ``-2`` combined standard errors at one ``p`` and above ``+2`` at a larger
  ``p`` (or the reverse), the criterion of ``experiments/qelm_verdict``, using
  only the ``p`` with at least ``MIN_CIRCUITS`` circuits in both sizes. With
  several dozen panels, a few such crossings are expected by chance: a
  crossing is only meaningful if it is seen for every pair of sizes at the
  same ``p``;
- writes ``summary.json`` (means, errors, crossings).
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROWS = (
    ("mnist-angle", "class", "MNIST 3/5, angle encoding"),
    ("mnist-amplitude", "class", "MNIST 3/5, amplitude encoding"),
    ("basis", "local", r"basis states, local $b_i$"),
    ("basis", "pair", r"basis states, $b_i \oplus b_{i+N/2}$"),
    ("basis", "half", "basis states, parity of N/2 sites"),
    ("basis", "parity", "basis states, parity of all N"),
)
MIN_CIRCUITS = 4
METRICS = ("accuracy", "score", "r2", "train_accuracy")


def load(data: Path) -> dict[tuple, dict[str, list[float]]]:
    """``{(task, kind, order, K, N, p): {metric: [value per circuit]}}``."""
    out: dict[tuple, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for path in sorted(data.glob("*.jsonl")):
        if path.name.startswith("fisher_z"):
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            for x in r["results"]:
                key = (
                    r["task"],
                    x.get("kind", "class"),
                    x["order"],
                    x["shots"],
                    r["n"],
                    round(r["p"], 4),
                )
                for m in METRICS:
                    out[key][m].append(x[m])
    return out


def curves(
    data: dict, task: str, kind: str, order: int, k: int, metric: str = "accuracy"
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """``{N: (p, mean, s.e., circuits)}`` of one panel."""
    out = {}
    sizes = sorted({key[4] for key in data if key[:4] == (task, kind, order, k)})
    for n in sizes:
        ps = sorted({key[5] for key in data if key[:5] == (task, kind, order, k, n)})
        vals = [np.asarray(data[(task, kind, order, k, n, p)][metric]) for p in ps]
        out[n] = (
            np.array(ps),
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


def resolved_crossing(
    p: np.ndarray, ya: np.ndarray, ea: np.ndarray, yb: np.ndarray, eb: np.ndarray
) -> dict | None:
    """Resolved crossing of two curves on the same ``p`` (``None`` if there is none)."""
    z = (ya - yb) / np.sqrt(ea**2 + eb**2 + 1e-30)
    neg, pos = np.where(z < -2)[0], np.where(z > 2)[0]
    for first, second in ((neg, pos), (pos, neg)):
        if len(first) and len(second) and first.min() < second.max():
            i = int(first.min())
            j = int(second[second > i].min())
            i = int(first[first < j].max())
            d = ya - yb
            zeros = [
                float(p[q] - d[q] * (p[q + 1] - p[q]) / (d[q + 1] - d[q]))
                for q in range(i, j)
                if d[q] * d[q + 1] < 0
            ]
            return {
                "p_low": float(p[i]),
                "p_high": float(p[j]),
                "p_star": float(np.median(zeros)) if zeros else None,
                "small_above_first": bool(z[i] > 0),
            }
    return None


def crossing_table(data: dict) -> list[dict]:
    """Every neighbouring-size crossing test, for every panel."""
    rows = []
    keys = sorted({key[:4] for key in data})
    for task, kind, order, k in keys:
        c = curves(data, task, kind, order, k)
        sizes = sorted(c)
        for a, b in zip(sizes, sizes[1:], strict=False):
            pa, ya, ea, ca = c[a]
            pb, yb, eb, cb = c[b]
            # Only p values with at least MIN_CIRCUITS circuits in both sizes.
            common = np.intersect1d(pa[ca >= MIN_CIRCUITS], pb[cb >= MIN_CIRCUITS])
            if len(common) < 3:
                continue
            ia = np.searchsorted(pa, common)
            ib = np.searchsorted(pb, common)
            z = (ya[ia] - yb[ib]) / np.sqrt(ea[ia] ** 2 + eb[ib] ** 2 + 1e-30)
            rows.append(
                {
                    "task": task,
                    "kind": kind,
                    "order": order,
                    "shots": k,
                    "sizes": [a, b],
                    "resolved": resolved_crossing(
                        common, ya[ia], ea[ia], yb[ib], eb[ib]
                    ),
                    "mean_diff_small_minus_large": float(np.mean(ya[ia] - yb[ib])),
                    "z_min": float(np.min(z)),
                    "z_max": float(np.max(z)),
                }
            )
    return rows


def plot_accuracy(data: dict, order: int, out: Path, metric: str = "accuracy") -> None:
    """One row per task kind, one column per ``K``."""
    rows = [r for r in ROWS if any(key[:3] == (r[0], r[1], order) for key in data)]
    shots = sorted({key[3] for key in data})
    if not rows:
        return
    fig, axes = plt.subplots(
        len(rows),
        len(shots),
        figsize=(3.3 * len(shots), 2.5 * len(rows)),
        squeeze=False,
        sharex=True,
    )
    all_sizes = sorted({key[4] for key in data})
    cmap = plt.get_cmap("Blues")
    color = dict(
        zip(all_sizes, cmap(np.linspace(0.38, 0.95, len(all_sizes))), strict=True)
    )
    for i, (task, kind, title) in enumerate(rows):
        for j, k in enumerate(shots):
            ax = axes[i, j]
            for n, (p, y, e, _) in curves(data, task, kind, order, k, metric).items():
                ax.errorbar(
                    p,
                    y,
                    e,
                    fmt="o-",
                    ms=3.2,
                    lw=0.9,
                    elinewidth=0.8,
                    capsize=0,
                    color=color[n],
                    label=f"N = {n}",
                )
            if metric in ("accuracy", "train_accuracy"):
                ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
            ax.axvspan(0.165, 0.172, color="0.6", alpha=0.35, lw=0)
            if i == 0:
                ax.set_title(f"K = {k} shots per input", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{title}\n{metric.replace('_', ' ')}", fontsize=8.5)
            if i == len(rows) - 1:
                ax.set_xlabel("p")
    seen: dict[str, object] = {}
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(lab, h)
    labels = sorted(seen, key=lambda lab: int(lab.split("=")[1]))
    fig.legend(
        [seen[lab] for lab in labels],
        labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.8,
        labelspacing=0.9,
    )
    fig.suptitle(
        f"QELM readout of a monitored Haar brickwork (T = 4N, no final readout): "
        f"test {metric.replace('_', ' ')}, record parities of order <= {order}. "
        r"Grey band: $p_c$ of the shot-starved learnability (#407)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_fisher(data: Path) -> dict[tuple[str, int, float], list[float]]:
    """``{(kind, N, p): [J_aa per circuit]}`` from ``fisher_z.py``.

    Kind ``w<k>`` is the mean over the ``Z`` strings of weight ``k``.
    """
    out: dict[tuple[str, int, float], list[float]] = collections.defaultdict(list)
    for path in sorted(data.glob("fisher_z_N*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (r["n"], round(r["p"], 4))
            for kind, v in r["kinds"].items():
                out[(kind, *key)].append(v)
            for w, v in enumerate(r["by_weight"], start=1):
                out[(f"w{w}", *key)].append(v)
    return out


def fisher_curves(
    fisher: dict, kind: str
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """``{N: (p, Y, s.e., circuits)}`` with ``Y = (2^N + 1) J_aa``."""
    out = {}
    for n in sorted({k[1] for k in fisher if k[0] == kind}):
        ps = sorted({k[2] for k in fisher if k[:2] == (kind, n)})
        vals = [(2**n + 1) * np.asarray(fisher[(kind, n, p)]) for p in ps]
        out[n] = (
            np.array(ps),
            np.array([v.mean() for v in vals]),
            np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in vals]),
            np.array([len(v) for v in vals]),
        )
    return out


FISHER_PANELS = (
    ("local", r"local $Z_i$ (weight 1)"),
    ("pair", r"$Z_i Z_{i+N/2}$ (weight 2)"),
    ("half", r"$Z$ on N/2 neighbours"),
    ("parity", r"parity $Z^{\otimes N}$ (weight N)"),
)


def plot_fisher(fisher: dict, out: Path) -> list[dict]:
    """Normalised per-shot Fisher information of each label kind against ``p``."""
    sizes = sorted({k[1] for k in fisher})
    cmap = plt.get_cmap("Blues")
    color = dict(zip(sizes, cmap(np.linspace(0.38, 0.95, len(sizes))), strict=True))
    fig, axes = plt.subplots(1, len(FISHER_PANELS), figsize=(16.5, 3.9))
    table = []
    for ax, (kind, title) in zip(axes, FISHER_PANELS, strict=True):
        c = fisher_curves(fisher, kind)
        for n, (p, y, e, _) in c.items():
            ax.errorbar(
                p,
                y,
                e,
                fmt="o-",
                ms=3.2,
                lw=0.9,
                elinewidth=0.8,
                capsize=0,
                color=color[n],
                label=f"N = {n}",
            )
        ax.axvspan(0.165, 0.172, color="0.6", alpha=0.35, lw=0)
        ax.set_yscale("log")
        ax.set_xlabel("p")
        ax.set_title(title, fontsize=10)
        ns = sorted(c)
        for a, b in zip(ns, ns[1:], strict=False):
            pa, ya, ea, ca = c[a]
            pb, yb, eb, cb = c[b]
            common = np.intersect1d(pa[ca >= MIN_CIRCUITS], pb[cb >= MIN_CIRCUITS])
            if len(common) < 3:
                continue
            ia, ib = np.searchsorted(pa, common), np.searchsorted(pb, common)
            table.append(
                {
                    "kind": kind,
                    "sizes": [a, b],
                    "resolved": resolved_crossing(
                        common, ya[ia], ea[ia], yb[ib], eb[ib]
                    ),
                    "ratio_large_over_small": (yb[ib] / ya[ia]).tolist(),
                    "p": common.tolist(),
                }
            )
    axes[0].set_ylabel(r"$(2^N + 1)\, J_{aa}$  (1 for a Haar-random pure record)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.8,
        labelspacing=0.9,
    )
    fig.suptitle(
        r"Per-shot Fisher information $J_{aa}=E_m[\mathrm{Tr}(e_m Z_a)^2]$ of the "
        "basis-state labels, monitored Haar brickwork, T = 4N, no final readout. "
        r"Grey band: $p_c$ of the direction-averaged learnability (#407)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return table


def plot_ideal(data: dict, fisher: dict, out: Path, shots: int = 64) -> dict:
    """Measured accuracy of the global labels against the ideal ``Phi(sqrt(K J_aa))``.

    ``Phi(sqrt(K J_aa))`` is the small-signal accuracy of the best linear
    readout of the whole record (the log-likelihood ratio summed over the
    ``K`` shots); the QELM readout uses parities of at most two record bits.
    """
    from scipy.stats import norm

    kinds = (
        ("pair", r"$b_i \oplus b_{i+N/2}$"),
        ("half", "parity of N/2 sites"),
        ("parity", "parity of all N"),
    )
    sizes = sorted({k[1] for k in fisher} & {k[4] for k in data if k[0] == "basis"})
    cmap = plt.get_cmap("Blues")
    color = dict(zip(sizes, cmap(np.linspace(0.45, 0.95, len(sizes))), strict=True))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    record: dict = {}
    for ax, (kind, title) in zip(axes, kinds, strict=True):
        f = fisher_curves(fisher, kind)
        for n in sizes:
            if n not in f or f[n][3].min() < MIN_CIRCUITS:
                continue
            p, y, e, _ = f[n]
            ideal = norm.cdf(np.sqrt(shots * y / (2**n + 1)))
            ax.plot(
                p,
                ideal,
                "--",
                color=color[n],
                lw=1.2,
                label=rf"N = {n}, ideal $\Phi(\sqrt{{K J_{{aa}}}})$",
            )
            record.setdefault(kind, {})[str(n)] = {
                "p": p.tolist(),
                "ideal": ideal.tolist(),
            }
            for order, mk in ((1, "o"), (2, "s")):
                c = curves(data, "basis", kind, order, shots).get(n)
                if c is None:
                    continue
                ax.errorbar(
                    c[0],
                    c[1],
                    c[2],
                    fmt=mk + "-",
                    ms=3.2,
                    lw=0.9,
                    elinewidth=0.8,
                    capsize=0,
                    color=color[n],
                    mfc="white" if order == 2 else color[n],
                    label=f"N = {n}, QELM readout, order {order}",
                )
                record[kind][str(n)][f"order{order}"] = c[1].tolist()
        ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
        ax.set_title(f"{title}, K = {shots}", fontsize=10)
        ax.set_xlabel("p")
    axes[0].set_ylabel("test accuracy")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.8,
        labelspacing=0.9,
    )
    fig.suptitle(
        "Global labels of the basis-state control: what the record holds "
        "(ideal linear readout of the whole record, from the exact $J_{aa}$) "
        "and what the QELM readout gets",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="outputs/qelm_classification")
    ap.add_argument("--out", default="experiments/qelm_classification/figures")
    a = ap.parse_args()
    data = load(Path(a.data))  # classification runs; fisher_z files are skipped
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    orders = sorted({key[2] for key in data})
    for order in orders:
        plot_accuracy(data, order, out / f"accuracy_order{order}.png")
        plot_accuracy(data, order, out / f"score_order{order}.png", metric="score")
    table = crossing_table(data)
    fisher = load_fisher(Path(a.data))
    fisher_table = plot_fisher(fisher, out / "fisher_z.png") if fisher else []
    ideal = plot_ideal(data, fisher, out / "ideal_vs_readout.png") if fisher else {}
    summary = {
        "panels": [
            {
                "task": t,
                "kind": kd,
                "order": o,
                "shots": k,
                "curves": {
                    str(n): {
                        "p": c[0].tolist(),
                        "accuracy": c[1].tolist(),
                        "se": c[2].tolist(),
                        "circuits": c[3].tolist(),
                    }
                    for n, c in curves(data, t, kd, o, k).items()
                },
            }
            for t, kd, o, k in sorted({key[:4] for key in data})
        ],
        "crossings": table,
        "fisher_z": {
            kind: {
                str(n): {
                    "p": c[0].tolist(),
                    "Y": c[1].tolist(),
                    "se": c[2].tolist(),
                    "circuits": c[3].tolist(),
                }
                for n, c in fisher_curves(fisher, kind).items()
            }
            for kind in [k for k, _ in FISHER_PANELS] + [f"w{w}" for w in range(1, 13)]
            if any(key[0] == kind for key in fisher)
        },
        "fisher_crossings": fisher_table,
        "ideal_vs_readout_K64": ideal,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for r in table + fisher_table:
        if r["resolved"]:
            print(
                r.get("task", "fisher"),
                r["kind"],
                r.get("order"),
                r.get("shots"),
                r["sizes"],
                r["resolved"],
            )
    print(f"{sum(1 for r in table if r['resolved'])} resolved of {len(table)} tests")


if __name__ == "__main__":
    main()
