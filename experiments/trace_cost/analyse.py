"""Analysis and figures of the ``Tr J`` cost runs (issue #465).

    uv run python experiments/trace_cost/analyse.py --runs DIR --out DIR

Reads ``haar_N*.npz`` and ``clifford_N*.npz`` of ``run.py`` and writes
``summary.json`` and four figures. Notation: ``W = 2^(N - S_2) - 1`` per record,
``Tr J = E[W]`` per circuit; every relative variance is divided by
``(Tr J)^2`` of the same circuit (Haar shot/task levels) or by ``E[W]^2``
(circuit level, task-based estimator).
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from QELM.evaluation import trace_cost as tc

DESIGNS = {  # name -> (tasks n, shots k) as functions of S
    "1 task x S shots": lambda s: (1, s),
    "sqrt(S) tasks x sqrt(S) shots": lambda s: (
        int(round(np.sqrt(s))),
        int(round(np.sqrt(s))),
    ),
    "S tasks x 1 shot": lambda s: (s, 1),
}
# Above this (d - 1) / Tr J, 32 tasks cannot see the rare large X: the sample
# variance of the task-based estimator is not reliable.
MAX_INV_ETA = 32.0
COLORS = {
    "1 task x S shots": "#c0392b",
    "sqrt(S) tasks x sqrt(S) shots": "#8e44ad",
    "S tasks x 1 shot": "#2471a3",
}


def load(path: Path) -> tuple[dict[str, Any], dict[float, np.ndarray]]:
    z = np.load(path)
    meta = ast.literal_eval(str(z["meta"]))
    return meta, {float(p): z[f"p{p:.2f}"] for p in z["p"]}


def haar_point(arr: np.ndarray, meta: dict[str, Any], n: int) -> dict[str, Any]:
    """Variance components and design errors of one ``(N, p)``."""
    tasks, shots = meta["tasks"], meta["shots"]
    ts = tasks * shots
    w = arr[:, 0, :ts].reshape(-1, tasks, shots)
    y = tc.task_estimator_scale(n) * arr[:, 1, :ts].reshape(-1, tasks, shots)
    wm = arr[:, 0, ts:]
    truth = wm.mean(axis=1)
    truth_var = wm.var(axis=1, ddof=1) / wm.shape[1]
    cw = [tc.components(c) for c in w]
    cy = [tc.components(c) for c in y]
    t2 = truth**2
    out: dict[str, Any] = {
        "circuits": int(w.shape[0]),
        "mean_W": float(truth.mean()),
        "mean_W_se": float(truth.std(ddof=1) / np.sqrt(truth.size)),
        "W_over_dm1": float(truth.mean() / (2**n - 1)),
        # per-circuit relative variances, averaged over circuits
        "rel_shot": float(np.mean([c.v_shot for c in cw] / t2)),
        "rel_task": float(max(np.mean([c.v_task for c in cw] / t2), 0.0)),
        "rel_task_se": float(
            np.std([c.v_task for c in cw] / t2, ddof=1) / np.sqrt(len(cw))
        ),
        "rel_one_record": float(np.mean(wm.var(axis=1, ddof=1) / t2)),
        "rel_circ": float(
            max(truth.var(ddof=1) - truth_var.mean(), 0.0) / truth.mean() ** 2
        ),
        "rel_task_estimator": float(np.mean([c.v_shot + c.v_task for c in cy] / t2)),
        "task_estimator_mean_ratio": float(
            np.mean([c.mean for c in cy]) / truth.mean()
        ),
        "inv_eta": float(np.mean((2**n - 1) / truth)),
    }
    # Empirical relative MSE of each design against the independent truth.
    designs: dict[str, Any] = {}
    for name, f in DESIGNS.items():
        rows = []
        for s in (1, 2, 4, 8, 16, 32):
            nt, k = f(s)
            if nt * k != s or nt > tasks or k > shots:
                continue
            reps = tasks // nt
            err = []
            model = []
            for ci in range(w.shape[0]):
                for g in range(reps):
                    blk = g % (shots // k)
                    est = w[ci, g * nt : (g + 1) * nt, blk * k : (blk + 1) * k].mean()
                    err.append(((est - truth[ci]) ** 2 - truth_var[ci]) / t2[ci])
                model.append(
                    float(tc.design_variance(cw[ci].v_shot, cw[ci].v_task, nt, k))
                    / t2[ci]
                )
            e = np.array(err)
            rows.append(
                {
                    "S": s,
                    "tasks": nt,
                    "shots": k,
                    "rel_mse": float(e.mean()),
                    "rel_mse_se": float(e.std(ddof=1) / np.sqrt(e.size)),
                    "model": float(np.mean(model)),
                }
            )
        designs[name] = rows
    out["designs"] = designs
    return out


def haar_long_point(arr: np.ndarray) -> dict[str, Any]:
    """Designs measured on the independent ``haar-long`` records."""
    w_long = arr[:, :-2, :]
    w_one = arr[:, -2, :]
    w_mix = arr[:, -1, :]
    shots = arr.shape[2]
    truth = w_mix.mean(axis=1)
    truth_var = w_mix.var(axis=1, ddof=1) / shots
    t2 = truth**2
    comp = [tc.components(c) for c in w_long]
    v_shot = np.array([c.v_shot for c in comp])
    v_task = np.array([c.v_task for c in comp])
    sizes = [2**j for j in range(int(np.log2(shots)) + 1)]
    one_task, s_tasks = [], []
    for s in sizes:
        est = w_long[:, :, :s].mean(axis=2)  # (circuits, tasks)
        e = ((est - truth[:, None]) ** 2 - truth_var[:, None]) / t2[:, None]
        one_task.append(
            {
                "S": s,
                "rel_mse": float(e.mean()),
                "rel_mse_se": float(e.std(ddof=1) / np.sqrt(e.size)),
                "model": float(np.mean((v_shot / s + v_task) / t2)),
            }
        )
        est2 = w_one[:, : (shots // s) * s].reshape(w_one.shape[0], -1, s).mean(axis=2)
        e2 = ((est2 - truth[:, None]) ** 2 - truth_var[:, None]) / t2[:, None]
        s_tasks.append(
            {
                "S": s,
                "rel_mse": float(e2.mean()),
                "rel_mse_se": float(e2.std(ddof=1) / np.sqrt(e2.size)),
                "model": float(np.mean((v_shot + v_task) / s / t2)),
            }
        )
    rel_shot = float(np.mean(v_shot / t2))
    rel_task = float(max(np.mean(v_task / t2), 0.0))
    return {
        "circuits": int(arr.shape[0]),
        "rel_shot": rel_shot,
        "rel_task": rel_task,
        "rel_task_se": float(np.std(v_task / t2, ddof=1) / np.sqrt(arr.shape[0])),
        "crossover_S": rel_shot / rel_task if rel_task > 0 else float("inf"),
        "designs": {"1 task x S shots": one_task, "S tasks x 1 shot": s_tasks},
    }


def clifford_point(arr: np.ndarray, n: int) -> dict[str, Any]:
    delta = arr[:, 0].astype(float)
    r0 = arr[:, 1]
    rpsi = arr[:, 2:]
    w = 2.0 ** (n - delta) - 1.0
    y = tc.task_estimator_scale(n) * tc.clifford_x(r0[:, None], rpsi)
    mean_w = float(w.mean())
    ok = w > 0
    out = {
        "circuits": int(w.size),
        "mean_W": mean_w,
        "mean_W_se": float(w.std(ddof=1) / np.sqrt(w.size)),
        "W_over_dm1": mean_w / (2**n - 1),
        "mean_S2": float(delta.mean()),
        "rel_shot": 0.0,
        "rel_task": 0.0,
        "rel_circ": float(w.var(ddof=1) / mean_w**2) if mean_w > 0 else float("nan"),
        "rel_task_estimator": float(np.mean(y[ok].var(axis=1, ddof=1) / w[ok] ** 2)),
        "inv_eta": float(np.mean((2**n - 1) / w[ok])),
        "task_estimator_mean_ratio": float(y.mean() / mean_w)
        if mean_w > 0
        else float("nan"),
        "frac_circuits_W0": float(np.mean(w == 0)),
    }
    return out


def style(ax: plt.Axes) -> None:
    ax.tick_params(direction="in", which="both", top=True, right=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
    summary: dict[str, Any] = {"haar": {}, "clifford": {}, "haar_long": {}}
    for path in sorted((a.runs / "long").glob("haar-long_N*.npz")):
        n = int(path.stem.split("N")[1])
        _, data = load(path)
        summary["haar_long"][n] = {
            f"{p:.2f}": haar_long_point(v) for p, v in data.items()
        }
    for path in sorted(a.runs.glob("haar_N*.npz")):
        n = int(path.stem.split("N")[1])
        meta, data = load(path)
        summary["haar"][n] = {
            f"{p:.2f}": haar_point(v, meta, n) for p, v in data.items()
        }
    for path in sorted(a.runs.glob("clifford_N*.npz")):
        n = int(path.stem.split("N")[1])
        _, data = load(path)
        summary["clifford"][n] = {
            f"{p:.2f}": clifford_point(v, n) for p, v in data.items()
        }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))

    haar_ns = sorted(summary["haar"])
    cl_ns = sorted(summary["clifford"])
    cmap = plt.get_cmap("viridis")

    # Figure 1: designs at fixed budget S (Haar, one circuit), long runs.
    long_ns = sorted(summary["haar_long"])
    ps = ["0.10", "0.20", "0.30"]
    if long_ns:
        fig, axes = plt.subplots(
            len(long_ns),
            len(ps),
            figsize=(4.0 * len(ps), 3.3 * len(long_ns)),
            squeeze=False,
            sharex=True,
        )
        for i, n in enumerate(long_ns):
            for j, p in enumerate(ps):
                ax = axes[i][j]
                pt = summary["haar_long"][n].get(p)
                if pt is None:
                    ax.axis("off")
                    continue
                for name, rows in pt["designs"].items():
                    sz = np.array([r["S"] for r in rows])
                    pos = [
                        r for r in rows if r["rel_mse"] > 0
                    ]  # others: 0 within noise
                    ax.errorbar(
                        [r["S"] for r in pos],
                        [r["rel_mse"] for r in pos],
                        [r["rel_mse_se"] for r in pos],
                        fmt="o",
                        ms=4,
                        color=COLORS[name],
                        label=name,
                    )
                    ax.plot(
                        sz, [r["model"] for r in rows], "-", lw=1.2, color=COLORS[name]
                    )
                if pt["rel_task"] > 0:
                    ax.axhline(
                        pt["rel_task"], color=COLORS["1 task x S shots"], ls=":", lw=1
                    )
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.set_title(f"Haar, N = {n}, p = {p}")
                if i == len(long_ns) - 1:
                    ax.set_xlabel("budget S (records)")
                if j == 0:
                    ax.set_ylabel(r"relative error$^2$ of Tr $J_S$")
                style(ax)
        axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
        fig.text(
            0.5,
            -0.01,
            "points: measured (independent replicates, reference from "
            "Born(I/d) records); lines: V_shot/(n k) + V_task/n; dotted: floor V_task",
            ha="center",
            fontsize=8,
        )
        fig.tight_layout()
        fig.savefig(a.out / "designs_haar.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 2: variance components vs p.
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    labels = [
        ("rel_shot", "shot to shot (same task)"),
        ("rel_task", "task to task (open: 2-sigma upper bound)"),
        ("rel_circ", "circuit to circuit"),
    ]
    for ax, (key, title) in zip(axes[:3], labels, strict=True):
        for i, n in enumerate(haar_ns):
            color = cmap(i / max(len(haar_ns), 1))
            if key == "rel_task":
                # The 32 x 16 grids do not resolve V_task beyond N = 4: use the
                # long runs (a few tasks of 512-1024 shots), with errors.
                pts = summary["haar_long"].get(n, {})
                good = [
                    p for p in pts if pts[p]["rel_task"] > 2 * pts[p]["rel_task_se"]
                ]
                ax.errorbar(
                    [float(p) for p in good],
                    [pts[p]["rel_task"] for p in good],
                    [pts[p]["rel_task_se"] for p in good],
                    fmt="o-",
                    color=color,
                    label=f"N = {n}",
                )
                up = [p for p in pts if p not in good]
                ax.plot(
                    [float(p) for p in up],
                    [
                        max(pts[p]["rel_task"], 0) + 2 * pts[p]["rel_task_se"]
                        for p in up
                    ],
                    "v",
                    color=color,
                    mfc="white",
                )
                continue
            pts = summary["haar"][n]
            vals = [pts[p][key] if pts[p][key] > 0 else np.nan for p in pts]
            ax.plot([float(p) for p in pts], vals, "o-", color=color, label=f"N = {n}")
        ax.set_title(f"Haar: {title}")
        ax.set_yscale("log")
        ax.set_xlabel("p")
        style(ax)
    axes[0].set_ylabel(r"Var / (Tr J)$^2$")
    axes[0].legend(frameon=False, fontsize=9)
    ax = axes[3]
    for i, n in enumerate(cl_ns):
        pts = summary["clifford"][n]
        ax.plot(
            [float(p) for p in pts],
            [pts[p]["rel_circ"] or np.nan for p in pts],
            "s-",
            color=plt.get_cmap("plasma")(i / max(len(cl_ns), 1)),
            label=f"N = {n}",
        )
    ax.set_title("Clifford: circuit to circuit\n(shot and task: exactly 0)")
    ax.set_yscale("log")
    ax.set_xlabel("p")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    for ax in axes:
        ax.axvline(0.16, color="0.6", lw=0.8, ls="--")
    fig.tight_layout()
    fig.savefig(a.out / "variance_levels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: task-based estimator, relative variance of one sample.
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    xs_all = []
    for i, n in enumerate(haar_ns):
        pts = summary["haar"][n]
        x = [pts[p]["inv_eta"] for p in pts]
        xs_all += x
        ax.plot(
            x,
            [pts[p]["rel_task_estimator"] for p in pts],
            "o",
            ms=6,
            color=cmap(i / max(len(haar_ns), 1)),
            label=f"Haar N = {n}",
        )
        ax.plot(
            x,
            [pts[p]["rel_one_record"] for p in pts],
            "o",
            ms=5,
            mfc="white",
            color=cmap(i / max(len(haar_ns), 1)),
        )
    bad_x, bad_y = [], []
    for i, n in enumerate(cl_ns):
        pts = summary["clifford"][n]
        good = [p for p in pts if pts[p]["inv_eta"] <= MAX_INV_ETA]
        bad_x += [pts[p]["inv_eta"] for p in pts if p not in good]
        bad_y += [max(pts[p]["rel_task_estimator"], 1.0) for p in pts if p not in good]
        x = [pts[p]["inv_eta"] for p in good]
        xs_all += x
        ax.plot(
            x,
            [pts[p]["rel_task_estimator"] for p in good],
            "s",
            ms=5,
            color=plt.get_cmap("plasma")(i / max(len(cl_ns), 1)),
            label=f"Clifford N = {n}",
        )
    if bad_x:
        ax.plot(
            bad_x,
            bad_y,
            "x",
            color="0.5",
            ms=6,
            label="under-sampled (2^S2 > 32 tasks)",
        )
        xs_all += bad_x
    grid = np.logspace(0, np.log10(max(xs_all) * 1.5), 50)
    ax.plot(grid, grid + 1, "k-", lw=1, label="(d - 1)/Tr J + 1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"(d - 1) / Tr J  $\approx 2^{S_2}$")
    ax.set_ylabel(r"Var(one sample) / (Tr J)$^2$")
    ax.set_title("filled: task-based (d+1) X;  open: direct W (Haar)", fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(a.out / "estimators.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: samples for a 1 % relative error on E[W] (the MIPT signal).
    eps = 0.01
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    for i, n in enumerate(haar_ns):
        pts = summary["haar"][n]
        x = [float(p) for p in pts]
        # one task, one shot per circuit: Var = V_circ + E[V_task + V_shot]
        tot = [pts[p]["rel_circ"] + pts[p]["rel_one_record"] * 1.0 for p in pts]
        ax.plot(
            x,
            tc.samples_for_precision(np.array(tot), eps),
            "o-",
            color=cmap(i / max(len(haar_ns), 1)),
            label=f"Haar N = {n}",
        )
    for i, n in enumerate(cl_ns):
        pts = summary["clifford"][n]
        x = [float(p) for p in pts]
        ax.plot(
            x,
            tc.samples_for_precision(
                np.array([pts[p]["rel_circ"] or np.nan for p in pts]), eps
            ),
            "s--",
            color=plt.get_cmap("plasma")(i / max(len(cl_ns), 1)),
            label=f"Clifford N = {n}",
        )
    ax.set_yscale("log")
    ax.set_xlabel("p")
    ax.set_ylabel("circuits for 1 % on E[W]\n(1 task x 1 shot each)")
    ax.axvline(0.16, color="0.6", lw=0.8, ls="--")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(a.out / "budget_circuits.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
