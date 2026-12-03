#!/usr/bin/env python3
"""Figure of #402: readout of range r against sum_{ell <= r} rho(ell).

Reads ``runs/clifford_N<N>.json`` (from ``run.py``) and writes
``figures/range_readout.png`` and ``figures/summary.json``.

    uv run python experiments/range_readout/figure.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "figures"
P_C = 0.1606
STYLE: dict[str, Any] = {"ms": 3.6, "lw": 1.3, "elinewidth": 0.8, "capsize": 0}
P_SHOW = (0.05, 0.16, 0.30, 0.90)
P_COLORS = ("#2a6fdb", "#c2185b", "#e08a00", "#2e7d32")


def load() -> dict[int, dict[str, Any]]:
    """``{N: {"ranges", "p", "read", "pred", "input", "cN"}}``, per circuit / N."""
    out: dict[int, dict[str, Any]] = {}
    for path in sorted(RUNS.glob("clifford_N*.json")):
        d = json.loads(path.read_text())
        n = int(d["meta"]["N"])
        ranges = np.array(d["meta"]["ranges"])
        ps = sorted(d["runs"], key=float)
        out[n] = {
            "ranges": ranges,
            "p": np.array([float(p) for p in ps]),
            # (p, circuit, r) arrays, divided by N; prediction and input at ``ranges``.
            "read": [np.array([r["readout"] for r in d["runs"][p]]) / n for p in ps],
            "pred": [
                np.array([r["predicted"] for r in d["runs"][p]])[:, ranges.clip(max=n)]
                / n
                for p in ps
            ],  # fmt: skip
            "input": [
                np.array([r["input"] for r in d["runs"][p]])[:, ranges.clip(max=n)] / n
                for p in ps
            ],  # fmt: skip
        }
    return out


def effective_range(
    target: float, r: np.ndarray, cum: np.ndarray, total: float
) -> float:
    """Smallest ``r`` where the prediction ``cum(r)`` reaches ``target`` (linear).

    ``nan`` when the target is above ``cum(N / 2)`` or the group is (nearly)
    empty (``dim G / N < 0.05``).
    """
    if total < 0.05:
        return float("nan")
    above = np.flatnonzero(cum >= target - 1e-9)
    if above.size == 0:
        return float("nan")
    j = int(above[0])
    if j == 0:
        return float(r[0] * target / cum[0])
    x0, x1, y0, y1 = r[j - 1], r[j], cum[j - 1], cum[j]
    return float(x0 + (x1 - x0) * (target - y0) / (y1 - y0))


def mean_sem(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


def main() -> None:
    data = load()
    sizes = sorted(data)
    big = sizes[-1]
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    size_cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.45, 0.95, len(sizes))]

    # (a) profiles at the largest N.
    ax = axes[0]
    d = data[big]
    sel = d["ranges"] <= big // 2
    r = d["ranges"][sel]
    for p, col in zip(P_SHOW, P_COLORS, strict=True):
        i = int(np.argmin(np.abs(d["p"] - p)))
        m, s = mean_sem(d["read"][i][:, sel])
        ax.errorbar(r, m, s, fmt="o-", color=col, label=f"p = {d['p'][i]:.2f}", **STYLE)
        ax.plot(r, d["pred"][i][:, sel].mean(axis=0), "--", color=col, lw=1.3)
    ax.plot([], [], "k-o", ms=3.6, lw=1.3, label=r"readout: $\dim G_r / N$")
    ax.plot([], [], "k--", lw=1.3, label=r"prediction: $\sum_{\ell \leq r} \rho(\ell)$")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("range r (sites)")
    ax.set_ylabel(r"$c(r) = \log_2[1 + (4^N - 1) R^2_{flat}(r)] / N$")
    ax.set_title(f"(a) Clifford, N = {big}, T = 4N")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8.5, loc="lower right")

    # (b) gap readout - prediction at r = 1 and r = N/4, against p.
    ax = axes[1]
    for n, col in zip(sizes, size_cols, strict=True):
        d = data[n]
        for r_val, fmt in ((1, "o-"), (n // 4, "s--")):
            j = int(np.flatnonzero(d["ranges"] == r_val)[0])
            gap = [d["read"][i][:, j] - d["pred"][i][:, j] for i in range(len(d["p"]))]
            m = np.array([g.mean() for g in gap])
            s = np.array([g.std(ddof=1) / np.sqrt(g.size) for g in gap])
            lab = f"N = {n}, r = {'1' if r_val == 1 else 'N/4'}"
            ax.errorbar(d["p"], m, s, fmt=fmt, color=col, label=lab, **STYLE)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(P_C, color="0.6", ls=":", lw=1)
    ax.set_xlabel("p")
    ax.set_ylabel(r"$\dim G_r / N - \sum_{\ell \leq r} \rho(\ell)$")
    ax.set_title("(b) readout minus prediction")
    ax.legend(fontsize=8, ncol=2)

    # (c) effective input range read by a record window of r sites.
    ax = axes[2]
    for n, col in zip(sizes, size_cols, strict=True):
        d = data[n]
        j = int(np.flatnonzero(d["ranges"] == 1)[0])
        r_eff = []
        for i in range(len(d["p"])):
            cum = d["pred"][i].mean(axis=0)  # at d["ranges"]
            target = d["read"][i][:, j].mean()
            rr = d["ranges"][d["ranges"] <= n // 2]
            cc = cum[: rr.size]
            r_eff.append(effective_range(target, rr, cc, d["read"][i][:, -1].mean()))
        ax.plot(
            d["p"], np.array(r_eff), "o-", color=col, label=f"N = {n}", ms=3.6, lw=1.3
        )
    ax.axvline(P_C, color="0.6", ls=":", lw=1)
    ax.axhline(1, color="0.5", lw=0.8)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("p")
    ax.set_ylabel(r"$r_{eff}$: $\sum_{\ell \leq r_{eff}} \rho = \dim G_1 / N$")
    ax.set_title("(c) input range read by one-site windows")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT / "range_readout.png", dpi=300, bbox_inches="tight")

    summary: dict[str, Any] = {}
    for n in sizes:
        d = data[n]
        sel = d["ranges"] <= n // 4
        summary[str(n)] = {
            "ranges": d["ranges"].tolist(),
            "p": d["p"].tolist(),
            "readout_mean": [a.mean(axis=0).tolist() for a in d["read"]],
            "readout_sem": [
                (a.std(axis=0, ddof=1) / np.sqrt(len(a))).tolist() for a in d["read"]
            ],
            "predicted_mean": [a.mean(axis=0).tolist() for a in d["pred"]],
            "input_mean": [a.mean(axis=0).tolist() for a in d["input"]],
            "max_abs_input_minus_predicted_r_le_N4": float(
                max(
                    np.abs(a[:, sel] - b[:, sel]).max()
                    for a, b in zip(d["input"], d["pred"], strict=True)
                )
                * n
            ),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
