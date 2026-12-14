#!/usr/bin/env python3
"""Precise map of the symmetric cluster circuit at one large size (N = 256 or 512).

Reads ``run.py`` outputs for size ``--n`` (default 256) in ``--data``
(default ``outputs/symmetric_cluster_N<n>``): ``grid`` (step 0.05), ``band``
(step 0.025 near the phase boundaries), ``cut0`` and ``cut03`` (``p_u`` = 0 and
0.3, step 0.01), all with ``T = N`` and ``2N``. Learnability objects only:

- bulk score ``R_bulk = E[2^{-Delta}]`` and edge score
  ``R_edge = E[W_LR] / 15 = E[2^{k_LR} - 1] / 15`` (``R^2(K = 1)`` up to
  constants, #407, #438) at ``T = 2N``;
- depth gains ``G_bulk = E[2^{-Delta}](2N) - (N)`` and
  ``G_edge = E[2^{k_LR - 2}](2N) - (N)``;
- their combination: weights of the three phases. Plateaus: trivial
  ``R_bulk = 1``, ``5 R_edge = 1`` (both edge bits read); SPT
  ``R_bulk = 1/4``, ``R_edge = 0`` (bulk read but the two edge bits); volume
  law both 0. Trivial ``w_t = clip(5 R_edge, 0, 1)``, SPT
  ``w_s = clip(4 (R_bulk - 5 R_edge), 0, 1 - w_t)`` (bulk learnability not
  explained by the edges), volume law ``w_v = 1 - w_t - w_s``; drawn as one
  colour mix, and as the phase of largest weight;
- one scalar, ``Phi = 5 R_edge' - 4 R_bulk`` with ``R_edge' = 5 R_edge``
  normalised to 1 in the trivial phase: +1 trivial, -1 SPT, 0 volume law
  (``Phi = R_edge' - 4 D``, ``D = R_bulk - R_edge'``: bulk learnability that
  the edges do not explain, 1/4 in the SPT phase).

Figures (``--out``, default ``figures/``): ``n<n>_maps_r.png``,
``n<n>_maps_g.png``, ``n<n>_combination.png``, ``n<n>_phi.{png,pdf}``,
``n<n>_cuts.png``, and
``n<n>_summary.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
# Phase colours: SPT, volume law, trivial
COLS = np.array([[0.40, 0.74, 0.39], [0.99, 0.55, 0.24], [0.55, 0.63, 0.80]])
PHASES = ("SPT", "volume law", "trivial")
PAPER = [(0.0, 0.355), (0.337, 0.663), (0.102, 0.3), (0.5, 0.0)]


def load(folder: Path, cut: str, n: int) -> dict[str, np.ndarray] | None:
    f = folder / f"{cut}_N{n}.npz"
    return dict(np.load(f)) if f.exists() else None


def quantities(d: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """Means and standard errors of the scores, gains and phase weights."""
    depths = list(d["depths"])
    j1, j2 = depths.index(n), depths.index(2 * n)
    k = d["k"].astype(float)
    dl = d["delta"].astype(float)
    per = {
        "r_bulk": 2.0 ** -dl[:, :, j2],
        "r_edge": (2.0 ** k[:, :, j2, 2] - 1) / 15,
        "g_bulk": 2.0 ** -dl[:, :, j2] - 2.0 ** -dl[:, :, j1],
        "g_edge": 2.0 ** (k[:, :, j2, 2] - 2) - 2.0 ** (k[:, :, j1, 2] - 2),
    }
    s = len(dl)
    out: dict[str, np.ndarray] = {"p_u": d["p_u"], "p_s": d["p_s"]}
    for key, x in per.items():
        out[key] = x.mean(0)
        out[key + "_err"] = x.std(0, ddof=1) / np.sqrt(s)
    wt = np.clip(5 * out["r_edge"], 0, 1)
    ws = np.clip(4 * (out["r_bulk"] - 5 * out["r_edge"]), 0, 1 - wt)
    out["w"] = np.stack([ws, 1 - wt - ws, wt], axis=1)  # SPT, volume law, trivial
    out["phase"] = np.argmax(out["w"], axis=1)
    phi = 5 * (5 * per["r_edge"]) - 4 * per["r_bulk"]  # +1 trivial, -1 SPT, 0 volume
    out["phi"] = phi.mean(0)
    out["phi_err"] = phi.std(0, ddof=1) / np.sqrt(s)
    return out


def merge(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def frame(ax: Any, title: str) -> None:
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=0.7)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("$p_s$")
    ax.set_ylabel("$p_u$")
    ax.text(0.97, 0.9, "$p_t = 1 - p_u - p_s$", ha="right", fontsize=9)
    ax.set_title(title, fontsize=10.5)


def heat(fig: Any, ax: Any, q: dict[str, np.ndarray], key: str, title: str,
         cmap: str, vmin: float, vmax: float) -> None:  # fmt: skip
    tri = mtri.Triangulation(q["p_s"], q["p_u"])
    pc = ax.tripcolor(tri, q[key], shading="gouraud", cmap=cmap, vmin=vmin,
                      vmax=vmax, rasterized=True)  # fmt: skip
    ax.plot(q["p_s"], q["p_u"], ",", color="w", alpha=0.4)
    fig.colorbar(pc, ax=ax, shrink=0.8)
    frame(ax, title)


def maps(q: dict[str, np.ndarray], out: Path, n: int, info: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    heat(fig, axes[0], q, "r_bulk", r"bulk $R^2(K{=}1) \propto E[2^{-\Delta}]$",
         "viridis", 0, 1)  # fmt: skip
    heat(fig, axes[1], q, "r_edge", r"edge $R^2_{LR}(K{=}1) \propto E[W_{LR}]/15$",
         "magma", 0, 0.2)  # fmt: skip
    fig.suptitle(f"One-shot scores at N = {n}, T = 2N ({info})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"n{n}_maps_r.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"n{n}_maps_r.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    gmax = float(np.nanmax([q["g_bulk"].max(), q["g_edge"].max()]))
    heat(fig, axes[0], q, "g_bulk", r"bulk gain $G$ (N $\to$ 2N)", "inferno", 0, gmax)
    heat(fig, axes[1], q, "g_edge", r"edge gain $G$ (N $\to$ 2N)", "inferno", 0, gmax)
    fig.suptitle(f"Depth gains at N = {n} ({info})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"n{n}_maps_g.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"n{n}_maps_g.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    tri = mtri.Triangulation(q["p_s"], q["p_u"])
    pc = ax.tripcolor(tri, q["phi"], shading="gouraud", cmap="RdBu_r", vmin=-1,
                      vmax=1, rasterized=True)  # fmt: skip
    cb = fig.colorbar(pc, ax=ax, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["-1 SPT", "0 volume law", "+1 trivial"])
    frame(ax, rf"$\Phi = 5 R^2_{{edge}} - 4 R^2_{{bulk}}$, N = {n}, T = 2N")
    fig.tight_layout()
    fig.savefig(out / f"n{n}_phi.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"n{n}_phi.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    rgb = np.clip(q["w"] @ COLS, 0, 1)
    tri = mtri.Triangulation(q["p_s"], q["p_u"])
    axes[0].scatter(q["p_s"], q["p_u"], c=rgb, s=34, marker="s", lw=0)
    frame(axes[0], "combination: colour = phase weights (mixed near transitions)")
    axes[1].scatter(q["p_s"], q["p_u"], c=COLS[q["phase"]], s=34, marker="s", lw=0)
    g = np.maximum(q["g_bulk"], q["g_edge"])
    if len(g) > 3:
        axes[1].tricontour(tri, g, levels=[0.05, 0.15], colors=["#b2182b", "#67001f"],
                           linewidths=[0.8, 1.2])  # fmt: skip
    pp = np.array(PAPER)
    axes[1].plot(pp[:, 0], pp[:, 1], "^", mfc="white", mec="k", ms=6)
    frame(axes[1], r"phase of largest weight; contours: max $G$ = 0.05, 0.15")
    handles: list[Any] = [Patch(color=COLS[i], label=PHASES[i]) for i in range(3)]
    handles.append(plt.Line2D([], [], marker="^", mfc="white", mec="k", ls="none",
                              label="Lavasani et al. 2021"))  # fmt: skip
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
               frameon=False)  # fmt: skip
    fig.suptitle(rf"Phases from $R_{{bulk}}$ and $R_{{edge}}$ at N = {n} ({info})",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / f"n{n}_combination.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"n{n}_combination.pdf", bbox_inches="tight")
    plt.close(fig)


def cuts(cs: dict[str, dict[str, np.ndarray]], out: Path, n: int) -> None:
    fig, axes = plt.subplots(3, len(cs), figsize=(6.2 * len(cs), 10), squeeze=False)
    for col, (name, q) in enumerate(cs.items()):
        x = q["p_s"]
        a, b, c = axes[:, col]
        a.errorbar(x, q["r_bulk"], q["r_bulk_err"], fmt="o-", ms=2.5, lw=0.9,
                   color="#1b7837", label=r"bulk $R^2$")  # fmt: skip
        a.errorbar(x, 5 * q["r_edge"], 5 * q["r_edge_err"], fmt="s-", ms=2.5,
                   lw=0.9, color="#2166ac", label=r"edge $R^2_{LR}$ × 5")  # fmt: skip
        a.axhline(0.25, color="0.6", lw=0.6, ls=":")
        a.set_ylabel("score at $T = 2N$")
        a.set_title(rf"$p_u = {name}$, N = {n}", fontsize=11)
        a.legend(fontsize=8)
        b.errorbar(x, q["g_bulk"], q["g_bulk_err"], fmt="o-", ms=2.5, lw=0.9,
                   color="#b2182b", label="bulk $G$")  # fmt: skip
        b.errorbar(x, q["g_edge"], q["g_edge_err"], fmt="s-", ms=2.5, lw=0.9,
                   color="#762a83", label="edge $G$")  # fmt: skip
        b.set_ylabel(r"gain $G$ (N $\to$ 2N)")
        b.legend(fontsize=8)
        c.errorbar(x, q["phi"], q["phi_err"], fmt="o-", ms=2.5, lw=0.9,
                   color="k")  # fmt: skip
        for v, lab in [(1, "trivial"), (0, "volume law"), (-1, "SPT")]:
            c.axhline(v, color=COLS[PHASES.index(lab)], lw=1.2, ls=":")
            c.text(x.max(), v + 0.04, lab, ha="right", fontsize=8)
        c.set_ylim(-1.15, 1.2)
        c.set_ylabel(r"$\Phi = 5 R^2_{edge} - 4 R^2_{bulk}$ (normalised)")
        c.set_xlabel("$p_s$")
        for ax in (a, b, c):
            for ps, pu in PAPER:
                if abs(pu - float(name)) < 1e-6:
                    ax.axvline(ps, color="k", lw=0.6, ls="--")
    fig.suptitle("Cuts at fixed $p_u$: scores, gains and their combination "
                 "(dashed: Lavasani et al. 2021)", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / f"n{n}_cuts.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"n{n}_cuts.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    n = a.n
    if a.data is None:
        a.data = Path(f"outputs/symmetric_cluster_N{n}")
    summary: dict[str, Any] = {"N": n}
    parts, info = [], []
    for cut, label in [
        ("grid", "step 0.05"),
        ("band", "step 0.025 near boundaries"),
        ("band2", "step 0.0125 near boundaries"),
        ("fill", "step 0.025 elsewhere"),
    ]:
        d = load(a.data, cut, n)
        if d is not None:
            parts.append(quantities(d, n))
            info.append(f"{label}: {len(d['k'])} circuits")
    if parts:
        q = merge(parts)
        maps(q, a.out, n, "; ".join(info))
        summary["map_points"] = int(len(q["p_u"]))
    cs = {}
    for cut, name in [("cut0", "0"), ("cut03", "0.3")]:
        d = load(a.data, cut, n)
        if d is not None:
            cs[name] = quantities(d, n)
            summary[f"{cut}_circuits"] = int(len(d["k"]))
    if cs:
        cuts(cs, a.out, n)
        for name, q in cs.items():
            g = np.maximum(q["g_bulk"], q["g_edge"])
            summary[f"cut_pu{name}"] = {
                "p_s_max_G_bulk": float(q["p_s"][np.argmax(q["g_bulk"])]),
                "p_s_max_G_edge": float(q["p_s"][np.argmax(q["g_edge"])]),
                "p_s_max_G": float(q["p_s"][np.argmax(g)]),
                "phase_changes": [
                    [
                        float(q["p_s"][i]),
                        PHASES[q["phase"][i - 1]],
                        PHASES[q["phase"][i]],
                    ]
                    for i in range(1, len(q["phase"]))
                    if q["phase"][i] != q["phase"][i - 1]
                ],  # fmt: skip
            }
    (a.out / f"n{n}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
