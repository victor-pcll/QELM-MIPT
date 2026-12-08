#!/usr/bin/env python3
"""Figures of the black-box one-shot training check (issue #442).

Reads ``<out>/<gate>_<inputs>_N<N>.json`` written by ``run.py`` and draws, in
``E[2^-Delta] = (1 + E[W]) / d`` units (``1/d``: nothing learned):

- ``convergence_<tag>.png``: score of the trained readouts against ``S`` for
  a few ``p``, both depths, with the exact value of the same circuits;
- ``scaling_<tag>.png``: relative deficit ``1 - R^2_bb / R^2_exact`` of the
  one-hot readout against ``S / (d^2 2^{H_2})``, all ``p``;
- ``depth_gain_<tag>.png``: ``E[2^-Delta]`` at ``T = 2N, 4N`` and the depth
  gain ``G`` against ``p``: exact, one-hot readout, pair estimate, parities;
- ``summary.json``: the numbers of the figures.

Example::

    uv run python experiments/blackbox_k1/analyse.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from QELM.utils.plots.style import apply_style, style_axes


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    runs = data["runs"]
    cfg = data["config"]
    n = cfg["n"]
    d = 2**n
    ps = sorted({r["p"] for r in runs})
    sizes = 2 ** np.arange(cfg["s_min"], cfg["s_max"] + 1)

    def units(r2: np.ndarray) -> np.ndarray:
        return (1.0 + np.asarray(r2) * (d + 1) ** 2 * (d - 1)) / d

    out: dict = {"n": n, "d": d, "ps": ps, "sizes": sizes, "cfg": cfg, "by_p": {}}
    for p in ps:
        rs = [r for r in runs if r["p"] == p]
        exact = np.array([r["exact_r2"] for r in rs])  # (C, 2)
        # Readout scores: per circuit, best lambda of the leave-one-out R^2.
        oh = np.nanmax(
            np.array([r["onehot"] for r in rs], dtype=float), axis=-1
        )  # (C, S, 2)
        pair = np.array([r["pair"] for r in rs])
        par = {
            k: np.nanmax(np.array([r["parity"][k] for r in rs], dtype=float), axis=-1)
            for k in rs[0]["parity"]
        }
        out["by_p"][p] = {
            "circuits": len(rs),
            "exact": units(exact),
            "exact_r2": exact,
            "onehot": units(oh),
            "onehot_r2": oh,
            "pair": units(pair),
            "parity": {k: units(v) for k, v in par.items()},
            "collision": np.array([r["collision"] for r in rs]),
            "entropy": np.array([r["entropy"] for r in rs]),
            "singletons": np.array([r["singletons"] for r in rs]),
        }
    return out


def mean_se(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    m = np.mean(x, axis=axis)
    se = np.std(x, axis=axis, ddof=1) / np.sqrt(x.shape[axis])
    return m, se


def convergence(data: dict, tag: str, out: Path, show_p: list[float]) -> None:
    n, sizes = data["n"], data["sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    cmap = plt.get_cmap("viridis")
    ps = [p for p in show_p if p in data["by_p"]]
    for ti, ax in enumerate(axes):
        for j, p in enumerate(ps):
            b = data["by_p"][p]
            col = cmap(j / max(len(ps) - 1, 1) * 0.9)
            m, se = mean_se(b["onehot"][:, :, ti])
            ax.errorbar(sizes, m, se, color=col, marker="o", ms=4, label=f"p = {p:.2f}")
            m, _ = mean_se(b["pair"][:, :, ti])
            ax.plot(sizes, m, color=col, ls=":", lw=1.2)
            for k, v in b["parity"].items():
                m, _ = mean_se(v[:, :, ti])
                ax.plot(sizes, m, color=col, ls="--" if k == "1" else "-.", lw=1)
            e, ee = mean_se(b["exact"][:, ti])
            ax.axhspan(e - ee, e + ee, color=col, alpha=0.25, lw=0)
        ax.axhline(1 / data["d"], color="0.5", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("training states S (one shot each)")
        ax.set_title(f"T = {2 * (ti + 1)}N")
    axes[0].set_ylabel(r"$E[2^{-\Delta}]$ units of the score")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        f"N = {n}: one-hot readout (dots), pair estimate (dotted), "
        "parities k=1 (dashed), k=2 (dash-dot); band: exact",
        fontsize=10,
    )
    style_axes(axes)
    fig.tight_layout()
    fig.savefig(out / f"convergence_{tag}.png", dpi=200)
    plt.close(fig)


def scaling(data: dict, tag: str, out: Path) -> dict:
    d, sizes = data["d"], data["sizes"]
    fig, ax = plt.subplots(figsize=(6, 4.3))
    cmap = plt.get_cmap("viridis")
    s_star = {}
    for j, p in enumerate(data["ps"]):
        b = data["by_p"][p]
        for ti, mk in ((0, "o"), (1, "s")):
            ex = b["exact_r2"][:, ti].mean()
            if ex <= 0:
                continue
            got = b["onehot_r2"][:, :, ti].mean(axis=0)
            h2 = b["collision"][:, ti].mean()
            x = sizes / (d * d * 2.0**h2)
            deficit = 1 - got / ex
            ax.plot(
                x, deficit, marker=mk, ms=3, lw=0.8, color=cmap(j / len(data["ps"]))
            )
            ok = np.flatnonzero(deficit < 0.1)
            s_star[f"{p:.2f}_T{2 * (ti + 1)}N"] = {
                "H2": float(h2),
                "S_star": float(sizes[ok[0]]) if ok.size else None,
            }
    ax.set_xscale("log")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axhline(0.1, color="0.5", lw=0.8, ls=":")
    ax.set_ylim(-0.3, 1.1)
    ax.set_xlabel(r"$S / (d^2\, 2^{H_2(m)})$")
    ax.set_ylabel(r"$1 - R^2_{\rm one-hot} / R^2_{\rm exact}$")
    ax.set_title(
        f"N = {data['n']}, all p (light: large p); o: T=2N, s: T=4N", fontsize=10
    )
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / f"scaling_{tag}.png", dpi=200)
    plt.close(fig)
    return s_star


def depth_gain(data: dict, tag: str, out: Path, size_index: int = -1) -> dict:
    ps = np.array(data["ps"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    series = {"exact": "black", "onehot": "C0", "pair": "C1"}
    summary: dict = {}
    keys = list(series) + [f"parity{k}" for k in data["by_p"][ps[0]]["parity"]]
    colors = {**series, "parity1": "C2", "parity2": "C3"}
    for key in keys:
        r = []
        g = []
        for p in ps:
            b = data["by_p"][p]
            if key == "exact":
                v = b["exact"]
            elif key.startswith("parity"):
                v = b["parity"][key[6:]][:, size_index]
            else:
                v = b[key][:, size_index]
            r.append(mean_se(v))
            g.append(mean_se(v[:, 1] - v[:, 0]))
        rm = np.array([x[0] for x in r])
        gm = np.array([x[0] for x in g])
        ge = np.array([x[1] for x in g])
        c = colors[key]
        axes[0].plot(ps, rm[:, 0], color=c, ls="--", marker="o", ms=3, mfc="none")
        axes[0].plot(ps, rm[:, 1], color=c, ls="-", marker="o", ms=3, label=key)
        axes[1].errorbar(ps, gm, ge, color=c, marker="o", ms=4, label=key)
        summary[key] = {
            "p": ps.tolist(),
            "T2N": rm[:, 0].tolist(),
            "T4N": rm[:, 1].tolist(),
            "G": gm.tolist(),
            "G_se": ge.tolist(),
            "p_peak": float(ps[np.argmax(gm)]),
        }
    s = data["sizes"][size_index]
    axes[0].set_ylabel(r"$E[2^{-\Delta}]$ units; dashed T=2N, solid T=4N")
    axes[1].set_ylabel(r"depth gain $G = $ score(4N) $-$ score(2N)")
    for ax in axes:
        ax.set_xlabel("p")
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle(
        f"N = {data['n']}, S = 2^{int(np.log2(s))} one-shot training states",
        fontsize=10,
    )
    style_axes(axes)
    fig.tight_layout()
    fig.savefig(out / f"depth_gain_{tag}.png", dpi=200)
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("outputs/blackbox_k1"))
    args = ap.parse_args()
    apply_style()
    summary = {}
    for path in sorted(args.out.glob("*_N*.json")):
        tag = path.stem
        data = load(path)
        convergence(data, tag, args.out, [0.08, 0.16, 0.24, 0.32])
        summary[tag] = {
            "circuits_per_p": {
                f"{p:.2f}": data["by_p"][p]["circuits"] for p in data["ps"]
            },
            "s_star": scaling(data, tag, args.out),
            "depth_gain": depth_gain(data, tag, args.out),
        }
        print(f"{tag}: figures written")
    scaling_all(args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


def scaling_all(out: Path) -> None:
    """Deficit of the one-hot readout of every Haar size on one axis."""
    files = sorted(out.glob("haar_haar_N*.json"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6, 4.3))
    for path, color in zip(files, ["C0", "C3", "C2", "C1"], strict=False):
        data = load(path)
        d, sizes = data["d"], data["sizes"]
        for p in data["ps"]:
            b = data["by_p"][p]
            for ti, mk in ((0, "o"), (1, "s")):
                ex = b["exact_r2"][:, ti].mean()
                if ex <= 0:
                    continue
                got = b["onehot_r2"][:, :, ti].mean(axis=0)
                x = sizes / (d * d * 2.0 ** b["collision"][:, ti].mean())
                ax.plot(
                    x, 1 - got / ex, marker=mk, ms=3, lw=0.6, color=color, alpha=0.8
                )
        ax.plot([], [], color=color, marker="o", label=f"N = {data['n']}")
    ax.set_xscale("log")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axhline(0.1, color="0.5", lw=0.8, ls=":")
    ax.set_ylim(-0.3, 1.1)
    ax.set_xlabel(r"$S / (d^2\, 2^{H_2(m)})$")
    ax.set_ylabel(r"$1 - R^2_{\rm one-hot} / R^2_{\rm exact}$")
    ax.legend(frameon=False)
    ax.set_title("Haar, all p; o: T=2N, s: T=4N", fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "scaling_haar_all.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
