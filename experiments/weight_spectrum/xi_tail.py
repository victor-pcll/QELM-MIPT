#!/usr/bin/env python3
"""Fit-free correlation length xi(p) from the tail of rho(ell) (#392).

``lengths.py`` fits ``ln(ell^2 rho) = c - ell / xi`` in a window chosen by
the noise, which works only for ``p_c < p < 0.5``. Here ``xi`` comes from a
moment of the tail, with one rule at every ``p`` and ``N``:

1. ``rho(ell)`` from the interval ranks, mean over circuits, then over the
   pairs ``(ell, ell + 1)`` (brickwork zigzag); pair centres ``ell_j = 1.5,
   3.5, ...`` up to ``N // 2``;
2. ``w_j = ell_j^2 rho_j`` on the tail ``ell_j >= ELL_0`` (lengths 3 and up);
3. ``m = sum_j (ell_j - ell_first) w_j / sum_j w_j``, the mean distance into
   the tail;
4. ``xi = 2 / ln(1 + 2 / m)``: if ``w`` decays as ``exp(-ell / xi)`` on a
   grid of step 2, the mean distance is exactly ``2 / (exp(2 / xi) - 1)``.

So ``xi`` equals the ``xi`` of the ansatz ``rho ~ ell^-2 exp(-ell / xi)``
without choosing a window. Below ``p_c`` there is no cutoff and ``xi`` is set
by the box (about ``0.27 N``), so ``xi / N`` falls from a constant to 0 and
the curves of different ``N`` cross at ``p_c``. ``xi`` is drawn where the tail
weight ``sum_j w_j`` is above three standard errors; at ``p = 1`` the tail is
exactly empty (``xi = 0``). Errors: bootstrap over circuits.

For small ``N`` (Haar, ``N <= 10``) there are at most two pairs beyond
``ell = 3``; panel (c) uses the same rule without the pair average (step 1,
``xi = 1 / ln(1 + 1 / m)``) and compares Haar and Clifford at equal ``N``.

Writes ``figures/xi_tail.png``, ``figures/xi_tail_simple.png`` (Clifford
N = 64 to 512 only, inset ``xi / N``) and ``figures/xi_tail.json``.

    uv run python experiments/weight_spectrum/xi_tail.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from QELM.evaluation.weight_spectrum import length_density  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "figures"
P_C = {"clifford": 0.1606, "haar": 0.168}  # Delta at T = 4N (#385)
RATIO = 4
ELL_0 = 3  # first length of the tail
N_BOOT = 300
MAX_REL = 0.3  # points with a bootstrap error above 30 % are not drawn
STYLE: dict[str, Any] = {"ms": 3.2, "lw": 1.1, "elinewidth": 0.8, "capsize": 0}


def load(model: str) -> dict[int, dict[float, np.ndarray]]:
    """``{N: {p: rho}}``, ``rho`` per circuit for ``ell = 1 .. N // 2``."""
    out: dict[int, dict[float, np.ndarray]] = {}
    for path in RUNS.glob(f"intervals_{model}_N*.json"):
        d = json.loads(path.read_text())
        n = d["n"]
        out[n] = {
            row["p"]: length_density(np.array(row[f"K_T{RATIO}N"]))[:, 1 : n // 2 + 1]
            for row in d["per_p"]
        }
    return dict(sorted(out.items()))


def grid(rho: np.ndarray, paired: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """``(ell, rho per circuit on the grid, step)``."""
    ell = np.arange(1, rho.shape[1] + 1, dtype=float)
    if not paired:
        return ell, rho, 1.0
    m = rho.shape[1] // 2
    r = 0.5 * (rho[:, 0 : 2 * m : 2] + rho[:, 1 : 2 * m : 2])
    return np.arange(m) * 2 + 1.5, r, 2.0


def xi_tail(ell: np.ndarray, r: np.ndarray, step: float) -> float:
    """``xi`` from the mean distance into the tail of ``ell^2 r``."""
    s = ell >= ELL_0
    w = ell[s] ** 2 * r[s]
    tot = w.sum()
    if tot <= 0 or s.sum() < 2:
        return float("nan")
    m = ((ell[s] - ell[s][0]) * w).sum() / tot
    if m <= 0:
        return 0.0
    return float(step / np.log1p(step / m))


def curve(per_p: dict[float, np.ndarray], paired: bool,
          gen: np.random.Generator) -> dict[str, list]:  # fmt: skip
    out: dict[str, list] = {"p": [], "xi": [], "err": [], "detected": []}
    for p in sorted(per_p):
        ell, r, step = grid(per_p[p], paired)
        tail = (ell**2 * r)[:, ell >= ELL_0].sum(axis=1)
        detected = bool(tail.mean() > 3 * tail.std(ddof=1) / np.sqrt(len(tail)))
        idx = gen.integers(len(r), size=(N_BOOT, len(r)))
        boot = [xi_tail(ell, r[i].mean(axis=0), step) for i in idx]
        out["p"].append(p)
        out["xi"].append(xi_tail(ell, r.mean(axis=0), step) if detected else
                         float("nan"))  # fmt: skip
        out["err"].append(float(np.nanstd(boot)))
        out["detected"].append(detected)
    return out


def crossings(curves: dict[int, dict]) -> list[dict[str, Any]]:
    """Last ``p < 0.4`` where ``xi / N`` of consecutive sizes cross.

    Below ``p_c`` the curves are flat and noise makes extra crossings; the
    last one (largest ``p``) is where the area-law drop separates them.
    """
    out = []
    ns = sorted(curves)
    for n1, n2 in zip(ns[:-1], ns[1:], strict=True):
        c1, c2 = curves[n1], curves[n2]
        common = [p for p in c1["p"] if p in c2["p"] and 0.05 <= p <= 0.4]
        y = [c2["xi"][c2["p"].index(p)] / n2 - c1["xi"][c1["p"].index(p)] / n1
             for p in common]  # fmt: skip
        for j in reversed(range(len(common) - 1)):
            if y[j] > 0 >= y[j + 1]:
                t = y[j] / (y[j] - y[j + 1])
                pc = common[j] + t * (common[j + 1] - common[j])
                out.append({"N": [n1, n2], "p": pc})
                break
    return out


def simple_figure(
    big: dict[int, dict], sizes: tuple[int, ...] = (64, 128, 256, 512)
) -> None:
    """``xi_tail_simple.png``: Clifford ``xi(p)``, inset ``xi / N`` near p_c."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.5, 0.95, len(sizes))]
    ins = ax.inset_axes((0.5, 0.5, 0.46, 0.45))
    for n, col in zip(sizes, cols, strict=True):
        cv = big[n]
        p, x, e = np.array(cv["p"]), np.array(cv["xi"]), np.array(cv["err"])
        ok = np.isfinite(x) & (e < MAX_REL * x)
        ax.errorbar(p[ok], x[ok], e[ok], marker="o", color=col, label=f"N = {n}",
                    **STYLE)  # fmt: skip
        sel = ok & (p >= 0.1) & (p <= 0.3)
        ins.errorbar(p[sel], x[sel] / n, e[sel] / n, marker="o", color=col,
                     ms=2.5, lw=1, elinewidth=0.6, capsize=0)  # fmt: skip
    pc = P_C["clifford"]
    for a in (ax, ins):
        a.axvline(pc, color="0.4", ls="--", lw=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 250)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.set_xlabel("measurement rate $p$", fontsize=11)
    ax.set_ylabel(r"correlation length $\xi$ (sites)", fontsize=11)
    ax.text(pc + 0.01, 0.36, f"$p_c$ = {pc}", fontsize=9, color="0.3")
    ax.legend(fontsize=9.5, frameon=False, loc="lower left")
    ins.set_xlim(0.1, 0.3)
    ins.set_ylim(0, 0.32)
    ins.set_title(r"$\xi / N$", fontsize=10)
    ins.tick_params(labelsize=8)
    ax.set_title("Clifford, no final readout, T = 4N: correlation length from "
                 r"$\rho(\ell)$", fontsize=11)  # fmt: skip
    fig.text(0.5, -0.02, r"$\xi = 2/\ln(1 + 2/m)$, $m$ = mean distance into the "
             r"tail $\ell \geq 3$ of $\ell^2\rho(\ell)$, $\ell \leq N/2$ "
             r"(exact if $\rho \propto \ell^{-2}e^{-\ell/\xi}$); $\xi = 0$ at "
             "p = 1", ha="center", fontsize=8.5, color="0.35")  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "xi_tail_simple.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    gen = np.random.default_rng(0)
    cl = load("clifford")
    ha = load("haar")
    big = {n: curve(d, True, gen) for n, d in cl.items() if n >= 16}
    # N >= 8: at least two lengths (3 and 4) in the tail
    small_c = {n: curve(d, False, gen) for n, d in cl.items() if 8 <= n <= 12}
    small_h = {n: curve(d, False, gen) for n, d in ha.items() if n >= 8}
    summary: dict[str, Any] = {
        "definition": "xi = 2 / ln(1 + 2 / m), m = mean distance into the tail "
        f"ell >= {ELL_0} of ell^2 rho (pair-averaged); small N: step 1",
        "T": f"{RATIO}N", "clifford": big, "clifford_small": small_c,
        "haar_small": small_h, "crossings": crossings(big),
    }  # fmt: skip
    fit = json.loads((OUT / "lengths.json").read_text())["xi_curve"]["main"]["256"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))
    a, b, c = axes
    cols = [plt.get_cmap("Blues")(v) for v in np.linspace(0.4, 0.95, len(big))]
    for (n, cv), col in zip(big.items(), cols, strict=True):
        p, x, e = np.array(cv["p"]), np.array(cv["xi"]), np.array(cv["err"])
        ok = np.isfinite(x) & (e < MAX_REL * x)
        a.errorbar(p[ok], x[ok], e[ok], marker="o", color=col, label=f"N = {n}",
                   **STYLE)  # fmt: skip
        b.errorbar(p[ok], x[ok] / n, e[ok] / n, marker="o", color=col,
                   label=f"N = {n}", **STYLE)  # fmt: skip
    fp = sorted(fit, key=float)
    a.plot([float(q) for q in fp], [fit[q]["xi"] for q in fp], "s", mfc="none",
           mec="#cb181d", ms=4.5, label="window fit (lengths.py), N = 256")  # fmt: skip
    a.plot([1.0], [0.0], alpha=0)
    for ax in (a, b):
        ax.axvline(P_C["clifford"], color="0.4", ls="--", lw=0.9)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.set_xlabel("measurement rate $p$", fontsize=11)
    a.set_yscale("log")
    a.set_ylim(0.3, 250)
    a.set_ylabel(r"$\xi$ (sites)", fontsize=11)
    a.set_title(r"(a) Clifford: $\xi(p)$ from the tail $\ell \geq 3$", fontsize=11)
    a.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    a.text(0.98, 0.62, "drawn while the tail is above 3 standard errors\n"
           "and the error is below 30 %; at p = 1 the tail is\n"
           "empty ($\\xi = 0$)", transform=a.transAxes, ha="right",
           fontsize=8.5, color="0.35")  # fmt: skip
    b.set_ylabel(r"$\xi / N$", fontsize=11)
    b.set_ylim(0, 0.35)
    b.set_title(r"(b) Clifford: $\xi / N$ (crossing at $p_c$)", fontsize=11)
    b.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    ins = b.inset_axes((0.47, 0.3, 0.33, 0.4))
    for (n, cv), col in zip(big.items(), cols, strict=True):
        if n < 64:
            continue
        p, x = np.array(cv["p"]), np.array(cv["xi"])
        sel = (p >= 0.12) & (p <= 0.2)
        ins.plot(p[sel], x[sel] / n, "o-", ms=2.5, lw=1, color=col)
    ins.axvline(P_C["clifford"], color="0.4", ls="--", lw=0.8)
    ins.set_xlim(0.12, 0.2)
    ins.tick_params(labelsize=7.5)
    ins.set_title("N = 64, 128, 256", fontsize=8)
    b.text(P_C["clifford"] + 0.01, 0.01, f"$p_c$ = {P_C['clifford']}",
           fontsize=9, color="0.3")  # fmt: skip
    for model, cvs, cmap, mk in (("clifford", small_c, "Blues", "o"),
                                 ("haar", small_h, "Greens", "s")):  # fmt: skip
        cc = [plt.get_cmap(cmap)(v) for v in np.linspace(0.5, 0.95, max(len(cvs), 1))]
        for (n, cv), col in zip(cvs.items(), cc, strict=True):
            p, x, e = np.array(cv["p"]), np.array(cv["xi"]), np.array(cv["err"])
            ok = np.isfinite(x) & (e < MAX_REL * x)
            c.errorbar(p[ok], x[ok], e[ok], marker=mk, color=col,
                       label=f"{model.capitalize()} N = {n}", **STYLE)  # fmt: skip
    c.axvline(P_C["haar"], color="g", ls="--", lw=0.8)
    c.axvline(P_C["clifford"], color="0.4", ls="--", lw=0.8)
    c.set_xlim(0, 1)
    c.set_xticks(np.linspace(0, 1, 11))
    c.set_xlabel("measurement rate $p$", fontsize=11)
    c.set_ylabel(r"$\xi$ (sites), step-1 rule, $\ell = 3 \ldots N/2$", fontsize=11)
    c.set_title("(c) Haar vs Clifford at equal small N (no pair average)", fontsize=11)
    c.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    fig.suptitle(r"No final readout, T = 4N: $\xi = 2/\ln(1 + 2/m)$, $m$ = mean "
                 r"distance into the tail $\ell \geq 3$ of $\ell^2\rho(\ell)$, "
                 r"$\ell \leq N/2$ (exact for $\rho \propto \ell^{-2}e^{-\ell/\xi}$)",
                 fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "xi_tail.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (OUT / "xi_tail.json").write_text(json.dumps(summary, indent=1))
    simple_figure(big)
    print(summary["crossings"])


if __name__ == "__main__":
    main()
