# ruff: noqa: E501  (figure labels)
"""Cost figure of ``Tr J``: circuits ``C`` x records ``S``, Haar and Clifford (#465).

(a) ``N = 8``, ``p = 0.10``: the pairs ``(C, S)`` that give a relative error
``eps`` on ``E[W] = E_C[Tr J_C]``, ``C = (V_circ + V_shot / S) / eps^2`` with
the variances measured by ``run.py`` (direct ``W(m)`` and task-based
``(d + 1) X``). Dots: optimum when a new circuit costs nothing; stars: when it
costs ``kappa`` records (assumption, a hardware job), ``S* = sqrt(kappa
V_shot / V_circ)``.

(b) Classical time of one size of a finite-size-scaling analysis: 9 values
of ``p`` x ``C`` circuits x 1 record, with ``C`` set by a target on ``p_c``
or ``nu`` (``fss_budget.py``, Clifford) and the times per record of
``timing.py``. Haar ``C`` is inferred: Clifford ``C`` times the measured
ratio of the circuit-to-circuit variance of ``S_2`` (``N = 8``, ``p = 0.15``),
at least 20.

    uv run python experiments/trace_cost/cost_figure.py --runs DIR/runs \
        --timing DIR/timing.json --out DIR/cost_C_S.png [--lang fr]
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CH, CC, T1, T2 = "#257de0", "#f47230", "#191919", "#666666"
EPS, P, KAPPA, NP = 0.05, "0.10", 1e3, 9
TARGETS = ((r"$\nu$ ± 0.1", 200, 2.4, 1.0), (r"$p_c$ ± 0.005", 50, 1.4, 0.55))
TXT = {
    "en": dict(
        direct="direct W(m)", task="task-based (d+1)X",
        stab="stabilizer W (exact, $V_{shot}=0$)",
        opt0="optimum if a new circuit is free (simulation)",
        opt1="optimum if a new circuit costs $10^3$ records (chip, assumed)",
        sx="S: records per circuit (a fresh input per record)", sy="C: circuits",
        ta="(a) Pairs (C, S) giving 5 % on E[W] = $E_C$[Tr J] ($C \\propto 1/\\epsilon^2$)\n"
        "N = 8, p = 0.10 (below $p_c$), measured variances",
        tb="(b) Cost of one size N of an FSS analysis: 9 values of p × C circuits × 1 record\n"
        "C set by the target on $p_c$ or $\\nu$ (measured in Clifford, N = 16 to 128)",
        bx="N (qubits), depth T = 4N", by="classical time, 1 core (s)",
        times=("1 min", "1 h", "1 day", "1 year"), mem="Kraus > 64 GB",
        note="Times per record measured (dots); dotted: extrapolated (Haar N ≥ 14).\n"
        "Haar C inferred: $C_{Clifford}$ × {r:.2f} (variance of $S_2$ across circuits, N = 8), at least 20.",
    ),
    "fr": dict(
        direct="direct W(m)", task="par la tâche (d+1)X",
        stab="stabilisateur W (exact, $V_{shot}=0$)",
        opt0="optimum si un circuit neuf ne coûte rien (simulation)",
        opt1="optimum si un circuit neuf coûte $10^3$ records (puce, hypothèse)",
        sx="S : records par circuit (une nouvelle entrée par record)",
        sy="C : nombre de circuits",
        ta="(a) Les paires (C, S) qui donnent 5 % sur E[W] = $E_C$[Tr J] ($C \\propto 1/\\epsilon^2$)\n"
        "N = 8, p = 0.10 (sous $p_c$), variances mesurées",
        tb="(b) Coût d'une taille N d'une analyse FSS : 9 valeurs de p × C circuits × 1 record\n"
        "C fixé par l'objectif sur $p_c$ ou $\\nu$ (mesuré en Clifford, N = 16 à 128)",
        bx="N (qubits), profondeur T = 4N", by="temps de calcul, 1 cœur (s)",
        times=("1 min", "1 h", "1 jour", "1 an"), mem="Kraus > 64 Go",
        note="Temps par record mesurés (points) ; pointillés : extrapolés (Haar N ≥ 14).\n"
        "C Haar inféré : $C_{Clifford}$ × {r:.2f} (variance de $S_2$ entre circuits, N = 8), au moins 20.",
    ),
}  # fmt: skip


def components(pool: np.ndarray, truth: float) -> tuple[float, float]:
    """Relative circuit and per-record variances of a ``(circuits, records)`` pool."""
    within = float(pool.var(1, ddof=1).mean()) / truth**2
    circ = max(float(pool.mean(1).var(ddof=1)) / truth**2 - within / pool.shape[1], 0.0)
    return circ, within


def variances(runs: Path, n: int = 8, p: str = P) -> dict[str, tuple[float, ...]]:
    """``(V_circ, V_shot direct, V_shot task)`` for Haar and Clifford."""
    z = np.load(runs / f"haar_N{n}.npz")
    meta = ast.literal_eval(str(z["meta"]))
    a, d, ts = z[f"p{p}"], 2**n, meta["tasks"] * meta["shots"]
    direct = a[:, 0, ts:]
    task = (d + 1) * a[:, 1, :ts].reshape(-1, meta["tasks"], meta["shots"])[:, :, 0]
    truth = float(direct.mean())
    hc, hs = components(direct, truth)
    c = np.load(runs / f"clifford_N{n}.npz")[f"p{p}"]
    w = 2.0 ** (n - c[:, 0]) - 1
    y = (d + 1) * (2.0 ** (c[:, 1:2] - c[:, 2:]) - 1)
    return {
        "haar": (hc, hs, components(task, truth)[1]),
        "cliff": (
            float(w.var(ddof=1) / w.mean() ** 2),
            0.0,
            components(y, w.mean())[1],
        ),
    }


def s2_ratio(runs: Path, n: int = 8, p: str = "0.15") -> float:
    """Var of the circuit's one-record ``S_2``, Haar over Clifford."""
    z = np.load(runs / f"haar_N{n}.npz")
    meta = ast.literal_eval(str(z["meta"]))
    ts = meta["tasks"] * meta["shots"]
    s2 = n - np.log2(1 + np.maximum(z[f"p{p}"][:, 0, ts:], 0))
    haar = s2.mean(1).var(ddof=1) + s2.var(1, ddof=1).mean()
    cliff = np.load(runs / f"clifford_N{n}.npz")[f"p{p}"][:, 0].var(ddof=1)
    return float(haar / cliff)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--lang", choices=("en", "fr"), default="en")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tx = TXT[args.lang]
    var = variances(args.runs)
    ratio = s2_ratio(args.runs)
    tim = json.loads(args.timing.read_text())
    plt.rcParams.update(
        {"font.size": 10.5, "axes.edgecolor": T2, "xtick.color": T2,
         "ytick.color": T2, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 0.6}
    )  # fmt: skip
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6))

    s = np.logspace(0, 4, 200)
    for k in range(1, 8):
        a.plot(s, 10**k / s, color="#d9d9d9", lw=0.8, zorder=1)
        s0 = 10**k / 26
        if 1.5 <= s0 <= 7e3:
            a.text(s0, 26, f"C·S = $10^{k}$", color=T2, fontsize=8, rotation=-40,
                   ha="center", va="bottom")  # fmt: skip
    for fam, col, name in (("haar", CH, "Haar"), ("cliff", CC, "Clifford")):
        vc, vs_d, vs_t = var[fam]
        for vs, ls, lab in ((vs_d, "-", tx["direct"]), (vs_t, "--", tx["task"])):
            if fam == "cliff" and ls == "-":
                lab = tx["stab"]
            a.plot(s, (vc + vs / s) / EPS**2, ls, color=col, lw=2.2,
                   label=f"{name}, {lab}", zorder=3)  # fmt: skip
            a.plot(1, (vc + vs) / EPS**2, "o", color=col, ms=7, mec="white",
                   mew=1.2, zorder=4)  # fmt: skip
            if vs > 0:
                opt = np.sqrt(KAPPA * vs / vc)
                a.plot(opt, (vc + vs / opt) / EPS**2, "*", color=col, ms=13,
                       mec="white", mew=1, zorder=4)  # fmt: skip
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.8, 1e4)
    a.set_ylim(20, 1.2e4)
    a.set_xlabel(tx["sx"])
    a.set_ylabel(tx["sy"])
    a.set_title(tx["ta"], loc="left", fontsize=10.5, color=T1)
    h, lab = a.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", ls="", color=T2, mec="white", ms=7),
          Line2D([], [], marker="*", ls="", color=T2, mec="white", ms=12)]  # fmt: skip
    a.legend(h, [*lab, tx["opt0"], tx["opt1"]], frameon=False, fontsize=8.3,
             loc="upper right")  # fmt: skip

    def t_haar(n: int) -> tuple[float, bool]:
        if str(n) in tim["haar"]:
            return tim["haar"][str(n)], True
        t = tim["haar"]["12"]
        for m in range(14, n + 1, 2):  # 4^N memory and N^2 gates per layer
            t *= 16 * (m / (m - 2)) ** 2
        return t, False

    hn, cn = [4, 6, 8, 10, 12, 14, 16], [4, 8, 16, 32, 64, 128, 256]
    for lab, cc, lw, al in TARGETS:
        ch = max(20, round(ratio * cc))
        for xs, ts, col, c, name in (
            (hn, [t_haar(n) for n in hn], CH, ch, "Haar"),
            (cn, [(tim["cliff"][str(n)], True) for n in cn], CC, cc, "Clifford"),
        ):
            x = np.array(xs)
            y = np.array([NP * c * t for t, _ in ts])
            m = np.array([ok for _, ok in ts])
            last = int(np.flatnonzero(m).max())
            b.plot(x[: last + 1], y[: last + 1], "-", color=col, lw=lw, alpha=al,
                   label=f"{name}, {lab} (C = {c})")  # fmt: skip
            b.plot(x[last:], y[last:], ":", color=col, lw=lw, alpha=al)
            b.plot(x[m], y[m], "o", color=col, ms=3 + 1.5 * lw, mec="white", mew=1,
                   alpha=al)  # fmt: skip
    for sec, lab in zip((60, 3600, 86400, 3.15e7), tx["times"], strict=True):
        b.axhline(sec, color=T2, lw=0.8, ls=":")
        b.text(4, sec * 1.25, lab, color=T2, fontsize=8.5, ha="left")
    b.axvspan(15, 17, color="#f2f2f2", zorder=0)
    b.text(16, 1.5e8, tx["mem"], ha="center", fontsize=8, color=T2)
    b.set_ylim(4e-3, 6e8)
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(cn)
    b.set_xticklabels([str(n) for n in cn])
    b.set_xlabel(tx["bx"])
    b.set_ylabel(tx["by"])
    b.set_title(tx["tb"], loc="left", fontsize=10.5, color=T1)
    b.legend(frameon=False, fontsize=8.3, loc="lower right", bbox_to_anchor=(1, 0.12))
    b.text(0.99, 0.02, tx["note"].replace("{r:.2f}", f"{ratio:.2f}"),
           transform=b.transAxes, ha="right", va="bottom", fontsize=7.6, color=T2)  # fmt: skip
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
