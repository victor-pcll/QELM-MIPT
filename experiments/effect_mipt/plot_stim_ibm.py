"""Figure 9 of the effect_mipt README (#469). Paths point to local outputs."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#257de0", "#f47230", "#00b894"]
T1, T2 = "#191919", "#666666"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": T2,
        "axes.labelcolor": T1,
        "xtick.color": T2,
        "ytick.color": T2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
    }
)
d = json.load(open("/tmp/fig/stim_data.json"))
fz = {n: json.load(open(f"/tmp/runs/fez_n{n}.json")) for n in (4, 6)}
fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))

a = ax[0, 0]
P = np.array(d["pairs"])
rng = np.random.default_rng(0)
for i, n in enumerate((8, 16, 24)):
    s = P[P[:, 0] == n]
    jit = rng.uniform(-0.18, 0.18, len(s))
    a.scatter(
        s[:, 2] + jit,
        s[:, 3] + jit,
        s=30,
        color=C[i],
        edgecolor="white",
        linewidth=1,
        label=f"N = {n}",
        zorder=3,
    )
a.plot([0, 24], [0, 24], color=T2, lw=1, ls="--", zorder=2)
a.set_xlabel("k, dense_weight_bits (projet, sans ancilla)")
a.set_ylabel("k, stim_minimal (2N qubits, paires de Bell)")
a.set_title(
    "(a) Deux implémentations, même k = log2(1 + W)\n"
    "225 circuits, 3 records m chacun : identiques à chaque fois",
    loc="left",
    fontsize=10,
    color=T1,
)
a.legend(frameon=False)

a = ax[0, 1]
ps = d["p"]
for i, n in enumerate(("16", "32", "64")):
    c = d["curves"][n]
    a.errorbar(
        ps,
        c["mean"],
        yerr=c["sem"],
        color=C[i],
        marker="o",
        ms=5,
        capsize=0,
        label=f"N = {n} ({c['circuits']} circuits/point)",
    )
a.axvline(0.16, color=T2, lw=1, ls=":")
a.text(0.162, 15.5, "p_c = 0.16\n(littérature)", color=T2, fontsize=9)
a.set_xlabel("p (taux de mesure par site et par demi-couche)")
a.set_ylabel("<S2(E_m)> = <N − k> (bits)")
a.set_title(
    "(b) Cas 1 du texte : simulation classique exacte\n"
    "brickwork périodique, 2N demi-couches, stim_minimal",
    loc="left",
    fontsize=10,
    color=T1,
)
a.legend(frameon=False)

a = ax[1, 0]
for i, n in enumerate((4, 6)):
    pts = fz[n]["points"]
    p = [q["p"] for q in pts]
    a.plot(
        p,
        [q["ideal_purified"] for q in pts],
        color=C[i],
        ls="--",
        marker="o",
        mfc="white",
        ms=7,
        label=f"N = {n}, sans bruit (stim)",
    )
    a.errorbar(
        p,
        [q["measured_order"] for q in pts],
        yerr=[q["sem"] for q in pts],
        color=C[i],
        marker="o",
        ms=7,
        label=f"N = {n}, puce IBM Heron simulée (FakeFez)",
    )
a.set_ylim(-0.05, 1.08)
a.set_xlabel("p")
a.set_ylabel("score = fraction purifiée du qubit de référence")
a.set_title(
    "(c) Cas 2 : sonde qubit de référence, Qiskit + décodage stim\n"
    "20 circuits × 3 bases × 300 shots par point, simulateur Aer",
    loc="left",
    fontsize=10,
    color=T1,
)
a.legend(frameon=False, fontsize=8.5, loc="lower right")

a = ax[1, 1]
N = [32, 64, 128, 256]
a.loglog(
    N,
    [0.0317, 0.131, 0.649, 4.05],
    color=C[0],
    marker="o",
    ms=6,
    label="stim_minimal (2N qubits)",
)
a.loglog(
    N,
    [0.0102, 0.0401, 0.323, 2.57],
    color=C[1],
    marker="o",
    ms=6,
    label="dense_weight_bits (projet)",
)
ref = np.array(N, float)
a.loglog(N, 0.0317 * (ref / 32) ** 3, color=T2, lw=1, ls=":", label="pente N³ (repère)")
a.set_xlabel("N (profondeur 2N demi-couches)")
a.set_ylabel("temps par trajectoire (s), 1 cœur")
a.set_title("(d) Coût mesuré, p = 0.16", loc="left", fontsize=10, color=T1)
a.legend(frameon=False)
fig.tight_layout()
fig.savefig("/mnt/project-files/stim-ibm-469/stim_ibm_overview.png", dpi=200)
