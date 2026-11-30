# Légendes : readout d'ordre 2 résolu en distance (issue #396)

Cadre commun : limite de population de #360. Le Ridge voit tous les bits
uniques `s_b` du record, plus une partie des paires `s_b s_c`. La distance
d'une paire est la distance spatiale entre les sites des deux bits :
anneau périodique pour Clifford (brickwork de #337), chaîne ouverte pour Haar
(`fourier_framework`). Le temps est ignoré : deux bits du même site à des
instants différents sont à `ℓ = 0`. Prior iid (`β_a` i.i.d.) ; les moyennes
sont des rapports de moyennes sur les circuits. Lignes : Clifford record
complet, Clifford lecture finale seule, Haar record complet, Haar lecture
finale seule. Colonnes : `N`. Une couleur par `p` (viridis, de 0 à 0.5).

Un point `p` est retiré quand moins de 25 % des circuits transmettent quelque
chose (`R²(∞) = 0`).

## `distance_shells.png` — méthode A, profil `C(ℓ, p)`

`C(ℓ, p) = [R²(bits uniques + paires à distance ℓ) − R²(bits uniques)] / R²(∞)` :
la part de l'info transmise que les paires de portée `ℓ` ajoutent à l'ordre
1. Échelle log en ordonnée, `ℓ ≥ 1`. Une droite est une décroissance
exponentielle.

- Clifford, record complet : décroissance à peu près exponentielle à tout
  `p > 0`, avec une pente qui s'adoucit quand `N` grandit.
- Clifford, lecture finale seule : plus rien de mesurable dès `p ≈ 0.05–0.1`.
- Haar, record complet : les courbes montent avec `p` et s'aplatissent.
- Haar, lecture finale seule : quasi indépendant de `p`.

## `distance_cut.png` — méthode B, cutoff `r_cut`

`R²(bits uniques + paires à distance ≤ r_cut) / R²(∞)` en fonction de
`r_cut`. `r_cut = 0` : bits uniques et paires d'un même site. En Clifford,
toutes les courbes montent jusqu'à `N/2`. En Haar (record complet), les
courbes à grand `p` saturent dès `r_cut = 1–2` à `N = 4`, plus tard à `N = 6`.

## `distance_scales.png` — échelles

- **Gauche.** `ξ(p)` : `−1/pente` du fit linéaire de `ln C(ℓ)` sur `ℓ ≥ 1`.
  Clifford : `ξ` croît avec `N` au-dessus de `p_c` (1.3 à 2.8 à `p = 0.5`),
  sans pic à `p_c`. Haar : `ξ` croît avec `p`.
- **Milieu.** `R²` du fit exponentiel (trait plein) et du fit en loi de
  puissance `ln C` contre `ln ℓ` (tirets). L'exponentiel est un peu meilleur
  à tout `p`, sans changement à `p_c`. Il n'y a que 3 à 6 points par fit.
- **Droite.** `r_90(p)`, le cutoff qui atteint 90 % du gain de toutes les
  paires (interpolé). Clifford : `≈ 0.37 N`, presque indépendant de `p` pour
  `p ≥ 0.1`. Haar : décroît avec `p` (3.7 à 1.9 à `N = 6`), mais croît avec
  `N`.

Pointillé vertical : `p_c = 0.161` (Clifford, #346) ou `0.168` (Haar).
