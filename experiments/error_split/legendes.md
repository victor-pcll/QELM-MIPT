# Légendes des figures (issue #411)

Cadre commun : brickwork périodique, `T = 4N` demi-couches, mesure `Z` de chaque
site avec probabilité `p` après chaque demi-couche, pas de lecture finale ;
portes et sites mesurés fixés par circuit, mêmes masques et mêmes cibles pour
Haar et Clifford. Cible `y = t · g`, avec `ρ = 2^-N (I + Σ_a g_a P_a)`, prior
plat `g ~ N(0, σ² I)`, `σ² = 1`. `K` = nombre de tirs (records) par entrée,
`λ = 1/(K σ²) = 1/K`. Avec `s_i` les valeurs propres de la matrice de Fisher
`J = E_m[c(m) c(m)^T]` et `z_i` les composantes de `t/|t|` sur ses vecteurs
propres :

    R²(K, λ) = Σ_i z_i² s_i/(s_i + λ),
    E_circuit = 1 − R²(∞) = 1 − Σ_{s_i>0} z_i²,
    E_stat = R²(∞) − R²(K, λ) = Σ_i z_i² λ/(s_i + λ),
    E_total = 1 − R²(K, λ) = E_circuit + E_stat.

Formule exacte dans le modèle gaussien (prior gaussien, approximation de Fisher
près de l'état maximalement mélangé). Avec les notations du budget général,
`e_enc = 0`, `e_read(∞) = 0`, `E_circuit = e_circ` et `E_stat = e_est` (forme
population).

## `split_hist_N<N>_K<K>_<cibles>.png`

Histogrammes, sur circuits × cibles, de `E_circuit` (ligne 1), `E_stat` (ligne 2)
et `E_total` (ligne 3), une colonne par valeur de `p`. Bleu : Haar ; orange :
Clifford ; trait vertical : moyenne. Axe horizontal : part de `Var y`, linéaire
de 0 à 1. Ordonnée : fraction des échantillons. `K = 100` ou `1000`.
`isotropic` : `t` uniforme sur la sphère des `4^N − 1` chaînes ; `local` :
uniforme sur les chaînes de poids ≤ 2.

## `stat_hist_N<N>_<cibles>.png`

Histogrammes de `E_stat` pour `K = 10, 100, 1000, 10000` (`λ = 1/K`), Haar (ligne
1) et Clifford (ligne 2). En Clifford toutes les valeurs propres de `J` valent 1,
donc `E_stat = R²(∞)/(K + 1)` : pic en 0.

## `split_mean_N<N>_<cibles>.png`

Moyennes contre `p` : zone grise et trait noir, `E_circuit` ; courbes de couleur,
`E_circuit + E_stat = E_total` pour chaque `K`. L'écart entre une courbe et le
trait noir est la moyenne de `E_stat`. Axes linéaires.
