# Légendes : readout de portée r et spectre de longueurs (issue #402)

Cadre : circuit Clifford de #392 (brickwork périodique, mesure `Z` de chaque
site avec probabilité `p` après chaque demi-couche, pas de lecture finale, un
qubit de référence par site, `T = 4N`). Limite de population (`λ → 0+`, une
infinité d'entrées), prior flat sur les `4^N − 1` chaînes d'entrée.

Le readout de portée `r` est un Ridge sur toutes les parités de bits du record
mesurés dans une fenêtre de `r` sites consécutifs (à tout temps), toutes les
fenêtres ensemble. Il lit le groupe `G_r` et

    c(r) = dim G_r / N = log2[1 + (4^N − 1) R²_flat(r)] / N.

La prédiction de #392 est `Σ_{ℓ ≤ r} ρ(ℓ) = k(r) − k(r − 1)`, le nombre par
site de générateurs de longueur `≤ r` dans la jauge clipped. Ligne pointillée
verticale : `p_c = 0.1606`.

## `range_readout.png`

**(a)** N = 64, 32 circuits par `p`. Trait plein : `c(r)` mesuré (barres :
erreur standard sur les circuits). Tirets : la prédiction `Σ_{ℓ ≤ r} ρ(ℓ)`.
Quatre valeurs de `p` (0.05, 0.16, 0.30, 0.90). Le readout lit beaucoup plus
que prévu aux petits `r` et moins que prévu quand `r` approche `N/2` : la
courbe est plus plate que la prédiction.

**(b)** Écart readout moins prédiction, à `r = 1` (cercles, trait plein) et à
`r = N/4` (carrés, tirets), en fonction de `p`, pour N = 16, 32, 64. À
`r = 1` l'écart vaut 0.30 à 0.42 pour tout `p ≥ 0.05` et ne dépend pas de
`N`. À `r = N/4` il change de signe à `p = 0.185, 0.136, 0.110` : ce zéro
dérive sous `p_c` quand `N` grandit et n'estime pas `p_c`.

**(c)** Portée effective côté entrées d'une fenêtre d'un seul site :
`r_eff` tel que `Σ_{ℓ ≤ r_eff} ρ = c(1)` (axe log). Elle ne dépend pas de
`N` : environ 1.9 pour `p ≥ 0.4` (une porte étale un bit sur deux sites),
3.7 à `p_c`, 10.5 à `p = 0.05`. Non tracée quand le groupe est presque vide
(`p = 0`) ou quand `c(1)` dépasse la prédiction à `r = N/2`.

Message : `Σ_{ℓ ≤ r} ρ(ℓ)` compte exactement la partie de `G` engendrée par
des éléments de longueur `≤ r` sur les entrées (vérifié circuit par circuit
pour `r ≤ N/4`), mais une fenêtre du record ne lit pas des chaînes d'entrée
de sa propre longueur : localité dans les entrées et localité dans le record
ne coïncident pas.
