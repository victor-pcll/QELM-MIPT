# Légendes : cible confinée dans la base de mesure (issue #397)

La cible n'est plus un ensemble dense de chaînes mais **une seule chaîne
d'entrée**, locale et diagonale dans la base de mesure : `Z_i` (support 1)
ou `Z_i Z_{i+1}` (support 2). Son `R²` de population est l'élément diagonal
`[Π]_aa` du projecteur de lecture ; il ne dépend pas du prior (flat ou iid
donnent la même valeur pour une cible à une chaîne). Moyennes sur les
circuits et sur les positions `i`. Barres : erreur standard sur les circuits.

- `R²(∞)` : record complet (bits de mi-circuit et lecture finale), donc
  `1 − E_circuit`.
- `R²(1)`, `R²(2)` : Ridge sur les bits seuls, puis bits + toutes les paires.
- `R²(r)` : bits + paires à distance spatiale `≤ r`.
- **Clifford périodique** : brickwork de #337, `T = 2N`, réponse exacte 0 ou 1
  par circuit (appartenance GF(2)), 2000 circuits pour `N = 6` à 20.
- **Haar ouvert** : brickwork de `fourier_framework`, `T = 2N`, circuits de
  `order2.py`, `N = 4` (128 circuits) et `N = 6` (48 circuits).

Ligne pointillée : `p_c = 0.161` (Clifford) ou `0.168` (Haar).

Remarque : une cible égale à la parité de deux bits enregistrés est elle-même
une feature d'ordre 2, donc `R²(2) = 1` par construction. La version non
triviale est la chaîne d'entrée `Z_i Z_{i+1}` : c'est elle qui est étudiée.

## `targets_clifford.png` et `targets_haar.png`

Lignes : `Z_i`, `Z_i Z_{i+1}`. Colonnes : `R²(∞)`, `R²(1)`, `R²(2)`,
`R²(2)/R²(∞)` (part de la cible transmise que l'ordre 2 lit). Une couleur
par `N`.

- **Clifford.** `R²(2)` ne dépend pas de `N` (de 6 à 20) à aucun `p` : la
  lecture d'ordre 2 d'une cible locale est locale. `R²(∞)` décroît avec `N`
  sous `p_c` puis converge (les courbes `N = 12` à 20 se superposent) : pas
  de croisement. Au-dessus de `p ≈ 0.25`, `R²(2)/R²(∞) ≈ 0.6–0.75` pour tous
  les `N` ; sous `p_c` le rapport monte vers 1 quand `N` grandit (0.96 à
  `N = 20`, `p = 0.05`), parce que ce qui reste transmis est justement ce
  que l'ordre 2 lit. Le niveau absolu reste faible : `R²(∞) ≤ 0.17` (`Z_i`)
  et `≤ 0.10` (`Z_i Z_{i+1}`).
- **Haar.** La cible locale est presque entièrement transmise : `R²(∞)`
  vaut 0.95 à 0.98 (`Z_i`) et 0.90 à 0.97 (`Z_i Z_{i+1}`) vers
  `p = 0.1–0.15`, puis baisse lentement (0.79 et 0.68 à `p = 0.5`, `N = 6`).
  La part lue à l'ordre 2 croît avec `p` : pour `Z_i`, 0.73 à `p = 0.15`,
  0.93 à `p = 0.3`, 0.98 à `p = 0.5` (`N = 6`). Elle baisse un peu de
  `N = 4` à 6 sous `p ≈ 0.3` et ne bouge plus au-dessus. Le meilleur `R²(2)`
  absolu est atteint vers **`p ≈ 0.3`** : 0.86 (`Z_i`) et 0.76
  (`Z_i Z_{i+1}`) à `N = 6`, presque comme à `N = 4` (0.89 et 0.79).

## `targets_cut.png`

`R²(r)/R²(2)` (colonnes impaires) et `R²(r)/R²(∞)` (colonnes paires) contre
la distance maximale `r` des paires, à `p = 0.05, 0.15, 0.3, 0.5`, pour le
plus grand `N` de chaque famille. Clifford `N = 20` : `r = 1` donne déjà
89 à 98 % de l'apport de toutes les paires, `r = 2` 97 à 100 %. Haar `N = 6` :
`r = 1` donne 60 à 98 % (plus à grand `p`), `r = 2` 77 à 99 %. Pour une cible confinée, les paires voisines
suffisent : `O(N)` features.

## `targets_final.png`

Même chose avec la lecture finale seule comme record. Clifford : `R²(∞) = 0`
pour `p ≥ 0.05` (la mesure purifie l'état final et la cible ne survit que
dans les bits de mi-circuit). Haar : 0.37 à 0.59 (`Z_i`, `N = 6`), qui
varie peu avec `p`.

## Pourquoi `R²(∞)` plafonne vers 0.2 en Clifford

Dans #337 la couche de portes agit avant les mesures. Une porte de Clifford
aléatoire à deux qubits envoie `Z_i` sur l'une des 15 chaînes non triviales,
dont 3 seulement (`ZI`, `IZ`, `ZZ`) sont diagonales dans la base de mesure :
probabilité `3/15 = 0.2`. Test à `N = 12`, 1000 circuits, en variant la
profondeur `T` :

| `T` | `R²(∞)`, `Z_i`, `p = 0` | `p = 0.15` | `p = 0.5` |
| --- | --- | --- | --- |
| 1 | 0.206 | 0.206 | 0.206 |
| 2 | 0.107 | 0.132 | 0.173 |
| 4 | 0.035 | 0.083 | 0.170 |
| 8 | 0.004 | 0.060 | 0.170 |
| 24 (`2N`) | 0.000 | 0.055 | 0.170 |

À `T = 1`, `R²(2) = R²(∞) = 0.206` : tout ce qui passe la première couche est
lu à l'ordre 2. Le goulot d'une cible confinée en Clifford est donc
`E_circuit` (la première couche de portes), pas le readout.
