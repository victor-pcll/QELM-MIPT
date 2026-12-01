# Légendes : readout d'ordre 1 contre ordre 2 à travers la transition (issue #394)

Cadre commun : limite de population de #360 (`K = ∞`, `λ → 0+`),
`1 = E_circuit + E_readout(k) + R²(k)`. `R²(k)` est le `R²` du Ridge sur les
parités d'au plus `k` bits du record (bits de mi-circuit et lecture finale),
`R²(∞) = 1 − E_circuit` celui du record complet. Toutes les valeurs sont des
moyennes sur les cibles (formules de trace) puis sur les circuits.

- Prior **flat** : même puissance sur chaque chaîne visible (sans `Y`).
- Prior **iid** : `β_a` i.i.d., soit un poids `2^{-|a|}` par chaîne.
- **Clifford (périodique)** : brickwork périodique de #337, `T = 2N`, calcul
  exact par le poids minimal de parité `w(g)` (#386). `N = 6, 8, 10, 12`.
- **Haar / Clifford (ouvert)** : brickwork ouvert de `fourier_framework`,
  `T = 2N`, portes Haar et Clifford sur les mêmes masques emboîtés.
  `N = 4` (128 circuits) et `N = 6` (48 circuits).

Ligne pointillée verticale : `p_c = 0.161` (Clifford, #346) ou `0.168`
(Haar, Zabalo et al., compatible avec `0.17 ± 0.01` de #348).

## `order2_vs_p.png` — la figure demandée

Colonnes : Clifford périodique (flat, iid), Haar ouvert (flat, iid). Une
couleur par `N`. Barres : erreur standard sur les circuits.

- **Ligne 1.** `E_readout(1)` (trait plein) et `E_readout(2)` (tirets) en
  valeur absolue. En Clifford elles sont minuscules parce que `E_circuit` est
  proche de 1 pour des cibles denses.
- **Ligne 2.** `ε(k) = E_readout(k) / (1 − E_circuit)` : part de l'information
  transmise que le Ridge d'ordre `k` rate. En Clifford, `ε(2)` reste entre
  0.63 et 0.99 en flat et **croît avec `N` à tout `p`**, même en loi d'aire.
  En Haar, `ε(2)` tombe de 0.9 à 0.17 entre `p = 0.05` et `0.5` à `N = 6`,
  mais il est trois fois plus grand qu'à `N = 4` à `p = 0.5`.
- **Ligne 3.** `(R²(2) − R²(1)) / R²(∞)` : part de l'information transmise
  que seul l'ordre 2 lit (« allumage » de l'ordre 2). Haar : minimum à
  `p = 0.05`, montée lisse vers 0.6 à 0.7, avec un milieu qui se déplace de
  `p ≈ 0.17` (`N = 4`) à `p ≈ 0.24` (`N = 6`). Clifford : 0.01 à 0.25,
  décroissant avec `N` en flat ; en iid les courbes `N = 8` à 12 se touchent
  vers `p ≈ 0.15` puis s'écartent, sans croisement net.

## `order2_budget_clifford.png` et `order2_budget_haar.png` — budget

Aires empilées, normalisées par l'information transmise `R²(∞)` :
`R²(1)/R²(∞)` (bleu), part apportée par l'ordre 2 (vert), `ε(2)` (orange).
Trait noir, axe de droite : `R²(∞) = 1 − E_circuit`. Lignes : flat, iid.

- Clifford périodique, `N = 6` à 12 : l'orange domine partout et grandit avec
  `N`. `R²(∞)` vaut de `10^{-3}` à `4 × 10^{-2}` et croît avec `p`.
- Haar et Clifford ouverts, `N = 4` et 6, mêmes masques : en Haar, le vert
  gagne à grand `p` ; en Clifford, la structure reste celle du cas
  périodique. Le `R²(∞)` de Haar passe par un maximum (0.87 à 0.93) vers
  `p ≈ 0.1–0.2`.

## `order2_local.png` — cibles locales (Clifford exact)

Cibles réduites à une seule chaîne de support `|a| = 1` (ligne du haut) ou
`|a| = 2` (ligne du bas), toutes les chaînes du support pesant pareil.
Colonnes : `E_circuit`, `E_readout(1)`, `E_readout(2)`, `ε(2)`. Pour
`|a| = 1`, `ε(2)` vaut 0.16 à 0.5 pour `p ≥ 0.05`, sans tendance en `N` au-dessus
de `p_c` (0.23 à 0.26 à `p = 0.5`) : l'ordre 2 lit l'essentiel, pas tout.

## `r2_priors.png` — flat contre iid

Ligne du haut : `R²(∞)` (record complet). Ligne du bas : `R²(2)`. Trait
plein : flat ; tirets : iid. Échelle log.

- Clifford (périodique et ouvert) : `R²(∞)` **croît** avec `p` pour les deux
  priors. iid croît plus vite. Aucune marque à `p_c`.
- Haar : montée forte de `p = 0` à `p ≈ 0.1–0.2`, puis décroissance (0.44 à
  `p = 0.5`, `N = 6`), même forme pour flat et iid.

Les bits de mi-circuit font partie du record : chaque mesure ajoute un canal
de lecture. C'est pour cela que `R²_flat(∞)` ne suit pas la coupe minimale
du circuit seul.

## `order2_single_strings.png` — binaire contre continu

Haar (bleu) et Clifford (orange), `N = 4`, 24 circuits, quatre valeurs de
`p`. Ligne du haut : histogramme, sur toutes les chaînes visibles `a`, de
`[Π₂]_aa`, le `R²` d'ordre 2 d'une cible égale à la seule chaîne `a`. Ligne
du bas : `[Π₂]_aa / [Π]_aa` sur les chaînes transmises (`[Π]_aa > 10^{-6}`).
En Clifford toutes les valeurs sont exactement 0 ou 1 ; en Haar 89 à 99 % des
chaînes sont strictement entre 0.02 et 0.98 (ligne du haut).
