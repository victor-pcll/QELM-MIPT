# Légendes : ordre minimal pour apprendre un qubit injecté (issue #398)

Protocole (analogue QELM de la sonde locale de Gullans et Huse), Clifford
périodique de #337 :
- `2N` couches surveillées amènent le système à l'état stationnaire ;
- un qubit d'entrée frais remplace alors le site 0 ;
- le record est formé des bits de mi-circuit de tout le circuit,
  `T = 2N + N`, **sans lecture finale**.

On cherche `k*`, le plus petit nombre de bits du record dont la parité révèle
une Pauli (`X`, `Y` ou `Z`) du qubit injecté. Un QELM d'ordre `k` apprend le
qubit injecté si et seulement si `k* ≤ k`. Le calcul est exact : c'est le
programme dynamique de #386 étendu à l'injection (`4^N` états), validé contre
la force brute. Circuits : 2000 (`N = 6, 8`), 600 (`N = 10`), 160 (`N = 12`).
Ligne pointillée : `p_c = 0.161`.

## `injection_orders.png`

`P(k* ≤ k)` contre `p`, pour `k = 1, 2, 3, 4, 6` et `k = ∞` (record
complet). Une couleur par `N`.

- **Pour tout `k ≤ 6` fixé, les courbes ne dépendent pas de `N`** : aucun
  croisement, aucune marque à `p_c`. Le QELM d'ordre `k` fixé n'a pas de
  transition de learnability.
- **Record complet (`k = ∞`)** : la probabilité croît avec `N` dès
  `p ≈ 0.13` (0.43 à 0.58 à `p = 0.22`, de `N = 6` à 12). Avec `N = 8` à 24 et
  le calcul par appartenance GF(2), les courbes se croisent vers
  `p ≈ 0.13–0.16`.

## `injection_kstar.png`

- **Gauche et centre** : `P(k* ≤ k)` contre `k`, à `p = 0.1` et `p = 0.25`.
  - À `p = 0.1`, tout ce qui est appris l'est à `k ≤ 4`, et presque rien.
  - À `p = 0.25`, une queue à grand `k` (jusqu'à `k ≈ 20`) apparaît et
    s'allonge avec `N` : c'est elle qui porte la croissance du record complet.
- **Droite** : l'ordre moyen `⟨k*⟩` des cas appris. Il croît avec `N` à tout
  `p ≥ 0.1`, plus vite au-dessus de `p_c` (3.8 à 6.9 à `p = 0.3`, de `N = 6`
  à 12).

**Lecture.** En loi d'aire, l'information injectée est apprise peu à peu au
cours des `N` couches suivantes. Pour la lire, il faut suivre sa Pauli à
travers toutes les mesures qu'elle croise, donc une parité d'un nombre de bits
qui croît avec le temps d'apprentissage, et non un patch de taille finie. Un
QELM d'ordre fixe ne lit que la part apprise juste après l'injection, qui ne
dépend pas de `N`. Pour voir la transition, l'ordre doit croître avec la
taille.
