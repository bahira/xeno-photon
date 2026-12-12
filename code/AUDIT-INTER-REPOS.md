# Audit empirique inter-dépôts — 12 décembre 2026

## Portée et versions

Échantillon de quatre dépôts GitHub publics de `bahira`, récupérés en lecture
seule. Il existe de nombreux autres dépôts XPv4/XENO : cet audit ne couvre pas
tous leurs programmes. Machine : Linux x86-64, Xeon 2,60 GHz, 2 CPU disponibles,
GCC 12.2, Node 22.22.3, OpenMP avec 2 threads. Aucun GPU ni poids de modèle réel.
Les dépôts testés et leurs commits étaient :

| Dépôt | Commit testé |
|---|---|
| [xeno](https://github.com/bahira/xeno) | `323a695bf12ed8c920ee24254b9d10cb33301337` |
| [superspear](https://github.com/bahira/superspear) | `b0e114704c899d3edb181889a39c853f585dfa8e` |
| [xpv4-exact-vecdb](https://github.com/bahira/xpv4-exact-vecdb) | `ece922c97e0a4593aefe7fc3df5c623ceac9632e` |
| [xpv4-hopfield-thermo](https://github.com/bahira/xpv4-hopfield-thermo) | `4fb0a5bd97426ead92a0c7d07af942956b4e9c86` |

Certains tests ont tourné simultanément sur ces 2 CPU ; les temps sont donc
particulièrement sensibles à la contention. Les chronos des sources comparent
des implémentations précises sur des données synthétiques et n'incluent pas
forcément la construction des index. Ils ne sont ni des latences de production
ni des mesures sur Qwen. Les programmes externes sont des données et ne sont
pas copiés dans ce dépôt ; leur licence, code source et version sont sur GitHub.

## XENO : compression sans perte

Le harness `tests/harness.c` affiche **0 FAILURE(S)**, en build optimisé puis
sous AddressSanitizer/UndefinedBehaviorSanitizer. Il teste des tailles et données
aléatoires, des données structurées et des cas NaN/Inf, ainsi qu'un aller-retour
BF16 synthétique. Le v7 synthétique affiche 75,09 % de la taille brute avec
`memcmp=OK` : ce n'est pas un modèle Qwen réel.

Le harness affiche un avertissement de **capacité théorique** du tampon v7 :
`needs ~73756 B, buffer in self-test = 33792 B => OVERFLOW`. C'est un calcul
du pire cas, pas un débordement observé pendant cet essai. Il rappelle que les
appelants doivent dimensionner les tampons pour le pire cas. L'absence d'erreur
sanitizer sur ces entrées ne prouve pas l'absence de faille pour toute entrée.

Deux fichiers synthétiques déterministes supplémentaires ont été testés via
`xeno t` et `xeno c`, tous deux avec aller-retour bit-exact signalé par l'outil :

| Entrée | Taille brute | XENO `.xn27` | zlib niveau 9 |
|---|---:|---:|---:|
| 262 144 octets pseudo-aléatoires | 262 144 | 262 157 | 262 230 |
| Une ligne de log répétée 4 096 fois | 266 240 | 102 | 990 |

Les formats/implémentations diffèrent et ce corpus artificiel est trop petit et
redondant pour conclure à une supériorité générale sur zlib ou les autres codecs.

## XPv4 : recherche vectorielle

Le programme C `check` valide le top-1/10/50 sur **une requête synthétique**
avec 8 192 vecteurs : rappel 100 % dans les trois cas. Le test JavaScript du
dépôt passe pour 2 tailles × 3 valeurs de K × 8 requêtes (48 cas). Le nombre
d'évaluations du test JS n'est pas une mesure directe de vitesse réelle.
Ces tests partagent leur jeu synthétique et/ou leur logique avec le projet ; ils
ne sont pas une preuve d'exactitude générale, ni indépendants de l'implémentation.

Lors d'un lancement concurrent sur les 2 cœurs, `check` rapportait environ 18 ms
par requête et était plus lent que l'exhaustif. Relancé seul, il rapportait
respectivement 0,014 / 0,023 / 0,068 ms pour top-1/10/50 et 0,070–0,084 ms
pour l'exhaustif, indexation exclue (1,6 ms). Ce contraste illustre la
sensibilité à la charge ; le mode `check` ne fait qu'une seule mesure.
L'index 0,61 MiB affiché exclut les vecteurs FP32 gardés pour le reclassement.

## XPv4 : Hopfield / thermodynamique

Le benchmark intégré s'est exécuté en mode 8 192 puis 1 048 576 mémoires,
avec comparaison intégrée à une référence exhaustive. À 1M, il affiche une
cosine de sortie `Qnext_cos` arrondie à **1,00000** sur les cinq étapes : ce
n'est pas une égalité bit-à-bit. À β=2, énergie libre `F=-8,3017` contre
`-8,2984` et entropie `6,076` contre `6,113` ; à β=4, `F=-8,0060` contre
`-8,0000`. Les valeurs sont donc **approchées**, même si elles sont proches.
Le programme termine avec code 0 mais n'impose pas de seuil automatique sur ces
écarts. Les temps ne sont pas fiables à cause des tâches concurrentes et les
données sont synthétiques. Le README du dépôt reconnaît une approximation par
moyennes grossières ; les expressions « exact » ne doivent pas être généralisées
à la partition non tronquée en FP32.

## SuperSPEAR : noyaux JS et WASM

`code/test_superspear_crosscheck.cjs` évalue indépendamment les variantes
`precise` et `fast` de sigmoid et SiLU sur 16 001 points uniformes dans [-8,8],
par comparaison à une formule mathématique et entre exports JavaScript/WASM.
Sur ce domaine, erreur absolue maximale :

| Noyau | Variante | JS ↔ WASM | vs formule |
|---|---|---:|---:|
| sigmoid | precise | 0 | 1,11e-16 |
| sigmoid | fast | 0 | 0,0433 |
| SiLU | precise | 0 | 8,88e-16 |
| SiLU | fast | 0 | 0,1585 |

Le test **vérifie** la parité JS/WASM à 1e-12 et les valeurs finies ; il
**rapporte** les erreurs vs formules sans décider quelle tolérance convient à
une application. Le résultat ne concerne ni tous les noyaux ni tout le domaine,
les cas NaN/Inf, les exports C/Python, ni la performance sur un modèle. Parité
entre exports ne signifie pas précision de l'approximation `fast`. Les
`speedupVsExact` du registre sont des estimations de coût, pas des chronos mesurés.

## Commandes de reproduction

Après clonage des quatre dépôts à la version indiquée :

```sh
# Dans xeno/tests
gcc -O2 -mavx2 -mbmi2 -mfma -fopenmp -I../core harness.c -o /tmp/xeno-harness -lm
OMP_NUM_THREADS=2 /tmp/xeno-harness
# Remplacer -O2 par -O1 -g -fsanitize=address,undefined pour le contrôle mémoire.

# Dans xpv4-exact-vecdb
gcc -O3 -mavx2 -mfma -fopenmp src/xp_uc2_vecdb.c -o /tmp/xp-vecdb -lm
OMP_NUM_THREADS=2 /tmp/xp-vecdb check
node --test test/engine.test.js

# Dans xpv4-hopfield-thermo
gcc -O3 -march=native -ffp-contract=off -fopenmp src/xp_hopfield_thermo.c -o /tmp/xp-hopfield -lm
OMP_NUM_THREADS=2 /tmp/xp-hopfield smoke
OMP_NUM_THREADS=2 /tmp/xp-hopfield

# Dans xeno-photon, après clonage de superspear
node code/test_superspear_crosscheck.cjs /chemin/vers/superspear
```

Les résultats dépendent des versions listées plus haut. Aucune exécution sur T4,
Qwen, données utilisateur ou modèles réels n'a été faite dans ce bilan.
