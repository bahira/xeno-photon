# Validation expérimentale XPv4

## Périmètre

Lecture de `AUDIT-XENO-PHOTON-V4.md`, `code/README.md` et du document
[XPv4 publié sur le site](https://bahira.github.io/bahira/papers/XPv4.pdf).
L'extraction de ce dernier lien a renvoyé un texte intitulé « Évaluation exacte
de fonctions de partition sur des espaces d'états non matérialisables », bien que
la page d'accueil annonce un papier de recherche vectorielle ; nous ne supposons
pas que cette extraction représente fidèlement le PDF annoncé.

Deux opérations différentes sont à distinguer : la recherche top-k avec
reclassement FP32 (`xp_uc2_vecdb_portable.c`) et l'attention approximée en INT8
ou INT4 (`libxpv4.c`). Les résultats de l'une ne valident pas l'autre. Le document
de partition note également qu'une somme tronquée peut être exacte sur sa fenêtre
sans être exacte sur la somme totale ; une petite contribution individuelle
n'implique pas nécessairement une petite masse totale exclue.

## Recherche vectorielle : oracle exhaustif

`test_vecdb_oracle.c` appelle le moteur existant et compare ses résultats à un
tri exhaustif de tous les scores. Les égalités sont acceptées, mais les doublons
sont interdits. Les 108 cas combinent N = 256, 512, 4096, 8192 ; top-k = 1, 10,
50 ; trois graines ; données normales, groupes corrélés et égalités exactes.
L'oracle utilise le même calcul de produit scalaire FP32 AVX2 que le moteur :
il vérifie donc le classement et l'élagage par rapport à ce calcul, pas une
exactitude mathématique en précision infinie. Il s'agit de tests finis, pas
d'une preuve d'admissibilité des bornes dans tous les cas.

```sh
gcc -O2 -march=native -fopenmp code/test_vecdb_oracle.c -o /tmp/test_vecdb_oracle -lm
OMP_NUM_THREADS=2 /tmp/test_vecdb_oracle
```

Résultat ici : **0 échec sur 108**, également avec 1 et 4 threads. Même
résultat avec AddressSanitizer et UndefinedBehaviorSanitizer à 2 threads.
Ces tailles sont petites par rapport au million d'entrées annoncé, et ne
prouvent pas que tous les scénarios d'élagage ou de précision sont couverts.
Le benchmark synthétique du dépôt à 1 048 576 vecteurs a aussi rapporté un
rappel top-1/10/50 de 100 % dans cette session, sur une seule requête.

## Attention : comparaison numérique

```sh
gcc -O3 -march=native -fopenmp -fPIC -shared code/libxpv4.c -o /tmp/libxpv4.so -lm
OMP_NUM_THREADS=2 python3 code/experiment_attention.py /tmp/libxpv4.so
```

Sur trois jeux aléatoires, deux échelles de requête, T=4096 et D=64 :
INT8 a retrouvé le même argmax FP32 dans 6 cas sur 6 et l'erreur relative L2
de sortie allait de 0,89 % à 3,14 %. INT4 a retrouvé le même argmax dans 4 cas
sur 6 et l'erreur relative L2 allait de 19,8 % à 51,5 %. Le calcul de référence
est en double précision Python, sur entrées float32. Tous les 256 blocs ont été
ouverts, avec `delta_cut` 5 et 20 ; ces données ne testent donc pas l'efficacité
de l'élagage. Ces résultats sont synthétiques et ne sont pas une validation
sur Qwen ni une mesure de qualité de génération.

## Limites

Aucun poids Qwen n'était disponible localement et Hugging Face était inaccessible.
Aucune affirmation de qualité réelle de modèle, de vitesse de génération, ou de
reproductibilité de tous les domaines du site ne découle de ces essais.

## Vérifications complémentaires — 12 décembre 2026

Environnement : Linux x86_64, Intel Xeon 2,60 GHz (2 CPU disponibles), GCC
12.2.0, `OMP_NUM_THREADS=2` sauf précision contraire. Les temps ci-dessous sont
des mesures ponctuelles ; les programmes affichent généralement des minima,
non des latences de production. Les benchmarks v3/v4 et SHARP-P affichent leurs
résultats mais ne sont pas des suites d'assertions exhaustives : leur code de
sortie nul ne garantit pas à lui seul la justesse de toutes les lignes.

| Vérification | Résultat observé | Portée / limite |
|---|---|---|
| `xp_v3_portable.c` | 0 violation sur 20 000 tests de borne boule idéalisée ; argmax identique à la référence sur les 5 tailles et le cas signal moyen | Données synthétiques ; à 256K sans aiguille, 16 384/16 384 blocs ouverts |
| `xp_v4_portable.c` | À 1M, signal fort : argmax 742193 identique, cos 0,99999, 1/65 536 blocs ; batch INT8 et INT4 : 8/8 et 16/16 aiguilles retrouvées | Pour le signal faible, 65 536/65 536 blocs ouverts ; le token artificiel n'est pas l'argmax de la référence dans ce cas |
| `test_libxpv4.py` | PASS : argmax de référence 1234 et lot de 4 cohérent | Un cas synthétique, lot avec requêtes identiques ; ne teste pas l'intégration Transformer |
| `x_sharp_p.c 20` | Deux températures, comparaison somme fenêtrée / exhaustive : erreur max des magnétisations 2,04e-17 et 3,90e-22 ; erreur énergie libre 4,26e-14 et 0 | 20 spins, modèle et graines synthétiques ; ne démontre pas la justesse à des tailles non énumérables |
| Oracle top-k et sanitizers | 0/108 échecs à 1, 2 et 4 threads ; 0/108 sous ASAN/UBSAN à 2 threads | Le même produit scalaire FP32 est partagé avec l'oracle ; peu de cas d'élagage forts |
| Dashboard | Chargement HTTP et flux SSE oracle + attention testés, code de sortie 0 | Pas une revue de sécurité ni un test navigateur complet |
| `test_sel.c`, `test_dream.c`, `test_lorenz.c` | Compilation impossible : `fatal error: /tmp/xpv4_core.h: No such file or directory` | Dépendance absolue absente du dépôt ; aucun résultat d'exécution n'est revendiqué ici |

Reproduction des essais complémentaires :

```sh
gcc -O3 -march=native -fopenmp code/xp_v3_portable.c -o /tmp/xp-v3 -lm
OMP_NUM_THREADS=2 /tmp/xp-v3
gcc -O3 -march=native -fopenmp code/xp_v4_portable.c -o /tmp/xp-v4 -lm
OMP_NUM_THREADS=2 /tmp/xp-v4
gcc -O3 -march=native -fopenmp code/x_sharp_p.c -o /tmp/x-sharp-p -lm
OMP_NUM_THREADS=2 /tmp/x-sharp-p 20
gcc -O3 -march=native -fopenmp -fPIC -shared code/libxpv4.c -o code/libxpv4.so -lm
OMP_NUM_THREADS=2 python3 code/test_libxpv4.py
rm code/libxpv4.so
gcc -O1 -g -march=native -fopenmp -fsanitize=address,undefined code/test_vecdb_oracle.c -o /tmp/oracle-san -lm
OMP_NUM_THREADS=2 /tmp/oracle-san
```

Restent notamment non vérifiés : les poids et générations Qwen, les modèles et
papiers des autres domaines, les chemins AVX-512 sur une machine correspondante,
la robustesse sur données réelles et les performances de bout en bout (indexation,
mises à jour et génération incluses). Le notebook GPU n'a pas été exécuté.

## Chaîne de spins et fenêtre thermique — expérience indépendante

`code/test_spin_chain.c` implémente une chaîne d'Ising ouverte de 16 spins,
avec champs et couplages déterministes, sans prétendre reproduire le moteur
UNIVERSE-320Q. Elle compare une énumération exhaustive des 65 536 états à un
transfert dynamique exact à deux états de frontière, normalisé à chaque étape.
Elle calcule aussi la somme sur la fenêtre `beta * (score_max - score) <= tau`
par énumération : il n'y a **pas** de branch-and-bound dans cette expérience.

```sh
gcc -O2 -std=c11 -Wall -Wextra -pedantic code/test_spin_chain.c -lm -o /tmp/spin-chain
/tmp/spin-chain
```

Sur β = 0,1 ; 1 ; 4 ; 12, l'écart absolu maximal transfert contre énumération
est de 3,02e-14 sur log(Z) et 6,66e-14 sur le score moyen. Le programme vérifie
ces écarts avec une tolérance de 1e-9 ; ASAN/UBSAN passe aussi ici.

| β | τ | États retenus | Masse exclue | Écart absolu log(Z) |
|---:|---:|---:|---:|---:|
| 0,1 | 4 | 65 536 / 65 536 | 0 | 0 |
| 1 | 4 | 14 306 / 65 536 | 19,95 % | 0,2225 |
| 1 | 8 | 61 413 / 65 536 | 0,0675 % | 0,000675 |
| 4 | 4 | 187 / 65 536 | 13,71 % | 0,1474 |
| 4 | 8 | 1 448 / 65 536 | 0,962 % | 0,00967 |
| 12 | 4 | 27 / 65 536 | 2,24 % | 0,02265 |
| 12 | 8 | 80 / 65 536 | 0,105 % | 0,001053 |

Dans cet exemple, les contributions individuellement faibles peuvent cumuler
une masse substantielle. À β très faible la fenêtre fixée par τ englobe tous les
états : le résultat est exact mais ne réduit pas le nombre d'états. Une fenêtre
plus large améliore ici la précision au prix de davantage d'états retenus. Ces
constats illustrent la limite de troncature ; ils ne prouvent pas que les erreurs
sont les mêmes dans les instances ou paramètres du papier.
