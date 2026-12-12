# Rééquilibrage expérimental des têtes XPv4

Les premiers résultats Qwen (`RESULTATS-QWEN-COLAB.md`) indiquent des erreurs
importantes pour certaines têtes. Ce prototype teste une piste, **sans modifier
le moteur XPv4 et sans promettre d'amélioration ou de garantie d'erreur**.

Pour chaque dimension, on choisit `sK=max_t |K[t,d]|` et
`sV=max_t |V[t,d]|`, avec un plancher positif ; on construit `K'=K/sK`,
`Q'=Q*sK`, `V'=V/sV`, puis on multiplie la sortie par `sV`. En arithmétique
exacte, les produits scalaires `K'·Q'` et la sortie reconstituée sont identiques
à l'attention d'origine. En FP32 et sous quantification, les arrondis, les bornes
et les seuils changent : l'erreur peut augmenter, et les calculs et copies ont
un coût. Les échelles doivent être recalculées si les données changent. Ce n'est
pas un algorithme de repli certifié, ni un mécanisme automatique de sélection.

## Expérience synthétique locale

```sh
gcc -O3 -march=native -fopenmp -fPIC -shared code/libxpv4.c -o /tmp/libxpv4.so -lm
OMP_NUM_THREADS=2 python3 code/test_preconditioning.py /tmp/libxpv4.so
```

Trois jeux aléatoires déterministes de 512 vecteurs, avec une dimension K et
une dimension V artificiellement multipliées par 10. Référence : softmax et
somme en double Python sur entrées FP32. La transformation avant quantification
concorde avec la référence à moins de 6e-8 en erreur relative L2 sur ces cas.

| Seed | INT8 brut | INT8 rééquilibré | INT4 brut | INT4 rééquilibré |
|---:|---:|---:|---:|---:|
| 2 | 0,08922 | 0,00907 | 0,96013 | 0,33631 |
| 7 | 0,10268 | 0,00935 | 1,31274 | 0,18759 |
| 19 | 0,11148 | 0,03850 | 1,16368 | 0,21062 |

Toutes les requêtes ouvrent les 32 blocs dans cet essai. Il s'agit d'un cas
construit avec valeurs extrêmes, pas de Qwen : il ne démontre pas une amélioration
sur d'autres données et ne mesure pas la performance de bout en bout. Le test
vérifie l'invariance à 1e-5 ; il affiche les erreurs mais ne prétend pas que le
rééquilibrage gagne toujours.

## Notebook Colab

[`../notebooks/Qwen_XPv4_Diagnostic_Colab.ipynb`](../notebooks/Qwen_XPv4_Diagnostic_Colab.ipynb)
propose de vérifier la reconstruction contre la sortie d'attention interne,
d'isoler approximativement quantification des clés/valeurs, puis de comparer
XPv4 brut/rééquilibré et deux seuils. La référence FP32 reste disponible comme
repli exact au sens de son propre calcul dense, pas comme accélération. Le
notebook est syntaxiquement vérifié, mais **n'a pas été exécuté sur Qwen/T4 dans
cet environnement**. Il ne modifie pas la génération du modèle et ne mesure ni
sa qualité ni sa vitesse complète. Il faut exécuter Colab et rapporter les
résultats, y compris les régressions.
