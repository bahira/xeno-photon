# Qwen 2.5 0,5B × XPv4 — premier essai Colab

## Provenance et protocole

Résultats **transmis par l'utilisateur** dans la sortie du notebook Colab ; ils
n'ont pas été réexécutés par l'auteur de ce document. Le notebook a terminé la
comparaison et affiché l'écriture de `qwen_xpv4_results.json`. Le contenu intégral
et les métadonnées de ce JSON ne nous ont pas été transmis : le tableau ci-dessous
reproduit les valeurs **arrondies affichées**. Aucune empreinte des poids, version
de commit effective du dépôt cloné, ni identification du CPU Colab n'était
présente dans les résultats transmis.

- Modèle : `Qwen/Qwen2.5-0.5B-Instruct`, activations GPU FP16 sur Tesla T4.
- PyTorch indiqué : `2.14.1+cu130` ; le notebook installe `transformers==4.48.3`.
- 1 024 tokens formés par répétition d'un court texte français ; une seule
  position (dernier token), 3 couches (0, 12, 23), 3 têtes (0, 7, 13).
- XPv4 INT8 et INT4 sur CPU, référence softmax reconstruite sur CPU FP32 à
  partir des activations GPU FP16 ; seuil `delta_cut=5`, 20 répétitions de
  chronométrage, `OMP_NUM_THREADS=2` demandé.
- Ce n'est **pas** une intégration XPv4 dans Qwen ni une génération complète.
  La reconstruction Q/K/V et RoPE n'a pas encore été vérifiée directement
  contre la sortie d'attention interne du modèle. Comparer XPv4 à cette
  référence reconstruite ne suffit donc pas à valider Qwen de bout en bout.

## Résultats transmis

`rel_L2` est l'erreur L2 relative du vecteur d'attention. `ck` est le nombre
signalé de blocs L0 traités sur 64. Les temps de requête sont des médianes en
millisecondes, après échauffement, et incluent les appels Python ; la construction
est mesurée séparément. Référence et XPv4 utilisent le CPU ; les temps ne
mesurent ni l'attention GPU, ni les transferts, ni la génération.

| Couche | Tête | Mode | Argmax référence | Argmax XP | ck | Cosine | rel_L2 | max_abs | Build ms | XP ms méd. | Réf. ms méd. |
|---:|---:|:---|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| 0 | 0 | INT8 | 1023 | 1020 | 64/64 | 0,978790 | 0,204876 | 0,012108 | 0,762 | 0,046 | 0,058 |
| 0 | 0 | INT4 | 1023 | 992 | 64/64 | 0,723251 | 0,699344 | 0,053487 | 0,736 | 0,061 | 0,058 |
| 0 | 7 | INT8 | 949 | 949 | 64/64 | 0,998890 | 0,047093 | 0,001462 | 0,802 | 0,050 | 0,056 |
| 0 | 7 | INT4 | 949 | 443 | 64/64 | 0,625393 | 0,927764 | 0,031571 | 0,628 | 0,069 | 0,056 |
| 0 | 13 | INT8 | 1022 | 1023 | 64/64 | 0,808749 | 0,588369 | 0,030667 | 0,775 | 0,045 | 0,048 |
| 0 | 13 | INT4 | 1022 | 997 | 64/64 | 0,581021 | 0,902751 | 0,043434 | 0,616 | 0,067 | 0,048 |
| 12 | 0 | INT8 | 1023 | 1023 | 64/64 | 0,999979 | 0,006965 | 0,012800 | 0,851 | 0,056 | 0,064 |
| 12 | 0 | INT4 | 1023 | 1023 | 64/64 | 0,994740 | 0,113829 | 0,211092 | 0,629 | 0,066 | 0,064 |
| 12 | 7 | INT8 | 0 | 0 | 59/64 | 0,999684 | 0,026806 | 0,018520 | 0,954 | 0,054 | 0,054 |
| 12 | 7 | INT4 | 0 | 0 | 55/64 | 0,792544 | 0,610463 | 0,426809 | 0,575 | 0,067 | 0,054 |
| 12 | 13 | INT8 | 0 | 966 | 64/64 | 0,999932 | 0,015574 | 0,019156 | 0,646 | 0,046 | 0,066 |
| 12 | 13 | INT4 | 0 | 0 | 64/64 | 0,962800 | 0,301742 | 0,396105 | 0,630 | 0,067 | 0,066 |
| 23 | 0 | INT8 | 0 | 0 | 64/64 | 0,999972 | 0,007507 | 0,019449 | 2,556 | 0,046 | 0,053 |
| 23 | 0 | INT4 | 0 | 0 | 64/64 | 0,989987 | 0,154679 | 0,332122 | 4,053 | 0,060 | 0,053 |
| 23 | 7 | INT8 | 0 | 0 | 64/64 | 0,999910 | 0,014182 | 0,016942 | 0,692 | 0,047 | 0,059 |
| 23 | 7 | INT4 | 0 | 0 | 64/64 | 0,958410 | 0,302519 | 0,329461 | 0,588 | 0,062 | 0,059 |
| 23 | 13 | INT8 | 0 | 0 | 64/64 | 0,999927 | 0,013104 | 0,045717 | 0,642 | 0,042 | 0,060 |
| 23 | 13 | INT4 | 0 | 0 | 64/64 | 0,970072 | 0,281246 | 0,985665 | 0,601 | 0,062 | 0,060 |

## Lecture et limites

- INT8 et INT4 retournent chacun l'indice d'argmax de référence dans **6 cas
  sur 9**. L'erreur relative L2 va de 0,70 % à 58,84 % en INT8 et de 11,38 % à
  92,78 % en INT4. Une différence d'argmax seule ne quantifie pas la différence
  de scores ; il peut y avoir des scores très proches.
- Seules 2 des 18 lignes signalent moins de 64 blocs L0 ouverts. Cela n'établit
  ni le taux de pruning pour d'autres séquences, ni le coût global réel.
- Temps de requête proches dans ce test court ; le coût de construction affiché
  (0,575–4,053 ms) est supplémentaire. Les résultats ne permettent pas de conclure
  à une accélération d'inférence complète ou GPU, et n'évaluent pas l'amortissement
  sur plusieurs requêtes ou les mises à jour d'index.
- Les entrées proviennent d'un vrai modèle, mais un seul texte répétitif et une
  seule position ne constituent pas un corpus représentatif. L'erreur relative
  peut être sensible à une petite norme de référence ; les normes individuelles
  n'ont pas été rapportées. L'impact sur les logits, la perplexité, les réponses
  et la qualité de génération est inconnu.
- L'avertissement d'absence de `HF_TOKEN` n'a pas empêché le téléchargement du
  modèle public ni l'exécution de la comparaison. Aucun jeton n'est nécessaire
  pour interpréter ces résultats.

## Prochaines vérifications

1. Comparer la référence reconstruite aux sorties internes de l'attention Qwen,
   en tenant compte de la précision FP16, RoPE, du masque causal et du GQA.
2. Isoler quantification et élagage (par exemple référence non quantifiée,
   reconstruction quantifiée exhaustive et XPv4 à divers seuils), et mesurer
   normes, écarts de score, masse d'attention et sensibilité du top-k.
3. Tester plusieurs textes, positions, têtes, couches et longueurs ; conserver
   le JSON complet, les versions, le commit et l'identité du modèle. Mesurer
   précision, distribution des temps et coût total, transferts et index inclus.
4. Avant toute affirmation sur la qualité du modèle, intégrer le chemin dans une
   inférence contrôlée et comparer logits, perplexité et générations.
