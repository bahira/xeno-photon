# Feuille de route : de prototypes prometteurs à des résultats solides

**État des lieux : 12 décembre 2026.** Ce document est une proposition de travail,
pas une certification. Il s'appuie sur les essais de cette session décrits dans
[`code/VALIDATION-EXPERIMENTALE.md`](code/VALIDATION-EXPERIMENTALE.md) et
[`code/AUDIT-INTER-REPOS.md`](code/AUDIT-INTER-REPOS.md). Les objectifs chiffrés
ci-dessous sont **proposés pour rendre les décisions mesurables** : ils ne sont
ni des normes universelles ni des performances déjà obtenues. Les ajuster au cas
d'usage, fixer les seuils avant de regarder les résultats et publier les échecs.

## 1. Ce que « solide » veut dire

Trois niveaux différents doivent être distingués :

1. **Résultat scientifique reproductible** : une affirmation précise, des sources,
   données, commandes et dépendances disponibles, un oracle pertinent, des erreurs
   et incertitudes rapportées, et une reproduction par une autre personne/machine.
2. **Prototype robuste** : tests automatisés et adversariaux, limites d'entrée
   explicites, absence de pannes connues sur la plage prise en charge, suivi des
   régressions et documentation utilisable.
3. **Prêt pour un usage critique ou de production** : intégration de bout en bout,
   sécurité et fiabilité adaptées, tests de charge longue durée, observabilité,
   maintenance, déploiement et retour arrière. Aucun nombre limité de tests ne
   prouve à lui seul une absence de bugs ou la sûreté d'un système.

Pour chaque affirmation, préciser **la fonction exacte, les entrées, la précision,
le domaine, la référence, la métrique, le matériel, le coût inclus et le statut**
(prouvé / vérifié empiriquement / approximatif / non testé). « Exact » peut
signifier égalité bit à bit, même classement que FP32, ou borne mathématique
admissible : ces notions ne sont pas interchangeables.

## 2. Inventaire honnête actuel

| Domaine | Ce qui a été observé ici | Ce qui manque avant une conclusion générale |
|---|---|---|
| XPv4 recherche | Oracle top-k synthétique et benchmark 1M réussis sur les cas choisis | Données réelles variées, adversaires numériques, plusieurs requêtes et plateformes, étude de latence complète |
| Attention XPv4 | Cas synthétiques proches en INT8 ; erreurs parfois élevées en INT4 | Activations de vrais modèles, attention intégrée, qualité de génération et calcul des erreurs sur de nombreux cas |
| Fonctions de partition | Exemple de 16 spins : transfert et force brute concordent ; une fenêtre peut omettre une masse importante | Code exact des moteurs du papier, bornes d'erreur et oracles indépendants sur plusieurs tailles ; pas de validation 320Q ici |
| XENO compression | Allers-retours sur corpus synthétique, harness et sanitizers passés | Corpus réels et modèles autorisés, flux malformés, interopérabilité, bornes mémoire et performance représentative |
| SuperSPEAR | Parité JS/WASM sur sigmoid et SiLU dans [-8,8] ; erreurs des variantes fast mesurées | Autres fonctions, domaines, plateformes, export C/Python, erreurs aux bords et impact réel en aval |
| Prototypes additionnels | Certains programmes v3/v4 et SHARP-P tournent | `test_sel.c`, `test_dream.c`, `test_lorenz.c` dépendent d'un `/tmp/xpv4_core.h` absent |
| GPU / Qwen | Notebook Colab préparé, syntaxe vérifiée | Exécution réelle non effectuée dans cette session, T4 et résultats à analyser |

Les chiffres existants sont des mesures locales, souvent sur données synthétiques.
Ils ne certifient ni tous les dépôts ni la sécurité, l'adéquation scientifique ou
les performances d'un produit complet. Les audits et documents des autres dépôts
sont des sources d'hypothèses, pas des reproductions indépendantes.

## 3. P0 — rendre chaque affirmation vérifiable

### 3.1. Créer un registre des affirmations

- Pour chaque dépôt/papier, extraire chaque affirmation substantielle : résultat,
  dataset, entrée, commande, métrique, référence, matériel, code et statut.
- Lier à un identifiant de commit immuable, aux fichiers sources, aux données et
  à leur licence. Archiver versions exactes, empreintes SHA-256 et résultats bruts.
- Séparer les observations originales, les réimplémentations et les reproductions
  indépendantes ; documenter les écarts et tests non exécutés.
- Indiquer pour les chiffres : minimum, médiane, distribution et nombre de mesures ;
  ne pas comparer un minimum à une moyenne ni un calcul brut à un coût complet.

**Terminé quand** chaque chiffre présenté comme résultat phare est traçable à
une commande et à un artefact, ou clairement étiqueté « non reproduit ».

### 3.2. Restaurer les dépendances manquantes

- Retrouver la version exacte de `xpv4_core.h` et vérifier son origine et sa
  licence ; si elle n'existe plus, réimplémenter sous un nom distinct, sans
  prétendre reproduire l'original bit à bit.
- Supprimer les chemins absolus `/tmp/...` du code distribuable, documenter les
  includes et figer un build reproductible.
- Exécuter `test_sel`, `test_dream`, `test_lorenz` contre des références
  exhaustives sur de petites instances, ajouter des assertions et des codes de
  sortie non nuls en cas d'échec. Ne pas confondre « programme terminé » et
  « résultat correct ».

**Terminé quand** un clone propre compile et que chaque résultat est confronté à
un oracle disponible ; sinon marquer explicitement les parties bloquées.

### 3.3. Reproduction automatisée

- Fournir une commande de setup, une suite rapide CI et une suite lourde facultative,
  avec seeds, nombre de threads, contraintes CPU et dépendances enregistrés.
- Tester au minimum GCC et Clang, x86-64 AVX2, puis d'autres plateformes annoncées ;
  identifier les chemins AVX-512 exécutés ou sautés. Ajouter un chemin scalaire si
  le produit doit fonctionner sans AVX2.
- ASAN, UBSAN et, quand applicable, tests de threads/race conditions et détection
  des fuites ; tests déterministes à plusieurs nombres de threads.
- Répéter sur une deuxième machine et faire reproduire les principaux résultats
  par une personne indépendante.

**Terminé quand** la CI échoue sur une régression connue et que deux environnements
indépendants reproduisent les propriétés déclarées ; les durées absolues peuvent
varier et doivent être présentées comme telles.

## 4. P0 — vérifier la justesse selon chaque famille

### 4.1. XPv4 : recherche vectorielle top-k

- Définir l'oracle : calcul exact mathématique, FP64, ou même ordre de réduction
  FP32 ; fixer les règles en cas d'égalité de score et de scores très proches.
  L'oracle doit être suffisamment indépendant de l'implémentation testée.
- Tester de multiples seeds, requêtes et tailles (petites jusqu'à 1M et au-delà si
  promis), K = 1, 10, 50, limites de page et chunk, ensembles non multiples des
  tailles de bloc si pris en charge, et mises à jour si annoncées.
- Construire des cas adversariaux : quasi-égalités, vecteurs identiques, zéros,
  très petites/grandes valeurs finies, échelles et signes variés, clusters,
  distribution uniforme, données hors distribution et bruit. Définir le
  comportement pour NaN/Inf et les entrées invalides.
- Contrôler séparément la validité des bornes AABB/boule et du slack numérique,
  la sélection quantifiée et le rerank ; utiliser FP64/arithmétique d'intervalle
  ou bornes conservatrices pour vérifier les coins. Tracer les faux négatifs.
- Tester des embeddings réels autorisés (ex. corpus public et modèle documenté),
  sans entraîner/choisir les paramètres sur le même jeu que le jeu d'évaluation.

**Critère proposé si la recherche est annoncée exacte** : zéro résultat top-k
incorrect sur les jeux de régression, avec gestion explicite des égalités et de
la précision. Cela ne remplace pas une preuve pour tous les flottants : fournir
une preuve des bornes sous hypothèses explicites ou qualifier l'exactitude.

### 4.2. Attention et modèles réels

- Exécuter le notebook Qwen 2.5 0,5B sur T4, enregistrer versions et poids,
  checksum, prompts, positions, couches, têtes, tailles, RoPE, masques et mapping
  GQA. Vérifier d'abord les activations reconstruites contre celles de l'attention
  originale du modèle. La comparaison isolée d'une tête ne valide pas la génération.
- Couvrir plusieurs prompts non répétitifs, domaines, positions et longueurs,
  signal fort/faible et têtes présentant une attention diffuse. Tester INT8,
  INT4 et plusieurs seuils, en rapportant pour chaque cas l'erreur L2 absolue et
  relative, cosine, max absolu, argmax, masse d'attention écartée et blocs ouverts.
- Intégrer XPv4 dans **une couche**, puis plusieurs, avec cache causal et RoPE
  corrects ; comparer les logits, top-k de tokens, perplexité et générations
  déterministes contre une référence avec même précision et mêmes conditions.
- Définir des budgets d'erreur **avant l'essai**, par usage : sortie attention,
  variation de perplexité/qualité, taux d'argmax différent, seuils p95/p99 et
  pire cas. Évaluer des tâches réelles autorisées, longues et courtes, hors des
  données de calibration. Publier aussi les cas où INT4 échoue aux budgets.
- Exécuter un baseline T4 optimisé réellement comparable. Ne pas comparer
  directement le temps d'une requête CPU XPv4 à une attention GPU et appeler le
  ratio une accélération GPU. Prendre en compte transferts, préfill, construction
  et actualisation de l'index et génération token par token.

**Terminé quand** le test de reconstruction est validé, les budgets sont tenus
sur un jeu indépendant et le coût de bout en bout est mesuré, ou quand les
limites sont explicitement acceptées pour une application donnée.

### 4.3. Fonctions de partition, spins et bornes

- Obtenir les sources et spécifications exactes des quatre moteurs du papier ;
  retrouver les équations perdues dans les copies texte et définir explicitement
  scores, énergie, signe, β, normalisation, domaine et convention d'entropie.
- Sur tailles énumérables, comparer un oracle FP64 indépendant, le calcul complet,
  la valeur exacte sur fenêtre et le résultat élagué : `log Z`, énergie moyenne,
  entropie, argmax/état fondamental et masse exclue.
- Distinguer l'absence de faux négatifs **dans la fenêtre** de l'erreur sur toute
  la somme. Établir une borne certifiée sur la masse exclue : par région élaguée,
  majorer sa contribution par sa cardinalité multipliée par `exp(β U)` ; additionner
  ces bornes en log-espace et rapporter une borne sur l'erreur totale. Si cette
  borne est trop lâche, rapporter « non certifié » plutôt que « exact ».
- Balayer β/température, taille et concentration, notamment les régimes où la
  fenêtre retient trop d'états ou exclut une masse importante ; tester bruit,
  couplages de rang annoncé et cas de représentation non exacte.
- Pour les échelles non énumérables, distinguer validation d'une petite instance,
  preuve conditionnelle des bornes et hypothèse de faible masse de queue. Vérifier
  les identités `S = log Z − β⟨score⟩`, `0 ≤ S ≤ log |S|` lorsque applicables.

**Terminé quand** le résultat est comparé à un oracle à taille traitable et que
l'erreur hors fenêtre est bornée ou explicitement laissée ouverte.

### 4.4. XENO : compression sans perte

- Tester `decode(encode(x)) == x` bit à bit sur fichiers réels autorisés : poids
  BF16/FP32, textes, données numériques, archives et bruit incompressible ;
  conserver des hashes et déclarer licences et provenance.
- Tester toutes les tailles de blocs, cas incomplets, zéros, données aléatoires,
  valeurs FP spéciales et formats ; vérifier les tailles en pire cas et les
  dépassements d'entier ou d'allocation.
- Fuzzing encodeur/décodeur, troncature, fichiers corrompus/malveillants,
  limites mémoire/temps, lectures hors limites ; ASAN/UBSAN et format versionné.
  Définir explicitement comportement et messages d'erreur sur données invalides.
- Comparer codecs reconnus sur le même corpus et mêmes conditions : taille totale
  incluant les en-têtes, débit d'encodage/décodage, mémoire pic, niveaux et
  réglages, latence et coût I/O ; inclure les cas où XENO perd.
- Tester interopérabilité et stabilité du format entre compilateurs, architectures
  et versions. La compression BF16 sans perte ne démontre pas la qualité ou
  performance d'une inférence compressée.

**Critère proposé** : aucun bit différent sur le corpus et les tests de régression,
aucun crash/lecture hors limites connu dans le domaine pris en charge ; la
résistance à des entrées arbitraires doit être évaluée, pas supposée.

### 4.5. SuperSPEAR : fonctions approchées et exports

- Définir pour chaque noyau la fonction de référence, le domaine d'entrée,
  les erreurs absolues **et relatives**, le comportement aux zéros et aux limites,
  les valeurs NaN/Inf et le format (FP16/32/64).
- Comparer JS, WASM, C, Python/PyTorch et, si promis, GPU aux mêmes vecteurs de
  test, dont bords, extrêmes et points aléatoires ; comparer aussi à une référence
  haute précision quand nécessaire. La parité entre exports ne prouve pas leur
  précision par rapport à la fonction visée.
- Séparer variantes `precise` et `fast` et publier max, p95/p99, distribution des
  erreurs et domaine ; fixer pour chaque usage des tolérances appropriées.
- Benchmarker chaque backend avec même dtype, batch, échauffement et baseline
  optimisée ; distinguer estimation de nombre d'opérations et vitesse mesurée.
- Évaluer les approximations dans un modèle ou une application réelle : sorties,
  stabilité, convergence et qualité ; vérifier les régressions à l'entraînement
  si l'usage l'annonce.

**Terminé quand** chaque noyau publié a une fiche de domaine, d'erreur, de
performance et de parité, et que les usages ne dépassent pas ces domaines.

## 5. P1 — protocole de performance comparable

1. **Environnement** : CPU/GPU exacts, RAM, OS, versions, flags, fréquence et
   limites de ressources ; préciser contention, nombre de threads, affinité et
   éventuel throttling. Indiquer si les données tiennent en cache.
2. **Données** : taille, dimension, distribution, seeds, nombre et nature des
   requêtes, provenance et licence. Inclure corpus réel et cas défavorables.
3. **Baselines** : version, précision, nombre de threads et optimisation
   comparables ; inclure un baseline simple et une implémentation reconnue.
4. **Chronométrage** : échauffement, synchronisation GPU, multiples répétitions
   et runs indépendants ; afficher médiane, p95/p99, dispersion et nombre de
   mesures. Ne pas construire une conclusion sur un seul minimum.
5. **Coût complet** : construction/actualisation d'index, conversions, mémoire
   totale incluant FP32 conservé, transferts CPU/GPU, requêtes et batchs.
   Calculer le seuil d'amortissement seulement quand il est positif :
   `coût_index / (temps_baseline − temps_XP)` pour des requêtes comparables.
6. **Validité** : rapporter précision et qualité au même point que chaque
   vitesse, échecs compris. Une configuration moins exacte ne doit pas être
   présentée comme une accélération équivalente sans quantifier la perte.
7. **Reproduction** : enregistrer les résultats bruts et script d'analyse ;
   reproduire sur au moins une autre machine et une autre charge.

## 6. P1 — sécurité, API et exploitation

- Définir les entrées valides, tailles maximales, ownership mémoire et durée de
  vie des handles ; rejeter dimensions incorrectes, allocations impossibles,
  invalidité numérique et appels concurrents non pris en charge.
- Examiner les APIs C/ctypes pour dépassements, use-after-free, corruption mémoire,
  gestion d'erreurs, compatibilité ABI, alignement et comportement multi-thread.
- Fuzzing des parsers et limites de ressources ; revue indépendante de sécurité
  si traitement de données non fiables. Signaler qu'un succès sanitizer ne
  certifie pas la sécurité.
- Le dashboard expérimental écoute sur `0.0.0.0` sans authentification : le
  garder en environnement de confiance ; pour une exposition réelle, ajouter
  authentification, isolation, limitation des ressources et revue de sécurité.
- Si usage production : observabilité, métriques d'erreur et de latence,
  détection de dérive, versionnage des modèles/index/formats, sauvegarde,
  limites, tests de charge et stabilité prolongée, gestion d'incidents et rollback.

## 7. P2 — revue externe et publication

- Faire auditer indépendamment les preuves et le code, notamment les bornes
  flottantes et la masse de queue ; conserver les objections et réponses.
- Fournir un paquet d'artefacts figé (sources, scripts, petites données autorisées,
  dépendances, environnement, sorties, instructions, licences), ainsi qu'une
  archive durable. Ne pas redistribuer de poids ou corpus sans permission.
- Séparer les preuves mathématiques des résultats empiriques et des promesses ;
  vérifier que les titres et résumés n'exagèrent pas le champ démontré.
- Faire reproduire par au moins une équipe externe, puis déposer une version
  corrigée avec toutes les divergences. Une revue externe ne garantit pas non plus
  l'absence d'erreurs.

## 8. Plan concret de livraison

| Priorité | Livrable | Dépendance / résultat attendu |
|---|---|---|
| P0 | Exécuter le notebook Qwen sur T4 et conserver JSON + environnement | Valider d'abord extraction des têtes ; résultats réels, pas encore intégration complète |
| P0 | Retrouver `xpv4_core.h` ou réimplémenter proprement | Les trois démonstrations ne compilent pas actuellement |
| P0 | Suite top-k adversariale avec oracle FP64 et données réelles | Définir la sémantique des égalités et des limites numériques |
| P0 | Tests des queues de partition avec borne de masse | Sources des moteurs originaux et hypothèses explicites |
| P1 | Benchmarks reproductibles coût complet | Baselines, seeds, répétitions, mémoire et indexation |
| P1 | Fuzzing XENO et tests d'interopérabilité | Spécification/version de format et corpus autorisé |
| P1 | Audit SuperSPEAR multi-backend et budgets par noyau | Domaines et références haute précision |
| P1 | Intégration réelle Qwen + évaluation aval | Après validation isolée de l'attention et accès modèle |
| P2 | Reproduction externe et évaluation de sécurité | Après disponibilité des artefacts et protocoles |

### Critère de décision

Une fonctionnalité est **prête pour une application donnée** seulement si ses
hypothèses et budgets de qualité, de sécurité, de latence et de mémoire sont
définis, testés sur une charge représentative, acceptés par ses responsables et
surveillés en exploitation. Ce statut ne se transfère pas automatiquement aux
omissions, aux autres modèles, domaines ou machines.
