# Laboratoire XPv4

Depuis la racine du dépôt, avec Python 3, GCC, OpenMP et un CPU AVX2/FMA :

```sh
python3 dashboard/server.py
```

Ouvrir le port 8000 (variable `PORT` pour le modifier). Le serveur exécute une
liste fixe de programmes locaux, un seul test à la fois, puis transmet leur
sortie en SSE. Il est destiné à un environnement de confiance : il écoute sur
`0.0.0.0` pour l'aperçu et ne propose pas d'authentification. Ne pas l'exposer
sur Internet comme service public. Le dossier `/tmp` reçoit les exécutables et
la bibliothèque compilés ; rien n'est téléchargé. Voir
[`code/VALIDATION-EXPERIMENTALE.md`](../code/VALIDATION-EXPERIMENTALE.md) pour
la portée et les limitations des résultats.
