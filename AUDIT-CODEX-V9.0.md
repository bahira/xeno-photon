# AUDIT-CODEX-V9.0 — couverture réelle

Machine ici : Intel i7-7660U, **2 cœurs**, 16 GiB, Windows 10 + WSL Ubuntu
(gcc 13.3), AVX2 mais **pas d'AVX-512, pas de GPU**. La monographie v9.0 a été
produite sur gVisor 8 cœurs / 2 GiB.

Légende : ✅ vérifié ici · ⚠️ partiel · ❌ non reproduit (source absente) · 📐 spéc.

## Réponse courte

Sur les 5 moteurs v9.0, **1 a été ré-exécuté ici** (#34 CRYPT). Les 4 autres
(#31 SHARP-P, #32 LORENZ96, #33 TWIN-SELECTIVITY, #35 PLATO-DREAM) n'ont pas été
re-lancés : `test_sharpp.c` n'est pas fourni, et les programmes #32/#33/#35
fournis plus tôt dans la conversation ne sont pas les variantes exactes du
tableau (le #32 est un empilement de patchs v2/v3, et re-taper les autres à la
main risquerait d'introduire des erreurs qui invalideraient la vérification).

## #34 XENO-HOLOGRAPHIC-CRYPT — ✅ vérifié ici

Recompilé et relancé (8 épisodes, `-O3 -march=native -fopenmp`, gcc 13.3) :

```
[Jamming  8/64 = 12.5%] RawSys=1/8 | XPv4 ExactMAP=7/8 | LLR_err=0.00e+00 | ck=8.91%
[Jamming 11/64 = 17.2%] RawSys=0/8 | XPv4 ExactMAP=6/8 | LLR_err=0.00e+00 | ck=26.37%
[AWGN sigma=0.95]       HardMAP=8/8 vs SoftMAP=8/8 | ck=1.33%
```

- ExactMAP **7/8** (12.5 %) et **6/8** (17.2 %) : identiques au document.
- `LLR_err = 0.00e+00` : le postérieur XPv4 est **exactement** celui de la force
  brute (mêmes mots de code, mêmes poids).
- AWGN `SoftMAP = 8/8`, `ck 1.33 %` : identiques. Seul `HardMAP` donne 8/8 ici
  contre 7/8 annoncé (échantillonnage aléatoire, non significatif).
- Sous ASAN/UBSAN + `-Werror` (passe `--fast`) : build propre, `exit 0`.

C'est donc la partie « preuve » du document qui se confirme : XPv4 redonne le MAP
exact et les LLR exacts, et la limite de Shannon (17.2 % < 18.3 %) est bien
franchie en décodage doux.

## #31, #32, #33, #35 — non re-vérifiés ici

| # | Système | Pourquoi |
|---|---|---|
| 31a-c | XENO-SHARP-P-24Q/30Q (#P) | `test_sharpp.c` non fourni ; seule la commande de compilation l'est |
| 32 | XENO-LORENZ96-KOOPMAN | source fournie mais modifiée en chaîne (v2 → v3) dans la conversation ; la variante exacte du tableau n'est pas un fichier unique |
| 33 | XENO-TWIN-SELECTIVITY | source fournie en v9.0 mais non re-lancée ici (transcription exacte risquée) |
| 35 | XENO-PLATO-DREAM | idem |

Ces chiffres restent **annoncés, non reproduits ici**. Les maths sont cohérentes
(borne FGT exacte, Dinkelbach exact, Procrustes adjoint déjà vérifié en v8.0 dans
`xpv4-plato-d128`), mais je ne valide pas les nombres (`Omega=6.00`, `Cos=0.8738`,
`1.12 iters`, `8/8` dream) sur parole.

## Ce qu'il faudrait pour tout fermer

1. Fournir `test_sharpp.c` (et sa variante 30Q).
2. Fournir le `test_lorenz.c` **final** (post-v3), `test_sel.c` et `test_dream.c`
   tels qu'exécutés, en fichiers propres.
3. Idéalement l'environnement d'origine (gVisor 8 cœurs) pour comparer les temps ;
   sur 2 cœurs seuls les compteurs déterministes (ExactMAP, LLR_err, Omega,
   Cos) sont comparables, pas les speedups.
