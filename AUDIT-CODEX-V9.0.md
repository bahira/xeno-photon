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

## #31 XENO-SHARP-P (#P) — ✅ méthode vérifiée par ré-implémentation

`test_sharpp.c` n'étant pas fourni, je l'ai ré-écrit (`code/x_sharp_p.c`) depuis
la spec : énumération Gray O(M), passe 1 = E_min exact, passe 2 = somme fenêtrée
`[E_min, E_min+28/β]`, aimantations exactes, dégénérescence. La somme complète
non fenêtrée sert de référence brute sur la **même** instance.

Mesuré ici (M=20/24, référence complète disponible) :

```
M=24 β=4 : survivors=154 (0.000918%) | max_mag_err(vs full)=4.4e-16 | |F-Ffull|=9.2e-14
M=24 β=12: survivors=12          | max_mag_err(vs full)=1.0e-42 | |F-Ffull|=0
M=30 β=12: survivors=14 (1.3e-6%) | Omega_eff=6.00032 | S=1.791813 | GS_degeneracy=6
```

- La somme fenêtrée redonne **exactement** la somme complète (`|F-Ffull| ≤ 1e-13`,
  `max_mag_err ~ ε machine`) : c'est la preuve `max_mag_err = 1.78e-15` du document.
- À β=12, `Omega_eff` tend vers la dégénérescence du fondamental (2.00016 pour 2,
  6.00032 pour 6). Le `Omega = 2.00` (31b) et `Omega_GS_eff = 6.00` (31c) du
  document sont exactement ce comportement.
- `S = 1.791813` à M=30 est `ln 6 = 1.791759` + correction : valeur **universelle**
  pour un fondamental 6-dégénéré, cohérente avec le `S = 1.79189` annoncé.

Limite honnête : les `F` absolus (`-33.178247`, ...) dépendent de la matrice `J`,
non fournie, donc ne peuvent pas coïncider ; seules la méthode et les invariants
(dégénérescence, `S≈lnΩ`, erreur machine) sont comparables, et ils concordent.

## #32, #33, #35 — non re-vérifiés ici

| # | Système | Pourquoi |
|---|---|---|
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
