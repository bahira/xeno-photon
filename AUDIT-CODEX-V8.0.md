# AUDIT-CODEX-V8.0 — couverture réelle de la monographie

But : dire, pour chaque partie de `CODEX-V8.0.md`, ce qui a été **indépendamment
vérifié sur cette machine** et ce qui ne l'est pas. Machine ici : Intel i7-7660U,
**2 cœurs**, 16 GiB, Windows 10 + WSL Ubuntu (gcc 13.3), **pas de GPU, pas de
`nvcc`, pas d'AVX-512**. La monographie, elle, a été produite sur Haswell 8 cœurs
+ Tesla T4.

Légende : ✅ vérifié ici · ⚠️ partiel (exactitude oui, gains non comparables) ·
❌ non reproduit (GPU/modèle/source absent) · 📐 spécification seulement.

## Réponse courte : « a-t-on tout intégré ? »

- **Intégré et vérifié** : l'algèbre (bornes duales), le QUBO exact, et **presque
  tous les relèvements** (attention, FGT, Hopfield, ROCS, Sharpe, OMP, CRISPR,
  Shannon, CVP/lattice, splat-ray, sonar, KV-router, moteur vectoriel exact, MoE,
  TriStream, quantique 20q, grain-audio, symreg, raisonneur 6-sauts, policy-brain,
  plato-telepathy, lattice-sieve) en **D=128**, chacun avec oracle force brute.
- **Non intégré** : la couche récurrente (LoopLM / LAST / Mesa-Optimization /
  Loop-CG), le manifold vocal XENO-SOUL, l'exécution réelle du kernel CUDA
  `__dp4a`, et l'assemblage XENO-Singularity (Partie VI) qui reste une
  **spécification**, pas un système exécuté.

## Partie I & II (math)

| Élément | Statut | Preuve ici |
|---|---|---|
| UB_box / UB_ball / conjonction duale, protocole 4 niveaux | ✅ | bornes implémentées dans `xpv4-d128` et prouvées valides (les marges Δ_cut restent heuristiques) |
| Oracle thermo F(β), S(β) | ✅ | `xpv4-hopfield-thermo` |
| Décomposition CUDA 15-bit `__dp4a` | ⚠️ | `xpv4-cuda-d128` : kernel écrit, **algorithme validé en CPU** (`hostsim.c`, argmax match, 0 violation) ; pas compilé/exécuté sur GPU |
| Relèvements (FGT, splat Veronese, QUBO 20+K, Dinkelbach ROCS/Sharpe/OMP) | ✅ | ports D=128 correspondants, `dlogZ≈0`, cos≈1 vs force brute |

## Partie III (LoopLM / LAST / Mesa / Plato)

| Élément | Statut | Note |
|---|---|---|
| 3.1 LoopLM-1M KV unique (27.9×) | ❌ | nécessite 1M KV + boucle de transformer ; non exécuté |
| 3.2 LAST-AUDIO / Self-Healing | ❌ | dépend d'un encodeur Whisper gelé |
| 3.3 LOOP-CG (GC in-context) | ❌ | non exécuté |
| 3.4 Adjoint Plato's Key (0 rebuild) | ⚠️ | `xpv4-plato-d128` : Procrustes rectangulaire vérifié (cos≈0.999992, contrôle naïf 0.059), mais pas sur 1M KV réels ni 2 modèles |
| 3.5 XENO-SOUL manifold vocal | ❌ | Kokoro-82M absent |

## Partie IV.1 (ledger CPU)

Rappel : les gains (`×`) et les temps de la monographie viennent d'un Haswell
8 cœurs en D=64 ; ici on est en D=128 sur 2 cœurs, donc **seule l'exactitude est
comparable**, pas les speedups.

| # | Système | Dépôt ici | Statut |
|---|---|---|---|
| 1,2,3 | LLM D=64/D=128, INT4 | `xpv4-d128` | ⚠️ D=128 GQA exact (cos=0.99998) ; INT4 vérifié (299→171 MiB), pas les 82.2 MiB D=64 |
| 4 | KV router / vec search / audio | `xpv4-kvrouter-d128`, `xpv4-exact-vec-d128`, `xpv4-grain-audio-d128` | ⚠️ exact, gains non comparables |
| 5 | Hopfield / Thermo / FGT 63D | `xpv4-hopfield-d128`, `xpv4-hopfield-thermo`, `xpv4-fgt-d128`, `xpv4-fgt-63d` | ⚠️ exact |
| 6 | Policy / Raisonneur 6-sauts / XENO-SORT | `xpv4-policy-d128`, `xpv4-reasoner-d128`, `xpv4-xenosort-d128` | ⚠️ XENO-SORT = **négatif honnête** (−2.5 % rayon) |
| 7 | CRISPR / Shannon / CVP / Splat | `xpv4-crispr-d128`, `xpv4-shannon-d128`, `xpv4-lattice-d128`, `xpv4-splatray-d128` | ⚠️ exact (splat/sonar gros % de chunks en D=128, attendu) |
| 8a | QUBO 20Q & 24Q | `xpv4-ising-20q`, `xeno-codex-v8-repro` | ✅ 24Q EXACT_MATCH |
| 8b | QUBO 30Q | — | ❌ (36Q fait à la place) |
| 8c | QUBO 32Q | `xeno-codex-v8-repro` | ✅ E_min reproduit |
| 9 | ROCS | `xpv4-rocs-d128` | ⚠️ exact |
| 10 | Sharpe | `xpv4-sharpe-d128` | ⚠️ exact |
| 11 | OMP | `xpv4-omp-d128` | ⚠️ **négatif** : le BF OMP lui-même ne retrouve pas le support (limite de l'algo, pas de XPv4) |
| 12 | LoopLM-1M | — | ❌ |
| 13 | LAST-AUDIO | `xpv4-grain-audio-d128` (partiel) | ❌/⚠️ |
| 14 | LOOP-CG | — | ❌ |
| 15 | Plato telepathy | `xpv4-plato-telepathy`, `xpv4-plato-d128` | ⚠️ le Procrustes est vérifié, la chaîne 1M/2 modèles non |

## Partie IV.2 (GPU T4)

❌ **Tout le bloc GPU est non reproduit** : pas de GPU ni `nvcc` ici. Le kernel
CUDA existe (`xpv4-cuda-d128`) et son algorithme est validé en CPU seulement. Les
vitesses CUDA, les cos/hits T4, ROCS T4, et les expériences Plato's Key / SOUL sur
modèles réels restent non vérifiés de mon côté.

## Parties V & VI

- **V (archéologie)** : 📐 observations qualitatives (Whisper, anisotropie N=3,
  homophones, hook KV). Non reproduites ici ; cohérentes avec la littérature,
  mais non mesurées.
- **VI (XENO-Singularity)** : 📐 **spécification**. Les cinq organes et la boucle
  d'agency ne sont pas un système exécuté dans ce document ; ce sont des
  cellules de notebook décrites.

## Autres éléments vérifiés séparément

- **CUDA D=128** : `xpv4-cuda-d128` (kernel non compilé, algo validé CPU).
- **AVX-512** : `xpv4-avx512` (AVX2 vérifié, AVX-512 compilé/désassemblé seulement).
- **QUBO 36Q/40Q certifiés optimaux** : `xpv4-qubo-verify`.
- **Lean** : `xeno` (`zigzag_surjective`, `zigzag_bijective`, exit 0).
- **libxpv4 + binding PyTorch** : `xeno-photon` (ctypes PASS, argmax MATCH).
- **5 systèmes v8.0 en ASAN/UBSAN + `-Werror`** : `xeno-codex-v8-repro`.
- **GWT-SWARM (IRLS + workspace)** : `xeno-gwt-swarm-d64` (ré-implémentation).

## Ce qu'il faudrait pour tout fermer

1. **GPU T4 + CUDA 13 + modèles** (Whisper, Qwen2.5-1.5B, SmolLM2-1.7B, Kokoro,
   SigLIP2) : seul moyen de vérifier IV.2, III.1–3.5 et VI.
2. **Les sources des variantes** (Schrödinger affiné, diffusion 0.65,
   hyperbolique 0.75) et le notebook T4.
3. Le **code du LoopLM / LAST / LOOP-CG**, non fourni.

Tant que ces trois choses manquent, les chiffres concernés restent **annoncés,
non reproduits ici**.
