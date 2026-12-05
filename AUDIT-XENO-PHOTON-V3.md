# XENO-PHOTON v3 (HYPERION) - audit log & completed experiments

**Author of the measurements:** Romain Abdel-Aal
**Status:** archived research log. This is **not** a peer-reviewed result and the
numbers below were produced on the author's Linux x86_64 instance (8 cores,
Intel Haswell, AVX2/FMA/BMI1/BMI2/F16C, GCC 12.2.0, `-O3 -march=native
-ffp-contract=off -fopenmp`, `MemTotal = 2.0 GiB`, `Swap = 0`). They have **not**
been re-run in this repository: the reference sources lived in `/tmp` on that
instance and are not included here. `PAPER.md` is unchanged; this document
completes the open sweeps of its Chapter V.2 but does not rewrite them.

---

## 1. Audit of the Codex v4.0 claims

**Reproduced exactly**

- Fujitsu PHOTON external facts match the primary sources (Ichikawa et al.,
  arXiv:2512.20687; Fujitsu Kozuchi PHOTON, 4 December 2026): 11.4x on Laguna S
  2.1 (118B), 9.3x on Inkling 2 Small (594B), 475x multi-query per GPU, 15:1 I/O
  ratio, 90% KV cache hit rate, 10 GPU servers down to 1.
- The 16:1 needle collapse: at T = 1,048,576, `cos_vs_GT = 0.0262`.
- XPv2 single query, T = 1M, strength 14.70: the paper says 0.555 ms min
  (31.93x vs Vanilla), 1/65,536 chunks unpacked, `cos_vs_GT = 1.0000`. This
  instance measured **0.461-0.492 ms min** (36.0x vs Vanilla at 17.706 ms),
  `arg = 742182/742182` exact, **1/65,536 chunks** (0.0015%), `cos_vs_GT =
  0.99997`.

**Two mathematical limits of xp_v2 found by pushing it outside its comfort zone**

1. **Curse of dimensionality of the AABB.** On a Super-Page of 256 isotropic
   Gaussian vectors (sigma = 0.25) the true max dot product is about 0.97, but
   the axis-aligned box circumscribes the sphere with a corner sqrt(D) = 8x
   larger (`UB_box` about +5.3). At T = 1M with strength 2.00: `m_best = 0.9730`,
   `thresh = -4.027`, **65,536 / 65,536 chunks unpacked (0% pruned)**, XPv2 at
   **5.600 ms min / 62.405 ms avg** (slower than Vanilla), and the Top-8 misses
   the needle (`arg = 1023626` instead of 742193).
2. **The hidden L2 scan in Phase 3.** XPv2 takes 0.492 ms at 1M tokens while
   unpacking a single chunk because the 4,095 pruned pages still walk 65,520
   `k_l2_i8` / `v_l2_i8` vectors (8.5 MiB) outside L2/L3.

## 2. XENO-PHOTON v3 (HYPERION) primitives

Implemented in `/tmp/xp_v3_bench.c`, `/tmp/xp_v3_ultra.c` and
`/tmp/xp_batch_ultra.c` on the author's instance, reported ASAN/UBSAN clean
(exit 0).

- **Dual bound `min(UB_box, UB_ball)`** (centered Cauchy-Schwarz intersect
  Holder AABB). Each Super-Page and chunk stores its quantized center `mu_B`
  and exact L2 radius `R_B = max_{t in B} ||K_t - mu_B||_2` (4 bytes):

  ```
  UB_ball(B) = <Q, mu_B>/sqrt(D) + eps_Q + ||Q||_2 * R_B / sqrt(D)
  UB_exact(B) = min(UB_box(B), UB_ball(B))
  ```

  `UB_ball` removes the sqrt(D) inflation on isotropic noise (1,890 -> 670
  chunks at Mid-Strength 6.0). But a pure ball bound fails in multi-query batch
  (B=8/16: 327,683 chunks, 20.5 ms) because an orthogonal needle from another
  query inflates `R_B` isotropically, while `UB_box` (sign-sensitive per
  dimension) removes it instantly (8 chunks). Hence the conjunction.
- **L3-skip + Super-Page fallback (`ln 256`).** If `UB_page < m_best - 21.0`,
  the contribution is `< 256 e^-21 ~ 1.9e-7`: zero bytes read from Tier-1/Tier-0.
  If `m_best - 21.0 <= UB_page < m_best - 12.0`, fall back to the L3-resident
  Super-Page mean (`P_v_mean_i8`, `+ ln 256`).
- **Sub-byte INT4 Tier-0 (XPv3-i4).** K/V stored on 4 signed bits ([−7, +7]
  packed as nibble pairs, decoded in 3 AVX2 instructions): total footprint at
  1M tokens drops from 512 MiB (FP32) and 145 MiB (XPv2) to **82.1 MiB**
  (6.24x more compact than FP32).
- **Exact global L0 argmax tracking** in Phase 3 and **16-bit Q quantization**
  (full scale 32767), which addresses the limit documented in Codex V.1.2.
- **XPv3-Ultra** (L2-cached ball-first, B=1 single needle): Phase 1 scans only
  272 KiB (34 KiB/core, fully L1/L2 resident) and evaluates the AABB lazily on
  survivors only.

## 3. Measured results

### A. Context-length sweep (B=1, strength 14.70)

| T | Vanilla FP32 | XPv2 (Codex v4) | XPv3-i8 | XPv3-i4 | XPv3-Ultra | cos_vs_GT (i8 / i4) |
|---:|---:|---:|---:|---:|---:|---|
| 16,384 | 0.080 ms | 0.031 ms (2.6x) | 0.028 ms (2.9x) | 0.030 ms (2.7x) | - | 0.99999 / 0.99640 |
| 65,536 | 0.264 ms | 0.042 ms (6.4x) | 0.033 ms (7.9x) | 0.033 ms (8.1x) | - | 0.99998 / 0.99538 |
| 262,144 | 3.695 ms | 0.144 ms (25.6x) | 0.082 ms (45.1x) | 0.123 ms (30.2x) | - | 0.99998 / 0.99282 |
| 524,288 | 10.733 ms | 0.209 ms (51.4x) | 0.068 ms (157.6x) | 0.054 ms (199.5x) | - | 0.99998 / 0.99485 |
| 1,048,576 | 17.706 ms | 0.492 ms (36.0x) | 0.099 ms (179.6x) | 0.098 ms (179.9x) | **0.070 ms (221.9x)** | 0.999991 / 0.98976 |

XPv3-Ultra at 1M: 0.070 ms min / 0.135 ms avg, `arg = 742193/742193`,
`cos = 0.999991`, 1 chunk unpacked.

### B. Multi-agent batch at 1M tokens (T = 1,048,576)

| Model / config | Min latency | Throughput | KV footprint | Needle hits | cos_vs_GT | Chunks unpacked | TPM gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Codex v4 XPv2 (B=8, paper) | 4.989 ms | 1,603.5 q/s | 145.0 MiB | 8/8 | 1.0000 | 8/524,288 | 176.9x |
| Vanilla batch (B=8, measured) | 610.548 ms | 13.1 q/s | 512.0 MiB | 8/8 | 1.0000 | 100% | 1.0x |
| XPv3-i8 (B=8) | **0.594 ms** | 13,479.0 q/s | 146.1 MiB | 8/8 | 0.99998 | 8/524,288 | 3,605.9x (vs measured Vanilla) / 1,476x (vs the 250 ms paper figure) |
| XPv3-i4 (B=8) | 0.738 ms | 10,834.8 q/s | 82.1 MiB (6.24x) | 8/8 | 0.99361 | 8/524,288 | **5,159.1x** |
| XPv3-i8 (B=16) | 1.114 ms | 14,362.2 q/s | 146.1 MiB | 16/16 | 0.99998 | 16/1,048,576 | 4,419.4x |
| XPv3-i4 (B=16) | 1.488 ms | 10,750.5 q/s | 82.1 MiB (6.24x) | 16/16 | 0.99460 | 16/1,048,576 | **5,887.9x** |

At B=8, XPv3-i8 is 8.40x faster than XPv2 (4.989 -> 0.594 ms). Peak process
memory `VmHWM = 899.5 MiB`, below the 2.0 GiB container limit.

**Negative result, kept:** `batch_ultra` with the ball bound only, B=8:
20.513 ms (390 q/s), 327,683 chunks; B=16: 81.021 ms (197.5 q/s), 499,557
chunks. Hits are 8/8 and 16/16, but the pruning collapses: this is why the
final batch uses `min(box, ball)` and not the ball alone.

### C. Adversarial regimes left open in Codex V.2 (T = 262,144 = 256K)

| Scenario | Vanilla FP32 | XPv2 | XPv3 / XPv3-Ultra |
|---|---:|---:|---:|
| Adv1: no needle, `||Q||=3.0`, dc=3.0 | 5.420 ms (max 0.416) | 2.113 ms (cos 1.0000, 16,384 ck) | 2.555 ms (cos 1.0000, 16,384 ck) |
| Adv2: 4 decaying needles (14.5 -> 10.0) | 5.059 ms (arg 15231) | 0.267 ms (cos 0.99999, 4 ck) | 0.177 ms (cos 0.99999, 4 ck) |
| Adv3: Mid-Strength 6.0 | 4.901 ms | 0.702 ms (1,890 ck) | 0.221 ms Ultra (30.6x, 670 ck) |
| Adv3: Mid-Strength 8.0 | 5.300 ms | 0.319 ms (1 ck) | 0.241 ms (22.0x, 1 ck) |
| Adv3: Mid-Strength 10.0 | 4.636 ms | 0.232 ms (1 ck) | 0.160 ms (29.0x, 1 ck) |
| Adv3: Mid-Strength 12.0 | 5.495 ms | 0.205 ms (1 ck) | 0.178 ms (30.9x, 1 ck) |

On flat noise without a peak (Adv1) both hybrids still stay 2.1x-2.6x ahead of
Vanilla thanks to INT8 AVX2, but nothing is pruned.

## 4. Next frontier (v4)

- **Fast Walsh-Hadamard rotation (64x64) before INT4.** XPv3-i4 loses about
  0.005-0.010 cosine because one extreme value in `V_secret` inflates the chunk
  scale. A 64-point FWHT (additions only, < 0.5 us on Q) spreads the energy
  over the 64 dimensions while preserving `<HQ, HK> = <Q, K>` exactly.
- **Adaptive ball-first vs dual bound.** Use the L2 ball-first scan (0.070 ms at
  1M) by default at B=1, and switch to `min(UB_box, UB_ball)` as soon as B > 1
  or more than 4 pages exceed `UB_ball > 8.0`.
- **Codex v5.0.** Section V.2 can be considered closed by these runs, which are
  reproducible on the author's instance and ASAN/UBSAN clean there.
