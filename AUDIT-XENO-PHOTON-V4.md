# XENO-PHOTON v4 (HYPERION-X) - audit log

**Author of the measurements:** Romain Abdel-Aal
**Status:** archived research log, not peer-reviewed. The numbers below come
from the author's Linux x86_64 instance (8 cores, Intel Haswell, AVX2/FMA/BMI1/
BMI2/F16C, GCC 12.2.0, `-O3 -march=native -ffp-contract=off -fopenmp`,
`MemTotal = 2.0 GiB`, `Swap = 0`), reported ASAN/UBSAN clean. They have **not**
been re-run in this repository on that hardware. The portable build in
`code/xp_v4_portable.c` was compiled and run on a 2-core Windows machine; those
lower numbers are in `code/README.md`. `PAPER.md` is unchanged.

Two runs are pasted in the source material (a raw log and a narrative summary);
their timings differ by machine noise, their correctness columns (argmax, cos,
hits, chunks) agree.

---

## 1. Reproducibility audit of Codex v4.0 (xp_v2.c vs Vanilla FP32 vs PHOTON 16:1)

- Fujitsu PHOTON RecG (16:1) at T = 1,048,576, D = 64, strong needle (14.7000 at
  #742193): 3.925 ms vs 26.135 ms Vanilla, but `max_s = 1.0273` and
  `cos_vs_GT = 0.0262` - the semantics are destroyed.
- XPv2 on this instance: needle #742193 recovered, `cos_vs_GT = 0.99999`,
  1 / 65,536 chunks unpacked, 0.316-0.336 ms min (about 67x-83x vs Vanilla).
- XPv2 limits: at Strength = 0.825 (background reaches 1.1050 at token #77470),
  XPv2 returns `cos_vs_GT = 1.00000` but reports `max = 0.9730`,
  `arg = 1023626` instead of #77470, and unpacks 65,536 / 65,536 chunks. This is
  the Phase-2 argmax limitation documented in Chapter 5.1.
- The Chapter 5.2 sweeps (16K -> 1M, 256K adversarial) were measured here.

## 2. XPv4 (HYPERION-X) primitives

1. **Dual bound `min(UB_box, UB_ball)` + 16-bit Q quantization** ([-32767, 32767],
   twice as fine as 16383), halving `q_err_slack`. Each Super-Page and chunk uses
   both the Holder AABB and a centered Cauchy-Schwarz ball:

   ```
   UB_ball(B) = <Q, mu_B>/sqrt(D) + slack_Q + ||Q||_2 * R_B / sqrt(D)
   R_B = max_{t in B} ||K_t - mu_B||_2
   ```

   At Strength = 6.0 (256K) this opens 670 chunks instead of 1,890 (2.82x more
   selective).
2. **Cache-line packed SuperPage** (`XPv4SuperPage`, 64-byte aligned): L_q, U_q,
   k_mean_i8, v_mean_i8, scale, k_sc, v_sc, radius in one contiguous struct per
   page (~1.25 MiB at 1M tokens, L3 resident) instead of six separate arrays.
3. **Single-barrier OpenMP pipeline**: one `#pragma omp parallel` region from
   start to finish (`#pragma omp single` for the Top-8 merge), removing the
   second fork/join.
4. **Four-level skip** (zero-skip -> L3 Super-Page -> L2 chunk -> L0 exact) and a
   vectorized L0 kernel (`avx2_i8_dot4` + `fast_exp256_ps`, max rel err 3.38e-8).
   Pages below `m_best - 21.0` are skipped (256 e^-21 < 2e-7); between -21 and
   -(delta_cut + 7) the L3 mean + ln(256) is accumulated in cache.
5. **Exact L0 argmax tracking** (fixes the Ch. 5.1 bug, arg = 77470 recovered)
   and **INT4 Tier-0**: K/V on 4 bits, envelope still INT8, 82.2 MiB at 1M tokens
   (6.23x KV compression).

## 3. Measured results (8-core AVX2 silicon, ASAN/UBSAN clean)

### A. Single query B=1 at 1M tokens (needle #742193, score 14.7000)

| Architecture | Min latency | Avg | KV | Argmax | cos_vs_GT | Chunks | Gain |
|---|---:|---:|---:|---|---:|---:|---|
| Vanilla FP32 | 26.135 ms | - | 512.0 MiB | #742193 | 1.00000 | 65,536 / 65,536 | 1.0x |
| Fujitsu PHOTON RecG | 3.925 ms | - | 32.0 MiB | chunk #4841 | 0.02620 | 0 | 6.66x (broken) |
| XPv2 (Codex v4.0) | 0.316 ms | - | 145.0 MiB | #742193 | 0.99999 | 1 / 65,536 | 82.78x / 1.00x |
| XPv4-i8 | **0.025 ms** | 0.035 ms | 146.2 MiB | #742193 | 0.99999 | 1 / 65,536 | **1,028.6x** / 12.43x |

Confirmation run (20 shots): XPv4-i8 0.029 ms min / 0.035 ms avg vs XPv2
0.334 ms = 11.63x vs XPv2, 788.3x vs Vanilla.

### B. Multi-agent shared-KV batch at 1M tokens

| Batch | Architecture | Min (avg) | Throughput | KV | Hits | cos_vs_GT | Latency gain | TPM |
|---|---|---:|---:|---:|---|---:|---:|---:|
| B=8 | Vanilla FP32 | 739.221 ms | 10.8 q/s | 512.0 MiB | 8/8 | 1.00000 | 1.0x | 1.0x |
| B=8 | XPv4-i8 | 0.316 ms (0.354) | 25,310.0 q/s | 146.2 MiB (3.50x) | 8/8 | 0.99998 | 2,338.7x | 8,187.5x |
| B=8 | XPv4-i4 | 0.464 ms | 17,234.3 q/s | 82.2 MiB (6.23x) | 8/8 | 0.99361 | 1,617.9x | 10,071.3x |
| B=16 | Vanilla FP32 | 1506.369 ms | 10.6 q/s | 512.0 MiB | 16/16 | 1.00000 | 1.0x | 1.0x |
| B=16 | XPv4-i8 | 0.507 ms (0.540) | 31,530.3 q/s | 146.2 MiB (3.50x) | 16/16 | 0.99998 | 2,968.5x | 10,392.3x |
| B=16 | XPv4-i4 | 0.693 ms | 23,085.7 q/s | 82.2 MiB (6.23x) | 16/16 | 0.99460 | 2,533.4x | 15,770.3x |

For reference, XPv2 at B=8 in Codex v4.0 measured 4.989 ms / 1,603.5 q/s /
176.9x TPM; XPv4-i8 is 15.79x faster.

### C. Completion of the open Chapter 5.2 experiments

Context scaling (B=1, strength 14.70):

| T | Vanilla | XPv2 | XPv4-i8 | vs Van | vs v2 | cos |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 0.169 ms | 0.020 ms | 0.006 ms | 26.6x | 3.10x | 0.99999 |
| 65,536 | 0.734 ms | 0.041 ms | 0.009 ms | 85.2x | 4.73x | 0.99998 |
| 262,144 | 4.653 ms | 0.098 ms | 0.025 ms | 183.0x | 3.85x | 0.99998 |
| 524,288 | 9.804 ms | 0.226 ms | 0.019 ms | 503.6x | 11.60x | 0.99998 |
| 1,048,576 | 22.577 ms | 0.336 ms | 0.036 ms | 635.5x | 9.45x | 0.99997 |

`XPv4-i4` at 1M: 0.040 ms (558.9x), `cos = 0.98976`.

256K adversarial regimes:

- Adv1, smooth no-needle (`||Q|| = 3.0`, delta_cut = 3.0): Vanilla 5.238 ms,
  XPv2 1.727 ms (3.03x, ck = 16,384), XPv4-i8 1.443 ms (3.63x, cos 1.00000,
  ck = 16,384). Honest note: with 100% of chunks active and no signal, XPv4 is
  limited by INT8 memory bandwidth vs FP32, about 3.6x-4.4x.
- Adv2, 4 decaying needles (14.5, 13.0, 11.5, 10.0): Vanilla 5.652 ms
  (arg 15231), XPv2 0.111 ms (ck = 4), XPv4-i8 0.028-0.033 ms (154x-169.5x),
  arg 15231, cos 0.99999, ck = 4.
- Adv3, mid-strength:

  | Strength | XPv2 | XPv4-i8 | ck (v2 -> v4) |
  |---:|---:|---:|---:|
  | 6.0 | 0.295-0.412 ms | 0.159-0.190 ms | 1,890 -> 670 |
  | 8.0 | 0.118-0.139 ms | 0.063-0.066 ms | 1 -> 1 |
  | 10.0 | 0.125-0.147 ms | 0.066-0.077 ms | 1 -> 1 |
  | 12.0 | 0.100-0.123 ms | 0.055-0.072 ms | 1 -> 1 |

Peak RSS: 902.1-905.2 MiB (limit 2048 MiB, no swap).

## 4. Synthesis and the honest physical limit

The Codex v4.0 is reproducible and ASAN/UBSAN clean on this instance. XPv4
crosses the 10x barrier over XPv2 on the paper's target: 0.025-0.035 ms at 1M
tokens (11.6x-12.4x), 0.316 ms at B=8 (15.8x, 25,310 q/s), and 82.2 MiB in INT4
(15,770x TPM at B=16).

The physical limit is intact: if attention is completely flat (Adv1 /
Strength = 0.825) no geometric bound can prune the distribution, and the
ceiling is reading the Tier-0 layer (about 3.6x-4.2x vs Vanilla FP32). As soon
as a contrast exists (>= 6.0, realistic for retrieval / attention sink /
induction heads), XPv4 enters the 25x to 3,000x regime.
