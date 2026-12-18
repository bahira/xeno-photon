# Chapter V sweeps - measured (2026-12-18)

`PAPER.md` listed the context-length scaling sweep and the 256K adversarial
regimes as open and unverified. They were run here with the portable builds
(`xp_v3_portable.c`, `xp_v4_portable.c`), `OMP_NUM_THREADS=2`, in WSL2 on a
shared machine: **correctness numbers are exact; timings are indicative**.

## XPv4 (xp_v4_portable) - all MSR-coded regimes

### 1. Verification, T = 1,048,576, D = 64
| Strength | Vanilla | PHOTON RecG | XPv2 (Codex) | XPv4-i8 |
|---|---|---|---|---|
| 0.825 | 83.54 ms (max 1.143) | 3.86 ms (21.6x) cos_GT 1.0000 | 112.09 ms (0.75x) arg ok | 47.95 ms (1.74x) arg ok cos_GT 1.00000 |
| 14.70 | 48.21 ms (max 14.700) | 4.14 ms (11.7x) **cos_GT 0.0284** | 2.15 ms (22.5x) arg ok | **0.130 ms (371.1x)** arg ok cos_GT 0.99999 |

The strong-needle row is the recall problem of item 7 reproduced on the
reference algorithm itself: PHOTON's coarse pruning returns cos 0.0284 against
ground truth, while the exact XPv4 bounds stay at 0.99999.

### 2. Context scaling 16K -> 1M
| T | Vanilla | XPv4-i8 | XPv4-i4 |
|---|---|---|---|
| 16384 | 0.545 ms | 37.3x cos 0.99999 | 36.8x cos 0.99640 |
| 65536 | 1.826 ms | 84.5x cos 0.99998 | 94.6x cos 0.99538 |
| 262144 | 9.683 ms | 81.9x cos 0.99998 | 50.3x cos 0.99282 |
| 524288 | 55.181 ms | 470.4x cos 0.99998 | 465.7x cos 0.99484 |
| 1048576 | 48.563 ms | 283.5x cos 0.99997 | 227.2x cos 0.98976 |

### 3. Shared-KV multi-query batch at 1M
| B | Vanilla | XPv4-i8 | XPv4-i4 |
|---|---|---|---|
| 8 | 421.7 ms (19.0 q/s, 512 MiB) | 2.92 ms (2739 q/s, 146 MiB) hits 8/8 | 3.28 ms (2439 q/s, 82 MiB) hits 8/8 |
| 16 | 929.5 ms (17.2 q/s, 512 MiB) | 5.49 ms (2914 q/s, 146 MiB) hits 16/16 | 5.98 ms (2678 q/s, 82 MiB) hits 16/16 |

### 4. Adversarial / diffuse at 256K
No-needle (||Q||=3, dc=3): XPv4 4.98 ms (3.44x) cos 1.00000, 16384/16384 chunks
(no pruning is possible - the correct behaviour). 4x decaying needles: 72.0x,
arg exact. Strength 6/8/10/12: 11.6x/24.2x/24.7x/24.9x, arg exact every time.

Peak process memory: 889.7 MiB (container limit 2048 MiB).

## XPv3 (xp_v3_portable)
- Bound invariant check: **0/20000 violations** (ideal ball UB >= true max).
- Scaling 16K -> 1M: 40.8x -> 270.2x, cos 0.99997-0.99999, arg exact at every T,
  one chunk kept out of 1024-65536.
- 256K no-needle adversarial: cos 1.0000, 16384/16384.
- 256K mid-strength 6.0: 19.4x, arg exact, 688/16384 chunks.

## Reproduce
```sh
cd xeno-photon/code
gcc -O3 -march=native -fopenmp xp_v4_portable.c -o /tmp/xp_v4 -lm && OMP_NUM_THREADS=2 /tmp/xp_v4
gcc -O3 -march=native -fopenmp xp_v3_portable.c -o /tmp/xp_v3 -lm && OMP_NUM_THREADS=2 /tmp/xp_v3
```
