# XENO-PHOTON v5.1 - three flagship use-cases

**Author of the measurements:** Romain Abdel-Aal
**Status:** archived research log, not peer-reviewed. The numbers come from the
author's Linux x86_64 instance (8 cores, Intel Haswell, AVX2/FMA/BMI1/BMI2/F16C,
GCC 12.2.0, `-O3 -march=native -ffp-contract=off -fopenmp`, 2.0 GiB RAM, no
swap), reported ASAN/UBSAN clean. They have **not** been re-run in this
repository. The shared XPv4 core is the one ported and tested on a 2-core Windows
machine in `code/xp_v4_portable.c` (see `code/README.md`). The three C sources
live on the author's instance and are not included here.

All three build on the same XPv4 router: `XPv4SuperPage` structs, the dual bound
`min(UB_box, UB_ball)`, the L3/L2/L0 hierarchy and the exact L0 argmax.

---

## Use-case 1 - Disaggregated CPU -> GPU KV-router

Tier-0 (128 MiB INT8) stays in CPU RAM while the 1.25 MiB index lives in CPU L3.
For each decode step the CPU router finds `m_best`, folds all pruned L3/L2
background pages into a 268 B summary (`bg_m`, `bg_l`, `bg_acc[64]`) and packs
only the surviving hot L0 chunks (2060 B per packet) into a PCIe scatter-gather
descriptor; the GPU receiver fuses them.

T = 1,048,576, D = 64, PCIe Gen4 x16 baseline 25 GB/s (21.47 ms for 512 MiB):

| Regime | CPU route | Hot chunks | PCIe payload vs 512 MiB | Reduction | End-to-end | Argmax / `cos_vs_GT` |
|---|---:|---:|---:|---:|---:|---|
| 1x strong needle (14.70) | 0.065 ms (0.118 avg) | 1 / 65,536 | 2,328 B | 230,615x | 331.7x | #742182 / 0.999984 |
| 4x decaying needles (14.5..10.0) | 0.270 ms | 4 / 65,536 | 8,508 B | 63,102x | 79.4x | #742182 / 0.999979 |
| 1x mid-strength needle (6.00) | 0.356 ms (0.447 avg) | 150 / 65,536 | 309,268 B | 1,736x | 58.3x | #742182 / 0.999966 |

Smoke (T = 8192): exit 0, hot chunks 1/512, `cos_GT = 0.999984`.

Reading: 10M-100M tokens can stay in CPU DRAM while only 2.3 KB - 302 KB per
query crosses PCIe instead of 512+ MiB. The PCIe time is a bandwidth model
(25 GB/s), not a measured transfer.

## Use-case 2 - Zero-build exact vector engine

A K-only dual-bound branch-and-bound search: 256 B cache-aligned
`VecSuperPage`, chunk radius, `avx2_i8_dot4`, a monotonic Top-K min-heap
threshold `tau_K`, and an exact FP32 rerank of the surviving candidates. Unlike
HNSW/IVF it guarantees 100% exact recall against brute force.

N = 1,048,576, D = 64, 60 multi-strength targets (15.0 down to 4.38):

| Query | FP32 brute force | XPv4 exact min (avg) | Throughput | Speedup | Chunks scanned | Exact recall |
|---|---:|---:|---:|---:|---:|---:|
| Top-1 | 31.018 ms | 0.071 ms (0.122) | 14,168 QPS | 439.5x | 1 / 65,536 | 100% (1/1) |
| Top-10 | 45.860 ms | 0.090 ms (0.144) | 11,152 QPS | 511.4x | 10 / 65,536 | 100% (10/10) |
| Top-50 | 47.774 ms | 0.559 ms (7.860) | 1,788 QPS | 85.4x | 2,840 / 65,536 | 100% (50/50) |

Zero-build index time 251.4 ms; index footprint (excluding the FP32 vectors)
77.75 MiB vs 256.0 MiB, 3.29x smaller.

Honest note: at Top-50 the 50th target drops to strength ~6.18, which widens the
branch-and-bound envelope to 2,840 borderline chunks and the average rises to
7.86 ms under OpenMP contention. Top-1 to Top-10 stay surgical at 0.07-0.09 ms.

Smoke (N = 8192): exit 0, recall@1/10/50 = 100%.

## What does NOT reproduce here (exact-recall claim)

Measured with `code/xp_uc2_vecdb_portable.c` on a 2-core Windows machine
(N = 1,048,576):

| Query | Brute force | XPv4 exact min (avg) | Chunks | Recall |
|---|---:|---:|---:|---:|
| Top-1 | 20.426 ms | 0.154 ms (0.181) | 1 / 65,536 | 100% (1/1) |
| Top-10 | 20.317 ms | 0.159 ms (0.189) | 9 / 65,536 | **90% (9/10)** |
| Top-50 | 20.485 ms | 0.684 ms (0.878) | 1,802 / 65,536 | 100% (50/50) |

The smoke run (N = 8192) also gives **88% (44/50)** at Top-50. A debug build
identified the Top-10 miss: `ref[9] id=166433 score=106.84` is never returned.

**Cause:** the per-thread Top-K heaps are merged *after* the parallel region
(deduplicated, then pushed), but the pruning uses the seed heap kept by thread
0. A true hit that a thread prunes before any heap in that phase has filled to
K is lost, and the merge cannot recover it. The `tau_K` threshold is therefore
not a strict lower bound on the true K-th score in all cases.

So the claim "100% exact recall" is **not verified**: it holds for Top-1 and
(for this dataset) Top-50, but fails at Top-10. A correct exact engine needs
the heap filled with a full pass before any pruning, or a certified lower bound
on `tau_K`, and a re-check against brute force for every K.

## Use-case 3 - Neural grain audio synthesizer

Indexes 1,048,576 micro-grains (4.37 hours at a 15 ms hop) of evolving harmonic
pads plus sharp isolated percussive transients. Pruned background pages go
through L3/L2 coarse synthesis (harmonic reverb), while high-contrast attacks
trigger exact L0 unpacking.

T = 1,048,576 grains, 15 ms real-time budget:

| Engine | Latency | `cos_vs_GT` | Peak (GT 1.625) | Attack preserved | L0 / L3 reverb |
|---|---:|---:|---:|---:|---|
| Pure PHOTON L2 (16:1) | - | -0.0954 | 0.026 | 1.6% | 0 / coarse |
| XPv4 grain looper | 0.066 ms (0.113 avg) | 0.99998 | 1.638 | 100.8% | 1 exact / 4,088 |

64-grain real-time stream (960 ms buffer): 19.81 ms of CPU synthesis, 2.06% CPU
load, 48.5x faster than real-time, 1.7 average L0 chunks per grain.

Honest note: the first prototype had a ternary-macro typo that dropped
`q_ball_mult` in `ub_ball`, giving `L0_ck = 0` and `cos = -0.095`. It was
diagnosed with a debug print (`m_best = 14.501`, Top-8 page 21) and fixed; the
numbers above are the fixed run. The initial broken output is not hidden.

Smoke (T = 8192): exit 0, `cos_GT = 0.99998`, 100% peak preservation.
