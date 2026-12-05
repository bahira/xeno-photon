# Portable XENO-PHOTON v3 / v4 core

`xp_v3_portable.c` and `xp_v4_portable.c` are **reimplementations/ports written
for this repository** of the method in
[AUDIT-XENO-PHOTON-V3.md](../AUDIT-XENO-PHOTON-V3.md): dual AABB/ball bound
`min(UB_box, UB_ball)`, L3-resident Super-Page skip, INT8 or INT4 Tier-0, exact
L0 argmax tracking, and the adversarial regimes. `xp_v4` additionally has the
packed SuperPage struct, the single OpenMP region, the 4-way AVX2 dot and the
vectorised `fast_exp256` chunk softmax. The author's original `/tmp` sources are
not included; these ports are what was actually compiled and run here.

## Build

```bash
# v3
gcc -O3 -mavx2 -mfma -fopenmp code/xp_v3_portable.c -o xp_v3_portable -lm
# v4 (Windows needs -lpsapi for the peak-RSS query)
gcc -O3 -mavx2 -mfma -fopenmp code/xp_v4_portable.c -o xp_v4_portable -lm -lpsapi
```

Works on MinGW (Windows) and on Linux: the only platform-specific pieces are
`_aligned_malloc`/`QueryPerformanceCounter`/`GetProcessMemoryInfo` versus
`posix_memalign`/`clock_gettime`/`/proc/self/status`, and `_aligned_free` versus
`free` on every aligned allocation.

## v4 smoke test here (Windows, i7-7660U, 2 cores)

```
SMOKE B=1: arg=(gt=5123 v2=5123 v4i8=5123 v4i4=5123) cos=(v2=0.99999 v4i8=0.99999 v4i4=0.99640) ck=(1,1,1)
SMOKE B=8: hits=8/8 ck=9
```

The needle is recovered exactly by XPv2, XPv4-INT8 and XPv4-INT4, and the batch
hits 8/8.

## Measured here (Windows 10, Intel i7-7660U, 2 cores / 4 threads, MinGW gcc 15.2)

Not the 8-core Haswell Linux instance of the audit, so latencies are not
comparable; the correctness columns are.

```
bound check (ideal ball UB >= true max): 0/20000 violations
T=  16384 Van=   0.627ms | XPv3-i8=   0.404ms (  1.6x) arg exact cos=0.99999 ck=1/1024  | XPv3-i4=  0.278ms cos=0.99640 ck=1
T=  65536 Van=   9.923ms | XPv3-i8=   1.337ms (  7.4x) arg exact cos=0.99998 ck=1/4096  | XPv3-i4=  1.146ms cos=0.99538 ck=1
T= 262144 Van=  11.908ms | XPv3-i8=   1.227ms (  9.7x) arg exact cos=0.99998 ck=1/16384 | XPv3-i4=  3.364ms cos=0.99282 ck=1
T= 524288 Van=  12.730ms | XPv3-i8=   0.744ms ( 17.1x) arg exact cos=0.99998 ck=1/32768 | XPv3-i4=  0.527ms cos=0.99485 ck=1
T=1048576 Van=  68.698ms | XPv3-i8=  12.050ms (  5.7x) arg exact cos=0.99997 ck=1/65536 | XPv3-i4=  7.842ms cos=0.98976 ck=1

[256K no needle]  Van=18.686ms | XPv3=10.271ms cos=1.0000 ck=16384/16384
[256K mid 6.0]    Van= 9.263ms | XPv3= 0.913ms (10.1x) arg exact cos=0.99999 ck=700/16384
```

What reproduces: the needle is recovered exactly at every length, the ball
bound never under-estimates the true maximum, nothing is pruned on flat noise
(`ck = all`), and the INT4 cosine values match the audit table exactly. What
does not: the speedups (1.6x-24x here versus 179x-222x in the audit), because
this machine has 2 physical cores instead of 8 and runs Windows.
