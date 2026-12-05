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

## v4 measured here (full benchmark, 2 cores, MinGW)

Min latencies from `xp_v4_portable.exe`, averages from the same binary with the
XPv4 loops run 20 times and averaged.

```
1M single query, strong needle (14.70):
  Vanilla 31.563ms | XPv2 1.556ms (20.3x) | XPv4-i8 0.327ms (96.5x vs Van, 4.76x vs v2), ck=1/65536
  average XPv4 over 20 runs: 0.584ms  (avg/min = 1.53)

scaling (XPv4-i8 min):  16K 0.200ms (3.7x) | 64K 0.218ms (7.7x) | 256K 0.404ms (23.9x)
                        512K 0.241ms (75.8x) | 1M 0.327ms (113.7x vs Van, 5.63x vs v2)
  cos INT8 0.99999 -> 0.99997 ; cos INT4 0.99640 -> 0.98976 (identical to the audit)

1M batch:
  B=8   Vanilla 469.6ms | XPv4-i8 2.855ms (164.5x, 2802 q/s) hits 8/8 | XPv4-i4 3.617ms hits 8/8
        average i8: 3.164ms (avg/min 1.37)
  B=16  Vanilla 1214.8ms | XPv4-i8 5.631ms (215.7x, 2841 q/s) hits 16/16 | XPv4-i4 7.448ms hits 16/16
        average i8: 4.727ms (avg/min 1.29)

256K adversarial (XPv4-i8): no-needle 2.672ms (nothing pruned) | 4 decaying needles 0.500ms
                            strength 6 0.950ms | 8 0.729ms | 10 6.169ms | 12 0.556ms
Peak RSS: 891.5 MiB
```

## AVX-512 VNNI dispatch (D=64 engine)

`avx2_box_ub_dot` and `avx2_i8_dot` call `use_avx512()` and, on CPUs with
`avx512f` + `avx512bw` + `avx512vnni`, use `avx512_box_ub_dot` / `avx512_i8_dot`.
Those are compiled with `__attribute__((target(...)))` inside the same
single-file build (no new compiler flag), and `vpdpwssd` is a signed 16x16
dot-accumulate into int32 -- the same integer sum as the AVX2 `vpmaddwd` path,
so no metric can change.

On this machine (no AVX-512) the full run keeps the same correctness columns:
needle `arg=742193 cos=0.99999 ck=1/65536`, INT4 cos `0.99640..0.98976`, batch
`8/8` and `16/16`, Adv3 arg exact, `VmHWM 891.7 MiB`, `exit 0`. `objdump` shows
4x `vpdpwssd %zmm` in the binary; the path is not executed here.

## libxpv4 shared library

`libxpv4.c` wraps the engine with a C API (`xpv4_init`, `xpv4_query`,
`xpv4_query_batch`, `xpv4_destroy`, `xpv4_dim`). It includes `xp_v4_portable.c`
with `main` renamed, so there is no copy of the engine and no change to it.

```bash
# Linux / WSL
gcc -O3 -march=native -fopenmp -fPIC -shared libxpv4.c -o libxpv4.so -lm
# Windows (MinGW)
gcc -O3 -mavx2 -mfma -fopenmp -shared libxpv4.c -o libxpv4.dll -lm -lpsapi
```

`test_libxpv4.py` (ctypes) is run against both: T=4096, a needle planted at
token 1234, one query and a batch of B=4.

```
single: brute=1234 xpv4=1234 ck=1 -> MATCH
batch B=4: args=[1234, 1234, 1234, 1234] ck=4 -> CONSISTENT
RESULT: PASS
```

## PyTorch binding

`xpv4_torch.py` wraps the same library with ctypes and exposes `init(K, V)`,
`query(h, q)` and `destroy(h)` on `torch.float32` CPU tensors of shape
`(T, 64)` (T a positive multiple of 256). Run with the Windows Python against
`libxpv4.dll`:

```
torch brute arg=1234 xpv4 arg=1234 ck=1 -> MATCH
out finite: True
RESULT: PASS
```

This is a thin tensor-level binding, not a vLLM/PyTorch attention integration.

Honest caveats:

- The strong-signal rows reproduce exactly (needle argmax exact, `cos` INT4
  identical to the audit). The average is 1.3x-1.5x the minimum, so the min
  numbers are best-case and the spread is real on 2 cores.
- At strength 0.825 the planted needle is **not** the argmax even for Vanilla in
  this port (Vanilla max 1.105 at token 77470, needle at 742193): this synthetic
  corpus has a background token above the needle, so the moderate-signal row
  does not reproduce the paper's table. All three decoders return the same
  answer there (`cos_GT = 1.0000`).
- PHOTON `cos_GT` at strong signal is 0.1848 here versus 0.1129 in the paper:
  the same collapse, not the same exact number (RNG/corpus details differ).
- Absolute speedups are lower than the 8-core audit because this machine has 2
  physical cores and runs Windows.
