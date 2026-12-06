# Source map: what is in this repository, and what is not

The documents (`PAPER.md`, `CODEX-*.md`, `AUDIT-*.md`) mention several source
files by name. This page maps each one to what is actually shipped here, so a
reader never has to guess whether a file exists.

## Included and buildable

| File | What it is |
|------|------------|
| `code/xp_v3_portable.c` | Portable reimplementation of the v3 method (dual AABB/ball bound, Super-Page skip, INT8/INT4 Tier-0). |
| `code/xp_v4_portable.c` | Portable v4 engine: packed SuperPage struct, single OpenMP region, 4-way AVX2 dot, vectorised chunk softmax, AVX-512 VNNI dispatch. |
| `code/libxpv4.c` | C API (`xpv4_init/query/query_batch/destroy/dim`) wrapping `xp_v4_portable.c` with `main` renamed. No copy of the engine. |
| `code/libxpv4.h` | Public header of the shared library. |
| `code/xp_uc2_vecdb_portable.c` | Portable vector-database demo built on the same bound. |
| `code/x_sharp_p.c` | Sharpe-ratio helper. |
| `code/test_dream.c`, `code/test_lorenz.c`, `code/test_sel.c` | Small test programs. |
| `code/xpv4_torch.py`, `code/test_libxpv4.py` | ctypes bindings (PyTorch tensors / plain Python) for the shared library. |

Build commands are in `code/README.md`. Verified on this machine
(Windows 10, Intel i7-7660U, 2 cores / 4 threads, MinGW gcc 15.2):

```bash
gcc -O3 -mavx2 -mfma -fopenmp code/xp_v4_portable.c -o xp_v4_portable.exe -lm -lpsapi
# BUILD OK
```

## Referenced in the documents but NOT included

These are the author's original working files. They are named in the text for
history and provenance; they are not part of the repository.

| Name | Where it is mentioned | Status |
|------|----------------------|--------|
| `xp_interval.c` | `CODEX-V5.md`, `PAPER.md` | v1 reference, not published. |
| `xp_v2.c` | `README.md`, `PAPER.md`, `CODEX-V5.md`, `AUDIT-XENO-PHOTON-V4.md` | v2 reference, not published. Its method is what `xp_v3_portable.c` / `xp_v4_portable.c` reimplement. |
| `xeno_photon_core.c` | `README.md`, `PAPER.md` | Foundation C suite, not published. |
| `/tmp/xp_v3_bench.c`, `/tmp/xp_v3_ultra.c`, `/tmp/xp_batch_ultra.c` | `AUDIT-XENO-PHOTON-V3.md` | Author's temporary benchmarks, not published. |

Every number attributed to those files in the documents is a report from the
author's machine. The numbers in `code/README.md` are the ones actually
measured with the files shipped here.
