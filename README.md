<div align="center">

# `xeno-photon`

**Reverse-Engineering Fujitsu `PHOTON` & the `XENO-PHOTON` 3-Tier `INT8` `AABB∩Ball` BVH for Exact 1M-Token Attention**

[![reproduce](https://github.com/bahira/xeno-photon/actions/workflows/reproduce.yml/badge.svg)](https://github.com/bahira/xeno-photon/actions/workflows/reproduce.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Papers & Codex](#papers--codex)** · **[Architecture](#architecture)** · **[CI Reproduction](#reproduced-in-ci)** · **[Local WSL Re-Run](#re-run-here-wsl-ubuntu-2-cores-gcc-133)** · **[Honest Limits](#honest-limits)** · **[Observatory (20 Sites)](#xeno-20-site-ecosystem-observatory)**

</div>

---

Reverse-engineering Fujitsu **PHOTON** and the **XENO-PHOTON v2/v3/v4** synthesis: a 3-tier `INT8` bounding-volume hierarchy with in-register `AVX2` signed-interval pruning (`min(UB_box, UB_ball)`), so a 1M-token exact retrieval unpacks only the chunks that can matter.

## Architecture

```mermaid
flowchart LR
    Q["Query q"] --> T0["Tier-0 SuperPage<br/>INT4 / INT8 AABB∩Ball<br/>min(UB_box, UB_ball)"]
    T0 -->|"pruned"| SKIP["Unopened Chunks<br/>(65,535/65,536 skipped @ 1M)"]
    T0 -->|"surviving"| T1["Tier-1 Exact AVX2 Dot<br/>100% Recall · Exact Argmax"]
    T1 --> OUT["Needle Hit<br/>cos 0.99997–0.99999"]
```

## Papers & Codex

| Document | Scope |
| :--- | :--- |
| [**XENO-PHOTON Paper Codex v4.0**](PAPER.md) | Romain Abdel-Aal, December 5 2026 |
| [**Codex v5.0 (`HYPERION-X`)**](CODEX-V5.md) | Dual `AABB∩Ball` BVH, L3-resident Super-Pages, single-barrier OpenMP, exact L0 argmax, INT4 Tier-0 |
| [**Codex v6.0 (`HYPERION-X`)**](CODEX-V6.0.md) · [audit](AUDIT-CODEX-V6.0.md) | 15-system master benchmark ledger, universal algebra, silicon contract |
| [**Codex v7.0 (`HYPERION-PLATON`)**](CODEX-V7.0.md) · [audit](AUDIT-CODEX-V7.0.md) | `D=128` GQA, hierarchical QUBO up to 32 qubits, Dinkelbach lifting, `LoopLM`/`LAST`/Adjoint Plato's Key |
| [**`XENOPLATO_LAST` notebook**](notebooks/XENOPLATO_LAST.ipynb) · [audit](AUDIT-XENOPLATO-NOTEBOOK.md) | Colab T4 notebook: CUDA `__dp4a`, `XPv4Memory` adjoint, Whisper/Qwen/SmolLM pipeline |
| [**Three flagship use-cases (v5.1)**](USECASES-V5.1.md) | CPU→GPU KV router, zero-build exact vector engine, neural grain audio synthesizer |
| [**v3 Audit Log**](AUDIT-XENO-PHOTON-V3.md) · [**v4 Audit Log**](AUDIT-XENO-PHOTON-V4.md) | Scaling/adversarial sweeps, `min(UB_box, UB_ball)`, honest flat-attention limit |

Headline measurements from the paper (`1M` tokens, `D=64`, single query): `0.555 ms` vs `17.719 ms` vanilla `FP32` scan (`31.93×`), exact needle recovery (`cos_vs_GT = 1.0000`) unpacking `0.0015%` of chunks; batch `B=8`: `1,603.5 queries/s` (`50.13×`) with `8/8` needle hits.

## Reproduced in CI

[`.github/workflows/reproduce.yml`](.github/workflows/reproduce.yml) builds and runs every portable program on clean `ubuntu-latest` (no GPU), asserting oracle and bound checks. Raw logs from [run `50366477355`](https://github.com/bahira/xeno-photon/actions/runs/50366477355) (4 threads):

| Program | Measured Result |
| :--- | :--- |
| `xp_v3_portable.c` | **`0/20000` bound violations**; INT8 scaling **`10.6×` (16K) → `31.8×` → `99.6×` → `313.3×` → `329.7×` (1M)**, exact argmax at every `T`, `cos 0.99997–0.99999`, `ck=1/65536` at 1M; 256K diffuse (no needle): all `16384` chunks open, `cos 1.0000` |
| `xp_v4_portable.c` | INT8 scaling **`15.8×` → `40.8×` → `112.6×` → `341.1×` → `371.1×`**, strong needle **`408.6×`**; shared-KV batch **`14,977.8 q/s` (`B=8`)** and **`17,997.1 q/s` (`B=16`)** (`8/8` & `16/16` hits, `146.2 MiB` index vs `512 MiB` FP32); `VmHWM` **`889.9 MiB`** (author's 8c log: `889.7 MiB`); PHOTON `RecG` loses needle (`cos 0.1848`) where exact `XPv4` keeps `0.99999` |
| `xp_uc2_vecdb_portable.c` | `Recall@1/10/50 = 100%`, Top-1 **`831×`** (`49,983 QPS`), Top-10 `287.7×`, Top-50 `29.3×` |
| `test_vecdb_oracle.c` | **`0/108` failed** |
| `test_spin_chain.c` | **PASS** |
| `x_sharp_p.c` | Window equals full partition function to **`9.9e-14`** (`M=24` qubits) |
| `test_libxpv4.py` | **PASS** |
| `test_preconditioning.py` | INT8 `0.009–0.039` vs `0.089–0.111` raw (`32/32` chunks open; no improvement guarantee stated) |

*(Not reproducible here: `test_dream.c`, `test_lorenz.c`, `test_sel.c` require `/tmp/xpv4_core.h`, absent from this repo.)*

## Re-run Here (WSL Ubuntu, 2 cores, gcc 13.3)

Built from `code/` with `gcc -O3 -march=native -fopenmp ... -lm`:

- `xp_uc2_vecdb_portable.c` (`N=1M`, `D=64`): **`Recall@1/10/50 = 100%`** with `1 / 10 / 1665` chunks opened out of `65536`, index `77.75 MiB` (`3.29×` smaller than `FP32`).
- `xp_v3_portable.c`: at `T=1M` argmax matches brute force (`742182`), `cos 0.99997`, `ck=1/65536`; 256K adversarial and mid-strength cases match.
- `xp_v4_portable.c` (256K adversarial/diffuse): argmax matches (`15231`, `185432`), `cos 0.99997–0.99999`, `VmHWM` `889.7 MiB`.

## Honest Limits

- The paper is archived as-is, including assumptions and **open, unverified sweeps listed in Chapter V** (context-length scaling, 256K adversarial regimes).
- Timings on shared runners vary run to run; argmax, `cos`, chunk counts, and memory peak are the stable columns.
- The original reference sources (`xp_v2.c`, `xp_interval.c`, `xeno_photon_core.c`) and `/tmp/xpv4_core.h` are not included in this repository yet.
- Fujitsu PHOTON is described from published literature; this repository is not affiliated with Fujitsu.

## XENO 20-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v1.6.0` (`@packed`, `@warp_reduce`, `@kulisch`, `--cuda-graph`, `wasm32`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`AGPL-3.0-only`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`AGPL-3.0-only`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`AGPL-3.0-only`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
