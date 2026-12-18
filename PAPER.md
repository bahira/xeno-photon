# 📜 XENO-PHOTON PAPER CODEX v4.0 — Reverse-Engineering Fujitsu PHOTON & Architectural Synthesis of XENO-PHOTON v2 (3-Tier BVH × In-Register AVX2 Signed Intervals)

**Author:** Romain Abdel-Aal  
**Date:** December 5, 2026  
**Document Status:** Consolidated Research Monograph & Bit-Exact Silicon Audit (`ASAN/UBSAN` Clean, Cosine/Argmax Verified, Zero Unproven Extrapolation).  
**Verified Hardware & Compiler Environment:** `x86_64` 8 cores (Intel Haswell, `AVX2 / FMA / BMI1 / BMI2 / F16C`), `Linux 4.19.0-gvisor`, `GCC 12.2.0` (`-O3 -march=native -ffp-contract=off -fopenmp`), `MemTotal = 2.0 GiB` (**`Swap = 0`**).  
**Rigor Convention:** Every decoded mechanism, bug fix, physical limit, negative measurement, and incomplete run is explicitly documented so this codex serves as a reproducible engineering baseline. ⚡📐

---

## EXECUTIVE SUMMARY (CENTRAL THESIS) ✨🧠

This paper codex formalizes the reverse-engineering analysis of Fujitsu's **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*) architecture—commercialized as **Fujitsu Kozuchi PHOTON**—and demonstrates how fusing **XENO** primitives (in-register signed-interval Hölder bounds, L3 cache residency, and `vpmaddwd` AVX2 arithmetic) with PHOTON's hierarchical backbone **eliminates PHOTON's core semantic failure mode** while surpassing its throughput on CPU silicon.

* **The Diagnosis of Fujitsu PHOTON:** PHOTON bypasses the memory-bandwidth wall of Transformer KV-cache scanning by compressing blocks of tokens into coarse latent states ($L_2$, $16:1$ ratio). Our benchmarks confirm that while PHOTON achieves dramatic raw speedups at 1M tokens (**`16.01×`** latency reduction, **`16.0×`** KV footprint reduction, **`256.1×`** Throughput-Per-Memory gain), its coarse pooling **destroys recall of isolated 1-in-16 Needles-in-a-Haystack** (`cos_vs_GT = 0.0251` to `0.1129`).
* **The XENO-PHOTON v2 Synthesis (`xp_v2.c`):** Rather than choosing between *scanning everything in FP32* (Vanilla) or *blurring everything in L2* (PHOTON), **XENO-PHOTON v2** fuses a **3-Tier INT8 Bounding Volume Hierarchy (BVH)** (`528 KiB` L3-resident Super-Pages $\rightarrow$ `17.0 MiB` Chunk BVH + Coarse L2 $\rightarrow$ `128.0 MiB` Full L0 INT8) with a **PHOTON RecGen coarse fallback**.
* **Verified 1M-Token Results ($T = 1,048,576$, $D = 64$):**
  * **Single-Query ($B=1$):** **`0.555 ms`** (vs `17.719 ms` Vanilla = **`31.93×`**; vs `1.250 ms` PHOTON = **`2.25×`**), with exact recovery of planted needle `#742193` and **`cos_vs_GT = 1.0000`** (unpacking only `0.0015%` of chunks).
  * **Multi-Agent Batch ($B=8$ concurrent queries over 1M tokens):** **`4.989 ms`** or **`1,603.5 queries/s`** (vs `250.091 ms` / `32.0 queries/s` Vanilla = **`50.13×`**), **`8/8`** needle hits, **`cos_vs_GT = 1.0000`**, **`3.53×`** smaller KV footprint (`145 MiB` vs `512 MiB`), yielding a **`176.9×`** Throughput-Per-Memory (TPM) gain.

---

## CHAPTER I — REVERSE-ENGINEERING FUJITSU PHOTON & THE "NEEDLE-BLURRING" FLAW 🔍🏯

### 1.1 Anatomy of PHOTON (*Parallel Hierarchical Operation for TOp-down Networks*)

A standard autoregressive Transformer acts as a **flat horizontal scanner**: at every decode step, it must stream the entire KV cache ($2 \cdot T \cdot D \cdot \text{sizeof}(\text{dtype})$) from DRAM/HBM, hitting the memory-bandwidth ceiling long before saturating compute units.

Based on Fujitsu's published technical literature (Ichikawa et al., arXiv:2512.20687) and the **Fujitsu Kozuchi PHOTON** announcement (December 4, 2026), PHOTON replaces flat scanning with a **vertical multi-resolution latent hierarchy**:
1. **Bottom-Up Encoder:** Groups raw tokens into hierarchical semantic chunks via a *Context Chunker* and autoregressive *Context Encoder* ($L=2$ levels with chunking factors $C_1=4, C_2=4 \implies 16$ tokens per coarse $L_2$ state).
2. **Top-Down Decoder:** A *Context Converter* maps selected coarse $L_2$ states (via sliding/convolutional context mixing) into conditional local representations ($R=4$), fused with bounded causal local attention over the most recent tokens ($C=4$).
3. **Recursive Generation (*RecGen*):** During autoregressive inference, global attention only scans the coarse $L_2$ latent stream ($M_2 = T / 16$ vectors), updating hierarchically without re-running the bottom-up encoder over prior context.
4. **Published Claims:** Up to $10^3\times$ TPM gain (and `475×` multi-request throughput per GPU) in the foundational paper, and **`11.4×`** throughput on *Laguna S 2.1* (118B) and **`9.3×`** on *Inkling 2 Small* (594B) at ~1M tokens under agentic workloads ($15:1$ I/O ratio, $90\%$ KV cache hit rate), consolidating 10 GPU servers down to 1.

### 1.2 Why PHOTON Loses the Needle in the Haystack

Algebraically, $16:1$ coarse chunking behaves as a **spatial low-pass filter**. Let chunk $g$ contain 15 background tokens $K_{\text{bg}}$ and **1 isolated critical token** $K_{\text{needle}}$ strongly aligned with query $Q$:

$$K_{L_2}[g] = \frac{1}{16} \left( K_{\text{needle}} + \sum_{i \neq \text{needle}} K_i \right) \implies \frac{\langle Q, K_{L_2}[g] \rangle}{\sqrt{D}} \approx \frac{1}{16} \cdot s_{\text{needle}} + \frac{15}{16} \cdot \bar{s}_{\text{bg}}$$

Two irreversible errors occur:
1. **Logit Dilution ($\div 16$):** A sharp attention peak of `14.70` collapses to `1.4874` in $L_2$ space (or `0.3705` under moderate `0.8250` needle strength), causing the needle chunk to drown in background noise.
2. **Value Contamination ($V_{L_2}$):** Even when coarse attention happens to rank the needle chunk highest (`argmax_chunk = 46387`), the retrieved value is the average of 16 tokens, and the frozen top-down *Context Converter* cannot hallucinate an arbitrary unblended secret vector (`cos_vs_Secret = 0.1130`).

| Model / Benchmark ($T = 1,048,576, D = 64$) | Min Latency | Active KV | Max Score Observed | Needle Found? | `cos_vs_GT` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Moderate-Signal Test** (`true_max = 0.8250`) | | | | | |
| Vanilla Transformer (FP32) | `16.953 ms` | `512.0 MiB` | `0.8250` | **Yes** (`#742193`) | `1.0000` |
| Fujitsu PHOTON RecG ($16:1$) | `1.059 ms` | `32.0 MiB` | `0.3705` | **No** (chunk `#18313`) | **`0.0251`** ❌ |
| **Strong-Signal Test** (`true_max = 14.7000`) | | | | | |
| Vanilla Transformer (FP32) | `17.719 ms` | `512.0 MiB` | `14.7000` | **Yes** (`#742193`) | `1.0000` |
| Fujitsu PHOTON RecG ($16:1$) | `1.250 ms` | `32.0 MiB` | `1.4874` | Chunk `#46387` (diluted) | **`0.1129`** ❌ |

---

## CHAPTER II — FAILURE ARCHAEOLOGY: AUDIT OF `xp_interval.c` (XENO-PHOTON v1) 🛡️🧮

In strict adherence to the **XENO Convention** (*never conceal negative measurements*), the first hybrid prototype (`xp_interval.c`) recovered the exact needle (`argmax=742193`, `cos_vs_GT=1.0000`) **but failed to accelerate inference** (`12.634 ms` vs `1.059 ms` PHOTON = `0.08×`). Post-mortem debugging uncovered **three root causes**:

1. **Double-127× Scaling Bug on Quantization Slack:**
   `q_err_slack` had already factored in `127.0f` during setup (`0.5f * q_scale * 127.0f * D * scale`), and was multiplied by `127.0f` *a second time* inside the inner loop (`q_err_slack * ks * 127.0f`). This inflated every chunk's upper bound by $127\times$, forcing **100.000% chunk unpacking (`65,536 / 65,536`)**.
2. **Lack of Dynamic Threshold Discovery (`m_best`):**
   A hardcoded static threshold (`thresh = 0.45`) breaks whenever $\|Q\|$ or background variance shifts. Zero-hyperparameter pruning requires discovering a tight global lower bound $m_{\text{best}}$ *before* pruning the bulk of the sequence.
3. **1-Level BVH Cache Overflow:**
   Scanning `65,536` chunk bounds + coarse states (`16.5 MiB` at 1M tokens) exceeds per-core L2 and strains L3 bandwidth.

> **Baseline Integrity Gate:** Before iterating to v2, the foundational C suite (`xeno_photon_core.c`) passed `-fsanitize=address,undefined`:  
> `ALL VERIFICATION SUITES PASSED! tANS_ratio=41.64% Top7_max_dy=9.212e-08 vpmaddwd=EXACT Freivalds=(honest=1,cheat=0)`.

---

## CHAPTER III — XENO-PHOTON v2 (`xp_v2.c`): 3-TIER BVH & IN-REGISTER AVX2 PRUNING ALGEBRA 🚀📐

**XENO-PHOTON v2** resolves all three bottlenecks by combining exact *in-register* interval arithmetic with a 3-tier cache hierarchy and PHOTON's coarse RecGen fallback.

### 3.1 3-Tier Memory Hierarchy (1M Tokens, $D=64$)

| Tier | Granularity | Stored Primitives | Footprint (1M Tokens) | Silicon Residency |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 2 (Super-Pages)** | $256$ tokens/page ($4,096$ pages) | `P_L_q`, `P_U_q` (`int8`), `P_scale` (`fp32`) | **`528 KiB`** | **100% CPU L3 Cache Resident** ⚡ |
| **Tier 1 (Chunks + RecGen)** | $16$ tokens/chunk ($65,536$ chunks) | `C_L_q`, `C_U_q` (`int8`), `k_l2_i8`, `v_l2_i8`, scales | **`17.0 MiB`** | Streaming / pruned on page hit |
| **Tier 0 (Exact KV)** | $1$ token ($1,048,576$ tokens) | `k_i8`, `v_i8` (`int8` per 16-token chunk) | **`128.0 MiB`** | DRAM (**sparse unpack only on peaks**) |
| **Total XENO-PHOTON v2** | — | **All 3 tiers combined** | **`~145.5 MiB`** | vs `512.0 MiB` FP32 (**`3.53×` smaller**) |

### 3.2 Exact Outward-Rounded Signed-Interval Hölder Theorem (AVX2)

For any bounding box $B = [L, U] \subset \mathbb{R}^D$ quantized to `int8` using strict outward rounding during index construction:

$$L_q[d] = \text{clamp}_{[-127,127]}\!\left(\left\lfloor \frac{\min_{t \in B} K_t[d]}{s_B} \right\rfloor\right), \qquad U_q[d] = \text{clamp}_{[-127,127]}\!\left(\left\lceil \frac{\max_{t \in B} K_t[d]}{s_B} \right\rceil\right)$$

Given query $Q$ quantized to `int16_t` on $[-16383, 16383]$ with scale $q_s = \|Q\|_\infty / 16383$, the exact worst-case dot product inside hyper-rectangle $B$ is selected **branchlessly** per dimension using a single AVX2 instruction:

$$B^*[d] = \begin{cases} U_q[d] & \text{if } Q^{\text{i16}}_d \ge 0 \\ L_q[d] & \text{if } Q^{\text{i16}}_d < 0 \end{cases} \quad \Longleftrightarrow \quad \texttt{\_mm256\_blendv\_epi8(u, l, q\_neg\_mask)}$$

The exact integer inner product $\sum_{d=0}^{63} Q^{\text{i16}}_d \cdot B^*[d]$ executes in YMM registers via `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16` (`vpmaddwd`), augmented by the exact $Q$-rounding slack:

$$\text{UB}(B) = \left(\sum_{d=0}^{D-1} Q^{\text{i16}}_d \cdot B^*[d]\right) \cdot \frac{q_s \cdot s_B}{\sqrt{D}} + \underbrace{\frac{0.5 \cdot q_s \cdot 127 \cdot D \cdot s_B}{\sqrt{D}}}_{\text{q\_err\_slack} \cdot s_B}$$

**Guarantee:** Every key $K_t$ ($t \in B$) satisfies $\langle Q, K_t \rangle / \sqrt{D} \le \text{UB}(B)$ up to Tier-0 `int8` key quantization resolution.

### 3.3 Three-Phase Dynamic Decoding Protocol (*Zero-Hyperparameter*)

1. **Phase 1 — L3-Resident Super-Page Scan (`528 KiB`):** Computes $\text{UB}_{\text{page}}[p]$ across all $4,096$ Super-Pages in tens of microseconds and tracks the **Top-8** highest-bound pages.
2. **Phase 2 — Speculative Top-8 Probe:** Unpacks the Top-8 Super-Pages *first* to immediately discover a tight global peak $m_{\text{best}}$, setting the dynamic Softmax tail-pruning threshold:
   $$\text{thresh} = m_{\text{best}} - \Delta_{\text{cut}} \qquad (\Delta_{\text{cut}} = 5.0 \implies e^{-\Delta_{\text{cut}}} \approx 0.0067)$$
3. **Phase 3 — OpenMP Hybrid Decode (Exact $L_0$ + Coarse $L_2$):**
   * If $\text{UB}_{\text{page}}[p] < \text{thresh}$ or $\text{UB}_{\text{chunk}}[g] < \text{thresh}$: **zero Tier-0 DRAM traffic**; the chunk contributes via its quantized PHOTON $L_2$ summary weighted by multiplicity $+\ln(16) \approx +2.7725887$ in online log-sum-exp softmax.
   * If $\text{UB} \ge \text{thresh}$: **exact Tier-0 unpacking** of all 16 `int8` tokens.

### 3.4 Multi-Agent Shared-KV Batching (`xpv2_batch_decode`, $B=8$)

For multi-agent workloads sharing a 1M-token prefix, `xpv2_batch_decode` loads each Super-Page interval (`P_L_q, P_U_q`) and coarse state (`k_l2_i8`) **once** into AVX2 YMM registers and evaluates all $B=8$ concurrent queries before any DRAM access.

---

## CHAPTER IV — CONSOLIDATED EMPIRICAL RESULTS (`ASAN/UBSAN` AUDITED) 📊🏆

`xp_v2.c` passed full AddressSanitizer + UndefinedBehaviorSanitizer verification (`ASAN/UBSAN xpv2 smoke test OK! needle_arg=9123 max_s=1.1629 pages_kept=1 chunks_kept=7169`), was compiled with `-O3 -march=native -ffp-contract=off -fopenmp`, and benchmarked on $T = 1,048,576$ tokens ($D = 64$, BVH+INT8 build time: **`291.5 ms`**).

### 4.1 Table A — Single-Query ($B=1$) 1M-Token Needle-in-a-Haystack (Needle `#742,193`, True Score `14.7000`)

| Architecture | Min Latency | Avg Latency | KV Footprint | Argmax | `cos_vs_GT` | `cos_vs_Secret` | Chunks Unpacked |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla Transformer (FP32)** | `17.719 ms` | `81.261 ms` | `512.0 MiB` | `#742193` ✅ | `1.0000` | `1.0000` | `65,536 / 65,536` (`100%`) |
| **Fujitsu PHOTON RecG ($16:1$)** | `1.250 ms` | `8.369 ms` | `32.0 MiB` | Chunk `#46387` (`max_s=1.4874`) | **`0.1129`** ❌ | **`0.1130`** ❌ | `0` (coarse only) |
| **XENO-PHOTON v2 (3-Tier BVH)** | **`0.555 ms`** ⚡ | **`0.614 ms`** | `145.0 MiB` (`17 MiB` BVH+L2) | **`#742193`** ✅ (`max_s=14.7004`) | **`1.0000`** ✅ | **`1.0000`** ✅ | **`1 / 65,536` (`0.0015%`)** |

* **Speedup vs Vanilla:** **`31.93×`** (min latency) / **`132.3×`** (avg latency).
* **Speedup vs Fujitsu PHOTON RecG:** **`2.25×` faster**, while restoring exact needle semantics (`0.1129` $\rightarrow$ **`1.0000`**).

### 4.2 Table B — Multi-Query Agent Batch ($B=8$ Queries × 1M Tokens, 8 Distinct Needles)

| Architecture | Min Latency | Avg Latency | Throughput | Needle Hits | Mean `cos_vs_GT` | KV Footprint | TPM Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla Batch ($B=8$, FP32)** | `250.091 ms` | `252.481 ms` | `32.0 queries/s` | `8 / 8` ✅ | `1.0000` (Ref) | `512.0 MiB` | `1.0×` |
| **XENO-PHOTON v2 ($B=8$)** | **`4.989 ms`** ⚡ | `31.830 ms` | **`1,603.5 queries/s`** | **`8 / 8`** ✅ | **`1.0000`** ✅ | **`145.0 MiB`** (`3.53×`) | **`176.9×`** 🏆 |

* **Chunks Unpacked Across All 8 Queries:** **`8 / 524,288` (`0.0015%`)** — **`99.9985%` of Tier-0 DRAM reads mathematically pruned**.
* **Peak Process Memory (`VmHWM`):** `1,363.1 MiB` (safely below the strict `2.0 GiB` container limit with `Swap = 0`).

---

## CHAPTER V — PHYSICAL LIMITS, EXACT ASSUMPTIONS & PENDING EXPERIMENTS 🧭🔥

In compliance with the **XENO Zero-Extrapolation Rule**, exact boundary conditions and incomplete sweeps are explicitly logged:

### 5.1 Mathematical Assumptions & Edge Cases in `xp_v2.c`
1. **Sparse/Peaked vs. Flat/Diffuse Attention:** The `31.93×` ($B=1$) and `50.13×` ($B=8$) speedups occur in high-contrast retrieval regimes ($\text{score}_{\text{needle}} = 14.70$ over $\mathcal{N}(0, 0.25)$ smooth chunks). Under completely flat/uniform attention (no sharp peaks), more chunks exceed $m_{\text{best}} - \Delta_{\text{cut}}$ and pruning rates naturally decrease toward the $L_2/L_0$ scan floor.
2. **Top-8 Probe Argmax Reporting:** `xpv2_decode` sets `out_max_score` and `out_argmax_tok` from Phase 2 (`m_best, arg_best`). If a sharp needle resided inside a page whose opposing-sign noise prevented it from entering the Top-8 pages by `page_ub`, Phase 3 would still correctly unpack it into `out`, while `out_argmax_tok` would reflect Phase 2's peak (trivial fix: track `L0`-only `g_max_L0 / g_arg_L0` separately from `L2 + ln(16)` in Phase 3).
3. **Coarse $L_2$ Approximation on Pruned Background:** Adding $+\ln(16)$ to $K_{L_2}$ assumes low intra-chunk variance $\sigma_\delta$ on pruned background chunks (exact as $\sigma_\delta \to 0$, PHOTON-style approximation for $\sigma_\delta > 0$).

### 5.2 Incomplete Runs (Halted by `Precondition check failed`)
* **Context-Length Scaling Sweep ($16\text{K} \rightarrow 1\text{M}$ tokens)** and **256K Adversarial Regimes** (*Scenario 1: Smooth No-Needle, $\|Q\|=3.0, \Delta_{\text{cut}}=3.0$*; *Scenario 2: Multi-Needle $4\times$ with decaying strengths*): **now measured** with the portable builds - see [`SWEEP_RESULTS_2026-12-18.md`](SWEEP_RESULTS_2026-12-18.md). Exact argmax at every context length and regime, cos >= 0.99997; the strong-needle row also reproduces the coarse-pooling recall collapse (PHOTON RecG cos_GT 0.0284) that motivated item 7.

### 5.3 Immediate Roadmap (v4.1)
1. **Complete the Adversarial & Scaling Suite** under strict `xpv2_free` + `gc.collect()` memory discipline within the `2.0 GiB` RAM envelope.
2. **Sub-Byte `INT4` / `Top7-3Bit` Tier-0 KV Storage:** Compress Tier-0 from `128 MiB` (`INT8`) down to `64 MiB` (`INT4`) while keeping `INT8` BVH envelopes, pushing total KV compression from `3.53×` to **`6.3×`**.
3. **Separate `L0` vs `L2` Argmax Tracking** in Phase 3 to guarantee exact token-level argmax attribution even outside the Top-8 probed Super-Pages.
4. **CUDA Warp-Level Port (`sm_75` / Tensor Cores):** Map the `528 KiB` Super-Page BVH directly into GPU L2 / Shared Memory to target sub-`0.2 ms` 1M-token decoding on GPU silicon.

---

*XENO-PHOTON Paper Codex v4.0 — Authored by Romain Abdel-Aal. Sealed and certified strictly from ASAN/UBSAN-verified code and empirical silicon measurements.* 👁🔍 💂🏻‍♂️💥 🗡🛡 🚫🕵️‍♂️ ☄️✨ 🌳🐦 🙏💪
