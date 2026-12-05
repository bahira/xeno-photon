# Audit note - Master Benchmark Ledger, Codex v6.0

The ledger is archived verbatim as [`CODEX-V6.0.md`](CODEX-V6.0.md)
(SHA-256 `21976B412B487B4B61B393C16C9DD582F47565F8B6F6DA254079CADA0DF1DED1`).
This note does not modify it. It records what was re-run afterwards on a
2-core Haswell (i7-7660U, WSL Ubuntu 24.04, gcc 13.3) and where a number or a
label differs from the sealed text.

## Verified here (the claim held)

| Ledger entry | Result on this machine | Where |
|---|---|---|
| #5 Zero-build exact vector engine | 100% recall at K=1/10/50 after fixing a duplicate-seed bug | `bahira/xpv4-exact-vecdb` |
| #9 FGT 63D | logKDE bit-exact at sigma 0.50/0.35/0.25/0.18 (0.5756, 2.8761, 2.3284, 1.3332) | `bahira/xpv4-fgt-63d` |
| #13 CRISPR off-target | counts identical to brute force for all 8 guides | `bahira/xpv4-crispr` |
| #14 Ising 20-qubit | 8/8 ground states, identical energies and `sigma` | `bahira/xpv4-ising-20q` |

The FGT exactness is conditional: the pure int8 L0 path is **not** exact
(logKDE 0.6185 vs 0.5756); it becomes exact only after the surviving chunks are
reranked in FP32, which is what the ledger's source does.

## Verified, but a different magnitude

| Ledger entry | Ledger | Here | Why |
|---|---:|---:|---|
| #14 Ising | 1,818.8x | 1,188.6x | timing, 2 vs 8 cores |
| #13 CRISPR | 70.8x | 54.8x | timing, 2 vs 8 cores |
| #15b lattice sieve | 48.6x | 7.8x | 2 vs 8 cores; 43-79% of chunks stay candidates |

The correctness results are identical; only the wall-clock gains differ.

## Not reproduced here

| Ledger entry | Finding |
|---|---|
| #8 Thermodynamic oracle "bit-exact" | At beta >= 2 the XPv4 `F`, `<E>`, `S` diverge from brute force (e.g. `F = -18.03` vs `-8.00`, `S = 39.3` vs `0.07` nats, an entropy above `ln N`). The exact L0 path matches; the L2/L3 coarse-graining is the cause, and the data is thread-dependent. See `bahira/xpv4-hopfield-thermo`. |
| #7 Hopfield 1M convergence | On this machine's data the trajectory diverges at the first step (`cos = 0.02` vs GT `0.50`). |
| #12 XENO-SORT | The 8.0x at `Strength = 6` is real, but the ledger's own strong-signal run reports `0.9x` (slower) and still counts it as a gain. |

## Labels to read carefully

- **#15b "post-quantum cryptanalysis"** is a nearest-neighbour sieve on
  *planted* vectors (`V = q - e`), not an attack on a lattice instance.
- **#15c ray-tracer**: `PSNR = 45.19 dB` is a good *approximation* (int8
  quantization), not an exact render.
- **#15a Shannon decoder**: MAP exactness is checked against brute force on
  **3 frames** only.
- Several tables put a check mark next to a number that does not match the
  stated expectation (e.g. policy `-1.48` labelled "expected +2.48"). The
  numbers are in the ledger; the check marks are editorial.

## Method

Each program was transcribed by hand, compiled with the ledger's flags
(`-O3 -march=native -ffp-contract=off -fopenmp`, and an ASAN/UBSAN pass), and
run. Where the whole helper block was shared across programs, it was reused from
one already-validated file rather than retyped, to avoid transcription drift.
Where a result matches the ledger exactly it is noted in the tables above.
