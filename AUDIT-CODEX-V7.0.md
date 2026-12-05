# Audit note - Master Monograph, Codex v7.0

The monograph is archived verbatim as [`CODEX-V7.0.md`](CODEX-V7.0.md); this note
does not modify it. It records what was re-run on a 2-core Haswell (i7-7660U,
WSL Ubuntu 24.04, gcc 13.3) and where a number or a label differs from the
sealed text. It complements [`AUDIT-CODEX-V6.0.md`](AUDIT-CODEX-V6.0.md).

## Confirmed here (the claim held)

- **Exact vector engine (#7)**: 100% recall at K=1/10/50 after fixing a
  duplicate-seed bug. `bahira/xpv4-exact-vecdb`.
- **FGT 63D (#11)**: logKDE bit-exact at sigma 0.50/0.35/0.25/0.18, but only
  with the FP32 rerank of the surviving chunks. `bahira/xpv4-fgt-63d`.
- **CRISPR off-target (#15)**: counts identical to brute force for all 8 guides.
  `bahira/xpv4-crispr`.
- **Ising 20Q (#16a)**: 8/8 ground states, identical energies and `sigma`.
  `bahira/xpv4-ising-20q`.
- **Thermodynamic oracle (#10)**: the first port diverged at beta >= 2 because of
  a one-character bug (`expf(m-s)` instead of `expf(s-m)` in the L2 chunk
  fallback). After the fix, N=1M on 2 cores: beta=2 `F=-8.3017` vs `-8.2984`,
  beta=4 `F=-8.0060` vs `-8.0000`, `S=0.000` vs `0.000`. `bahira/xpv4-hopfield-thermo`.
- **Plato's Key Procrustes core**: the provided numpy snippet reproduced here
  (`s_est=2.7517` vs 2.75, `cos(R_est,R_true)=0.999997`).

## Confirmed, but a different magnitude

- Ising 20Q: 1,188.6x here vs 1,818.8x.
- CRISPR: 54.8x here vs 70.8x.
- Lattice sieve: 4.4x/7.8x here vs 36.5x/48.6x (2 vs 8 cores).
These are core-count and timing differences, not correctness differences.

## Qualified or not reproduced

- **QUBO 30Q/32Q (#16b, #16c)**: only the 24Q case has an independent
  brute-force reference. The 1.07B and 4.29B-state results are self-asserted by
  the branch-and-bound; they are plausible but not verified.
- **D=128 GQA (#4, #5a, #5b)**: approximate, not exact. `max dlogZ` reaches
  0.0176, and the ASAN pass ran at T=262,144 only. `ck=1` at B=1 means a single
  chunk, i.e. the very strong needle case.
- **Shannon decoder (#17)**: MAP exactness is checked against brute force on 3
  frames only.
- **Ray-tracer / splat (#17)**: `45.19 dB` PSNR is an approximation (int8), not
  an exact render.
- **XENO-SORT (#14)**: the 8.0x at Strength=6 is real, but the strong-signal run
  is `0.9x` (slower) and is still counted as a gain.
- **LAST audio (#22)**: `S=5.016` is not `ln 256 = 5.545`; it is the L2/L3
  multiplicity artifact. The 0.99997 cosine is a denoising fixed point on a
  query built from the target's own clean value, not a trained model.
- **Loop-GD (#23)**: the first version returned `-nan`; the CG version is a
  local ridge regression (dimension 32), a standard bias reduction, and the RMSE
  gain is 1.1x at 1M (1.7x at 262K), not a transformer learning an optimizer.
- **Plato telepathy (#24)**: the final `Cos=0.997358` is good but not exact; the
  Top-32/64 rank cosine `0.7074` is the random baseline `sqrt(32/64)=0.7071`;
  the first version returned `-nan` everywhere. The total pipe time includes the
  deliberately misaligned negative control.

## Numerical notes (arithmetic, re-checked)

- **int32 safety of `_mm256_madd_epi16` (Thm 1)**: holds. `D*32767*127` is
  2.663e8 at D=64 and 5.327e8 at D=128, and the limit `(2^31-1)/(32767*127)`
  is D=516.05, so "no overflow up to D=516" is exact.
- **Zero-Skip threshold (Thm 4)**: the stated inequality does **not** hold.
  `256*e^-21 = 1.941e-7`, while FP32 epsilon `2^-23 = 1.192e-7`: the skipped
  page's mass is ~1.6x **above** epsilon, not below. The practical error is
  still tiny (one page against the peak), but the justification as written is
  wrong; a cutoff at -22, or a bound relative to Z instead of an absolute eps,
  would be sound.

## Counting note

The monograph says "22 systemes verifies", but the ledger has 28 numbered
entries (8 in 5.1, 15 in 5.2, 5 in 5.3). The count is editorial.
