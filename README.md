# XENO-PHOTON

Reverse-engineering Fujitsu **PHOTON** and the **XENO-PHOTON v2** synthesis: a
3-tier INT8 bounding-volume hierarchy with in-register AVX2 signed-interval
pruning, so a 1M-token retrieval unpacks only the chunks that can matter.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Paper

[**XENO-PHOTON Paper Codex v4.0**](PAPER.md) - Romain Abdel-Aal, December 5 2026.

[**XENO-PHOTON Paper Codex v5.0 (HYPERION-X)**](CODEX-V5.md) - the consolidated
monograph: dual AABB∩Ball BVH, L3-resident Super-Pages, single-barrier OpenMP,
exact L0 argmax and sub-byte INT4 Tier-0.

[**Master Benchmark Ledger - Codex v6.0 (HYPERION-X)**](CODEX-V6.0.md) - the
15-system ledger with the universal algebra, the lifting formulas for the new
domains, the silicon contract and the continuation roadmap. Archived verbatim;
see [the v6.0 audit note](AUDIT-CODEX-V6.0.md) for what was re-checked here.

[**Master Monograph - Codex v7.0 (HYPERION-PLATON)**](CODEX-V7.0.md) - the
unified monograph: D=128 GQA, hierarchical QUBO up to 32 qubits, Dinkelbach
fractional lifting, and the recurrent `LoopLM` / `LAST` / Adjoint Plato's Key
theory. Archived verbatim; see [the v7.0 audit note](AUDIT-CODEX-V7.0.md).

[**XENOPLATO_LAST notebook**](notebooks/XENOPLATO_LAST.ipynb) - the Colab T4
notebook: CUDA `__dp4a` kernel, `XPv4Memory` with the Plato's-Key adjoint, and
the full Whisper/Qwen/SmolLM pipeline. Archived verbatim; see
[the notebook audit note](AUDIT-XENOPLATO-NOTEBOOK.md).

[**Three flagship use-cases (v5.1)**](USECASES-V5.1.md) - the CPU→GPU KV router,
the zero-build exact vector engine and the neural grain audio synthesizer, with
their measured tables and honest notes.

Follow-up: [**XENO-PHOTON v3 (HYPERION) audit log**](AUDIT-XENO-PHOTON-V3.md) -
completed scaling and adversarial sweeps, the dual bound `min(UB_box, UB_ball)`,
INT4 Tier-0 and the measured results, archived as the author's run.
Then: [**XENO-PHOTON v4 (HYPERION-X) audit log**](AUDIT-XENO-PHOTON-V4.md) -
packed SuperPage, single-barrier OpenMP, 4-way AVX2 dot, exact L0 argmax, with
the 8-core numbers and the honest flat-attention limit.

Headline measurements from the paper (1M tokens, D=64, single query): `0.555 ms`
vs `17.719 ms` for a vanilla FP32 scan (`31.93x`), exact needle recovery
(`cos_vs_GT = 1.0000`) while unpacking `0.0015%` of chunks; multi-query batch
`B=8`: `1,603.5 queries/s` (`50.13x`) with `8/8` needle hits.

## Honest status

- The paper is archived as-is. Every number and claim is the author's, including
  the assumptions and the **open, unverified sweeps listed in Chapter V**
  (context-length scaling, 256K adversarial regimes).
- The v3 audit log records measurements made on the author's 8-core Linux
  instance. They were **not re-run in this repository**, and the C sources that
  produced them are not included here.
- The reference implementation (`xp_v2.c`, `xp_interval.c`,
  `xeno_photon_core.c`) is not part of this repository yet; when it is published
  it will be added here and the claims re-run.
- Fujitsu PHOTON is described from published literature; this repository is not
  affiliated with Fujitsu.

## License

MIT - see [LICENSE](LICENSE).
