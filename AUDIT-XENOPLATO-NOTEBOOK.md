# Audit note - XENOPLATO_LAST notebook

Archived verbatim as [`notebooks/XENOPLATO_LAST.ipynb`](notebooks/XENOPLATO_LAST.ipynb)
(SHA-256 `C0B509CC...D892EE0`, 1,608,740 bytes). This note does not modify it.

## What it is

A Colab **T4 GPU** notebook (PyTorch 2.14.1+cu130, CUDA 13.0, 15.64 GB VRAM),
12 code cells + 9 markdown:

1. T4 setup.
2. Live nvcc build of the XPv4 CUDA kernel (`__dp4a`, 15-bit split into two
   int8 halves) and a 1M-token benchmark at D=64 and D=128.
3. `XPv4Memory` Python class with the Plato's-Key adjoint, plus Dinkelbach ROCS
   and QUBO 30Q on GPU.
4. Loading three real frozen models: Whisper-small, Qwen2.5-1.5B (donor),
   SmolLM2-1.7B (receiver).
5. Plato's Key calibration: centred Procrustes SVD + norm-matched scale, no
   gradient, over anchor facts, layer-pair search.
6. Live causal swap + negative control + dark memories.
7. XENO-LAST on frozen Whisper with beta annealing.
8. Combined Platonic LoopLM: 1M KV cache of Qwen, early exit, SmolLM2 decoding.
9. Interactive playground.
10. Three-model pipeline.
11. XPv4 voice manifold (1M personas) + Kokoro TTS.
12. XENO-SOUL end-to-end: speech in -> 1M LoopLM -> styled voice out.

## Is it "what we already have"?

Partly. The algorithmic cores are the ones verified on this machine:

- Procrustes/SVD and the adjoint invariance: `bahira/xpv4-plato-telepathy`
  (the numpy Procrustes snippet was reproduced here).
- Dinkelbach ROCS and the hierarchical QUBO: `bahira/xpv4-rocs`,
  `bahira/xpv4-qubo-verify`.
- LAST / LoopLM structure: audited from output, and the D=64 LoopLM was run
  here.

What we do **not** have and cannot check here: the T4 GPU execution and the real
HuggingFace model integration. The CUDA kernels are archived verbatim in
`xeno-gpu/cuda/` but are unverified (no GPU on this machine). The notebook is the
first place where the whole thing runs on real frozen models.

## Honest read of the recorded outputs

- Cell 2 (GPU kernel): `0.908 ms vs PyTorch FP16 3.981 ms = 4.4x` at B=1,
  `min_cos = 0.999977`, `ck = 3/65536`. Approximate (not exact), and a real GPU
  measurement.
- Cell 6 (causal swap): the strongest evidence. Prompt "The capital of Germany
  is", donor key "France" -> receiver answers `Paris (0.946)` instead of
  `Berlin`; the random control gives `Rome/Mexico/Buenos`. It overrides the
  model's own knowledge, with a negative control.
- Cells 10 and 12 are **confounded**: the receiver outputs `Bern`, `Tokyo`,
  `Cairo`, which are the real capitals it already knows, while the LAST audio
  embedding has cosine `-0.1418` for Audio #0. The answer can come from the LLM
  prior, not from the audio memory. A fictional entity, or a swapped key, would
  be needed to attribute it.
- Cell 7 (LAST on Whisper): `PageHit = 16 (exp 5)` is the wrong page, and the
  cosine plateaus at 0.947.
- Cell 8 (LoopLM): `cos(DarkMem) = 1.0000` after hop 2, but the chain is planted,
  so this is retrieval by construction, not an emergent result.

## What could not be run here

No GPU and no model downloads: only the notebook is archived, not its GPU
results. Its numbers are the author's T4 run.
