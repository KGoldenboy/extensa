# Extensa on Pascal (GTX 1080): dp4a Decode & FP32-Prefill Optimization Report

This report supersedes `SM61_PORT_REPORT.md` and covers the full optimization pass on top of the
original sm_61 port: **decode 31.15 → 74.95 tok/s (+141%)** and **prefill 197 → 238 tok/s (+21%)**
on a GTX 1080 8 GB at zero extra VRAM, with the full test suite green (63/63) at every stage.

Last updated: 2026-12-09.

---

## Target hardware

| Component | Detail |
|---|---|
| GPU | NVIDIA GeForce GTX 1080 8 GB (`sm_61`, GP104, 20 SMs, ~320 GB/s GDDR5X) |
| CPU | Intel Core i7-6700K (4C/4T Skylake, AVX2, no AVX-VNNI) |
| RAM | 32 GB DDR4 dual-channel @ 2666 MT/s (ASUS Z170 PRO GAMING; 17.8 GB/s measured `stressapptest`) |
| Storage | NVMe SSD (PLE N-gram table read via `io_uring` O_DIRECT at ~19 GiB) |
| Model | Qwen4-35B-A3B NVFP4 (44 GB on disk) + DFlash2 speculative drafter |

Notes for other machines are in the [portability matrix](#portability-notes-for-other-hardware)
below. Everything sm_61-specific is gated on `sm61_device()` / `blas_.is_sm61()` — the Blackwell
`sm_120a` path is bit-identical to upstream.

## Methodology

Fixed 418-token prompt (temp 0, `--ctx 131072`, `EXTENSA_CPU_THREADS=4`), ≥2 runs per stage,
comparing **per-round phase columns** (`hc/gdn/qsa/lm_head/draft/moe/miss_cpu`) rather than
end-to-end tok/s whenever the CPU arm is involved: end-to-end tok/s carries a ±30% noise band from
the single-channel-capable DDR4 CPU-miss path on a desktop system (background load moves it).
`[joins ms/round]` splits every round into `cpu_bubble` (GPU waiting on the CPU MoE arm) and
`gpu_excess` (CPU waiting on the GPU).

## Results, stage by stage

All numbers ms/round unless noted; decode batch V=6–8 (DFlash2 adaptive).

| Stage | hc | gdn | qsa | lm_head | draft | miss_cpu | decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (sm_61 port) | 14.7 | 34.8 | 10.3 | 17.3 | 9.9 | 89.3 | 31.2 |
| B1: dp4a Q6 GEMV family | 11.2 | 18.8 | 6.0 | 12.3 | 8.4 | 62.0 | 44.9* |
| + B2: NVFP4 grouped dp4a prefill (prefill-only) | — | — | — | — | — | — | prefill 208→225 |
| + FP8 branchless unpack + decode MoE dp4a + draft dp4a + QSA dp4a (quiet) | 8.0 | 9.7 | 3.2 | 4.4 | 5.0 | 21.7 | **74.95** |

\* polluted-run headline; phase columns are the durable comparison. Serial GPU per round:
**87.7 → 30.5 ms (−65%)**.

Prefill (418-token prompt): 197.4 → 238.4 tok/s (dense FP32 `cublasSgemm` path replacing per-tile
BF16 re-staging; `restore` 94.5 → 75.9 ms). At 16K context (4 chunks): 472 tok/s with intermediate
chunk restores deferred (3 × 16 ms instead of 3 × 154 ms). Decode at 16K context: 45.67 tok/s.

DFlash2 acceptance stayed at **62–70%** through every int8-activation change (greedy-token and
bit-exact top-64 parity tests green at every commit).

## What was done

1. **dp4a int8-activation Q6 GEMV family** (`gemv.cu`): x quantized once per call to int8 with the
   u6-bias pre-folded into per-16-element sums (`x_sum16 << 5`); all verify-path Q6 kernels
   (warp/splitk/gather/lm_head argmax/topk/hc_down) share one block-level unpack
   (`q6_block1024_dp4a_batch`) so the weight unpack + FP8 scale decode run once per block instead
   of once per token. All kernels 0 stack / 0 spill via tiered `__launch_bounds__`.
2. **NVFP4 (E2M1) → int8 dp4a** (`gemv.cu`): dual-`__byte_perm` LUT unpacks 16 packed nibbles to
   four int8 words in natural column order (codes = 2× the E2M1 magnitude `{0,1,2,3,4,6,8,12}`,
   sign via a PRMT byte-mask select — the 0.5 folds into the group scale, so **no bias fold is
   needed at all**). Used by the grouped MoE prefill (16 rows/CTA = exactly one per-16 quantize
   group, with the post-SwiGLU q8 quantization fused into the gate/up kernel), the decode grouped
   hits + PCIe misses (TC_MAX=8 specialization), and all five DFlash2 drafter GEMV kernels.
3. **QSA INT8 attention** (`ops.cu`): each Q-head is quantized per 64-dim group (matching K's exact
   scale groups) so the Q·K dot is 2 `__dp4a` + an 8-lane shuffle reduce per cell. All five QSA
   decode kernels quantize the *same* log2-pre-scaled values, so cross-kernel parity is
   bit-exact (`phase9b_qsa_gqa_window_parity` = 0.00e+00).
4. **Branchless FP8 decode** (`fp_unpack.cuh`): `ue4m3_to_f32_fast` / `fp8_e4m3_to_f32_fast`
   (4–5 ALU ops, zero branches, zero `__clz`, bit-exact for all finite codes) replace the 2-branch
   + clz path on pre-700 architectures; all unsigned group-scale call sites use the UE4M3 form.
5. **FP32 raw-Sgemm prefill** (`gemm.cu`, `engine.cpp`): sm_61 has no BF16 tensor cores, so
   per-tile BF16 staging + reconversion inside `gemm_bf16_raw` was pure overhead. Each dense
   weight now dequantizes once per layer into borrowed VRAM (2×64 MiB) and every tile runs raw
   `cublasSgemm`; the cuBLAS workspace and BF16 staging buffers drop to zero bytes.
6. **CPU AVX2 MoE tuning** (`cpu_nvfp4.cpp`): per-quantizer bias/scale storage in the interleaved
   lane order (`avx2_group_slot`) so every hot dot loop drops both `_mm256_permutevar8x32_*`
   instructions; `kChunk6` sized to the CPU pool.
7. **`>4K` chunked-prefill restore deferral** (`engine.cpp`): intermediate 4K chunks skip the
   ~76–160 ms tail-slot PCIe restore (recorded in a low-water mark; the next chunk clamps its
   residency line to it; the final restore refills the whole range and prompt-seeds). A safety-net
   `flush_deferred_borrowed_slots` covers every cancellation/fallback exit.
8. **Scratch lifecycle hardening** (`gemv.cu`, `main.cpp`): the sm_61 dp4a quantization slab
   (160 KiB) is allocated eagerly before CUDA graph capture and reset before both
   `cudaDeviceReset()` call sites (`--idle-sleep` wake cycles verified end-to-end).

## Measured and rejected

- `--spec-window` shrinking and tighter adaptive cutoffs (`EXTENSA_SPEC_CUM_CUT=0.08`):
  **−27% tok/s** (acceptance loss outweighs round-cost savings). Defaults stay at the measured
  optimum; the env knobs remain.
- `EXTENSA_DRAFT_VOCAB=32768`: **−18%** (draft head is not the bottleneck; acceptance collapses
  68.5% → 46.9% without the full vocab + supplement).
- Prefetching non-resident experts at `B >= 256`: streamed +41% DMA for unrouted experts, stalled
  the host launch pipeline (+88 ms dense phases) and left `moe` unchanged — the stage-buffer
  ping-pong already hides the DMA. Reverted with the measurement recorded in a comment.
- THP pin toggle: no measurable effect at 128K ctx on this box.
- Uncensored (abliterated) NVFP4 variant of the model: identical kernel speed, but DFlash2
  acceptance drops (69% → 47–64%) because the drafter is base-model trained — a model-side cost,
  not an engine regression.

## Known limits / next levers

- Decode is now gated by the DDR4 CPU-miss arm (`cpu_bubble` 9.5 ms vs `gpu_excess` 2.9 ms short;
  31.2 vs 0.6 at 16K). The next engine-side levers are VRAM-slot levers, not kernel work:
  a non-linear 3-bit routed-expert repack (gate/up first, keeping `down_proj` NVFP4; strictly
  gated on ≤2–3 pt acceptance drop) or NVFP4-quantized GDN/QSA dense weights (+185 slots, higher
  quality risk). A second RAM channel / faster DDR4 scales `miss_cpu` directly.
- Long-context decode inflates unique misses (240 → 413/round at 16K); per-16 q8 clamping of
  extreme post-SwiGLU activations is bounded (±127) and passed all parity tests, but very
  long prompts with extreme activations should watch greedy coherence.

## Portability notes for other hardware

| Class | Notes |
|---|---|
| Other Pascal (1070 / 1080 Ti / Titan Xp / P40) | Same `sm_61` binaries; more SMs/VRAM → more resident expert slots (better `miss_cpu`). |
| Turing (20xx / 16xx) | Has `__dp4a`; the sm_61 kernels' `__CUDA_ARCH__ == 610` QSA guards and `major < 7` gates need a Turing pass to enable (not tested here). |
| Ampere+ / Blackwell (`sm_120a`) | Untouched by this work — the TC paths are upstream's and bit-identical. |
| CPU | AVX2 no-VNNI tuned (Skylake). AVX-VNNI CPUs automatically take the identity interleave path in `cpu_nvfp4.cpp`. More cores → `kChunk6` grows via its `num_threads` heuristic. |
| RAM | Decode scales with usable bandwidth: dual-channel DDR4-2666 measured here (−14–18% `miss_cpu` vs the JEDEC-2133 fallback); single-channel roughly doubles the CPU arm. |
| VRAM < 8 GB | The 128 MiB prefill borrow falls back to chunked prefill automatically (`n_borrow + 64 > n_slots` guard); `--idle-sleep` releases everything. |

## Verification

- `./build/extensa-test`: **63/63 PASS**, including bit-exact fused-vs-decomposed lm_head top-64
  over the full 248,320 vocab, exact greedy token IDs, `phase9b_qsa_gqa_window_parity` at
  0.00e+00, and the dual-PRMT E2M1 LUT checked exactly across all 16 codes.
- `ptxas -v`: every new/instantiated kernel **0 stack / 0 spill**.
- Runtime: `serve → --idle-sleep (context reset) → wake → second request` cycle verified; the
  `>4K` chunk paths verified at 4191 (tail < 96 → restores), 4774 (defer → low-water clamp →
  full final refill) and 15,862 tokens (3 deferred + one final restore).
- `compute-sanitizer` cannot run on Pascal with CUDA 12.x (tool limitation, not a code failure);
  the removed OOB write was validated structurally and by the suite instead.
