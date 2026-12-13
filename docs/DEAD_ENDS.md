# Extensa Dead Ends & Verified Traps

A permanent graveyard of optimization ideas that look appealing on paper (or work on datacenter GPUs) but are **empirically verified regressions or non-wins** on Extensa's consumer GPU + hybrid DDR5 architecture (especially 115W RTX 5060 Laptop 8 GB).

**Rule:** Read this file before proposing or coding any kernel, stream-overlap, or scheduling change. Whenever a future lever fails its `A/B/B/A` kill line, append an entry here with the exact numbers and root cause so no session repeats the dead end.

---

## 1. Overlapping Memory-Bound Glue Kernels with Heavy Prefill GEMMs (Power-Capped 115W GPU)

- **Idea:** Launch small memory-bound glue kernels (norms, quantization, residual/HC ops, layout packs) on a secondary CUDA stream concurrently with large FP8/FP4 Tensor Core prefill GEMMs to hide tail latency.
- **Observed Result:** **-8% to -15% drop in GEMM SM clocks** on power-capped 115W RTX 5060 Laptop GPUs, erasing or inverting the expected overlap win.
- **Root Cause:** Under a strict 115W board power limit, large Tensor Core GEMMs already saturate the power envelope. Running concurrent GDDR7-heavy glue kernels draws memory-subsystem and SM power out of the same 115W cap, forcing the GPU boost governor to downclock every SM running the GEMM.
- **Rule:** Serialize memory-bound glue kernels cleanly around heavy prefill GEMMs (or fuse them into producer/consumer kernels). Only overlap **idle-DDR5 PCIe H2D DMA (`copy_stream_`)** with dense GPU compute — PCIe copy engines consume negligible power compared to GDDR7-saturated SM glue waves.

## 2. Predictive Next-Layer Expert Prefetch During DDR5-Saturated CPU Decode

- **Idea:** Predict or speculatively H2D-prefetch layer `L+1` MoE experts over PCIe during layer `L` decode so fewer experts miss on layer `L+1`.
- **Observed Result:** **-25% to -45% decode throughput regression** (`dsx` / hybrid CPU-miss decode regime).
- **Root Cause:** During hybrid decode, AVX-VNNI / AVX2 CPU worker threads computing uncached MoE experts already saturate the host DDR5 memory controllers. Issuing concurrent PCIe H2D reads from the same host RAM arena steals DDR5 bandwidth directly from the CPU miss threads on the critical path, stretching every layer's CPU join bubble far more than the speculative prefetch saves.
- **Rule:** Never run predictive/speculative H2D expert prefetch concurrently with active CPU MoE miss threads. Perform cache promotion copies only when DDR5 is idle (e.g. during GPU-only dense prefill compute, round boundaries, or event-guarded off-path swaps with bounded bandwidth).

## 3. Monolithic Single-Pass GDN Chunkwise WY Kernel on Consumer GeForce

- **Idea:** Fuse all GDN Chunk-64 WY preparation (`K @ K^T`, triangular solve, `W`/`U` formation) and the recurrent chunk scan (`Q @ S`, `W @ S`, `S += K^T @ V_new`, `Q @ K^T`) into one single-pass CUDA kernel to eliminate intermediate GDDR7 traffic.
- **Observed Result:** **0.73×–0.87× regression** on consumer GeForce GPUs (RTX 3060 / RTX 5070, Strata).
- **Root Cause:** Combining WY prep and recurrent scan in one kernel explodes register and shared-memory footprints simultaneously, collapsing SM occupancy and losing parallelism across chunks (Pass 1 is embarrassingly parallel across all `(chunk, v_head)` blocks, whereas Pass 2 is sequential across chunks per `v_head`).
- **Rule:** Always use the **2-pass prep + scan** architecture for GDN WY prefill: Pass 1 parallelizes across `(chunk, v_head)` to produce compact `W`/`U` tiles; Pass 2 streams chunks per `v_head` with `S[128][128]` kept register-resident in FP32 MMA accumulators.

## 4. Hand-Written SASS for FP8 Pack, `tanh`, and Simple Elementwise Ops

- **Idea:** Replace CUDA C++ / PTX intrinsics for FP8 E4M3 packing, `tanhf`, and standard elementwise math with hand-tuned SASS / binary patching.
- **Observed Result:** **0% meaningful gain**, high fragility across CUDA releases and architectures (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120a`).
- **Root Cause:** Modern `nvcc` (CUDA 12.x/13.x) already emits optimal `cvt` / `MUFU.TANH` SASS sequences for standard intrinsics (`__nv_cvt_float_to_fp8`, `__tanhf`, fast-math PTX).
- **Rule:** Do not hand-write SASS for packing or transcendentals. Reserve inline PTX strictly for hardware instructions `nvcc` does not expose cleanly (e.g. Blackwell `sm_120a` `cvt.rn.f16x2.e2m1x2`, explicit `mma.sync` shapes, `cp.async`, or PDL grid-dependency controls).

## 5. Offline `cublasLt` Exhaustive Algorithm Search at Large-M Prefill

- **Idea:** Run an offline or startup autotuner sweeping all `cublasLtMatmulAlgoGetHeuristic` / exhaustive algorithms for large-M (`M >= 1024`) FP8/BF16 prefill GEMMs and cache the winning algorithm IDs on disk.
- **Observed Result:** Within **~1%** of default `cublasLt` heuristic selection at large-M prefill shapes.
- **Root Cause:** Large-M, power-capped dense prefill GEMMs on Blackwell are well-covered by NVIDIA's built-in `cublasLt` heuristics once an adequate workspace (e.g. `>= 32 MiB`) is provided; exhaustive search adds startup overhead, GPU-SKU cache invalidation complexity, and negligible real wall-clock gain.
- **Rule:** Use `cublasLt` heuristic selection with proper workspace sizing for large-M prefill GEMMs. Spend engineering time on higher-leverage structural wins (QSA indexer/sparse attention, GDN TC scan, MoE PCIe/Zipf overlap).

## 6. Offloading Dynamic MoE Decode or Synchronous DFlash2 Drafting to Intel NPU 3720 (Arrow Lake-H)

- **Idea:** Offload uncached Qwen4 MoE routed experts (`M=1..8` decode) or the 5-layer DFlash2 speculative drafter (`166 MiB` VRAM = `+98` expert slots) to the integrated Intel AI Boost NPU 3720 (`0x8086:0x7d1d`, 2 NCE tiles, `6.55 TFLOPS FP16` / `13.11 TOPS INT8`, `NPU_TURBO=YES` at `1566–1600 MHz`) on Core Ultra 7 255H to relieve CPU DDR5 or 8 GB GPU VRAM pressure.
- **Observed Result:**
  - **Dynamic MoE Decode (`M=1..8`):** **Hard NO-GO.** The NPU compiler rejects `f4e2m1` (NVFP4), `nf4`, and `bf16` natively. Dynamic runtime-weight (`PARAM`) `W4A16` collapses to **`0.37–0.40 GB/s`** (**`4.08–4.36 ms/expert`**) and `W8A16 PARAM` to `1.6–1.9 GB/s` (`1.68–1.95 ms/expert`). Even the only fast dynamic mode (`FP16 PARAM`, `6.29 MB/expert` = `64 GiB` for 10,240 experts, requiring CPU unpack into `zeMemAllocHost`) takes **`300–391 µs` for 1 expert** vs **`182–190 µs/layer` for all `3.4–5.1` missed experts combined** on `cpu_nvfp4.cpp` AVX-VNNI.
  - **Synchronous DFlash2 Drafting (`M=8`, 5L = 246.4M params):** **-11% to -16% net decode regression.** Best static-weight (`const`) 5L NPU body runs in **`4.09 ms`** (`W4A16 per-ch i4`) to **`4.53 ms`** (`W8A16`, `54.4 GB/s`) before SWA attention, `dyn_conv2`, `commit fc` (`0.65 ms`), and GPU `lm_head` → **`~5.8–6.8 ms/round`** vs **`1.72–3.12 ms/round`** on RTX 5060 (`+3.0–4.5 ms/round` slower), whereas reclaiming `+98` VRAM slots (`3195 → 3293`) saves only `~0.15–0.35 ms/round`. Async overlap also fails because tap L35 arrives too late (`~18.5 ms` into `23.3 ms` verify) and NPU DDR5 reads (`243 MB`) contend with L36–39 CPU MoE misses.
  - **Small Decode Ops (`M=1..8`):** Router `[256,2048]` (`182–191 µs`), QSA indexer `[640,2048]` (`186–310 µs`), and HC `[256,8192]` (`209–227 µs`) are all trapped behind the **`150.5 µs` median synchronous dispatch floor** (`144.9 µs` min, `87–97 µs` pipelined `Q=4`).
- **Root Cause:** NPU 3720's graph-compiled NCE pipeline requires static baked weights (`const`) for fast compressed `W4A16`/`W8A8` execution — dynamic `PARAM` quantized weights fall back to slow SHAVE paths — and `libze_intel_npu` does not support importing arbitrary `malloc`/`mmap` host pointers (`MemType::CPU_VA` unsupported; zero-copy requires `zeMemAllocHost`, while plain `posix_memalign` incurs a `~1.04 ms` hidden copy). Combined with a `~150 µs` per-infer dispatch floor and `~54–60 GB/s` host DDR5 ceiling, small dynamic per-layer decode shapes cannot beat AVX-VNNI CPU or 384 GB/s GDDR7 GPU.
- **Rule:** Never route dynamic MoE decode (`M=1..8`), synchronous DFlash2 drafting, or tiny per-layer decode projections to Intel NPU 3720. **What *does* work on NPU 3720:**
  - **Zero-VRAM async static-weight Vision ViT** (`W8A8` hits **`5.15–7.60 TOPS`** = 58% silicon peak, **`40.9 ms`** at `N=256` / **`141.2 ms`** at `N=1024` for all 27 blocks with **0 MiB VRAM borrowed and 0 expert evictions**, easily hidden behind text/PLE prefill or concurrent server decode) and other static-weight sidecars (embeddings, rerankers, VAD/ASR).
  - **Concurrent CPU + NPU aggregate DDR5 headroom:** Running the SoC-tile NPU alongside compute-tile AVX-VNNI CPU threads does *not* cannibalize bandwidth — it unlocks **`+16.3%`** (`16T`: `102.35 → 119.00 GB/s`) to **`+48.1%`** (`12T`: `78.34 → 115.99 GB/s`) higher aggregate DDR5 throughput (`+90.3%` at `6T`).

---

## Logging Future Dead Ends

When a candidate optimization fails its kill line under `tools/bench_ab.py`, append a numbered section above with:
1. **Idea** (what was tried + commit/branch)
2. **Observed Result** (paired `B - A` median, min/max, and A/A noise floor)
3. **Root Cause** (hardware/memory/occupancy reason)
4. **Rule** (actionable guardrail for future sessions)
