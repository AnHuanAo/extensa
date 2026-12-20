# Extensa — Agent Guide

## Principles
- **Zero Python at runtime:** Single native C++20 + CUDA (`sm_120a`) binary built via `python3 configure.py && ninja`.
- **Raw safetensors first:** Never require proprietary repacking; load Hugging Face safetensors directly (with optional on-load FP8 dense packing for 8 GB VRAM).
- **Compile-time model specialization:** Keep `core/` and `ops/` model-agnostic via C++20 templates instantiated per model shape (`--models=qwen4_moe`). Never pay virtual dispatch inside the token loop.
- **TigerStyle discipline:** Release-active invariants (`EXTENSA_ASSERT`), explicit memory arenas, zero hidden allocations in hot paths.

## Build & Test
- Configure: `python3 configure.py --models=qwen4_moe` (auto-detects `/opt/cuda` or `/usr/local/cuda`, `sm_120a`).
- Build: `ninja` (produces `./build/extensa` and `./build/extensa-test`).
- Experimental backends are opt-in at configure time and OFF by default: `--enable-npu-vision` (Intel NPU vision via the OpenVINO C API, `vision_npu.cpp`) and `--enable-vk-igpu` (Vulkan iGPU NVFP4 MoE co-processor, `vk_igpu_nvfp4.cpp`). Neither has CI hardware coverage.
- Unit tests: `./build/extensa-test` (CPU-only subset: `./build/extensa-test --cpu-only`). Test temp paths are isolated per PID, so `--cpu-only` is safe to run concurrently across worktrees.
- Real-model Phase 1 verification (requires RTX 5060 + `~/.local/share/models/qwen4-35b-a3b-nvfp4`):
  - `./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4`
  - `./build/extensa tokenize ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python function to merge two sorted linked lists. <think>"`
  - `./build/extensa load-test ~/.local/share/models/qwen4-35b-a3b-nvfp4`

## Source Map
One row per file or directory; open the named file directly. Public headers mirror `src/` under `include/extensa/`. Model code is compiled only for the models passed to `--models=`.

| Path | Owns |
|---|---|
| `src/main.cpp` | CLI entry: `inspect`, `tokenize`, `load-test`, `generate`, `dump-logits`, `serve`, `setup` subcommands |
| `src/core/` | Model-agnostic runtime: safetensors loader, device memory arenas (`memory.cu`), expert store (RAM/mmap), `io_uring` NVMe reads, radix prefix cache, JSON |
| `src/core/agent_setup.cpp`, `include/extensa/core/agent_setup.hpp` | Zero-dependency `extensa setup` CLI helper (`pi`, `omp`, `claude-code`, `codex`, `opencode`; dry-run, atomic `0600` apply, check, uninstall) |
| `src/ops/` | Model-agnostic kernels and CPU compute, grouped below |
| `src/ops/gemv_q6.cu` | Q6 decode GEMV: single/batch-8 tensor-core GEMVs, gather, fused GDN/QSA input projections, `hc` down/up Q6 paths |
| `src/ops/gemv_q6_lmhead.cu` | Q6 `lm_head`: argmax/top-k, bit-plane repack and registry, screened `lm_head` |
| `src/ops/gemv_moe_nvfp4_decode.cu` | NVFP4 MoE expert GEMVs for decode (small token counts) |
| `src/ops/gemv_moe_nvfp4_prefill.cu` | NVFP4 grouped MoE prefill kernels (N=32 direct-FP16 path plus tier-2 `n64`/`n128` FP4 tensor-core kernels) |
| `src/ops/gemm.cu` | `BlasContext`: cuBLAS/`cublasLt` BF16 and FP8 GEMMs, Q6/FP8/MXFP8 dequant, `sm_61`/`sm_75` workspaces |
| `src/ops/gemm_blackwell.cu` | Blackwell prefill accelerators: L2 discard, `QMMA.SF` FP8 dense GEMM, `nvfp4_experts_batch_grouped_opt` (`prefill_moe_opt_enabled`) |
| `src/ops/gemv_fp8_bf16.cu`, `gemv_dense_nvfp4.cu` | FP8/BF16 dense GEMVs; fused NVFP4 shared expert |
| `src/ops/gemv_sm61.cu` | Pascal (`sm_61`) INT8 fallback kernels |
| `src/ops/cpu_nvfp4.cpp` | `CpuNvfp4Pool`: hybrid CPU expert worker pool, stage dispatch, decode/prefill miss execution |
| `src/ops/cpu_nvfp4_kernels.cpp` | CPU topology discovery and pinning, spin/low-power wait knobs, SC6 scale packing and expert scale flags |
| `src/ops/fp8_pack.cu` | On-load FP8 dense packing |
| `src/ops/vk_igpu_nvfp4.cpp`, `shaders/` | Experimental Vulkan iGPU MoE path (built only with `--enable-vk-igpu`) |
| `src/models/qwen4_moe/` | Qwen4 MoE model (primary target), grouped below |
| `src/models/qwen4_moe/engine_init.cpp` | `Qwen4Engine::init`/`reset`/`release`: VRAM layout, PLE cache sizing, KV pages, NVMe spill |
| `src/models/qwen4_moe/engine_prefill.cpp` | `forward_prefill_gpu`: megabatch plan, prefill VRAM layout, MoE split between GPU and CPU |
| `src/models/qwen4_moe/engine_prefill_cache.cpp` | `prefill_cached`, prefix lookup, `forward_batch`, multimodal prefill and image encoding |
| `src/models/qwen4_moe/engine_decode.cpp` | `forward_token`/`forward_chunk`, `resolve_and_run_moe` (incl. async `promo_ring_` polling), hyper-connection reads |
| `src/models/qwen4_moe/engine_decode_spec.cpp` | `speculative_step` and verify-state rollback |
| `src/models/qwen4_moe/engine_cache.cpp` | Prefix logit cache, disk prefix cache, round promotions, PLE fetch cache |
| `src/models/qwen4_moe/decode_graph.cpp` | `DecodeGraphManager`: per-layer CUDA graph capture/replay (`DecodeGraphKey` in `decode_graph.hpp`) |
| `src/models/qwen4_moe/ops_qsa_indexer.cu` | QSA decode indexer: key append, top-k select (radix/GVR), verify tail snapshot |
| `src/models/qwen4_moe/ops_qsa_decode.cu` | QSA decode attention: Q/K/V prep with RMSNorm + partial RoPE into INT8 KV, gated GQA decode, branch KV compaction |
| `src/models/qwen4_moe/ops_qsa_prefill.cu` | QSA prefill: indexer key append/score/radix select, INT4 tensor-core windowed attention |
| `src/models/qwen4_moe/ops_gdn.cu` | Gated DeltaNet: conv, recurrent window, chunkwise WY prefill, state commit |
| `src/models/qwen4_moe/ops_hc_ple.cu` | Hyper-connections, MoE router, gated shared expert, PLE dequant/conv, argmax and repetition penalty |
| `src/models/qwen4_moe/dflash2.cpp`, `dflash2_ops.cu`, `spec_tree.cpp` | DFlash2 drafter and speculation trees |
| `src/models/qwen4_moe/weights.cpp`, `config.cpp`, `lora*.{cpp,cu}` | Weight loading/packing, config parsing, LoRA |
| `src/models/qwen4_moe/vision.cpp`, `vision_ops.cu`, `vision_npu.cpp` | Vision encoder; `vision_npu.cpp` is built only with `--enable-npu-vision` |
| `src/models/inkling2_mini/` | Inkling-2-Mini model: config, weights, engine, ops (portability target) |
| `src/server/` | OpenAI/Anthropic-compatible HTTP server (`http_server.cpp`), Anthropic protocol, tool calling, JSON grammar |
| `src/tokenizer/` | tiktoken-style BPE tokenizer (`tiktoken_bpe.cpp`, PCRE2) |
| `tests/` | `extensa-test` sources: `test_core_server.cpp` (core, server, CPU-only), `test_qwen4_kernels.cpp` and `test_qwen4_phases.cpp` (GPU kernel/parity), `test_prefill_qsa.cu`, `test_inkling2.cpp`; `test_w*.hpp`/`test_prefill_*.hpp` test groups included by `test_main.cpp` |
| `tools/` | Dev-only Python: `bench_ab.py` (A/B/B/A judge), `bench_suite.py` (chat + long-context suite, `suites/`), `eval_kld.py` (KLD over `dump-logits` output), `opt_loop.py` + `targets/` (headless cheapest-first verifier & optimization runner) |

## Hardware Target (Primary Workstation)
- NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120a`, 26 SMs, 8 GiB GDDR7, 32 MiB L2, 384 GB/s, PCIe Gen5 x8)
- Intel Core Ultra 7 255H (16 cores, AVX-VNNI, 30 GiB RAM)
- NVMe SSD (`liburing` async reads for 19.07 GiB FP8 PLE table)

## Optimization Discipline & Reference Library
- **Reference library:** Consult [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) (`https://inference-optimization.lxe.co/api/techniques`) before designing new CUDA kernels, quantization layouts, PCIe/offload schedules, or speculative decoding levers.
- **Local roadmap & graveyard:** Check [`docs/ROADMAP.md`](docs/ROADMAP.md) for current phase targets/kill lines and [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md) so you never repeat a verified trap.
- **2-critic pre-code check:** Before writing optimization code, review the proposal from two adversarial angles: (1) hardware bottleneck & trap check (115W power cap, DDR5 CPU/PCIe contention, register/SMEM occupancy, KLD/parity) and (2) portability & rollback check (`sm_61`/`sm_75`/`sm_86`/`sm_89`/`sm_120a`, `inkling2_mini`, Windows MSVC, clean env toggle).
- **Predict → Confirm → Kill:** State a quantitative predicted gain (ms or tok/s) and a hard kill line before coding. Confirm via [`tools/opt_loop.py`](tools/opt_loop.py) (which invokes [`tools/bench_ab.py`](tools/bench_ab.py) interleaved `A/B/B/A` paired runs, enforces `--min-gain-ms`, and verifies `KLD <= 0.025` or bit-exactness where required). If a lever misses its kill line, revert it and record the result in `docs/DEAD_ENDS.md`.
- **Deterministic kernel gating by default:** Gate individual levers on deterministic `T=0.0` `decode_round_ms` with `--warmup` via [`tools/opt_loop.py`](tools/opt_loop.py) and [`tools/targets/qwen4_rtx5060.json`](tools/targets/qwen4_rtx5060.json) (baseline the noise floor with `--aa` when needed). Reserve [`tools/suites/chat_6prompt.json`](tools/suites/chat_6prompt.json) (`T=0.7`) for verified winners and final stacked verification.
- **Quiet-CPU isolation & `--fast-screen`:** `tools/opt_loop.py` automatically runs `configure.py`/`ninja` at `nice -n 19` and waits on the quiet-CPU gate (no active `ninja`/`nvcc`/`g++`/`cc1plus`/`cicc`/`ptxas` builds and host CPU below ceiling; escape hatch `--no-quiet-cpu-wait`) before benchmarking so concurrent worktree builds cannot skew `verify_miss_cpu_ms`. Pass `--fast-screen` to run a 1-pair `T=0.0` `--warmup` pre-screen before full GPU unit tests, KLD, and multi-pair `bench_ab` so dead ends exit early.
- **Upfront roofline check:** Before dispatching any CUDA kernel worker, measure actual `bytes / stage_ms` against measured device GDDR7 bandwidth (~320 GB/s empirical roof on RTX 5060 Laptop) so we never spend rounds trying to speed up a kernel already running at `>90%` of hardware roofline (e.g. `stream8` v1 `gpu_arm` at ~302 GB/s ≈ 94% of roof).
- **Swarm & agent tooling:** Never use `delegate`; use native `/swarm` or pre-trusted Orca workers instead. Keep Claude strictly off CUDA kernel work — Neon owns heavy CUDA kernels, Helium handles grunt work and verification, Astra 6.3 medium handles C++/systems support, and Claude is reserved for non-kernel work and audits.

## Releases & Git Hygiene
- **Cut GitHub releases at milestones:** After a meaningful batch of user-facing features, platform ports, or major performance/architecture milestones lands on `main` (with green CI), create an annotated semver tag (`vX.Y.Z`) and publish a GitHub Release (`gh release create`) summarizing the changes since the previous tag.
- **Keep README & benchmark assets in sync:** Whenever a release or user-visible performance/feature milestone lands on `main` (unless the user explicitly asks to skip docs/assets), update `README.md` and regenerate `assets/benchmark-5060-{dark,light}.{svg,png}` and `assets/benchmark-5060.{svg,png}` in the approved Monochrome Engraving style (keeping verified numbers current and omitting CPU temperature references). Visually inspect the rendered benchmark PNGs before committing.
- **No AI co-author trailers:** Do not add `Co-Authored-By:` or session trailers for AI agents/models to commit messages, and strip them when merging external PRs if present.
