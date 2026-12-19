# Extensa

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__120a%20%C2%B7%208%20GB%20VRAM-76b900)](configure.py)
[![Stack](https://img.shields.io/badge/C%2B%2B20%20%2B%20CUDA-Zero%20Python%20Runtime-f7a41d)](configure.py)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20NVFP4%20%2B%20DFlash2-8b5cf6)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

Extensa is a C++20 and CUDA inference engine that runs Qwen4-35B-A3B, about 36 GB of weights, on a laptop GPU with 8 GB of VRAM. It treats VRAM, pinned RAM, CPU cores and an NVMe SSD as one memory hierarchy, loads raw Hugging Face safetensors directly, and has no Python at runtime. On one RTX 5060 Laptop it averages 160.7 tok/s single-stream chat and prefills 8.4K tokens in about 1.5–1.6 s, within 0.025 KLD of a BF16 reference.

## How the claims are checked

- Quality gate: every quantized or approximate path must stay within mean KLD `<= 0.025` against a raw BF16 dense + INT8 KV gold run (`EXTENSA_DENSE_BF16=1` with `extensa dump-logits`). `v0.7.3` measures `0.0226` over `n=3,173` positions (`99.87%` top-5 agreement). Quantized paths are close to the reference, not identical to it.
- "Lossless" and "bit-exact" are used only for zero measured divergence: for example the per-layer decode fusions (`EXTENSA_DECODE_FUSE_V2`, `0.00e+00` difference) and the cross-request suffix cache, whose output distribution is checked by a 60,000-draw Monte-Carlo TVD test.
- Speed changes are judged with interleaved A/B/B/A paired runs by [`tools/bench_ab.py`](tools/bench_ab.py), which measures the A/A noise floor first and enforces a minimum gain. Levers that miss their kill line are reverted.
- Failed ideas are recorded with their measurements in [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md) (28 entries so far), and known shortcuts are listed in [`docs/DEBT.md`](docs/DEBT.md).
- Scope: CI compiles the CUDA code and runs the CPU-only tests on Linux (including ASan/UBSan) and Windows (three MSVC configurations). No GPU kernel runs in CI yet, so every GPU number below comes from one machine.

## Benchmarks

Single-stream (`c=1`), single device: NVIDIA RTX 5060 Laptop GPU (`sm_120a`, 115 W, 7.62 GiB usable VRAM), Intel Core Ultra 7 255H, 32 GB DDR5 (30 GiB usable), NVMe SSD. Extensa `v0.7.3` with [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and the [`Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter, `--kv-mode int4`, all 8 routed experts per token. These are not GPU-CI numbers.

| Workload | Result | Notes |
|---|---:|---|
| Interactive chat, 6 prompts, `T=0.7`, 256 tokens each | 160.7 tok/s mean (167.9 median) | Creative 102–105, Q&A 165–171, coding 202–220 tok/s |
| 2-turn coding edit in `serve` | 329 tok/s | Repeated text served from the suffix cache |
| Decode at 8.4K context, `T=0.7` | 154–163 tok/s | |
| Decode at 470K context (needle-in-a-haystack) | 155.9 tok/s | 3/3 needles retrieved |
| Cold prefill, 8.4K tokens | 5,200 tok/s (1.60 s) | 5,659 tok/s (1.49 s) on the `v0.7.0` prompt file |
| Prefill at 470K context | 2,497 tok/s | |
| NVMe prefix-cache restore, 470K tokens | 1.96 s (236.5K tok/s) | 2.77 GiB checkpoint |
| Output quality vs BF16 + INT8 KV gold | KLD 0.0226 all / 0.0159 tail | 99.87% / 99.82% top-5, `n=3,173` |

For context, `llama.cpp` runs this model at roughly 10–15 tok/s decode with a 4-bit `Q4_K_XL` GGUF and 44–51 tok/s with a 2-bit `UD-IQ2_XXS` GGUF on 8–16 GB RTX 5060-class cards. Those are reference figures, not runs on the same machine under the same harness, so no speedup multiple is quoted here.

Reproducible benchmark and quality harnesses, [`tools/bench_suite.py`](tools/bench_suite.py) and [`tools/eval_kld.py`](tools/eval_kld.py), land in `v0.8.0`. The table will be refreshed from them before `v1.0.0`:

| Harness | Measures | `v0.8.0` result |
|---|---|---|
| `tools/bench_suite.py` | Fixed prompt set: decode, prefill, long context, `llama.cpp` on the same machine | `[v0.8.0 live numbers pending Phase 1B run]` |
| `tools/eval_kld.py` | KLD and top-k agreement vs BF16 + INT8 KV gold | `[v0.8.0 live numbers pending Phase 1B run]` |

![Extensa v0.7.3 benchmarks on an RTX 5060 Laptop GPU, 8 GB](assets/benchmark-5060.gif)

Older per-release numbers are in [`docs/HISTORY.md`](docs/HISTORY.md).

## Features

- Single native binary built with `ninja`; reads raw Hugging Face safetensors with no conversion step.
- OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`) and Anthropic-compatible (`/v1/messages`) server with SSE streaming, `<think>` separation and reasoning effort controls.
- Streaming tool calls, forced `tool_choice`, and JSON / JSON Schema output enforced by a compiled grammar.
- Context up to 1M tokens: demand-paged INT4/INT8 KV that spills cold pages to host RAM and then NVMe, with no loss of VRAM expert slots between 128K and 1M.
- Radix prefix cache in RAM, persisted to NVMe with page deduplication and no SSD writes during active chat.
- `--idle-sleep` frees all VRAM (`0 MiB`) when idle and reloads on the next request.
- Hardware auto-configuration for KV format, cache sizes and CPU threads.
- Runs on Blackwell (`sm_120a`, primary target), Ada and Ampere (`sm_89`, `sm_86`), Turing (`sm_75`) and Pascal (`sm_61`, see [SM61_DP4A_REPORT.md](docs/SM61_DP4A_REPORT.md)). Cards with 24 GB or more hold every expert in VRAM.
- `--expert-store mmap` for hosts with 16 GB RAM.
- On-load LoRA merging (`--lora`) with no extra VRAM.
- Linux and native Windows (MSVC, IOCP) builds.

## Experimental / not primary path

These backends are opt-in, off by default, and not part of the benchmarks above.

- Intel NPU vision (`EXTENSA_NPU_VISION=1`): runs the Qwen4 vision encoder on an Intel NPU through a runtime-loaded OpenVINO library, using no VRAM, and cut multimodal time-to-first-token by 87.3 ms in testing. Offloading MoE decode or DFlash2 drafting to the same NPU was measured and rejected ([DEAD_ENDS.md](docs/DEAD_ENDS.md) #6). It is not a primary path.
- Vulkan integrated GPU (`EXTENSA_IGPU=1`): sends part of the CPU-side MoE misses to an integrated GPU through a runtime-loaded Vulkan driver. It requires `subgroupSize=32` and has had limited testing.

## Quickstart

### Requirements
- Linux x86_64 or Windows 10/11 x64 (native MSVC + Ninja + IOCP) with an NVIDIA GPU from Blackwell (`sm_120a`: RTX 5060–5090 / PRO 5000, primary target), Ada/Ampere (`sm_89`/`sm_86`: RTX 40xx/30xx), or Pascal (`sm_61`: GTX 1080/1070 via native `__dp4a`, CUDA 12.x) — auto-detected by `configure.py` (≥ 8 GB VRAM)
- x86_64 CPU with `AVX2` + `FMA` + `F16C` (AMD Ryzen & Intel Haswell+; `AVX-VNNI` auto-detected when available, zero-Port-5 interleaved non-VNNI AVX2 path on older CPUs; 32 GB+ system RAM recommended for 8–16 GB GPUs, or `--expert-store mmap` on 16 GB hosts)
- Build tools (Linux): CUDA Toolkit 13.0+ for Blackwell (12.x for `sm_61`/`sm_86`/`sm_89`), `g++` (C++20), `ninja`, `liburing`, `libpcre2`, and `python3` (only to generate `build.ninja`)
  - Arch / Omarchy: `sudo pacman -S ninja liburing pcre2`
  - Ubuntu / Debian: `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - Fedora: `sudo dnf install ninja-build liburing-devel pcre2-devel`
- Build tools (Windows): Visual Studio 2022/2026 (`cl.exe` x64, works in PowerShell, Developer Prompt, or MSYS2/UCRT64), CUDA Toolkit 12.x/13.0+, `ninja`, `python3`, and `pcre2` (via `vcpkg install pcre2:x64-windows-static` or `pcre2:x64-windows`; CI-verified across `dynamic-md`, `static-mt`, and `pascal-sm61`)
- Model weights (~46 GB NVMe total):
  - Target (`~44 GB`): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - Drafter (`~2 GB`, optional, strongly recommended): [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- Filesystem tip: Pass `--buffered-ple` if your filesystem does not support `O_DIRECT` (ZFS, overlayfs, tmpfs, or WSL2).

### 1. Build & Download Weights
```bash
git clone https://github.com/dialectmaterial/extensa.git
cd extensa

# Generate build.ninja and compile build/extensa + build/extensa-test
python3 configure.py --models=qwen4_moe
ninja

# Download raw Hugging Face safetensors (no conversion or repacking needed)
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ~/.local/share/models/qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.local/share/models/qwen4-35b-a3b-dflash2
```

#### Windows (Native MSVC + Ninja + IOCP)
Open an x64 Native Tools Command Prompt for VS 2022 (or run `vcvars64.bat`, or source MSVC + CUDA into an MSYS2/UCRT64 shell), install PCRE2 with `vcpkg`, and build natively:
```bat
:: Recommended: static MSVC runtime (/MT) + static PCRE2 (no pcre2-8.dll / vcruntime DLL dependency; works in PowerShell & MSYS2)
vcpkg install pcre2:x64-windows-static
python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
build\extensa-test.exe

:: Or dynamic (/MD + pcre2-8.dll on PATH):
vcpkg install pcre2:x64-windows
python configure.py --models=qwen4_moe --pcre2-dir C:\vcpkg\installed\x64-windows
ninja
```
Windows uses native IOCP overlapped async I/O (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, or `--buffered-ple`), Winsock2 (`WSAPoll`), `CreateFileMappingA`/`MapViewOfFile`, `GetLogicalProcessorInformationEx` hybrid P+E core discovery, and dynamic `vulkan-1.dll` loading for opt-in Vulkan iGPU offload (`EXTENSA_IGPU=1`).

### 2. Start the OpenAI + Anthropic-Compatible Server
```bash
./build/extensa serve ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --host 127.0.0.1 --port 8087 \
  --ctx 131072 --idle-sleep 300 \
  --model-name extensa-qwen4
```

Point any OpenAI-compatible client (Open WebUI, Pi, OpenCode, `curl`, Python SDK) at `http://127.0.0.1:8087/v1`, any Anthropic Messages client (Claude Code, Anthropic SDKs) at `http://127.0.0.1:8087`, or inspect live engine telemetry at `GET http://127.0.0.1:8087/metrics`.

### 3. Or Run One-Shot CLI
```bash
# Greedy speculative generation
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Write a clean C++20 lock-free ring buffer." \
  --effort low --temp 0.0 --max-tokens 512

# Grammar-constrained JSON Schema output (0.00 ms forced schema-key drafting)
printf '{"type":"object","properties":{"name":{"type":"string"},"version":{"type":"string"}},"required":["name","version"]}\n' > schema.json
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Return name and version for Extensa." \
  --json-schema schema.json --effort off --temp 0.0

# Inspect model shards, VRAM budget, and expert slot allocation
./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4 --ctx 16384

# Run unit & GPU/Vulkan/NPU kernel parity tests (127/127)
./build/extensa-test
```

---

## How it works

1. Three memory tiers. VRAM (under 7.6 GiB) holds the dense layers, the DFlash2 drafter, the KV cache and about 3,200 of the 10,240 MoE experts, chosen by a frequency-weighted cache. Pinned host RAM (16.9 GiB, or a memory-mapped file) holds every expert. The 19.1 GiB per-layer embedding table streams from NVMe through `io_uring` (IOCP on Windows).
2. Dense weights are quantized on load from BF16 to a 6.25-bit block format (`Q6_32`); experts stay in the checkpoint's NVFP4. Sampling, repetition penalty and speculative verification all run on the GPU, so little data crosses PCIe per token.
3. Speculative decoding. The DFlash2 drafter proposes tokens, a suffix automaton widens the window to 16 tokens on repeated text, and dual-branch tree verification checks two candidates per pass. Default verification preserves the target distribution; `--spec-relaxed` trades that for speed and is off by default.
4. Gated DeltaNet layers keep their recurrent state in FP16 and replay only accepted tokens, so rejected drafts need no state snapshots.
5. MoE decode runs expert hits on the GPU (NVFP4 Tensor Cores) while AVX2/AVX-VNNI CPU threads compute the misses at the same time. Prefill batches up to 16K tokens through FP8 and FP4 Tensor Core kernels.
6. Long context. INT4 KV (auto-selected on GPUs up to 10 GiB at `--ctx >= 32768`) is allocated in 1,024-token pages. Cold pages spill to pinned RAM, then to NVMe when free RAM drops below 2.5 GiB. Above 128K a parallel radix top-k selects the attended pages.

The detailed per-component description, with kernel names and measured gains, is in [`docs/HISTORY.md`](docs/HISTORY.md#architecture-detail-as-of-v073).

---

## Configuration & CLI Reference

<details>
<summary><strong>Click to expand CLI flags, environment overrides & HTTP endpoints</strong></summary>

### Subcommands
- `extensa inspect      <model_dir> [--ctx N]` — Print tensor inventory, VRAM budget, and expert cache slot count
- `extensa tokenize     <model_dir> (--prompt TEXT | --prompt-file PATH) [--effort xhigh|high|low|off]` — Inspect exact BPE + chat-template token IDs
- `extensa load-test    <model_dir> [--ctx N] [--buffered-ple]` — Benchmark cold load & warm-cache hydration
- `extensa generate     <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [options]` — One-shot CLI generation
- `extensa dump-logits  <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32 [--ctx N]` — Dump per-token FP32 logits (combine with `EXTENSA_DENSE_BF16=1` for KLD scoring)
- `extensa serve        <model_dir> [options]` — OpenAI + Anthropic-compatible HTTP/SSE server

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a Hugging Face PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`, e.g. `Qwen4-35B-A3B-omp-v3-lora`) on-load into dense BF16 weights before quantization (`0 B` extra VRAM, `0%` decode overhead; `qwen4_moe`) |
| `--spec-window <N>` | `8` | Maximum DFlash2 speculative verification window (SAM `match_len >= 8` widens up to `V=16`) |
| `--spec-relaxed <TAU[/H]>` | off (`0`) | Opt-in entropy-gated relaxed speculative acceptance (`EXTENSA_SPEC_RELAXED`; strictly OFF by default) |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged INT8/INT4 KV + host/NVMe cold-KV spill up to `1M` / `1,048,576`; `0` VRAM expert slots lost vs 128K) |
| `--kv-mode int8\|int4` | auto (`int4` on `<= 10 GiB` VRAM & `ctx >= 32K`, else `int8`) | QSA KV cache format (`int8` = 7 expert slots/1K page; `int4` = sign-magnitude Group-32 INT4 KV at 4 slots/1K page with FP8-TC compressed QSA indexer; explicit flag always wins; `qwen4_moe`) |
| `--vram-headroom <MiB>` | `64` | Free VRAM headroom reserved for desktop/compositor before sizing the expert cache |
| `--ple-cache-mb <N>` | `64` | Direct-mapped in-RAM PLE row cache size in MiB (`1–256`, rounded down to a power of 2) |
| `--effort <level>` | `low` | Qwen4 reasoning effort: `off` \| `low` \| `high` \| `xhigh` |
| `--temp <F>` / `--top-p <F>` / `--top-k <N>` | `0.0` (`0.7` in `serve`) / `0.95` / `40` | Sampling parameters (`0.0` = exact greedy) |
| `--rep-penalty <F>` / `--seed <N>` | `1.0` / `42` | On-GPU raw-logit repetition penalty & deterministic Philox4x32-10 RNG seed (`generate`; random per request in `serve` when omitted) |
| `--prompt-file` / `--prompt-ids-file` | none | Load raw/chat prompt from file or pre-tokenized comma/space-separated token IDs (`generate`, `dump-logits`) |
| `--max-tokens <N>` | `128` | Maximum generated tokens (`generate`) |
| `--json-object` / `--json-schema <PATH>` | off | Enforce valid JSON object or OpenAI JSON Schema via compiled PDA with `0.00 ms` forced-token speculation (`generate`) |
| `--host` / `--port` | `127.0.0.1` / `8087` | Bind address and TCP port (`serve`) |
| `--model-name <ID>` | `qwen4-35b-a3b` | Model ID advertised by `/v1/models` |
| `--api-key-file <PATH>` | none | Constant-time `Authorization: Bearer <key>` or `x-api-key: <key>` auth on `/v1/*` and `/metrics` (`/health` stays open) |
| `--idle-sleep <SEC>` | `0` (off) | Release 100% of VRAM & host experts after `SEC` idle seconds; auto-wake on next request |
| `--prefix-cache-disk-mib <N>` | auto (`2048` in `serve` if `>= 16 GiB` free disk; `0` in CLI) | NVMe disk budget in MiB for persisting `>= 2,048`-token v3 page-deduped Radix Prefix Cache checkpoints across `--idle-sleep` and server restarts (lazy write-back default: `0 B` SSD writes during active turns; pass `0` to disable; LRU eviction, always leaves `>= 4 GiB` free disk space; `qwen4_moe`) |
| `--prefix-cache-dir <PATH>` | `$XDG_CACHE_HOME/extensa/prefix-cache` | Directory for persistent Radix Prefix Cache checkpoints when `--prefix-cache-disk-mib > 0` (falls back to `~/.cache/extensa/prefix-cache`) |
| `--expert-profile <PATH>` | `<model_dir>/.extensa-warm-cache.bin` | Pre-warmed `40×256` hot-expert profile path |
| `--buffered-ple` | off (`O_DIRECT`) | Use buffered page-cache I/O instead of `O_DIRECT` for the NVMe PLE table |
| `--expert-store ram\|mmap` | `ram` | `mmap` is an opt-in fallback for hosts with less RAM than the 16.9 GiB expert arena: experts are packed once into a derived, deletable 16.9 GiB cache file and mapped read-only with `MADV_WILLNEED` missed-expert prefetch overlapping GPU hits in decode and hybrid CPU prefill, so the page cache backs them instead of swap. Needs that much free disk. Linux only for now (rejected on Windows); the default `ram` path is unchanged |
| `--expert-store-path <PATH>` | `<model_dir>/.extensa-expert-store.bin` | Expert store location (falls back to `$XDG_CACHE_HOME/extensa/` when `<model_dir>` is read-only) |
| `--raw` / `--profile` | off | Skip chat template framing / print per-component & 40-layer GPU/CPU join latency buckets (`generate`) |

### Environment Overrides
- `EXTENSA_CPU_THREADS` — Override AVX2/AVX-VNNI CPU MoE worker thread count (default: auto physical-core discovery — hybrid Intel P+E excluding LP-E, or 1 thread per physical core on non-hybrid SMT CPUs via sysfs `thread_siblings_list`, capped at 16; explicit override allowed up to `hardware_concurrency`)
- `EXTENSA_CPU_MOE_V2` — Toggle `v0.5.0` `cpu_nvfp4` V2 interleaved F16C/VNNI kernels + P-core-weighted pipelined Stage 5→6 schedule + `ng32` Stage-6 specialization (default: `1`; set `0` for V1 A/B benchmarking)
- `EXTENSA_CPU_SPIN_MODE` — WaitPkg CPU MoE worker & CUDA sync wait policy: `auto` (default: `UMONITOR`/`UMWAIT C0.1` + `TPAUSE C0.2` when CPUID WaitPkg is supported, else `short`), `tpause`, `short`, or `legacy` (original busy-spin)
- `EXTENSA_NPU_VISION` — Opt-in async zero-VRAM Intel NPU Vision ViT + PatchMerger backend (`1`/`0`, default: `0`; runtime `dlopen` of `libopenvino_c.so`, zero build deps, `0 MiB` VRAM borrowed, automatic CUDA fallback for unsupported patch counts or non-NPU hosts)
- `EXTENSA_NPU_VISION_PREC` / `EXTENSA_NPU_VISION_MAX_PATCHES` / `EXTENSA_NPU_VISION_CACHE_DIR` — Configure Intel NPU Vision precision (`w8a16` default or `fp16`), max padded patch bucket (`2048` default, `256..3200`), and compiled `.blob` cache directory (default `$XDG_CACHE_HOME/extensa/npu-vision`)
- `EXTENSA_IOURING_TIMEOUT_MS` — Override `io_uring` CQE wait timeout in milliseconds before falling back to `pread()` (default `10000` ms)
- `EXTENSA_PLE_CACHE_MB` — Override default in-RAM PLE row cache size in MiB (`1–256`, rounded down to a power of 2; overridden by `--ple-cache-mb`)
- `EXTENSA_VRAM_HEADROOM_MIB` — Override `--vram-headroom` (`16–1024` MiB, default `64`)
- `EXTENSA_VRAM_KV_PAGES` — Override maximum resident hot VRAM KV page count before spilling cold pages to pinned RAM
- `EXTENSA_KV_NVME_SPILL` — Toggle live NVMe cold-KV spill when OS `MemAvailable` drops below `2.5 GiB` (`1`/`0`, default: `1`; preserves RAM-pinned experts with zero OOM and reclaims temp files on reset)
- `EXTENSA_KV_HOST_CAP_PAGES` — Override maximum pinned host-RAM KV page count before spilling cold pages to NVMe (default: auto at `2.5 GiB` OS RAM headroom; set `0` to force direct VRAM → NVMe spill)
- `EXTENSA_KV_SPILL_DIR` — Override directory for unlinked NVMe cold-KV spill temp files (default: prefix-cache dir, `$XDG_CACHE_HOME/extensa/kv-spill`, or system temp dir; enforces `>= 4 GiB` free disk floor)
- `EXTENSA_QSA_RADIX_PAR` — Toggle multi-CTA 11+11+10-bit parallel QSA radix top-k for `> 128K` context (`1`/`0`, default: `1`; `8.5×` @ 256K / `11.0×` @ 512K / `13.15×` @ 1M bit-exact speedup, untouched `<= 128K`)
- `EXTENSA_MAX_VRAM_SLOTS` — Cap allocated VRAM expert cache slots (useful for simulating smaller GPUs)
- `EXTENSA_SHARED_NVFP4` — Toggle Blackwell NVFP4 `shared_expert` packing (`1`/`0`, default: `1` on `sm_100+`, auto `0` on `<sm_100` or under `EXTENSA_DENSE_BF16=1`; frees `-55.5 MiB` / `+33` VRAM expert slots while keeping GDN, QSA, HC, and `lm_head` strictly `Q6_32`)
- `EXTENSA_DF2_FAST` — Master toggle for `v0.7.0` DFlash2 accelerations (drafter-side only; target output unchanged) including 2-term FP16-exact TC 2K SWA (`3.17×` faster on 2K SWA, `-16%` 8.4K draft time) and NVFP4 projections (`1`/`0`, default: `1`)
- `EXTENSA_DF2_NVFP4_ALL` — Toggle Four-over-Six NVFP4 packing for all DFlash2 projections (`1`/`0`, default: `1` when `EXTENSA_DF2_FAST=1`; frees `-7.8 MiB` VRAM for `+5` extra hot expert slots)
- `EXTENSA_SAM_SKIP_DRAFT` — Toggle prompt-vs-self-aware SAM-skip DFlash2 controller (`1`/`0`, default: `1`; skips redundant DFlash2 passes on high-confidence verbatim suffix matches for `324–342 tok/s` byte-identical code edits and `240 tok/s` greedy JSON with zero prose/stochastic regression)
- `EXTENSA_DECODE_FUSE_V2` — Toggle `0.00e+00` bit-exact per-layer decode fusions (`-113` launches/round across router/plan, PLE norm/gate, and MoE combine+post-residual RMSNorm; `1`/`0`, default: `1`)
- `EXTENSA_PREFILL_V2` — Master toggle for `v0.7.0` prefill pipeline: persistent 8-worker pipelined `io_uring` PLE (`158.6 → 11.2 ms`, `ple_wait = 0.0 ms`), HC-V2 streaming-R + fused mix-quant + SwiGLU-FP8, and overlapped tail `restore` (`1`/`0`, default: `1`; set `0` to restore exact `v0.6.0` path for A/B/B/A benchmarking)
- `EXTENSA_TREE_SPEC` — Set to `0` to disable Dual-Branch Tree Speculation (default: `1`)
- `EXTENSA_BLOCK_VERIFY` — Set to `0` to disable Sun et al. Block Verification on stochastic decoding (default: `1`)
- `EXTENSA_STOCH_DRAFT` / `EXTENSA_DRAFT_T_MULT` — Control stochastic DFlash2 drafting and draft temperature multiplier
- `EXTENSA_DRAFT_VOCAB` — Override DFlash2 draft head shortlist size (`32768`, `81920`, or `0` for full 248K)
- `EXTENSA_CPU_SELECTOR` — Set to `1` to force CPU rank-256 DFlash2 candidate selector instead of GPU-mapped selector
- `EXTENSA_GPU_PREFILL_MIN` — Minimum prompt token count to activate layerwise PCIe streaming GPU prefill (default `96`)
- `EXTENSA_PREFILL_FP8_TC` / `EXTENSA_PREFILL_FP8_FAST_ACCUM` — Toggle Blackwell `cublasLt` FP8-E4M3 dense prefill (default `1`; auto-disabled under `EXTENSA_DENSE_BF16=1`)
- `EXTENSA_PREFILL_FP4_TC` / `EXTENSA_PREFILL_FP4_TC_N128` / `EXTENSA_PREFILL_CPU_SHARE` — Control Blackwell W4A4 NVFP4 prefill MoE (`N=128/K=128` default `1`) and hybrid CPU prefill offload share on unpinned layers
- `EXTENSA_QSA_LEGACY` / `EXTENSA_GDN_WY_LEGACY` / `EXTENSA_GDN_STATE_FP32` — Set to `1` to fall back from `v0.4.0` Phase 8A batched FP8-TC QSA prefill, Phase 8B 2-pass Single-FP16 WY GDN prefill, or Phase 9B FP16 transposed GDN state for A/B/B/A benchmarking
- `EXTENSA_IGPU` / `EXTENSA_IGPU_FRAC` / `EXTENSA_IGPU_MIN_U` — Opt-in zero-copy Vulkan integrated GPU MoE co-processor (`EXTENSA_IGPU=1`, default fraction `0.45` or `1.0` for low-CPU-load mode, minimum unique misses `8`)
- `EXTENSA_DENSE_BF16` — Set to `1` to keep dense weights in raw BF16 for reference KLD measurement
- `EXTENSA_DISABLE_THP_PIN` — Set to `1` to disable 2 MiB THP pinned host arena registration
- `EXTENSA_FAST_LOAD` / `EXTENSA_LOAD_PROFILE` — Toggle overlapped GPU-wake + multi-threaded `O_DIRECT` single-pass shard loading (default: `1`; set `0` for legacy sequential loader) and optional per-phase load timing diagnostics (`1`/`0`, default: `0`)
- `EXTENSA_EXPERT_STORE` / `EXTENSA_EXPERT_STORE_PATH` — Same as `--expert-store` / `--expert-store-path` (the flags win)
- `EXTENSA_EXPERT_STORE_MADV` — `madvise` hint for the mapped expert store: `random` (default), `normal` or `sequential`
- `EXTENSA_PREFIX_CACHE_DISK_MIB` / `EXTENSA_PREFIX_CACHE_DIR` — Same as `--prefix-cache-disk-mib` / `--prefix-cache-dir` (CLI flags win); stores checkpoints in v3 content-addressed page-deduped format (`pages/<hash16>-<bytes>.kvpg` + compact `.ecpk` manifests, auto-purging stale v1/v2 files and unreferenced `.kvpg` pages)
- `EXTENSA_PREFIX_CACHE_WRITE_MODE` — Disk prefix-cache write policy: `lazy` (default: 0 SSD writes during active turns, flushing leaf checkpoints on `--idle-sleep`, clean `SIGTERM`/`SIGINT` shutdown, or RAM eviction; throttles `> 1.5 GiB` streaming saves to `>= 16,384` new tokens and `>= 60s`) or `eager` (immediate per-turn persistence for testing/rollback)

### HTTP Endpoints
- `POST /v1/chat/completions` — OpenAI chat completions (SSE streaming, `<think>` separation, `reasoning_effort`, `developer` role, incremental streaming `tools` / `tool_calls` & `tool` messages, token-level forced `tool_choice` (`none` / `auto` / `required` / named function) + `parallel_tool_calls`, exact SSE `stop` sequences, `seed`, `repetition_penalty`, `stream_options.include_usage`, `response_format`: `json_object` / `json_schema`)
- `POST /v1/messages` — Anthropic Messages API (SSE `message_start` / `content_block_*` / `message_delta` / `message_stop` & non-streaming JSON, `system` string/blocks, `thinking` + `output_config.effort`, incremental streaming `tool_use` / `tool_result`, `tool_choice` (`auto` / `none` / `any` / `tool`) + `disable_parallel_tool_use`, `stop_sequences`, `x-api-key` auth, Anthropic-formatted JSON errors)
- `GET /v1/models` — Active model metadata (non-blocking fast path)
- `GET /metrics` — Live JSON telemetry: active expert slots, overall & decode-only expert hit rates, speculative acceptance / Branch B wins / grammar-forced tokens, and Radix Prefix Cache deduplication stats
- `GET /health` · `GET /` — Non-blocking health & sleep-state probe (never blocks during prefill, generation, or sleep)
- HTTP/1.1 transport: Supports `Content-Length` and RFC 9112 `Transfer-Encoding: chunked` request bodies (32 MiB limit with `413 Payload Too Large`), `Expect: 100-continue`, CORS headers (`Authorization`, `x-api-key`, `anthropic-version`, `anthropic-beta`), and instant client-disconnect cancellation across queued sockets, prefill chunks, and decode.

</details>

---

## Project Layout

```text
extensa/
├── configure.py                 # Generates build.ninja (--models, --cuda-arch, --cuda-path, --static, --portable, --lto, --debug)
├── docs/                        # Architecture, roadmap & performance notes (ROADMAP.md, DEAD_ENDS.md, DEBT.md, HISTORY.md, SM61_DP4A_REPORT.md)
├── tools/                       # A/B/B/A benchmark judge (bench_ab.py); bench_suite.py and eval_kld.py land in v0.8.0
├── include/extensa/ & src/
│   ├── core/                    # TigerStyle asserts, zero-dep JSON, safetensors, auto-config, 2 MiB THP/VRAM/mmap arenas, v3 page-deduped NVMe Radix Prefix Cache, io_uring/IOCP PLE
│   ├── ops/                     # Modular CUDA kernels (gemm.cu, gemv_{fp8_bf16,moe_nvfp4,q6,sm61}.cu), cpu_nvfp4 V2 + WaitPkg & Vulkan iGPU shaders
│   ├── tokenizer/               # Native tiktoken.model BPE + PCRE2-JIT pretokenizer + chat framing
│   ├── server/                  # Non-blocking OpenAI + Anthropic HTTP/SSE server, incremental streaming tool calling, forced tool_choice, JSON Schema PDA grammar, exact SSE stop filter, /metrics & idle-sleep
│   └── models/qwen4_moe/        # Modular engine (engine_{init,cache,decode,prefill}.cpp, ops_{hc_ple,gdn,qsa}.cu, dflash2, lora, vision, vision_npu.cpp) + inkling2_mini
└── tests/                       # Modular C++20/CUDA/Vulkan/NPU unit & parity suite (test_{core_server,qwen4_kernels,qwen4_phases,inkling2}.cpp, 127/127)
```

---

## History, dead ends and debt

- [`docs/HISTORY.md`](docs/HISTORY.md): milestone log for Phases 1–21 and `v0.7.3`, with the numbers measured at each step.
- [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md): optimizations that were measured and rejected, and why.
- [`docs/DEBT.md`](docs/DEBT.md): known engineering debt that is deferred on purpose.
- [`docs/ROADMAP.md`](docs/ROADMAP.md): current targets and kill lines.

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments (`squid5060`, Basalt/Strata, FlashInfer/NVIDIA Model Optimizer, Google Research TurboQuant, and RadixArk/Qwen).
