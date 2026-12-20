<p align="center">
  <img src="assets/descartes-extensa-hero.png" alt="Extensa — Descartes halftone banner" width="100%">
</p>

<p align="center">
  <em>"This world, that is, the whole universe of corporeal substance, has no limits to its extension."</em><br>
  — René Descartes, <em>Principles of Philosophy</em>, Part II, §21 (1644)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-222222?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/dialectmaterial/extensa/releases/latest"><img src="https://img.shields.io/badge/release-v0.8.0-222222?style=flat-square" alt="v0.8.0"></a>
  <a href="configure.py"><img src="https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__120a%20%C2%B7%208%20GB%20VRAM-222222?style=flat-square" alt="CUDA sm_61 to sm_120a · 8 GB VRAM"></a>
  <a href="configure.py"><img src="https://img.shields.io/badge/C%2B%2B20%20%2B%20CUDA-Zero%20Python-222222?style=flat-square" alt="C++20 + CUDA · Zero Python"></a>
</p>

**Extensa** runs **Qwen4-35B-A3B** (~36 GB of weights) on an **8 GB NVIDIA laptop GPU** at **200+ tok/s chat average** (`294 tok/s` peak, `5,723 tok/s` 10.4K cold prefill, `1M` elastic context), loading raw Hugging Face safetensors directly with zero Python at runtime. It unifies VRAM, pinned host RAM, AVX2/AVX-VNNI CPU cores, and NVMe storage into a single memory hierarchy behind an OpenAI- and Anthropic-compatible local server.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-5060-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-5060-light.png">
    <img src="assets/benchmark-5060-dark.png" alt="Extensa v0.8.0 benchmarks on an NVIDIA RTX 5060 Laptop GPU (8 GB)" width="100%">
  </picture>
</p>

## Quick Start

### 1. Get Extensa & model weights

Download a prebuilt Linux binary from [Releases](https://github.com/dialectmaterial/extensa/releases/latest), or build from source in three lines:

```bash
git clone https://github.com/dialectmaterial/extensa.git && cd extensa
python3 configure.py --models=qwen4_moe
ninja
```

Download the raw Hugging Face safetensors (no conversion or repacking needed):

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ~/.local/share/models/qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.local/share/models/qwen4-35b-a3b-dflash2
```

<details>
<summary>Hardware requirements, Linux distro packages &amp; Windows MSVC build</summary>

- **GPU:** NVIDIA Blackwell (`sm_120a`, primary target), Ada/Ampere (`sm_89`/`sm_86`), Turing (`sm_75`), or Pascal (`sm_61` via `__dp4a`, CUDA 12.x), `>= 8 GB` VRAM. Cards with `>= 24 GB` hold all experts in VRAM.
- **CPU & RAM:** x86_64 with `AVX2` + `FMA` + `F16C` (`AVX-VNNI` auto-detected); 32 GB RAM recommended for 8–16 GB GPUs, or pass `--expert-store mmap` on 16 GB Linux hosts.
- **Storage:** ~46 GB NVMe (`~44 GB` target + `~2 GB` optional DFlash2 drafter). Pass `--buffered-ple` on filesystems without `O_DIRECT` (ZFS, overlayfs, tmpfs, WSL2).
- **Linux build deps** (CUDA 13.0+ for Blackwell / 12.x for `sm_61`–`sm_89`, `g++` C++20, `python3` for `configure.py` only):
  - Arch / Omarchy: `sudo pacman -S ninja liburing pcre2`
  - Ubuntu / Debian: `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - Fedora: `sudo dnf install ninja-build liburing-devel pcre2-devel`
- **Windows (native MSVC + Ninja + IOCP):** Open an x64 Native Tools Command Prompt for VS 2022/2026:
  ```bat
  vcpkg install pcre2:x64-windows-static
  python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
  ninja
  build\extensa-test.exe
  ```
  For a dynamic `/MD` build, install `pcre2:x64-windows` and omit `--static`.

</details>

### 2. Start the server

```bash
./build/extensa serve ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --ctx 131072 --idle-sleep 300 --model-name extensa-qwen4
```

Listens on `http://127.0.0.1:8087` by default, auto-selecting `--kv-mode int4` on `<= 10 GiB` GPUs and releasing `100%` of VRAM after 300 s idle.

### 3. Connect your coding agent

Wire supported coding agents automatically with the built-in zero-dependency `extensa setup` helper (dry-run by default; atomic `0600` writes that preserve existing settings; supports `--check` and `--uninstall`):

```bash
./build/extensa setup --list
./build/extensa setup pi --apply           # Pi Coding Agent (~/.pi/agent/models.json)
./build/extensa setup claude-code --apply  # Claude Code (~/.claude/settings.json)
./build/extensa setup codex --apply        # Codex CLI (~/.codex/config.toml)
./build/extensa setup omp --apply          # Oh My Pi (~/.omp/agent/models.json)
./build/extensa setup opencode --apply     # OpenCode (~/.config/opencode/opencode.json)
```

Or point any OpenAI (`/v1`) or Anthropic Messages client manually:

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8087" ANTHROPIC_API_KEY="local-extensa"
export OPENAI_BASE_URL="http://127.0.0.1:8087/v1"  OPENAI_API_KEY="local-extensa"
```

## Benchmarks & Verification

Single-stream (`c=1`), single device: **NVIDIA RTX 5060 Laptop 8 GB (`sm_120a`, 115 W)**, Intel Core Ultra 7 255H, 32 GB DDR5, NVMe SSD. Extensa `v0.8.0` running `Qwen4-35B-A3B-NVFP4` + `DFlash2` + `--kv-mode int4`, all 8 routed experts active.

| Workload | `v0.8.0` Result | Details |
|---|---:|---|
| 6-prompt chat (`chat_6prompt.json`, `T=0.7`, 2-pass) | **200.6 tok/s** mean | `195.1` median · coding `197–225` · reasoning `292` |
| Bundled 6-chat (`tools/bench_suite.py`, `T=0.7`) | **191.2 tok/s** mean | creative `142–148` · tech `178–187` · coding `218–274` |
| 10.4K long-context (`tools/bench_suite.py`, `T=0.7`) | **162.4 tok/s** decode | **5,723 tok/s** cold prefill (`1.82 s`) |
| Greedy decode (`T=0.0`) | **286.1 tok/s** | **293.8 tok/s** peak · `329 tok/s` 2-turn coding edits (suffix cache) |
| 470K / 650K long-context NIAH | **155.9 tok/s** @ 470K | `3/3` needles retrieved · `236.5K tok/s` NVMe prefix restore |
| Output fidelity (`tools/eval_kld.py` vs BF16+INT8 gold) | **KLD = 0.0237 <= 0.025** | `100%` top-5 · deterministic `0.0001` run-to-run noise |

**How claims are checked:**
- **Quality gate:** Deterministic `extensa dump-logits` scored by [`tools/eval_kld.py`](tools/eval_kld.py) against a raw BF16 dense + INT8 KV gold reference (`KLD <= 0.025`, `0.0001` run-to-run noise). Quantized paths pass the gate; "bit-exact" is used only for `0.00e+00` divergence.
- **Speed gate:** Quiet-CPU interleaved `A/B/B/A` paired runs via [`tools/bench_ab.py`](tools/bench_ab.py) and [`tools/opt_loop.py`](tools/opt_loop.py) (`nice -n 19`, thermal gating, `T=0.0` `--warmup` pre-screen). Levers that miss their kill line are reverted.
- **Honest scope:** CI builds CUDA and runs CPU/loopback tests on Linux (including ASan/UBSan) and Windows (3 MSVC configs), with no GPU CI runner yet—all GPU numbers come from one machine. Rejected ideas are logged in [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md) (34 entries); open shortcuts are tracked in [`docs/DEBT.md`](docs/DEBT.md).

## How It Works

- **Three-tier memory hierarchy:** Keeps dense layers, DFlash2, KV cache, and up to `3,411` hot MoE experts in `<7.6 GiB` VRAM; all 10,240 experts in pinned host RAM (or `--expert-store mmap` on 16 GB hosts); and the 19.1 GiB per-layer embedding table streamed directly from NVMe via `io_uring` (IOCP on Windows).
- **Hybrid GPU + CPU MoE decode:** Runs VRAM-resident experts on NVFP4 Tensor Cores while AVX2/AVX-VNNI CPU threads compute misses concurrently through a zero-copy `UMWAIT` doorbell and inline fused combine, with on-GPU sampling and verification keeping PCIe traffic minimal.
- **Lossless speculative decoding:** Pairs the NVFP4 DFlash2 drafter with an online suffix automaton (`V=16`) and a zero-extra-verify-cost residual 2-branch tree for `T>0` sampling, preserving the target distribution (`--spec-relaxed` is opt-in and off by default).
- **Elastic 1M context & lazy NVMe prefix cache:** Demand-pages INT4/INT8 KV in 1K-token blocks (spilling cold pages to host RAM and then NVMe with zero VRAM expert slots lost from 128K to 1M), backed by a page-deduped NVMe radix prefix cache (`0 B` SSD writes during active chat) and `0 MiB` `--idle-sleep`.
- **Cross-generation NVIDIA & native OS builds:** Supports Blackwell (`sm_120a`), Ada/Ampere (`sm_89`/`sm_86`), Turing (`sm_75`), and Pascal (`sm_61` via `__dp4a`) on Linux and Windows MSVC, with streaming tool calls, JSON Schema grammar enforcement, and zero-overhead on-load LoRA merging (`--lora`).

<details>
<summary><strong>CLI reference, HTTP endpoints, environment knobs &amp; experimental backends</strong></summary>

### Subcommands & One-Shot Examples

```bash
# One-shot generation, JSON Schema grammar, model inspection & unit tests
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Write a C++20 lock-free ring buffer." --effort low --temp 0.0 --max-tokens 512

./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4 --ctx 16384
./build/extensa tokenize ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Hello"
./build/extensa dump-logits ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt-file prompt.txt --out out.f32
./build/extensa-test              # full unit & GPU parity suite (--cpu-only for host-only)
```

### Core CLI Flags (`serve`, `generate`, `setup`)

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a PEFT LoRA adapter on-load (`0 B` extra VRAM, `0%` decode overhead) |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged KV + host/NVMe spill up to `1M`) |
| `--kv-mode auto\|int8\|int4` | `auto` | Auto-selects `int4` on `<= 10 GiB` VRAM at `--ctx >= 32768`, else `int8` |
| `--spec-window <N>` / `--spec-relaxed <TAU[/H]>` | `8` / off | Max DFlash2 verify window (SAM widens to `16`); opt-in non-exact relaxed accept |
| `--effort <off\|low\|high\|xhigh>` | `low` | Qwen4 reasoning effort control |
| `--temp` / `--top-p` / `--top-k` / `--rep-penalty` / `--seed` | `0.0` (`0.7` serve) / `0.95` / `40` / `1.0` / `42` | On-GPU sampling and deterministic Philox4x32-10 RNG controls |
| `--json-object` / `--json-schema <PATH>` | off | Compiled PDA grammar enforcement with `0.00 ms` forced-token speculation (`generate`) |
| `--host` / `--port` / `--model-name` | `127.0.0.1` / `8087` / `qwen4-35b-a3b` | Server bind address, port, and advertised `/v1/models` ID (`serve`) |
| `--api-key-file <PATH>` / `--cors-origin <ORIGIN>` | none / off | Constant-time Bearer / `x-api-key` auth on `/v1/*` and `/metrics`; opt-in CORS |
| `--idle-sleep <SEC>` | `0` (off) | Release `100%` of VRAM & host experts after `SEC` idle seconds; auto-wake on request |
| `--prefix-cache-disk-mib <N>` / `--prefix-cache-dir <PATH>` | auto (`2048` in `serve` if `>= 16 GiB` free) | Lazy v3 page-deduped NVMe Radix Prefix Cache (`0` to disable; `$XDG_CACHE_HOME/extensa/prefix-cache`) |
| `--expert-store ram\|mmap` / `--expert-store-path <PATH>` | `ram` | Linux-only `mmap` fallback for 16 GB RAM hosts (`MADV_WILLNEED` prefetched) |
| `--vram-headroom <MiB>` / `--ple-cache-mb <N>` / `--buffered-ple` | `64` / `64` / off | VRAM desktop reserve, in-RAM PLE row cache (`1–256` MiB), buffered I/O fallback |
| `setup <agent> [--dry-run\|--apply\|--check\|--uninstall]` | `--dry-run` | Wire `pi`, `omp`, `claude-code`, `codex`, or `opencode` (`--url`, `--model`, `--provider`, `--api-key`, `--ctx`, `--config-path`) |

### HTTP Endpoints (`extensa serve`)

- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming, `<think>` separation, `reasoning_effort`, streaming `tool_calls`, forced `tool_choice`, `response_format` JSON / JSON Schema, exact SSE `stop` sequences).
- `POST /v1/responses` — OpenAI Responses API (used by Codex CLI).
- `POST /v1/messages` & `POST /v1/messages/count_tokens` — Anthropic Messages API (SSE event stream, `thinking`, `output_config.effort`, streaming `tool_use` / `tool_result`, multimodal inputs, `x-api-key` auth).
- `GET /v1/models` — Non-blocking model metadata.
- `GET /metrics` — Live JSON telemetry (VRAM slots, hit rates, speculation stats, prefix-cache dedup).
- `GET /health` · `GET /` — Non-blocking liveness and sleep-state probe.

### Key Environment Overrides & Experimental Opt-In Backends

- Runtime tuning: `EXTENSA_CPU_THREADS`, `EXTENSA_DENSE_BF16=1` (gold KLD reference), `EXTENSA_VRAM_HEADROOM_MIB`, `EXTENSA_MAX_VRAM_SLOTS`, `EXTENSA_KV_NVME_SPILL`, `EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager`, `EXTENSA_IOURING_WORKERS`. Remaining env consolidation is tracked in [`docs/DEBT.md`](docs/DEBT.md) (#4) and retired toggles in [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md).
- **Experimental backends (OFF by default, opt-in at configure time, no CI hardware coverage):**
  - Intel NPU Vision (`configure.py --enable-npu-vision`, `EXTENSA_NPU_VISION=1`): runs Qwen4 ViT via runtime-loaded `libopenvino_c.so` with `0 MiB` VRAM.
  - Vulkan iGPU MoE (`configure.py --enable-vk-igpu`, `EXTENSA_IGPU=1`): offloads a fraction of CPU MoE misses to an integrated GPU (`subgroupSize=32`).

</details>

## Documentation & License

- [`llms.txt`](llms.txt) — concise machine-readable overview for agents and tools
- [`docs/HISTORY.md`](docs/HISTORY.md) — release receipts (`v0.8.0` and earlier) and per-component architecture notes
- [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md) — 34 rejected optimizations with measured receipts
- [`docs/DEBT.md`](docs/DEBT.md) — deferred engineering debt and open items
- [`docs/ROADMAP.md`](docs/ROADMAP.md) · [`docs/SM61_DP4A_REPORT.md`](docs/SM61_DP4A_REPORT.md) — phase targets and Pascal `sm_61` report

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments.
