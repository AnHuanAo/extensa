# Stability contract

This page defines what Extensa promises to keep stable from `v1.0.0` on. Anything listed under **Frozen** changes only in a new major version, and only after a deprecation that lasts at least one minor release. Additive changes are allowed in minor releases: new verbs, new flags, new optional request fields, new response or metrics keys. Anything listed under **Experimental** may change in any release.

Clients should ignore JSON keys they do not recognise. Extensa may add keys to any response.

## Frozen at `v1.0.0`

### CLI

These verbs, and the flags listed in the table below, keep their names and meanings. The table is authoritative: flags shown in `extensa --help` that do not appear in this table (such as `--spec-relaxed` and `--deterministic-promotions`) are experimental and listed under **Experimental and unstable**.

| Verb | Frozen flags |
|---|---|
| `inspect <model_dir>` | `--ctx`, `--kv-mode auto\|int8\|int4` |
| `tokenize <model_dir>` | `--prompt`, `--prompt-file`, `--effort` |
| `load-test <model_dir>` | `--lora`, `--lora-scale`, `--ctx`, `--kv-mode`, `--buffered-ple`, `--direct-ple` |
| `generate <model_dir>` | `--prompt`, `--prompt-file`, `--prompt-ids-file`, `--image`, `--lora`, `--lora-scale`, `--dflash`, `--spec-window`, `--max-tokens`, `--temp`, `--top-p`, `--top-k`, `--rep-penalty`, `--seed`, `--effort`, `--ctx`, `--kv-mode`, `--vram-headroom`, `--ple-cache-mb`, `--buffered-ple`, `--direct-ple`, `--raw`, `--profile`, `--prefix-cache-dir`, `--prefix-cache-disk-mib`, `--json-object`, `--json-schema`, `--expert-profile` |
| `dump-logits <model_dir>` | `--prompt`, `--prompt-file`, `--prompt-ids-file`, `--out`, `--lora`, `--lora-scale`, `--ctx`, `--kv-mode`, `--ple-cache-mb`, `--rows-from` |
| `serve <model_dir>` | `--lora`, `--lora-scale`, `--dflash`, `--spec-window`, `--host`, `--port`, `--model-name`, `--api-key-file`, `--cors-origin`, `--idle-sleep`, `--sse-keepalive-ms`, `--temp`, `--top-p`, `--top-k`, `--ctx`, `--kv-mode`, `--vram-headroom`, `--ple-cache-mb`, `--effort`, `--buffered-ple`, `--direct-ple`, `--prefix-cache-dir`, `--prefix-cache-disk-mib` |
| `setup` | `--list`, `<agent>` (`pi`, `omp`, `claude-code`, `codex`, `opencode`), `--dry-run`, `--apply`, `--check`, `--uninstall`, `--force`, `--url`, `--model`, `--provider`, `--api-key`, `--ctx`, `--config-path` |
| `--help`, `--version` | |

`--buffered-ple` selects buffered PLE reads and `--direct-ple` selects direct reads. Without an explicit mode, Qwen4 uses buffered reads for RAM-backed experts on hosts with at least 48 GiB total and 32 GiB available RAM. These hosts default to a 256 MiB row cache when eligible. Direct reads use the standard 8 or 64 MiB default. An explicit `--ple-cache-mb` overrides automatic sizing. `dump-logits` retains direct reads by default for fidelity comparisons.

Also frozen:

- Exit status `0` on success, `2` on a usage error, and non-zero on any other failure.
- `serve` defaults: binds `127.0.0.1:8087`; `--host` takes an IPv4 literal or `localhost`.
- `--effort` levels: `off`/`none`/`disabled`, `minimal`, `low`, `medium`, `high`, `xhigh`/`max`, or a number in `[0, 1]`.
- The `dump-logits` output format: headerless native `float32` (little-endian on every supported platform), one row of logits per token, rows from `--rows-from` on.

Human-readable output on stdout and stderr (progress lines, warnings, `inspect` and `load-test` reports) is not frozen. Do not parse it.

### HTTP API (`serve`)

| Route | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming and non-streaming, tools, `response_format` |
| `POST /v1/responses` | OpenAI Responses, streaming and non-streaming |
| `POST /v1/messages` | Anthropic Messages, streaming and non-streaming, tools |
| `POST /v1/messages/count_tokens` | Anthropic token counting |
| `GET /v1/models` | OpenAI model list |
| `GET /health`, `GET /` | Liveness; unauthenticated |
| `GET /metrics` | Runtime state as JSON |

Each protocol route accepts the subset of its upstream request schema that Extensa implements, and returns errors in that protocol's error shape. Auth (`Authorization: Bearer <key>` or `x-api-key: <key>`) applies to every route except `/health`, `/` and `OPTIONS` preflight once `--api-key-file` is given.

### Response keys

`GET /v1/models`: each entry in `data` carries `id`, `object` (`"model"`), `owned_by` (`"extensa"`), `max_model_len`, `kv_vram_cap_pages`, and `capabilities`.

`capabilities` is a versioned object, also present in `/metrics`:

```json
"capabilities": {"version": 1, "kv_vram_cap_pages": 123, "kv_page_tokens": 1024}
```

- `version` is an integer. It increases only when an existing `capabilities` key changes meaning; new keys do not bump it.
- `kv_vram_cap_pages` and `kv_page_tokens` are integers, or `null` while the engine is asleep, unhealthy or not loaded.

`GET /metrics` always carries `status` (`"awake"`, `"sleeping"` or `"error"`), `model`, `max_ctx`, `requests_total`, `kv_vram_cap_pages` and `capabilities`. When `status` is `"awake"` it also carries `cuda_healthy`, `current_pos`, `tokens_processed` and `prefix_cache_hit_ratio` (a number, or `null`). A failed CUDA teardown answers `/metrics` and `/health` with HTTP 503 and `status: "error"`. Every other `/metrics` key (cache counters, spill and pinning figures, speculation statistics) is diagnostic and not frozen.

### Numerical fidelity gate

A release, and any change to numerics, must pass `tools/eval_kld.py` against a BF16 weights + INT8 KV gold run of `dump-logits` on the same prompts:

- mean KL divergence `<= 0.025`, the tool's fixed `LIMIT`;
- per-row `p95` and `max` KL reported alongside the mean, so a regression in the tail is visible even when the mean passes.

The threshold and the gold configuration are part of the contract. Tightening the threshold is allowed in a minor release; loosening it is a major change.

## Experimental and unstable

These may change or disappear in any release, with no deprecation period:

- **Every `EXTENSA_*` environment variable.** They are tuning and diagnostic knobs; [ENV.md](ENV.md) lists all of them. Use a frozen CLI flag where one exists.
- **The Intel NPU vision backend** (`--enable-npu-vision`, `EXTENSA_NPU_VISION*`) and **the Vulkan iGPU MoE co-processor** (`--enable-vk-igpu`, `EXTENSA_IGPU*`). Both are off by default, and neither has CI hardware coverage.
- **`--spec-relaxed TAU[/H]`** (and `EXTENSA_SPEC_RELAXED`). Relaxed acceptance trades exactness for speed: output no longer follows the target distribution exactly, and the flag's syntax and presets may change.
- **`--deterministic-promotions`.** Drains async expert-cache promotions synchronously at fixed boundaries to remove promotion-timing races (the same mechanism `dump-logits` uses); it does not guarantee byte-identical `generate` text, because batched prefill/verify GPU kernels use floating-point `atomicAdd` reductions and dynamic VRAM cache sizing can vary across runs. Its semantics may change.
- **`--expert-store`, `--expert-store-path`**, other flags not in the frozen table above, and any flag that only exists for one model.
- **`/metrics` diagnostic keys** beyond those listed above.
- **Performance figures.** Throughput, latency and memory use are not part of the contract.
- **On-disk formats**: the prefix cache, the warm expert profile, the KV spill file and the NPU vision cache. These may be invalidated by any release; Extensa rebuilds them.
- **The `inkling2_mini` model** is a portability target. Its CLI surface matches `qwen4_moe` where it implements the same verb, but model-specific behaviour is not frozen.

### Reserved namespaces

The `extensa.*` name prefix (in request and response JSON, such as an `extensa` extension object or `extensa.`-prefixed fields) and the `X-Extensa-*` HTTP header prefix are reserved for Extensa extensions planned for `v1.1` (DeLaForge). Nothing in `v1.0.0` defines keys in them. Clients must not send fields or headers in these namespaces, because their meaning will be assigned later.

## Known gap: prefill fidelity is not independently gated

`dump-logits`, and therefore the `eval_kld.py` gate, runs every prompt token through the decode path, one `forward_token` call at a time. It does not exercise batched prefill (`forward_prefill_gpu` with its megabatch plan, grouped MoE prefill kernels, FP8/FP4 tensor-core prefill GEMMs, the chunkwise Gated DeltaNet prefill and QSA prefill attention).

Consequences:

- A change that alters batched prefill numerics can pass the KLD gate unchanged.
- In real `generate` and `serve` runs, the prompt goes through batched prefill and only the generated tokens go through decode. The gate measures the second half of that path.
- On supported GPUs, `extensa-test` compares batched INT8 QSA prefill against both an independent FP64 attention reference and the decode kernel. It covers 16- and 17-token batches, contiguous and paged KV, and dense and sparse attention. Separate tests check INT4 attention and fused hyper-connection (HC) prefill operations. These kernel tests do not measure end-to-end prefill KLD against BF16 gold logits.

Until a prefill-logits gate exists, PRs that touch prefill code must say so and include their own evidence, such as parity-test results and generation comparisons (see [CONTRIBUTING.md](../CONTRIBUTING.md)). Closing this gap is planned before the gate is treated as covering the whole inference path.
