# Engineering Debt

Known shortcuts that are deferred on purpose. Each entry says what is wrong, why it matters, and what would close it. Sizes and counts were taken at `main@235f241`, after the 4-pass de-bloat (Pass 1 env and dead-code purge, Pass 2 file splits, Pass 3 experimental-backend gating, Pass 4 docs); re-measure before acting on them. Entry numbers are stable: resolved entries stay in place, marked as such.

## 1. No GPU CI runner

- State: `.github/workflows/ci-linux.yml` and `ci-windows.yml` compile the CUDA code and run CPU-only unit, adversarial and loopback HTTP tests on hosted runners. No GPU kernel, parity test, KLD check or benchmark runs in CI.
- Impact: every GPU result in `README.md` comes from one RTX 5060 Laptop. A kernel regression on `sm_120a`, `sm_89`, `sm_86`, `sm_75` or `sm_61` is caught only when someone runs `./build/extensa-test` on that hardware.
- To close: a self-hosted GPU runner (at least one `sm_120a` card) that runs `./build/extensa-test` and a short `tools/eval_kld.py` gate on every merge to `main`.

## 2. Benchmark numbers are not yet reproducible from one harness

- State: `tools/bench_suite.py` (chat and long-context suite) and `tools/eval_kld.py` (KLD over `dump-logits` output) have landed locally, next to the `tools/bench_ab.py` A/B/B/A judge. The README numbers still come from earlier ad hoc runs, and its `llama.cpp` figures are reference figures, not runs on the same machine.
- To close: re-run the README numbers through `tools/bench_suite.py` and `tools/eval_kld.py` and paste the results before `v1.0.0`.

## 3. Monolithic CUDA and engine files — resolved in Pass 2

- Split by kernel family with no behaviour change. Every file in `src/` is now at most 3,530 lines (largest: `src/models/qwen4_moe/ops_hc_ple.cu`). Incremental compile of `gemv_q6` went from `21.95s` to `4.84s`, and of `ops_qsa` from `18.86s` to `5.87s-9.04s` per split unit. `AGENTS.md` (Source Map) lists the split files.
- Remaining: the test sources were not split (`tests/test_qwen4_phases.cpp` is the largest source file, at about 9.1K lines).

## 4. Environment-variable sprawl — cut in Pass 1, consolidation open

- State: Pass 1 removed 95 dead-end and legacy toggles with their unreachable kernels, cutting the surface by more than half: `180 -> 86` distinct `EXTENSA_*` symbols in `src/` and `include/` (15 compile-time macros, 71 runtime knobs). The runtime knobs are still read through `getenv` calls scattered across `src/`.
- Impact: there is no single list of supported settings, and tests need per-knob override hooks.
- To close: read every runtime knob once at startup into one typed config struct, and promote the few user-facing ones to CLI flags.

## 5. Experimental backends without hardware coverage — isolated in Pass 3

- State: Intel NPU vision and the Vulkan integrated-GPU MoE path are compiled only with `configure.py --enable-npu-vision` and `--enable-vk-igpu`, both OFF by default. When enabled, each is still tested on one machine only and has no CI coverage.
- To close: add an enabled build to hardware CI, or retire the backend.

## 6. Platform gaps

- `--expert-store mmap` is Linux-only; Windows rejects it.

## 7. `dump-logits` is not deterministic past row 0

- State: on the same binary, `dump-logits` rows 1..72 vary by about `0.03-0.04` KLD run to run; row 0 is deterministic (`0.000007` KLD). `resolve_and_run_moe` (`src/models/qwen4_moe/engine_decode.cpp`) polls asynchronous host-to-device `promo_ring_` completions, so which experts are resident, and with it the numerics, depends on transfer timing.
- Impact: this run-to-run noise alone exceeds the `KLD <= 0.025` gate, so `tools/eval_kld.py` comparisons beyond row 0 cannot separate a regression from timing.
- To close: a synchronous, deterministic promotion mode for `dump-logits` (drain `promo_ring_` at fixed points), then re-baseline the KLD gate.

## 8. Tier-2 `n64`/`n128` FP4 tensor-core prefill kernels

- State: about 1,388 lines in `src/ops/gemv_moe_nvfp4_prefill.cu` (the `nvfp4_grouped_*_fp4_tc_n64`/`n128` kernels). They are kept because `nvfp4_experts_batch_grouped_opt` (`src/ops/gemm_blackwell.cu`) is default-on only for `cc >= 120`; on `sm_100` (`cc >= 100`) it runs only by explicit `EXTENSA_PREFILL_MOE_OPT` opt-in and has not been verified there.
- To close: verify `nvfp4_experts_batch_grouped_opt` on an `sm_100` card (parity and KLD), make it the default for `cc >= 100`, then delete the tier-2 kernels.

## 9. Minor hygiene

- `DecodeGraphKey::hc_1launch` (`include/extensa/models/qwen4_moe/decode_graph.hpp`) is inert: `engine_decode.cpp` always passes `false`, yet the field still takes part in key equality. Remove it.
- `tests/test_core_server.cpp` writes fixtures at fixed temp paths (`/tmp/extensa_p14c_*`), so `./build/extensa-test --cpu-only` must not run concurrently across worktrees. Give each run a unique temp directory.
