# Engineering Debt

Known shortcuts that are deferred on purpose. Each entry says what is wrong, why it matters, and what would close it. Sizes and counts were taken at `v0.7.3` + `main@5aef5e8`; re-measure before acting on them.

## 1. No GPU CI runner

- State: `.github/workflows/ci-linux.yml` and `ci-windows.yml` compile the CUDA code and run CPU-only unit, adversarial and loopback HTTP tests on hosted runners. No GPU kernel, parity test, KLD check or benchmark runs in CI.
- Impact: every GPU result in `README.md` comes from one RTX 5060 Laptop. A kernel regression on `sm_120a`, `sm_89`, `sm_86`, `sm_75` or `sm_61` is caught only when someone runs `./build/extensa-test` on that hardware.
- To close: a self-hosted GPU runner (at least one `sm_120a` card) that runs `./build/extensa-test` and a short `tools/eval_kld.py` gate on every merge to `main`.

## 2. Benchmark numbers are not yet reproducible from one harness

- State: published numbers come from ad hoc runs plus `tools/bench_ab.py` A/B/B/A comparisons. The `llama.cpp` figures in the README are reference figures, not runs on the same machine.
- To close: `tools/bench_suite.py` and `tools/eval_kld.py` (landing in `v0.8.0`), with results pasted into the README before `v1.0.0`.

## 3. Monolithic CUDA and engine files

- State: several files are far past a reviewable size: `src/ops/gemv_q6.cu` (~11.9K lines), `src/models/qwen4_moe/ops_qsa.cu` (~10.9K), `src/ops/gemm.cu` (~5.6K), `src/ops/gemv_moe_nvfp4.cu` (~5.3K), `src/ops/cpu_nvfp4.cpp` (~5.2K), and `engine_prefill.cpp` / `engine_decode.cpp` (~4.4–4.7K each).
- Impact: slow incremental builds, hard reviews, and dead-end variants living next to default kernels.
- To close: split by kernel family (decode GEMV, prefill GEMM, screening, attention variants) the way Phase 16 split `gemv.cu` / `ops.cu` / `engine.cpp`, with no behaviour change and a bit-identical test run before and after.

## 4. Environment-variable sprawl

- State: about 185 distinct `EXTENSA_*` names appear in `src/` and `include/`, read through `getenv` in 24 source files. Many are A/B toggles for shipped levers or opt-ins for levers recorded in `DEAD_ENDS.md`.
- Impact: the supported configuration surface is unclear, and stale toggles keep untested code paths alive.
- To close: one typed config table read once at startup; promote the few user-facing knobs to CLI flags; delete toggles for levers that are dead ends or have been default-on for a full release.

## 5. Experimental backends without hardware coverage

- State: Intel NPU vision (`EXTENSA_NPU_VISION`) and the Vulkan integrated-GPU MoE path (`EXTENSA_IGPU`) are opt-in and tested on one machine each.
- To close: either add them to GPU CI or mark them unsupported and stop counting them in the default test total.

## 6. Platform gaps

- `--expert-store mmap` is Linux-only; Windows rejects it.
