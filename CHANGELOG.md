# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.66.1] - 2026-12-01

### Added
  - **Unified interactive terminal progress indicator across all 7 modes and 6 sweep runners**: Synchronous, zero-measurement-impact single-line progress bar (`src/output/console/progress_reporter.{h,cpp}`) with centralized `Messages::progress_*` labels (`src/output/console/messages/progress_messages.cpp`, `src/output/console/messages/messages_api.h`), enabled automatically when `stderr` is an interactive TTY (`TERM != "dumb"`) with no CLI flags. Updates run strictly between timed windows across `-B`/`--cpu-bandwidth`, `-L`/`--cpu-latency`, `-P`/`--patterns`, `-G`/`--gpu-bandwidth`, `-M`/`--llm-memory`, `-C`/`--analyze-core2core`, `-T`/`--analyze-tlb`, and all sweep runners (`Sweep i/N | ...`), clearing cleanly before summaries, errors, and `--output -` stdout JSON. Includes unit tests in `tests/test_progress_reporter.cpp` and `tests/test_messages.cpp` plus documentation updates in `README.md` and `documents/MANUAL.md`.

### Changed
  - **Interactive TTY output cleanup for `-C` / `--analyze-core2core` and `-T` / `--analyze-tlb`**: Core-to-core mode suppresses permanent per-loop `[Loop X/Y] Scenario:` lines on `stdout` while interactive `stderr` progress is active (retaining them in non-TTY logs/pipes), and TLB analysis replaces its local per-point spinner with the shared `ProgressReporter`.

## [0.66.0] - 2026-11-28

### Added
  - **Standalone `-B` / `--cpu-bandwidth` mode (`src/cpu_bandwidth/`, schema 1)**: Added an independent, exact-whitelist audited CPU bandwidth mode (`mode: "cpu_bandwidth"`, `methodology_version: "cpu-bandwidth-v1-arm64-calibrated-seeded-balanced"`, default `--count 3`) measuring main memory, auto-detected L1/L2, or `--cache-size` targets (with `--buffer-size 0` or `--cache-size 0` selective omission) using persistent `PROT_READ` source mappings, O(1) GF(2) seeded source patterns (`cpu-bw-buffer-pattern-v1`), non-cancelling per-pass read checksums (`cpu-bw-read-checksum-v1`), parallel full-buffer post-validation for `write` and `copy` (`pre_copy_sentinel`), raw Mach timing (`cpu_raw`), bounded loop checkpoints (`K=max(1,ceil(count/8))`), `run_accepted` semantics, and schema-1 sweeps over `buffer-size`, `cache-size`, and `threads`.
  - **Standalone `-L` / `--cpu-latency` mode (`src/cpu_latency/`, schema 1)**: Added an independent, exact-whitelist audited CPU pointer-chasing latency mode (`mode: "cpu_latency"`, `methodology_version: "cpu-latency-v1-arm64-calibrated-seeded-balanced"`, default `--count 3`) supporting fixed complete chain cycles (`-i/--iterations`), `-n/--latency-samples` (including `0` to disable), SplitMix64 + descending rejection Fisher–Yates chain generation with canonical `indices[0] == 0` rotation and `chain_permutation_sha256`, Hamiltonian cycle prevalidation, `mprotect(PROT_READ)` chain protection, main and sample-window end-pointer verification, explicit paired `--compare-locality` (`16 KiB random-box` vs `global-random`), raw Mach timing, and schema-1 sweeps over `buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, and `latency-chain-mode`.
  - **Standalone `-P` / `--patterns` mode (`src/pattern_benchmark/`, schema 1)**: Replaced legacy `-P` with an independent 8-module exact-11-option-whitelist audited access-patterns mode (`mode: "patterns"`, `methodology_version: "patterns-v1-arm64-phase-calibrated-seeded-balanced"`, default `--count 3`), covering all 7 canonical patterns (`sequential_forward`, `sequential_reverse`, `strided_64`, `strided_4096`, `strided_16384`, `strided_2mb`, `random`) with explicit `strided_2mb` skip (`buffer-too-small-for-stride-transition`) on 1–2 MiB buffers, `SplitMix64` seed hierarchy, slot-tagged GF(2) `patterns-buffer-pattern-v1` + `mprotect(PROT_READ)`, O(1) sequential and 2D partial-cycle strided `patterns-read-checksum-v1`, per-worker `splitmix64-coprime-fisher-yates-v1` + `random_indices_sha256`, unique odd `write_pattern` + `pre_op_sentinel` parallel cold post-validation (`validation.checks[]` with 6 checks covering 100% touched and 100% untouched-sentinel bytes), excluded calibration (`0.150 s`, `[0.100 s, 0.250 s]`, max 2 corrections) + atomic `frozen_plan_refs` / `frozen_measurement_warmup`, 2-axis cyclic Latin-square rotation, Mach `cpu_raw`, `K=max(1,ceil(count/8))` bounded loop checkpoints, strict `memory_budget` rejection (no silent capping), and schema-1 sweeps over `buffer-size` and `threads`.
  - **Standalone `-T` / `--analyze-tlb` mode (`src/tlb_analysis/`, schema 5)**: Migrated TLB analysis into a self-contained, independently verifiable audited mode (`TlbAnalysisConfig`, exact 9-option CLI whitelist `-T/--analyze-tlb`, `-D/--tlb-density`, `-s/--latency-stride-bytes`, `-m/--latency-chain-mode`, `--seed`, `-o/--output`, `-S/--sweep`, `-X/--sweep-max-runs` default `16` and ceiling `2^53 - 1`, `-h/--help`, `TlbTestHooks`, `run_tlb_analysis_mode`, `run_tlb_analysis_collect`, and standalone `--sweep` over `tlb-density`, `latency-stride-bytes`, `latency-chain-mode`). Added `tlb_executor.{h,cpp}` with single-thread `prefault_tlb_pages()`, `mprotect(PROT_READ)` chain protection during chases (`PROT_READ | PROT_WRITE` restoration between builds and `chain_protected_read_only`), direct `memory_latency_chase_asm` calls capturing `MachTimingSnapshot` (`pilot_cpu_raw` and `cpu_raw`), terminal end-pointer verification (`pilot_end_pointer_verified`, `end_pointer_verified`), and canonical little-endian `uint64_t` `chain_permutation_sha256`. Replaced all `std::mt19937_64` / `std::uniform_int_distribution` / `std::shuffle` usages across `tlb_chain`, `tlb_measurement_scheduler`, `tlb_boundary_detector`, and `tlb_runtime_policy` with `src/core/audit/deterministic_rng.h` (`SplitMix64` + descending rejection Fisher–Yates). Added bounded pass-boundary (`base`, non-empty `refinement` and `validation`) plus terminal atomic `checkpoint_lifecycle` and unified 30-key top-level JSON schema 5 (`mode: "analyze_tlb"`, `methodology_version: "tlb-analysis-v5-arm64-paired-seeded-audited"`, `run_accepted`, `conclusions_valid`).
  - **Standalone `-C` / `--analyze-core2core` module (`src/core_to_core/`, schema 3)**: Relocated all 8 `core_to_core_*` files from `src/benchmark/` into standalone `src/core_to_core/` (removing `src/benchmark/` completely) and upgraded `-C` to unified 22-key top-level JSON schema 3 (`mode: "analyze_core2core"`, `methodology_version: "core2core-v4-arm64-calibrated-balanced-128b-audited"`, `component_identities` with `core2core-components-v1`, `core2core-arm64-ldar-stlr-128b-v1`, `cyclic-latin-square-across-count-loops`, and `bounded-loop-snapshots-v1`). Preserved the exact 7-option CLI whitelist, 128-byte shared-state isolation layout, and ARM64 acquire/release kernels (`src/asm/core_to_core_latency.s`); enabled `--latency-samples 0` (`0..INT_MAX`, direct and `--sweep latency-samples=0,...`) to disable sample windows; added `build_manifest` (runtime executable SHA-256), start/end `environment` snapshots, Mach `timing.mach_timebase`, `calibration_cpu_raw`, per-loop `headline_cpu_raw` and compact `sample_window_delta_ticks[]`, bounded loop checkpoints (`K=max(1,ceil(count/8))` + terminal snapshot on files, lazy `--output -`, zero intra-sweep snapshots, terminal non-retried `checkpoint-write-failed` -> `run_accepted: false`), `CoreToCoreRunnerTestHooks`, and `run_accepted` semantics.
  - **Shared audit primitives (`src/core/audit/`) and pattern-write ARM64 kernels**: Extracted `host_environment`, `build_manifest` (via `build-support/generate_provenance.py`), `checkpoint_policy`, and `deterministic_rng` (`splitmix64-fisher-yates-rejection-v1`) into `src/core/audit/` alongside `MachTimingSnapshot` propagation and `AllocatedBufferEvidence`. Added `src/asm/memory_write_pattern.s` (`stnp`) and `src/asm/memory_write_cache_pattern.s` (`stp`) for `-B`, plus `src/asm/memory_write_reverse_pattern.s` (`memory_write_reverse_pattern_loop_asm`), `src/asm/memory_write_strided_pattern.s` (`memory_write_strided_phased_pattern_loop_asm`), and `src/asm/memory_write_random_pattern.s` (`memory_write_random_pattern_loop_asm`) for `-P`.
  - **Independent CPU, TLB, Core-to-Core, and GPU verifiers, fixtures, and acceptance tests**: Added `script-examples/cpu_verify_common.py`, `script-examples/verify_cpu_bandwidth_result.py`, `script-examples/verify_cpu_latency_result.py`, `script-examples/verify_patterns_result.py`, `script-examples/verify_tlb_result.py`, `script-examples/verify_core_to_core_result.py`, and `script-examples/verify_gpu_bandwidth_result.py` (direct schema-2 GPU verification with `--binary`, `--require-gpu-timing`, O(1) mod-$2^{32}$ `timed_accumulator`/`final_checksum` reconstruction, 35-field `plan_identity`, Metal timestamps, and bounded `checkpoint_lifecycle`, plus direct/schema-1 sweep verification for CPU/TLB/core-to-core with `--require-raw-timing` and bounded `--max-work`); unit/mutation suites (`tests/test_cpu_bandwidth_verifier.py`, `tests/test_cpu_latency_verifier.py`, `tests/test_patterns_verifier.py`, `tests/test_tlb_verifier.py`, `tests/test_core_to_core_verifier.py`, `tests/test_gpu_bandwidth_verifier.py`); golden fixtures (`patterns-schema-v1-complete-current.json`, `patterns-schema-v1-skipped-2mb-current.json`, `tlb-schema-v5-complete-current.json`, `core2core-schema-v3-complete-current.json`, `gpu-bandwidth-schema-v2-complete-current.json`); Tier 1–4 acceptance tests (`tests/test_cpu_e2e_acceptance.py`, `tests/test_patterns_e2e_acceptance.py`, `tests/test_tlb_e2e_acceptance.py`, `tests/test_core_to_core_e2e_acceptance.py`, `tests/test_gpu_e2e_acceptance.py`); unit suites (`tests/test_tlb_config.cpp`, `tests/test_tlb_executor.cpp`, `tests/test_mode_selector.cpp`); and `make test-patterns-verifier`, `make test-cpu-verifiers`, `make test-tlb-verifier`, `make test-core2core-verifier`, and `make test-gpu-verifier` in `make test-all`. Guarded `"seed"` in `check_resolved_sources()` and enforced exact statistics key-set equality in `script-examples/cpu_verify_common.py`.
  - **Whitepapers and synchronized 7/7 reference documentation**: Added `documents/CPU_BANDWIDTH_WHITEPAPER.md` and `documents/PATTERNS_WHITEPAPER.md`, rewrote `documents/LATENCY_WHITEPAPER.md` and `documents/TLB_ANALYSIS_WHITEPAPER.md` to match the audited methodology and schema-5 standards, updated `documents/CORE_TO_CORE_WHITEPAPER.md` for schema 3 and `core2core-v4-arm64-calibrated-balanced-128b-audited`, updated `documents/GPU_BANDWIDTH_WHITEPAPER.md` for schema 2 and `gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited` (preserving the historical `0.61.0` M4 schema-1 campaign numbers), and synchronized all `7/7` mode documentation across `README.md`, `documents/API.md` (uniform `status == "complete" && results_complete == true && run_accepted == true` predicate), `documents/PARAMETER_MATRIX.md`, `documents/MANUAL.md`, `documents/CAPABILITIES.md`, `documents/TECHNICAL_SPECIFICATION.md`, `documents/PROJECT_STRUCTURE.md`, `tests/fixtures/README.md`, and `.github/ISSUE_TEMPLATE/bug_report.md`.

### Changed
  - **Standalone `-G` / `--gpu-bandwidth` upgraded to audited JSON schema 2 (`src/gpu_bandwidth/`)**: Advanced `GPU_JSON_SCHEMA_VERSION` to `2` and `GPU_METHODOLOGY_VERSION` to `"gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"` (`src/core/config/constants.h`), emitting a unified 29-key top-level payload (`component_identities` with `gpu-bandwidth-components-v1`, `gpu-linear-word-mod32-tg-reduce-v2`, MSL `2.3`, `gpu-dual-mod32-v2`, `gpu-dual-mod32-v1`, and `bounded-loop-snapshots-v1`; `software: {version, timestamp}`; `build_manifest` via `capture_binary_sha256()` and `GpuRunnerTestHooks::build_manifest`; bounded `K=max(1,ceil(loop_count/8))` loop `"progress"` snapshots + single post-release `"terminal"` snapshot via `src/core/audit/checkpoint_policy.h` with non-retried `checkpoint-write-failed`, lazy `--output -`, and `has_remaining_work`-gated stop checks; and `run_accepted` uniting all 7 direct modes under `status == "complete" && results_complete == true && run_accepted == true`) while preserving the exact 7-option CLI whitelist, MSL 2.3 kernels, and private/tracked unified-memory model. Updated `src/output/console/messages/gpu_bandwidth_messages.cpp` and tests (`tests/test_gpu_bandwidth.cpp`, `tests/test_gpu_work_plan.cpp`, `tests/test_json_schema.cpp`, `tests/test_executable_cli.cpp`, `tests/test_messages.cpp`).
  - **Pure 7-mode router (`main.cpp`), shared CLI/sweep plumbing, and `memory_utils` cleanup**: Converted `main.cpp` into a pure 7-mode router dispatching `-B`, `-L`, `-P`, `-T` (`run_tlb_analysis_mode`), `-C` (`run_core_to_core_latency_mode`), `-G`, and `-M` directly, with `src/core/config/mode_selector.{h,cpp}` (`handle_no_primary_mode_invocation`) owning bare/help/modifier-only/removed-legacy-flag invocations and `src/core/config/cli_parser.{h,cpp}` owning `StrictIntegerParseStatus` and strict signed/unsigned decimal parse/reason helpers. Relocated `src/benchmark/sweep_runner.{h,cpp}` to `src/core/sweep/sweep_runner.{h,cpp}`, updating `classify_pattern_completion()` for schema-1 nested validation, `classify_tlb_completion()` for schema-5 `run_accepted == true`, and `classify_core_to_core_completion()` for schema-3 `run_accepted == true`; serialized `CoreToCoreMeasurementStatus::NotRun` as `"not_run"`; updated `usage_options()` in `src/output/console/messages/program_messages.cpp` for schema 3 and `--latency-samples 0`; updated tests across `tests/test_core_to_core_{cli,runner,messages}.cpp`, `tests/test_messages.cpp`, `tests/test_json_schema.cpp`, `tests/test_sweep_runner.cpp`, `tests/test_executable_cli.cpp`, and `tests/test_cpu_e2e_acceptance.py`; and expanded `tests/test_pattern_write_kernels.cpp`. Retained only `LatencyChainMode` helpers in `src/core/memory/memory_utils.{h,cpp}`.
  - **Migrated `script-examples/` to current schemas**: Updated `latency_test_script.sh`, `latency_test_script_stride_tlb.sh`, `plot_benchmark-memory-latency-hierarchy.py`, `plot_M4vsM5_benchmark_comparison.py`, and `tests/test_script_examples.py` to consume `-B`/`-L` flags, `cpu_bandwidth` / `cpu_latency` schema-1 JSON, and `run_accepted`; extended `plot_analyzetlb.py` for schema 5 (`run_accepted` and `conclusions_valid`) while preserving historical schemas 1–4 and explicitly rejecting `mode == "gpu_bandwidth"` across all schema versions (schema 1 and schema 2); and added `-D`/`--tlb-density` support in `cpu_verify_common.py`.

### Removed
  - **GPU schema 1 contract (`schema_version: 1`)**: Removed top-level GPU schema 1 (`gpu-bandwidth-v1-private-runtime-single-cmdbuf-calibrated-balanced`, `software_version`/top-level `version`/`timestamp`, `conclusions_valid`, and unbounded per-measurement GPU file checkpoints) in favor of GPU schema 2 (`run_accepted`, `build_manifest`, `component_identities`, and bounded `checkpoint_lifecycle`).
  - **Legacy `--benchmark` mode and standard schema 3**: Removed `--benchmark`, `-W`/`--only-bandwidth`, legacy `--only-latency`, legacy `src/benchmark/benchmark_*`, `standard.cpp`, `statistics.*`, `results_messages.cpp`, legacy benchmark/statistics tests, and `tests/fixtures/standard-schema-v3-*.json` without legacy aliases or schema-3 compatibility shims.
  - **Legacy `--patterns` schema-3, `BenchmarkConfig` / `src/warmup/` / TLB schema-4, and `src/benchmark/` / core-to-core schema-2 teardown**: Removed the legacy 10-file `src/pattern_benchmark/*` (`pattern_benchmark.h`, `pattern_coordinator.cpp`, `pattern_statistics_manager.cpp`, `pattern_work_plan.h/.cpp`, `execution_patterns.cpp`, `execution_strided.cpp`, `execution_utils.cpp`, `helpers.cpp`, `output.cpp`, `validation.cpp`), `src/output/json/json_output/{patterns,builder,json_output}.cpp`, `src/warmup/` (`pattern_warmup.cpp`, `latency_warmup.cpp`, `warmup.h`), `src/core/config/config.h` (`BenchmarkConfig`), `src/core/config/argument_parser.cpp`, `src/core/config/config_validator.cpp`, `src/benchmark/latency_tests.cpp`, `src/benchmark/benchmark_tests.h`, `src/benchmark/tlb_*` (relocated/refactored into `src/tlb_analysis/`), `src/benchmark/` completely (after relocating `core_to_core_*` into `src/core_to_core/`), core-to-core JSON schema 2 (`configuration.schema_version: 2`, `core_to_core_latency` wrapper, `core2core-v3-calibrated-balanced-auditable-128b-isolation`), `run_sweep_mode()`, `setup_latency_chain()` and `MemoryUtilsTestHooks` in `src/core/memory/memory_utils.{h,cpp}`, `src/core/memory/buffer_{allocator,initializer}.{h,cpp}`, `src/output/console/messages/pattern_messages.cpp`, `PatternBuffers` / `run_patterns` / `warning_threads_capped` / `run_pattern_sweep_point()`, `std::mt19937_64` usage in TLB, TLB schema 4 (`tlb_analysis` wrapper), and legacy tests (`test_config.cpp` migrated into `test_tlb_config.cpp`/`test_mode_selector.cpp`/`test_cli_parser.cpp`, plus `test_pattern_benchmark.cpp`, `test_pattern_validation.cpp`, `test_pattern_work_plan.cpp`, `test_buffer_manager.cpp`, `test_config_helpers.h`).

## [0.65.0] - 2026-11-26

### Added
  - **Shared descriptor-driven CLI parser and `--option=value` support**: Added a unified table-driven option parser (`src/core/config/cli_parser.h`, `src/core/config/cli_parser.cpp`) and unit test suite (`tests/test_cli_parser.cpp`) shared by all six primary modes (`--benchmark`, `--patterns`, `--analyze-tlb`, `--analyze-core2core`, `--gpu-bandwidth`, and `--llm-memory`). Long value-taking options now accept both space-separated (`--option <value>`) and inline (`--option=<value>`, including `--output=-`, `--output=`, and `--sweep=key=a,b`) forms, while inline values on boolean/mode flags (`--benchmark=1`, `--help=1`), legacy single-dash long names (`-buffersize`), and single-dash inline forms (`-b=512`) are rejected.
  - **Cartesian `--sweep` support for `--llm-memory`**: Added repeatable `-S`/`--sweep <key=a,b>` and `-X`/`--sweep-max-runs <count>` support to standalone CPU and Metal LLM profiles. Supported sweep keys are `context-tokens` (decode), `prompt-tokens` and `attention-query-tile-tokens` (prefill), and `kv-block-tokens` (paged KV). Combining a direct flag and `--sweep` for the same parameter is rejected as a conflict, non-empty `--output <target>` (file or exact `-` stdout) is required, and every generated Cartesian run configuration is preflight-validated before execution. Runs execute sequentially through the shared schema-1 sweep envelope (`base_mode: "llm_memory"`) with nested schema-2 payloads under `runs[].result`, per-run resource cleanup, and live JSON peak-memory admission.
  - **Independent LLM sweep envelope verification**: Extended `script-examples/verify_llm_result.py` and `make test-llm-verifier` to verify schema-1 LLM sweep envelopes alongside direct schema-2 artifacts, validating the Cartesian plan, run ordering, envelope completion/acceptance counts, parameter consistency against each nested `configuration`, profile homogeneity, and full independent schema-2 verification of every non-null `runs[].result`.

### Changed
  - **Uniform `--help`, duplicate-option, and no-mode behavior across all modes**: All six primary modes, including `--analyze-tlb --help`, now accept `-h`/`--help`; every mode completes syntactic, whitelist, duplicate, missing-value, and value-parse validation before printing human-facing help to stdout and exiting `0` ahead of required-option checks, semantic validation, OS queries, timer creation, seed generation, or output-session setup (`--output - --help` remains human-facing stdout across all modes). Bare `memory_benchmark` with no arguments still prints help and exits `0`, whereas passing modifier options without a primary mode flag now fails with `EXIT_FAILURE`, empty stdout, and a centralized stderr error instead of silently falling back to help. Single-occurrence options (including primary mode selectors `-B`/`-P`/`-T`/`-C`/`-G`/`-M` and boolean flags `-W`/`-L`/`-u`/`-h`) are uniformly rejected when duplicated across all six modes, and only `-S`/`--sweep` is repeatable (once per distinct key, using the shared `sweep parameter specified more than once: <key>` diagnostic).
  - **Stricter incompatible-option and direct-vs-sweep validation**: `--patterns` now rejects unused cache and latency modifiers (`--cache-size`, `--latency-samples`, `--latency-stride-bytes`, `--latency-chain-mode`, `--latency-tlb-locality-kb`) instead of silently ignoring them; `--benchmark --only-bandwidth` now also rejects `--latency-stride-bytes`, `--latency-chain-mode`, and `--latency-tlb-locality-kb` (in addition to `--cache-size` and `--latency-samples`); and `--benchmark --only-latency` rejects `--threads`. Combining a direct option with `--sweep` for the same parameter is now rejected uniformly across all sweep-capable modes (`--benchmark`, `--patterns`, `--analyze-tlb`, `--analyze-core2core`, and `--llm-memory`) via `Cannot specify both --<opt> and --sweep <key>`.
  - **Concise single-line parser diagnostics**: All six mode parsers now emit single-line `Error: ...` diagnostics on `stderr` using centralized `Messages::` reason helpers without dumping the full usage text on every parse error, and whitelist mode rejections (`--analyze-tlb`, `--analyze-core2core`, `--gpu-bandwidth`, `--llm-memory`) explicitly name the offending option (`Unsupported option '<token>': ...`).
  - **CLI help and reference documentation updated**: Updated general and LLM help, `README.md`, `documents/API.md`, `documents/MANUAL.md`, `documents/LLM_MEMORY_PROFILE_WHITEPAPER.md`, `documents/TLB_ANALYSIS_WHITEPAPER.md`, `documents/CORE_TO_CORE_WHITEPAPER.md`, `documents/GPU_BANDWIDTH_WHITEPAPER.md`, `documents/CAPABILITIES.md`, `documents/PARAMETER_MATRIX.md`, `documents/PROJECT_STRUCTURE.md`, and `documents/TECHNICAL_SPECIFICATION.md` to document LLM sweep options, schema-1 envelope classification, verifier support, and the unified CLI parser contract (`--option=value`, uniform `--help`, no-mode rejection, stricter incompatibilities, and direct-vs-sweep conflict rules).
  - **Test suite consolidated without losing contract coverage**: Pruned redundant internal-detail and cross-layer duplicate tests and merged repetitive suites into table-driven coverage (`694` to `428` GTest cases, keeping real ARM64 assembly, Metal GPU, oracle, and CLI mode/transport contracts intact with unchanged Apple M4 `llvm-cov` function coverage).

### Fixed
  - **Mode pre-scan and internal CLI parser edge cases**: `mode_selector.cpp` now skips the following value token for every known space-separated value-taking option across all six modes and routes `--mode=value` to the named mode, eliminating false primary-mode conflicts on flag-shaped option values (such as `--benchmark --buffer-size -G` or `--benchmark --sweep -T`). Removed the redundant `--cache-size` pre-scan pass in `argument_parser.cpp`, deferred OS sysctl queries and thread capping (`warning_threads_capped`, now enforced in `validate_config`) until after syntactic parsing and `--help`, fixed LP64 signed/unsigned `--buffer-size` range handling across `[0, ULONG_MAX]` without `long long` truncation, honored `ConfigTestHooks` in standalone TLB parsing, reset config structs on parser entry, guarded `argc == 0` / null `argv` entries, and ensured command boundaries contain parser exceptions.
  - **Independent verifier handles clamped worker counts and small contexts**: Separated requested vs. effective worker counts in `verify_llm_result.py` when thread count exceeds available units and aligned small-context per-worker checksum reconstruction with the producer's active-worker partitioning.
  - **Metal paged prefill supports non-unit block remainders**: Fixed paged-prefill finalization and schema-2 `decode_append_offset_in_last_block` null handling when `prompt_tokens % kv_block_tokens != 1`.

## [0.64.0] - 2026-09-06

### Added
  - **Independent LLM artifact verifier**: Added `script-examples/verify_llm_result.py` for all eight current CPU/Metal decode/prefill and contiguous/paged profiles. Independent Python arithmetic checks geometry, work, checksums, timing, rates, accepted sample populations, and statistics. Optional `--binary` checks the executable file's SHA-256, and `--require-raw-timing` requires original CPU timing evidence. Verdicts distinguish consistent accepted results, inconsistent or unaccepted results, and unsupported evidence or resource limits. Added `make test-llm-verifier` to the aggregate `make test-all` gate.
  - **LLM build provenance and original CPU timing**: Results now retain a build manifest with available Git revision and dirty state, compiler, build flags, architecture, SDK, deployment target, and executable SHA-256. CPU measurements and excluded attempts retain original Mach start/stop/delta ticks and timebase for elapsed-time reconstruction. Python 3 is now required for build provenance generation; missing evidence remains explicitly unavailable or partial.
  - **CPU and Metal checksum fault coverage**: Added independent arithmetic goldens, corruption and work-mutation tests, real-GPU reduction-boundary tests, and wider prefill boundary coverage. Documented profile-specific checksum collisions and final-state sampling limits, with acceptance validation across all eight profiles, file/stdout output, graceful interruption, and persistent multi-GiB Metal resources.

### Changed
  - **LLM output advances to JSON schema 2 and v2 methodologies**: All eight profiles now use `llm-memory-v2-<backend>-<phase>-<layout>`. Canonical scenario plans and expected checksums are stored once, measurements and calibration attempts reference those plans, and aggregates identify their accepted measurements. Geometry, model context, layout, resources, and component identities have explicit owners, with strict reference and null/status semantics. The API documents the schema-1-to-schema-2 field map; no compatibility aliases or fallback reader are provided.
  - **LLM validation retains separate observations**: Named checks now preserve applicability, completion, validity, and reasons for structure, final KV writes or unchanged append state, and applicable padding checks. A checksum match cannot hide a failed final-state check, and unevaluated checks remain unresolved instead of appearing successful.
  - **LLM file checkpoints are bounded by loop count**: Files now receive progress snapshots every `K=max(1,ceil(count/8))` completed loops, normally at most eight progress snapshots plus one terminal snapshot. Abrupt termination can lose up to `3K` completed attempts since the last successful snapshot. Exact `--output -` prepares only the terminal document, and disabled output skips JSON construction. Writer counters report actual prior persistence attempts; checkpoint failures remain terminal and are not retried.
  - **LLM result collection avoids repeated retained data and statistics work**: Calibration keeps compact actual checksum evidence, canonical plans own expected values, and exact statistics are prepared at snapshot boundaries from accepted measurement IDs. Memory admission accounts for retained evidence, canonical-plan storage, statistics scratch, and simultaneous JSON construction and serialization peaks.
  - **CPU task preparation validates inputs once per call**: Removed duplicate plan/resource validation within expected-checksum calculation while retaining fresh validation of borrowed plans and materialized resources before each executor call starts workers or timing.
  - **LLM acceptance and comparison quality are separate**: `results_complete` describes the measured population, while `run_accepted` also requires valid execution evidence and no known command or checkpoint failure. Position balance, sample count, CV, duration, and environment remain separate comparison criteria. Documentation clarifies that cyclic order balances scenario positions without guaranteeing predecessor-pair balance, and that comparisons must account for conditioning and output cadence.
  - **CLI help and reference documentation updated**: Refreshed general and LLM help, the machine API, manual, whitepaper, and supporting references for schema 2, verification, checkpoint behavior, and comparison requirements. Clarified the synthetic meaning of query heads, prefill tiles, and theoretical attention quantities.
  - **Test coverage cleaned up**: Removed redundant contract tests and replaced brittle source-text assertions with focused semantic coverage. Hardware-dependent LLM cases are classified as integration tests, and the Makefile now builds Objective-C++ test sources with test flags and ARC.

### Fixed
  - **CPU contiguous decode validates final KV append bytes**: After timing stops and workers join, KV-bearing scenarios now verify every final K/V append byte against the expected pattern. Corruption produces an invalid measurement with retained diagnostics and cannot enter accepted aggregates, even when the timed checksum matches.
  - **Theoretical prefill overflow no longer rejects valid memory work**: Overflowing model-context attention-pair or FMA quantities become nullable values with an explicit arithmetic-overflow reason. Exact byte, work, allocation, and execution guardrails remain enforced.

## [0.63.0] - 2026-08-23

### Added
  - **Standalone synthetic LLM memory profile**: Added `-M` / `--llm-memory` for measuring exact logical effective-model payload and synthetic work-unit latency across `weights_only`, `kv_only`, and layer-interleaved `mixed` scenarios. The mode reports synthetic decode-step or prefill-operation rates and does not run Transformer computation or claim inference `tokens/s` or TTFT.
  - **Eight versioned CPU and Metal workload profiles**: CPU and capability-gated Metal backends support fixed-context decode and full-prompt tiled-prefix prefill with contiguous or deterministic paged KV, using exact `llm-memory-v1-<backend>-<phase>-<layout>` methodology identities. Exact work planning, explicit or calibrated work, balanced scenario order, timed paged block-table lookups, seeded layouts, and post-task validation keep payload accounting auditable while excluding lookup metadata and padding from the headline numerator.
  - **Native and capability-gated LLM execution**: CPU hot paths use AAPCS64 ARM64 assembly with synchronized worker timing, while runtime-compiled MSL 2.3 kernels use Metal GPU timestamps, exact-tail segmented private/tracked resources, and capability-based admission on unified-memory Apple7-or-later devices with Tier 2 argument buffers and `maxBufferLength` of at least 256 MiB. Unsupported capabilities and Metal failures remain explicit and never fall back to CPU.
  - **Auditable LLM JSON schema 1**: Status-bearing results record exact geometry, logical and physical resource plans, seeds, calibration and frozen work, per-scenario completion, checksums, backend timing and provenance, capability evidence, validation, and repeatability. File output checkpoints atomically after each terminal scenario and on command termination, while exact `--output -` emits one final document.
  - **LLM documentation and verification**: Added the dedicated LLM Memory Profile Whitepaper and synchronized the README, manual, machine API, capability and parameter references, technical specification, and CLI help. Deterministic contract coverage, ARM64 ABI/kernel integration, fake-backend tests, and capability-gated real-Metal runs verify all eight profiles, exact-tail and multi-GiB resources, interruption, stdout/file output, and cleanup semantics.

### Changed
  - **Deployment baseline advances to macOS 26.0**: Production, test, assembly, and linked artifacts now share a macOS 26.0 deployment target, and source builds require an Xcode toolchain and SDK that recognize it. `GTEST_DIR` can select a compatible alternate GoogleTest installation.

### Fixed
  - **Latency hierarchy plotting script filename corrected**: Renamed `script-examples/plot_bechmark-memory-latency-hierarcy.py` to `script-examples/plot_benchmark-memory-latency-hierarchy.py` and updated the affected documentation and entry-path tests.

## [0.62.0] - 2026-08-21

### Added
  - **Machine-readable stdout for all result-producing modes**: Exact `--output -` now emits one terminal JSON document for standard, pattern, TLB, core-to-core, GPU, and CPU sweep commands while routing human output to stderr. Initialized partial, interrupted, unsupported, and failed evidence is retained when available; failures before result initialization leave stdout empty. File targets keep their atomic checkpoint behavior, and `--output ./-` remains an ordinary file target.
  - **Process-level machine API**: Added `documents/API.md` as the source of truth for output targets, stdout/stderr rules, schema identities, completion predicates, sweep envelopes, and consumer acceptance.

### Changed
  - **Project documentation is grouped under `documents/`**: Moved tracked reference, policy, contributor, and methodology documents out of the repository root while keeping `README.md`, `LICENSE`, and `CHANGELOG.md` at the top level, and updated affected references.
  - **Standard results advance to schema 3**: Current payloads require `configuration.mode: "benchmark"`, string `configuration.output_file`, and top-level `conclusions_valid` matching `results_complete`. Direct outputs preserve the raw target, nested sweep results use an empty target, and the benchmark methodology and measured work are unchanged.
  - **Output-target parsing preserves raw values**: General parser pre-scans treat one `-o`/`--output` value as opaque, including flag-shaped filenames. Exact `-`, empty direct and sweep targets, `./-`, and ordinary file targets retain their documented transport semantics.
  - **Sweep and checkpoint evidence is retained consistently**: General and core-to-core sweeps use schema-1 envelopes, preserve initialized nested results and stable failure reasons, and keep checkpoint failures authoritative without retrying a terminal file write. TLB and GPU result construction is separated from persistence so command boundaries can choose file or stdout transport without changing benchmark execution.

## [0.61.2] - 2026-08-13

### Changed
  - **Internal benchmark paths now use their shared implementations directly**: Removed unused core-to-core statistics, calibration, JSON-save, and sweep adapters; the redundant general sweep-counting adapter; and the standalone Cartesian-count API. Sweep status formatting plus TLB and GPU planning helpers are now private to their implementations. This reduces the callable surface without changing benchmark work, CLI behavior, console output, or JSON schemas.
  - **Tests follow the remaining production contracts**: Core-to-core schema coverage now tests the JSON builder and shared atomic writer directly, and Cartesian sweep tests exercise the generic production counter. Wrapper-only duplicate cases were removed while the shared writer's success and failure behavior remains covered independently.

### Fixed
  - **Latency sweep helpers report incomplete work reliably**: Both bundled sweep workflows prefer the repository binary, support an explicit `BENCHMARK_CMD`, and fall back to `PATH`. They now return failure when a planned benchmark, expected JSON document, completeness flag, required statistics object, or CSV row is missing or invalid; the jq and Python extraction paths enforce the same current-schema rules.
  - **Text hierarchy plots accept signed latency statistics**: The text parser now accepts negative values such as a noise-sensitive global-minus-locality delta instead of rejecting an otherwise valid statistics file.
  - **Current documentation matches the executable and test registry**: Corrected the long `--buffer-size` example, documented `--seed`, refreshed the suite/helper inventory and coverage descriptions, clarified best-effort QoS and descriptive-statistics fields, fixed the runnable-script and contributor links, and aligned active version and GPL-3.0-or-later references while retaining historical release and validation identifiers.

## [0.61.1] - 2026-07-11

### Changed
  - **Core-to-core interpretation is explicitly protocol-level**: Documentation now defines the result as the effective elapsed time of the complete acquire/release token exchange, including instruction, coherence, and scheduler effects, rather than an isolated physical cache-line migration or coherence-fabric latency.
  - **Core-to-core methodology identity advances to v3**: Schema 2 remains structurally compatible, while `core2core-v3-calibrated-balanced-auditable-128b-isolation` distinguishes the corrected 128-byte shared-state layout from older v2 measurements.
  - **Current documentation targets 0.61.1**: Updated current-version specifications, whitepapers, examples, and repository navigation while retaining 0.61.0 references that identify the historical GPU validation cohort.

### Fixed
  - **Core-to-core shared state uses a conservative isolation boundary**: The timed token and startup/control flags now occupy distinct 128-byte-aligned storage blocks instead of relying on the project's separate 64-byte logical cache-line granularity. This covers the 128-byte cache-line size reported by current Apple Silicon targets without changing the 64-byte accounting used by other benchmark methodologies.
  - **Core-to-core pooled sample ranges remain exact on invalid paths**: Loop records count only sample windows actually contributed to the pooled sample array, so an invalid measurement cannot advertise a range beyond the serialized population.
  - **Core-to-core audit terminology matches the implementation**: Clarified that affinity interpretability covers successful affinity API returns in measured loops only, separated compiler behavior from ARM acquire/release ordering, and documented calibration, sample-window, schema, and abbreviated-example limits precisely.

## [0.61.0] - 2026-07-11

### Added
  - **Standalone Metal GPU memory-bandwidth benchmark**: Added `-G` / `--gpu-bandwidth` for effective compute-payload read and write bandwidth plus copy bandwidth (aggregate read + write payload) on Apple Silicon. The standalone mode uses two private/tracked buffers, a 512 MB per-buffer default, a 64 MB methodology minimum, three balanced loops by default, exact work with `--iterations`, duration-calibrated automatic work otherwise, and median/repeatability reporting for repeated loops.
  - **Versioned and validated GPU methodology**: Runtime-compiled MSL 2.3 initialization, read, write, copy, and validation kernels use suite-resident resources, deterministic capped grid-stride work, exact payload accounting, and one measured command buffer with one serial compute encoder per attempt. Deterministic seeds, balanced operation order, timed accumulators, final validation, and explicit interruption/status handling make completed measurements auditable without claiming verified DRAM residency.
  - **Auditable GPU JSON schema 1**: Atomic checkpoints record nullable measurement states, completion counters, exact decimal-string payloads and seeds, frozen work plans, excluded calibration attempts, operation order, validation evidence, Metal resource and compilation properties, device/OS/environment provenance, QoS outcome, and repeatability quality.
  - **GPU documentation and verification**: Added a dedicated GPU bandwidth whitepaper and synchronized the README, manual, capability and parameter references, project structure, technical specification, CLI help, and plot-script schema handling. Fake-backend tests and real-Metal integration coverage verify orchestration, resource modes, exact work, tails, accumulators, checksums, and private-buffer readback; Apple M4 acceptance runs for the GPU methodology met the documented 5% repeatability gates. DRAM residency and timed-reduction overhead remain explicitly unverified because suitable public counters were unavailable.

### Changed
  - **One runtime banner per command**: Every successfully started direct mode and parameter sweep emits the same version, copyright, and GPL banner exactly once. Repeated `--count` loops and nested sweep runs do not repeat it; help and usage output retain their separate preamble, while argument parsing and validation failures emit no runtime banner.
  - **Primary mode selection is order-independent**: Conflicting standard, pattern, TLB, core-to-core, and GPU selectors are rejected before dispatch regardless of argument order, while duplicate handling remains with each mode's parser.
  - **Build and coverage support Objective-C++**: Production, test, and coverage builds discover `.mm` sources, link Metal and Foundation once, track their dependencies and cleanup, and use the shared macOS 11.0 deployment target.
  - **Dead implementation paths removed without contract changes**: Removed unused benchmark wrappers, message and JSON-key aliases, write-only diagnostics and TLB context data, dummy orchestration parameters, redundant control branches, seven overwritten ARM64 register writes, and three unread Metal parameter fields while preserving benchmark work, timing boundaries, console output, and JSON schemas.

### Fixed
  - **Atomic JSON writing contains filesystem exceptions**: The shared writer now converts filesystem and library exceptions, including parent-path checks, to `EXIT_FAILURE` instead of allowing them to escape into `main()`.

## [0.60.0] - 2026-07-11

### Changed
  - **Shared DRY primitives replace parallel implementations**: Centralized overflow-safe arithmetic, calibration scaling, sweep parsing/counting, deterministic seed mixing, descriptive statistics, console summaries, UTC timestamps, native page-size queries, and standard phase selection while preserving mode-specific contracts.
  - **Signal masks and progress rendering have shared lifecycle owners**: Benchmark entry points now use one scope-bound signal-mask guard that restores the calling thread's exact prior mask, while standard, pattern, and TLB progress use the same TTY-aware stderr spinner.
  - **Pattern buffers have one explicit owner**: Replaced the legacy all-mode allocation/initialization API with an atomic two-mapping `PatternBuffers` lifecycle owned by the pattern command coordinator; standard execution continues to allocate only its active phase.
  - **Pattern completion is explicit in schema 3**: Pattern commands now retain status/reason plus exact planned/completed loop and 21-per-loop measurement counters. JSON exposes `results_complete`, direct and sweep execution preserve partial or failed evidence, and sweep classification consumes this top-level contract instead of reconstructing completion from nested operations.
  - **Pattern measurements have one source of truth**: Removed the 21 duplicate scalar bandwidth fields and aggregate-vector reconstruction fallback from per-loop results; collection, headlines, console output, and JSON now consume the status-bearing measurement array.
  - **Build inputs are discovered automatically**: Production and test C++ sources, ARM64 assembly sources, headers, and generated dependency files now participate in the Makefile graph without duplicated hand-maintained inventories.
  - **Versioned documentation describes 0.60.0 consistently**: Current specifications, whitepapers, JSON examples, and the source/test inventory now carry the release version while archived results retain their original version metadata.

### Fixed
  - **Warmups follow measured work plans**: Cache reads use the cache kernel, strided and random warmups consume finalized worker partitions, and partially started warmup thread sets are joined safely on construction failure.
  - **Progress output is cleaned on every coordinator exit**: Standard and pattern success, failure, interruption, hook failure, and typed or unknown exception paths clear the active spinner; redirected subprocess output no longer contains terminal carriage-return control characters.
  - **Incomplete pattern loops cannot contaminate aggregates**: Only Complete loops contribute to pattern vectors, statistics, JSON headlines, and console medians; partial, interrupted, and failed measurements remain serialized as raw evidence. Invalid evidence fails the command even if a low-level executor returned success, and coordinator exception boundaries convert preparation and execution failures into explicit status instead of allowing exceptions to escape.
  - **Sweep completion documentation matches runtime classification**: Current documentation now distinguishes stored attempts from genuinely complete nested results for every mode and states the exact condition required before sweep conclusions are valid.

## [0.59.0] - 2026-07-10

### Added
  - **Deterministic orchestration and platform seams**: Added injected sweep, core-to-core, TLB, mmap/madvise, Mach timer, and system-information providers so interruption, failure, fallback, cleanup, status, and counter contracts can be tested without running benchmark kernels or depending on host-specific failures.
  - **Direct output and filesystem coverage**: Added status-aware console composition tests, strict JSON parsing/statistics tests, atomic file replacement and failure-path tests, argv-safe subprocess coverage, and RAII-managed unique test paths under `/tmp`.
  - **Reproducible LLVM coverage targets**: Added `make coverage-unit` and `make coverage-all`. Coverage builds run in an isolated temporary copy, report production C++ line/function/branch coverage, and leave normal workspace binaries untouched.

### Changed
  - **Test suite now emphasizes observable contracts**: Replaced duplicate positive-value hardware workflows, allocation smoke tests, empty fixtures, pointer-identity checks, and assignment/readback tests with exact planner, status, payload, checksum, cleanup, statistics, output, and state-transition assertions. Hardware, assembly, subprocess, and real-thread smoke tests are explicitly classified as integration tests.
  - **Dead test-only implementations removed**: Removed the legacy standard result/executor API, inactive main-memory/cache JSON builders, twelve unused fixed-stride assembly files, unused unphased strided exports, and message helpers that had no production callers. Active schema-2 and phase-rotating paths remain the tested source of truth.
  - **Sweep checkpoints retain every attempt**: General and core-to-core sweep envelopes now include per-attempt status/reason and `attempted_runs`; `completed_runs` counts only mode-specific nested results that prove completion. Failed and interrupted attempts are checkpointed without discarding earlier complete runs.

### Fixed
  - **Numeric CLI parsing is strict**: Integer options and sweep values now reject whitespace, leading plus signs, trailing characters, overflow, invalid unsigned signs, and empty comma-list items instead of accepting a valid numeric prefix.
  - **Reverse-read checksum includes both SIMD lanes**: The reverse ARM64 read kernel now folds both 64-bit halves of its final vector accumulator, with guard, tail, exact-access, and AAPCS64 regression coverage shared with the random kernels.
  - **Unavailable statistics are never fabricated as zeroes**: Partial read/write/copy and locality populations are rendered or omitted independently, while empty JSON statistic populations serialize as `null` rather than measured numeric zero structures.
  - **Latency-chain slots enforce pointer safety**: Chain setup rejects strides smaller than or misaligned to `uintptr_t`, and full-cycle tests verify uniqueness, bounds, return-to-head, locality, and seed behavior.
  - **Atomic writer cleans failed temporary paths**: Temporary output paths are removed after open, write, flush, close, or rename failures, preserving the previous destination when replacement cannot complete.

## [0.58.1] - 2026-07-10

### Changed
  - **Documentation synchronized with runtime behavior**: Updated the user manual, README, parameter/capability references, technical whitepapers, project inventory, Doxygen comments, and bundled visualization workflow for current worker defaults, latency constraints and sampling, JSON schema paths, completion semantics, deterministic seeds, and conservative interpretation terminology.
  - **Bundled documentation examples are runnable**: Replaced the empty percentile sample with valid example statistics, corrected plot input paths and dependency guidance, and updated extraction scripts for standard benchmark schema 2 while preserving explicit historical-schema fallbacks.

### Fixed
  - **Zero-locality configuration output is unambiguous**: The startup summary now labels a zero-byte TLB-locality window as `Global random` instead of `Disabled`, matching the pointer-chain behavior.
  - **Thread defaults are described consistently**: CLI help now states that main-memory and pattern bandwidth default to the detected core count, cache bandwidth defaults to one worker, and latency remains single-threaded.
  - **Public benchmark helper documentation matches the implementation**: Corrected the cache-bandwidth helper declaration and refreshed stale function signatures, parameter lists, timing units, and calibration comments used by generated API documentation.

## [0.58.0] - 2026-07-10

### Added
  - **Auditable core-to-core JSON schema v2**: `-C` / `--analyze-core2core` now emits schema version `2` with methodology `core2core-v2-calibrated-balanced-auditable`, per-scenario calibrated work plans, per-loop order/status/duration/hint/sample-boundary records, command completion counters, and `affinity_hint_comparison_interpretable`. Missing, interrupted, invalid, or failed measurements remain unavailable/`null` rather than becoming numeric zeroes.
  - **Duration-calibrated core-to-core work**: Every scheduler-hint scenario now runs an excluded 100,000-round-trip pilot after a 1,000,000-round-trip calibration warmup. The pilot independently calibrates the final warmup toward 25 ms, the continuous headline toward 250 ms, and each separate sample window toward 1 ms while preserving the 20,000/1,000,000/2,000 round-trip minimums.
  - **Auditable standard benchmark measurements**: `--benchmark` results now carry explicit measured, skipped, interrupted, invalid, or failed state plus exact work metadata, so partial operations are represented as unavailable instead of numeric zeroes. Standard runs also track planned/completed loops, phases, and measurements and checkpoint JSON after completed loops when `--output` is active.
  - **Deterministic standard benchmark planning**: Added pure bandwidth/latency work planning, overflow-safe payload accounting, complete-chain-cycle rounding, bounded calibration arithmetic, stable domain-separated seed derivation, and cyclic scheduling helpers with deterministic unit coverage.
  - **Reproducible standard latency workloads**: `--seed <uint64>` now applies to `--benchmark`; an omitted non-zero seed is generated once per command and derived target-specific seeds rebuild equivalent main, L1, L2, custom, sampling, and locality-comparison chains across `--count` loops.
  - **Auditable standard benchmark JSON schema v2**: Standard output now uses methodology `benchmark-v2-calibrated-seeded-balanced` and records command completion, per-loop phase/operation order, nullable measurement state, exact pass/access/payload work, requested/effective workers, decimal-string seeds, pilot/final durations, calibration quality, pooled-sample loop boundaries, and median/CV/MAD aggregate quality metadata.
  - **Standard ARM64 kernel contract matrix**: Apple Silicon integration coverage now validates main/cache read, write, copy, and latency kernels for AAPCS64 callee-saved registers, protected access boundaries, 1/31/32/511/512/513-byte tails, source preservation, complete destination coverage, and full two-lane-plus-tail read checksums.
  - **Deterministic standard failure seams**: Kernel-free tests now inject timer creation failure, checkpoint failure, stops between loops, preparation failure at every phase boundary, invalid/non-finite elapsed values, and worker startup failure. The production phase scheduler and elapsed validator consume the same tested helpers.
  - **Reproducible pattern workloads**: `--seed <uint64>` now applies to `--patterns` as well as standalone TLB analysis. Random pattern offsets are generated once as a deterministic, aligned, no-replacement permutation prefix; an omitted seed is generated once per command, and every `--count` loop reuses the same workload.
  - **Phase-rotating ARM64 strided kernels**: New read, write, and copy hot paths execute all calibrated passes inside one assembly call while advancing the 32-byte starting phase on every pass. Exact planner metadata tracks phase cycles, distinct addresses, logical working-set span, and phase-aware payload totals without out-of-range accesses.
  - **Auditable pattern JSON schema v2**: Pattern output now uses methodology version `pattern-v2-phase-calibrated-seeded` and records measurement status/reason, effective payload bandwidth, elapsed and pilot durations, requested/effective threads, exact access/pass/payload accounting, working-set and phase metadata, native-page relationships, unverified large-page backing, exact decimal-string seeds, and balanced-order positions for every loop and operation.
  - **Pattern measurement quality indicators**: Repeated pattern runs report coefficient of variation (CV) alongside mean, median, percentiles, standard deviation, minimum, and maximum. Results remain available with a warning when streaming or 64 B-stride CV exceeds 5%, or sparse/random CV exceeds 10%.
  - **ARM64 pattern-kernel ABI validation**: Apple Silicon integration coverage now seeds and verifies every AAPCS64 callee-saved general-purpose register and preserved SIMD lane across the phased strided read, write, and copy kernels for all supported stride sizes, alongside existing access-boundary guard checks.
  - **Unambiguous phase-aware pass metadata**: Pattern schema v2 identifies `accesses_per_pass` as the phase-zero count and adds minimum/maximum accesses per executed pass plus the phase period. Consumers can audit phase-rotated workloads without incorrectly assuming that phase-zero accesses multiplied by passes equals the authoritative exact totals.

### Changed
  - **Balanced and robust repeated core-to-core summaries**: The three scheduler-hint scenarios rotate in cyclic Latin-square order across `--count` loops. Each scenario's headline is the median P50 of completed continuous loop measurements; repeatability statistics now include CV and MAD, warn above 7.5% headline CV without filtering values, and keep pooled sample-window statistics explicitly separate from headline repeatability.
  - **Core-to-core default count increased to three**: Bare `-C` / `--analyze-core2core` now measures three loops per scenario, producing a median headline plus CV/MAD repeatability metadata by default. The general `--count` default remains one outside core-to-core mode; with 1,000 sample windows targeting about 1 ms each, the deeper core-to-core default intentionally takes longer.
  - **Core-to-core duration and scheduler audit metadata**: Continuous headline windows are classified against the 100-300 ms intended window, thread-hint outcomes are retained for every loop, and affinity-scenario comparison is declared interpretable only for a complete command whose requested hints were applied in every measured record.
  - **Resumable core-to-core sweeps**: Core-to-core sweep JSON is atomically checkpointed after every run with `status`, `planned_runs`, `completed_runs`, and `conclusions_valid`; repeated sweep keys such as two `--sweep count=...` specifications are rejected instead of producing an ambiguous Cartesian plan.
  - **Duration-calibrated standard benchmark**: Omitted `--iterations` selects bounded per-target/per-operation duration calibration toward 150 ms, while an explicit value remains the exact pass count. Latency headlines use a separate continuous pass calibrated toward 250 ms and rounded to complete pointer-chain cycles; calibrated work is reused across repeated loops.
  - **Observed standard worker QoS metadata**: Every standard bandwidth measurement now records requested and created workers, per-worker QoS successes/failures, and a normalized all/partial/failed outcome. Main-thread latency records the corresponding main-thread QoS result, preserving the best-effort scheduler policy without implying core pinning.
  - **Paired standard locality comparison**: The automatic main-memory comparison now alternates first-measured 16 KiB-locality and global-random layouts by round, uses deterministic layout seeds, and aggregates same-round latency deltas instead of subtracting independently grouped medians.
  - **Conservative standard locality terminology**: Console and schema v2 now report `locality_16k_latency_ns`, `global_random_latency_ns`, and `locality_latency_delta_ns`; the standard benchmark no longer labels this mixed locality/cache comparison as an isolated page-walk penalty and leaves validated translation conclusions to `--analyze-tlb`.
  - **Robust repeated standard summaries**: Multi-loop standard aggregates use median P50 as the headline and report average, P90/P95/P99, sample standard deviation, minimum/maximum, coefficient of variation, and median absolute deviation without filtering outliers. CV above the hardware-validated 7.5% threshold produces a diagnostic warning without invalidating the aggregate.
  - **Latency populations separated in console summaries**: Repeatability statistics and CV warnings now come only from continuous per-loop latency headlines. Optional sample-window values are printed in a separately labeled pooled distribution, and interrupted summaries distinguish requested loops from loops with realized measurements.
  - **Hardware-validated latency duration window**: Continuous latency remains targeted at 250 ms, with a distinct 100–300 ms acceptance window instead of sharing bandwidth's 100–250 ms window. A required 16-cycle minimum that itself exceeds the window is reported as `minimum-complete-cycles-exceed-window`.
  - **Apple M4 stability validation closure**: The standard benchmark matrix covers full, bandwidth-only, latency-only, automatic, explicit, sweep, cache-disable, custom-cache, non-cacheable, reproducibility, sample-depth, and interruption paths. Excluding two explicitly classified minimum-cycle cases, 162 of 163 automatic measurements (99.39%) landed in their intended duration window; raw JSON and the validation record remain under `plans/`.
  - **Duration-calibrated pattern samples**: When `--iterations` is omitted, every pattern read, write, and copy measurement uses an excluded same-shape pilot to calibrate toward a 150 ms sample (100-250 ms intended window). An explicit `--iterations` value remains an exact measured-pass override. Strided warmup covers a complete phase cycle, random warmup covers the full deterministic address list, and read checksum aggregation now happens after timing from per-worker slots.
  - **Robust and balanced repeated pattern summaries**: `--count > 1` now uses the median as the headline value instead of the last loop and rotates the seven pattern groups in a deterministic cyclic Latin-square schedule. Read/write/copy order remains fixed, with operation-specific same-shape warmup before each measurement.
  - **Explicit pattern thread-selection metadata**: `--patterns` retains the historical detected-core-count default so sequential results remain comparable with earlier releases. Explicit `--threads N` selects a worker-count profile without promising core placement, while JSON records whether the detected-core default or an explicit capped request was used and documents that QoS is a best-effort scheduler hint without core pinning.
  - **Pattern terminology now matches measured behavior**: Console statistics say `Pattern Bandwidth`; stride labels describe byte distances, including `2 MiB stride`, without claiming superpage backing. Unsupported prefetcher, cache-thrashing, and TLB-pressure diagnoses were removed; dedicated TLB interpretation remains under `--analyze-tlb`.
  - **Standard benchmark documentation and examples synchronized**: CLI help, README, manual, capabilities, parameter matrix, technical specification, and bundled latency/CPU-comparison scripts now describe calibrated seeded execution, continuous latency headlines, paired locality terminology, completion states, and standard JSON schema v2 while retaining explicitly isolated legacy-reader fallbacks where needed.

### Fixed
  - **Core-to-core worker startup failures cannot strand a peer**: Thread creation now has a cancellation-aware start gate; if initiator startup fails after responder creation, the responder is released and joined safely. Direct core-to-core runs also prepare and restore the benchmark signal mask, and failed or interrupted commands preserve auditable partial JSON when an output file was requested.
  - **Incremental builds track all project headers**: Makefile production and test C++ object rules now depend on every `src/**/*.h` file, preventing stale objects from retaining an incompatible `BenchmarkConfig` or result-structure layout after header changes.
  - **Standard worker startup failures are explicit**: Parallel standard bandwidth setup now catches thread-creation failures, releases and joins workers already created, suppresses the invalid numeric measurement, and serializes an explicit failed/startup state instead of terminating or reporting partial work as valid bandwidth.
  - **Automatic standard work is labeled correctly at startup**: The configuration summary no longer prints the unused legacy default as `Iterations: 1000` when `--iterations` is omitted. It now reports the active bandwidth and continuous-latency calibration targets, windows, and latency cycle minimum.
  - **Cache read checksum folds both vector lanes**: `memory_read_cache_loop_asm` now XOR-folds both 64-bit lanes of the final NEON accumulator before the byte tail, matching the corrected main-memory read checksum contract.
  - **Exact per-worker strided pattern accounting**: `--patterns` now builds a deterministic cache-line-aligned work plan before each strided measurement, includes the final exactly fitting access, derives reported payload bytes from the finalized worker ranges, and reduces the effective worker count when a requested split would leave a worker without a genuine stride transition. This prevents small-buffer or high-thread-count 2 MiB stride runs from repeatedly touching only offset zero while being reported as a valid 2 MiB-stride workload.
  - **Parallel pattern timing excludes worker lifecycle overhead**: Worker QoS setup and ready-gate synchronization now complete before the timer starts, and the last worker stops the timer after publishing all measured memory effects. Thread teardown and joins remain outside the reported interval.
  - **Random pattern setup moved outside measurement**: Cache-line-aligned random offsets are partitioned into finalized per-worker index arrays before benchmarking, eliminating per-worker allocation and index filtering from random read, write, and copy timing.
  - **Pattern execution now consumes finalized worker ranges directly**: Strided and random executors use the planner's exact contiguous worker boundaries without repartitioning. Random callbacks address their prebuilt worker-local index list directly, eliminating the remaining timed worker lookup and keeping reported access/payload totals identical to executed work.
  - **Missing pattern measurements are no longer numeric zeroes**: Measured, skipped, interrupted, and invalid operations now carry explicit status and optional values. Console output uses `N/A` with a reason, JSON uses `null`, and unavailable operations are excluded from aggregates and percentile calculations.
  - **Automatic calibration corrects unstable pilot estimates**: Auto-calibrated samples may apply up to two bounded pass-count corrections when a first measured attempt falls outside the intended 100-250 ms window. Explicit `--iterations` runs skip both the pilot and calibration corrections.

## [0.57.0] - 2026-07-10

### Added
  - **Deterministic TLB planner and adaptive balanced round scheduler**: Standalone TLB analysis uses pure sweep-planning and measurement-scheduling modules. Every completed round measures each locality once in seeded cyclic Latin order. Quick, standard, and exhaustive profiles use 7-12, 10-20, and 15-30 rounds respectively; a pass stops after its minimum when every point meets the deterministic bootstrap CI-width target. `--seed <uint64>` reproduces planner order, derived task seeds, standalone TLB pointer-chain permutations, and convergence bootstrap sampling; one seed is generated per command when omitted.
  - **Page-native TLB chains and paired controls**: Every standalone TLB task builds a verified spread chain with exactly one node per requested page and a cache-line-dense packed control with the same node and unique-cache-line counts. The pair runs in one scheduler round with derived layout seeds and alternating first-measured layout. Pointer values are written in physical-slot order, and chain validation requires an in-bounds full cycle that returns to its head. Paired summaries expose spread/packed P50 values, the median same-round translation delta, active cache-line footprint, and a short-cycle diagnostic for chains with fewer than 64 nodes. Console rendering displays sub-resolution negative deltas as `0.00 ns`.
  - **Explicit TLB-analysis completion metadata**: Standalone `--analyze-tlb` JSON includes status, point counts, adaptive round bounds, per-pass realized rounds/convergence/completion reasons, planned measurement bounds, completed measurement counts, and `conclusions_valid`. Combined sweep JSON includes `status`, `planned_runs`, `completed_runs`, and `conclusions_valid`, including a `failed` checkpoint state when a sweep run fails.
  - **Crash-resilient sweep checkpoints**: Combined sweep output is atomically rewritten after every completed run, preserving finished results when a later run fails or the sweep is interrupted.
  - **Validated standalone TLB JSON schema version 4**: TLB configuration metadata identifies `schema_version: 4`, `methodology_version: "page-native-paired-adaptive-validated-v4"`, runtime profile and calibration policy, adaptive round bounds, work and memory estimates, best-effort QoS and buffer-lock status, the translation-delta boundary signal, deterministic bootstrap method, seed source/derivation rules, schedule policy, requested/effective chain modes, and macOS version. Every base, task, and layout `seed` is an exact uint64 decimal string. Execution-ordered records include per-chain pilot timing, calibrated accesses, requested/actual pages, pointer-node density, physical diagnostics, and paired data. Explicit base+validation, large-locality, and total counters remove pass-scope ambiguity; `validation_required`, `validation_status`, and `validation_complete` distinguish complete, not-required, not-run, partial, and interrupted validation. Boundary objects contain the accepted bracket, discovery/validation evidence and 95% CIs, while accepted and rejected candidates remain available for diagnosis. The sole 512 MiB result object is `large_locality_paired_comparison`, whose P50 is the median of same-round spread-minus-packed differences and is explicitly neither DRAM latency nor an isolated page-table-walk cost. Schema 4 contains only current field names and no alias or compatibility fields.
  - **Resource-bounded TLB execution profiles**: The default `medium`/standard profile calibrates each chain toward a 10 ms measurement while preserving at least 16 whole-chain cycles. `low`/quick and `high`/exhaustive provide explicit shorter and deeper policies. Quick-profile conclusions are visibly labeled as screening estimates that require medium/high confirmation. Buffer selection admits the largest `1024/512/256 MB` candidate whose predicted buffer-plus-scratch peak fits a conservative available-memory budget, reports the work estimate before each pass, reuses chain/bootstrap scratch storage, and records `mlock()` errno while continuing unlocked under the documented best-effort policy. Analyze-TLB Cartesian sweeps default to a separate 16-run guardrail; explicit `--sweep-max-runs` values still override it.

### Changed
  - **Robust translation-delta boundary model**: L1/L2 boundary inference uses a round-by-point matrix of same-round spread-minus-packed deltas. A candidate must exceed a predefined `0.5ns` effect, have a deterministic bootstrap 95% CI above the measured noise floor, persist at both following locality points, and repeat in an independent validation pass. A single transient spike is rejected, uncertainty brackets are the primary entry result, and midpoint values remain explicitly labeled estimates.
  - **Page-consistent standalone TLB locality grid**: `--analyze-tlb` now rejects strides larger than the system page size. Fine-sweep refinement points are page-aligned and exclude already measured base-grid localities. Planner pointer counts now represent requested active pages rather than stride-derived pointer slots.
  - **Concise standalone TLB reporting**: Existing verbose settings and result sections are replaced by compact run/resource/sweep summaries. Per-locality console output now leads with the paired translation delta, while detailed measurement, calibration, scheduling, and memory diagnostics remain in JSON. Legacy `configuration.accesses_per_loop` is replaced by calibrated per-pair `access_count` values.
  - **TLB and sweep documentation synchronized with the shipped contract**: CLI help, README, manual, capabilities overview, parameter matrix, technical specification, TLB analysis whitepaper, JSON examples, and the analyzer plot script document page-native paired chains, stride constraints, seeded balanced rounds, independent validation, bootstrap confidence intervals, completion states, checkpoints, conclusion suppression, and the clean schema version 4 contract. The plotter independently retains read support for historical schema 1-3 files but accepts only current field names when `schema_version` is `4`.

### Fixed
  - **Read benchmark checksum now folds the full vector accumulator**: `memory_read_loop_asm` now includes both 64-bit lanes of the final NEON XOR accumulator before combining the byte tail, so the returned checksum covers all loaded vector data while preserving the benchmark access pattern.
  - **Direct TLB execution preparation and validation**: `--analyze-tlb` applies main-thread QoS elevation and benchmark signal-mask setup before measurement, restores the signal mask on prepared return paths, and validates its configuration before allocating benchmark resources.
  - **Complete sweep preflight validation**: Duplicate sweep parameter keys are rejected, and every generated Cartesian configuration is validated before the first benchmark run.
  - **Unambiguous incomplete TLB results**: Interrupted or partial standalone analyses retain completed measurements but suppress private-cache, L1/L2, and large-locality conclusions in console and JSON output. Validation that never ran reports `validation_status: "not-run"` with `validation_complete: false`; a complete analysis with no required validation reports `not-required`. Empty interrupted sweeps serialize safely instead of being mistaken for complete analyses.

## [0.56.0] - 2026-04-30

### Added
  - **Built-in parameter sweep mode**: Added `--sweep <key=value1,value2>` for running Cartesian parameter sweeps without external shell orchestration. Supported sweep keys are `buffer-size`, `cache-size`, `threads`, `latency-tlb-locality-kb`, `latency-stride-bytes`, `latency-chain-mode`, `tlb-density`, and core-to-core `count` / `latency-samples`.
  - **Core-to-core sweep support**: `--analyze-core2core` now supports V1 sweep mode for loop count and sample-depth experiments using `--sweep count=...` and `--sweep latency-samples=...`.
  - **Combined sweep JSON output**: Sweep mode now requires `--output <file>` and writes a single JSON document with `configuration.mode: "sweep"`, the base mode, sweep parameters, per-run parameter assignments, and each run's normal benchmark/pattern/TLB/core-to-core JSON payload under `runs[].result`.
  - **Sweep run guardrail**: Added `--sweep-max-runs <count>` with default `256` to prevent accidental very large Cartesian sweep runs.
  - **Sweep parser, validator, message, and documentation coverage**: Added targeted tests for sweep parsing, compatibility validation, run-count limits, and user-facing sweep messages. Updated README, manual, capabilities documentation, help text, and source inventory for the new mode.

### Changed
  - **CLI option spelling normalized as a breaking change**: Long options now require GNU-style `--long-option` spelling, and one-dash long forms such as `-benchmark` and `-buffersize` are invalid. One-character short aliases were added for all options (`-B/--benchmark`, `-b/--buffer-size`, `-o/--output`, etc.).
  - **JSON builders can now return in-memory payloads**: Standard, pattern, and core-to-core JSON output code now exposes builder helpers in addition to file-writing APIs so sweep mode can embed existing result payloads without temporary files.

## [0.55.5] - 2026-04-28

### Changed
  - **Regular benchmark auto-TLB comparison now uses a P50 noise guard**: When `-latency-tlb-locality-kb` is omitted in `-benchmark` mode, the automatic TLB hit/miss comparison now measures each point with three complete pointer-chase passes and reports the median value. This reduces the impact of a single IRQ-inflated pass on `TLB hit latency`, `TLB miss latency`, and `Estimated page-walk penalty` while keeping the main `Average latency` headline as one continuous pointer-chase pass.

### Fixed
  - **`-analyze-tlb` now rejects `global-random` chain mode**: Standalone TLB analysis fails fast for `-latency-chain-mode global-random` because that mode ignores locality windows and would make locality sweep boundary labels misleading. Use `auto` or a locality-aware box mode for TLB analysis.
  - **Interrupted TLB page-walk comparisons no longer serialize bogus penalties**: The 512MB page-walk comparison now tracks measurement completion separately from buffer eligibility. Console and JSON output only include `comparison_p50_ns`, raw comparison loops, and `penalty_ns` when the comparison pass completes; otherwise `page_walk_penalty.available` is `false` and a reason is emitted.

## [0.55.4] - 2026-04-26

### Added
  - **Executable CLI integration coverage**: Added `tests/test_executable_cli.cpp` to exercise the real `memory_benchmark` binary for help/no-mode routing, invalid standard-mode exits, `-analyze-core2core` pre-parser routing, standard JSON output, and pattern orchestration smoke coverage.
  - **Deterministic benchmark result and collector tests**: Added focused unit coverage for bandwidth math, custom/detected cache result population, copy byte-count overflow handling, and loop statistics collection without executing benchmark kernels.
  - **Expanded normal parser and validator coverage**: Added tests for `-threads`, `-latency-samples`, `-output`, `-non-cacheable`, duplicate value options, and parsed incompatible-option cases such as `-only-bandwidth` with latency samples or cache-size settings.

### Changed
  - **Integration test taxonomy tightened**: Tests that execute real benchmark kernels, ARM64 ASM paths, hardware-sensitive workflows, or subprocess-level CLI flows now use `Integration` in the test name so `make test` remains deterministic and `make test-integration` owns those paths.
  - **Pattern benchmark tests reduced to higher-signal coverage**: Removed broad duplicate smoke cases that only asserted positive bandwidth and kept representative integration smoke coverage for core patterns and large-page strided behavior.
  - **Integration test targets now build the release executable**: `make test-integration` and `make test-all` now depend on `memory_benchmark` as well as `test_runner`, matching the new executable-level CLI tests.
  - **Test policy documentation updated**: Updated agent/dry-check documentation with the test taxonomy, expected assertions, integration naming rules, and current unit/integration test split.
  - **`-analyze-tlb` now preserves private-cache-overlap L1 candidates**: L1 TLB detection no longer automatically skips a boundary that coincides with a detected private-cache knee. When the direct L1 candidate and private-cache knee resolve to the same locality, the analyzer keeps it as an ambiguous L1 TLB candidate and marks the overlap in console/JSON output instead of silently reporting a later, potentially oversized L1 boundary.
  - **TLB entry point estimates now use locality-window midpoint estimates**: `inferred_entries` is now derived from the midpoint of the detected locality window (`inferred_entries_min`..`inferred_entries_max`) rather than the upper edge of the boundary. Console output labels these values as estimates, while JSON adds `inferred_entries_method: "range_midpoint"` and keeps the explicit min/max range fields.

### Fixed
  - **Duplicate `-cache-size` options are now rejected**: Normal argument parsing now treats repeated `-cache-size` the same as other duplicate value options and fails fast instead of accepting the later value.
  - **Copy bandwidth calculation handles byte-count overflow**: `calculate_single_bandwidth()` now checks overflow after applying the copy-operation multiplier, preventing wrapped byte counts for extreme iteration/buffer combinations.
  - **Documentation synchronized with current CLI and version state**: Corrected stale documentation and examples for the `-benchmark` requirement, `0.55.4` version references, default latency stride/locality values, source inventory counts, project structure details, issue-template version guidance, and rendered plot repository URL text.

## [0.55.3] - 2026-04-26

### Changed
  - **`-tlb-density` added for standalone TLB analysis sweep control**: New `-analyze-tlb`-only option with `low|medium|high` profiles. `low` runs a fast 15-point base sweep without refinement, `medium` runs 15-point base sweep with refinement, and `high` (default) runs 29-point base sweep with refinement.
  - **`-analyze-tlb` base sweep density increased (15 -> 29 canonical points)**: Standalone TLB analysis now uses a denser default locality grid from `16KB` to `256MB` (still stride-clamped by `max(16KB, 2*stride)`), then performs the existing refinement pass around detected transitions. This reduces boundary quantization and improves L1/L2 boundary localization at the cost of longer analysis runtime.
  - **`-analyze-tlb` boundary threshold now adapts to measured loop noise**: Boundary detection still enforces hard floors (`>= 2.0ns` and `>= 10%` of baseline), but now also includes a baseline-noise term derived from median IQR of baseline loop latencies. On noisier runs this raises the threshold automatically and reduces false-positive boundary detections.
  - **Private-cache-knee detection added to TLB analysis flow**: The analyzer now attempts to detect an early private-cache knee (typically around ~1MB locality when present) and reports a TLB-interference risk hint. L1 TLB boundary scanning is offset past a detected knee to reduce cache-knee contamination.
  - **TLB size reporting now includes entry ranges**: In addition to point estimates (`inferred_entries`), L1/L2 TLB output now includes a locality-window-derived range (`inferred_entries_min` / `inferred_entries_max`) to better represent non-power-of-two capacities and coarse-grid uncertainty.
  - **TLB analysis console and JSON output extended**: Added fine-sweep summary, private-cache-knee section, interference hint, and inferred-entry-range fields in both console report and `tlb_analysis` JSON payload.
  - **`-analyze-tlb` now shows a live spinner during locality-point measurement loops**: Added a TTY-only `|/-\` progress spinner for per-locality loop execution in standalone TLB analysis. Spinner output is written to `stderr`, clears itself after each measurement window, and stays disabled in non-interactive/redirected runs to keep machine-readable output clean.

## [0.55.2] - 2026-04-24

### Changed
  - **Default latency profile updated to `256B` stride with `1MB` locality window**: Changed defaults from `-latency-stride-bytes 64` / `-latency-tlb-locality-kb 16` to `-latency-stride-bytes 256` / `-latency-tlb-locality-kb 1024`. This reduces adjacent-line prefetch bias from the old `64B` stride while avoiding the heavier page-turnover bias of `512B`, keeping a locality-preserving baseline for more application-like effective latency. The same defaults are inherited by standalone `-analyze-tlb` unless explicitly overridden.
  - **Auto TLB comparison now performs two explicit measurements (hit vs miss)**: When `-latency-tlb-locality-kb` is not user-specified, auto breakdown now executes a dedicated `16 KB` hit-biased pass and a dedicated `0` (global-random) miss-biased pass. Previously, the hit-biased value reused the headline pass. This keeps `TLB hit latency`, `TLB miss latency`, and `Estimated page-walk penalty` stable and unambiguous under the new default profile.
  - **Documentation synchronized with the new latency baseline**: Updated CLI help and docs to match default `-latency-stride-bytes 256` and default `-latency-tlb-locality-kb 1024` behavior (`README.md`, `MANUAL.md`, `LATENCY_WHITEPAPER.md`, `TECHNICAL_SPECIFICATION.md`, `TLB_ANALYSIS_WHITEPAPER.md`).
  - **`-analyze-tlb` startup output now prints active analysis settings**: Standalone TLB mode now prints a dedicated settings block before the sweep begins (CPU, page size, selected buffer, stride, requested/effective chain mode, loop count, sweep range, and page-walk comparison status). This makes it explicit which effective chain policy and measurement envelope are actually used in the run.
  - **Timer now enforces ASM kernel timing-contract fences (`dsb ish; isb`)**: `HighResTimer::start()`, `HighResTimer::stop()`, and `HighResTimer::stop_ns()` in `src/core/timing/timer.cpp` now emit `asm volatile("dsb ish\n\tisb" ::: "memory")` immediately before reading `mach_absolute_time()`. Every kernel under `src/asm/*.s` already documented this as a caller responsibility ("Caller must emit `dsb ish; isb` before reading the start/end timestamp"), but the timer was not honoring the contract, allowing Apple Silicon's out-of-order dispatch to straddle the timestamp read and the measured kernel body and introduce run-to-run jitter. Placing the fence inside the timer makes every current and future caller inherit the contract automatically. Headline means are not expected to shift; run-to-run variance should tighten. The `"memory"` clobber also forbids the C++ compiler from reordering memory accesses across the barrier.
  - **64-byte I-cache alignment for main ASM kernel loops**: Added `.p2align 6` directives immediately before the main hot-loop label in the 10 unrolled kernels so each 512B (or dependent-load) body lands on a predictable I-cache line layout on Apple Silicon. This reduces first-iteration fetch-boundary jitter and tightens run-to-run variance without changing the measurement shape. Affected files: `src/asm/memory_read.s`, `src/asm/memory_write.s`, `src/asm/memory_copy.s`, `src/asm/memory_read_cache.s`, `src/asm/memory_write_cache.s`, `src/asm/memory_copy_cache.s`, `src/asm/memory_read_reverse.s`, `src/asm/memory_write_reverse.s`, `src/asm/memory_copy_reverse.s`, `src/asm/memory_latency.s`.
  - **Dead instruction removed from `memory_read_reverse.s` tail**: Removed a redundant `sub x7, x3, x5` in the reverse-read cleanup path. Each tier (256/128/64/32B) already recomputes `x7` from `x3` with an immediate offset, so the general setup was never read. Behavior is unchanged.
  - **Per-file timing-contract documentation in all 29 ASM kernels**: Added an explicit "Timing Contract" section to every header under `src/asm/` documenting that the caller must emit `dsb ish; isb` around the measured region and that the kernels themselves emit no internal fences. Makes the caller-side barrier discipline explicit for future maintainers and agents. Applies to all `src/asm/*.s` files including the core-to-core handoff kernels.
  - **Design-rationale note in strided and random ASM kernels**: Added an "Implementation Notes" clause to each strided (`_strided*`) and random-access (`_random`) read/write/copy kernel stating that the per-iteration loop overhead (offset wrap / index load plus counter check) is intentional because those kernels measure steady per-access cost under the chosen stride or random index sequence rather than peak streaming throughput. Future tuners are warned not to unroll these loops without re-baselining all strided/random benchmark modes. Covers 18 kernels (unified + fixed-stride 64/4096/16384/2MB variants across read, write, and copy, plus the three random kernels).
  - **Harmonized 512B-loop tail paths across DRAM and cache ASM kernels**: DRAM read/write/copy tail handling converted to the `tbz`-bit-test tier shape already used by the cache kernels. Write and copy DRAM tails additionally gained scalar 16/8/4/2/1 fall-through tiers, removing their byte-by-byte fallback loops. Read DRAM kernel retains the byte-fold loop for correct XOR checksum granularity on the <32B residual. Bandwidth benchmark buffers are always 512B-aligned so these tail paths never run in practice; the change is maintenance-only to keep the two kernel families on a single tail idiom. Files: `src/asm/memory_read.s`, `src/asm/memory_write.s`, `src/asm/memory_copy.s`.
  - **Counted 512B hot loops in six main ASM kernels**: Replaced the `cmp + b.lo` top-of-loop guard plus `sub + b` unconditional back-edge with a precomputed iteration count (`lsr` + `and`) followed by `subs + b.ne` at the bottom. Removes 2 control instructions per 512B iteration from the hot path while preserving identical body and tail behavior. Block counter uses `x2` for the read/write kernels and `x3` for the copy kernels (where `x2` already carries the `byteCount` input); `x5` now holds tail bytes (remaining % 512) during the main loop. Clobber comments updated accordingly. Files: `src/asm/memory_read.s`, `src/asm/memory_write.s`, `src/asm/memory_copy.s`, `src/asm/memory_read_cache.s`, `src/asm/memory_write_cache.s`, `src/asm/memory_copy_cache.s`.

## [0.55.1] - 2026-04-06

### Fixed
  - **Help example missing `-benchmark` flag**: Fixed help example that showed `memory_benchmark -iterations 2000 -buffersize 1024 -output results.json` instead of the correct `memory_benchmark -benchmark -iterations 2000 -buffersize 1024 -output results.json`.

## [0.55.0] - 2026-04-05

### Changed
  - **`-benchmark` flag required for standard benchmarks**: Running with no arguments now prints help instead of starting the benchmark. Use `-benchmark` to run the standard memory benchmark (replicates old default behavior). `-benchmark` and `-patterns` are mutually exclusive. Standalone modes (`-analyze-tlb`, `-analyze-core2core`) are unaffected.
  - **`BenchmarkConfig` extended**: Added `bool run_benchmark` field to `BenchmarkConfig` struct (`config.h`) to track whether the user requested standard benchmark execution.
  - **Modifier flags require a mode flag**: Running with only modifier flags (e.g., `-only-latency`, `-only-bandwidth`, `-buffersize`) without `-benchmark` or `-patterns` now prints help and exits.
  - **Help text updated**: `-benchmark` documented as the first option; mutual exclusivity with `-patterns` noted in both option descriptions.
  - **Documentation and scripts updated**: `README.md`, `MANUAL.md`, and `script-examples/` updated to reflect `-benchmark` requirement across all examples and workflow descriptions.
  - Main-memory read/write/copy ASM kernels converted from offset-add addressing to pointer-bump addressing (`src/asm/memory_read.s`, `src/asm/memory_write.s`, `src/asm/memory_copy.s`). The hot loop no longer recomputes `base + offset` each iteration; instead a running pointer advances directly, eliminating one `add` per 512B block.
  - Reduced `memory_write.s` zero-register setup from 24 to 8 `movi` instructions (the stnp pairs reuse the same zero registers).
  - Reduced `memory_write_reverse.s` zero-register setup from 24 to 8 `movi` instructions, matching the forward write kernel. The 512B loop and 256B cleanup now reuse `q0–q7` for all 16 stnp pairs instead of using separate `q16–q31` registers.
  - Updated clobber documentation to reflect actual register usage.
  - **Improved `-analyze-tlb` boundary detection stability**: Replaced single-point persistence check with 3-point majority persistence, recency-weighted baselines, and IQR-overlap rejection. These changes reduce false boundary detections from transient noise and improve L1/L2 TLB classification accuracy.
  - **L2 detection uses offset baseline and specific guard**: L2 scanning now starts 2 points past the L1 boundary (instead of at the L1 boundary index) and uses a locality guard of `max(tlb_guard, L1_boundary_locality)`, preventing L1 transition noise from contaminating the L2 baseline.
  - **Last-point strong-step compensation**: Final sweep points with very large steps (>=8 ns or >=25%) now get effective persistence, preventing massive last-point steps from being downgraded to Low confidence.

### Added
  - **`-benchmark` CLI flag**: New explicit mode flag to run the standard memory benchmark. Required for standard, `-only-bandwidth`, and `-only-latency` modes. Mutually exclusive with `-patterns`. When omitted (and no other mode flag is set), the program prints help and exits.
  - **Mutual exclusion validation**: Added runtime check that rejects `-benchmark` and `-patterns` together with a clear error message.
  - **New error message `error_mutually_exclusive_modes()`**: Centralized mutual-exclusion error string in the Messages system.
  - **IQR-overlap rejection in TLB boundary detection**: When raw per-point loop latencies are available, the detector compares baseline Q3 with candidate Q1 and rejects boundaries where the step falls within measurement noise overlap.
  - **Multi-point persistence window**: Boundary persistence is now evaluated over a 3-point future window using majority rule (2 of 3), replacing the previous single-point check.
  - **New test cases for improved TLB detection**: Added `DetectBoundaryMultiPointPersistenceSurvivesNoiseDip`, `DetectBoundaryRejectsNoisyStepByIQR`, `DetectBoundaryAcceptsClearStepWithIQR`, and `DetectBoundaryLastPointStrongStepGetsMediumConfidence` tests.
  - **New tests for `-benchmark` flag**: Added `ConfigTest.ParseBenchmarkFlag`, `ConfigTest.ParseBenchmarkWithModifiers`, `ConfigTest.ParsePatternsSetsRunPatterns`, and `ConfigTest.BenchmarkPatternsMutuallyExclusive` tests. Updated existing validation tests to set `run_benchmark = true` where required.
  - **Parameter compatibility matrix**: Added `PARAMETER_MATRIX.md` documenting all CLI flag combinations and their validity.
  - **`-analyze-tlb` sweep progress now shows measured latency**: Each sweep step now prints the measured P50 latency alongside the locality label (e.g., `[1/15] Locality 16 KB — 10.23 ns`), giving real-time per-step feedback during the analysis sweep.
  - **Signal handler test coverage**: Added `MessagesFormattingTest.MsgInterruptedByUser` test verifying interrupt message content and static reference stability.
  - **Test count updated**: Unit test suite now contains 326 tests (was 325).

### Fixed
  - **Compiler warning in buffer overflow checks**: Fixed `-Wimplicit-const-int-float-conversion` warnings in `buffer_calculator.cpp` where `std::numeric_limits<size_t>::max()` was implicitly converted to `double` during L1/L2 buffer size factor division. Overflow checks now use integer arithmetic via `static_cast<size_t>(factor)`.
  - **Test correctness and cleanup**: Reviewed all 17 test files (~140 test cases) for correctness and necessity. Fixed 7 `PatternValidationTest` cases that claimed to test specific buffer-size boundaries but all used identical `buffer_size=512` without varying the boundary. Tests now use correct buffer sizes targeting the effective stride boundary (`stride + PATTERN_ACCESS_SIZE_BYTES`), matching each test name to actual behavior. Removed duplicate `AllPatternTypesComplete` test (identical to `RunPatternBenchmarksMinimalIntegration`). Removed 3 trivial struct-default tests (`StatisticsInitialization`, `BenchmarkResultsDefaults`, `StatisticsStructure`) that only tested C++ language behavior. Fixed stale comments claiming L1/L2 buffer size factors are 75%/10% when constants are 100%. Removed redundant `MAP_FAILED` assertions from `MemoryManagerTest` (allocator returns valid pointer or `nullptr`, never `MAP_FAILED`). Net result: 326/326 unit tests pass.
  - **DRY cleanup in `main.cpp`**: Removed 54-line duplicated pattern results reconstruction block (two identical 24-field copy-and-assign sections for single-loop vs multi-loop display). Replaced with `extract_pattern_results_at()` helper in `src/pattern_benchmark/pattern_statistics_manager.cpp` that takes a `PatternStatistics` and an index, returning a populated `PatternResults`. The two call sites now differ only in the index parameter (`0` vs `last_idx`). Added bounds clamping and empty-vector guard.
  - **Graceful Ctrl+C shutdown**: Added signal handling infrastructure so that pressing Ctrl+C during a long benchmark run (`-count`, `-loops`) stops the program between test phases or between loops instead of killing it mid-flight. Worker threads inherit a blocked SIGINT/SIGTERM mask so only the main thread handles interruption. The main thread checks for pending signals via `sigpending()` between test phases in `run_single_benchmark_loop()`, between individual pattern types in `run_pattern_benchmarks()`, and between loops in `run_all_benchmarks()` / `run_all_pattern_benchmarks()`. On interrupt, partial results from completed phases/loops are printed with an "Interrupted by user. Partial results shown." message, then the program exits cleanly with `EXIT_SUCCESS`. New module `src/core/signal/` with `signal_handler.h` and `signal_handler.cpp`.

## [0.54.0] - 2026-03-19

Changes in benchmark ASM kernels.
From this version onwards bandwidth results are not compatible against older(<0.54.0) version results.
Latency kernels unchanged.

### Changed
  - Main change: split pattern ASM kernels into separate files for each case (main-memory, cache, forward, reverse, strided, random).
  - Some kernels currently behave the same, but they are intentionally kept separate to make future tuning easier.
  - Tuned cache ASM kernels with pointer+remaining loop state and bit-test based tail handling.
  - Pattern strided benchmarks now scale effective iterations so each stride variant targets at least `256 MB` of touched data (for more stable results on small buffers).
  - Added `PATTERN_STRIDED_MIN_TOUCHED_BYTES` constant (`256 * 1024 * 1024`) for strided pattern iteration scaling.
  - Simplified and improved inline comments in cache ASM kernels:
    - `src/asm/memory_write_cache.s`
    - `src/asm/memory_read_cache.s`
    - `src/asm/memory_copy_cache.s`
  - Added clearer ABI/register-preservation notes, tail-bit (`tbz`) mapping notes, and short control-flow maps for easier future tuning.

## [0.53.9] - 2026-03-18

### Changed
  - **Centralized user-facing message strings**: Moved three remaining hardcoded user-facing strings to the Messages system:
    - Timer creation failure error (`main.cpp:95`) now uses `Messages::error_timer_creation_failed()`
    - JSON output success message (`file_writer.cpp:143`) now uses `Messages::msg_results_saved_to()`
    - Pattern benchmark loop progress (`pattern_statistics_manager.cpp:134`) now uses `Messages::msg_pattern_benchmark_loop_completed()`
  - **Test coverage for new message functions**: Added test cases for all three new message functions in `tests/test_messages.cpp`.
  - **DRY cleanup across benchmarks, warmup, and tests**: Extracted shared helpers to remove duplicated latency, warmup, pattern, and test setup code.

## [0.53.8] - 2026-03-14

### Added
  - **Configurable latency chain-construction policies (`-latency-chain-mode`)**: Added selectable pointer-chain modes for latency paths and standalone TLB analysis: `auto` (default), `global-random`, `random-box`, `same-random-in-box`, and `diff-random-in-box`.
  - **Latency chain mode surfaced in outputs**: Configuration output now prints the effective latency chain mode, and benchmark JSON now includes `configuration.latency_chain_mode`.

### Changed
  - **Standard benchmark memory lifecycle moved to phase-local allocation**: Standard mode now allocates and initializes buffers immediately before each benchmark phase (main bandwidth, cache bandwidth, cache latency, main latency) and releases them after the phase instead of keeping all mode buffers resident for the full run.
  - **Memory estimate now reports peak concurrent footprint**: Configuration output/help text now describes the memory requirement as peak concurrent allocation for the active mode/phase model.
  - **Validation defaults aligned with phased execution**: Main-buffer cap logic now validates against phased peak needs (for example, 2x main buffer during copy bandwidth, 1x in latency-only main path).
  - **Latency-chain validation and `-analyze-tlb` option contract extended**: Box-based chain modes now require non-zero `-latency-tlb-locality-kb`, and standalone TLB mode now allows optional `-latency-chain-mode <mode>` in addition to `-output` and `-latency-stride-bytes`.
  - **Documentation updated for chain modes**: Updated `README.md` and `MANUAL.md` to document latency-chain modes, examples, and troubleshooting guidance.

### Fixed
  - **Over-reservation for standard benchmark runs**: Large `-buffersize` runs no longer reserve all standard-mode buffers up-front when only one phase is active at a time.

## [0.53.7] - 2026-03-13

### Added
  - **Schema contract tests for JSON exports**: Added `tests/test_json_schema.cpp` coverage to verify mode tagging, canonical latency sample container shape, and shared-key consistency across benchmark, pattern, TLB-analysis, and core-to-core JSON exporters.

### Changed
  - **Unified JSON mode tagging across exporters**: Standard benchmark and pattern exports now include `configuration.mode` (`benchmark` / `patterns`), and standalone exporters use the same shared key convention (`mode`) for `analyze_tlb` and `analyze_core2core`.
  - **Canonicalized latency sample JSON structure**: Latency sample payloads now use `samples_ns.values` with optional `samples_ns.statistics` (legacy `samples_statistics` field removed).
  - **Aligned TLB-analysis configuration metadata with shared JSON keys**: Standalone TLB analysis JSON now includes `performance_cores` and `efficiency_cores` in `configuration` for parity with other exporters.
  - **Omitted empty result sections instead of emitting nulls**: Standard and pattern JSON writers now skip absent payload sections rather than serializing `null` blocks.

### Fixed
  - **Documentation/script schema drift after sample-structure normalization**: Updated docs and script examples to read `samples_ns.statistics` consistently (`README.md`, `MANUAL.md`, `TECHNICAL_SPECIFICATION.md`, and latency helper scripts).

## [0.53.6] - 2026-03-13

### Added
  - **Standalone core-to-core latency analysis mode (`-analyze-core2core`)**: Added a dedicated two-thread cache-line handoff benchmark mode that runs outside standard benchmark orchestration and supports optional `-output <file>`, `-count <count>`, and `-latency-samples <count>`.
  - **Core-to-core scenario reporting with scheduler hints**: New mode executes `no_affinity_hint`, `same_affinity_tag`, and `different_affinity_tags` scenarios, reports round-trip latency, one-way estimate, sample distribution statistics (P50/P90/P95/P99/stddev/min/max), and per-thread QoS/affinity hint status.
  - **Core-to-core JSON export**: Added mode-specific JSON payload under `core_to_core_latency` including loop values, sample distributions, computed statistics, and thread-hint application results.

### Changed
  - **CLI help text extended for standalone core-to-core mode**: `-h/--help` now documents `-analyze-core2core` and its allowed option set.
  - **Core-to-core handoff loop uses dedicated ARM64 assembly kernels**: Standalone `-analyze-core2core` now executes initiator/responder token ping-pong rounds through dedicated assembly routines, while keeping the existing mode interface, reporting, and JSON output structure.
  - **Refactored standalone TLB analysis module into smaller units**: Split previous `src/benchmark/analysis.cpp` into focused files: `src/benchmark/tlb_analysis.cpp` (orchestration), `src/benchmark/tlb_boundary_detector.cpp` (boundary detection and confidence logic), and `src/benchmark/tlb_analysis_json.cpp` (JSON serialization).
  - **Renamed TLB analysis interface/header**: Renamed `src/benchmark/analysis.h` to `src/benchmark/tlb_analysis.h` and updated includes/references accordingly (`main.cpp`, tests, and docs).
  - **Build wiring updated for new TLB analysis files**: Updated benchmark source list in `Makefile` to compile/link the new `tlb_analysis*` and `tlb_boundary_detector` units.

## [0.53.5] - 2026-03-12

### Added
  - **Aggregate statistics for automatic DRAM TLB breakdown metrics**: When auto TLB comparison is active (regular mode without explicitly setting `-latency-tlb-locality-kb`), end-of-run statistics now include full sections for `TLB Hit Latency (ns)`, `TLB Miss Latency (ns)`, and `Estimated Page-Walk Penalty (ns)` with Average/P50/P90/P95/P99/Stddev/Min/Max.
  - **JSON export for automatic DRAM TLB breakdown metrics**: Standard benchmark JSON now includes `main_memory.latency.auto_tlb_breakdown` with per-loop `values` (and multi-loop `statistics`) for `tlb_hit_ns`, `tlb_miss_ns`, and `page_walk_penalty_ns`.

### Changed
  - **Loop aggregation plumbing extended for auto TLB metrics**: Benchmark statistics collection now persists per-loop auto TLB hit/miss/penalty values so console summary statistics and JSON output remain consistent with per-loop console results.

## [0.53.4] - 2026-03-12

### Added
  - **Automatic DRAM TLB breakdown in regular benchmark mode**: When `-latency-tlb-locality-kb` is not explicitly set by the user, main-memory latency output now includes additional lines for `TLB hit latency` (16 KB locality), `TLB miss latency` (global random locality, `0`), and an `Estimated page-walk penalty` (`miss - hit`).
  - **Result plumbing for per-loop TLB breakdown metrics**: Added loop-level result fields for auto TLB hit/miss/page-walk values so they can be emitted in standard results output.

### Changed
  - **Main-memory latency execution path now performs an auto comparative pass**: In auto mode, the regular DRAM latency path keeps the default 16 KB locality measurement and adds a second global-random pass for miss-biased timing.
  - **Main-memory latency report now restores default locality chain after auto miss pass**: The latency chain is rebuilt back to configured/default locality after the global-random measurement so subsequent loops keep expected baseline behavior.

## [0.53.3] - 2026-03-12

### Added
  - **`-analyze-tlb` JSON export support via `-output <file>`**: Standalone TLB analysis mode now supports optional JSON output for verification workflows. Export includes full sweep locality points, raw per-loop latencies, per-point P50 values, inferred L1/L2 boundaries (with confidence and inferred entries), guard parameters, and page-walk penalty details.
  - **TLB analysis whitepaper**: Added `TLB_ANALYSIS_WHITEPAPER.md` documenting standalone TLB-analysis methodology, guard/boundary logic, confidence classification, and JSON output verification structure.
  - **`-analyze-tlb` optional argument support**: Added support for optional `-output <file>` and optional `-latency-stride-bytes <bytes>` with `-analyze-tlb`, while keeping other options disallowed in this mode.
  - **`-analyze-tlb` configurable stride source**: Added usage of configured `-latency-stride-bytes` in standalone TLB analysis (defaulting to the same stride default as standard latency mode).
  - **Stride-aware TLB sweep and page-walk baseline**: Added effective sweep start at `max(16KB, 2*stride)` (inserting that point when needed) to avoid invalid pointer-chain locality windows for large stride values. Page-walk penalty baseline now follows the same effective first sweep locality.

## [0.53.2] - 2026-03-12

### Changed
  - **Latency chain sizing now follows the configured stride**: Main/cache latency buffer sizing and pointer-chain setup now use the active `latency_stride_bytes` value instead of a fixed internal stride constant, keeping chain geometry and access-count calculations consistent when stride is customized.
  - **Help text `-cache-size` range now dynamically sourced from constants**: Updated `src/output/console/messages/program_messages.cpp` to generate the `-cache-size` range bounds from `Constants::MIN_CACHE_SIZE_KB` and `Constants::MAX_CACHE_SIZE_KB` instead of hardcoding values. This ensures help output (`-h`) and parser/validation limits stay automatically synchronized and prevents future drift.
  - Default Stride changed from 134 to 64.

### Fixed
  - **Help text showed stale 524288 KB max for `-cache-size` while parser allowed 1048576 KB**: The hardcoded max in help text generation is now replaced by a reference to the runtime constant, eliminating the drift and preventing regression.

### Added
  - **Configurable latency pointer-chase stride (`-latency-stride-bytes`)**: Added a new CLI option to control pointer-chain stride in bytes (default `136`). The value must be `> 0`, pointer-size aligned, and compatible with cache/locality constraints.
  - **Latency chain diagnostics in JSON output**: Added optional `chain_diagnostics` blocks for latency results (main/cache) with `pointer_count`, `unique_pages_touched`, `page_size_bytes`, and `stride_bytes` to support page-touch and TLB-vs-cache analysis.
  - **Coverage for stride parsing/validation and diagnostics**: Added targeted tests for stride defaults/parsing/validation messaging and latency-chain diagnostics serialization paths.
  - **Regression test for `-cache-size` help bounds**: Added check in `tests/test_messages.cpp` to verify that `UsageOptions` message includes both `MIN_CACHE_SIZE_KB` and `MAX_CACHE_SIZE_KB` constants in the cache-size option line.
  - **Standalone TLB analysis mode (`-analyze-tlb`)**: Added a dedicated mode that must be used alone, allocates a fallback analysis buffer (`1024 MB`, `512 MB`, then `256 MB`), sweeps TLB-locality windows (`16 KB` to `256 MB`) with fixed `64B` stride over 30 loops per point, and reports inferred L1/L2 TLB boundaries and confidence. Page-table-walk penalty is reported separately as `P50(512 MB) - P50(16 KB)` when analysis buffer size is at least `512 MB`.

## [0.53.1] - 2026-03-09

### Added
  - Two benchmark json files from Mac Mini M4 24GB machine.

### Changed
  - Benchmarks now default to 100% use of detected L1/L2 cache sizes.

## [0.53.0] - 2026-03-08

### Added
- **Selective latency-target execution in `-only-latency` mode**: You can now disable one latency path at a time:
  - `-buffersize 0` disables main memory latency
  - `-cache-size 0` disables cache latency
  Disabled latency targets are also skipped in allocation and execution paths.
- **TLB-locality mode for latency pointer-chase setup**: Added `-latency-tlb-locality-kb <size_kb>` to build latency chains with randomized access inside locality windows (instead of fully global randomization), helping reduce TLB-refill contamination when analyzing cache-level latency behavior.

### Changed
- **Clear zero-value rules for latency-only mode**: `-buffersize 0` and `-cache-size 0` are valid only with `-only-latency`; using both as zero at the same time is rejected as an invalid no-target configuration.
- **Cleaner latency-only output and docs**: Help/docs now describe zero-disable behavior, and console output omits disabled latency sections while showing a clear cache-disabled status when applicable.
- **More accurate total allocation reporting**: Displayed total allocation now reflects active benchmark mode and enabled buffers.
- **Strict validation and defaults for TLB-locality option**: `-latency-tlb-locality-kb` now defaults to `16` (KB); setting `0` explicitly disables locality mode. Non-zero values must be exact multiples of the system page size, and configuration/JSON output include explicit TLB-locality mode and size fields.

### Fixed
- **Main latency disable path in config validation**: `-only-latency -buffersize 0` no longer gets reset to default buffer size.
- **Custom cache zero handling in buffer sizing**: `-only-latency -cache-size 0` no longer rounds up to a minimum custom cache buffer.
- **Disabled-target statistics noise**: Statistics and loop output no longer show empty or irrelevant latency blocks for disabled targets.

## [0.52.9] - 2026-03-08

### Added
- **Extended `-patterns` strided coverage for page-size analysis**: Added two new strided pattern measurements to complement existing 64B and 4096B tests:
  - `strided_16384` (16 KB stride; Apple Silicon page-size candidate)
  - `strided_2mb` (2 MB stride; superpage-scale stride candidate)
  These are now executed, aggregated, and reported in both console and JSON outputs.

### Changed
- **Pattern output and stats now include new stride variants**: Console pattern results/statistics and JSON pattern payloads now include `strided_16384` and `strided_2mb` fields alongside existing pattern metrics.

### Fixed
- **Pattern strided skip behavior messaging**: Removed noisy error-style prints for expected "buffer too small for this stride" skip paths in pattern execution, while preserving graceful skip behavior and zero-valued results when a stride cannot be run.

## [0.52.8] - 2026-03-07

### Fixed
- **Zero-access latency chase safety**: Fixed `memory_latency_chase_asm` to return immediately when `count == 0`, preventing an unnecessary dereference when no pointer-chasing accesses are requested.
- **Unsigned loop termination in latency chase**: Fixed loop branch conditions in `memory_latency_chase_asm` to use counter-based `b.ne` termination, ensuring correct behavior for full `size_t` ranges.
- **Latency measurement overhead in pointer chase kernel**: Removed pre-touch and barrier instructions (`ldr` preload, `dsb/isb`, and `dmb` fences) from `memory_latency_chase_asm` to avoid adding non-chase overhead to latency measurements.
- **`size_t`-safe branch/cleanup fixes across ARM64 bandwidth kernels**: Unified loop/cleanup/byte-tail control flow in forward, reverse, strided, and random read/write/copy kernels to use unsigned or zero/non-zero termination semantics (`b.hs`/`b.lo`/`b.ls`, `cbz`, `b.ne`), and fixed reverse cleanup exit direction plus reverse copy byte-tail pointer initialization for correct full-range behavior.
- **Mode-aware memory cap validation for `-only-bandwidth` / `-only-latency` / `-patterns`**: Updated `validate_config()` to compute per-buffer limits using the active main-buffer count (1/2/3) instead of always dividing by 3, preventing unnecessary buffer-size capping in reduced-buffer modes while keeping total-memory safeguards intact.
- **Main-buffer total-memory overflow guard in allocator**: Added missing checked-add overflow validation when including the main latency buffer in `allocate_all_buffers()` total-memory accounting, and added a targeted unit test to lock in the overflow failure path.

## [0.52.7] - 2026-01-05

### Added
- **macOS version to JSON output**: JSON output files now include macOS version in the configuration section, example "macos_version": "26.2".

## [0.52.6] - 2026-01-04

### Fixed
- **Pattern benchmarks ignoring `-threads` parameter**: Fixed issue where pattern benchmarks (forward, reverse, strided, and random access patterns) were running single-threaded even when the `-threads` parameter was specified.

## [0.52.5] - 2026-01-04

Summary: Fixes cache warmup to honor `num_threads` and adds null/size guards.

### Fixed
- **Cache warmup ignoring num_threads parameter**: Fixed issue where cache warmup functions (`warmup_cache_read`, `warmup_cache_write`, `warmup_cache_copy`) accepted a `num_threads` parameter but always ran single-threaded, ignoring the parameter.
- **Missing null buffer guards in cache warmup functions**: Added null buffer and size checks to cache warmup functions (`warmup_cache_read`, `warmup_cache_write`, `warmup_cache_copy`) to prevent null pointer dereferencing. The functions now validate buffers before passing them to `warmup_parallel()`, matching the defensive programming pattern used in `warmup_latency()`.

## [0.52.4] - 2026-01-02

### Added
- **Technical Specification document**: Added  [TECHNICAL_SPECIFICATION.md](documents/TECHNICAL_SPECIFICATION.md) documenting system architecture, memory management, low-level ARM64 assembly implementation, benchmark execution flow, system integration, and technical specifications with links to relevant source files and directories.

### Changed
- **Refactored configuration module**: Split `src/core/config/config.cpp`:
  - `src/core/config/argument_parser.cpp` - Command-line argument parsing logic
  - `src/core/config/config_validator.cpp` - Configuration validation logic
  - `src/core/config/buffer_calculator.cpp` - Buffer size and access count calculations
- **Refactored buffer management module**: Split `src/core/memory/buffer_manager.cpp`:
  - `src/core/memory/buffer_allocator.cpp` - Memory allocation logic with validation and overflow checks
  - `src/core/memory/buffer_initializer.cpp` - Buffer initialization and latency chain setup
  - `buffer_manager.h` remains as the main interface, including both new headers for backward compatibility
- **Refactored benchmark runner module**: Split `src/benchmark/benchmark_runner.cpp`:
  - `src/benchmark/benchmark_executor.cpp` - Single benchmark loop execution (`run_single_benchmark_loop`)
  - `src/benchmark/benchmark_statistics_collector.cpp` - Statistics collection and aggregation (`initialize_statistics`, `collect_loop_results`)
  - `benchmark_runner.cpp` simplified to orchestration only (~73 lines), using the new modules for execution and statistics collection
- **Refactored pattern benchmark execution module**: Split `src/pattern_benchmark/execution.cpp`:
  - `src/pattern_benchmark/pattern_coordinator.cpp` - High-level pattern coordination (`run_pattern_benchmarks`) orchestrating different pattern types (forward, reverse, strided, random)
  - `src/pattern_benchmark/pattern_statistics_manager.cpp` - Loop management and statistics collection (`run_all_pattern_benchmarks`) handling result aggregation across multiple loops
- **Standardized JSON output structure**: All JSON output files now follow a consistent field ordering across all benchmark types (latency/bandwidth and pattern benchmarks).
- **Increased maximum cache size limit**: Raised `MAX_CACHE_SIZE_KB` from 512 MB to 1 GB to support larger memory working sets and to help identify bandwidth and latency changes when moving beyond on-chip cache regions into main memory.
- **README.md documentation**: Replaced detailed technical implementation section with a concise reference to the new Technical Specification document, reducing duplication and centralizing technical documentation.

### Fixed
- **Mach host port leak**: Fixed memory leak in `get_available_memory_mb()` where Mach host port acquired via `mach_host_self()` was never deallocated.
- **Unnecessary cache buffer allocation for pattern-only runs**: Fixed issue where pattern benchmarks (`-patterns` flag) were allocating and initializing cache buffers (L1/L2/custom latency and bandwidth) even though pattern benchmarks only use src/dst buffers.
- **Missing total memory guard**: Fixed issue where total memory requirement calculation did not validate against the 80% availability limit calculated in `validate_config()`.
- **JSON save logic inversion**: Fixed inverted logic in standard benchmark JSON save path (`main.cpp`) that caused the program to exit with failure (`EXIT_FAILURE`) when JSON output was successfully saved.
- **Division by zero in warmup_parallel**: Fixed bug in `warmup_parallel()` where `chunk_base_size` and `chunk_remainder` were computed before validating `num_threads`, causing division by zero and undefined behavior when `num_threads` is 0 or negative. 
- **Volatile write optimization in latency warmup**: Fixed issue in `warmup_latency()` where `buf[offset] = buf[offset];` on a non-volatile pointer could be optimized away by the compiler as a no-op, preventing write permissions from being faulted in.
- **Negative pointer difference in warmup offset calculation**: Fixed bug in `warmup_parallel()` where rounding `chunk_end` down to cache line boundary could result in `aligned_end_ptr` being before `buffer` when `chunk_end` was within the first cache line. The negative pointer difference would wrap to a huge `size_t` value, causing the next iteration to access memory far beyond the buffer.
- **Incomplete buffer coverage in warmup**: Fixed issue where unaligned prefix bytes between `buffer` and the first cache-line boundary were never touched during warmup, leaving those regions cold. 
- **Alignment gaps creating cold regions in warmup**: Fixed bug where bytes between `unaligned_start` and `chunk_start` (up to 63 bytes per thread) were never touched, creating unwarmed gaps throughout the buffer, especially with high thread counts or small chunks.
- **Tiny buffers completely skipped in warmup**: Fixed issue where buffers smaller than the cache line alignment gap (e.g., < 64 bytes) were completely skipped during warmup when `prefix_size >= effective_size`.
- **Small chunks completely skipped in warmup**: Fixed bug where chunks smaller than the alignment offset (`original_chunk_size <= alignment_offset`) were completely skipped without any processing, creating unwarmed "holes" in the buffer. 
- **Copy bandwidth underreported in pattern benchmarks**: Fixed issue where forward, reverse, and random copy operations in pattern benchmarks (`execution_patterns.cpp`) were underreported by 2x because they didn't account for copy operations moving data twice (read from source + write to destination).

## [0.52.2] - 2025-12-31

### Added
- **Selective test execution parameters**: Added `-only-bandwidth` and `-only-latency` parameters to allow running only specific test types:
  - `-only-bandwidth`: Runs only bandwidth tests (read/write/copy for main memory and cache), skipping all latency tests. 
  - `-only-latency`: Runs only latency tests (main memory and cache latency), skipping all bandwidth tests. 

### Fixed
- **Pattern benchmark memory allocation**: Fixed issue where pattern benchmarks (`-patterns` flag) were allocating 3x buffer size (src + dst + lat) when they only need 2x (src + dst). Pattern benchmarks are bandwidth-only tests and do not use the latency buffer, so the latency buffer allocation and initialization are now skipped when pattern benchmarks are enabled. The total allocation size display now correctly shows 2x instead of 3x for pattern benchmarks.

## [0.52.1] - 2025-12-30

### Added
- **Test coverage for memory allocation failures**: Added tests to verify error handling when memory allocation fails, including tests for zero-size buffers and allocation cleanup on failure.
- **Test coverage for buffer size edge cases**: Added tests for buffer size boundary conditions, including buffers smaller than stride, equal to stride, and minimum valid sizes for latency chain setup.

### Fixed
- **Strided access pattern benchmark accuracy**: Fixed bug in strided access pattern benchmarks where loops terminated incorrectly, causing unreliable and incorrect results.
- **Optimized reverse read byte loop**: Improved efficiency of byte cleanup loop in `memory_read_reverse.s`.
- **Standard deviation calculation consistency**: Fixed bug where console output used population standard deviation (÷n) while JSON output used sample standard deviation (÷n-1), causing 5-22% difference in reported stddev values. Console and JSON outputs now show identical stddev values using the statistically correct sample standard deviation formula.
- **Centralized latency precision**: Replaced ~36 hardcoded precision values across output formatting code with a single `LATENCY_PRECISION` constant for easier maintenance and consistency.
- **Better error messages**: Error messages for invalid parameters now show the actual invalid value and valid ranges (e.g., "iterations invalid (must be between 1 and 2147483647, got -5)").
- **Timer reliability**: Timer initialization no longer causes the program to exit unexpectedly. Errors are now reported gracefully with clear messages.
- **Consistent warning format**: All warning messages now use a centralized prefix system for consistent formatting throughout the application.
- **Test reliability**: Removed arbitrary test limits (10000 GB/s bandwidth and 1ms latency) that could cause false test failures on different hardware configurations. Tests now validate that results are positive and valid without overly restrictive upper bounds.

### Changed
- **Version numbering system**: Transitioned from simple incrementing version numbers (0.52, 0.53...) to semantic versioning format (0.52.1, 0.52.2...) to prevent the version number from growing too rapidly with small fixes and patches. The version is now stored as a string literal instead of a float, supporting proper semantic versioning with patch-level increments.
- **Test organization**: Separated integration tests from unit tests using Google Test filters. Tests that perform actual system operations (benchmark execution) are now marked as integration tests and can be run separately. The Makefile now provides three test targets: `make test` (unit tests only, faster), `make test-integration` (integration tests only), and `make test-all` (all tests). This improves test independence and allows faster unit test runs during development.

## [0.52] - 2025-12-29

### Fixed
- **Pattern benchmarks now respect loop count**: Fixed pattern benchmarks to properly respect the `-count` parameter. Pattern benchmarks now run the specified number of loops and collect aggregated statistics (average, min, max, median/P50, P90, P95, P99, stddev) across all loops.
- **Improved measurement accuracy**: Fixed issues with small buffer sizes and edge cases that could produce misleading results.
- **Better error handling**: Enhanced error reporting throughout the application.
- **Timer reliability**: Fixed timer issues that could cause crashes or incorrect measurements on long-running benchmarks or edge cases.
- **Bandwidth calculation fixes**: Fixed copy bandwidth calculation that was reporting inflated values.
- **Multi-threading improvements**: Fixed thread synchronization issues that could cause incomplete benchmark coverage or incorrect results when using multiple threads.
- **Memory safety**: Added comprehensive validation to prevent buffer overruns and memory allocation issues, especially when working with large memory regions or near buffer boundaries.

## [0.51] - 2025-12-27

### Added
- **Thread count control (`-threads` parameter)**: Added `-threads <count>` command-line parameter to allow users to specify the number of threads used for benchmarks. The parameter applies to all non-latency benchmarks. If the specified value exceeds the available CPU cores, it is automatically capped to the maximum number of cores. If not specified, the default behavior uses the detected CPU core count. This provides fine-grained control over benchmark parallelism for testing different thread configurations.
- **Example scripts**: Added script-examples folder containing example bash and Python scripts to automate benchmark execution and result analysis.

## [0.50] - 2025-12-21

### Added
- **Non-cacheable memory hints (`-non-cacheable` flag)**: Added support for applying hints to discourage aggressive memory caching during benchmarks. This provides hints to the memory system but does not provide true non-cacheable memory on macOS. The feature applies hints to source buffers (for read/copy operations) and destination buffers (for write/copy operations) when enabled. If hints cannot be applied, a warning is shown but the benchmark continues.
- **Improved warmup accuracy**: Enhanced warmup functions to better match the actual access patterns being tested, providing more accurate benchmark results. Warmup now adapts to the test type (strided, random, or sequential) and uses intelligent size limits to prevent excessive warmup time on very large buffers.
- **Better error messages**: Added validation and clearer error messages for invalid stride values and random access patterns.

### Changed
- **Faster warmup on large buffers**: Optimized warmup to use less time on very large buffers while still ensuring accurate results.
- **Improved error reporting**: All error messages now use consistent formatting and provide clearer information about what went wrong.

## [0.49] - 2025-12-20

### Added
- **Pattern benchmarks (`-patterns` parameter)**: Added new memory access pattern benchmarking to measure performance across different access patterns:
  - **Sequential Forward**: Baseline sequential access pattern (forward direction)
  - **Sequential Reverse**: Sequential access in reverse order (backwards)
  - **Strided (Cache Line - 64B)**: Strided access with 64-byte stride (cache line size)
  - **Strided (Page - 4096B)**: Strided access with 4096-byte stride (page size)
  - **Random Uniform**: Completely random access pattern (worst case for prefetch)
  - Each pattern measures read, write, and copy bandwidth
  - Results include percentage differences from sequential forward baseline
  - Pattern Efficiency Analysis provides insights into:
    - Sequential coherence (reverse vs forward performance)
    - Prefetcher effectiveness (strided 64B vs sequential)
    - Cache thrashing potential (strided 4096B performance)
    - TLB pressure (random vs strided access)
  - When `-patterns` is used, only pattern benchmarks are executed (standard bandwidth/latency tests are skipped)

### Fixed
- **Cache latency display bug**: Fixed cache latency tests displaying "inf ns" instead of valid latency values. Tests now show "N/A ns" when values are invalid, providing clearer error indication.

## [0.48] - 2025-12-20

### Added
- **JSON output support**: Added `-output <file>` parameter to save benchmark results to JSON format. Results include configuration, all benchmark metrics (bandwidth and latency for main memory and cache levels), per-loop values, aggregated statistics (average, min, max, median, P90, P95, P99, stddev), and execution timestamp. The output file path can be relative or absolute, and parent directories are automatically created if needed.

### Fixed
- **Timing display bug**: Fixed main memory bandwidth test times displaying as "0.000 s" for very fast tests. Times now display with sufficient precision to show accurate values.
- **Buffer safety**: Fixed potential buffer overflow issue in memory management code.

## [0.47] - 2025-12-15

### Added
- **Enhanced statistics**: Added percentile statistics (P50/median, P90, P95, P99) and standard deviation for all metrics:
  - Main memory bandwidth (read, write, copy)
  - Cache bandwidth (L1, L2, Custom - read, write, copy)
  - Cache latency (L1, L2, Custom)
  - Main memory latency
- **Configurable latency sampling**: Added `-latency-samples <count>` parameter (default: 1000) to control the number of samples collected per latency test for more accurate percentile calculations.
- **Improved statistics display**: Statistics output now clearly shows when percentiles are calculated from full sample distributions vs. loop averages, including sample count information.

## [0.46] - 2025-12-14

### Added
- Testing section added to README.md

### Changed
- **Help text accuracy**: Help output now dynamically shows the correct default values, ensuring help text stays synchronized with actual defaults.
- **License information**: Added full GPL v3 license text including warranty disclaimer to both help output (`-h`/`--help`) and normal program execution output.

## [0.45] - 2025-12-13

### Added
- **Unit test suite**: Added comprehensive unit tests to improve code quality and reliability.

### Changed
- **Performance improvements**: Optimized benchmark execution for better performance and accuracy.
- **Improved warmup accuracy**: Enhanced warmup procedures to better prepare memory state before measurements.

## [0.44] - 2025-12-13

### Changed
- **Performance improvements**: Optimized read benchmark to reduce contention and improve performance.
- **More accurate latency measurements**: Improved latency warmup to provide more accurate "cold-ish" latency measurements, especially with small buffers or buffers near cache boundaries.

## [0.43] - 2025-12-12

### Added
- **Custom cache size parameter**: Added ability to set custom cache testing size in KB.

### Changed
- **Improved output organization**: Main memory latency results are now printed after main memory bandwidth results and before cache results for better readability.

## [0.42] - 2025-12-12

### Changed
- **Better L2 cache testing**: L2 cache test buffer size adjusted to 10% of reported L2 size (targets ~1–2 MB on detected 16MB) to better match observed cache behavior.

## [0.41] - 2025-12-11

### Added
- **Cache latency testing**: Added L1 and L2 cache latency testing using pointer chasing methodology.
- **Cache bandwidth testing**: Added L1 and L2 cache bandwidth testing (read, write, copy) using cache-sized buffers.
- **Cache statistics**: Cache latency and bandwidth results now include statistics (average, min, max) across multiple loops.
- **Simplified output**: Replaced verbose progress messages with a lightweight spinner indicator that shows test execution status without cluttering the output.

## [0.4] - 2025-12-10

### Fixed
- **Critical bug fix**: Fixed register corruption issue that could cause incorrect benchmark results. All memory operations now correctly preserve register state.

### Changed
- **Enhanced help output**: Help output (`-h`/`--help`) now includes author name, email, license, and link to GitHub page.

## [0.39] - 2025-12-07

### Fixed
- **Critical bug fix**: Fixed double accumulation bug in read benchmark that caused incorrect checksum calculation. Read benchmarks now produce accurate results.

### Changed
- **More accurate timing**: Bandwidth timing now excludes thread setup overhead for more accurate measurements.
- **Better cache state consistency**: Latency and bandwidth warmups now run immediately before each test to ensure consistent cache state.

## [0.38] - 2025-12-07

### Fixed
- **Critical bug fix**: Fixed register conflict in read benchmark that caused some data to be excluded from checksum calculation. All data is now properly processed.
