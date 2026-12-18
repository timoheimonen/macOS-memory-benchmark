# macOS Memory Benchmark - Technical Specification

## 1. Scope and Status

This document specifies the current `memory_benchmark` implementation in this repository for macOS Apple Silicon.

It is intentionally implementation-driven and reflects real behavior in code paths under `main.cpp`, `src/core`,
`src/cpu_bandwidth`, `src/cpu_latency`, `src/tlb_analysis`, `src/core_to_core`, `src/pattern_benchmark`, `src/gpu_bandwidth`, `src/llm_memory`,
`src/output`, and `src/asm`.

Primary goals:

- Define runtime architecture and execution flow.
- Define command/config semantics and validation rules.
- Define memory allocation, initialization, and benchmark execution contracts.
- Define output contracts (console and JSON).
- Capture current constraints, known drift, and measurement caveats.

Out of scope (canonical owners):

- Process-level JSON schemas, stream/checkpoint contracts, acceptance predicates, and independent verifiers:
  [API.md](API.md).
- Complete CLI flag tables, exact bounds, per-mode option whitelists, and sweep compatibility:
  [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md).
- Exhaustive repository file inventory: [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).
- Per-mode measurement methodology, mathematical payload/oracle formulas, and schema field catalogs:
  [CPU_BANDWIDTH_WHITEPAPER.md](CPU_BANDWIDTH_WHITEPAPER.md), [LATENCY_WHITEPAPER.md](LATENCY_WHITEPAPER.md),
  [PATTERNS_WHITEPAPER.md](PATTERNS_WHITEPAPER.md), [TLB_ANALYSIS_WHITEPAPER.md](TLB_ANALYSIS_WHITEPAPER.md),
  [CORE_TO_CORE_WHITEPAPER.md](CORE_TO_CORE_WHITEPAPER.md), [GPU_BANDWIDTH_WHITEPAPER.md](GPU_BANDWIDTH_WHITEPAPER.md),
  and [LLM_MEMORY_PROFILE_WHITEPAPER.md](LLM_MEMORY_PROFILE_WHITEPAPER.md).
- Historical behavior from older releases.

## 2. Platform and Build Constraints

- Target OS: macOS.
- Target CPU architecture: ARM64 Apple Silicon.
- Language: C++17 with ARM64 Apple Silicon assembly kernels, two Objective-C++ Metal backends, and one Objective-C++
  environment-capture unit.
- Build: `Makefile` (`clang++`, `as`), with Python 3 required to generate embedded build provenance.
- Test frameworks: GoogleTest (`test_runner`) and Python `unittest` for script examples, the independent LLM
  artifact verifier (`test-llm-verifier`), the independent patterns artifact verifier (`test-patterns-verifier`), the
  independent CPU bandwidth/latency/patterns artifact verifiers (`test-cpu-verifiers`), the independent TLB
  schema-5 artifact verifier (`test-tlb-verifier`), the independent core-to-core schema-3 artifact verifier
  (`test-core2core-verifier`), and the independent GPU bandwidth schema-2 artifact verifier (`test-gpu-verifier`). Objective-C++ test sources
  are compiled with test flags and ARC.
- Build provenance records Git revision/dirty state, compiler, target, SDK, deployment target, and build/link flags.
  Make regenerates the manifest and invalidates objects when these inputs change; unavailable Git metadata remains null.
- Deployment target: macOS 26.0 for production/test sources, assembly, and final links. External static archives must
  not require a newer OS. This is the oldest runtime family exercised by the current repeatable release gate.
- First-party link dependencies: `-framework Metal -framework Foundation`; no new third-party production dependency.
- Objective-C++ sources are auto-discovered and compiled with ARC. Production/test links share one framework list, and
  coverage includes production `.mm` beside `.cpp`.
- GPU MSL is embedded canonical source compiled at runtime as MSL 2.3. The build does not require an offline `.metallib`,
  binary archive, persistent pipeline cache, or the optional Metal Toolchain component.

The tool is designed and tuned for Apple Silicon execution characteristics (cache hierarchy, page behavior, unified
memory, QoS, ARM64 assembly, and Metal compute). GPU mode requires a default Metal device with unified memory and
`supportsFamily(MTLGPUFamilyApple7)`. This is a capability boundary, not a throughput baseline.

## 3. Hardware Limitations

### 3.1 Thermal constraints on fanless systems

Fanless Apple Silicon systems have limited thermal headroom and may enter elevated thermal states during sustained
benchmarking. The transition depends on the device, starting temperature, ambient conditions, background activity, and
workload; this repository does not define a model-specific time-to-throttle or run-count threshold.

Impact:

- Repeated back-to-back benchmark executions may encounter thermal limiting.
- Measurements from throttled runs should not be compared with baseline measurements from thermal-normal conditions.
- For consistent results on fanless systems, allow sufficient idle time between consecutive benchmark runs to permit thermal cool-down.

Recommendation:

- For reliable baseline measurement on fanless systems, run single benchmark iterations with thermal cool-down intervals between runs.
- Use `caffeinate -i -d ./memory_benchmark ...` to prevent system sleep during longer measurement sessions on cooler systems.

## 4. High-Level Runtime Architecture

Main orchestration (`main.cpp`) follows this pipeline:

`select_primary_benchmark_mode` scans all seven primary mode flags (`-B`/`--cpu-bandwidth`, `-L`/`--cpu-latency`,
`-P`/`--patterns`, `-T`/`--analyze-tlb`, `-C`/`--analyze-core2core`, `-G`/`--gpu-bandwidth`, `-M`/`--llm-memory`)
before mode-specific parsing, skipping one opaque value token for every known space-separated value-taking option across
all seven modes and recognizing `--mode=value`, so a command containing multiple primary modes fails deterministically
instead of being routed by the first token and flag-shaped option values (such as `--cpu-bandwidth --buffer-size -G` or
`--cpu-latency --sweep -T`) do not trigger false mode conflicts.
CPU bandwidth uses `CpuBandwidthConfig`; CPU latency uses `CpuLatencyConfig`; Patterns uses `PatternsConfig`; TLB analysis uses `TlbAnalysisConfig`; Core-to-core uses `CoreToCoreLatencyConfig`;
GPU uses `GpuBandwidthConfig`; LLM-memory uses `LlmMemoryConfig`. All seven
modes share the descriptor-driven CLI option scanner and strict decimal parse helpers in `src/core/config/cli_parser.h` / `.cpp`.
Running with no arguments (`argc <= 1`), `--help` without a primary mode, removed legacy flags, or modifier-only invocations
is handled by `handle_no_primary_mode_invocation(argc, argv)` in `src/core/config/mode_selector.cpp` before timer creation or
output-session setup. `main.cpp` is a pure 7-mode router wrapping mode selection in exception boundaries and dispatching
`-B` (`run_cpu_bandwidth_mode`), `-L` (`run_cpu_latency_mode`), `-P` (`run_patterns_mode`), `-T` (`run_tlb_analysis_mode`),
`-C` (`run_core_to_core_latency_mode`), `-G` (`run_gpu_bandwidth_mode`), and `-M` (`run_llm_memory_mode`) directly.

Standalone TLB analysis (`run_tlb_analysis_mode` in `src/tlb_analysis/tlb_analysis.cpp`) follows this pipeline:

1. Parse the exact 9-option whitelist (`parse_tlb_analysis_cli` via `parse_cli_options`), enforce strict decimal bounds
   (`--sweep-max-runs` default `16`, ceiling `2^53 - 1`), and finish isolated `-h`/`--help` (`print_tlb_analysis_help`)
   before OS sysctl queries, cache detection, seed generation, or timer creation.
2. Build `TlbAnalysisConfig` (`build_tlb_analysis_config`) resolving page size, user/generated seed, and full Cartesian
   `--sweep` preflight validation before run `0`.
3. Classify the raw output target (`JsonFilePathPolicy::ResolveAgainstCurrentDirectory`) and install a command-scoped
   `JsonOutputSession` before printing the runtime banner. When `--sweep` is active, dispatch `run_tlb_sweep` through
   `execute_sweep_plan(SweepNestedMode::TlbAnalysis, ...)` in `src/core/sweep/sweep_runner.cpp`.
4. Capture host environment (`capture_host_environment()`) and executable SHA-256 (`capture_binary_sha256()`), build the
   runtime `build_manifest` (`src/core/audit/build_manifest.*`), apply best-effort `QOS_CLASS_USER_INTERACTIVE`, and
   enter `BenchmarkSignalMaskGuard`.
5. Admit and allocate the largest budget-safe `1024/512/256 MiB` buffer (`allocate_tlb_buffer_context` /
   `allocate_buffer_with_evidence`) and attempt best-effort `mlock()` (`lock_tlb_buffer`).
6. Execute cyclic-Latin paired Spread/Packed rounds (`tlb_executor`, `tlb_chain`, `tlb_measurement_scheduler`) across
   `base`, optional `refinement`, optional `validation`, and optional `large-locality` passes, writing atomic pass-boundary
   file checkpoints (`base`, non-empty `refinement`/`validation`) while stdout skips intermediate serialization.
7. Release the buffer context before the terminal snapshot, render the compact console report, emit one schema-5 JSON
   payload (and terminal file checkpoint), restore stdout at scope exit, and return `EXIT_SUCCESS` / `EXIT_FAILURE`.

Memory cleanup is RAII-based through `MmapPtr` custom deleters (`munmap` on scope exit).

CPU Bandwidth (`run_cpu_bandwidth_mode`), CPU Latency (`run_cpu_latency_mode`), and Patterns (`run_patterns_mode`) each follow their own standalone
synchronous pipeline (mirroring LLM's audit and checkpoint discipline):

1. Parse the exact 12-option (`-B`), 16-option (`-L`), or 11-option (`-P`) whitelist via `parse_cli_options`, enforce strict unsigned ranges
   and sweep syntax/conflicts, and handle `-h`/`--help` before OS queries, target-omission/sweep checks, or file I/O.
2. Build `CpuBandwidthConfig` / `CpuLatencyConfig` / `PatternsConfig` (resolving seed, workers, and sweep preflight).
3. Classify the raw output target (`ResolveAgainstCurrentDirectory`) and install a command-scoped `JsonOutputSession`
   before the runtime banner. When `--sweep` is active, dispatch `run_cpu_bandwidth_sweep` / `run_cpu_latency_sweep` / `run_patterns_sweep`
   through `execute_sweep_plan(SweepNestedMode::CpuBandwidth | CpuLatency | Patterns, ...)`.
4. Capture host environment (`capture_host_environment()`) and executable SHA-256 (`capture_binary_sha256()`), build the
   runtime `build_manifest` (`src/core/audit/build_manifest.*`), apply best-effort `QOS_CLASS_USER_INTERACTIVE`, and
   enter `BenchmarkSignalMaskGuard`.
5. Build `CpuBandwidthWorkPlan` / `CpuLatencyWorkPlan` / `PatternsWorkPlan` with strict `memory_budget` preflight (no silent truncation).
   A rejected plan (`valid == false`) ends a direct run with a terminal `status: "failed"` document that schedules
   nothing: `-B` and `-L` publish no per-target entries and no measurement rows, while `-P` keeps all seven pattern
   entries as `unavailable`.
6. Prepare persistent `mprotect(PROT_READ)` source buffers (`-B`, `-P`) or Hamiltonian-prevalidated `mprotect(PROT_READ)`
   pointer chains (`-L`), run excluded calibration and frozen-plan warmups, execute balanced cyclic loops with bounded
   `K=max(1,ceil(count/8))` atomic file checkpoints (`stdout` skips intermediate serialization), render console summary
   and quality warnings, and emit terminal JSON.

Core-to-core keeps its dedicated parser (`-n/--latency-samples 0..INT_MAX`) and configuration. After successful combined
parsing/preflight and human help handling, its command boundary creates the same output session, captures
`build_manifest` (`capture_binary_sha256()`) and `capture_host_environment()`, records `MachTimingSnapshot` (`cpu_raw`)
and `sample_window_delta_ticks[]`, then either collects one schema-3 direct result with bounded `K=max(1,ceil(N/8))`
atomic file checkpoints (`stdout` skips intermediate serialization) or enters the core-to-core sweep runner. Human output
is routed before sweep execution, the runtime banner, and worker threads are created.

GPU mode follows its own synchronous pipeline:

1. Parse and validate the exact GPU option whitelist, derive buffer bytes/seed, and finish human-facing help handling.
2. Classify the raw output target with preserve-raw file semantics (`JsonFilePathPolicy::PreserveRaw`) and create the command-scoped output session.
3. Capture executable SHA-256 (`capture_binary_sha256()`) into `build_manifest`, apply shared best-effort main-thread QoS, and enter `BenchmarkSignalMaskGuard`.
4. Create the pure-C++ `GpuBackend` factory product, initialize the private Metal backend, and capture the initial `environment` snapshot (`capture_host_environment()`).
5. Verify default device, unified memory, Apple7 family, runtime MSL compilation/pipelines, `maxBufferLength`, and
   two-buffer memory budget.
6. Build the loop schedule (three measurement slots per loop) for the admitted run and allocate two private/tracked
   data buffers plus one shared/tracked status buffer for the suite lifetime. The schedule is published only when this
   allocation succeeds; a failed backend initialization in step 4 or a failure in step 5 or 6 ends the run with a
   terminal document that has empty `measurements` and `loop_records`. A backend-factory failure produces no JSON.
7. Resolve excluded automatic calibration or exact explicit work, then freeze read/write/copy plans.
8. Execute cyclic operation tasks. Each logical task is warmup → precondition → one timed command buffer → required
   validation, followed by status/counter/aggregate update and `has_remaining_work`-gated stop checks. For non-empty file
   targets, bounded loop snapshots (`K=max(1,ceil(loop_count/8))`) persist an atomic `"progress"` checkpoint after every
   non-terminal `K`-th fully completed loop; stdout sessions skip intermediate snapshot preparation lazily while
   preserving stop observations.
9. Release Metal resources and record the final allocation/environment snapshot. File sessions perform a single
   post-release `"terminal"` snapshot (unless a prior `"progress"` snapshot already failed; failed checkpoints are terminal
   and not retried); stdout sessions serialize one terminal schema-2 payload at the command boundary after
   console rendering, then return success/failure according to explicit run and output status.

LLM-memory follows its own synchronous pipeline. CPU and Metal decode/prefill are active with contiguous
or deterministic paged KV:

1. Scan the complete standalone whitelist, parsing supplied values and rejecting unknown, duplicate, or missing-value
   input even when help is present. Human help returns after that scan but before required/default/platform work.
2. Require the five common model inputs plus phase-specific decode context or prefill prompt/tile geometry (either via
   direct flags or via compatible repeatable `--sweep` axes); resolve CPU-by-default, decode-by-default,
   contiguous-by-default or explicitly paged layout, CPU requested/detected workers when applicable, explicit or
   automatic work, and one user/generated base seed; enforce IEEE-754 `2^53 - 1` JSON safe-integer bounds; and run
   checked geometry and per-scenario work-limit preflight (for every expanded Cartesian combination when `--sweep` is
   set). Paged layout requires exactly one valid block-token size (direct or swept), while contiguous rejects it.
   Metal rejects explicit workers; both backends support both phases and layouts.
3. Classify the raw output target (resolving relative file targets against the current working directory via
   `JsonFilePathPolicy::ResolveAgainstCurrentDirectory`) and install one command-scoped `JsonOutputSession` before the
   runtime banner. When `--sweep` is active, dispatch `run_llm_memory_sweep`, which prints one runtime banner, enters
   one command-scoped `BenchmarkSignalMaskGuard`, creates one `HighResTimer`, and delegates to
   `execute_sweep_plan(SweepNestedMode::LlmMemory, ...)`. Each nested sweep point runs `run_llm_memory_collect` with
   sweep fields and `output_file` cleared and `collect_json_for_sweep = true`, creating and releasing its own backend
   and resources within the point, and checkpoints the schema-1 sweep envelope atomically after each attempted run (or
   emits one terminal envelope to stdout). Direct commands continue through steps 4–8 below.
4. Request best-effort main-thread QoS, enter `BenchmarkSignalMaskGuard`, and capture CPU/OS/page/cache/available-memory
   plus initial thermal/Low Power Mode evidence.
5. Create the selected pure-C++ `LlmBackend` factory product. Build a preliminary pointer-free logical work plan
   (`prepare_llm_memory_work_plan`). For Metal, initialize the backend here so runtime `maxBufferLength` and Tier-2
   argument-encoder sizing feed preflight execution-plan construction before auxiliary estimation. Ask the backend and
   runner for their exact auxiliary backing, then add the conservative JSON DOM/serialization peak whenever
   `!output_file.empty() || collect_json_for_sweep`. Its checked variable-string term includes component/layout
   identities and all prefill execution/scenario/scope identities. Canonical scenario identities and expected checksums
   are retained once per distinct plan; runtime evidence scales with planned measurements. Admission includes
   canonical-plan storage, expected reconstruction transients, accepted-ID maps, exact-statistics workspaces, and the
   simultaneous DOM/serialization peak. Bounded snapshot frequency does not reduce the single-snapshot peak allowance.
   Preliminary and finalized plans use the same canonical identity-size formula. Rebuild and admit the final plan (for
   Metal, rebuilding the runtime execution plan with `additional_owned_bytes` covering planner, checksum, and
   orchestration storage) with the full page-rounded weight/physical-K/physical-V mappings, paged table and validation
   transient when applicable, descriptor/planner storage, checksum storage, and orchestration storage included in one
   peak budget.
6. Initialize the backend (already performed in step 5 for Metal), resolve the plan's exactly one tagged backend
   execution-plan variant, and prepare resources.
   The CPU adapter creates `HighResTimer`, atomically allocates and initializes/pre-touches the layout-specific mappings,
   materializes and validates the paged table when applicable, materializes the worker-major layout-specific descriptor
   ABI, and binds the matching production ARM64 executor. The Metal adapter probes Apple7/unified-memory/Tier-2/
   maximum-buffer capability, compiles the common foundation, the selected phase/layout scenario pipelines, and the
   selected profile's K/V-write/padding-validation pipeline. It creates private W/K/V segments, an optional segmented
   private table, and shared argument/status/staging storage, then initializes and validates them outside task time.
   An initialized lifecycle
   `Unsupported` result remains distinct from a runtime failure and never falls back to another backend.
7. Resolve excluded scenario-specific calibration in canonical weights-only/KV-only/mixed order, or validate exact
   explicit work. Automatic calibration warms the initial pilot shape and adds only the conditional one-work-unit
   confirmation warmup; explicit work does not run a pilot. Atomically freeze all three resolved plans, run their
   same-shape frozen warmups in canonical order, and only then execute cyclic measured tasks through whole synchronous
   backend calls. Each call owns reset, timed work, correctness validation, and generic task evidence. A Metal call
   uses one reset command buffer, one timed command buffer/serial encoder/workload dispatch with its T loop in-kernel,
   authoritative `GPUStartTime`/`GPUEndTime`, dual-mod32 checksum comparison, and excluded phase-neutral K/V-write
   validation. Stop remains observable at each task boundary. File progress snapshots are offered only after every Kth
   completed loop, with `K=max(1,ceil(count/8))`; exact aggregate statistics are prepared at snapshots and terminal finalization.
8. Release backend resources exactly once before offering the command-terminal checkpoint, then capture final
   environment state, render the centralized console report, and either retain the runner-owned atomic file cadence or
   emit one final schema-2 stdout document. Execution status and output status remain separate.

Pre-run failures before runner-result initialization leave stdout empty. Once initialized,
partial/interrupted/unsupported/failed evidence is representable; a file checkpoint failure is terminal and is not
retried at an outer final-write boundary.

## 5. Configuration Model

All seven primary modes (`-B`/`--cpu-bandwidth`, `-L`/`--cpu-latency`, `-P`/`--patterns`, `-T`/`--analyze-tlb`, `-C`/`--analyze-core2core`, `-G`/`--gpu-bandwidth`, and `-M`/`--llm-memory`) use independent, dedicated configuration and work-plan structures (legacy `BenchmarkConfig` and `src/core/config/config.h` have been removed).

### 5.1 User-facing control fields

- **Common output target (`output_file`)**: command adapters classify exact `-` as final stdout JSON before interpreting
  any other non-empty value as a file path. An empty value disables JSON for direct commands and is invalid for sweeps.
- **`CpuBandwidthConfig` (`-B`)**: buffer size MB (`0` omits main memory), optional custom cache KB (`0` omits cache
  targets), requested workers, optional fixed passes, loop count, non-cacheable hint, seed, raw output target, sweep
  controls, and exact `argv`.
- **`CpuLatencyConfig` (`-L`)**: buffer size MB (`0` omits main memory), optional custom cache KB (`0` omits cache
  targets), optional fixed complete chain cycles, loop count, sample window count (`0` disables), 8-byte-aligned stride,
  `LatencyChainMode`, TLB locality KB (`0` selects `global-random` when mode is `auto`), explicit `--compare-locality`,
  non-cacheable hint, seed, raw output target, sweep controls, and exact `argv`.
- **`PatternsConfig` (`-P`)**: positive buffer size MB, requested workers (`effective_workers` clamped per pattern),
  optional fixed passes, loop count, non-cacheable hint, seed, raw output target, sweep controls, and exact `argv`.
- **`TlbAnalysisConfig` (`-T`)**: TLB density profile, latency stride, `LatencyChainMode`, seed, raw output target,
  sweep controls, resolved OS/QoS metadata, and exact `argv`.
- **`CoreToCoreLatencyConfig` (`-C`)**: loop count, sample window count (`0` disables), raw output target, sweep
  controls, and exact `argv`.
- **`GpuBandwidthConfig` (`-G`)**: per-buffer MB/bytes, optional explicit passes, loop count, raw output target, base
  seed/source, help state, and exact `argv` (standalone only; no sweep fields).
- **`LlmMemoryConfig` & `LlmMemoryWorkPlan` (`-M`)**: resolved backend/phase/layout enums, common and phase-specific
  model geometry, KV width/batch, nullable requested/detected workers, optional exact scenario work units, loop count,
  raw output target, sweep controls (plus internal `collect_json_for_sweep`), base seed/source, help state, and exact
  `argv`. The immutable `LlmMemoryWorkPlan` separately records phase-applicable geometry, exact model payload/accounted
  work, memory admission, layout metadata, domain seeds, methodology, component identities, and exactly one tagged
  `LlmBackendExecutionPlan` variant (`LlmCpuExecutionPlan` or `LlmMetalExecutionPlan`).

For complete option defaults, numeric bounds, and per-mode whitelists, see
[PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#all-flags) and
[PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#per-mode-option-whitelists).

### 5.2 Derived fields

- Resolved byte sizes for main and cache buffers.
- Fallback access counts for latency paths; normal measured work is resolved by pilot calibration.
- System metadata (CPU name, macOS version, core counts).
- Max memory limits and bookkeeping flags.

## 6. CLI Parsing and Validation

### 6.1 Descriptor-driven parsing pipeline (`cli_parser.cpp`, `mode_selector.cpp`, and mode parsers)

All seven primary modes share the declarative `CliOptionSpec` scanner (`parse_cli_options`) and strict decimal helpers
(`StrictIntegerParseStatus`) in `src/core/config/cli_parser.h` / `.cpp`:

- **Mode pre-scan (`mode_selector.cpp`)**: `select_primary_benchmark_mode` scans all seven primary mode flags before
  mode-specific parsing, using `is_known_cli_value_option` and `extract_long_option_name` to skip one opaque following
  value token for every known space-separated value-taking option across all modes (so flag-shaped values such as
  `--cpu-bandwidth --buffer-size -G` or `--cpu-latency --sweep -T` produce clean value errors rather than false mode
  conflicts) and to route `--mode=value` to the active mode for an `UnexpectedValue` diagnostic.
- **Syntax, arity, and inline values**: long value options accept both `--option value` and `--option=value`; inline
  values on boolean/mode flags fail as `UnexpectedValue`; single-dash short options are one-character space-separated
  flags; all single-occurrence options (including primary mode selectors and booleans) reject duplicates; only
  `-S`/`--sweep` is repeatable (once per distinct key; duplicate keys fail with
  `Messages::error_duplicate_sweep_parameter`).
- **Error hygiene and testability**: every mode parser resets its config struct on entry, guards `argc == 0` and null
  `argv` entries via `cli_program_name`, emits concise single-line `Error: ...` diagnostics on `stderr` through
  centralized `Messages::` helpers without dumping full usage text, names offending options explicitly
  (`Unsupported option '<token>': ...`), and contains exceptions at parser/command boundaries. Standalone TLB parsing
  honors `TlbTestHooks`, while `-P` uses `PatternsParserTestHooks` / `PatternsCommandTestHooks`.
- **Uniform `-h`/`--help` and no-mode handling**: across all seven modes, `--help` still completes syntactic, whitelist,
  duplicate, missing-value, and value-parse checks first, then prints human-facing help to stdout and exits `0` before
  required-option checks, semantic validation, OS queries, timer creation, seed generation, or `JsonOutputSession` setup
  (`--output - --help` remains human-facing help to stdout). No arguments (`argc <= 1`) prints top-level help and exits
  `0`; modifier-only invocations or removed pre-split flags (`--benchmark`, `-W`, `--only-bandwidth`, `--only-latency`)
  are rejected by `handle_no_primary_mode_invocation` before output-session setup.
- **Output-target classification**: performed only after successful parsing and `--help` handling. Exact `-` selects
  final stdout JSON, empty disables JSON for direct commands (and is invalid for sweeps), and every other non-empty
  token (including `./-` and `-G`) is a file target.

For the authoritative flag tables, exact bounds, IEEE-754 safe-integer ceilings (`Constants::LLM_JSON_MAX_SAFE_INTEGER =
2^53 - 1`), per-mode option whitelists (`-B`: 12, `-L`: 16, `-P`: 11, `-T`: 9, `-C`: 7, `-G`: 7, `-M`: 23), and sweep
key/preflight rules, see [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#per-mode-option-whitelists),
[PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#sweep-compatibility), and
[PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#validation-rules-and-constraints).

### 6.2 Cross-mode semantic validation and memory-budget admission

Mode validators enforce semantic invariants before resource allocation:

- **Direct-vs-sweep mutual exclusion**: specifying a direct flag and `--sweep` for the same parameter is rejected
  uniformly across all six sweep-capable modes (`Cannot specify both --<opt> and --sweep <key>`). Every sweep preflight
  validates the entire expanded Cartesian plan before run `0`.
- **Target omission and locality (`-B`, `-L`, `-T`)**: in `-B` and `-L`, `--buffer-size 0` omits `main_memory` and
  `--cache-size 0` omits cache targets, but both cannot be zero simultaneously. Stride must be positive and 8-byte
  aligned; locality-using chain modes require a non-zero page-aligned locality spanning at least two stride steps
  (`global-random` ignores locality in `-L` and is rejected in `-T`). See
  [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#target-omission-locality-and-memory-budget-constraints).
- **Strict memory-budget admission (no silent truncation)**:
  - **`-B`, `-L`, `-P`**: `cpu_bandwidth_work_plan`, `cpu_latency_work_plan`, and `patterns_work_plan` enforce
    `known_owned_peak_bytes = committed_data_bytes + transient_peak_bytes <= admitted_budget_bytes`, where
    `admitted_budget_bytes = floor(0.80 * available_memory_bytes)` (`2048 MiB` fallback when unavailable), rejecting
    oversized requests with `memory-budget-exceeded` (`patterns_work_plan` also charges
    `index_structure_bytes = 2 * selected_random * sizeof(size_t)`).
  - **`-T`**: `tlb_runtime_policy.cpp` computes `calculate_tlb_memory_budget_mb` (`min(30% available, available - 1024 MiB)`,
    or `available / 2` when `<= 1024 MiB`, `384 MiB` fallback) and selects the largest `1024/512/256 MiB` candidate whose
    `buffer + 1 MiB + 256 B * (buffer / page_size)` peak fits.
  - **`-G`**: each data buffer must fit `MTLDevice.maxBufferLength`, and `2 * buffer + 4096` auxiliary bytes must fit
    80% of available memory (`2048 MiB` fallback); `recommendedMaxWorkingSetSize` is serialized as advisory headroom,
    never as a hard cap. Copy's 2× payload sets the shared CLI iteration ceiling (`<= 16,384` dispatches, `<= 64 GiB`
    payload).
  - **`-M`**: checks page-rounded W/K/V mappings, paged block table and bijection-validation transient, planner/descriptor
    and checksum storage, and conservative JSON DOM/serialization peak against the admitted budget, plus Metal dispatch,
    paged semantic-lookup (`LLM_METAL_MAX_PAGED_SEMANTIC_LOOKUPS_PER_TASK`), owner-ordinal
    (`LLM_METAL_MAX_OWNER_ORDINALS_PER_THREADGROUP`), vector-iteration
    (`LLM_METAL_MAX_VECTOR_ITERATIONS_PER_LANE_PER_VISIT`), and prefill serial-range-visit caps.

## 7. Access Derivation

### 7.1 Latency access counts

- `cpu_latency_runner` runs an excluded whole-chain pilot (`kMinPilotAccesses = 16,384` minimum), calibrates complete
  chain cycles toward `0.250s` (`[0.100s, 0.300s]`, max `2` corrections, minimum `16` complete chain cycles when
  permitted by `kCpuLatencyMaxAccesses = 4,000,000,000`), freezes `target_plans[]`, and reuses the frozen plan across
  outer loops.
- `--buffer-size 0` omits `main_memory` in `--cpu-bandwidth` and `--cpu-latency`.

## 8. Memory Allocation and Initialization

### 8.1 Allocation strategy

Allocation entrypoints:

- CPU bandwidth (`-B`): persistent `src` + `dst` mappings per active target allocated and recorded via
  `allocate_buffer_with_evidence(...)` (`src/core/memory/memory_manager.cpp`) for the command lifetime (`src` is
  `mprotect(PROT_READ)` via `protect_buffer_read_only_with_evidence`).
- CPU latency (`-L`): persistent pointer-chain buffer per active target (plus optional `compare_buffer` when
  `--compare-locality` is enabled) allocated via `allocate_buffer_with_evidence(...)` and protected read-only via
  `mprotect(PROT_READ)`.
- Patterns (`-P`): `prepare_patterns_resources` (`src/pattern_benchmark/patterns_executor.cpp`) allocates persistent
  `src` + `dst` mappings via `allocate_buffer_with_evidence(...)` (`src/core/memory/memory_manager.cpp`), protects
  `src` via `protect_buffer_read_only_with_evidence` (`mprotect(PROT_READ)`), and builds per-worker `random` index
  tables plus an ascending `sorted_validation_indices` copy (`<= 8 MiB` at `1,000,000 * 8 B`).

Shared allocation behavior:

- Uses `mmap` anonymous private mappings (macOS-specific behavior and limits apply) and records `AllocatedBufferEvidence`
  (`madvise`/`mprotect` errno and status) for audited CPU modes.
- Performs overflow-safe byte arithmetic before allocation.
- Enforces strict `memory_budget` checks from peak-concurrent requirements.

Pattern mode intentionally allocates and uses only main source/destination buffers.

GPU mode does not use `mmap` buffers. The Metal backend allocates once before calibration and retains for the full suite:

- `buffer_a` and `buffer_b`: each exactly the requested size with
  `MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked`.
- `status_buffer`: 4096 bytes with
  `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked` for timed/validation checksums.

The backend reads back and serializes actual storage, CPU-cache, hazard-tracking, resource-option, label, and length
metadata. On Apple Silicon, private resources remain allocations in unified system memory and must not be documented as
separate VRAM. Partial allocation is released, and `currentAllocatedSize` is captured before allocation, at suite peak,
and after release.

CPU LLM mode allocates suite-lifetime anonymous private `mmap` regions through its executor: active weights and either
logical contiguous K/V or full physical paged K/V pools. Paged execution also owns one shared row-major `uint32_t`
block table. Each mapping is rounded separately to native page granularity for committed-byte accounting, while hot
descriptors cover exact requested physical lengths. Logical bytes, layout padding, page rounding, table bytes, and
transient preparation storage remain separate accounting classes. The mappings are regular cacheable memory; the
standalone whitelist rejects `--non-cacheable`. Metal LLM mode instead allocates private/shared tracked `MTLBuffer`
segments as described in Section 13.2. In LLM sweeps, each nested run creates and releases its own backend and
resources within `run_llm_memory_collect` so consecutive points do not accumulate mappings or Metal buffers.

Allocation is atomic from the caller's perspective. The finalized pointer-free layout is revalidated and the exact
executor/runner auxiliary backing is re-admitted before the first mapping. Any partial candidate is released and the
command emits no new result payload on failure. The budget includes mappings, descriptor arrays, retained planner
templates, paged table plus its bounded bijection-validation bitset, static-reference and expected/actual checksum
arrays, thread/worker state, result/calibration records, statistics, and orchestration storage. The bitset and other
preparation transients are released before timed work. With non-empty file/stdout output or nested sweep collection
(`collect_json_for_sweep`), orchestration storage includes a conservative estimate for one live schema DOM plus
serialized transport text; disabled direct output contributes a valid zero estimate.
Workload sizes are rejected rather than silently reduced.

### 8.2 Best-effort non-cacheable mode

- `allocate_buffer_non_cacheable` still uses normal user-space mappings.
- Applies `madvise(MADV_RANDOM)` hints on macOS.
- This is best-effort cache discouragement only; not true uncached memory.

### 8.3 Initialization strategy

Initialization entrypoints:

- CPU bandwidth (`-B`): O(1) GF(2) deterministic pattern fill of `src` (`cpu-bw-buffer-pattern-v1`) + `mprotect(PROT_READ)`
  at setup, and `pre_copy_sentinel` fill of `dst` before each `copy` attempt.
- CPU latency (`-L`): `build_cpu_latency_chain` (`splitmix64-fisher-yates-rejection-v1`, canonical `indices[0] == 0`),
  Hamiltonian prevalidation, and `mprotect(PROT_READ)` at setup (plus per-round rebuild/prevalidate/protect for
  `--compare-locality`).
- Patterns (`-P`): O(1) slot-tagged GF(2) deterministic pattern fill of `src` (`patterns-buffer-pattern-v1`) +
  `mprotect(PROT_READ)` at setup, initial `pre_op_sentinel` fill of `dst` at setup, and fresh odd `pre_op_sentinel`
  fill of `dst` before each `copy` attempt and each `write` attempt with `has_untouched_dst_bytes == true`.

Initialization semantics:

- Bandwidth buffers: deterministic GF(2) source pattern + sentinel-initialized destination.
- Latency buffers: deterministically seeded, randomized circular Hamiltonian pointer-chasing chain.
- Allocation/initialization happen before timing starts and are excluded from measured benchmark durations.

GPU initialization/precondition is compute-based and deterministic. Read fills A with a seed-derived source pattern;
write poisons A before the timed kernel writes a pass-derived pattern; copy fills A with source data and B with poison.
Every excluded calibration attempt and measured task runs a same-shape warmup and then restores this deterministic state
before timing. Timed/final dual checksum words are reset outside the primary duration. GPU caches are not flushed, so the
contract is steady-state warm-memory.

LLM preparation writes every requested weight byte and every physical K/V byte exactly once with the applicable
versioned pattern, pre-touching complete mappings including paged suffix padding. The paged physical pattern depends on
pool, physical block ID, and physical offset. Static checksum references are accumulated during those writes; there is
no separate reference-reading pass. Paged preparation derives one deterministic block-table permutation, validates its
range and bijection, hashes its explicit little-endian entries, and makes the table read-only before worker-major
layout-specific descriptors are materialized from immutable pointer-free ranges. Initialization, table preparation,
descriptor construction/validation, canary setup, and resulting page faults precede calibration and measurement and are
excluded from elapsed scenario time. Before each paged decode task, only the mutable current-token K/V append slots are
restored to the physical initialization pattern; this allocation-free reset is excluded from timing and leaves history
blocks and suffix-padding canaries unchanged.

## 9. Latency-Chain Construction Contract

`src/core/memory/memory_utils.{h,cpp}` retains the shared `LatencyChainMode` enum and its four conversion/resolution
helpers (`to_string`, `from_string`, `resolve`, `uses_locality`); legacy `setup_latency_chain` and `MemoryUtilsTestHooks`
have been removed. `-L` (`--cpu-latency`) builds canonical Hamiltonian pointer chains in `src/cpu_latency/cpu_latency_chain.*`,
and `-T` (`--analyze-tlb`) builds page-native Spread/Packed pointer chains in `src/tlb_analysis/tlb_chain.*`, both using
`src/core/audit/deterministic_rng.h` (`SplitMix64` + descending rejection Fisher–Yates).

### 9.1 Chain Construction Modes

The `LatencyChainMode` enum (from `src/core/memory/memory_utils.h`) defines four explicit modes plus `Auto`:

- `Auto` (0, default): Resolves to effective mode based on `tlb_locality_bytes`:
  - If `tlb_locality_bytes == 0`, behaves as `GlobalRandom` (rejected in `--analyze-tlb`).
  - If `tlb_locality_bytes > 0`, behaves as `RandomInBoxRandomBox`.
- `GlobalRandom`: Global random permutation across entire buffer (ignores locality; rejected by `--analyze-tlb`).
- `RandomInBoxRandomBox`: Randomize within locality windows, then randomize window order.
- `SameRandomInBoxIncreasingBox`: Reuses one random within-window permutation for every locality window and visits
  windows in increasing address order.
- `DiffRandomInBoxIncreasingBox`: Generates an independent random within-window permutation for each locality window
  and visits windows in increasing address order.

### 9.2 Key Properties

- Uses stride-spaced pointer slots across buffer.
- Requires at least two pointers (or one node per requested page in standalone `-T` page-native chains).
- Produces a circular linked structure verified by an independent traversal before timing.
- Explicitly seeded via `SplitMix64` (`base_seed` user-provided or generated once at command start).

### 9.3 Randomization Behavior

- `tlb_locality_bytes == 0`: `Auto` resolves to `GlobalRandom`, and explicit `GlobalRandom` is valid in `-L`. Explicit
  locality-using box modes are rejected because they require a non-zero locality window.
- `tlb_locality_bytes > 0`: mode-specific randomization within locality windows; `RandomInBoxRandomBox` also shuffles
  window order, while the two increasing-box modes visit windows in increasing address order.

### 9.4 Purpose

- Preserve dependent load-to-use semantics.
- Reduce prefetch predictability.
- Allow controlled locality pressure experiments.

## 10. Warmup and Prefault Subsystem

Standalone modes own their own pre-measurement warmups and page prefaulting (legacy `src/warmup/` has been removed):

- Standalone TLB analysis (`-T`) executes single-threaded `prefault_tlb_pages()` inside
  `src/tlb_analysis/tlb_executor.cpp`, reading and writing one byte per native page across `locality_bytes` (Spread) or
  `actual_pages * page_size_bytes` (Packed) while the buffer is `PROT_READ | PROT_WRITE`, immediately before
  `mprotect(PROT_READ)`, without pre-traversing the pointer chain.
- `-B`, `-L`, `-P`, `-G`, and `-M` run excluded `calibration_shape_warmup`, optional `single_unit_confirmation_warmup`,
  and `frozen_measurement_warmup` directly through their own executors before loop `0`.
- Main threads in `-B`, `-L`, `-P`, `-T`, and CPU `-M` request `QOS_CLASS_USER_INTERACTIVE` best-effort.

## 11. CPU Bandwidth Execution (`src/cpu_bandwidth/*`)

Standalone coordinator: `run_cpu_bandwidth_mode` -> `run_cpu_bandwidth_collect` (`src/cpu_bandwidth/cpu_bandwidth_runner.cpp`).

- Canonical active target set (subset of `("main_memory", "l1", "l2", "custom")`) and operations `("read", "write", "copy")`.
  Main memory defaults to all detected logical cores and cache targets default to `1` worker; explicit `--threads`
  applies to every target and is capped per target to `min(desired, available_workers, max(1, target_bytes / 64))` with
  64-byte-aligned worker slices (`partition_cpu_bandwidth_64b`).
- Persistent `src` mappings are seeded once via `cpu-bw-buffer-pattern-v1` (`T[k] = splitmix64_mix(target_src_seed ^ k)`,
  `W[i] = T[i & 255] ^ i ^ rotl64(i, 19) ^ rotl64(i, 41)`) and protected `PROT_READ`.
- Omitted `--iterations` runs excluded calibration (`8 MiB` min pilot, `0.150s` target in `[0.100s, 0.250s]`, max `2`
  corrections) + `calibration_shape_warmup` / optional `single_unit_confirmation_warmup`; plans freeze atomically and
  run `frozen_measurement_warmup` before loop `0`.
- Loop `i` rotates `active_targets` by `i % num_targets` and `("read", "write", "copy")` by `i % 3` in a cyclic
  Latin-square schedule (`operation_order_balance_complete` when `loop_count % 3 == 0`; `target_order_balance_complete`
  when `loop_count % num_targets == 0`).
- Read uses `memory_read*_loop_asm` with non-cancelling per-pass accumulators (`cpu-bw-read-checksum-v1`) verified in
  O(1); write uses `memory_write_pattern_loop_asm` (`stnp`) / `memory_write_cache_pattern_loop_asm` (`stp`) with unique
  odd `write_pattern` and cold parallel full-buffer byte check; copy fills `dst` with unique odd `pre_copy_sentinel`
  outside timing, runs `memory_copy*_loop_asm`, and validates every byte against `src` via parallel `std::memcmp`.
- Direct files checkpoint atomically every `K=max(1,ceil(loop_count/8))` completed loops and at terminal; stdout skips
  intermediate serialization and writes one schema-1 document.

## 11.1 CPU Latency Execution (`src/cpu_latency/*`)

Standalone coordinator: `run_cpu_latency_mode` -> `run_cpu_latency_collect` (`src/cpu_latency/cpu_latency_runner.cpp`).

- Canonical active target set (subset of `("l1", "l2", "custom", "main_memory")`), always single-threaded.
- Each target chain uses `chain_seed = splitmix64_mix(base_seed ^ domain_id)`, `splitmix64-fisher-yates-rejection-v1`,
  cyclic rotation so `indices[0] == 0`, `chain_permutation_sha256` over little-endian `uint64_t` indices, Hamiltonian
  cycle prevalidation (`validate_cpu_latency_hamiltonian_cycle`), and `mprotect(PROT_READ)`.
- Omitted `--iterations` calibrates complete chain cycles toward `0.250s` (`[0.100s, 0.300s]`, max `2` corrections,
  minimum `16` cycles when within `4,000,000,000` accesses), then freezes plans and runs `frozen_measurement_warmup`.
- Each target measurement executes `memory_latency_chase_asm` for `complete_chain_cycles * node_count` steps and verifies
  `main-final-pointer` (`expected_node = 0`). When `--latency-samples > 0`, a separate continuous sample pass runs
  `effective_samples = min(requested, access_count)` windows, verifies each window's `cpu_raw` timebase and exact
  terminal node `indices[cum_steps % N]` (`sample-window-end-pointers`), and populates `pooled_sample_distribution`.
- Explicit opt-in `--compare-locality` (requires `--buffer-size > 0` and `--latency-stride-bytes <= 8192`) executes `3`
  paired rounds per loop before target measurements (`locality_16k` `random-box` first, then `locality_global`
  `global-random`, using frozen `main_exec_plan.complete_chain_cycles`), each rebuilding, prevalidating, and protecting
  its chain; `aggregates.locality_comparison.locality_latency_delta_ns = median(global) - median(16k)`.
- Direct files checkpoint atomically every `K=max(1,ceil(loop_count/8))` completed loops and at terminal. See
  [LATENCY_WHITEPAPER.md](LATENCY_WHITEPAPER.md) for the complete specification.

## 12. Pattern Benchmark Execution (`src/pattern_benchmark/*`)

Standalone coordinator: `run_patterns_mode` -> `run_patterns_collect` (`src/pattern_benchmark/patterns.cpp` and `src/pattern_benchmark/patterns_runner.cpp`).

- Canonical 7-pattern order: `("sequential_forward", "sequential_reverse", "strided_64", "strided_4096", "strided_16384", "strided_2mb", "random")`, each with `read`, `write`, and `copy` (`32B` access width, `2 * total_accesses * 32` copy payload). `strided_2mb` is published as `status: "skipped"` (`buffer-too-small-for-stride-transition`) when `buffer_bytes < 2 MiB + 32 B` and omitted from `calibration`, `measurements[]`, and `loop_records[]`.
- `requested_workers` is preserved while `effective_workers` uses `partition_patterns_64b` (64B-aligned spans) and strided worker reduction (`>= 2` accesses per worker); `random` clamps selected accesses to `[1000, 1_000_000]` (`min(total_slots, clamped)`) and generates per-worker offsets via `splitmix64-coprime-fisher-yates-v1` (`random_indices_sha256` + `<= 8 MiB` sorted validation copy).
- Persistent `src` mappings are seeded once via slot-tagged GF(2) `patterns-buffer-pattern-v1` and protected `PROT_READ`.
- Omitted `--iterations` runs excluded calibration (`8 MiB` min pilot, `0.150s` target in `[0.100s, 0.250s]`, max `2` corrections) + `calibration_shape_warmup` / optional `single_unit_confirmation_warmup`; plans freeze atomically in `frozen_plan_refs` and run `frozen_measurement_warmup` before loop `0`.
- Loop `i` rotates active patterns (`i % active_patterns.size()`) and operations (`i % 3`) in a 2-axis cyclic Latin-square schedule (`operation_order_balance_complete` when `loop_count % 3 == 0`; `pattern_order_balance_complete` when `loop_count % active_patterns.size() == 0`).
- Read passes verify non-cancelling per-worker and folded `patterns-read-checksum-v1` values in O(1) (sequential + 2D partial-cycle strided); write (`memory_write_pattern_loop_asm`, `memory_write_reverse_pattern_loop_asm`, `memory_write_strided_phased_pattern_loop_asm`, `memory_write_random_pattern_loop_asm`) and copy fill `dst` with unique odd `pre_op_sentinel` (when `has_untouched_dst_bytes` or `copy`) and undergo parallel cold 100% touched-byte and 100% untouched-sentinel validation (`execution.validation.checks[]`, 6 entries).
- Direct files checkpoint atomically every `K=max(1,ceil(loop_count/8))` completed loops and at terminal; stdout skips intermediate serialization and emits one schema-1 document. See [PATTERNS_WHITEPAPER.md](PATTERNS_WHITEPAPER.md) for the complete specification.

## 12.1 Standalone TLB Analysis Execution (`src/tlb_analysis/*`)

Standalone coordinator: `run_tlb_analysis_mode` -> `run_tlb_analysis_collect` / `execute_tlb_analysis_run` (`src/tlb_analysis/tlb_analysis.cpp`).

- Exact 9-option whitelist (`-T/--analyze-tlb`, `-D/--tlb-density`, `-s/--latency-stride-bytes`, `-m/--latency-chain-mode`,
  `--seed`, `-o/--output`, `-S/--sweep`, `-X/--sweep-max-runs` default `16` and ceiling `2^53 - 1`, `-h/--help`),
  rejecting `global-random` and honoring `TlbTestHooks`.
- `tlb_runtime_policy` admits the largest `1024/512/256 MiB` buffer whose `buffer + 1 MiB + 256 B * (buffer / page_size)`
  peak fits `min(30% available, available - 1024 MiB)` (or `available / 2` when `<= 1024 MiB`, `384 MiB` fallback);
  `tlb_executor` allocates via `allocate_buffer_with_evidence(..., false, "tlb_analysis")` and attempts best-effort
  `mlock()`.
- `tlb_measurement_scheduler` runs seeded cyclic-Latin paired rounds across `base`, optional `refinement` (`tlb_sweep_planner`),
  optional `validation` (`tlb_boundary_detector`), and optional `512 MiB` `large-locality` passes, using `SplitMix64` +
  descending rejection Fisher–Yates (`src/core/audit/deterministic_rng.h`) everywhere.
- `execute_tlb_chain_measurement` restores `PROT_READ | PROT_WRITE`, constructs/validates Spread/Packed chains (`tlb_chain`
  with canonical little-endian `uint64_t` `chain_permutation_sha256`), calls single-thread `prefault_tlb_pages()`,
  protects `mprotect(PROT_READ)` (`chain_protected_read_only`), and calls `memory_latency_chase_asm` for pilot and calibrated
  passes capturing `pilot_cpu_raw`/`cpu_raw` (`MachTimingSnapshot`) and verifying `pilot_end_pointer_verified`/
  `end_pointer_verified`.
- Direct files write atomic pass-boundary `"progress"` snapshots after `base`, non-empty `refinement`, and non-empty
  `validation` plus a `"terminal"` snapshot (`checkpoint_lifecycle`, `snapshot_interval_loops: 1`); stdout and nested
  sweeps use lazy no-ops. See [TLB_ANALYSIS_WHITEPAPER.md](TLB_ANALYSIS_WHITEPAPER.md) for the complete specification.

## 13. Standalone GPU and LLM Execution

### 13.1 Standalone GPU Bandwidth Execution (`src/gpu_bandwidth/*`)

Standalone coordinator: `run_gpu_bandwidth_mode` -> `GpuRunner` (`src/gpu_bandwidth/gpu_bandwidth.cpp`, `gpu_runner.cpp`),
behind a pure C++ `GpuBackend` interface backed by a synchronous Objective-C++ Metal adapter (`metal_gpu_backend.mm`).
No Objective-C type crosses the public boundary; bounded autorelease pools and status-bearing C++ results contain
nil/`NSError`/command failures.

- **Capability & runtime compilation**: requires `MTLCreateSystemDefaultDevice()`, `hasUnifiedMemory == true`, and
  `supportsFamily(MTLGPUFamilyApple7)` (capability-driven, not a device-name allowlist). Embedded canonical MSL 2.3
  integer-only kernels (`gpu-linear-word-mod32-tg-reduce-v2`, empty macros, exact UTF-8 source SHA-256) compile once
  at runtime via `newLibraryWithSource` outside measured work.
- **Work plan, grid, & timing**: `gpu_work_plan` derives domain-separated `SplitMix64` operation seeds and a
  deterministic `uint4` grid-stride geometry (largest `threadExecutionWidth` multiple `<= min(256,
  maxTotalThreadsPerThreadgroup)`, up to `8192` threadgroups, `<= 16,384` dispatches, `<= 64 GiB` exact payload). Read
  and write account one buffer per pass; copy accounts two (alternating A→B/B→A). Each timed attempt uses one command
  buffer and one serial compute encoder, with `gpu_elapsed_seconds = GPUEndTime - GPUStartTime` as the sole GB/s
  denominator (`dram_residency: "unverified"`).
- **Calibration, validation, & lifecycle**: automatic mode runs an excluded `>= 8 MiB` pilot, scales toward `150 ms`
  (`[100, 250] ms`, max `2` corrections), and freezes plans across cyclic Latin-square `read`/`write`/`copy` loops.
  Every task runs excluded warmup + deterministic precondition + timed command buffer + mandatory validation
  (`gpu-dual-mod32-v2` timed accumulator against an O(passes) CPU oracle, plus an excluded `gpu-dual-mod32-v1`
  full-buffer final checksum for write/copy). Interruption uses task-level completion-wins; direct files write atomic
  `K=max(1,ceil(loop_count/8))` `"progress"` snapshots plus one post-release `"terminal"` snapshot.
- **Validation cohort provenance**: Apple7 + unified memory defines capability support, not performance validation. The
  historical `0.61.0` M4 schema-1 campaign (and current `0.61.2` canonical MSL source SHA-256
  `21def2d75d3545dba31aa4897ea57ec2fd0e4481cd86ce21725338ab0f322ac5`) establish the reference cohort; see
  [GPU_BANDWIDTH_WHITEPAPER.md](GPU_BANDWIDTH_WHITEPAPER.md) (especially
  [Capability Support vs Performance Validation](GPU_BANDWIDTH_WHITEPAPER.md#15-capability-support-vs-performance-validation))
  for complete kernel, oracle, and cohort methodology.

### 13.2 Standalone LLM Memory Execution (`src/llm_memory/*`)

Standalone coordinator: `run_llm_memory_mode` -> `run_llm_memory_collect` / `LlmRunner` (`src/llm_memory/llm_memory.cpp`,
`llm_runner.cpp`), behind an Objective-C-free synchronous `LlmBackend` boundary with a dedicated CPU adapter
(`llm_cpu_backend.cpp`) and Objective-C++ Metal adapter (`llm_metal_backend.mm`).

- **Active profiles & tagged work plan**: all eight `backend (cpu|metal) × phase (decode|prefill) × kv_layout
  (contiguous|paged)` profiles are active (`llm-memory-v2-<backend>-<phase>-<layout>`). `LlmMemoryWorkPlan` holds common
  checked geometry, exact model payload/accounted work, memory admission, seeds, and component identities alongside
  exactly one tagged `LlmBackendExecutionPlan` variant (`LlmCpuExecutionPlan` or `LlmMetalExecutionPlan`). Metal
  capability absence is terminal `unsupported` and never falls back to CPU.
- **CPU backend**: allocates suite-lifetime page-rounded anonymous private `mmap` mappings for active weights and
  contiguous or full physical paged K/V pools, plus a read-only row-major `uint32_t` block table (`SplitMix64` +
  unbiased descending Fisher–Yates bijection over `0..P_b - 1`) for paged profiles. Materializes worker-major
  pointer-free descriptors (cost-balanced token or whole-block ownership for prefill; whole-block ownership for paged
  decode) and dispatches to the four dedicated ARM64 executors (`llm_decode_memory_asm`, `llm_decode_memory_paged_asm`,
  `llm_prefill_memory_asm`, `llm_prefill_memory_paged_asm`) with no layout branch in hot loops.
- **Metal backend**: requires an Apple7-or-newer unified-memory device, Tier-2 argument buffers, and `maxBufferLength`
  of at least one canonical `256 MiB` segment. Runtime-compiles embedded MSL 2.3 foundation, selected profile scenario
  pipelines, layout-probe pipelines, and K/V-write/padding validation pipelines. Allocates private tracked `256 MiB`
  W/K/V and block-table segments plus shared tracked Tier-2 argument/status/staging storage with candidate-atomic
  two-phase admission. Each task uses one reset command buffer, one timed command buffer (serial compute encoder,
  in-kernel `T` loop, authoritative `GPUStartTime`/`GPUEndTime`), and one excluded post-validation command buffer.
  Paged KV profiles execute explicit timed `uint32` table lookups (`ldr w` on CPU; volatile load + threadgroup
  broadcast/barrier on Metal) before address formation, with metadata bytes reported separately from effective-model-payload
  GB/s.
- **Calibration, ordering, & checkpoints**: omitted `--iterations` calibrates `weights_only`, `kv_only`, and `mixed`
  independently outside measurement, freezes all three plans atomically, runs canonical same-shape frozen warmups, and
  executes cyclic Latin-square loops with bounded `K=max(1,ceil(count/8))` atomic file checkpoints (`stdout` emits one
  terminal schema-2 document). Only measurements passing timing, dual-mod32/versioned checksum oracle, and excluded
  K/V-write and padding-canary validation enter aggregates. See
  [LLM_MEMORY_PROFILE_WHITEPAPER.md](LLM_MEMORY_PROFILE_WHITEPAPER.md) for complete payload formulas, paged geometry,
  descriptor/Metal ABIs, and schema-2 field semantics.

## 14. Assembly Kernel Layer

CPU bandwidth, cache, latency, pattern, and core-to-core assembly entrypoints are declared in `src/asm/asm_functions.h` and
used by standalone mode executors (`src/cpu_bandwidth/`, `src/cpu_latency/`, `src/pattern_benchmark/`,
`src/tlb_analysis/`, and `src/core_to_core/`), while the four LLM assembly entrypoints (`llm_decode_memory_asm`,
`llm_decode_memory_paged_asm`, `llm_prefill_memory_asm`, and `llm_prefill_memory_paged_asm`) are declared with
`extern "C"` in `src/llm_memory/llm_executor.h`:

- Main-memory kernels: `memory_read_loop_asm` (4 NEON XOR lanes folded to `x0` + `<32B` byte tail), `memory_write_pattern_loop_asm` (`stnp` 64-bit arbitrary pattern fill + little-endian scalar tail for `--cpu-bandwidth` and `--patterns`), and `memory_copy_loop_asm`.
- Cache kernels: `memory_read_cache_loop_asm`, `memory_write_cache_pattern_loop_asm` (`stp` 64-bit arbitrary pattern fill + little-endian scalar tail for `--cpu-bandwidth`), and `memory_copy_cache_loop_asm` (`stnp` `>=32B` + `str` `<32B`).
- Latency kernel: pointer-chase loop.
- Pattern kernels: sequential forward (`memory_read_loop_asm`, `memory_write_pattern_loop_asm`, `memory_copy_loop_asm`), reverse (`memory_read_reverse_loop_asm`, `memory_write_reverse_pattern_loop_asm`, `memory_copy_reverse_loop_asm`), parameterized phased strided entrypoints (`memory_read_strided_phased_loop_asm`, `memory_write_strided_phased_pattern_loop_asm`, `memory_copy_strided_phased_loop_asm`) accepting stride, pass count, and initial 32-byte phase, and random (`memory_read_random_loop_asm`, `memory_write_random_pattern_loop_asm`, `memory_copy_random_loop_asm`). The 64 B, 4096 B, 16384 B, and 2 MiB patterns use the same phased strided API.
- Core-to-core kernels: initiator and responder round-trip loops.

Design intent:

- Keep hot loops in ARM64 Apple Silicon assembly for predictable overhead and high throughput.
- Follow AAPCS64 conventions for register preservation and call boundaries.
- Use checksum sinks in read paths to keep loads architecturally meaningful.

Latency kernel (`memory_latency_chase_asm`) performs strictly dependent pointer chasing and returns terminal pointer to prevent dead-code elimination.

Core-to-core kernels:

- `core_to_core_initiator_round_trips_asm`: Waits until the initiator owns the token, hands it to the responder, then
  waits for the responder to return it; repeats for the specified round trips.
- `core_to_core_responder_round_trips_asm`: Waits until the responder owns the token and hands it back to the
  initiator; coordinates via the shared token word.
- The timed token and startup/control flags occupy distinct 128-byte-aligned storage blocks. The elapsed result covers the
  complete assembly token protocol and system effects; it does not directly observe a physical coherence path.

The dedicated `llm_decode_memory_asm` entrypoint receives layer descriptors, sequence descriptors, layer count, decode
work-unit count, scenario bits, scenario seed, and one 96-byte worker checksum output. It follows AAPCS64, preserves used
callee-saved registers, handles exact 32-byte vector blocks plus bounded tails, uses `ldp q0,q1` reads and ordinary
temporal `stp`/`str` KV append stores, and performs no software prefetch. Weight, K, and V reads feed separate
`llm-read-checksum-v1` lanes with exact byte/span counts. Top-level zero/null inputs are safe for direct contract tests,
but zero work is not an admitted production plan.

The separate `llm_decode_memory_paged_asm` entrypoint receives the paged descriptor ABI. It performs one explicit
`ldr w` semantic lookup for the paired current-token K/V append, then independent table loads for every logical K block
and every logical V block. It forms physical addresses only after those loads, never crosses a block's valid-byte end,
uses exact scalar/vector tails without touching suffix padding, preserves AAPCS64 callee-saved registers, and returns
versioned non-separable logical-index/physical-ID/visit/work-unit checksum evidence. Layout dispatch happens before the
call; neither hot loop branches on layout.

The `llm_prefill_memory_asm` entrypoint receives contiguous-prefill layer and owner descriptors plus P/Q geometry,
work-unit count, scenario, and seed. For every operation ordinal it reads the applicable weight shard once, writes each
owner-local prompt token in ascending order with K before V, then scans each increasing query tile's complete owned K
prefix before its complete owned V prefix. Exact vector/scalar tails do not cross an owned range. Write and checksum
patterns bind the operation ordinal; layout/phase dispatch occurs before the assembly call.

The separate `llm_prefill_memory_paged_asm` entrypoint receives a paged-prefill descriptor containing the read-only
table row, physical K/V pools, owned first/count block range, prompt/block tail geometry, and prefill tile geometry.
Whole-block owners first populate their prompt span through paired K/V lookups, then perform a separate K lookup and V
lookup for every exact block fragment in each tile prefix. Address formation follows each `ldr w`; 32-byte bodies and
exact scalar tails never touch suffix padding. The kernel preserves AAPCS64 state and returns non-separable
logical-index/physical-ID/visit/operation checksum evidence without calls, prefetches, or layout branches.

## 15. Timing Model

Timing API: `HighResTimer` (`src/core/timing/timer.*`).

- Provides second and nanosecond stop methods.
- Used for both macro (test durations) and micro (latency sample windows) timing.
- Factory creation returns optional; failure is treated as fatal at call sites.

GPU primary timing does not use `HighResTimer`: it uses completed Metal command-buffer `GPUStartTime` and `GPUEndTime`.
Host steady-clock submit/wait/wall values are diagnostic. Total GPU-mode host execution time uses steady clock and is
separate from every operation denominator.

CPU LLM scenario timing uses `HighResTimer` from a synchronized all-workers-ready gate to last-worker completion. Metal
LLM scenario timing uses the completed workload command buffer's `GPUStartTime`/`GPUEndTime`; host submit/wait values
are diagnostic. The selected phase's model reads/writes, applicable paged table loads and address formation, and timed
checksum accumulation are inside the backend-authoritative interval. Mapping, initialization/pre-touch,
permutation/table generation and validation, table protection, descriptor or parameter validation/materialization,
task-local paged-decode append-slot restoration, same-shape warmup, calibration, expected-oracle work,
checksum/K/V-write/canary post-validation, aggregation, console, JSON, and checkpoints are outside. CPU thread
creation, QoS and joins, plus Metal reset and post-validation command buffers, are also outside. There is no cache flush
between tasks; the timing semantics are warm, cacheable, and cache-inclusive.

## 16. Statistics and Aggregation

`DescriptiveStatistics` (`src/utils/descriptive_statistics.*`) and mode-specific runners collect accepted measurement vectors across outer loops.

- Single loop: direct value reporting (`repeatability_assessment_available: false`).
- Multiple loops: aggregate statistics printed and optionally serialized.
- Statistics include central tendency and percentile-oriented summaries.

For contention-prone environments, percentiles (P50/P95/P99) are more informative than mean-only interpretation.

### 16.1 Statistics Fields

Computed from collected value vectors:

- **Average**: Mean of all values.
- **Median (P50)**: 50th percentile value.
- **P90**: 90th percentile value.
- **P95**: 95th percentile value.
- **P99**: 99th percentile value.
- **Stddev**: Sample standard deviation (`n - 1` denominator; `0` when `n == 1`).
- **CV**: Sample standard deviation divided by the absolute mean, as a percentage when the mean is valid.
- **MAD**: Median absolute deviation from the median.
- **Min**: Minimum observed value.
- **Max**: Maximum observed value.

CPU bandwidth (`-B`) flags CV above `5.0%` (`kCpuBandwidthCvWarningPct`), CPU latency (`-L`) flags CV above
`7.5%` (`kCpuLatencyCvWarningPct`), and patterns (`-P`) flags CV above `5.0%` for streaming (`sequential_forward`,
`sequential_reverse`, `strided_64`) and `10.0%` for sparse (`strided_4096`, `strided_16384`, `strided_2mb`, `random`).
Values are retained without outlier filtering, and the warning does not invalidate `run_accepted`.

GPU aggregates use the same descriptive-statistics implementation, a 5% CV threshold, and only validated measured
values. Multiple GPU loop values use median P50; fewer than three cannot receive a repeatability classification stronger
than `insufficient-samples`.

LLM maintains separate measured-only distributions for synthetic work-unit latency, synthetic memory work units per
second, and effective model-payload GB/s for weights-only, KV-only, and mixed. Multiple values use median P50; fewer than
three are `insufficient-samples`, and effective-model-payload-GB/s CV above 5% selects `noisy` and emits a high-CV
warning without filtering or retry. Comparative validity also requires complete three-position cyclic order balance.
Mixed weight/KV fractions are byte fractions, not independently timed component bandwidths.

## 17. Console Output Contract

Console rendering is centralized in `src/output/console` (with mode-specific renderers in `src/cpu_bandwidth/`,
`src/cpu_latency/`, `src/pattern_benchmark/`, and `src/llm_memory/`) and message helpers in `src/output/console/messages`.

Contract highlights:

- Every successfully started direct mode and parameter sweep emits one shared version, copyright, and GPL banner
  before mode-specific configuration or status output. Nested sweep runs do not repeat it. Help output retains the
  separate usage preamble; parse and preflight failures emit concise single-line `Error: ...` diagnostics on stderr
  without dumping full usage text or the runtime banner.
- Result-producing CPU benchmark paths print applicable configuration and cache/target information before execution.
- `-B`/`--cpu-bandwidth` prints `CPU Bandwidth Mode (schema v1)`, active targets/workers/seed, and a summary section
  with per-target/operation `P50=<v> GB/s (min=..., max=..., CV=..., MAD=..., n=...)` plus deduplicated warning tokens on stderr.
- `-L`/`--cpu-latency` prints `CPU Latency Mode (schema v1)`, page size/chain/seed/`compare_locality` settings, active
  targets/node counts, and a summary section with per-target `P50=<v> ns (min=..., max=..., CV=..., MAD=..., n=...)`,
  optional `| PooledSamples P50=... (P90=..., P99=..., n=...)`, and optional `Locality Comparison: 16KB P50=..., Global P50=..., Delta=...`.
- `-P`/`--patterns` prints `Patterns Mode (schema v1)`, buffer/work-policy/seed/non-cacheable metadata, per-pattern active or
  `skipped (<reason>)` lines, and `--- Patterns Benchmark Results (<status>, <measured>/<planned> measured) ---` with
  per-pattern/operation `P50=<v> GB/s (...% vs forward) (min=..., max=..., CV=..., MAD=..., n=...)` (or `skipped` /
  `unavailable`) plus deduplicated warning tokens on stderr.
- GPU mode prints a separate device/private-tracked header, read/write/copy effective-payload headlines, repeatability,
  and interpretation note. Copy is explicitly aggregate read + write and DRAM residency remains unverified.
- LLM mode prints a separate header with backend, phase/work unit, KV layout, phase geometry, cacheable semantics,
  exact weight/KV-read/KV-write payload bytes, a decode-only two-decimal crossover estimate, up to three measured
  scenario headlines, evidence-backed quality warnings, and a memory-only/non-DRAM interpretation note. Paged output
  also reports `G`, `N`, tail geometry, physical and padding bytes, table/permutation identity, lookup counts, metadata
  bytes, and checksum/canary status. Complete
  repeatability statistics remain in JSON; the console prints a CV value only when it exceeds the warning threshold.
  Phase-specific console wording maps to generic JSON `synthetic_work_unit_latency_seconds`,
  `synthetic_memory_work_units_per_second`, and `effective_model_payload_gb_s`; it never presents a value as inference
  tokens/s.
- Aggregate statistics printed when loop count > 1.
- Errors and warnings use `Messages::error_prefix()` / `Messages::warning_prefix()` conventions.
- Live progress uses `ProgressReporter` (`src/output/console/progress_reporter.h`, with RAII `ScopedProgressClear` and
  `ProgressPhase`: `Preparing`, `Calibrating`, `WarmingUp`, `Measuring`). The default constructor binds `std::cerr` and
  enables single-line TTY rendering only when `isatty(STDERR_FILENO) == 1` and `TERM != "dumb"`, with zero background
  threads, throttled updates (`kDefaultMinUpdateIntervalSeconds = 0.15`, `kDefaultBarWidth = 16`,
  `kDefaultEtaMinElapsedSeconds = 0.5`), optional sweep prefixes (`set_prefix`), and calls strictly outside timed
  measurement windows. Redirected `stderr` emits no progress bars or carriage-return control sequences.
- For every result-producing direct command or supported sweep using `--output -`, the output session is installed before
  runtime console rendering and worker-thread creation. CPU bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, and
  LLM each install `JsonOutputSession` before banner/QoS/signal preparation and workers. Post-parse human output therefore
  goes to stderr, while final JSON bypasses the redirected stream through the retained original stdout buffer.
  Parse/preflight and other pre-result failures leave stdout empty; human help remains stdout.

## 18. JSON Output Contract

### 18.1 Serialization architecture (`JsonOutputSession` and atomic checkpoints)

The cold-path `JsonOutputSession` (`src/output/json/json_output/json_output_session.{h,cpp}`) classifies the raw
`output_file` token before path handling:

- Exact `-` selects final stdout JSON. The single-owner session retains the original `std::cout` buffer and routes
  ordinary command output to `std::cerr`, then writes final JSON through a separate stream backed by the retained buffer
  so benchmark formatting state cannot affect serialization. Stdout serialization emits UTF-8 `nlohmann::ordered_json`
  with two-space indentation and one trailing newline, checks write/flush state, contains exceptions, and restores the
  prior stream buffer in its destructor.
- Empty `""` disables JSON for direct commands and is invalid for sweeps.
- Every other non-empty token (including `./-` and flag-shaped names such as `-G`) is a file target. CPU bandwidth, CPU
  latency, patterns, TLB, core-to-core, and LLM resolve relative paths against the current working directory
  (`JsonFilePathPolicy::ResolveAgainstCurrentDirectory`), while standalone GPU preserves the raw path
  (`JsonFilePathPolicy::PreserveRaw`). The shared atomic file writer (`file_writer.cpp`) is sentinel-agnostic.
- Every mode installs `JsonOutputSession` after parse/help handling and before banner, QoS, signal scope, sweep
  dispatch, mappings, and workers.

Checkpoint and durability discipline:

- **Direct file targets (`-B`, `-L`, `-P`, `-C`, `-G`, `-M`)**: write atomic `"progress"` checkpoints after every `K`-th
  fully completed loop (`K = max(1, ceil(planned_loops / 8))`, at most eight progress writes) plus one post-release
  `"terminal"` snapshot. Direct `-T` files write pass-boundary `"progress"` snapshots after `base`, non-empty
  `refinement`, and non-empty `validation` plus one `"terminal"` snapshot (`snapshot_interval_loops: 1`).
- **Sweep file targets (`-B`, `-L`, `-P`, `-T`, `-C`, `-M`)**: checkpoint the schema-1 sweep envelope atomically after
  each attempted run (without intra-run snapshots), including a terminal zero-attempt envelope if stopped before run `0`.
- **Stdout targets**: skip intermediate snapshot serialization lazily (`prior_file_writer_attempts: 0`) while preserving
  task- and loop-boundary stop checks, emitting one terminal payload at the command boundary.
- **Failure & lifecycle**: a failed checkpoint is terminal and never retried (leaving any prior valid file intact);
  `checkpoint_lifecycle` records prior actual writer attempts/successes with `current_persistence_success: null`. Atomic
  rename does not guarantee power-loss durability.
- **Shared encoding**: ordered JSON (`nlohmann::ordered_json`), `null` plus explicit status/reason for unavailable
  values (never numeric zero), decimal strings for integers that can exceed IEEE-754 safe-integer precision, and raw
  `configuration.output_file` + exact `argv` preservation (GPU serializes `null` when empty; all other modes serialize
  `""`).

### 18.2 Canonical schema index (`API.md`)

Process-level stream contracts, `build_manifest` / `cpu_raw` conventions, GPU historical dialect differences, exact
per-mode top-level key catalogs, completion/acceptance predicates, and sweep envelopes are canonically specified in
[API.md](API.md):

| Contract / Mode | Canonical `API.md` Section |
| --- | --- |
| Invocation, streams, target & path policy | [Invocation and stream contract](API.md#invocation-and-stream-contract) · [Output target classification and path policy](API.md#output-target-classification-and-path-policy) |
| Checkpoints & `checkpoint_lifecycle` | [Checkpoints and final snapshots](API.md#checkpoints-and-final-snapshots) · [Checkpoint lifecycle object](API.md#checkpoint-lifecycle-object) |
| Shared encoding, `build_manifest`, `cpu_raw`, GPU dialect | [Shared encoding, build manifest, and raw timing conventions](API.md#shared-encoding-build-manifest-and-raw-timing-conventions) · [GPU historical dialect differences](API.md#gpu-historical-dialect-differences) |
| Sweep envelope (schema 1) | [Sweep envelope contract (schema 1)](API.md#sweep-envelope-contract-schema-1) |
| CPU Bandwidth (`-B`, schema 1) | [CPU bandwidth schema 1](API.md#cpu-bandwidth-schema-1) |
| CPU Latency (`-L`, schema 1) | [CPU latency schema 1](API.md#cpu-latency-schema-1) |
| Patterns (`-P`, schema 1) | [Patterns schema 1](API.md#patterns-schema-1) |
| TLB Analysis (`-T`, schema 5) | [TLB analysis schema 5](API.md#tlb-analysis-schema-5) |
| Core-to-Core (`-C`, schema 3) | [Core-to-core schema 3](API.md#core-to-core-schema-3) |
| GPU Bandwidth (`-G`, schema 2) | [GPU bandwidth schema 2](API.md#gpu-bandwidth-schema-2) |
| LLM Memory Profile (`-M`, schema 2) | [LLM memory profile schema 2](API.md#llm-memory-profile-schema-2) |

## 19. Error-Handling Model

This codebase uses boundary-aware mixed error handling:

- Program orchestration and most modules: return codes (`EXIT_SUCCESS`/`EXIT_FAILURE`).
- Argument parsing internals: shared descriptor-driven syntax parsing returns structured `CliParseResult` errors, and
  value-validation exceptions are converted to return codes at parser and command boundaries.
- Allocation internals: null smart-pointer returns for allocation failure.
- Parse/preflight failures, mode-specific pre-result timer/budget/allocation failures, and TLB setup/allocation failures before result
  initialization have no schema-valid payload. A stdout target remains empty and the diagnostic/process failure are
  authoritative on those paths.
- After a mode or sweep initializes a representable result, execution status and payload persistence are handled
  separately so interrupted, unsupported, error, or failed evidence can still reach the selected target.
- Metal backend calls: synchronous/noexcept status results; nil/NSError/command failures become stable reason codes plus
  separate raw diagnostics. GPU correctness/timer invalidity fails the run, initialized unsupported capability remains
  distinct and is serializable, graceful interruption is process success with `run_accepted: false`, and a backend-factory
  failure before result initialization leaves stdout empty.
- LLM configuration/logical-preflight, checked JSON-output peak estimation, and auxiliary admission that fail before
  runner-result initialization have no schema payload. After runner-result initialization, Metal capability absence is
  terminal `unsupported`; backend compilation, pipeline, tagged-plan, resource preparation, and task failures are
  terminal `failed`/`invalid` schema evidence. Neither path falls back to another backend. The runner contains
  backend-task and checkpoint exceptions as stable status/reason evidence, finalizes untouched slots deterministically,
  gives real failures precedence over interruption, and keeps graceful task-boundary interruption separate from
  run acceptance. Backend release is attempted once before the command-terminal checkpoint; release failure
  becomes terminal failure evidence. A file progress-snapshot failure is terminal, releases resources, and is not retried.

Principle: no uncaught exceptions should escape to `main()` control flow.

## 20. Concurrency Model

- Bandwidth and pattern bandwidth paths are parallelized by thread-count configuration.
- Latency tests are intentionally single-threaded pointer-chase measurements.
- Cache bandwidth tests default to one worker unless the user explicitly overrides `--threads`. Cache and
  main-memory latency tests remain single-threaded dependent pointer chases regardless of the bandwidth worker count.
- Threaded work partitioning attempts cache-line-aware chunk handling to reduce false sharing effects.
- GPU mode uses one Metal command queue and serial compute encoders. GPU grid threads are selected from pipeline
  execution width and do not map to CPU `--threads`; the CLI rejects that option. The host runner does not submit the next
  operation until the synchronous current task and required validation reach terminal state.
- The common LLM runner treats each synchronous backend invocation as one atomic task and checks stop only before and
  after it. The active CPU adapter creates one worker team per excluded or measured scenario task. Workers read immutable
  worker-major descriptors after an all-or-cancel ready gate; partial startup cancels before any kernel call. One
  synchronized timer spans gate release through last-worker completion. Worker-local layers are ordered without a
  per-layer global barrier, and neither the runner nor CPU adapter polls signal state inside the ARM64 hot loop. The
  active Metal LLM adapter uses one Metal command queue and serial compute encoders with synchronous per-task reset,
  timed workload, and post-validation command buffers, and rejects CPU `--threads`.

## 21. Measurement Caveats and Interpretation Under Load

The tool can be run on active systems with concurrent workloads, but interpretation must account for scheduler and memory-system contention.

Practical caveats:

- Heavy concurrent activity can inflate tail latency and depress bandwidth.
- Tail metrics (`P95`, `P99`) usually reveal contention more clearly than averages.
- Comparing runs across time requires similar background-load conditions.
- Small buffers can become cache-dominated. Larger main-memory-sized working sets reduce that effect, but buffer size
  alone does not prove that physical DRAM served the measured traffic.
- GPU private buffers live in unified memory, not separate VRAM. GPU schema 2 cannot verify DRAM residency, and both
  small and large buffers can include cache/dispatch/reduction effects. Copy uses logical read+write payload.
- CPU and GPU GB/s should not be directly compared because timing, kernels, parallelism, resource modes, cache effects,
  dispatch processing, and observable validation work differ.
- LLM effective model-payload GB/s and synthetic memory work units/s describe exact logical memory-only payload, not
  inference tokens/s or a hardware counter. Full-size weight/K/V mappings prevent proxy-buffer scaling but remain
  cacheable and do not prove physical DRAM service.
- LLM weights-only and KV-only are separate component baselines; mixed is one layer-interleaved timing interval and
  cannot be decomposed into independent component bandwidths. Its exact weight-vs-KV-read classification is payload-only
  and does not locate a measured bottleneck.

For high-confidence baselines, run repeated loops and analyze distributions rather than single-point values.

## 22. Verification and Test Expectations

Recommended validation commands:

- Build: `make`
- Unit tests (non-integration): `make test`
- Script-example JSON entry paths: `make test-script-examples`
- Independent patterns schema-1 contract and mutation tests: `make test-patterns-verifier`
- Independent CPU bandwidth, CPU latency, and patterns schema-1 contract and mutation tests: `make test-cpu-verifiers`
- Independent TLB schema-5 artifact and schema-1 sweep envelope contract and mutation tests: `make test-tlb-verifier`
- Independent core-to-core schema-3 artifact and schema-1 sweep envelope contract and mutation tests: `make test-core2core-verifier`
- Independent GPU bandwidth schema-2 artifact contract and mutation tests: `make test-gpu-verifier`
- Independent LLM schema-2 artifact and schema-1 sweep envelope contract and mutation tests: `make test-llm-verifier`
- Integration-only: `make test-integration`
- Full test set: `make test-all`
- CLI help smoke checks: `./memory_benchmark -h`, `./memory_benchmark -B -h`, `./memory_benchmark -L -h`, `./memory_benchmark -P -h`, `./memory_benchmark -T -h`, `./memory_benchmark -C -h`
- GPU help smoke check: `./memory_benchmark --gpu-bandwidth --help`
- LLM help smoke check: `./memory_benchmark --llm-memory --help`
- Deterministic CLI parser tests:
  `./test_runner '--gtest_filter=CliParserTest.*:ModeSelectorTest.*:TlbConfigTest.*:CoreToCoreCliTest.*:GpuBandwidthParserTest.*:LlmMemoryConfigTest.*:Messages*Test.*'`
- Deterministic Core-to-core tests:
  `./test_runner '--gtest_filter=CoreToCoreCliTest.*:CoreToCoreRunnerTest.*:CoreToCoreMessagesTest.*:JsonSchemaTest.*:SweepRunnerTest.*'`
- Real Core-to-core ARM64 and E2E tests:
  `./test_runner '--gtest_filter=*CoreToCore*Integration*'` and `python3 -m unittest -v tests/test_core_to_core_e2e_acceptance.py`
- Deterministic TLB tests:
  `./test_runner '--gtest_filter=TlbConfigTest.*:TlbChainTest.*:TlbExecutorTest.*:TlbMeasurementSchedulerTest.*:TlbRuntimePolicyTest.*:TlbSweepPlannerTest.*:AnalysisTest.*:JsonSchemaTest.*:SweepRunnerTest.*'`
- Deterministic LLM tests:
  `./test_runner '--gtest_filter=CliParserTest.*:ModeSelectorTest.*:LlmMemoryConfigTest.*:LlmMemoryWorkPlan*.*:LlmMemoryExecutorTest.*:LlmMemoryRunnerTest.*:LlmMemoryJsonTest.*:LlmMemoryOutputTest.*:SweepRunnerTest.*:Messages*Test.*'`
- Real LLM ARM64 and bounded executable transport contracts:
  `./test_runner '--gtest_filter=*LlmMemory*Integration*:*ExecutableCliIntegration*'`
- LLM Metal decode and prefill for contiguous and paged KV:
  `./test_runner '--gtest_filter=*LlmMetalBackend*:*LlmMemoryRunner*:*LlmMemoryJson*:*ExecutableCli*'`; real-device
  cases compile each selected profile and cover all scenarios, GPU timestamps, exact tails or partial paged blocks,
  paged-prefill `N+2*M` lookups, cyclic block-owner threadgroups and their exact accounted-byte evidence, full-prompt
  writes, Q=1/Q=P/remainder tiled-prefix scans, source-hash provenance, permutation-sensitive lookups,
  K/V-write and padding validation, multi-threadgroup work, and a bounded run crossing the 256 MiB segment boundary.
- Deterministic GPU-focused tests:
  `./test_runner --gtest_filter='CliParserTest.*:GpuBandwidthParserTest.*:GpuMemoryBudgetTest.*:GpuRunnerTest.*:GpuJsonTest.*:GpuWorkPlanTest.*:GpuTimedAccumulatorOracleTest.*:ModeSelectorTest.*:HashUtilsTest.*'`
- Real Metal contract: `./test_runner '--gtest_filter=GpuMetalBackendIntegrationTest.*'` and standalone Tier 1–4 real-Metal E2E acceptance `python3 -m unittest -v tests/test_gpu_e2e_acceptance.py`; unsupported hardware may skip
  this integration suite but does not replace deterministic unsupported-path coverage. On a supported host, sandbox
  `metal-device-unavailable` skips require narrowly scoped unsandboxed probes and applicable real-device gates, as
  specified in `AGENTS.md`; sandbox skips do not establish hardware unavailability.

For narrow changes, prefer targeted `gtest` filters via `./test_runner --gtest_filter=...`.

The aggregate `make test-all` gate requires Python 3; after all GTest cases pass, it runs the focused script-example
entry test (`test-script-examples`), independent LLM verifier tests (`test-llm-verifier`), independent CPU
bandwidth/latency/patterns verifier tests (`test-cpu-verifiers`, including `test-patterns-verifier`), independent
TLB verifier tests (`test-tlb-verifier`), independent core-to-core verifier tests (`test-core2core-verifier`), and
independent GPU verifier tests (`test-gpu-verifier`).
`jq` is not required by this gate.

`python3 script-examples/verify_cpu_bandwidth_result.py result.json`,
`python3 script-examples/verify_cpu_latency_result.py result.json`,
`python3 script-examples/verify_patterns_result.py result.json`,
`python3 script-examples/verify_tlb_result.py result.json`,
`python3 script-examples/verify_core_to_core_result.py result.json`, and
`python3 script-examples/verify_gpu_bandwidth_result.py result.json` independently verify schema-1 `cpu_bandwidth`,
`cpu_latency`, and `patterns`, schema-5 `analyze_tlb`, schema-3 `analyze_core2core`, or schema-2 `gpu_bandwidth` direct
artifacts and (for CPU/TLB/core-to-core) schema-1 sweep envelopes (shared library `script-examples/cpu_verify_common.py`), with
`--binary PATH` and `--require-raw-timing` (plus `--max-chain-nodes N` on latency, `--max-random-indices N` on patterns,
`--max-work N` default `20,000,000` on TLB, `--max-work N` default `1,000,000` on core-to-core, and `--require-gpu-timing`
plus `--max-work N` default `1,000,000` on GPU). For `-G` (`gpu_bandwidth`), `verify_gpu_bandwidth_result.py` reconstructs
the 35-field `plan_identity`, `SplitMix64` operation seeds, O(1) mod-$2^{32}$ `timed_accumulator` (`gpu-dual-mod32-v2`)
and `final_checksum` (`gpu-dual-mod32-v1`), Metal GPU timestamps/rates, cyclic Latin-square order, aggregates, bounded
`checkpoint_lifecycle`, and `run_accepted` (rejecting sweeps with exit `2`).
`python3 script-examples/verify_llm_result.py result.json` independently verifies either a single schema-2 LLM artifact
across the eight supported profiles or a schema-1 LLM sweep envelope (`configuration.mode == "sweep"`,
`configuration.base_mode == "llm_memory"`, `configuration.sweep_schema_version == 1`) without invoking producer
helpers. For single artifacts it reconstructs geometry, plan/checksum identities, timing, named validation, accepted
populations, and exact statistics. For sweeps it additionally verifies Cartesian parameter progression (independent
of JSON key order in `sweep_parameters`), base-configuration and build-manifest invariance across nested runs, empty
nested `output_file`, per-run status/result consistency, envelope completion counters, and every non-null nested
payload under one shared bounded work budget (hashing `--binary` once across the sweep), adding
`artifact_kind`, `planned_runs`, `completed_runs`, `verified_runs`, and `run_verdicts` to the verdict.
Verdicts separate `artifact_consistent` from `run_accepted`: exit 0 means consistent and accepted, exit 1 means
inconsistent or consistently unaccepted, and exit 2 means unsupported or bounded evidence is unavailable.
`--require-raw-timing` requires original CPU timing; `--binary PATH` checks the manifest hash without running that
file. Verification does not prove original process success, physical traffic, or runtime authenticity.

## 23. Source Map (Architectural Subsystems)

For the exhaustive file-by-file inventory, see [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).

| Subsystem | Primary Location | `PROJECT_STRUCTURE.md` Reference |
| --- | --- | --- |
| Entry point & build provenance | `main.cpp`, `build-support/generate_provenance.py` | [Root-level files](PROJECT_STRUCTURE.md#1-root-level-files) |
| Core shared primitives (audit, config, signal, sweep, memory, system, timing) | `src/core/{audit,config,signal,sweep,memory,system,timing}/` | [src/core/](PROJECT_STRUCTURE.md#23-srccore--core-utilities) ([audit](PROJECT_STRUCTURE.md#srccoreaudit), [config](PROJECT_STRUCTURE.md#srccoreconfig), [signal](PROJECT_STRUCTURE.md#srccoresignal), [sweep](PROJECT_STRUCTURE.md#srccoresweep), [memory](PROJECT_STRUCTURE.md#srccorememory), [system](PROJECT_STRUCTURE.md#srccoresystem), [timing](PROJECT_STRUCTURE.md#srccoretiming)) |
| ARM64 assembly kernels | `src/asm/` | [src/asm/](PROJECT_STRUCTURE.md#21-srcasm--arm64-assembly-kernels) |
| CPU Bandwidth (`-B`) | `src/cpu_bandwidth/` | [src/cpu_bandwidth/](PROJECT_STRUCTURE.md#24-srccpu_bandwidth--standalone-cpu-bandwidth-mode) |
| CPU Latency (`-L`) | `src/cpu_latency/` | [src/cpu_latency/](PROJECT_STRUCTURE.md#25-srccpu_latency--standalone-cpu-latency-mode) |
| Patterns (`-P`) | `src/pattern_benchmark/` | [src/pattern_benchmark/](PROJECT_STRUCTURE.md#29-srcpattern_benchmark--standalone-patterns-mode) |
| TLB Analysis (`-T`) | `src/tlb_analysis/` | [src/tlb_analysis/](PROJECT_STRUCTURE.md#210-srctlb_analysis--standalone-tlb-analysis-mode) |
| Core-to-Core Latency (`-C`) | `src/core_to_core/` | [src/core_to_core/](PROJECT_STRUCTURE.md#22-srccore_to_core--standalone-core-to-core-latency-mode) |
| Metal GPU Bandwidth (`-G`) | `src/gpu_bandwidth/` | [src/gpu_bandwidth/](PROJECT_STRUCTURE.md#27-srcgpu_bandwidth--metal-gpu-bandwidth) |
| Synthetic LLM Memory Profile (`-M`) | `src/llm_memory/` | [src/llm_memory/](PROJECT_STRUCTURE.md#28-srcllm_memory--synthetic-llm-memory-profile) |
| Console, `ProgressReporter`, & JSON transport | `src/output/console/`, `src/output/json/json_output/` | [src/output/](PROJECT_STRUCTURE.md#26-srcoutput--output-layer) ([console](PROJECT_STRUCTURE.md#srcoutputconsole), [json_output](PROJECT_STRUCTURE.md#srcoutputjsonjson_output)) |
| Shared utilities (`DescriptiveStatistics`, SHA-256) | `src/utils/` | [src/utils/](PROJECT_STRUCTURE.md#211-srcutils--shared-utilities) |
| Independent verifiers & plotting helpers | `script-examples/` | [script-examples/](PROJECT_STRUCTURE.md#6-script-examples--run-and-plotting-helpers) |

## 24. GPU Metal Maintenance Policy

macOS/SDK/hardware revalidation gates, methodology-version change triggers, the >10% fixed-work shift investigation rule,
optional-API availability guards, and Instruments counter-audit boundaries are canonically maintained in
[GPU_BANDWIDTH_WHITEPAPER.md](GPU_BANDWIDTH_WHITEPAPER.md#16-maintenance-and-revalidation-policy).
