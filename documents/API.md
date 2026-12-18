# Machine-Readable Command-Line API

This document defines the supported process-level integration contract for the current `memory_benchmark`
implementation. It is the canonical reference for process transport, stream separation, bounded checkpoints,
`build_manifest`, sweep envelopes, all seven mode JSON schemas, consumer acceptance predicates, and independent
artifact verifiers. The generated Doxygen pages document C++ internals; they are not this process API.

Runtime behavior and executable integration tests are authoritative if this document and the implementation differ.
The documented process runtime baseline is macOS 26 or later on Apple Silicon (ARM64).

---

## Table of Contents

1. [Transport support in this revision](#transport-support-in-this-revision)
2. [Invocation and stream contract](#invocation-and-stream-contract)
   - [Output target classification and path policy](#output-target-classification-and-path-policy)
   - [Pre-result failures, help, and exit codes](#pre-result-failures-help-and-exit-codes)
3. [Checkpoints and final snapshots](#checkpoints-and-final-snapshots)
   - [Bounded snapshot cadence and interruption semantics](#bounded-snapshot-cadence-and-interruption-semantics)
   - [Checkpoint lifecycle object](#checkpoint-lifecycle-object)
4. [Result schemas and completion](#result-schemas-and-completion)
   - [Shared encoding, build manifest, and raw timing conventions](#shared-encoding-build-manifest-and-raw-timing-conventions)
   - [GPU historical dialect differences](#gpu-historical-dialect-differences)
   - [Sweep envelope contract (schema 1)](#sweep-envelope-contract-schema-1)
   - [CPU bandwidth schema 1](#cpu-bandwidth-schema-1)
   - [CPU latency schema 1](#cpu-latency-schema-1)
   - [Patterns schema 1](#patterns-schema-1)
   - [TLB analysis schema 5](#tlb-analysis-schema-5)
   - [Core-to-core schema 3](#core-to-core-schema-3)
   - [GPU bandwidth schema 2](#gpu-bandwidth-schema-2)
   - [LLM memory profile schema 2](#llm-memory-profile-schema-2)
5. [LLM schema-1 to schema-2 field map](#llm-schema-1-to-schema-2-field-map)
6. [Independent LLM artifact verifier](#independent-llm-artifact-verifier)
7. [Independent CPU artifact verifiers](#independent-cpu-artifact-verifiers)
8. [Independent TLB artifact verifier](#independent-tlb-artifact-verifier)
9. [Independent core-to-core artifact verifier](#independent-core-to-core-artifact-verifier)
10. [Independent GPU artifact verifier](#independent-gpu-artifact-verifier)
11. [Consumer acceptance procedure](#consumer-acceptance-procedure)
    - [Shell capture and jq inspection examples](#shell-capture-and-jq-inspection-examples)
12. [Compatibility policy](#compatibility-policy)
13. [Benchmark process policy](#benchmark-process-policy)

---

## Transport support in this revision

All result-producing direct benchmark modes and supported parameter sweeps provide the stdout JSON
transport. GPU schema 2 remains a direct-only mode and does not support sweeps.

| Command | Real JSON file | Exact `--output -` stdout transport |
|---|---:|---:|
| Direct `--cpu-bandwidth` | Yes | Yes |
| `--cpu-bandwidth --sweep ...` | Yes | Yes |
| Direct `--cpu-latency` | Yes | Yes |
| `--cpu-latency --sweep ...` | Yes | Yes |
| Direct `--patterns` | Yes | Yes |
| `--patterns --sweep ...` | Yes | Yes |
| Direct `--analyze-tlb` | Yes | Yes |
| `--analyze-tlb --sweep ...` | Yes | Yes |
| Direct `--analyze-core2core` | Yes | Yes |
| `--analyze-core2core --sweep ...` | Yes | Yes |
| Direct `--gpu-bandwidth` | Yes | Yes |
| Direct `--llm-memory` | Yes | Yes |
| `--llm-memory --sweep ...` | Yes | Yes |

GPU schema 2 is a direct-only mode and does not support sweeps. CPU bandwidth, CPU latency, patterns, TLB,
core-to-core, and LLM sweeps all use the shared schema-1 sweep envelope (`base_mode`: `"cpu_bandwidth"`,
`"cpu_latency"`, `"patterns"`, `"analyze_tlb"`, `"analyze_core2core"`, or `"llm_memory"`) and embed each run's
complete nested payload under `runs[].result`.

## Invocation and stream contract

For any result-producing direct benchmark command, or a supported parameter sweep, an output value that is exactly
`-` selects stdout JSON:

```bash
memory_benchmark --cpu-bandwidth --count 5 --buffer-size 512 --output -
```

For example, a sweep emits one final envelope rather than one document per attempted run:

```bash
memory_benchmark --cpu-latency --sweep buffer-size=256,512 --output -
```

A direct GPU command uses the same stream transport with its existing top-level schema 2 payload:

```bash
memory_benchmark --gpu-bandwidth --buffer-size 512 --count 3 --seed 42 --output -
```

A direct LLM command likewise emits its top-level schema 2 payload. CPU decode and prefill each support contiguous or
paged KV:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --iterations 1 --count 3 --seed 42 --output -
```

The capability-gated Metal backend is selected explicitly and accepts decode or prefill with contiguous or paged KV:

```bash
memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 64 --layers 4 --query-heads 8 --kv-heads 2 \
  --head-dim 64 --context-tokens 512 --iterations 1 --count 3 \
  --kv-layout paged --kv-block-tokens 16 --seed 42 --output -
```

Metal paged prefill combines explicit prompt/tile geometry with an explicit block size:

```bash
memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 64 --layers 4 --query-heads 8 --kv-heads 2 \
  --head-dim 64 --phase prefill --prompt-tokens 512 \
  --attention-query-tile-tokens 64 --iterations 1 --count 3 \
  --kv-layout paged --kv-block-tokens 16 --seed 42 --output -
```

A prefill request supplies full-prompt and query-tile geometry instead of decode context:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --phase prefill \
  --prompt-tokens 512 --attention-query-tile-tokens 64 \
  --iterations 1 --count 3 --seed 42 --output -
```

A paged request selects the layout and supplies its required block size in tokens. The layout options may be added to
either a decode or prefill request:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --kv-layout paged --kv-block-tokens 16 \
  --iterations 1 --count 3 --seed 42 --output -
```

`--kv-layout` accepts `contiguous` or `paged` and defaults to `contiguous`. Paged requests require exactly one
`--kv-block-tokens <G>` (or a `kv-block-tokens` sweep); `G` must be positive, a power of two, and at most `UINT32_MAX`.
A value larger than the active phase length is valid. Contiguous requests reject `--kv-block-tokens`. Phase defaults to
decode. Decode requires `--context-tokens` (or a `context-tokens` sweep); prefill requires `--prompt-tokens P` and
`--attention-query-tile-tokens Q` (direct or swept) with `1 <= Q <= P`, and the phase-specific inputs are mutually
exclusive. `--llm-memory-backend` defaults to `cpu`. All eight backend/phase/layout combinations are active: CPU and
Metal each accept decode and prefill with contiguous or paged KV. Metal rejects explicit `--threads`, and no request
receives a backend fallback. `--llm-memory --sweep` supports `context-tokens` (decode), `prompt-tokens` and
`attention-query-tile-tokens` (prefill), and `kv-block-tokens` (paged KV); it requires `--output`, rejects supplying
the matching direct option, defaults `--sweep-max-runs` to `256` (bounded by `2^53 - 1`), and validates every expanded
combination during preflight before execution begins.
Metal capability admission requires a default unified-memory device with Apple7-or-later support, Tier 2 argument
buffers, and `maxBufferLength >= 256 MiB`. The selected MSL 2.3 source must compile, its pipelines must be created, and
the runtime layout probe must pass. Capability absence produces terminal `unsupported` evidence; compiler, pipeline,
resource, or task failures produce terminal `failed`/`invalid` evidence and never authorize CPU fallback.

### Output target classification and path policy

The cold-path `JsonOutputSession` (`src/output/json/json_output/json_output_session.cpp`) classifies the raw `--output`
option value before any path normalization. Long value-taking options accept both space-separated (`--output -`,
`--buffer-size 512`) and inline (`--output=-`, `--output=`, `--buffer-size=512`, `--sweep=buffer-size=128,256`) syntax
across all seven modes, while boolean and primary-mode flags reject inline values and single-dash short options remain
space-separated one-character flags:

- `--output -` (or `--output=-`) selects stdout JSON (`JsonOutputKind::Stdout`);
- an empty value (such as `--output ""` or `--output=`) disables JSON for a direct command (`JsonOutputKind::Disabled`),
  as does omitting `--output`;
- an empty value in a sweep is a missing/invalid required output target;
- every other non-empty value is a file target (`JsonOutputKind::File`), including `./-` and flag-shaped names such as
  `-G`, `-T`, `--analyze-tlb`, `-k`, and `--cache-size`; therefore `--output ./-` writes an ordinary file named `-` in
  the current directory.

Relative file `--output` paths are resolved against the current working directory
(`JsonFilePathPolicy::ResolveAgainstCurrentDirectory`) by CPU bandwidth, CPU latency, patterns, TLB, core-to-core, and
LLM command boundaries, whereas standalone GPU retains the raw path spelling (`JsonFilePathPolicy::PreserveRaw`; see
[GPU historical dialect differences](#gpu-historical-dialect-differences)). All seven modes preserve the raw output
spelling in `configuration.output_file` (with GPU serializing `null` when empty, and the other six modes serializing
`""` for disabled direct output or nested sweep runs) and retain exact captured `argv`. The shared atomic file writer
(`src/output/json/json_output/file_writer.cpp`) creates missing parent directories automatically and remains
sentinel-agnostic.

After successful parsing and mode selection, a supported machine-output command installs its single-owner
`JsonOutputSession` (before banner, QoS, signal scope, sweep dispatch, mappings, or worker/backend creation) and follows
these stream rules:

- `stdout` contains exactly one UTF-8 JSON document, serialized with two-space indentation (`payload.dump(2)`) and
  followed by one trailing newline (`\n`) through a separate stream backed by the retained original `std::cout` buffer;
- ordinary `std::cout` output (banners, configuration, result tables, information) is routed to `std::cerr` for the
  lifetime of the session, alongside warnings and runtime errors;
- synchronous TTY-aware progress reporting (`ProgressReporter`, `src/output/console/progress_reporter.h`) writes
  exclusively to `stderr` strictly between timed benchmark windows with zero background threads, and activates only when
  `isatty(STDERR_FILENO) == 1` and `TERM != "dumb"`, so piped/redirected `stderr` and `--output -` never interleave
  progress output into `stdout` JSON;
- no `-` or `-.tmp` transport file is created by the exact sentinel, and the file-style save confirmation message is
  suppressed on stdout;
- the JSON payload is the mode's existing file-output payload, not a transport-specific wrapper;
- clients consume object keys by name and do not rely on textual key order.

### Pre-result failures, help, and exit codes

Argument parsing and preflight validation can fail before a result state exists. Those failures return a non-zero process
status (`EXIT_FAILURE`), write a concise single-line centralized diagnostic (`Error: ...`) to `stderr` without dumping
full usage text, and leave `stdout` empty. Passing modifier options without a primary mode flag (for example
`--buffer-size 512`, `--seed 42`, or `--threads 1`) likewise fails before output-session creation with a non-zero status,
empty `stdout`, and a centralized `stderr` error; only bare `memory_benchmark` with no arguments prints help to `stdout`
and exits `0`. Help is deliberately human-facing and is accepted uniformly across all seven primary modes, including
`--analyze-tlb --help`: `-h`/`--help` still runs full syntactic, whitelist, duplicate, missing-value, and value-parse
validation first, then prints normal help to `stdout` and exits `0` before required-option checks, semantic validation,
OS queries, timer creation, seed generation, or output-session setup. `--output - --help` (and `--help --output -` or
`--output=- --help`) remains human-facing help to `stdout` and does not promise JSON across all seven modes.

Some runtime setup failures also occur before a schema-valid payload exists. Any sweep runner's early timer-creation
failure, TLB setup, memory-budget, or allocation failures before analysis-state initialization, a GPU backend-factory
failure, and direct LLM pre-finalization failures (backend-factory failure, available-memory overflow, work-plan
draft/finalization failure, Metal preflight plan mismatch, or auxiliary/JSON-output peak-estimation failure) or
`timer-unavailable` before runner-result initialization therefore produce `stderr` plus a non-zero status and leave
`stdout` empty. Once an LLM work plan is finalized, an uninitialized runner failure or setup exception (other than
`timer-unavailable`) still emits one terminal schema-2 `failed` document with non-zero exit status. After the LLM runner
has initialized a representable result, a selected Metal backend that fails its runtime capability check emits one
terminal schema-2 `unsupported` document; runtime compiler, pipeline, resource, or task failures emit a terminal
schema-2 `failed` run with failed or invalid measurement evidence as applicable. All return non-zero, and none is
retried on CPU. Once a mode has initialized a representable result, graceful interruption or a normal runtime failure
emits the available partial, interrupted, error, failed, or unsupported payload. Core-to-core measurement failures, TLB
measurement errors, GPU post-initialization failures, and LLM runner, backend-task, checksum, or checkpoint failures
fall on this status-bearing path. Initialized failed payloads retain their non-zero process status; established
graceful-interruption paths (`SIGINT`/`SIGTERM`) may return `EXIT_SUCCESS` (`0`) but are not complete conclusions.

An observable final serialization, write, or flush failure returns `EXIT_FAILURE` and reports its diagnostic to `stderr`
without changing the already-computed measurement state. Any `stdout` bytes from that failed transfer are not an
acceptable result document.

Abrupt process termination, a crash, `SIGKILL`, or an unusable stdout pipe cannot guarantee a final document. Version 1
does not install a process-wide `SIGPIPE` policy.

## Checkpoints and final snapshots

Real file targets retain their mode-specific atomic persistence behavior:

- direct `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-core2core`, `--gpu-bandwidth`, and `--llm-memory`
  commands atomically snapshot bounded completed-loop progress and command terminal as specified below;
- direct `--analyze-tlb` file targets atomically checkpoint at completed pass boundaries (`base`, plus non-empty
  `refinement` and `validation` passes) and command terminal (`component_identities.run_policy_version:
  "bounded-pass-snapshots-v1"`, `checkpoint_lifecycle.checkpoint_policy: "bounded-loop-snapshots"`,
  `snapshot_interval_loops: 1`);
- parameter sweeps atomically checkpoint their combined envelope after each attempted run and also checkpoint a terminal
  zero-attempt envelope when the run plan is empty or interruption is observed before a run;
- a temporary `<target>.tmp` file in the same directory is written, flushed, closed, and atomically renamed over the
  destination (`file_writer.cpp`); a failed open/write/flush/close/rename removes the temporary file and preserves the
  preceding destination when possible.

Stdout is final-only. Intermediate sweep checkpoint requests are successful lazy no-ops: their payload builders
are not invoked, while all logical state changes, stop observations, counters, cleanup, and final result construction
still occur. Direct CPU bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, and LLM modes skip intermediate
snapshot preparation on stdout while preserving task-boundary stop observations
(`stdout_intermediate_checkpoints_are_lazy: true`). The command serializes one terminal snapshot after orchestration
finishes. Stdout is not JSON Lines and never contains a sequence of checkpoint documents.

### Bounded snapshot cadence and interruption semantics

For direct CPU bandwidth, CPU latency, patterns, core-to-core, GPU, and LLM file targets, let `N = planned_loops` and
`K = max(1, ceil(N / 8))`, calculated without addition overflow (`calculate_bounded_snapshot_interval_loops()` in
`src/core/audit/checkpoint_policy.h`). File targets write `"progress"` after every `K`-th fully completed loop when
`(loop_index + 1) < N`, at most eight times, and one command-terminal `"terminal"` snapshot on success, graceful
interruption, or representable failure (after resource release in GPU and LLM). The cadence gives at most 4/7/9 normal
snapshots for `N = 3/12/48`. One late command exception after successful terminal persistence may write one
`late-command-error-correction` failure snapshot; a failed checkpoint is terminal (`checkpoint_failed: true`,
`status: "failed"`, `reason_code: "checkpoint-write-failed"`, `run_accepted: false`) and is never retried or followed
by a disguised final write.

An abrupt exit can lose up to `K` completed loops of truly completed measurement attempts after the last successful
snapshot (up to `3K` attempts for 3-operation/3-scenario modes `-C`, `-G`, `-M`; `K * scheduled_targets * 3` for `-B`;
`K * scheduled_targets` for `-L`; `K * active_patterns * 3` for `-P`), including while its replacement is in progress.
Unstarted tail placeholders do not count toward this bound. Before the first successful snapshot there may be no file.
Graceful `SIGINT`/`SIGTERM` uses task-level completion-wins: a started logical task finishes its timed/validation phase
and retains its valid measurement if it succeeds, remaining unstarted slots are finalized as `interrupted` with `null`
metrics, and terminal persistence writes the interrupted snapshot. A real runtime, validation, or checkpoint error takes
precedence over interruption. `SIGKILL` or a crash does not promise terminal output. Atomic rename does not imply
power-loss durability. Stop checks remain at each existing task/terminal boundary even when a snapshot is skipped.
Stdout builds one final DOM; disabled output builds none.

### Checkpoint lifecycle object

Every auditable direct mode exports the shared 10-key `checkpoint_lifecycle` object
(`build_checkpoint_lifecycle_json()` in `src/core/audit/checkpoint_policy.h`) in canonical key order:

| Field | Type / Value | Semantics |
|---|---|---|
| `checkpoint_failed` | `boolean` | `true` if any file checkpoint failed (terminal, never retried). |
| `observation_point` | `"before-current-snapshot-preparation"` | Fixed observation boundary for the prior-count fields. |
| `prior_file_writer_attempts` | `integer` | Count of file-writer entries before preparing this snapshot. |
| `prior_successful_file_writes` | `integer` | Count of successful atomic file replacements before preparing this snapshot. |
| `current_request` | `"progress" \| "terminal" \| "late-command-error-correction" \| "none"` | Reason this snapshot was requested. |
| `current_persistence_success` | `null` | Always `null` because a snapshot cannot attest to its own future write. |
| `snapshot_interval_loops` | `integer` | `K = max(1, ceil(N / 8))` (`1` for pass-boundary `-T`). |
| `checkpoint_policy` | `"bounded-loop-snapshots"` | Shared bounded snapshot policy identifier. |
| `file_checkpoint_failure_is_terminal_and_not_retried` | `true` | Contract invariant. |
| `stdout_intermediate_checkpoints_are_lazy` | `true` | Contract invariant. |

The prior counts observe writer entry and successful return before this snapshot, not the current write's eventual
success. Payload-builder failure is not writer entry; stdout and disabled no-ops are not file writes. For a successful
`N = 3` file command the terminal document normally reports `2` prior successes (or `3` if a progress write occurred at
every loop before terminal), never self-inclusive of the current write. No extra write is made just to count itself. A
retained prior snapshot cannot attest to a future write/cleanup failure; final collection must retain actual process
outcome and terminal context. Nested sweep runs collect their mode payloads in memory without intra-run file snapshots
(`prior_file_writer_attempts: 0`, `prior_successful_file_writes: 0`), while the enclosing schema-1 sweep envelope
performs atomic per-run file checkpoints or final-only stdout emission.

Use a real file target when crash-resilient intermediate checkpoints are required.

## Result schemas and completion

The stdout transport reuses the current mode payload and does not add a transport-version field. Process transport
contract version 1 first appears in software version `0.62.0`.

| Payload | Schema authority | A command result is complete only when |
|---|---|---|
| CPU bandwidth | `mode == "cpu_bandwidth" && schema_version == 1` | `methodology_version == "cpu-bandwidth-v1-arm64-calibrated-seeded-balanced"`, `component_identities` match, `status == "complete"`, `results_complete == true`, `run_accepted == true`, `configuration.output_file` is a string, and every planned measurement is `measured` |
| CPU latency | `mode == "cpu_latency" && schema_version == 1` | `methodology_version == "cpu-latency-v1-arm64-calibrated-seeded-balanced"`, `component_identities` match, `status == "complete"`, `results_complete == true`, `run_accepted == true`, `configuration.output_file` is a string, and every planned measurement is `measured` |
| Patterns | `mode == "patterns" && schema_version == 1` | `methodology_version == "patterns-v1-arm64-phase-calibrated-seeded-balanced"`, `component_identities` match, `status == "complete"`, `results_complete == true`, `run_accepted == true`, `configuration.output_file` is a string, and every scheduled measurement is `measured` |
| TLB | `mode == "analyze_tlb" && schema_version == 5` | `methodology_version == "tlb-analysis-v5-arm64-paired-seeded-audited"`, `component_identities` match, `status == "complete"`, `results_complete == true`, `run_accepted == true`, `conclusions_valid == true`, `configuration.output_file` is a string, and every measurement in `measurement_records[]` is `measured` |
| Core-to-core | `mode == "analyze_core2core" && schema_version == 3` | `methodology_version == "core2core-v4-arm64-calibrated-balanced-128b-audited"`, `component_identities` match, `status == "complete"`, `results_complete == true`, `run_accepted == true`, `configuration.output_file` is a string, and every scenario and planned loop record is `measured` |
| GPU | `mode == "gpu_bandwidth" && schema_version == 2` | `methodology_version == "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"`, `component_identities` match, `status == "complete"`, `results_complete == true`, `run_accepted == true`, `configuration.output_file` is a string, and every planned measurement is `measured` |
| LLM memory profile | `mode == "llm_memory" && schema_version == 2` | Requested backend/phase/layout match, methodology and run-policy match the exact identities, `status == "complete"`, `results_complete == true`, `run_accepted == true`, and every planned measurement is `measured` |
| CPU bandwidth / CPU latency / pattern / TLB / core-to-core / LLM sweep | `configuration.sweep_schema_version == 1` | `status == "complete" && conclusions_valid == true` |

Command completeness does not make every optional metric available. A selected CPU bandwidth or CPU latency target metric
must have its measured/accepted state, a non-null aggregate `value`, and (for `--compare-locality`) non-null
`aggregates.locality_comparison`. In `patterns`, `strided_2mb` is intentionally published with `status == "skipped"`
(`reason_code == "buffer-too-small-for-stride-transition"`) in `resolved_plan.patterns.strided_2mb` and
`aggregates.patterns.strided_2mb.<op>` (and omitted from `measurements[]`) when `buffer_bytes < 2 MiB + 32 B`, while the
command remains complete; consumers of a particular pattern/operation metric must require
`aggregates.patterns.<kind>.<op>.status == "measured"` and a non-null `value`. TLB consumers must also honor the
selected detection/evidence fields. Core-to-core affinity-scenario conclusions additionally require
`interpretation.affinity_hint_comparison_interpretable == true`. Position-balanced comparisons additionally require
`operation_order_balance_complete == true` (in `cpu_bandwidth`, `patterns`, and `gpu_bandwidth`),
`pattern_order_balance_complete == true` (in `patterns`), `target_order_balance_complete == true` (in `cpu_bandwidth`
and `cpu_latency`), and `scenario_order_balance_complete == true` (in `analyze_core2core` and `llm_memory`).

Graceful interruption or runtime failure after a representable result state has been initialized emits the available
partial, interrupted, error, or failed JSON snapshot. The execution status and payload are independent: a non-zero
status must not cause a caller to discard evidence without parsing it. Exit status zero is used for human help,
complete execution, and established graceful-interruption paths; it alone does not prove that JSON conclusions are
complete.

### Shared encoding, build manifest, and raw timing conventions

- **Ordered JSON & descriptive statistics:** All payloads use `nlohmann::ordered_json` for deterministic key order.
  Aggregate `value` is a single measured loop or median P50 (`values` contains only measured loop headlines). Descriptive
  statistics retain `sample_count`, `average`, `min`, `max`, `median`, `p90`, `p95`, `p99` (linear interpolation at
  `(n - 1) * p`), sample `stddev` (`n - 1`; singleton `0`), `coefficient_of_variation_pct`, and
  `median_absolute_deviation`. Empty populations serialize `null` statistics/headlines, never numeric `0`.
- **Integer vs decimal-string encoding:** Potentially large byte counts, capacities, block/table/lookup counts,
  token-visit counts, 64-bit seeds, checksum states, Mach ticks, and registry IDs use canonical unsigned decimal strings
  (`0` or `[1-9][0-9]*`). Bounded small inputs, indices, work units, and timebase integers remain JSON integer numbers
  below `2^53`, never booleans or coerced strings. Non-finite floating observations serialize as `null`, never `NaN` or
  `Infinity`. Known zero is `"0"` or `0` by fixed field type; unavailable/inapplicable values are `null`.
- **Status vs reason-code tokens:** Across `-B`, `-L`, `-P`, `-T`, `-C`, and `-M`, multiword status tokens use
  underscores (`not_started`, `not_run`), while multiword stable reason codes and duration-quality tokens use hyphens.
  `-G` preserves its historical hyphenated status tokens (see [GPU historical dialect differences](#gpu-historical-dialect-differences)).
- **`build_manifest` (version 1):** Always present in all seven modes (`src/core/audit/build_manifest.cpp`). Its 12 keys
  are `manifest_version` (`1`), `status` (`"available"`, `"partial"`, or `"unavailable"`), `reason_code` (`"valid"`,
  `"build-fields-unavailable"`, `"binary-hash-unavailable"`, or `"build-provenance-not-provided"`), `binary_sha256`,
  `git_commit`, `git_dirty`, `compiler`, `compile_flags` (`cxxflags`, `test_cxxflags`, `asflags`), `link_flags`
  (including frameworks), `target_arch`, `sdk`, and `min_os`. Make regenerates `.build-provenance.h` via Python 3 when
  build inputs change. A source archive without Git metadata records null Git fields and `status: "partial"` with
  `build-fields-unavailable`; it never consults the run directory's Git state. The command streams `binary_sha256` once
  before tasks from the executable path; read failure leaves `binary_sha256: null` with `status: "partial"` and
  `binary-hash-unavailable`. A caller supplying no manifest retains `status: "unavailable"`,
  `reason_code: "build-provenance-not-provided"`, and all null provenance fields. `software.version` (`SOFTVERSION` in
  `src/core/config/version.h`) remains separate provenance. `build_manifest` is a file binding, not signed attestation of
  executed machine code; executable replacement during capture is outside the claim.
- **CPU raw Mach timing (`cpu_raw`):** CPU measurements and excluded calibration attempts (`-B`, `-L`, `-P`, `-T`, `-C`,
  and CPU `-M`) retain original Mach clock boundaries in `cpu_raw` (e.g., `execution.timing.cpu_raw`,
  `calibration_cpu_raw`, `headline_cpu_raw`, `pilot_cpu_raw`): `start_ticks`, `stop_ticks`, and `delta_ticks` as uint64
  decimal strings and `timebase_numer` and `timebase_denom` as uint32 JSON integers. `null` means no captured snapshot;
  older LLM schema-2 artifacts may omit this optional field. The shared timer captures start and stop with one clock read
  each, computes `delta = (stop - start) mod 2^64` (at most one wrap assumed), and evaluates
  `elapsed_seconds = (double(delta) * double(numer) / double(denom)) / 1e9` (floating multiplication avoids integer
  overflow). Zero delta or numerator produces `0` and cannot admit a measurement; a zero denominator rejects timer
  creation (or defensively returns `0` if externally corrupted). A new start clears the prior snapshot. Invalid
  measurements keep diagnostic elapsed and any original raw snapshot while retaining null headline/rate fields. Metal
  paths have null CPU raw evidence and retain GPU timestamps (`GPUStartTime`/`GPUEndTime`).

### GPU historical dialect differences

Standalone GPU bandwidth (`-G` / `--gpu-bandwidth`, schema 2) predates the later schema-1/3/5 unification and retains
five intentional runtime dialect differences. Consumers handling multiple modes must account for these exact runtime
behaviors:

| Aspect | `-G` (`gpu_bandwidth`, schema 2) | Other 6 modes (`-B`, `-L`, `-P`, `-T`, `-C`, `-M`) |
|---|---|---|
| **Multiword status tokens** | Hyphenated: run status `"not-started"`, measurement/phase status `"not-run"`, validation status `"not-run-timer-invalid"` | Underscored: run status `"not_started"`, measurement status `"not_run"` |
| **File path resolution policy** | `JsonFilePathPolicy::PreserveRaw` (retains relative path spelling as given) | `JsonFilePathPolicy::ResolveAgainstCurrentDirectory` (resolves relative paths against CWD) |
| **`configuration.output_file` when empty** | Serializes `null` when `config.output_file` is empty (e.g., in-memory/disabled build); non-empty targets (including `"-"`) serialize as string | Serializes `""` when JSON is disabled or inside a nested sweep run; non-empty targets (including `"-"`) serialize as string |
| **Rejected / unallocated `loop_records` & `measurements`** | `measurements: []`, `loop_records: []`, and `counters.planned_measurements: 0` whenever `backend.allocation.status != "success"` (document does not grow with `--count`). When allocated, `loop_records[].measurements` embeds full measurement objects. | Rejected `-B`/`-L` plans emit `measurements: []` and `counters.planned_measurements: 0`, while `loop_records` keeps `loop_count` entries with empty `planned_order`, `realized_order`, and `measurement_indexes`. When scheduled, `loop_records[]` uses `measurement_indexes` (integer indices). |
| **Sweep support** | Direct-only; `--sweep` is unsupported | Supported via shared schema-1 sweep envelope (`configuration.sweep_schema_version == 1`) |

### Sweep envelope contract (schema 1)

CPU bandwidth, CPU latency, patterns, TLB, core-to-core, and LLM sweeps all emit the shared schema-1 sweep envelope
(`src/core/sweep/sweep_runner.cpp`):

```json
{
  "status": "complete",
  "status_reason": null,
  "planned_runs": 6,
  "attempted_runs": 6,
  "completed_runs": 6,
  "conclusions_valid": true,
  "configuration": {
    "mode": "sweep",
    "sweep_schema_version": 1,
    "base_mode": "cpu_latency",
    "run_count": 6,
    "sweep_max_runs": 256,
    "sweep_parameters": {
      "buffer-size": [256, 512, 1024],
      "latency-stride-bytes": [64, 256]
    }
  },
  "runs": [
    {
      "index": 0,
      "status": "complete",
      "status_reason": null,
      "parameters": {
        "buffer-size": 256,
        "latency-stride-bytes": 64
      },
      "result": { "...": "Nested mode JSON payload with configuration.output_file == \"\"" }
    }
  ],
  "execution_time_sec": 123.4,
  "timestamp": "YYYY-MM-DDTHH:MM:SSZ",
  "version": "<software-version>"
}
```

Authoritative sweep rules:

- **Completeness predicate:** The authoritative schema-1 sweep acceptance predicate is
  `configuration.sweep_schema_version == 1 && status == "complete" && conclusions_valid == true`. Producers maintain
  `completed_runs == planned_runs` whenever they emit a complete envelope with valid conclusions; consumers may check
  that equality separately as a defensive producer-consistency check, but it is not an additional schema-1 acceptance
  predicate.
- **Checkpointing & prefix stop:** Every attempted run is retained and `attempted_runs == runs.size()`. A file target
  atomically checkpoints the envelope after each attempted run and also checkpoints a terminal zero-attempt envelope
  when the run plan is empty or interruption is observed before a run (`status: "interrupted"`,
  `status_reason: "interruption-requested-before-run"`, `EXIT_SUCCESS`). Stdout preserves that logical cadence lazily
  and serializes only the terminal envelope. The first incomplete, interrupted, or failed nested run stops further sweep
  runs.
- **Preflight vs nested runtime rejection:** Sweeps preflight every expanded combination before run `0` against one
  system snapshot and write no document when preflight rejects a combination. Each nested run rebuilds its plan from
  freshly captured system information, so a plan rejected only at execution time (for example `memory-budget-exceeded`
  after available memory dropped) is embedded as the mode's failed document shape and ends the sweep.
- **Nested classification (`classify_sweep_nested_completion()`):** Each `runs[].result` retains its nested mode's own
  schema version and completeness contract and records `configuration.output_file: ""` because the enclosing envelope
  owns persistence:
  - `cpu_bandwidth` (`SweepNestedMode::CpuBandwidth`): integer non-boolean `schema_version == 1`,
    `mode == "cpu_bandwidth"`, `status == "complete"`, `results_complete == true`, `run_accepted == true`, non-empty
    `measurements[]` with every entry `status == "measured"`.
  - `cpu_latency` (`SweepNestedMode::CpuLatency`): integer non-boolean `schema_version == 1`, `mode == "cpu_latency"`,
    `status == "complete"`, `results_complete == true`, `run_accepted == true`, non-empty `measurements[]` with every
    entry `status == "measured"` (and all paired `locality_comparison.rounds[]` when `compare_locality` is true).
  - `patterns` (`SweepNestedMode::Patterns`): integer non-boolean `schema_version == 1`, `mode == "patterns"`,
    `status == "complete"`, `results_complete == true`, `run_accepted == true`, non-empty `measurements[]` with every
    scheduled measurement `status == "measured"`.
  - `analyze_tlb` (`SweepNestedMode::TlbAnalysis`): integer non-boolean `schema_version == 5`, `mode == "analyze_tlb"`,
    `status == "complete"`, `results_complete == true`, `run_accepted == true`.
  - `analyze_core2core` (`SweepNestedMode::CoreToCore`): integer non-boolean `schema_version == 3`,
    `mode == "analyze_core2core"`, `status == "complete"`, `results_complete == true`, `run_accepted == true`.
  - `llm_memory` (`SweepNestedMode::LlmMemory`): integer non-boolean `schema_version == 2`, `mode == "llm_memory"`,
    `status == "complete"`, `results_complete == true`, `run_accepted == true`, non-empty `measurements[]` with every
    planned entry `status == "measured"`.
- **Non-complete nested outcomes:** Complete, partial, interrupted, and failed current evidence remains classifiable and
  retained rather than discarded. A non-zero nested execution that initialized a result remains in `runs[].result`
  (attempt status `"failed"`). Nested `status == "unsupported"` or `"failed"` maps to a failed sweep attempt preserving
  the nested `reason_code` (or mode fallback `nested-<mode>-run-failed` / `nested-<mode>-run-unsupported`);
  `"interrupted"` maps to an interrupted attempt (fallback `nested-<mode>-run-interrupted`); incomplete results map to
  partial (`nested-<mode>-result-incomplete`). For CPU bandwidth, CPU latency, patterns, and LLM sweeps, a
  pre-initialization failure records `result: null` with its stable `status_reason`, and an interruption during
  pre-runner work-plan/table/resource preparation records `status: "interrupted"`,
  `status_reason: "preparation-interrupted"`, `result: null`, and exit status `0`. Legacy standard schema-3/2 and
  legacy pattern schema-3 payloads are removed and unsupported.

### CPU bandwidth schema 1

Producer: `src/cpu_bandwidth/cpu_bandwidth_json.cpp`.
Top-level keys (26, in canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, methodology_version, software, build_manifest,
configuration, resolved_plan, memory_budget, calibration, measurements,
aggregates, status, reason_code, results_complete, run_accepted,
interpretation, diagnostic, interruption_requested,
operation_order_balance_complete, target_order_balance_complete,
seeds, counters, checkpoint_lifecycle, loop_records, environment,
quality_warnings
```

Abbreviated structural illustration:

```json
{
  "schema_version": 1,
  "mode": "cpu_bandwidth",
  "methodology_version": "cpu-bandwidth-v1-arm64-calibrated-seeded-balanced",
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": { "...": "provenance + binary_sha256" },
  "configuration": {
    "buffer_size_mb": 512,
    "custom_cache_size_kb": null,
    "requested_workers": 10,
    "available_workers": 10,
    "worker_source": "auto",
    "iterations": null,
    "work_policy": "automatic_calibration",
    "loop_count": 3,
    "non_cacheable": false,
    "base_seed_uint64_decimal": "424242",
    "seed_source": "user",
    "output_file": "cpu_bw.json",
    "argv": ["./memory_benchmark", "--cpu-bandwidth", "..."],
    "resolved_sources": { "...": "default|explicit" }
  },
  "resolved_plan": {
    "component_identities": {
      "version": "cpu-bandwidth-components-v1",
      "work_plan_version": "cpu-bandwidth-work-plan-v1",
      "buffer_pattern_version": "cpu-bw-buffer-pattern-v1",
      "read_checksum_version": "cpu-bw-read-checksum-v1",
      "run_policy_version": "bounded-loop-snapshots-v1"
    },
    "targets": { "main_memory": { "...": "bytes, effective_workers, worker_spans[]" } },
    "operation_plans": ["..."]
  },
  "memory_budget": { "...": "strict peak admission" },
  "calibration": { "excluded_from_results": true, "attempts": { "...": "..." } },
  "measurements": ["..."],
  "aggregates": {
    "targets": {
      "main_memory": {
        "read": { "accepted_measurement_ids": [0, 1, 2], "value": 105.2, "statistics": { "...": "..." }, "quality": { "...": "..." } },
        "write": { "...": "..." },
        "copy": { "...": "..." }
      }
    }
  },
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "interpretation": { "dram_residency": "unverified", "cache_residency": "unverified" },
  "operation_order_balance_complete": true,
  "target_order_balance_complete": true,
  "checkpoint_lifecycle": { "...": "..." }
}
```

Contract details:

- **Validation & acceptance:** `measurements[]` carry `plan_ref`, `bandwidth_gb_s`, `completed_passes`,
  `completed_exact_payload_bytes`, `execution.timing.cpu_raw`, `execution.write_pattern_uint64_decimal`,
  `execution.checksum`, and ordered 5-entry `execution.validation.checks[]` (`post-validation-structure`, `read-checksum`,
  `write-final-full-buffer`, `copy-final-full-buffer`, `src-readonly-protection`). `results_complete` requires every
  planned measurement to be `measured`; `run_accepted` additionally requires `status == "complete"`,
  `!checkpoint_failed`, valid `cpu_raw` / `elapsed_seconds`, and valid checksum/cold-validation `checks[]`.
- **Rejected work plan (`resolved_plan.valid == false`):** When planning rejects the request (for example
  `measurement-limit-exceeded`, `work-cap-exceeded`, or `memory-budget-exceeded`), a direct run exits non-zero and
  still writes one terminal `status: "failed"` document with top-level `reason_code == resolved_plan.reason_code`,
  `results_complete: false`, and `run_accepted: false`. No targets are scheduled: `resolved_plan.targets`,
  `resolved_plan.resources`, `resolved_plan.frozen_plan_refs`, `calibration.attempts`, and `aggregates.targets` are
  `{}`, `resolved_plan.operation_plans` and `measurements` are `[]`, `counters.planned_measurements` is `0`,
  `seeds.buffer_domain_seeds` carries only `pre_copy_sentinel_uint64_decimal`, and `loop_records` keeps `loop_count`
  entries whose `planned_order`, `realized_order`, and `measurement_indexes` are empty (growing with `--count` only).
  `resolved_plan.plan_identity` is `"cpu-bandwidth-work-plan-v1|invalid"` when rejection precedes identity construction
  and the resolved identity otherwise. `memory_budget` reflects how far planning got: a pre-budget rejection keeps the
  unevaluated default (`valid: false`, `reason_code: "memory-budget-overflow"`, zero byte fields), a budget rejection
  carries the failing verdict, and a post-admission rejection (explicit `--iterations` `work-cap-exceeded`) keeps the
  admitted verdict (`valid: true`, `reason_code: "within-memory-budget"`). The authoritative rejection reason is always
  `resolved_plan.reason_code`.
- **Quality warnings (`quality_warnings[]`):** Deduplicated subset of `environment-not-nominal`,
  `main-thread-qos-not-applied`, `worker-qos-not-applied`, `madvise-random-not-applied`,
  `<target>-<operation>-duration-<quality>` (only when `--iterations` is omitted), and `<target>-<operation>-high-cv`
  (`n >= 3` and `CV > 5.0%`).
- **Bundled `script-examples/` compatibility:** Bundled standard-memory scripts require `schema_version == 1`, expected
  `mode` and `methodology_version`, non-empty `software.version` (provenance only), string `configuration.output_file`,
  `status == "complete"`, `results_complete == true`, `run_accepted == true`, and expected types for consumed fields.

### CPU latency schema 1

Producer: `src/cpu_latency/cpu_latency_json.cpp`.
Top-level keys (26, in canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, methodology_version, software, build_manifest,
configuration, resolved_plan, memory_budget, calibration, measurements,
locality_comparison, aggregates, status, reason_code, results_complete,
run_accepted, interpretation, diagnostic, interruption_requested,
target_order_balance_complete, seeds, counters, checkpoint_lifecycle,
loop_records, environment, quality_warnings
```

Abbreviated structural illustration:

```json
{
  "schema_version": 1,
  "mode": "cpu_latency",
  "methodology_version": "cpu-latency-v1-arm64-calibrated-seeded-balanced",
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": { "...": "provenance + binary_sha256" },
  "configuration": {
    "buffer_size_mb": 512,
    "custom_cache_size_kb": null,
    "iterations": null,
    "work_policy": "automatic_calibration",
    "loop_count": 3,
    "latency_samples": 1000,
    "latency_stride_bytes": 256,
    "latency_chain_mode": "auto",
    "latency_tlb_locality_kb": 1024,
    "compare_locality": false,
    "non_cacheable": false,
    "base_seed_uint64_decimal": "424242",
    "seed_source": "user",
    "output_file": "cpu_lat.json",
    "argv": ["./memory_benchmark", "--cpu-latency", "..."]
  },
  "resolved_plan": {
    "component_identities": {
      "version": "cpu-latency-components-v1",
      "work_plan_version": "cpu-latency-work-plan-v1",
      "chain_generator_version": "splitmix64-fisher-yates-rejection-v1",
      "chain_version": "cpu-latency-chain-v1",
      "run_policy_version": "bounded-loop-snapshots-v1"
    },
    "chain_identities": { "l1": { "...": "..." }, "l2": { "...": "..." }, "main_memory": { "...": "..." } },
    "target_plans": ["..."],
    "frozen_plan_refs": { "...": "..." }
  },
  "locality_comparison": null,
  "aggregates": {
    "targets": {
      "main_memory": {
        "accepted_measurement_ids": ["..."],
        "value": 84.2,
        "statistics": { "...": "..." },
        "quality": { "...": "..." },
        "pooled_sample_distribution": {
          "semantics": "pooled-separate-sample-window-distribution",
          "values_ns": ["..."],
          "statistics": { "...": "..." }
        }
      }
    },
    "locality_comparison": null
  },
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "interpretation": { "dram_residency": "unverified", "cache_residency": "unverified" },
  "target_order_balance_complete": true,
  "checkpoint_lifecycle": { "...": "..." }
}
```

Sample-window and `--compare-locality` aggregate excerpt:

```json
"aggregates": {
  "targets": {
    "main_memory": {
      "accepted_measurement_ids": [1, 3, 5],
      "value": 84.2,
      "statistics": { "median": 84.2, "coefficient_of_variation_pct": 0.8, "median_absolute_deviation": 0.5 },
      "pooled_sample_distribution": {
        "semantics": "pooled-separate-sample-window-distribution",
        "values_ns": [83.1, 84.0, 85.2],
        "statistics": { "median": 84.0, "p95": 85.08 }
      }
    }
  },
  "locality_comparison": {
    "locality_16k_latency_ns": 23.1,
    "global_random_latency_ns": 91.4,
    "locality_latency_delta_ns": 68.3
  }
}
```

Contract details:

- **Measurements & encoding:** Each measured entry preserves `plan_ref`, `latency_ns`, integer `completed_accesses` and
  `completed_chain_cycles` (`<= 2^53 - 1`), `final_pointer_verification` (`expected_node: 0`, `actual_node`, `valid`),
  optional `sample_windows` (`null` when `--latency-samples 0`; includes `timebase`, `sample_count`, decimal-string
  `sample_delta_ticks[]`, `samples_ns`, and `validation.end_node_indices`), `execution.timing.cpu_raw`, and ordered
  5-entry `execution.validation.checks[]`. `counters.planned_accesses`, `counters.completed_accesses`,
  `resolved_plan.targets.<t>.bytes`, `chain_seed_uint64_decimal`, Mach ticks, and `sample_delta_ticks[]` are canonical
  unsigned decimal strings.
- **Paired locality comparison (`--compare-locality`):** `locality_comparison.rounds[]` records `3 * loop_count` paired
  rounds (`locality_16k` and `locality_global`), all of which must be measured for `run_accepted == true`.
  `aggregates.locality_comparison.locality_latency_delta_ns` is `global_random_latency_ns - locality_16k_latency_ns`
  (`median(global) - median(16k)`) and must not be interpreted as an isolated page walk. An interrupted, invalid, or
  failed measurement has `latency_ns: null` and an explicit `reason_code`.
- **Rejected work plan (`resolved_plan.valid == false`):** Same terminal `status: "failed"` structure as CPU bandwidth
  (`resolved_plan.targets`, `resolved_plan.resources`, `resolved_plan.chain_identities`,
  `resolved_plan.frozen_plan_refs`, `calibration.attempts`, `aggregates.targets`, and `seeds.target_domain_seeds` are
  `{}`, `resolved_plan.target_plans` and `measurements` are `[]`, `counters.planned_measurements` is `0`, and
  `loop_records` keeps `loop_count` empty entries). With `--compare-locality`, `locality_comparison` stays an object
  with empty `rounds` and `aggregates.locality_comparison` stays an object with `null` values.
  `resolved_plan.plan_identity` is `"cpu-latency-work-plan-v1|invalid"` when rejection precedes identity construction.
- **Quality warnings (`quality_warnings[]`):** Deduplicated subset of `environment-not-nominal`,
  `main-thread-qos-not-applied`, `madvise-random-not-applied`, `<target>-duration-<quality>` (only when `--iterations`
  is omitted), and `<target>-high-cv` (`n >= 3` and `CV > 7.5%`).

### Patterns schema 1

Producer: `src/pattern_benchmark/patterns_json.cpp`.
Top-level keys (26, in canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, methodology_version, software, build_manifest,
configuration, resolved_plan, memory_budget, calibration, measurements,
aggregates, status, reason_code, results_complete, run_accepted,
interpretation, diagnostic, interruption_requested,
operation_order_balance_complete, pattern_order_balance_complete,
seeds, counters, checkpoint_lifecycle, loop_records, environment,
quality_warnings
```

Abbreviated structural illustration:

```json
{
  "schema_version": 1,
  "mode": "patterns",
  "methodology_version": "patterns-v1-arm64-phase-calibrated-seeded-balanced",
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": { "...": "provenance + binary_sha256" },
  "configuration": {
    "buffer_size_mb": 512,
    "requested_workers": 10,
    "available_workers": 10,
    "worker_source": "auto",
    "iterations": null,
    "work_policy": "automatic_calibration",
    "loop_count": 3,
    "non_cacheable": false,
    "base_seed_uint64_decimal": "424242",
    "seed_source": "user",
    "output_file": "patterns.json",
    "argv": ["./memory_benchmark", "--patterns", "..."],
    "resolved_sources": { "buffer_size": "default|explicit|sweep", "workers": "auto|explicit|sweep", "iterations": "auto|explicit", "seed": "generated|explicit" }
  },
  "resolved_plan": {
    "valid": true,
    "reason_code": "valid",
    "plan_identity": "patterns-work-plan-v1|...",
    "component_identities": {
      "version": "patterns-components-v1",
      "work_plan_version": "patterns-work-plan-v1",
      "buffer_pattern_version": "patterns-buffer-pattern-v1",
      "read_checksum_version": "patterns-read-checksum-v1",
      "random_index_generator_version": "splitmix64-coprime-fisher-yates-v1",
      "run_policy_version": "bounded-loop-snapshots-v1"
    },
    "patterns": {
      "sequential_forward": { "...": "..." },
      "sequential_reverse": { "...": "..." },
      "strided_64": { "...": "..." },
      "strided_4096": { "...": "..." },
      "strided_16384": { "...": "..." },
      "strided_2mb": {
        "enabled": true,
        "status": "active",
        "reason_code": "active",
        "access_size_bytes": 32,
        "stride_bytes": 2097152,
        "phase_period_passes": 65536,
        "native_page_size_bytes": 16384,
        "stride_equals_native_page_size": false,
        "large_page_backing_verified": false,
        "large_page_backing_status": "not-verified",
        "effective_workers": 10,
        "worker_spans": ["..."]
      },
      "random": { "...": "includes random_workload.random_indices_sha256" }
    },
    "resources": { "src": { "...": "read_only_protected: true" }, "dst": { "...": "..." }, "random_index_table_bytes": "...", "random_validation_index_bytes": "..." },
    "operation_plans": ["..."],
    "frozen_plan_refs": { "strided_2mb": { "read": 0, "write": 1, "copy": 2 } }
  },
  "memory_budget": { "...": "strict peak admission" },
  "calibration": { "excluded_from_results": true, "attempts": { "...": "..." } },
  "measurements": ["..."],
  "aggregates": {
    "patterns": {
      "strided_2mb": {
        "read": { "status": "measured", "reason_code": "measured", "accepted_measurement_ids": ["..."], "value": 12.34, "relative_to_forward_pct": 10.5, "statistics": { "...": "..." }, "quality": { "...": "..." } },
        "write": { "...": "..." },
        "copy": { "...": "..." }
      }
    }
  },
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "interpretation": { "dram_residency": "unverified", "cache_residency": "unverified", "large_page_backing_verified": false },
  "diagnostic": null,
  "interruption_requested": false,
  "operation_order_balance_complete": true,
  "pattern_order_balance_complete": false,
  "seeds": { "base_seed_uint64_decimal": "424242", "source": "user", "domain_seeds": { "...": "..." } },
  "counters": { "...": "..." },
  "checkpoint_lifecycle": { "...": "..." },
  "loop_records": ["..."],
  "environment": { "...": "..." },
  "quality_warnings": []
}
```

Contract details:

- **Canonical pattern keys:** All seven patterns (`sequential_forward`, `sequential_reverse`, `strided_64`,
  `strided_4096`, `strided_16384`, `strided_2mb`, `random`) always appear in `resolved_plan.patterns.<kind>` and
  `aggregates.patterns.<kind>.<op>`.
- **`strided_2mb` skip semantics:** When `buffer_bytes < 2 MiB + 32 B`, `strided_2mb` is published with
  `status: "skipped"` (`reason_code: "buffer-too-small-for-stride-transition"`,
  `frozen_plan_refs.strided_2mb.{read,write,copy}: null`) and omitted from `calibration.attempts`, `measurements[]`, and
  `loop_records[]`, while the command remains complete. `strided_2mb` names a 2 MiB virtual-address stride
  (`large_page_backing_status: "not-verified"`, `large_page_backing_verified: false`).
- **Workers, phase totals, & validation:** `requested_workers` preserves CLI/default workers (`worker_source: "auto"` or
  `"user"`), while `effective_workers` records the per-pattern clamped worker count. For phase-rotated strided records,
  `accesses_per_pass` is the phase-zero count while `total_accesses`, `exact_payload_bytes`, and
  `completed_exact_payload_bytes` give exact totals. Each measurement records ordered 6-entry
  `execution.validation.checks[]` (`post-validation-structure`, `read-checksum`, `write-final-touched-bytes`,
  `copy-final-touched-bytes`, `untouched-sentinel-isolation`, `src-readonly-protection`).
- **Unavailable work-plan normalization (`!work_plan.valid`):** All 7 `resolved_plan.patterns.<kind>` entries normalize
  to `enabled: false`, `status: "unavailable"`, `reason_code: work_plan.reason_code`,
  `plan_identity: "patterns-work-plan-v1|invalid"`, and `operation_plans: []`, with empty `calibration.attempts` and
  `measurements`.
- **Quality warnings (`quality_warnings[]`):** Deduplicated subset of `environment-not-nominal`,
  `main-thread-qos-not-applied`, `worker-qos-not-applied`, `madvise-random-not-applied`,
  `<pattern>-<operation>-duration-<below-target-window|above-target-window|unavailable>` (when `--iterations` is
  omitted), and `<pattern>-<operation>-high-cv` (`n >= 3` and `CV > 5.0%` streaming or `10.0%` sparse).

### TLB analysis schema 5

Producer: `src/tlb_analysis/tlb_json.cpp`.
Top-level keys (30, in canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, methodology_version, component_identities, software,
build_manifest, environment, configuration, memory_budget, buffer_lock,
resolved_plan, counters, pass_summaries, measurement_records, sweep,
l1_tlb_detection, l2_tlb_detection, private_cache_knee,
large_locality_paired_comparison, status, reason_code, results_complete,
run_accepted, conclusions_valid, interruption_requested, diagnostic,
interpretation, checkpoint_lifecycle, quality_warnings, execution_time_sec
```

Abbreviated structural illustration:

```json
{
  "schema_version": 5,
  "mode": "analyze_tlb",
  "methodology_version": "tlb-analysis-v5-arm64-paired-seeded-audited",
  "component_identities": {
    "version": "tlb-analysis-components-v5",
    "work_plan_version": "tlb-analysis-work-plan-v5",
    "chain_generator_version": "splitmix64-fisher-yates-rejection-v1",
    "chain_version": "tlb-chain-v5",
    "run_policy_version": "bounded-pass-snapshots-v1"
  },
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": {
    "manifest_version": 1,
    "status": "available",
    "reason_code": "valid",
    "binary_sha256": "<64-hex-sha256>"
  },
  "environment": { "...": "CPU, macOS, core counts, decimal-string cache/page/memory sizes, main_thread_qos, start/end" },
  "configuration": {
    "latency_stride_bytes": 256,
    "latency_chain_mode_requested": "auto",
    "latency_chain_mode": "random-box",
    "tlb_density": "medium",
    "runtime_profile": "standard",
    "base_seed_uint64_decimal": "123456789",
    "seed_source": "user",
    "buffer_size_mb": 1024,
    "output_file": "tlb_analysis.json",
    "argv": ["./memory_benchmark", "-T", "--seed", "123456789", "-o", "tlb_analysis.json"],
    "non_cacheable": false,
    "resolved_sources": { "tlb_density": "default", "latency_stride_bytes": "default", "latency_chain_mode": "default", "seed": "explicit" }
  },
  "memory_budget": { "...": "available/allowed/admitted/requested/committed/rounding/peak decimal strings, valid, reason_code" },
  "buffer_lock": { "locked": true, "errno": 0, "error": "", "policy": "best-effort; continue unlocked on failure" },
  "resolved_plan": { "valid": true, "reason_code": "valid", "plan_identity": "tlb-analysis-work-plan-v5|standard", "selected_buffer_mb": 1024 },
  "counters": { "...": "22 keys scoping base_validation, large_locality, and total pairs/raw measurements" },
  "pass_summaries": [{ "pass": "base", "point_count": 15, "rounds_completed": 20, "converged": false, "status": "complete", "completion_reason": "maximum-rounds-reached" }],
  "measurement_records": ["..."],
  "sweep": ["..."],
  "l1_tlb_detection": { "detected": true, "boundary_locality_kb": 4096, "inferred_entries_min": 192, "inferred_entries_max": 256, "primary_result": "inferred_entries_min..inferred_entries_max" },
  "l2_tlb_detection": { "detected": true, "boundary_locality_kb": 8192, "inferred_entries_min": 384, "inferred_entries_max": 512, "primary_result": "inferred_entries_min..inferred_entries_max" },
  "private_cache_knee": { "detected": true, "boundary_locality_kb": 1024 },
  "large_locality_paired_comparison": { "available": true, "comparison_locality_mb": 512, "spread_p50_ns": 100.0, "packed_p50_ns": 94.0, "translation_delta_p50_ns": 1.0 },
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "conclusions_valid": true,
  "interruption_requested": false,
  "diagnostic": null,
  "interpretation": { "dram_residency": "unverified", "cache_residency": "unverified", "non_cacheable_requested": false },
  "checkpoint_lifecycle": { "...": "snapshot_interval_loops: 1" },
  "quality_warnings": [],
  "execution_time_sec": 4.41
}
```

Contract details:

- **Counters & validation status:** `counters` contains 22 keys separating `base_validation`, `large_locality`, and
  `total` measurement records, pairs, and raw measurements (each pair has spread + packed).
  `counters.validation_status: "not-run"` with `counters.validation_complete: false` distinguishes an unexecuted
  validation pass from `counters.validation_status: "not-required"` after a complete run with no validation candidates.
  `counters.validation_required` is `true` only after candidate-specific validation points have been planned.
- **Measurement records & suppression:** Every complete record carries spread/packed legs with `seed` (decimal string),
  `pilot_access_count`, `pilot_cpu_raw`, `pilot_end_pointer_verified`, calibrated `access_count`, `cpu_raw`,
  `end_pointer_verified`, `chain_protected_read_only`, `chain_permutation_sha256`, virtual-page/cache-line `chain`
  diagnostics (never physical page IDs), `pair_order`, and same-round `translation_delta_ns`. When `!conclusions_valid`,
  `l1_tlb_detection`, `l2_tlb_detection`, and `private_cache_knee` emit `{ "detected": false, "reason": "analysis incomplete; conclusions suppressed" }`, and `large_locality_paired_comparison.available` is `false` with paired values omitted.
- **Quality warnings (`quality_warnings[]`):** Subset of `["environment-not-nominal", "main-thread-qos-not-applied", "mlock-failed"]`.
- **Plotter compatibility:** `script-examples/plot_analyzetlb.py` enforces `status == "complete"`,
  `results_complete == true`, `run_accepted == true`, and `conclusions_valid == true` on Schema 5 while retaining
  independent historical support for Schemas 1–4.

### Core-to-core schema 3

Producer: `src/core_to_core/core_to_core_latency_json.cpp`.
Top-level keys (22, in canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, methodology_version, component_identities, software,
build_manifest, configuration, timing, scenarios, status, reason_code,
results_complete, run_accepted, counters, interruption_requested,
scenario_order_balance_complete, diagnostic, interpretation,
checkpoint_lifecycle, environment, quality_warnings, execution_time_sec
```

Abbreviated structural illustration:

```json
{
  "schema_version": 3,
  "mode": "analyze_core2core",
  "methodology_version": "core2core-v4-arm64-calibrated-balanced-128b-audited",
  "component_identities": {
    "version": "core2core-components-v1",
    "asm_protocol_version": "core2core-arm64-ldar-stlr-128b-v1",
    "schedule_policy": "cyclic-latin-square-across-count-loops",
    "run_policy_version": "bounded-loop-snapshots-v1"
  },
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": { "...": "provenance + binary_sha256" },
  "configuration": {
    "loop_count": 3,
    "latency_samples": 2,
    "minimum_warmup_round_trips": 20000,
    "minimum_headline_round_trips": 1000000,
    "minimum_sample_window_round_trips": 2000,
    "maximum_round_trips_per_phase": 100000000,
    "calibration_warmup_round_trips": 1000000,
    "calibration_round_trips": 100000,
    "warmup_target_seconds": 0.025,
    "headline_target_seconds": 0.25,
    "headline_duration_window_seconds": { "minimum": 0.1, "maximum": 0.3 },
    "sample_window_target_seconds": 0.001,
    "scenario_schedule": "cyclic-latin-square-across-count-loops",
    "headline_aggregate": "median-p50",
    "repeatability_cv_warning_pct": 7.5,
    "output_file": "core2core.json",
    "argv": ["./memory_benchmark", "-C", "--count", "3", "--latency-samples", "2", "-o", "core2core.json"],
    "resolved_sources": { "count": "explicit", "latency_samples": "explicit" }
  },
  "timing": { "mach_timebase": { "numer": 125, "denom": 3 } },
  "scenarios": [
    {
      "name": "no_affinity_hint",
      "status": "measured",
      "status_reason": null,
      "planned_loops": 3,
      "completed_loops": 3,
      "work_plan": { "calibrated": true, "warmup_round_trips": 250000, "headline_round_trips": 2500000, "sample_window_round_trips": 10000 },
      "calibration_cpu_raw": { "start_ticks": "100000", "stop_ticks": "102400", "delta_ticks": "2400", "timebase_numer": 125, "timebase_denom": 3 },
      "round_trip_ns": { "values": [99.0, 100.0, 101.0], "statistics": { "sample_count": 3, "median": 100.0 } },
      "headline_round_trip_ns": 100.0,
      "headline_statistic": "median-p50",
      "one_way_estimate_ns": { "values": [49.5, 50.0, 50.5], "statistics": { "sample_count": 3, "median": 50.0 } },
      "samples_ns": { "values": [100.2, 99.8], "statistics": { "sample_count": 2, "median": 100.0 } },
      "thread_hints": { "qos_requested": true, "affinity_requested": false, "all_measured_initiator_qos_applied": true, "all_measured_responder_qos_applied": true },
      "loop_records": [
        {
          "loop_index": 0,
          "order_position": 0,
          "status": "measured",
          "status_reason": null,
          "headline_elapsed_seconds": 0.2475,
          "headline_cpu_raw": { "start_ticks": "200000", "stop_ticks": "6140000", "delta_ticks": "5940000", "timebase_numer": 125, "timebase_denom": 3 },
          "round_trip_ns": 99.0,
          "one_way_estimate_ns": 49.5,
          "duration_quality": "within-target-window",
          "sample_window_range": { "start_index": 0, "count": 2 },
          "sample_window_delta_ticks": ["24048", "23952"],
          "thread_hints": { "initiator": { "qos_applied": true, "affinity_requested": false }, "responder": { "qos_applied": true, "affinity_requested": false } }
        }
      ]
    }
  ],
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "counters": { "planned_scenarios": 3, "completed_scenarios": 3, "planned_loops": 3, "attempted_loops": 3, "completed_loops": 3, "planned_measurements": 9, "attempted_measurements": 9, "terminal_measurements": 9, "measured_measurements": 9, "planned_round_trips": "34500000", "completed_round_trips": "34500000" },
  "interruption_requested": false,
  "scenario_order_balance_complete": true,
  "diagnostic": null,
  "interpretation": { "hard_pinning_supported": false, "affinity_tags_are_hints": true, "affinity_hint_comparison_interpretable": false, "shared_state_isolation_bytes": 128, "sample_windows_run_as_separate_pass_after_headline": true },
  "checkpoint_lifecycle": { "...": "..." },
  "environment": { "...": "..." },
  "quality_warnings": [],
  "execution_time_sec": 4.2
}
```

Contract details:

- **Headlines vs pooled samples:** `round_trip_ns.values` contains only measured continuous headlines, while `samples_ns`
  is a separate pooled sample-window-mean population (empty with `statistics: null` when `--latency-samples 0`). A
  measured loop's `sample_window_range` covers exactly the values it appended to `samples_ns.values`; a non-measured
  loop has a zero-length range, empty `sample_window_delta_ticks`, `null` metrics, and contributes neither headline nor
  sample values.
- **Affinity interpretability:** `interpretation.affinity_hint_comparison_interpretable` is `true` only when
  `run_accepted == true` and both workers' affinity API calls returned success in every measured affinity-tag record; it
  excludes QoS and calibration-pilot outcomes and does not prove physical core placement.
- **Quality warnings (`quality_warnings[]`):** Deduplicated subset of `environment-not-nominal`,
  `main-thread-qos-not-applied`, `scenario-order-not-balanced`, `worker-qos-not-applied`,
  `affinity-hints-not-applied`, `<scenario>-duration-<quality>`, and `<scenario>-high-cv` (`n >= 3` and `CV > 7.5%`).

### GPU bandwidth schema 2

Producer: `src/gpu_bandwidth/gpu_json.cpp`.
Top-level keys (29, in canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, methodology_version, component_identities, software,
build_manifest, status, reason_code, interruption_requested, results_complete,
run_accepted, operation_order_balance_complete, execution_time_sec,
dram_residency, payload_semantics, copy_payload_semantics, methodology,
configuration, counters, checkpoint_lifecycle, environment, backend,
memory_budget, work_plans, excluded_calibration_attempts, measurements,
loop_records, aggregates, quality_warnings
```

Abbreviated structural illustration (deliberately omitting populated nested evidence arrays):

```json
{
  "schema_version": 2,
  "mode": "gpu_bandwidth",
  "methodology_version": "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited",
  "component_identities": {
    "version": "gpu-bandwidth-components-v1",
    "kernel_revision": "gpu-linear-word-mod32-tg-reduce-v2",
    "msl_language_version": "2.3",
    "timed_accumulator_algorithm": "gpu-dual-mod32-v2",
    "final_checksum_algorithm": "gpu-dual-mod32-v1",
    "run_policy_version": "bounded-loop-snapshots-v1"
  },
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": { "...": "provenance + binary_sha256" },
  "status": "complete",
  "reason_code": "complete",
  "interruption_requested": false,
  "results_complete": true,
  "run_accepted": true,
  "operation_order_balance_complete": true,
  "execution_time_sec": 2.0659895,
  "dram_residency": "unverified",
  "payload_semantics": "effective-kernel-payload-divided-by-metal-gpu-time",
  "copy_payload_semantics": "aggregate-read-plus-write",
  "configuration": {
    "buffer_size_mb": 512,
    "buffer_size_bytes": "536870912",
    "iterations": null,
    "work_policy": "automatic-calibration",
    "loop_count": 3,
    "base_seed_uint64_decimal": "123456789",
    "seed_source": "user",
    "output_file": "-",
    "argv": ["memory_benchmark", "--gpu-bandwidth", "--seed", "123456789", "--output", "-"]
  },
  "counters": {
    "planned_loops": 3,
    "attempted_loops": 3,
    "completed_loops": 3,
    "planned_measurements": 9,
    "attempted_measurements": 9,
    "terminal_measurements": 9,
    "completed_measurements": 9,
    "validated_measurements": 9
  },
  "checkpoint_lifecycle": { "...": "bounded-loop-snapshots" }
}
```

Contract details (see also [GPU historical dialect differences](#gpu-historical-dialect-differences)):

- **Status vocabularies:** Top-level run status is `not-started`, `complete`, `partial`, `interrupted`, `failed`, or
  `unsupported`. Measurement status is `not-run`, `measured`, `interrupted`, `invalid`, or `failed`. Only `measured`
  has a finite positive `value_gb_s`; every other status serializes `null` with a stable `reason_code`.
- **Schedule presence bound to allocation:** `measurements` holds `3 * configuration.loop_count` rows and
  `loop_records` holds `configuration.loop_count` entries if and only if `backend.allocation.status == "success"`;
  `counters.planned_measurements` is then `3 * counters.planned_loops`. A run that ends before that point (for example
  an `unsupported` or `failed` backend initialization, `max-buffer-length-exceeded`, a rejected `memory_budget` such as
  `memory-budget-exceeded`, a failed allocation, or a `runner-exception` raised before allocation) still exits non-zero
  and writes one terminal document with `measurements: []`, `loop_records: []`, `counters.planned_measurements: 0`,
  zero attempted/terminal/completed/validated counters, and `aggregates.read`, `.write`, and `.copy` at
  `status: "unavailable"`. `counters.planned_loops` still equals the requested `--count`, and the document does not grow
  with `--count`. When allocation was never reached, `backend.allocation` keeps `status: "failed"` with
  `reason_code: "allocation-not-attempted"`; the authoritative reason is the top-level `reason_code`. Because no
  measurement is planned, `results_complete`, `run_accepted`, and `operation_order_balance_complete` are `false`. A
  failure after allocation keeps the complete schedule with not-started slots finalized as `failed`
  (`not-run-after-runtime-failure`) or `interrupted` (`interruption-before-task`).
- **Counters & balance:** `attempted_loops` starts at a loop's first operation; `completed_loops` requires all three
  operations measured. `attempted_measurements` starts at operation warmup; `terminal_measurements` counts every
  non-`not-run` slot; `completed_measurements` requires a completed timed command and terminal validation;
  `validated_measurements` counts only `measured` values. `operation_order_balance_complete` requires at least one
  planned measurement, all planned measurements validated, and `completed_loops % 3 == 0`.
- **Phases, validation, & aggregates:** Each warmup, precondition, timed, and validation phase exposes
  `data_initialization_dispatch_count`, `benchmark_operation_dispatch_count`, and `validation_dispatch_count` (summing
  to `dispatch_count`), plus non-dispatch `status_reset_count` (`0` for read validation, `1` for write/copy validation).
  Stable `reason_code` is always separate from raw `NSError` `{domain, code, description}`. `aggregates` contain only
  measured values (one sample is its own headline; multiple samples use median P50; `< 3` samples are
  `insufficient-samples`, `CV > 5%` is `noisy`, otherwise `stable`).

### LLM memory profile schema 2

Producer: `src/llm_memory/llm_json.cpp`.
LLM schema 2 replaces the unpublished schema-1 contract without compatibility aliases or a fallback reader. It has
top-level `mode: "llm_memory"`, `schema_version: 2`, and exact `backend`, `phase`, `kv_layout`, and
`methodology_version` selectors. Methodology is derived as `llm-memory-v2-<backend>-<phase>-<layout>`. All eight active
identities are:

- `llm-memory-v2-cpu-decode-contiguous`, `llm-memory-v2-cpu-decode-paged`,
- `llm-memory-v2-cpu-prefill-contiguous`, `llm-memory-v2-cpu-prefill-paged`,
- `llm-memory-v2-metal-decode-contiguous`, `llm-memory-v2-metal-decode-paged`,
- `llm-memory-v2-metal-prefill-contiguous`, `llm-memory-v2-metal-prefill-paged`.

No selection is silently replaced by another backend, phase, or layout.

Top-level keys (29, in exact canonical `nlohmann::ordered_json` order):

```text
schema_version, mode, backend, phase, kv_layout, methodology_version,
software, build_manifest, configuration, resolved_plan, backend_evidence,
memory_budget, calibration, measurements, aggregates, status, reason_code,
results_complete, run_accepted, interpretation, diagnostic,
interruption_requested, scenario_order_balance_complete, seeds, counters,
checkpoint_lifecycle, loop_records, environment, quality_warnings
```

Abbreviated structural projection (illustrating plan-reference joins, named checks, and fallback `build_manifest`;
not a complete acceptable artifact):

```json
{
  "schema_version": 2,
  "mode": "llm_memory",
  "backend": "cpu",
  "phase": "decode",
  "kv_layout": "paged",
  "methodology_version": "llm-memory-v2-cpu-decode-paged",
  "software": {
    "version": "<software-version>",
    "timestamp": "YYYY-MM-DDTHH:MM:SSZ"
  },
  "build_manifest": {
    "manifest_version": 1,
    "status": "unavailable",
    "reason_code": "build-provenance-not-provided",
    "binary_sha256": null,
    "git_commit": null,
    "git_dirty": null,
    "compiler": null,
    "compile_flags": null,
    "link_flags": null,
    "target_arch": null,
    "sdk": null,
    "min_os": null
  },
  "resolved_plan": {
    "component_identities": {
      "run_policy_version": "llm-run-policy-bounded-loop-snapshots-v1"
    },
    "scenario_plans": [
      { "scenario": "weights_only", "work_units": 1, "model_ref": "resolved_plan" },
      {
        "scenario": "kv_only",
        "work_units": 1,
        "model_ref": "resolved_plan",
        "expected_checksum": {
          "status": "available",
          "reason_code": "valid",
          "expected_run_checksum": {
            "state_a_uint64_decimal": "13746298198528704984",
            "state_b_uint64_decimal": "13236122334346434487"
          }
        }
      },
      { "scenario": "mixed", "work_units": 1, "model_ref": "resolved_plan" }
    ],
    "frozen_plan_refs": { "weights_only": 0, "kv_only": 1, "mixed": 2 }
  },
  "measurements": [
    {
      "measurement_id": 1,
      "plan_ref": 1,
      "scenario": "kv_only",
      "status": "measured",
      "completed_work_units": 1,
      "completed_effective_model_payload_bytes": "528",
      "checksum": {
        "status": "valid",
        "checksum_valid": true,
        "actual_run_checksum": {
          "state_a_uint64_decimal": "13746298198528704984",
          "state_b_uint64_decimal": "13236122334346434487"
        }
      },
      "execution": {
        "validation": {
          "checks": [
            { "kind": "post-validation-structure", "applicable": true, "evaluated": true, "valid": true, "reason_code": "valid" },
            { "kind": "kv-append-final", "applicable": true, "evaluated": true, "valid": true, "reason_code": "valid" },
            { "kind": "kv-padding-canary", "applicable": false, "evaluated": null, "valid": null, "reason_code": "not-applicable" }
          ]
        }
      }
    }
  ],
  "aggregates": {
    "scenarios": {
      "kv_only": {
        "accepted_measurement_ids": [1],
        "observed_cv_classification": "insufficient-samples",
        "cv_warning_threshold_pct": 5.0
      }
    }
  },
  "status": "complete",
  "results_complete": true,
  "run_accepted": true,
  "scenario_order_balance_complete": false,
  "checkpoint_lifecycle": { "...": "bounded-loop-snapshots" }
}
```

Status, evidence, and ownership rules:

- **Statuses & unavailable evidence:** Run statuses are `not_started`, `complete`, `partial`, `interrupted`,
  `unsupported`, and `failed`; measurement statuses are `not_run`, `measured`, `interrupted`, `invalid`, and `failed`.
  `unsupported` is a terminal, non-acceptable result, not permission to substitute CPU execution. Only a `measured`
  record with accepted checksum evidence has non-null elapsed/rate values and contributes to the matching aggregate.
  Unavailable metrics and unavailable checksum validity are JSON `null`, never numeric zero. If a measurement or
  excluded runner task never receives backend task evidence because the backend call throws, its nested
  `execution.status` is `unavailable`, its reason remains the applicable runner-exception token, and unavailable worker
  lifecycle, QoS, elapsed-time, and checksum fields are `null`. For a `not_run` measurement, top-level
  `qos_successful_workers` and `qos_failed_workers` are also `null`.
- **`configuration`:** Preserves exact `argv`, raw `output_file` (`""` in nested sweeps), requested/resolved inputs, and
  `resolved_sources`. Defaults remain `default`; nested LLM sweep runs preserve the sweep command's captured `argv` and
  record each swept parameter as `"explicit"` in `resolved_sources`. Decode publishes integer `visible_context_tokens`
  and null prompt/tile values; prefill publishes integer prompt/tile values and null `visible_context_tokens`.
  `kv_block_tokens` is an integer (`explicit`) for paged requests and `null` for contiguous requests. Metal records
  `null` `requested_workers`, `available_workers`, `worker_source`, and resolved worker source (`workers_applicable:
  false`, `worker_qos_applicable: false`), and null measurement/execution worker/QoS fields.
- **`resolved_plan`:** Owns immutable logical plan evidence:
  - Exactly one of `geometry.decode` and `geometry.prefill` is an object. Decode has integer `visible_context_tokens`.
    Prefill has integer `prompt_tokens`/`attention_query_tile_tokens` and decimal-string tile and prefix-visit counts.
    Theoretical causal-pair, attention-pair, and FMA-term values belong to `model_context.prefill` (null for decode;
    for prefill, exact children are `causal_token_pairs_per_sequence`, `logical_attention_pairs`,
    `logical_attention_fma_terms`, and each `<name>_reason_code`, using decimal strings with `"valid"` or `null` with
    `"arithmetic-overflow"`, and identity encoding `"unavailable:arithmetic-overflow"` on overflow; `h_q` controls
    theoretical context while tile `Q` controls executed prefix-read geometry; no Transformer or FMA computation is
    performed). Decode-only crossover numerator, denominator, and context, current visible context, weight/KV-read
    ratio, and `current_context_classification` are `null` for prefill; `classification_version`
    (`llm-exact-weight-vs-kv-read-payload-v1`: `weight_payload_dominant`, `near_crossover` for exact equality,
    `kv_read_payload_dominant`) and `classification_is_payload_only` remain populated.
  - `layout.kv_layout` is `contiguous` or `paged`. Contiguous uses `null` for all paged-only fields and decimal-string
    `"0"` for layout-metadata lookup/read counts. An admitted paged plan populates integer `kv_block_tokens` and
    decimal-string block, tail, table-entry, and table-byte counts (`decode_append_offset_in_last_block` is a decimal
    string for paged decode and `null` for paged prefill, while `plan_identity` encodes `0` for prefill and
    `layout_geometry_identity` encodes `((P - 1) % G) * R`). A materialized table additionally populates permutation
    domain/algorithm/hash strings and decimal-string resolved permutation seed; if Metal exits unsupported or failed
    before table preparation, admitted geometry survives while runtime permutation and combined layout-identity fields
    are `null`.
  - `resources` separates decimal-string `weight_logical_bytes`, `k_logical_bytes`, `v_logical_bytes`, physical K/V
    lengths, K/V layout padding, and nullable block-table bytes. Metal additionally publishes its 256 MiB segment
    capacity, exact per-segment lengths/counts (final segment has exact logical remainder, not padded to 256 MiB),
    maximum addressable bytes, unused nominal capacity, Tier 2 argument-buffer slots/encoded length/alignment,
    status/staging lengths, and admitted resource-plan totals.
  - `component_identities` records logical profile, KV layout, optional permutation, backend executor, resource ABI,
    schedule, timer policy, buffer pattern, write pattern, checksum pattern, and nullable MSL revision/source SHA-256
    under fixed-order length-prefixed `llm-memory-components-v1` (CPU MSL and contiguous permutation fields are `null`),
    plus `run_policy_version: "llm-run-policy-bounded-loop-snapshots-v1"`.
- **Paged KV derivations:** Let `A` be `visible_context_tokens` (decode) or `prompt_tokens` (prefill), `G` be
  `kv_block_tokens`, `B` be batch size, `L` be layer count, and `R = kv_head_count * head_dimension * kv_element_bytes`:

```text
N = A / G + (A % G != 0)
physical_blocks_per_layer = B * N
block_bytes = G * R
last_block_tokens = A - (N - 1) * G
last_block_valid_bytes = last_block_tokens * R
decode_append_offset_in_last_block = ((A - 1) % G) * R  # decode only; null for prefill
k_logical_bytes = L * B * A * R
k_physical_length_bytes = L * B * N * block_bytes
k_layout_padding_bytes = k_physical_length_bytes - k_logical_bytes
block_table_entries = B * N
block_table_bytes = block_table_entries * 4
```

V uses the same logical, physical, and padding counts. The single row-major `block_table[B][N]` is a bijection over
`0 .. B*N - 1` stored as `uint32` (`UINT32_MAX` is the invalid sentinel), generated once with descending Fisher–Yates
rejection driven by stateful SplitMix64 (`domain = 0x4c4c4d4b56504731`, `state = splitmix64(base_seed xor domain)`,
`threshold = uint64_wrap(0 - bound) % bound`, `j = value % bound`), hashed from row-major little-endian entries into a
lowercase 64-hex SHA-256, made read-only for CPU, and held constant across warmup, calibration, scenarios, and measured
loops. Paged `weights_only` performs no block-table access and reports zero metadata work. For paged decode `kv_only`
and `mixed`:

```text
layout_metadata_lookup_count_per_work_unit = L * B * (2 * N + 1)
layout_metadata_read_bytes_per_work_unit = 4 * layout_metadata_lookup_count_per_work_unit
accounted_bytes_per_work_unit =
  effective_model_payload_bytes_per_work_unit + layout_metadata_read_bytes_per_work_unit
```

For prefill, let `P` be prompt length, `Q` query-tile length, `K = L * 2 * R`, `C = ceil(P / Q)`,
`e_j = min((j + 1) * Q, P)`, and `S(P, Q) = sum(e_j)`:

```text
weight_read_bytes = W
kv_write_bytes = B * P * K
kv_read_bytes = B * S(P, Q) * K
weights_only_payload = W
kv_only_payload = B * (P + S(P, Q)) * K
mixed_payload = W + B * (P + S(P, Q)) * K
```

For paged prefill, let `N = ceil(P / G)`, `m_j = ceil(e_j / G)`, and `M = sum(m_j)`. A KV-active prefill work unit
reports:

```text
layout_metadata_lookup_count_per_work_unit = L * B * (N + 2 * M)
layout_metadata_read_bytes_per_work_unit = 4 * layout_metadata_lookup_count_per_work_unit
accounted_bytes_per_work_unit =
  effective_model_payload_bytes_per_work_unit + layout_metadata_read_bytes_per_work_unit
```

Partial prefix visits stop at the exact `e_j` valid token bytes and never expand to a whole terminal block. Every paged
semantic visit loads its `uint32` physical ID inside the timed path (ARM64 kernel on CPU; named-lane `device const
volatile uint` load + `mem_threadgroup` barrier in Metal). Task guardrails: `64 GiB` (`68,719,476,736` bytes)
task-accounted-byte cap on both backends; `maximum_work_units_per_measurement` is `1,000,000,000` (CPU) and `65,536`
(Metal); Metal paged KV-bearing tasks additionally cap timed semantic lookups at `268,435,456`
(`semantic-visit-cap-exceeded`); Metal prefill caps `serial_range_visits_per_lane` at `1,048,576`
(`serial-range-visit-count-overflow` / `serial-range-visit-cap-exceeded`, published at
`resolved_plan.methodology.maximum_serial_range_visits_per_lane_per_task` for both Metal prefill layouts and `null`
otherwise). The effective-model-payload numerator never includes table bytes.

- **Canonical plans, references, & checksums:** `resolved_plan.scenario_plans[]` stores unique scenario/`work_units`/
  `explicit_iterations` shapes (sorted by `weights_only`/`kv_only`/`mixed`, increasing `work_units`, then
  `false`/`true`), each with `model_ref: "resolved_plan"`, `plan_identity`, scenario seed, work kind (`decode_step` or
  `prefill_operation`), `kv_write_kind` (`none`, `current_token_append`, `full_prompt_population`), per-work-unit and
  total quantities (without a `planned_` prefix), and `expected_checksum` (`status`, `reason_code`,
  `expected_worker_checksums`, `expected_run_checksum`). `resolved_plan.frozen_plan_refs`, `measurements[].plan_ref`,
  and `calibration.attempts.<scenario>[].plan_ref` index that same document's `scenario_plans[]` (public indices may
  shift between snapshots; never join across documents). Measurement `checksum` carries `status`, `reason_code`,
  `checksum_valid`, `actual_worker_checksums`, and `actual_run_checksum`; calibration carries compact actual-run-only
  `execution.checksum`. CPU and Metal checksums are never compared numerically. `measurements[].measurement_id` is its
  zero-based schedule index; CPU accepted completion records `completion_derivation: "accepted-plan-derived"`.
- **Cold post-validation (`execution.validation.checks[]`):** Both measurements and excluded calibration attempts
  publish three ordered slots (structure, scenario write/unchanged, padding) using the five kind tokens
  `post-validation-structure`, `kv-append-final`, `kv-prefill-final-samples`, `kv-append-unchanged`, and
  `kv-padding-canary`, each with `kind`, `applicable`, `evaluated`, `valid`, and `reason_code`:
  - Inapplicable: `applicable: false`, `evaluated: null`, `valid: null`, `reason_code: "not-applicable"`.
  - Applicable but unresolved: `evaluated: false`, `valid: null` (missing evidence cannot pass).
  - Evaluated: `evaluated: true`, `valid: boolean` (an observed mismatch stays `false` even if another check is
    unresolved).
  - Applicability: `post-validation-structure` applies on CPU whenever `paged || prefill || writes`; `kv-append-final`
    applies to decode KV-bearing scenarios; `kv-prefill-final-samples` applies to prefill KV-bearing scenarios (sampled
    on both backends); `kv-append-unchanged` applies only to CPU paged decode `weights_only`; `kv-padding-canary` applies
    only when `sequence_tokens % G != 0` (all three scenarios on CPU; KV-bearing scenarios only on Metal). Metal
    `weights_only` checks neither writes nor padding. CPU contiguous decode checks every byte of K and V append records
    at `T - 1` (`decode-post-validation-failed` on mismatch). Checksum validity may coexist with a failed cold check; the
    attempt remains `invalid` with null rates and is excluded from aggregates. See the
    [profile fault matrix and exact collision limits](LLM_MEMORY_PROFILE_WHITEPAPER.md#checksum-fault-model-and-evidence-limits).
- **`backend_evidence`, `memory_budget`, `calibration`, & `aggregates`:**
  - `backend_evidence` always contains both `cpu` and `metal` branches with exactly the selected branch populated.
    `backend_evidence.cpu.prefill` records `cost_unit: "worker-cost"`, execution/scope identities, and per-worker
    accounted costs/min/max/imbalance (`null` for decode); `backend_evidence.cpu.paged` is populated for either paged
    phase. Metal publishes device/capability/MSL/pipeline/argument-buffer-probe/resource/grid/error evidence; paged
    KV-bearing and all `weights_only` grids publish `cost_unit: "actual-threadgroup-cost"`, owner ordinals, exact
    per-threadgroup accounted bytes, min/max/imbalance, while contiguous KV-bearing grids publish null cost summary
    fields and an empty cost vector. Metal paged prefill records executor `llm-metal-executor-v1-prefill-paged`, schedule
    `llm-metal-prefill-paged-cyclic-block-owner-grid-stride-v1`, timer `metal-command-buffer-gpu-start-end-v1`, buffer
    pattern `llm-paged-physical-buffer-pattern-v1`, write pattern `llm-metal-prefill-paged-full-prompt-affine32-v1`, and
    checksum `llm-metal-paged-prefill-dual-mod32-lookup-address-mix-v1`. Each Metal task uses one reset command buffer,
    one timed command buffer (one serial compute encoder, one dispatch with all `T` work units looping inside the kernel),
    and one excluded post-validation command buffer.
  - `memory_budget` records decimal-string `resource_rounding_bytes`, `transient_peak_bytes`, `known_owned_peak_bytes`,
    and `admitted_budget_bytes`. Available-memory samples remain runtime evidence excluded from immutable identities.
    When JSON emission is enabled, the orchestration reserve charges canonical plans/expected vectors, accepted-ID maps,
    exact-stat scratch, DOM, and stdout serialized string at simultaneous peak.
  - `calibration.attempts.<scenario>[]` uses exact `purpose` vocabulary: `calibration_shape_warmup`, `pilot`,
    `correction`, `single_unit_confirmation_warmup`, `single_unit_confirmation`, and `frozen_measurement_warmup`. No
    measured loop begins until all three scenario plans are atomically frozen and their canonical-order frozen warmups
    succeed. Non-measured `measurements[]` retain any observed time at `execution.timing.diagnostic_elapsed_seconds`;
    excluded calibration attempts record evaluated valid duration at `execution.elapsed_seconds`.
  - `aggregates.scenarios.<scenario>.accepted_measurement_ids` defines one population shared by
    `synthetic_work_unit_latency_seconds`, `synthetic_memory_work_units_per_second`, and
    `effective_model_payload_gb_s` (rates derived per measurement before linear percentile interpolation).
    `observed_cv_classification` is `insufficient-samples` (`n < 3`), `undefined`, `above-threshold` (`CV > 5.0%`), or
    `below-threshold` (equality is `below-threshold`).
  - `run_accepted` requires `status == "complete"`, `results_complete == true`, required timing/checksum/cold-check and
    backend completion evidence, and no known checkpoint/command failure; it is independent of
    `scenario_order_balance_complete` (which requires all planned rows measured, every loop complete, and equal nonzero
    first/middle/last counts across `i mod 3` loop rotations), sample count, CV, duration, and environment.
  - `quality_warnings[]` merges and deduplicates `weights_only-high-cv`, `kv_only-high-cv`, `mixed-high-cv`,
    `scenario-order-not-balanced`, `environment-not-nominal`, `main-thread-qos-not-applied`, `worker-qos-not-applied`,
    `weight-working-set-cache-dominant`, `kv-working-set-cache-dominant`, and `<scenario>-duration-<quality>`.

## LLM schema-1 to schema-2 field map

This table describes the intentional cutover, not an automatic reader. Unlisted supported geometry, resource,
seed, runtime, and interpretation fields retain their meaning. Schema/version checks must precede field consumption.

| Schema 1 path or behavior | Schema 2 owner or behavior |
|---|---|
| `schema_version: 1`, `llm-memory-v1-*` selectors | `schema_version: 2`, the eight exact v2 selectors above |
| `conclusions_valid` | `run_accepted`; correctness is independent of balance/quality |
| `resolved_plan.methodology_version`, `resolved_plan.model_work_plan.methodology_version`, `resolved_plan.methodology.methodology_version` | root `methodology_version` |
| methodology component-version copies | `resolved_plan.component_identities` only; `run_policy_version` is `llm-run-policy-bounded-loop-snapshots-v1` |
| `resolved_plan.model_work_plan.plan_identity` | `resolved_plan.plan_identity` |
| `resolved_plan.model_work_plan.component_identity` | `resolved_plan.component_identities.identity` |
| `backend_evidence.cpu.resources.model_plan_identity` | `model_ref: "resolved_plan"` when resolved, otherwise null |
| `resolved_plan.frozen_scenario_work_plans` wrapper and `scenarios[]` | `resolved_plan.scenario_plans[]` plus `resolved_plan.frozen_plan_refs` |
| frozen wrapper/scenario `model_plan_identity` | canonical scenario `model_ref: "resolved_plan"`; wrapper removed |
| `measurements[].frozen_plan_index`, `frozen_work_plan_identity`, execution model/scenario identity copies | measurement `plan_ref`; canonical plan carries its exact identity and `model_ref` |
| `measurements[].scenario_seed_uint64_decimal`, `explicit_iterations`, `work_policy`, `work_unit_kind`, `kv_write_kind`, `*_bytes_per_work_unit`, `planned_*` | referenced canonical plan, with `work_units` and total names without `planned_` |
| implicit measurement array position | explicit `measurement_id`, still the zero-based schedule index |
| `measurements[].checksum.expected_*`, `execution.metal.checksum` | referenced plan's `expected_checksum`; runtime actuals remain in measurement `checksum` |
| `calibration.attempts.<scenario>[].work_plan_identity`, planned payload and execution expected run checksum | `calibration.attempts.<scenario>[].plan_ref`; compact runtime actual stays under `execution.checksum` |
| runtime checksum algorithm/write-version copies | canonical component checksum/write versions |
| `execution.post_validation_evaluated/valid`, CPU `kv_write_validation_*`, Metal `execution.metal.validation` | measurement/calibration `execution.validation.checks[]` independent observations |
| duplicate accepted elapsed values and retained metric sample vectors | authoritative measurement elapsed/work/payload; derived metrics and shared `accepted_measurement_ids` |
| `aggregates.scenarios.<scenario>.stability_quality` | `observed_cv_classification` plus explicit threshold and sample counts |
| `checkpoint_lifecycle.logical_checkpoint_attempts`, `successful_logical_checkpoints`, terminal checkpoint flags | prior actual writer attempts/successes at the named observation point; current persistence unresolved |
| `geometry.prefill` causal-pair, logical-attention-pair and FMA context | nullable `resolved_plan.model_context.prefill` scalars with individual `*_reason_code` |
| no build reservation | always-present `build_manifest` object; unavailable fields remain null |

## Independent LLM artifact verifier

`python3 script-examples/verify_llm_result.py result.json [--binary PATH] [--require-raw-timing]` (supported by
`script-examples/llm_verify_oracles.py` and `script-examples/llm_verify_profiles.py`) reads either one direct schema-2
`llm_memory` document or one schema-1 LLM sweep envelope (`configuration.mode == "sweep"`,
`configuration.base_mode == "llm_memory"`, `configuration.sweep_schema_version == 1`). For a sweep envelope it validates
the Cartesian plan cardinality without materializing the full Cartesian product, checks run ordering independently of
JSON object key order in `configuration.sweep_parameters`, enforces prefix-stop and envelope-status/metadata
consistency, checks `attempted_runs`, envelope completion/acceptance counts, nested `configuration.output_file == ""`,
parameter consistency against each nested `configuration`, profile and fixed base-configuration/`build_manifest`
homogeneity across all non-null runs, and runs full independent schema-2 verification on every non-null `runs[].result`
under one shared artifact-wide input (64 MiB), node (1,000,000), and oracle-work (1,000,000) budget.
It supports the eight current CPU/Metal × decode/prefill × contiguous/paged component sets. Other schemas,
methodologies, and profiles are unsupported; there is no migration or historical field fallback. The independent
Python arithmetic never imports or invokes producer helpers or executes the optional binary.

The JSON verdict separates `artifact_consistent` from `run_accepted`. Exit `0` means a consistent accepted artifact;
exit `1` means inconsistency or a consistently described unaccepted run; exit `2` means unsupported schema/profile,
a resource bound, or a requested evidence level that is unavailable. `artifact_consistent` is `null` on unsupported
cases. An artifact alone cannot establish the original process exit status; the process acceptance procedure below
still applies to callers launching the producer.

Consistent verdicts emit `artifact_consistent`, `run_accepted`, `reason_code` (`valid`, `run-not-accepted` for an
unaccepted direct run, or `sweep-not-accepted` for an unaccepted sweep), `checks` (`checksum`, `timing`, `build`),
and `oracle_work_used`. Rejected or unsupported verdicts emit `artifact_consistent` (`false` or `null`),
`run_accepted` (`false`), `reason_code`, and on `invalid-input` an optional truncated `detail` string. Consistent
sweep verdicts additionally emit `artifact_kind` (`"llm_sweep"`), `planned_runs`, `completed_runs`, `verified_runs`,
and `run_verdicts` (one object per attempted run with `run_index`, `status`, `artifact_consistent`, `run_accepted`,
and `reason_code`, where `reason_code` is `"nested-result-null"` when `runs[].result` is null). Across a sweep,
each `checks` field reports the most conservative evidence level observed among verified non-null runs
(`unavailable` before `independent-oracle` for `checksum`; `elapsed-only`, then `unavailable`, then `cpu-raw-ticks`
or `gpu-timestamps` for `timing`; `unavailable`, then `manifest-only`, then `binary-bound` for `build`), defaulting
to `unavailable` when every attempted run has a null `result`.

Checks reconstruct geometry, frozen work, payload/layout/lookup quantities, seed derivation, and the canonical
Fisher–Yates table digest; bind component, model, scenario, layout, and nested identity evidence; derive independent
CPU worker/run and Metal dual-mod32 expectations once per canonical plan; check original timing, rates, named
validation, ordered measurement prefix, accepted populations, exact statistics, counters, and run acceptance.
The CPU oracle reconstructs owner ranges, including scenario-specific prefill prefix-cost partitions. Affine range
sums avoid materializing weight or KV pools. The verifier does not reproduce allocator capacity, host admission
samples, or GPU traces; those remain reported implementation/environment evidence. Identity/hash agreement binds
reported content and never authenticates a build or a runtime observation.

`checks.checksum` is `independent-oracle` when expectations were available, otherwise `unavailable`.
`checks.timing` is `cpu-raw-ticks`, `gpu-timestamps`, `elapsed-only`, or `unavailable`. Optional CPU raw evidence
may be absent from earlier schema-2 artifacts; rates are still checked but duration reconstruction is limited.
`--require-raw-timing` rejects missing CPU raw evidence with `unsupported-missing-raw-timing`.
`checks.build` is `manifest-only`, `unavailable`, or `binary-bound`. `--binary PATH` streams the supplied file's
SHA-256 and requires equality with the manifest. It does not run the file. A correctly described failed,
partial, interrupted, or unsupported run can be consistent while `run_accepted` is `false`.

Counts use exact integers and the producer's canonical decimal representation. Derived floats use relative
tolerance `1e-10` and absolute tolerance `1e-15`; integer equality never uses float tolerance. CPU conversion
uses the documented double evaluation order. Zero/nonfinite accepted durations and invalid rates are rejected.
Statistics use sample standard deviation (`n - 1`; singleton zero), linearly interpolated quantiles at `(n - 1) * p`,
median absolute deviation, and the accepted measurement IDs only. Empty populations require null statistics.

Input limits are 64 MiB UTF-8 JSON, depth 64, 1,000,000 JSON nodes, 1 MiB per identity, and 1,000,000 charged
oracle/partition steps across the whole artifact (including sweeps), plus 100,000 measurements and 1,024 canonical
plans per schema-2 run. Decimal uint64 strings have at most 20 digits. Duplicate JSON keys, booleans used as integers,
and nonfinite JSON numbers are rejected. A limit produces an explicit unsupported verdict, never successful
verification; large calibrated work can exceed this verifier's budget even when the benchmark itself supports it.
Parsing errors do not become partial success. Exact acceptance claims remain subject to the checksum collision
boundaries documented in the [LLM whitepaper](LLM_MEMORY_PROFILE_WHITEPAPER.md#checksum-fault-model-and-evidence-limits),
and the verifier cannot replace kernel qualification tests, prove executed instructions, or establish physical GPU/DRAM
traffic.

`make test-llm-verifier` runs independent small arithmetic goldens, all eight captured current profile fixtures,
status fixtures, schema-1 LLM sweep verification, malformed input, and specific artifact mutations. `make test-all`
includes this gate alongside `test-script-examples` and the other five verifier targets.

## Independent CPU artifact verifiers

`python3 script-examples/verify_cpu_bandwidth_result.py [result.json|-]`,
`python3 script-examples/verify_cpu_latency_result.py [result.json|-]`, and
`python3 script-examples/verify_patterns_result.py [result.json|-]` independently verify direct schema-1
`cpu_bandwidth`, `cpu_latency`, and `patterns` artifacts as well as schema-1 sweep envelopes
(`configuration.mode == "sweep"`, `configuration.sweep_schema_version == 1`, `configuration.base_mode` in
`{"cpu_bandwidth", "cpu_latency", "patterns"}`) using Python 3 standard-library arithmetic only
(`script-examples/cpu_verify_common.py`). All three accept positional `result`, `"-"` or piped stdin when omitted,
optional `--binary PATH` (streaming SHA-256 against `build_manifest.binary_sha256` without executing the binary), and
`--require-raw-timing` (requiring `execution.timing.cpu_raw` ticks and matching timebase), while
`verify_cpu_latency_result.py` also accepts `--max-chain-nodes N` (default `8,388,608`) and
`verify_patterns_result.py` also accepts `--max-random-indices N` (default `1,000,000`).

- **`verify_cpu_bandwidth_result.py`**: Reconstructs target selection (`main_memory`, `l1`, `l2`, `custom`), 64-byte
  worker partitions, SplitMix64 target/op/write-pattern/pre-copy-sentinel seeds, O(1) GF(2) read-pass XORs
  (`cpu-bw-buffer-pattern-v1`, covering both SIMD vector spans and `<32B` scalar tails) and non-cancelling
  per-worker/folded run checksums (`cpu-bw-read-checksum-v1`), unique odd `write_pattern` and `pre_copy_sentinel`
  derivations, `cpu_raw` durations, rates, `validation.checks[]` slots (`post-validation-structure`, `read-checksum`,
  `write-final-full-buffer`, `copy-final-full-buffer`, `src-readonly-protection`), cyclic Latin-square target/op order,
  accepted populations, linearly interpolated statistics, `memory_budget`, `checkpoint_lifecycle`, and `run_accepted`.
- **`verify_cpu_latency_result.py`**: Reconstructs target selection (`l1`, `l2`, `custom`, `main_memory`), SplitMix64 +
  descending Fisher–Yates rejection chains (`splitmix64-fisher-yates-rejection-v1`) across all four policies with
  canonical `indices[0] == 0` rotation and `chain_permutation_sha256`, `main-final-pointer`, sample-window
  `sample_delta_ticks` and `end_node_indices` (`indices[cum_steps % N]`), `pooled_sample_distribution`, optional paired
  `--compare-locality` (`locality_16k` vs `locality_global` rounds and `locality_latency_delta_ns = median(global) -
  median(16k)`), `validation.checks[]`, `cpu_raw` durations, cyclic target order, statistics, and `run_accepted`.
- **`verify_patterns_result.py`**: Reconstructs all 7 canonical patterns (`sequential_forward`, `sequential_reverse`,
  `strided_64`, `strided_4096`, `strided_16384`, `strided_2mb`, `random`), `strided_2mb` skip eligibility, 64-byte
  worker partitions and strided worker reduction, SplitMix64 domain/op seeds, slot-tagged GF(2)
  `patterns-buffer-pattern-v1` and O(1) sequential/2D-partial-strided/random `patterns-read-checksum-v1` worker/run
  checksums, per-worker `splitmix64-coprime-fisher-yates-v1` random indices + `random_indices_sha256`, unique odd
  `write_pattern`/`attempt_seed`/`pre_op_sentinel` derivations, ordered 6-entry `validation.checks[]`
  (`post-validation-structure`, `read-checksum`, `write-final-touched-bytes`, `copy-final-touched-bytes`,
  `untouched-sentinel-isolation`, `src-readonly-protection`), `cpu_raw` durations, 2-axis cyclic Latin-square order,
  `memory_budget`, statistics/`relative_to_forward_pct`/CV warnings, `checkpoint_lifecycle`, and `run_accepted`.
- **Exit codes, JSON verdict, and bounds**: Shared limits are 64 MiB UTF-8 JSON, depth 64, 1,000,000 JSON nodes, and
  1,000,000 oracle/shuffle work steps across single artifacts and sweeps (plus `4,096` operation/target plans and
  `100,000` measurements). Exit `0` indicates `artifact_consistent: true` and `run_accepted: true`; exit `1` indicates
  inconsistency, a consistently described unaccepted artifact, or invalid `--max-*` `< 1`; exit `2` indicates an
  unsupported schema/methodology, resource bound, or missing required evidence (`artifact_consistent: null`). Each
  script emits a single sorted JSON verdict line matching the LLM verifier envelope (`artifact_consistent`,
  `run_accepted`, `reason_code`, `checks.{checksum,timing,build}`, `oracle_work_used`, plus `artifact_kind:
  "cpu_bandwidth_sweep"`, `"cpu_latency_sweep"`, or `"patterns_sweep"`, `planned_runs`, `completed_runs`,
  `verified_runs`, and `run_verdicts` for sweeps).
- **`make test-cpu-verifiers` and `make test-patterns-verifier`**: `make test-patterns-verifier` runs
  `tests/test_patterns_verifier.py` directly, and `make test-cpu-verifiers` runs `tests/test_cpu_bandwidth_verifier.py`,
  `tests/test_cpu_latency_verifier.py`, and `tests/test_patterns_verifier.py`. See
  [CPU Bandwidth Whitepaper](CPU_BANDWIDTH_WHITEPAPER.md), [Latency Whitepaper](LATENCY_WHITEPAPER.md), and
  [Patterns Whitepaper](PATTERNS_WHITEPAPER.md) for the exact mathematical specifications.

## Independent TLB artifact verifier

`script-examples/verify_tlb_result.py` (Python 3 standard library only, sharing `script-examples/cpu_verify_common.py`)
verifies both direct `-T` / `--analyze-tlb` schema-5 artifacts (`mode == "analyze_tlb"`, `schema_version == 5`,
`methodology_version == "tlb-analysis-v5-arm64-paired-seeded-audited"`) and schema-1 TLB sweep envelopes
(`configuration.mode == "sweep"`, `configuration.base_mode == "analyze_tlb"`, `configuration.sweep_schema_version == 1`):

```bash
python3 script-examples/verify_tlb_result.py [result.json|-] [--binary PATH] [--require-raw-timing] [--max-work N]
```

- **Shared bounds and options**: Supports positional `result`, `"-"` or piped stdin, 64 MiB UTF-8 JSON limit, depth 64,
  1,000,000 JSON nodes, and `--max-work` (default `20,000,000` shared oracle permutation/bootstrap steps; `0` skips
  chain-oracle reconstruction). `--binary PATH` hashes the supplied executable once against
  `build_manifest.binary_sha256` without running it; `--require-raw-timing` rejects missing `pilot_cpu_raw` / `cpu_raw`
  Mach ticks.
- **Verified invariants**: `component_identities`, `build_manifest`, `environment` and `memory_budget` arithmetic,
  `SplitMix64` seed hierarchy (`base_seed` -> pass/round/point task seed -> spread/packed layout seeds), cyclic-Latin
  round shuffles, canonical little-endian `uint64_t` `chain_permutation_sha256` reconstruction, Mach `pilot_cpu_raw` and
  `cpu_raw` timing & pilot-calibrated access bounds, `pilot_end_pointer_verified`, `end_pointer_verified`, and
  `chain_protected_read_only`, same-round `translation_delta_ns`, convergence and changepoint 2,000-resample bootstrap
  CIs, noise floors, two-point persistence, L1/L2 entry reach, `private_cache_knee`, `large_locality_paired_comparison`,
  `checkpoint_lifecycle`, `run_accepted`, `conclusions_valid`, and sweep Cartesian progression/homogeneity.
- **Exit codes and `make test-tlb-verifier`**: Exit `0` means `artifact_consistent: true` and `run_accepted: true`; exit
  `1` means inconsistent or consistently unaccepted; exit `2` means unsupported schema/methodology, exceeded `--max-work`
  or size limits, or missing required raw timing. `make test-tlb-verifier` runs `tests/test_tlb_verifier.py` and is
  wired into `make test-all`. See [TLB Analysis Whitepaper](TLB_ANALYSIS_WHITEPAPER.md) for the full specification.

## Independent core-to-core artifact verifier

`script-examples/verify_core_to_core_result.py` (Python 3 standard library only, sharing
`script-examples/cpu_verify_common.py`) verifies both direct `-C` / `--analyze-core2core` schema-3 artifacts
(`mode == "analyze_core2core"`, `schema_version == 3`,
`methodology_version == "core2core-v4-arm64-calibrated-balanced-128b-audited"`) and schema-1 core-to-core sweep
envelopes (`configuration.mode == "sweep"`, `configuration.base_mode == "analyze_core2core"`,
`configuration.sweep_schema_version == 1`, with sweep keys `count` in `1..INT32_MAX` and `latency-samples` in
`0..INT32_MAX`):

```bash
python3 script-examples/verify_core_to_core_result.py [result.json|-] [--binary PATH] [--require-raw-timing] [--max-work N]
```

- **Shared bounds and options**: Supports positional `result`, `"-"` or piped stdin, 64 MiB UTF-8 JSON limit, depth 64,
  1,000,000 JSON nodes, and `--max-work N` (default `1,000,000`). `--binary PATH` hashes the supplied executable once
  against `build_manifest.binary_sha256` without executing it; `--require-raw-timing` rejects missing `cpu_raw` Mach
  ticks on calibration or measured loop headlines.
- **Verified invariants**: All 22 top-level keys, `component_identities` (`core2core-components-v1`,
  `core2core-arm64-ldar-stlr-128b-v1`, `cyclic-latin-square-across-count-loops`, `bounded-loop-snapshots-v1`),
  `build_manifest`, `configuration` (18 keys) + `resolved_sources` + `argv` `-o`/`--output` parity,
  `timing.mach_timebase`, `calibration_cpu_raw` & `work_plan` pilot-to-target scaling, cyclic Latin-square
  `order_position == (s_idx - loop_index) % 3` with contiguous execution prefix and `scenario_order_balance_complete`,
  per-loop `headline_cpu_raw`, `round_trip_ns`, `one_way_estimate_ns`, `duration_quality`, `sample_window_range`,
  `sample_window_delta_ticks[]` -> `samples_ns.values`, linearly interpolated descriptive statistics and
  `headline_round_trip_ns`, 8-key scenario `thread_hints` & `interpretation`, `checkpoint_lifecycle`, `environment`,
  `quality_warnings`, 11 `counters` keys, non-complete `partial`/`interrupted`/`failed` state machines, `run_accepted`,
  and schema-1 sweep envelope progression/homogeneity.
- **Exit codes and `make test-core2core-verifier`**: Emits one sorted JSON verdict (`artifact_consistent`,
  `run_accepted`, `reason_code`, `artifact_kind: "analyze_core2core"` or `"analyze_core2core_sweep"`,
  `checks: {checksum: "unavailable", timing, build}`, `oracle_work_used`, plus sweep summary keys). Exit `0` means
  consistent and accepted; exit `1` means inconsistent or consistently unaccepted; exit `2` means unsupported
  schema/mode/methodology, exceeded `--max-work` or input/structure limits, or missing required raw timing.
  `make test-core2core-verifier` runs `tests/test_core_to_core_verifier.py` and is wired into `make test-all`. See
  [Core-to-Core Whitepaper](CORE_TO_CORE_WHITEPAPER.md) for the full specification.

## Independent GPU artifact verifier

`script-examples/verify_gpu_bandwidth_result.py` (Python 3 standard library only, sharing
`script-examples/cpu_verify_common.py`) verifies direct `-G` / `--gpu-bandwidth` schema-2 artifacts
(`mode == "gpu_bandwidth"`, `schema_version == 2`,
`methodology_version == "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"`); sweeps are
rejected with exit `2` (`unsupported-sweep`):

```bash
python3 script-examples/verify_gpu_bandwidth_result.py [result.json|-] [--binary PATH] [--require-gpu-timing] [--require-raw-timing] [--max-work N]
```

- **Shared bounds and options**: Supports positional `result`, `"-"` or piped stdin, 64 MiB UTF-8 JSON limit, depth 64,
  1,000,000 JSON nodes, `1,024` calibration attempts, `100,000` measurements, duplicate-key and non-finite rejection, and
  `--max-work N` (default `1,000,000`; `N < 1` exits `1`, budget exhaustion exits `2`). `--binary PATH` hashes the
  supplied executable once (SHA-256) against `build_manifest.binary_sha256` without running it (`checks.build` becomes
  `"binary-bound"`); `--require-gpu-timing` rejects missing/invalid `"gpu-timestamps"` across completed calibrations and
  measurements with exit `2` (`unsupported-missing-gpu-timing`); `--require-raw-timing` is accepted cleanly for GPU CLI
  parity.
- **Verified invariants**: All 29 top-level keys, `component_identities` (`gpu-bandwidth-components-v1`,
  `gpu-linear-word-mod32-tg-reduce-v2`, `2.3`, `gpu-dual-mod32-v2`, `gpu-dual-mod32-v1`, `bounded-loop-snapshots-v1`),
  `software` (`version`, `timestamp`), `build_manifest`, `methodology` (20 keys), `configuration` + `argv` `-o`/`--output`
  parity (including `"-"` and flag-shaped targets), GPU `environment` (`start`/`end` with `current_allocated_size_bytes`),
  `backend` (`initialization_status`, `device` + 5 pipelines, `compilation`, `allocation` with `private`/`tracked` data
  and `shared`/`tracked` status resources plus exact working-set headroom), `memory_budget` arithmetic, `SplitMix64`
  operation seed derivation, `work_plans[]` grid geometry / caps / 35-field `"gpu-work-plan-v1|..."` `plan_identity`
  reconstruction + SHA-256, `excluded_calibration_attempts` (monotonic stops and frozen plan equality), independent O(1)
  modulo-2^32 reconstruction of `expected_timed_accumulator` (`gpu-dual-mod32-v2`) and `expected_final_checksum`
  (`gpu-dual-mod32-v1`) across `read`/`write`/`copy`, Metal GPU timestamps (`gpu_start_seconds`, `gpu_end_seconds`,
  `gpu_elapsed_seconds`) and exact `bandwidth_gb_s = exact_payload_bytes / gpu_elapsed_seconds / 1e9`, cyclic Latin-square
  loop order, `aggregates` descriptive statistics, 8-key `counters`, schedule presence bound to
  `backend.allocation.status` (`3 * loop_count` measurement rows and `loop_count` loop records exactly when it is
  `"success"`, otherwise both arrays empty and `counters.planned_measurements == 0`), bounded `checkpoint_lifecycle`
  (`K = max(1, ceil(planned_loops / 8))`), hyphenated GPU status tokens (`not-started`, `not-run`, `not-run-timer-invalid`),
  exact `quality_warnings`, `results_complete`, and `run_accepted`.
- **Exit codes and `make test-gpu-verifier`**: Emits one sorted JSON verdict (`artifact_consistent`, `run_accepted`,
  `reason_code`, `artifact_kind: "gpu_bandwidth"`, `checks: {checksum: "independent-oracle", timing: "gpu-timestamps" | "unavailable", build: "binary-bound" | "manifest-only" | "unavailable"}`,
  `oracle_work_used`). Exit `0` means consistent and accepted (`run_accepted: true`); exit `1` means inconsistent, tampered,
  or consistently unaccepted; exit `2` means unsupported schema/mode/methodology/sweep, exceeded `--max-work` or input/structure
  limits, or missing required GPU timing. `make test-gpu-verifier` runs `tests/test_gpu_bandwidth_verifier.py` and is
  wired into `make test-all`; `tests/test_gpu_e2e_acceptance.py` provides standalone real-Metal E2E acceptance coverage.
  See [GPU Bandwidth Whitepaper](GPU_BANDWIDTH_WHITEPAPER.md) for the full specification.

## Consumer acceptance procedure

A caller accepts a benchmark conclusion only after all of the following checks succeed:

1. Launch the executable with an argv array; do not construct an unquoted shell command from external input.
2. Capture `stdout` and `stderr` separately by draining both simultaneously while the child runs, or use a
   platform/language `communicate`-equivalent that drains both pipes while the child runs; then wait for the process and
   both streams to finish.
3. Reject an empty `stdout` result with the process status and `stderr` diagnostic.
4. Parse `stdout` as exactly one JSON document with no trailing non-whitespace data.
5. Check the supported mode and schema-version field.
6. Require the expected successful process status before accepting conclusions.
7. Apply the mode-specific command-completeness predicate above.
8. Apply the selected metric's mode-specific status, non-null, and quality predicates described above.
   For LLM, balance, observed CV, duration quality, and environment are separate comparison-quality context;
   they do not add correctness predicates to `run_accepted`.

Do not wait for process exit before reading sequential pipe captures. If either `stdout` or `stderr` fills its pipe
buffer, the child can block before exit and the parent's wait can deadlock.

Language-neutral pseudocode:

```text
result = run_process(argv, capture_stdout=true, capture_stderr=true)
if result.stdout is empty:
    reject_with_diagnostic(result.exit_status, result.stderr)

document = parse_one_json_value(result.stdout)
require_only_whitespace_after_document()
require_supported_mode_and_schema(document)
require_process_completed_as_expected(result.exit_status)
require_mode_completion_predicate(document)
require_selected_metric_is_measured_and_non_null(document)
accept(document)
```

### Shell capture and jq inspection examples

Capture any supported machine-output command before applying the schema-specific checks below:

```bash
memory_benchmark --cpu-bandwidth --buffer-size 512 --count 3 --seed 42 --output - \
  >cpu_bandwidth.json 2>cpu_bandwidth.log
jq -e '.schema_version == 1 and .mode == "cpu_bandwidth" and
       .methodology_version == "cpu-bandwidth-v1-arm64-calibrated-seeded-balanced" and
       (.configuration.output_file | type) == "string" and
       .status == "complete" and .results_complete == true and
       .run_accepted == true' cpu_bandwidth.json

memory_benchmark --cpu-latency --buffer-size 512 --count 3 --seed 42 --output - \
  >cpu_latency.json 2>cpu_latency.log
jq -e '.schema_version == 1 and .mode == "cpu_latency" and
       .methodology_version == "cpu-latency-v1-arm64-calibrated-seeded-balanced" and
       (.configuration.output_file | type) == "string" and
       .status == "complete" and .results_complete == true and
       .run_accepted == true' cpu_latency.json

memory_benchmark --patterns --buffer-size 512 --count 3 --seed 42 --output - \
  >patterns.json 2>patterns.log
jq -e '.schema_version == 1 and .mode == "patterns" and
       .methodology_version == "patterns-v1-arm64-phase-calibrated-seeded-balanced" and
       (.configuration.output_file | type) == "string" and
       .status == "complete" and .results_complete == true and
       .run_accepted == true' patterns.json
```

The corresponding TLB, core-to-core, sweep, GPU, and LLM acceptance predicates are:

```bash
jq -e '.schema_version == 5 and .mode == "analyze_tlb" and
       .methodology_version == "tlb-analysis-v5-arm64-paired-seeded-audited" and
       (.configuration.output_file | type) == "string" and
       .status == "complete" and .results_complete == true and
       .run_accepted == true and .conclusions_valid == true' tlb.json

jq -e '.schema_version == 3 and .mode == "analyze_core2core" and
       .methodology_version == "core2core-v4-arm64-calibrated-balanced-128b-audited" and
       (.configuration.output_file | type) == "string" and
       .status == "complete" and .results_complete == true and
       .run_accepted == true' core2core.json

jq -e '.configuration.sweep_schema_version == 1 and
       .status == "complete" and .conclusions_valid == true' sweep.json

# Optional defensive producer-consistency check; not part of sweep acceptance.
jq -e '.completed_runs == .planned_runs' sweep.json

jq -e '.schema_version == 2 and .mode == "gpu_bandwidth" and
       .methodology_version == "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited" and
       (.configuration.output_file | type) == "string" and
       .status == "complete" and .results_complete == true and
       .run_accepted == true' gpu.json

jq -e '. as $root | .mode == "llm_memory" and .schema_version == 2 and
       .backend == "cpu" and .phase == "decode" and .kv_layout == "paged" and
       .methodology_version == "llm-memory-v2-cpu-decode-paged" and
       .resolved_plan.layout.kv_block_tokens == 16 and
       (.resolved_plan.layout.permutation_sha256 |
        type == "string" and test("^[0-9a-f]{64}$")) and
       .resolved_plan.component_identities.run_policy_version ==
         "llm-run-policy-bounded-loop-snapshots-v1" and
       .status == "complete" and .results_complete == true and .run_accepted == true and
       (.resolved_plan.scenario_plans | type) == "array" and
       (.measurements | type) == "array" and
       .counters.planned_measurements > 0 and
       (.measurements | length) == .counters.planned_measurements and
       all(.measurements[];
           .status == "measured" and (.plan_ref | type) == "number" and
           .plan_ref >= 0 and .plan_ref == (.plan_ref | floor) and
           .plan_ref < ($root.resolved_plan.scenario_plans | length) and
           $root.resolved_plan.scenario_plans[.plan_ref].scenario == .scenario)' llm_memory.json

jq -e '. as $root | .mode == "llm_memory" and .schema_version == 2 and
       .backend == "cpu" and .phase == "prefill" and .kv_layout == "contiguous" and
       .methodology_version == "llm-memory-v2-cpu-prefill-contiguous" and
       .resolved_plan.geometry.decode == null and
       .resolved_plan.geometry.prefill.prompt_tokens == 512 and
       .resolved_plan.geometry.prefill.attention_query_tile_tokens == 64 and
       .resolved_plan.component_identities.run_policy_version ==
         "llm-run-policy-bounded-loop-snapshots-v1" and
       .status == "complete" and .results_complete == true and .run_accepted == true and
       (.resolved_plan.scenario_plans | type) == "array" and
       (.measurements | type) == "array" and
       .counters.planned_measurements > 0 and
       (.measurements | length) == .counters.planned_measurements and
       all(.measurements[];
           .status == "measured" and (.plan_ref | type) == "number" and
           .plan_ref >= 0 and .plan_ref == (.plan_ref | floor) and
           .plan_ref < ($root.resolved_plan.scenario_plans | length) and
           $root.resolved_plan.scenario_plans[.plan_ref].scenario == .scenario)' llm_prefill.json
```

Common metric-inspection queries after acceptance succeeds:

```bash
# Pretty print
python3 -m json.tool cpu_bandwidth.json

# Main memory read median (GB/s)
jq '.aggregates.targets.main_memory.read.statistics.median' cpu_bandwidth.json

# Main memory latency P95 from the pooled, separate sample pass
jq '.aggregates.targets.main_memory.pooled_sample_distribution.statistics.p95' cpu_latency.json

# Paired locality delta median (requires --compare-locality)
jq '.aggregates.locality_comparison.locality_latency_delta_ns' cpu_latency.json

# Pattern random read median and status
jq '.aggregates.patterns.random.read | {status, median: .value, statistics}' patterns.json

# Pattern strided_2mb geometry, phase-count semantics, and exact totals
jq '{pattern: .resolved_plan.patterns.strided_2mb,
     plans: [.resolved_plan.operation_plans[] | select(.pattern == "strided_2mb")]}' patterns.json

# TLB L1 boundary locality (KB) and large-locality paired translation delta P50 (ns)
jq '{l1_kb: .l1_tlb_detection.boundary_locality_kb,
     large_delta_ns: .large_locality_paired_comparison.translation_delta_p50_ns}' tlb.json

# GPU validated headlines and per-measurement payload/timing/validation status
jq '.aggregates | with_entries(.value = {headline_gb_s: .value.headline_gb_s,
    sample_count: .value.sample_count, stability_quality: .value.stability_quality})' gpu.json
jq '.measurements[] | {operation, status, value_gb_s, passes: .work_plan.passes,
    exact_payload_bytes: .work_plan.exact_payload_bytes,
    gpu_elapsed_seconds: .timed.gpu_elapsed_seconds,
    validation_status: .validation.validation_status}' gpu.json

# LLM schema-2 measurement join against same-document resolved_plan.scenario_plans[]
jq '. as $root | .measurements[] as $m |
  $m.plan_ref as $ref |
  if ($ref | type) != "number" then error("missing numeric plan_ref")
  elif $ref < 0 or $ref != ($ref | floor) or
       $ref >= ($root.resolved_plan.scenario_plans | length) then error("invalid plan_ref")
  elif $root.resolved_plan.scenario_plans[$ref].scenario != $m.scenario then error("scenario mismatch")
  else $root.resolved_plan.scenario_plans[$ref] as $plan |
    {scenario: $m.scenario, status: $m.status, reason_code: $m.reason_code,
     work_unit_kind: $plan.work_unit_kind, planned_work_units: $plan.work_units,
     planned_task_accounted_bytes: $plan.task_accounted_bytes,
     layout_metadata_lookup_count_per_work_unit: $plan.layout_metadata_lookup_count_per_work_unit,
     layout_metadata_read_bytes_per_work_unit: $plan.layout_metadata_read_bytes_per_work_unit,
     synthetic_work_unit_latency_seconds: $m.synthetic_work_unit_latency_seconds,
     effective_model_payload_gb_s: $m.effective_model_payload_gb_s,
     checksum_valid: $m.checksum.checksum_valid}
  end' llm_memory.json
```

The two LLM acceptance examples consume the producer's acceptance and validate same-document plan joins; they do not
independently re-execute checksum/timing or attest to the build. Supply your requested geometry and cohort checks in
addition to the shown block-size or prompt/tile requirements. A noisy or one-loop correct result passes;
comparison-quality policy is separate. Require the successful producer process outcome before applying `jq -e`.

## Compatibility policy

- `version` (sweep envelopes) and `software.version` (CPU bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, and
  LLM) identify the application release (`SOFTVERSION` in `src/core/config/version.h`); none is a result schema version
  or compatibility selector. Consumers may retain and display this provenance independently of schema and methodology
  acceptance.
- CPU bandwidth schema 1, CPU latency schema 1, patterns schema 1, TLB schema 5, core-to-core schema 3, GPU schema 2,
  and LLM schema 2 remain authoritative at their existing locations. The schema field is intentionally not normalized
  across these established payloads.
- LLM schema 2 deliberately replaces the unpublished schema-1 shape and changes methodology selectors. The concrete
  field map describes relocation and changed acceptance; no automatic v1 reader, alias, or migration layer is provided.
  Future removal/rename/type/meaning changes require schema-version review.
- Bundled `script-examples/` scripts accept compatible software releases only when CPU bandwidth
  (`mode == "cpu_bandwidth"`, `schema_version == 1`, `cpu-bandwidth-v1-arm64-calibrated-seeded-balanced`) or CPU latency
  (`mode == "cpu_latency"`, `schema_version == 1`, `cpu-latency-v1-arm64-calibrated-seeded-balanced`),
  `status == "complete"`, `results_complete == true`, `run_accepted == true`, and consumed field shapes match. They
  retain `software.version` as provenance only and provide no translation layer for legacy standard schema-3/2,
  unversioned historical JSON layouts, or other methodology identities.
- CPU bandwidth, CPU latency, patterns, TLB, core-to-core, and LLM sweep envelopes use
  `configuration.sweep_schema_version == 1`; nested results keep their independent mode schema versions.
- Additive optional fields may remain within a schema version only when old consumers can safely ignore them.
- Removing or renaming a field, changing its type, or changing its meaning requires a mode schema-version bump.
- A methodology change that affects comparison requires the mode's methodology-version mechanism even when JSON shape
  is unchanged.
- A transport change alone does not change the measurement schema.
- Schema-location normalization belongs in client code; this API does not move existing version fields.
- Direct CPU bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, and LLM payloads retain raw
  `configuration.output_file`. With stdout transport it is the original target token `"-"`, not a filesystem path;
  `./-`, flag-shaped names, and every other non-empty non-sentinel value retain their file meaning. Nested CPU
  bandwidth, CPU latency, patterns, TLB, core-to-core, and LLM sweep payloads record `configuration.output_file: ""`
  because the sweep envelope owns persistence (while standalone GPU serializes `null` when empty). All seven primary
  modes additionally retain their exact captured `argv`.

## Benchmark process policy

Benchmark commands should be serialized and run on an otherwise idle machine. Avoid overlapping benchmark processes,
keep power and thermal conditions controlled, and use `caffeinate -i -d` for long runs when sleep would invalidate the
experiment. Process isolation is intentional: signals, QoS, large mappings, ARM64 work, and Metal resource lifetime stay
inside the launched benchmark process.
