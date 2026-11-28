# TLB Analysis Whitepaper: Standalone Audited `-T` / `--analyze-tlb` Methodology

## 1. Purpose

This document specifies how `macOS-memory-benchmark` implements standalone audited TLB analysis (`-T` / `--analyze-tlb`) under `src/tlb_analysis/`, emitting unified top-level JSON schema `5` (`mode: "analyze_tlb"`, `methodology_version: "tlb-analysis-v5-arm64-paired-seeded-audited"`, software release `0.66.0`).

The goal is to provide a reproducible, implementation-accurate, independently verifiable specification of:

- standalone CLI contract (`TlbAnalysisConfig` and exact 9-option whitelist),
- deterministic `SplitMix64` + rejection Fisher–Yates RNG hierarchy (`splitmix64-fisher-yates-rejection-v1`),
- audited buffer allocation, `mlock()`, single-thread page prefaulting, `mprotect(PROT_READ)` chain protection, `memory_latency_chase_asm` with Mach `cpu_raw` timing boundaries, terminal end-pointer verification, and canonical little-endian `uint64_t` `chain_permutation_sha256`,
- adaptive cyclic-Latin measurement workflow, boundary detection logic, confidence scoring, and derived metrics,
- bounded pass-boundary + terminal `checkpoint_lifecycle` and unified top-level JSON schema `5` (`run_accepted`, `conclusions_valid`),
- independent offline verification (`script-examples/verify_tlb_result.py`) and plotting (`script-examples/plot_analyzetlb.py`).

This is an implementation whitepaper, not a generic architecture theory paper.

## 2. Scope and Source of Truth

Primary implementation references:

- `main.cpp` (pure 7-mode router dispatching `-T` to `run_tlb_analysis_mode`)
- `src/tlb_analysis/tlb_analysis.h`, `src/tlb_analysis/tlb_analysis.cpp`
- `src/tlb_analysis/tlb_chain.h`, `src/tlb_analysis/tlb_chain.cpp`
- `src/tlb_analysis/tlb_executor.h`, `src/tlb_analysis/tlb_executor.cpp`
- `src/tlb_analysis/tlb_measurement_scheduler.h`, `src/tlb_analysis/tlb_measurement_scheduler.cpp`
- `src/tlb_analysis/tlb_runtime_policy.h`, `src/tlb_analysis/tlb_runtime_policy.cpp`
- `src/tlb_analysis/tlb_boundary_detector.cpp`
- `src/tlb_analysis/tlb_sweep_planner.h`, `src/tlb_analysis/tlb_sweep_planner.cpp`
- `src/tlb_analysis/tlb_sweep_runner.h`, `src/tlb_analysis/tlb_sweep_runner.cpp`
- `src/tlb_analysis/tlb_json.h`, `src/tlb_analysis/tlb_json.cpp`
- `src/tlb_analysis/tlb_output.h`, `src/tlb_analysis/tlb_output.cpp`
- `src/core/config/cli_parser.h`, `src/core/config/cli_parser.cpp`
- `src/core/config/mode_selector.h`, `src/core/config/mode_selector.cpp`
- `src/core/config/constants.h`, `src/core/config/version.h`
- `src/core/sweep/sweep_runner.h`, `src/core/sweep/sweep_runner.cpp`
- `src/core/audit/deterministic_rng.h`, `src/core/audit/build_manifest.h`, `src/core/audit/build_manifest.cpp`, `src/core/audit/host_environment.h`, `src/core/audit/host_environment.mm`, `src/core/audit/checkpoint_policy.h`
- `src/core/memory/memory_manager.h`, `src/core/memory/memory_manager.cpp`, `src/core/memory/memory_utils.h`, `src/core/memory/memory_utils.cpp`
- `src/asm/memory_latency.s` (`memory_latency_chase_asm`)
- `script-examples/verify_tlb_result.py`, `script-examples/cpu_verify_common.py`, `script-examples/plot_analyzetlb.py`
- `tests/fixtures/tlb-schema-v5-complete-current.json`
- `tests/test_tlb_config.cpp`, `tests/test_tlb_chain.cpp`, `tests/test_tlb_executor.cpp`, `tests/test_tlb_measurement_scheduler.cpp`, `tests/test_tlb_runtime_policy.cpp`, `tests/test_tlb_sweep_planner.cpp`, `tests/test_analysis.cpp`, `tests/test_json_schema.cpp`, `tests/test_sweep_runner.cpp`, `tests/test_tlb_verifier.py`, `tests/test_tlb_e2e_acceptance.py`

### Methodology Identity

| Property | Value |
|---|---|
| Software version | Release provenance (`software.version`, canonical `SOFTVERSION`); not a schema or methodology selector |
| Mode | `analyze_tlb` |
| JSON schema | `5` (top-level unified schema) |
| Methodology | `tlb-analysis-v5-arm64-paired-seeded-audited` |
| Component identity | `tlb-analysis-components-v5` |
| Work-plan identity prefix | `tlb-analysis-work-plan-v5` |
| Chain generator | `splitmix64-fisher-yates-rejection-v1` |
| Chain format | `tlb-chain-v5` |
| Run policy | `bounded-pass-snapshots-v1` (`checkpoint_lifecycle.checkpoint_policy: "bounded-loop-snapshots"`, `snapshot_interval_loops: 1`) |
| Chase kernel | `memory_latency_chase_asm` (`8x` unrolled `ldr x0, [x0]`, single-threaded) |
| Timing boundary | `dsb ish; isb` + Mach `HighResTimer` (`pilot_cpu_raw`, `cpu_raw` ticks) |
| Sweep envelope schema | `1` (`mode: "sweep"`, `base_mode: "analyze_tlb"`, `sweep_schema_version: 1`) |

Related user-facing docs:

- [README.md](../README.md)
- [MANUAL.md](MANUAL.md)
- [API.md](API.md)
- [CORE_TO_CORE_WHITEPAPER.md](CORE_TO_CORE_WHITEPAPER.md) — Core-to-Core Cache-Line Handoff Latency Benchmark (`-C` / `--analyze-core2core`)

## 3. CLI Contract (`TlbAnalysisConfig` & Exact 9-Option Whitelist)

### 3.1 Accepted Forms and 9-Option Whitelist

`main.cpp` routes `-T` / `--analyze-tlb` directly to `run_tlb_analysis_mode(argc, argv)`. Standalone `-T` parses into `TlbCliOptions` and resolves into `TlbAnalysisConfig` through `parse_tlb_analysis_cli()` and `build_tlb_analysis_config()` built on `src/core/config/cli_parser.{h,cpp}`. It accepts an exact **9-option whitelist**:

```text
-T, --analyze-tlb                 Run standalone audited TLB analysis (schema 5)
-D, --tlb-density <level>         Runtime profile: low, medium (default), high
-s, --latency-stride-bytes <B>    Pointer stride in bytes, 8-byte aligned <= page size (default: 256)
-m, --latency-chain-mode <mode>   Chain mode: auto (default), random-box, same-random-in-box, diff-random-in-box
                                  (global-random is rejected)
    --seed <uint64>               Explicit 64-bit base seed (0 allowed)
-o, --output <target>             Write schema-5 JSON to file, or '-' for stdout JSON
-S, --sweep <key=v1,v2,...>       Parameter sweep (keys: tlb-density, latency-stride-bytes, latency-chain-mode)
-X, --sweep-max-runs <n>          Maximum generated sweep runs (default: 16; range: 1..2^53 - 1)
-h, --help                        Display this help message and exit
```

Long value-taking options accept both space-separated (`--option <value>`) and inline (`--option=<value>`) syntax. Every option except `-S`/`--sweep` may occur at most once; `-S` is repeatable across distinct keys, and duplicate keys fail with `sweep parameter specified more than once: <key>`.

```bash
memory_benchmark -T
memory_benchmark --analyze-tlb --help
memory_benchmark --analyze-tlb --output tlb_analysis.json
memory_benchmark --output tlb_analysis.json --analyze-tlb
memory_benchmark --analyze-tlb --latency-stride-bytes 128 --output tlb_analysis_stride128.json
memory_benchmark --analyze-tlb --latency-chain-mode random-box --tlb-density medium --output tlb_analysis_medium.json
memory_benchmark --analyze-tlb --seed 123456789 --output tlb_analysis_seeded.json
memory_benchmark --analyze-tlb --tlb-density low --output - >tlb_analysis.json 2>tlb_analysis.log
memory_benchmark --analyze-tlb --sweep tlb-density=low,medium,high --output tlb_density_sweep.json
memory_benchmark --analyze-tlb --sweep tlb-density=low,medium --output - >tlb_density_sweep.json 2>tlb_density_sweep.log
memory_benchmark --analyze-tlb --sweep latency-stride-bytes=64,128 --sweep tlb-density=medium,high --sweep-max-runs 4 --output tlb_stride_density_sweep.json
```

When `-h`/`--help` is supplied with `-T`/`--analyze-tlb`, full syntactic, whitelist, duplicate, missing-value, and value-parse checks run first; once valid, `print_tlb_analysis_help()` prints dedicated `-T` help to stdout and the process exits `0` before semantic validation, OS `sysctl` queries, timer creation, seed generation, or `JsonOutputSession` setup (including `-T --output - --help` and `-T --help --output -`).

### 3.2 Stride Default and Alignment

If `--latency-stride-bytes` is omitted, the default stride is **256 bytes** (`Constants::LATENCY_STRIDE_BYTES`). Standalone `-T` stride must:

- be strictly positive (`> 0`),
- be pointer-size aligned (`stride % sizeof(uintptr_t) == 0`, i.e., 8-byte aligned on Apple Silicon),
- be no larger than the system page size (`16384` bytes on Apple Silicon).

The chain builder rounds effective spread node spacing up to a 64-byte cache-line multiple, so stride does not need to divide the system page size. These rules apply to direct options and every stride value in `--sweep`; the full Cartesian sweep is preflight-validated before run `0`.

### 3.3 Sweep Density (`-D`, `--tlb-density`)

`--tlb-density` applies only to `-T`/`--analyze-tlb` and accepts exact lowercase `low`, `medium` (default), or `high`:

- `low` (`quick` profile): up to 15 canonical base points after stride-aware filtering, refinement disabled, 7–12 adaptive rounds
- `medium` (`standard` profile, default): up to 15 canonical base points after stride-aware filtering, optional refinement around detected transitions, 10–20 adaptive rounds
- `high` (`exhaustive` profile): up to 29 canonical base points after stride-aware filtering, optional refinement around detected transitions, 15–30 adaptive rounds

### 3.4 Reproducibility Seed (`--seed`)

`--seed <uint64>` accepts `0..18446744073709551615` (`UINT64_MAX`, `0` explicitly allowed) and fixes planner order, derived per-task seeds, page-native pointer-chain permutations, and convergence/changepoint bootstrap resamples. When omitted, one 64-bit seed is generated after `--help` handling. A Cartesian sweep reuses that same base seed across every generated run. `configuration.base_seed_uint64_decimal`, `configuration.seed_source`, and `configuration.seed_derivation` record the base seed and derivation formulas as exact decimal strings.

### 3.5 Parameter Sweep (`-S`, `--sweep` and `-X`, `--sweep-max-runs`)

`-S`/`--sweep` executes a Cartesian product over allowed TLB keys and writes one combined schema-1 sweep envelope (`configuration.mode: "sweep"`, `configuration.sweep_schema_version: 1`, `configuration.base_mode: "analyze_tlb"`):

- `latency-stride-bytes`
- `latency-chain-mode`
- `tlb-density`

Sweep mode requires a non-empty `--output <target>`; an empty value is missing/invalid. Exact `-` emits one final envelope on stdout. Every other non-empty value selects a real file (including `./-` and `-G`). `-X`/`--sweep-max-runs <n>` accepts `1..9007199254740991` (`1..2^53 - 1`, `Constants::LLM_JSON_MAX_SAFE_INTEGER`) and defaults to **`16`** for `--analyze-tlb` (`256` for other sweep modes); it is accepted without `--sweep` with no effect.

Each sweep key may appear once (`sweep parameter specified more than once: <key>`), and combining a direct flag (`--latency-stride-bytes`, `--latency-chain-mode`, or `--tlb-density`) with `--sweep` for the same key is rejected (`Cannot specify both --<opt> and --sweep <key>`). `--sweep latency-chain-mode=global-random` is rejected during preflight (`error_analyze_tlb_global_random_unsupported`).

Real-file sweeps atomically checkpoint the combined envelope after each attempted run; an empty run plan or a stop observed before run `0` checkpoints a terminal zero-attempt envelope without adding a `runs[]` entry. Stdout sweeps keep the same logical transitions with lazy no-ops and emit one terminal envelope. `classify_tlb_completion()` (`src/core/sweep/sweep_runner.cpp`) increments `completed_runs` **only** when the nested `runs[].result` satisfies:

- integer non-boolean `schema_version == 5`,
- `mode == "analyze_tlb"`,
- `status == "complete"`,
- `results_complete == true`,
- `run_accepted == true`.

Nested `"interrupted"` maps to `SweepAttemptStatus::Interrupted`, `"unsupported"` and `"failed"` map to `SweepAttemptStatus::Failed`, and other states map to `SweepAttemptStatus::Partial`, propagating the nested `reason_code` (or fallback `nested-tlb-run-*` / `nested-tlb-result-incomplete`). The first incomplete attempt stops further sweep runs.

### 3.6 Rejected Forms

Options outside the 9-option whitelist (`-b/--buffer-size`, `-k/--cache-size`, `-t/--threads`, `-i/--iterations`, `-r/--count`, `-n/--latency-samples`, `-l/--latency-tlb-locality-kb`, `-u/--non-cacheable`, `--compare-locality`, GPU/LLM flags, or removed legacy flags) fail with a single-line stderr diagnostic naming the offending option (`Unsupported option '<token>': ...`). Duplicate single-occurrence flags (including `-T`/`--analyze-tlb` and `-h`/`--help`), inline values on boolean/mode flags (`--analyze-tlb=1`, `--help=1`), single-dash inline values (`-D=low`), direct+sweep conflicts, and `global-random` chain modes are rejected.

## 4. Deterministic RNG & Seed Hierarchy (`src/core/audit/deterministic_rng.h`)

All standalone TLB randomization uses `src/core/audit/deterministic_rng.h` (`kSplitMix64FisherYatesRejectionVersion = "splitmix64-fisher-yates-rejection-v1"`). `std::mt19937_64`, `std::uniform_int_distribution`, and `std::shuffle` are completely absent from `src/tlb_analysis/`.

### 4.1 SplitMix64 & Unbiased Descending Fisher–Yates Rejection Shuffle

```text
splitmix64_next(state):
  state = (state + 0x9e3779b97f4a7c15) mod 2^64
  z = state
  z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) mod 2^64
  z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) mod 2^64
  return z ^ (z >> 31)

splitmix64_mix(seed):
  state = seed
  return splitmix64_next(state)

splitmix64_bounded_draw(state, bound):
  threshold = (2^64) mod bound   // (-bound) mod bound
  loop:
    draw = splitmix64_next(state)
  until draw >= threshold
  return draw mod bound

fisher_yates_rejection_shuffle_with_state(items, state):
  for i = len(items) - 1 down to 1:
    j = splitmix64_bounded_draw(state, i + 1)
    swap(items[i], items[j])
```

### 4.2 Exact Domain Constants & Seed Derivations

Every pass, schedule order, task, spread/packed chain, and bootstrap resample derives its 64-bit state deterministically from `base_seed`:

1. **Task seed (`derive_tlb_measurement_seed(base_seed, pass, round_index, point_index)`)**:
   - Pass IDs: `base = 0`, `refinement = 1`, `validation = 2`, `large-locality = 3`.
   - `v = splitmix64_mix(base_seed ^ pass)`
   - `v = splitmix64_mix(v ^ round_index)`
   - `task_seed = splitmix64_mix(v ^ point_index)`
2. **Schedule initial order shuffle (`build_tlb_measurement_schedule`)**:
   - `order_state = derive_tlb_measurement_seed(base_seed, pass, 0, points.size())`
   - Shuffles `[0 .. points.size() - 1]` with `fisher_yates_rejection_shuffle_with_state`.
3. **Spread/Packed layout seed (`derive_tlb_chain_layout_seed(task_seed, layout)`)**:
   - `SPREAD`: `splitmix64_mix(task_seed ^ 0x535052454144ULL)` (`"SPREAD"`)
   - `PACKED`: `splitmix64_mix(task_seed ^ 0x5041434b4544ULL)` (`"PACKED"`)
4. **Inside `build_tlb_chain(..., layout_seed)`**:
   - Offset RNG state: `offset_state = layout_seed ^ 0x4f464653455453ULL` (`"OFFSETS"`)
   - Traversal RNG state: `traversal_state = layout_seed ^ 0x5452415645525345ULL` (`"TRAVERSE"`)
   - For `RandomPagesRandomOffsets` (`random-box`), both page offsets and page traversal order are shuffled using `traversal_state` and `offset_state`; for `IncreasingPagesSharedOffset` (`same-random-in-box`), one shared offset is drawn from `offset_state` and pages follow `0 .. requested_pages - 1`; for `IncreasingPagesRandomOffsets` (`diff-random-in-box`), each page draws its own offset from `offset_state` in increasing page order.
5. **Convergence bootstrap seed (`evaluate_tlb_convergence`)**:
   - Pass-level seed passed by coordinator: `base_seed ^ static_cast<uint64_t>(pass)`
   - Per-point seed inside `evaluate_tlb_convergence`: `(base_seed ^ static_cast<uint64_t>(pass)) ^ point_index`
6. **Changepoint discovery & validation bootstrap seeds (`detect_tlb_boundary_robust`)**:
   - L1 `bootstrap_seed = base_seed`
   - L2 `bootstrap_seed = base_seed ^ 0x94d049bb133111ebULL`
   - Discovery effect CI seed at candidate `index`: `bootstrap_seed ^ index`
   - Validation effect CI seed at candidate `index`: `bootstrap_seed ^ 0xd1b54a32d192ed03ULL ^ index`
   - Persistence steps `step = 1, 2` inside `evaluate_robust_evidence`: `point_seed ^ (0x9e3779b97f4a7c15ULL * step)` (where `point_seed` is the discovery or validation CI seed above).

## 5. Audited Buffer Lifecycle & Chain Executor (`tlb_executor`, `tlb_chain`)

### 5.1 Memory Budget, Buffer Allocation, QoS & Locking

`tlb_runtime_policy` and `tlb_executor` admit and allocate one analysis buffer from candidates in descending order: `1024 MiB`, `512 MiB`, `256 MiB`:

```text
maximum_node_count = candidate_bytes / page_size_bytes
scratch_bytes      = 1 MiB + 256 B * maximum_node_count
peak_bytes         = candidate_bytes + scratch_bytes
```

The conservative TLB memory budget (`calculate_tlb_memory_budget_mb`) is:

- if `available_memory_mb == 0`: `384 MiB` fallback (`used_fallback: true`)
- if `available_memory_mb <= 1024`: `min(floor(0.30 * available_memory_mb), available_memory_mb / 2)`
- otherwise: `min(floor(0.30 * available_memory_mb), available_memory_mb - 1024)`

For schema comparison, `memory_budget` also reports `allowed_memory_bytes` (`max(admitted_budget_bytes, floor(0.80 * available_memory_bytes))` when `available_memory_mb > 0`). Budget-safe candidates are attempted via `allocate_buffer_with_evidence(candidate_bytes, /*non_cacheable=*/false, "tlb_analysis")` (`MAP_PRIVATE | MAP_ANONYMOUS` + `madvise(..., MADV_WILLNEED)`), recording `AllocatedBufferEvidence` under `resolved_plan.buffer`. If no budget-safe candidate can be allocated, the command exits before running tasks.

- `lock_tlb_buffer()` attempts `mlock()` as a best-effort noise reduction. Failure records `errno` and `strerror(errno)`, appends `"mlock-failed"` to `quality_warnings`, and continues unlocked (`buffer_lock` metadata is preserved across `release_tlb_buffer_context()`).
- The main thread requests `QOS_CLASS_USER_INTERACTIVE` best-effort (`environment.main_thread_qos`). Failure appends `"main-thread-qos-not-applied"` without aborting.

### 5.2 Page-Native Spread/Packed Chain Construction & SHA-256 Permutation Digest

Every measurement task constructs one **spread** chain (`one node per requested page`, effective spacing `ceil_64(max(stride, 64))`) and one **packed** control (`same node count`, packed on consecutive 64-byte cache lines with `effective_node_spacing_bytes = 64`).

1. Pointer offsets `physical_offsets[traversal[i]]` and `next_ptr` values are staged and written to memory in **sorted `physical_writes` offset order**, so setup writes do not replay the measured traversal sequence.
2. Independent integrity validation (`validate_tlb_chain_with_scratch()`) walks `node_count` hops from `chain_head`, verifying alignment, buffer bounds, zero duplicate nodes, zero early cycles, exact return to `chain_head`, unique cache lines (`unique_cache_lines == node_count`), and (for spread) `actual_pages == requested_pages`.
3. `compute_chain_permutation_sha256()` hashes the canonical stream of `node_count` little-endian `uint64_t` values `physical_offsets[traversal[0 .. node_count - 1]]` into `chain_permutation_sha256` (64 lowercase hex characters).

### 5.3 Per-Measurement Execution Sequence (`execute_tlb_chain_measurement`)

For each leg (`spread` or `packed`) in a paired task, `src/tlb_analysis/tlb_executor.cpp` executes this exact sequence:

1. **Restore RW (`restore_tlb_buffer_rw`)**: If `buffer.read_only_protected` is set from a previous leg, call `mprotect(ptr, mapped_bytes, PROT_READ | PROT_WRITE)`. Failure sets `status = "invalid"`, `reason_code = "chain-rw-restore-failed"`.
2. **Build & verify chain (`build_tlb_chain`)**: Construct the seeded chain, verify Hamiltonian integrity, and compute `chain_permutation_sha256`. Failure sets `status = "invalid"`, `reason_code = "chain-setup-failed"`.
3. **Single-thread page prefault (`prefault_tlb_pages`)**: While the buffer is still `PROT_READ | PROT_WRITE`, read-modify-write one byte per page across `warmup_bytes = locality_bytes` (Spread) or `actual_pages * page_size_bytes` (Packed) without traversing the pointer chain. (`src/warmup/` is deleted; prefaulting is owned directly by `tlb_executor`.)
4. **Lock read-only (`protect_tlb_buffer_read_only`)**: Call `mprotect(ptr, mapped_bytes, PROT_READ)` via `protect_buffer_read_only_with_evidence` and record `chain_protected_read_only` (`ro_ok && read_only_protected && mprotect_errno == 0`). Failure sets `status = "invalid"`, `reason_code = "chain-readonly-protection-failed"`.
5. **Pilot chase (`memory_latency_chase_asm`)**:
   - `pilot_access_count = round_up(max(4096, 2 * node_count), node_count)` (`invalid-pilot-access-count` if `0`).
   - Timed via `HighResTimer` (`dsb ish; isb` + `mach_absolute_time()`), capturing `pilot_cpu_raw` (`MachTimingSnapshot`: `start_ticks`, `stop_ticks`, `delta_ticks`, `timebase_numer`, `timebase_denom`).
   - Verifies exact terminal pointer return: `pilot_end_pointer_verified = (pilot_end == chain_head_ptr)`.
   - Failure taxonomy: `pilot-kernel-failed`, `pilot-invalid-elapsed-time`, or `pilot-end-pointer-mismatch`.
6. **Main calibrated chase (`memory_latency_chase_asm`)**:
   - `access_count = calculate_tlb_calibrated_accesses(node_count, pilot_access_count, pilot_duration_ns, runtime_profile)` (rounded to a whole-chain multiple between `node_count * minimum_chain_cycles` and `max(maximum_accesses, node_count * minimum_chain_cycles)`).
   - Timed via `HighResTimer`, capturing `main_cpu_raw` (serialized as `cpu_raw`) and verifying `end_pointer_verified = (main_end == chain_head_ptr)`.
   - Failure taxonomy: `invalid-calibrated-access-count`, `main-kernel-failed`, `main-invalid-elapsed-time`, `main-end-pointer-mismatch`, or `invalid-derived-latency`.

Any invalid leg marks the measurement record `status = "invalid"` with its exact `reason_code`, retains the record in `measurement_records[]`, halts further measurements, transitions the run to `status = "failed"`, `run_accepted = false`, `conclusions_valid = false`, and triggers a terminal failure exit (`EXIT_FAILURE`).

## 6. Adaptive Scheduling, Locality Sweep, Boundary Detection & Confidence

### 6.1 Runtime Profiles and Adaptive Rounds

| Profile | `--tlb-density` | Rounds | Target per chain | Minimum chain cycles | Profile access cap | CI-width target | Convergence bootstrap resamples | Refinement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `quick` | `low` | 7–12 | 5 ms | 8 | 1,000,000 | 0.50 ns | 400 | Disabled |
| `standard` | `medium` (default) | 10–20 | 10 ms | 16 | 2,000,000 | 0.30 ns | 600 | Enabled |
| `exhaustive` | `high` | 15–30 | 20 ms | 32 | 5,000,000 | 0.15 ns | 1,000 | Enabled |

After `min_rounds` complete rounds, every completed round boundary evaluates the deterministic 95% percentile-bootstrap median CI width across all points in the pass (percentile index `floor(p * (n - 1))` for `p = 0.025, 0.975`). If every point's CI width `<= ci_width_target_ns`, the pass finishes early with `completion_reason: "ci-target-reached"`; otherwise it continues to `max_rounds` (`"maximum-rounds-reached"`). A `SIGINT`/`SIGTERM` or measurement error stops the loop immediately while retaining completed prefix records.

Each scheduled task measures both Spread and Packed in the same round. Pair order alternates by parity (`tlb_measure_spread_first`: `((round_index + order_index) % 2) == 0` runs Spread first, else Packed first) and stores `translation_delta_ns = spread.latency_ns - packed.latency_ns`. Across rounds, `build_tlb_measurement_schedule` cyclically rotates the seeded initial point permutation by `round_index` so every locality visits every intra-round position evenly.

### 6.2 Locality Sweep & Refinement

- **`low` / `medium` base set (15 canonical points)**: `16 KiB`, `64 KiB`, `128 KiB`, `256 KiB`, `512 KiB`, `1 MiB`, `2 MiB`, `4 MiB`, `8 MiB`, `12 MiB`, `16 MiB`, `32 MiB`, `64 MiB`, `128 MiB`, `256 MiB`.
- **`high` base set (29 canonical points)**: `16 KiB`, `32 KiB`, `64 KiB`, `96 KiB`, `128 KiB`, `192 KiB`, `256 KiB`, `384 KiB`, `512 KiB`, `768 KiB`, `1 MiB`, `1536 KiB`, `2 MiB`, `3 MiB`, `4 MiB`, `6 MiB`, `8 MiB`, `10 MiB`, `12 MiB`, `14 MiB`, `16 MiB`, `24 MiB`, `32 MiB`, `48 MiB`, `64 MiB`, `96 MiB`, `128 MiB`, `192 MiB`, `256 MiB`.
- **Stride-aware start**: `min_sweep_locality = page_align_up(max(16 KiB, 2 * stride_bytes))`. Points below `min_sweep_locality` are skipped; canonical points and `min_sweep_locality` are aligned up to system page size and deduplicated.
- **Refinement (`medium` / `high`)**: Around detected private-cache and provisional L1/L2 transition brackets, `8` (`REFINEMENT_SUBDIVISIONS`) evenly spaced candidate steps are rounded down to system-page boundaries, deduplicated, and filtered against existing base localities (`tlb_sweep_planner.cpp`).
- **Large-locality comparison pass**: `512 MiB` (`536,870,912` bytes), planned and executed only when `selected_buffer_mb >= 512` and base/refinement/validation complete without error or interruption.

### 6.3 Paired Boundary Detection, TLB Guard, Validation & Confidence

Let `D[r, i]` be `translation_delta_ns` at round `r` and sorted locality point `i`. For candidate index `i > segment_start_index` with `locality_bytes[i] >= tlb_guard_bytes`, where:

```text
tlb_guard_bytes = max(2 * l1_data_cache_bytes, 64 * page_size_bytes)
```

the detector forms paired round-matched point-to-point effects `E[r, i] = D[r, i] - D[r, i - 1]` (requiring at least `7` paired rounds):

1. `effect_ns = median(E[:, i]) >= 0.5 ns` (`kRobustMinimumEffectNs`).
2. `noise_floor_ns = max(0.1 ns, 1.5 * median(|prior adjacent paired effects|))`.
3. Deterministic 2,000-resample 95% bootstrap CI lower bound `> noise_floor_ns`.
4. **Strict two-point persistence**: Both `i + 1` and `i + 2` must exist (`insufficient-persistence-points` otherwise), remain `>= 0.5 ns` above pre-boundary point `i - 1`, and have 95% CI lower bounds `> noise_floor_ns` (`persistence-not-confirmed` otherwise).
5. **Independent validation pass**: Discovery candidates are deduplicated (bracket baseline `i - 1`, candidate `i`, and persistence points `i + 1`, `i + 2`) into a separate `validation` pass with pass-specific task/chain/bootstrap seeds. Accepted detection (`detected = true`) requires both `discovery.passed` and `validation.passed`.
6. **L1 / L2 selection**:
   - L1 boundary: first candidate `>= tlb_guard_bytes` passing discovery and validation.
   - L2 boundary: first candidate in the offset segment after L1 (`segment_start_index = l1.boundary_index + 1`, guard `max(tlb_guard_bytes, l1.boundary_locality_bytes)`) passing discovery and validation. On Apple Silicon, shared SLC effects mean `l2_tlb_detection` should be interpreted as an inferred secondary translation-reach boundary rather than a pure architectural L2 TLB edge.
7. **Confidence**:
   - **High**: both discovery and validation 95% CI lower bounds `>= max(1.0 ns, 2.0 * discovery_noise_floor_ns)`.
   - **Medium**: all acceptance gates pass, but the High threshold is not met.
   - Rejected candidates retain `discovery`/`validation` intervals and `rejection_reason` in `candidates[]`.

### 6.4 Derived Metrics

- **Inferred Entry Reach**:
  - `inferred_entries_min = bracket_lower_bytes / page_size_bytes`
  - `inferred_entries_max = bracket_upper_bytes / page_size_bytes`
  - `inferred_entries = (inferred_entries_min + inferred_entries_max) / 2` (secondary midpoint estimate; `primary_result: "inferred_entries_min..inferred_entries_max"`).
- **Large-Locality Paired Comparison (512 MiB)**:
  - `translation_delta_p50_ns = median(spread_latency_ns[r] - packed_latency_ns[r])` computed over same-round paired records (not `median(spread) - median(packed)`). Cache-hot paired translation stress only; not DRAM latency or an isolated page-table-walk cost.

## 7. Console Report & Bounded Checkpoint Lifecycle

### 7.1 Console Output

Human output reports `Run` (CPU, page size, stride, profile, requested/effective chain mode, seed), `Resources` (buffer lock, QoS, estimated peak vs budget), `Sweep` (IEC locality range, 512 MiB comparison eligibility), per-point rows (`translation_delta_p50_ns`, spread/packed P50 controls, active cache-line footprint, `*` `<64`-node legend, sub-resolution negative deltas displayed as `0.00 ns` while JSON preserves exact signed floats), `[Private Cache Detection]`, `[L1 TLB Detection]`, `[L2 TLB Detection]`, and `[Large-Locality Paired Comparison]`. `quick` (`low`) emits a screening-estimate note advising confirmation with `medium` or `high`.

### 7.2 Bounded Pass-Boundary + Terminal Checkpoint Lifecycle

Direct `-T` file targets (`-o <path>`, excluding `""` and `"-"`) write atomic `<target>.tmp` snapshots via `JsonOutputSession` (`run_policy_version: "bounded-pass-snapshots-v1"`, `checkpoint_lifecycle.checkpoint_policy: "bounded-loop-snapshots"`, `snapshot_interval_loops: 1`):

- `"progress"` snapshot after `base` pass (`base-pass-complete`),
- `"progress"` snapshot after `refinement` pass when non-empty (`refinement-pass-complete`),
- `"progress"` snapshot after `validation` pass when non-empty (`validation-pass-complete`),
- `"terminal"` snapshot after completion, interruption, or measurement/checkpoint failure (and post-buffer-release).

A failed file checkpoint sets `checkpoint_failed = true`, `status = "failed"`, `reason_code = "checkpoint-write-failed"`, and is terminal without retry. Exact `--output -` (stdout) and nested sweep runs (`collect_json_for_sweep`) perform lazy no-ops (`prior_file_writer_attempts: 0`, `prior_successful_file_writes: 0`) and emit one terminal Schema-5 object (stdout sends human output to `stderr`). Parse/preflight, `timer-unavailable`, and pre-initialization buffer allocation failures leave stdout empty and write no JSON file; post-initialization failures emit status-bearing Schema-5 JSON (`status: "failed"`, `run_accepted: false`, `conclusions_valid: false`). Graceful `SIGINT`/`SIGTERM` at a task boundary writes `"interrupted"` JSON (`run_accepted: false`, `conclusions_valid: false`) and returns `EXIT_SUCCESS`; consumers **must** check JSON acceptance predicates rather than process exit code alone.

## 8. Unified Top-Level JSON Schema 5 & Sweep Envelope

Schema 5 replaces the nested Schema-4 `tlb_analysis` wrapper with a flat 30-key top-level `nlohmann::ordered_json` structure (`src/tlb_analysis/tlb_json.cpp`):

1. `schema_version`: `5`
2. `mode`: `"analyze_tlb"`
3. `methodology_version`: `"tlb-analysis-v5-arm64-paired-seeded-audited"`
4. `component_identities`: `version` (`"tlb-analysis-components-v5"`), `work_plan_version` (`"tlb-analysis-work-plan-v5"`), `chain_generator_version` (`"splitmix64-fisher-yates-rejection-v1"`), `chain_version` (`"tlb-chain-v5"`), `run_policy_version` (`"bounded-pass-snapshots-v1"`)
5. `software`: `version` (`SOFTVERSION`), `timestamp` (UTC ISO-8601)
6. `build_manifest`: `binary_sha256`, `compile_flags`, `compiler`, `git_commit`, `git_dirty`, `link_flags`, `manifest_version`, `min_os`, `reason_code`, `sdk`, `status`, `target_arch`
7. `environment`: `processor_name`, `macos_version`, `performance_core_count`, `efficiency_core_count`, `logical_core_count`, decimal-string sizes (`page_size_bytes`, `l1_data_cache_bytes`, `l2_data_cache_bytes`, `available_memory_bytes`), `available_memory_source`, `main_thread_qos`, `start`, `end`
8. `configuration`: `latency_stride_bytes`, `latency_chain_mode_requested`, `latency_chain_mode`, `chain_mode_comparability`, `tlb_density`, `runtime_profile`, `base_seed_uint64_decimal`, `seed_source`, `seed_encoding`, `seed_derivation`, `buffer_size_mb`, `output_file` (`"-"` on stdout, `""` in nested sweep, or raw file string), `argv`, `non_cacheable`, `resolved_sources`, `schedule_policy`, `chain_model`, `translation_delta_definition`, `boundary_signal`, `changepoint_method`, `confidence_interval`, `bootstrap_resamples`, `minimum_effect_ns`, `persistence_points_required`, `independent_validation_required`, `adaptive_rounds`, `access_calibration`, `tlb_guard_bytes`, `fine_sweep_added_points`, `base_work_estimate`
9. `memory_budget`: decimal-string `available_memory_bytes`, `allowed_memory_bytes`, `admitted_budget_bytes`, `requested_data_bytes`, `committed_data_bytes`, `resource_rounding_bytes`, `setup_peak_bytes`, `transient_peak_bytes`, `runtime_peak_bytes`, `known_owned_peak_bytes`, `used_fallback`, `valid`, `reason_code`, `policy`
10. `buffer_lock`: `locked`, `errno`, `error`, `policy`
11. `resolved_plan`: `valid`, `reason_code`, `plan_identity` (`"tlb-analysis-work-plan-v5|<profile>"`), `selected_buffer_mb`, `buffer` (`AllocatedBufferEvidence`), `base_sweep_points[]`, `base_work_estimate`
12. `counters`: 22 keys (`planned_points`, `measured_points`, `validation_planned_points`, `validation_measured_points`, `validation_required`, `validation_status`, `validation_complete`, `rounds_per_pass`, `minimum_planned_base_validation_pairs`, `maximum_planned_base_validation_pairs`, `planned_base_validation_pairs`, `planned_base_validation_raw_measurements`, `completed_base_validation_measurement_records`, `completed_base_validation_pairs`, `completed_base_validation_raw_measurements`, `completed_large_locality_measurement_records`, `completed_large_locality_pairs`, `completed_large_locality_raw_measurements`, `total_completed_measurement_records`, `total_completed_measurement_pairs`, `total_completed_raw_measurements`, `measurement_counter_scope`)
13. `pass_summaries[]`: `pass`, `point_count`, `rounds_completed`, `converged`, `status`, `completion_reason`
14. `measurement_records[]`: `pass`, `point_index`, `locality_bytes`, `round_index`, `order_index`, `seed` (decimal string), `status`, `reason_code`, `paired_control` (`available`, `pair_order`, `spread`, `packed`, `translation_delta_ns`). Each `spread`/`packed` leg records `seed`, `status`, `reason_code`, `latency_ns`, `pilot_access_count`, `pilot_duration_ns`, `pilot_cpu_raw`, `pilot_end_pointer_verified`, `access_count`, `duration_ns`, `cpu_raw`, `end_pointer_verified`, `chain_protected_read_only`, `chain_permutation_sha256`, and `chain` diagnostics.
15. `sweep[]`: per-locality aggregated records (`locality_bytes`, `locality_kb`, `point_index`, `requested_pages`, `effective_pages`, `stride_bytes`, `refinement_source`, `bracket_lower_bytes`, `bracket_upper_bytes`, `measurements[]`, `actual_pages`, `packed_actual_pages`, `pointer_nodes`, `spread_pointers_per_page_max`, `packed_pointers_per_page_max`, `actual_unique_cache_lines`, `spread_chain`, `packed_chain`, `spread_loop_latencies_ns`, `packed_loop_latencies_ns`, `translation_deltas_ns`, `spread_p50_latency_ns`, `packed_p50_latency_ns`, `translation_delta_p50_ns`, `active_cache_line_footprint_bytes`, `short_cycle_diagnostic`, `translation_delta_definition`, plus `validation_*` arrays when validated)
16. `l1_tlb_detection` (top-level; suppressed with `detected: false` when `!conclusions_valid`)
17. `l2_tlb_detection` (top-level; suppressed with `detected: false` when `!conclusions_valid`)
18. `private_cache_knee` (top-level; suppressed with `detected: false` when `!conclusions_valid`)
19. `large_locality_paired_comparison` (top-level)
20. `status`: `"complete" | "partial" | "interrupted" | "failed" | "unsupported" | "not_started"`
21. `reason_code`
22. `results_complete`
23. `run_accepted`: `status == "complete" && results_complete && !checkpoint_failed`
24. `conclusions_valid`: equal to `run_accepted`
25. `interruption_requested`
26. `diagnostic`: string or `null`
27. `interpretation`: `dram_residency: "unverified"`, `cache_residency: "unverified"`, `non_cacheable_requested: false`, `latency_interpretation`, `chain_mode_comparability`, `comparability_requires[]`
28. `checkpoint_lifecycle`
29. `quality_warnings[]`: subset of `["environment-not-nominal", "main-thread-qos-not-applied", "mlock-failed"]`
30. `execution_time_sec`

### Authoritative Acceptance Predicate

Direct `-T` acceptance requires:

```text
schema_version == 5
&& mode == "analyze_tlb"
&& methodology_version == "tlb-analysis-v5-arm64-paired-seeded-audited"
&& component_identities match
&& status == "complete"
&& results_complete == true
&& run_accepted == true
&& conclusions_valid == true
&& configuration.output_file is a string
&& every measurement in measurement_records[] is "measured"
```

Sweep `-T --sweep` embeds Schema-5 payloads under `runs[].result` inside a Schema-1 sweep envelope (`configuration.mode: "sweep"`, `configuration.sweep_schema_version: 1`, `configuration.base_mode: "analyze_tlb"`), where `classify_tlb_completion()` enforces the nested Schema-5 predicate above and top-level acceptance is `status == "complete" && conclusions_valid == true`.

## 9. Independent Verification (`verify_tlb_result.py`), Plotting (`plot_analyzetlb.py`), and Worked Schema-5 Example

### 9.1 Independent Python TLB Verifier (`script-examples/verify_tlb_result.py`)

`script-examples/verify_tlb_result.py` (Python 3 stdlib only, sharing `script-examples/cpu_verify_common.py`, exercised by `make test-tlb-verifier` in `make test-all`) verifies direct Schema-5 artifacts and Schema-1 TLB sweep envelopes:

```bash
python3 script-examples/verify_tlb_result.py result.json [--binary ./memory_benchmark] [--require-raw-timing] [--max-work 20000000]
```

- **Bounds**: 64 MiB JSON limit, depth 64, 1,000,000 JSON nodes, and `--max-work` (default `20,000,000` shared oracle permutation/bootstrap steps; `--max-work 0` skips bounded chain-oracle reconstruction while still verifying all metadata, schedules, timing, deltas, and acceptance).
- **Verified invariants**: Top-level identity (`schema_version: 5`, `mode: "analyze_tlb"`, `methodology_version`, `component_identities`); `build_manifest` + optional `--binary` SHA-256; `environment` & `memory_budget` arithmetic; `SplitMix64` seed hierarchy (`base_seed` -> pass/round/point task seed -> spread/packed layout seeds) and cyclic-Latin schedule order; bounded LE `uint64_t` `chain_permutation_sha256` reconstruction; Mach `pilot_cpu_raw` / `cpu_raw` timing & pilot-calibrated access bounds (`--require-raw-timing`); `pilot_end_pointer_verified`, `end_pointer_verified`, and `chain_protected_read_only`; per-round `translation_delta_ns` and `sweep[]` P50s; convergence & changepoint 2,000-resample bootstrap CIs, noise floors, two-point persistence, L1/L2 entry reach, `private_cache_knee`, and `large_locality_paired_comparison`; `checkpoint_lifecycle` and `run_accepted` / `conclusions_valid`; and Schema-1 sweep Cartesian progression/homogeneity.
- **Exit codes**: `0` = `artifact_consistent: true && run_accepted: true`; `1` = inconsistent or consistently unaccepted; `2` = unsupported schema/methodology, `--max-work` / size limit exceeded, or missing raw timing with `--require-raw-timing`.

### 9.2 Plotting (`script-examples/plot_analyzetlb.py`)

`script-examples/plot_analyzetlb.py` supports unified Schema 5 (`mode: "analyze_tlb"`, `schema_version: 5`), refusing incomplete or unaccepted payloads unless `status == "complete" && results_complete is True && run_accepted is True && conclusions_valid is True`, while retaining compatibility with historical Schemas 1–4 (`configuration.schema_version` 1–4 under `tlb_analysis`).

### 9.3 Current Schema-5 Worked Example (Deterministic Exporter & Golden Fixture)

The regression test `JsonSchemaTest.TlbAnalysisExporterIncludesModeAndCoreCounts` (`tests/test_json_schema.cpp`) exercises the production `build_tlb_analysis_json()` serializer with deterministic inputs (synthetic values for schema-contract verification; live captured Apple M4 hardware evidence resides in `tests/fixtures/tlb-schema-v5-complete-current.json`):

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
    "version": "0.66.0",
    "timestamp": "2026-11-27T21:49:21Z"
  },
  "build_manifest": {
    "manifest_version": 1,
    "status": "available",
    "reason_code": "valid",
    "binary_sha256": "<64-hex-sha256>"
  },
  "environment": {
    "processor_name": "Apple M4",
    "macos_version": "27.2.1",
    "performance_core_count": 4,
    "efficiency_core_count": 6,
    "logical_core_count": 10,
    "page_size_bytes": "16384",
    "l1_data_cache_bytes": "131072",
    "l2_data_cache_bytes": "16777216",
    "available_memory_bytes": "12400459776",
    "available_memory_source": "mach-free-plus-inactive-rounded-mib",
    "main_thread_qos": {"requested": true, "applied": true, "code": 0}
  },
  "configuration": {
    "latency_stride_bytes": 256,
    "latency_chain_mode_requested": "auto",
    "latency_chain_mode": "random-box",
    "tlb_density": "low",
    "runtime_profile": "quick",
    "base_seed_uint64_decimal": "424242",
    "seed_source": "user",
    "seed_encoding": "uint64-decimal-string",
    "buffer_size_mb": 1024,
    "output_file": "tests/fixtures/tlb-schema-v5-complete-current.json",
    "argv": ["./memory_benchmark", "-T", "-D", "low", "--seed", "424242", "-o", "tests/fixtures/tlb-schema-v5-complete-current.json"],
    "non_cacheable": false,
    "resolved_sources": {
      "tlb_density": "explicit",
      "latency_stride_bytes": "default",
      "latency_chain_mode": "default",
      "seed": "explicit"
    },
    "schedule_policy": "seeded-cyclic-latin",
    "boundary_signal": "translation_delta_ns",
    "tlb_guard_bytes": 1048576
  },
  "memory_budget": {
    "available_memory_bytes": "12400459776",
    "allowed_memory_bytes": "9920367820",
    "admitted_budget_bytes": "3719299072",
    "requested_data_bytes": "1073741824",
    "committed_data_bytes": "1073741824",
    "valid": true,
    "reason_code": "valid"
  },
  "buffer_lock": {"locked": true, "errno": 0, "error": "", "policy": "best-effort; continue unlocked on failure"},
  "resolved_plan": {
    "valid": true,
    "reason_code": "valid",
    "plan_identity": "tlb-analysis-work-plan-v5|quick",
    "selected_buffer_mb": 1024
  },
  "counters": {
    "planned_points": 15,
    "measured_points": 15,
    "validation_planned_points": 9,
    "validation_measured_points": 9,
    "validation_required": true,
    "validation_status": "complete",
    "validation_complete": true,
    "completed_base_validation_pairs": 288,
    "completed_large_locality_pairs": 12,
    "total_completed_measurement_pairs": 300,
    "total_completed_raw_measurements": 600
  },
  "pass_summaries": [
    {"pass": "base", "point_count": 15, "rounds_completed": 12, "converged": false, "status": "complete", "completion_reason": "maximum-rounds-reached"}
  ],
  "measurement_records": [
    {
      "pass": "base",
      "point_index": 14,
      "locality_bytes": 268435456,
      "round_index": 0,
      "order_index": 0,
      "seed": "9083499612711079130",
      "status": "measured",
      "reason_code": "measured",
      "paired_control": {
        "available": true,
        "pair_order": "spread-first",
        "spread": {
          "seed": "8353016790950121558",
          "status": "measured",
          "latency_ns": 15.658060709635416,
          "pilot_access_count": 32768,
          "pilot_cpu_raw": {"start_ticks": "23259005282724", "stop_ticks": "23259005342948", "delta_ticks": "60224", "timebase_numer": 125, "timebase_denom": 3},
          "pilot_end_pointer_verified": true,
          "access_count": 131072,
          "cpu_raw": {"start_ticks": "23259005342952", "stop_ticks": "23259005392208", "delta_ticks": "49256", "timebase_numer": 125, "timebase_denom": 3},
          "end_pointer_verified": true,
          "chain_protected_read_only": true,
          "chain_permutation_sha256": "35801e8fd91fb342021e6a71fcdc6b8c4200e746925cdd1ea072ede8a8eca9c5"
        },
        "packed": {
          "seed": "14244991165722643309",
          "status": "measured",
          "latency_ns": 4.815419514973959,
          "pilot_end_pointer_verified": true,
          "end_pointer_verified": true,
          "chain_protected_read_only": true,
          "chain_permutation_sha256": "1a87d530a4d6ad219d096a4d5ea19834294e542b39cf9b9615df3e0a052be305"
        },
        "translation_delta_ns": 10.842641194661457
      }
    }
  ],
  "sweep": [],
  "l1_tlb_detection": {"detected": true, "boundary_locality_kb": 4096, "inferred_entries_min": 128, "inferred_entries_max": 256, "inferred_entries": 192, "primary_result": "inferred_entries_min..inferred_entries_max"},
  "l2_tlb_detection": {"detected": true, "boundary_locality_kb": 16384, "inferred_entries_min": 768, "inferred_entries_max": 1024, "inferred_entries": 896, "primary_result": "inferred_entries_min..inferred_entries_max"},
  "private_cache_knee": {"detected": true, "boundary_locality_kb": 1024},
  "large_locality_paired_comparison": {"available": true, "comparison_locality_mb": 512, "translation_delta_p50_ns": 15.49},
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "conclusions_valid": true,
  "interruption_requested": false,
  "diagnostic": null,
  "interpretation": {"dram_residency": "unverified", "cache_residency": "unverified", "non_cacheable_requested": false},
  "checkpoint_lifecycle": {
    "checkpoint_failed": false,
    "observation_point": "before-current-snapshot-preparation",
    "prior_file_writer_attempts": 2,
    "prior_successful_file_writes": 2,
    "current_request": "terminal",
    "current_persistence_success": null,
    "snapshot_interval_loops": 1,
    "checkpoint_policy": "bounded-loop-snapshots",
    "file_checkpoint_failure_is_terminal_and_not_retried": true,
    "stdout_intermediate_checkpoints_are_lazy": true
  },
  "quality_warnings": [],
  "execution_time_sec": 4.410158791
}
```

## 10. Interpretation Guidance and Limits

### Measurement Scope

- This is a user-space benchmark; it does not directly read hardware PMU counters or verify physical DRAM vs cache residency (`dram_residency: "unverified"`, `cache_residency: "unverified"`).
- `mprotect(PROT_READ)` guarantees chain immutability during timed chases, and `pilot_end_pointer_verified` / `end_pointer_verified` detect pointer-chase step or target corruption unless a fault shifts total hops by a nonzero exact multiple of `node_count`.
- Guarding with `max(2 * L1D, 64 * page_size)` reduces but does not mathematically eliminate all non-TLB cache/SLC artifacts.
- On Apple Silicon, shared System Level Cache (SLC) behavior can overlap secondary translation pressure; treat `l2_tlb_detection` as an inferred secondary boundary rather than an isolated architectural L2 TLB capacity guarantee.

### Comparing Results Across Apple Silicon Models

Require matched `schema_version` (`5`), `methodology_version` (`tlb-analysis-v5-arm64-paired-seeded-audited`), `component_identities`, runtime page size, `tlb_density`/`runtime_profile`, `latency_stride_bytes`, effective `latency_chain_mode`, selected buffer size, `software.version`, and stable thermal/power state (`environment.start`/`end`). Use `--seed` when exact workload/permutation identity must match, and verify artifacts offline with `verify_tlb_result.py --binary ... --require-raw-timing`. Compare `inferred_entries_min..inferred_entries_max` uncertainty brackets as the primary capacity output and treat `inferred_entries` as a secondary midpoint estimate.

### When L1 TLB Is Not Detected

1. **Check the selected buffer size (`resolved_plan.selected_buffer_mb`)**: Ensure the sweep spans past the TLB reach. If `256 MiB` was selected due to memory pressure, `512 MiB` `large_locality_paired_comparison` reports `available: false`.
2. **Review stride (`--latency-stride-bytes`)**: When stride exceeds half of `16 KiB` (up to `16384` bytes), `min_sweep_locality = page_align_up(max(16 KiB, 2 * stride))` rises to `32 KiB` and skips `16 KiB`, potentially obscuring an early boundary.
3. **Inspect paired JSON & verifier output**: Check `sweep[].translation_delta_p50_ns`, `l1_tlb_detection.candidates[]` (`rejection_reason`), and `quality_warnings[]`.
4. **Verify system stability**: Run with `caffeinate -i -d` on an idle machine in `nominal` thermal state without Low Power Mode.
