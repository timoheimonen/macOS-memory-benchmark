# TLB Analysis Whitepaper: Standalone Audited `-T` / `--analyze-tlb` Methodology

## 1. Purpose

This document specifies how `macOS-memory-benchmark` implements standalone audited TLB analysis (`-T` / `--analyze-tlb`) under `src/tlb_analysis/`, emitting unified top-level JSON schema `5` (`mode: "analyze_tlb"`, `methodology_version: "tlb-analysis-v5-arm64-paired-seeded-audited"`).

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
- [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#tlb-analysis-mode) — exact 9-option CLI whitelist, bounds, and sweep compatibility
- [API.md](API.md#tlb-analysis-schema-5) — process transport, checkpoints, JSON schema 5, and independent verifier contract
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md#210-srctlb_analysis--standalone-tlb-analysis-mode) — complete `src/tlb_analysis/` and test file map
- [CORE_TO_CORE_WHITEPAPER.md](CORE_TO_CORE_WHITEPAPER.md) — Core-to-Core Cache-Line Handoff Latency Benchmark (`-C` / `--analyze-core2core`)

## 3. Mode-Specific Parameters & Sweep Semantics

`main.cpp` routes `-T` / `--analyze-tlb` directly to `run_tlb_analysis_mode(argc, argv)`, parsed into `TlbAnalysisConfig` via an exact **9-option standalone whitelist** (`kTlbOptionSpecs` on `src/core/config/cli_parser.{h,cpp}`). See [PARAMETER_MATRIX.md#tlb-analysis-mode](PARAMETER_MATRIX.md#tlb-analysis-mode) for the full flag table, syntax/arity rules, rejected flags, and `-h`/`--help` behavior, and [API.md#invocation-and-stream-contract](API.md#invocation-and-stream-contract) for `--output -` stdout transport and stream separation.

Key methodology-relevant parameters:

- **Pointer stride (`-s`, `--latency-stride-bytes <B>`, default `256`)**: Must be positive, pointer-size aligned (`% 8 == 0`), and `<= page_size_bytes` (`16384` B on Apple Silicon). Exact page-size divisibility is not required because the spread chain builder rounds effective node spacing up to a 64-byte cache-line multiple.
- **Runtime density (`-D`, `--tlb-density <low|medium|high>`, default `medium`)**: Selects the `quick` (`low`: up to 15 base points, refinement disabled, 7–12 rounds), `standard` (`medium`: up to 15 base points + optional refinement, 10–20 rounds), or `exhaustive` (`high`: up to 29 base points + optional refinement, 15–30 rounds) adaptive profile (Section 6.1).
- **Chain mode (`-m`, `--latency-chain-mode <mode>`, default `auto`)**: Accepts `auto`, `random-box`, `same-random-in-box`, and `diff-random-in-box`. `global-random` is rejected (`error_analyze_tlb_global_random_unsupported`) both directly and in `--sweep`.
- **Reproducibility seed (`--seed <uint64>`)**: Accepts `0..UINT64_MAX` (`0` allowed) and fixes planner order, per-task seeds, page-native chain permutations, and convergence/changepoint bootstrap resamples. When omitted, one 64-bit seed is generated after `--help` handling and reused across all runs in a Cartesian sweep.
- **Parameter sweeps (`-S`/`--sweep`, `-X`/`--sweep-max-runs`)**: Sweeps form a Cartesian product over `latency-stride-bytes`, `latency-chain-mode`, and `tlb-density` (`--sweep-max-runs` defaults to **`16`** for `-T`, vs `256` in other modes), preflight-validate every combination before run `0`, and emit the shared schema-1 sweep envelope (`base_mode: "analyze_tlb"`). `classify_tlb_completion()` (`src/core/sweep/sweep_runner.cpp`) counts a nested run as completed only when `schema_version == 5`, `mode == "analyze_tlb"`, `status == "complete"`, `results_complete == true`, and `run_accepted == true`; the first incomplete attempt stops further runs. See [PARAMETER_MATRIX.md#sweep-compatibility](PARAMETER_MATRIX.md#sweep-compatibility) and [API.md#sweep-envelope-contract-schema-1](API.md#sweep-envelope-contract-schema-1).

```bash
memory_benchmark -T --tlb-density medium --seed 123456789 --output tlb_analysis.json
memory_benchmark -T --tlb-density low --output - >tlb_analysis.json 2>tlb_analysis.log
memory_benchmark -T --sweep latency-stride-bytes=64,128 --sweep tlb-density=medium,high --output tlb_sweep.json
```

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
3. **Single-thread page prefault (`prefault_tlb_pages`)**: While the buffer is still `PROT_READ | PROT_WRITE`, read-modify-write one byte per page across `warmup_bytes = locality_bytes` (Spread) or `actual_pages * page_size_bytes` (Packed) without traversing the pointer chain (prefaulting is owned directly by `tlb_executor`).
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
- **Refinement (`medium` / `high`)**: Around detected private-cache and provisional L1/L2 transition brackets, `8` (`kRefinementSubdivisions`) evenly spaced candidate steps are rounded down to system-page boundaries, deduplicated, and filtered against existing base localities (`tlb_sweep_planner.cpp`).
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

### 7.2 Pass-Boundary Checkpoint Cadence

Unlike loop-cadenced modes (`K = max(1, ceil(N / 8))`), direct `-T` file targets checkpoint at completed pass boundaries (`base-pass-complete`, non-empty `refinement-pass-complete`, non-empty `validation-pass-complete`) and once at command `terminal` post-buffer-release (`component_identities.run_policy_version: "bounded-pass-snapshots-v1"`, `checkpoint_lifecycle.checkpoint_policy: "bounded-loop-snapshots"`, `snapshot_interval_loops: 1`). See [API.md#checkpoints-and-final-snapshots](API.md#checkpoints-and-final-snapshots) and [API.md#pre-result-failures-help-and-exit-codes](API.md#pre-result-failures-help-and-exit-codes) for atomic file replacement, lazy `--output -` / nested-sweep no-ops, `checkpoint-write-failed`, and `SIGINT`/`SIGTERM` exit semantics.

## 8. Unified Top-Level JSON Schema 5 & Acceptance Summary

Schema 5 (`src/tlb_analysis/tlb_json.cpp`) replaces the historical nested Schema-4 `tlb_analysis` wrapper with a flat 30-key top-level `nlohmann::ordered_json` document (`schema_version: 5`, `mode: "analyze_tlb"`, `methodology_version: "tlb-analysis-v5-arm64-paired-seeded-audited"`). For the full 30-key layout, abbreviated JSON illustration, `counters` scoping, `checkpoint_lifecycle` fields, and `jq` acceptance predicates, see [API.md#tlb-analysis-schema-5](API.md#tlb-analysis-schema-5) and [API.md#consumer-acceptance-procedure](API.md#consumer-acceptance-procedure).

Mode-specific evidence semantics:

- **Per-task audit (`measurement_records[]`)**: Each record pairs `spread` and `packed` legs with `pair_order`, same-round `translation_delta_ns`, decimal-string `seed`, `pilot_cpu_raw`/`cpu_raw` Mach tick snapshots, `pilot_end_pointer_verified`/`end_pointer_verified`, `chain_protected_read_only`, `chain_permutation_sha256`, and virtual-page/cache-line `chain` diagnostics (never physical page IDs).
- **Per-locality aggregates (`sweep[]`)**: Summarizes each locality's spread/packed P50s, same-round `translation_delta_p50_ns`, active cache-line footprint, short-cycle diagnostic (`< 64` nodes), refinement bracket provenance, and `validation_*` arrays when validated.
- **Conclusion suppression (`!conclusions_valid`)**: `run_accepted` equals `status == "complete" && results_complete && !checkpoint_failed` and governs `conclusions_valid`. Whenever `!conclusions_valid`, top-level `l1_tlb_detection`, `l2_tlb_detection`, and `private_cache_knee` are suppressed (`detected: false`), and `large_locality_paired_comparison.available` is `false`.
- **Quality & scope metadata**: `interpretation` records `dram_residency: "unverified"`, `cache_residency: "unverified"`, and comparability requirements; `quality_warnings[]` is a subset of `["environment-not-nominal", "main-thread-qos-not-applied", "mlock-failed"]`.
- **Sweeps**: `-T --sweep` embeds complete Schema-5 objects under `runs[].result` inside the shared Schema-1 sweep envelope ([API.md#sweep-envelope-contract-schema-1](API.md#sweep-envelope-contract-schema-1)).

## 9. Independent Verification (`verify_tlb_result.py`) and Plotting (`plot_analyzetlb.py`)

### 9.1 Independent Python TLB Verifier (`script-examples/verify_tlb_result.py`)

`script-examples/verify_tlb_result.py` (Python 3 stdlib only, sharing `script-examples/cpu_verify_common.py`, gated by `make test-tlb-verifier` in `make test-all`) independently verifies direct Schema-5 artifacts and Schema-1 TLB sweep envelopes—reconstructing the `SplitMix64` seed hierarchy, cyclic-Latin schedules, bounded `chain_permutation_sha256` digests, Mach `pilot_cpu_raw`/`cpu_raw` timing, paired deltas, 2,000-resample bootstrap CIs, two-point persistence, L1/L2 entry reach, and acceptance invariants. See [API.md#independent-tlb-artifact-verifier](API.md#independent-tlb-artifact-verifier) for CLI options (`--binary`, `--require-raw-timing`, `--max-work`), resource limits, and exit codes.

Live captured Apple Silicon hardware evidence for Schema 5 resides in `tests/fixtures/tlb-schema-v5-complete-current.json`, and deterministic exporter schema checks live in `tests/test_json_schema.cpp` (`JsonSchemaTest.TlbAnalysisExporterIncludesModeAndCoreCounts`).

### 9.2 Plotting (`script-examples/plot_analyzetlb.py`)

`script-examples/plot_analyzetlb.py` supports unified Schema 5 (`mode: "analyze_tlb"`, `schema_version: 5`), refusing incomplete or unaccepted payloads unless `status == "complete" && results_complete is True && run_accepted is True && conclusions_valid is True`, while retaining compatibility with historical Schemas 1–4 (`configuration.schema_version` 1–4 under `tlb_analysis`).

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
