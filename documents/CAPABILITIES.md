# Measurement Capabilities

`memory_benchmark` characterizes memory-system behavior on Apple Silicon Macs running macOS 26 or later using native
ARM64 CPU paths and standalone Metal compute paths. It is designed for controlled comparisons and microarchitectural
investigation, not for producing one synthetic performance score.

Bandwidth is reported as **effective workload payload divided by measured time**. It is not a hardware-counter measurement of physical DRAM or cache-bus traffic. A large working set can make a run more useful for main-memory-focused analysis, but buffer size alone does not prove where every byte was served.

| Capability | What it measures | What it does not establish |
|---|---|---|
| CPU bandwidth (`--cpu-bandwidth`) | Effective read, write, and copy payload rate for main-memory or cache-sized working sets | Physical DRAM traffic, cache residency, or memory-controller utilization |
| GPU bandwidth (`--gpu-bandwidth`) | Audited schema-2 effective Metal compute-kernel payload rate using GPU timestamps, dual-mod32 checksums, `build_manifest` provenance, bounded checkpoints, and independent O(1) verification | Verified DRAM residency, separate VRAM performance, or CPU-to-GPU transfer rate |
| CPU latency (`--cpu-latency`) | Dependent pointer-chase load-to-use latency | Bulk bandwidth or an isolated TLB/page-walk cost |
| Access patterns (`--patterns`) | Audited read, write, and copy payload-rate sensitivity across 7 access orders, regularity, and virtual strides with GF(2) read checksums and cold post-validation | Which single cache, prefetch, translation, or scheduling mechanism caused a difference |
| TLB analysis (`--analyze-tlb`) | Audited schema-5 paired spread/packed latency deltas (`mprotect(PROT_READ)` chains, end-pointer/SHA-256 verification, Mach `cpu_raw`) and empirical boundary estimates | Guaranteed architectural TLB sizes or direct DRAM latency |
| Core-to-core (`--analyze-core2core`) | Audited schema-3 effective round-trip time of a repeated two-thread acquire/release token exchange under scheduler hints with Mach `cpu_raw` timing and bounded checkpoints | Isolated physical cache-line migration or coherence-path latency, exact physical-core placement, or a definitive topology map |
| LLM memory profile (`--llm-memory`) | Effective logical model-payload rate and synthetic work-unit latency for CPU or capability-gated Metal decode/prefill with contiguous or paged KV | Transformer computation, inference tokens/s, TTFT, physical DRAM traffic, runtime page allocation, ANE execution, or framework performance |
| JSON output (`--output`) and sweeps (`--sweep`) | Auditable measurement evidence through recoverable files or one final stdout document for every result-producing direct mode and supported sweep | Comparability when commands, software, hardware, or run conditions differ |

## CPU Memory and Cache Bandwidth

Standalone `-B`/`--cpu-bandwidth` mode (`mode: "cpu_bandwidth"`, schema 1, `cpu-bandwidth-v1-arm64-calibrated-seeded-balanced`) measures ARM64 read, write (`stnp`/`stp` pattern kernels), and copy throughput. Active targets include main memory, automatically detected L1 and L2 working sets, or a custom cache-sized target selected with `--cache-size`; `--buffer-size 0` or `--cache-size 0` selectively omits a target while requiring at least one active target.

Buffer size, worker count, loop count (default `3`), seed, and work can be controlled. When `--iterations` is omitted, excluded calibration work targets 150 ms per operation; an explicit value fixes the pass count (`1..1,000,000,000`). Repeated loops reuse frozen plans and rotate active targets and `read`/`write`/`copy` operation order in a cyclic Latin-square schedule to distribute position effects.

Large-buffer main-memory bandwidth defaults to all detected logical CPU cores, while cache targets default to one worker unless `--threads` is specified (explicit `--threads` applies to every active target and is capped per target by available workers and 64-byte slice divisibility). Worker QoS is a best-effort macOS scheduler hint, not physical-core pinning.

Before timing starts, `src` mappings are filled using an O(1) GF(2) seeded pattern (`cpu-bw-buffer-pattern-v1`) and protected read-only via `mprotect(PROT_READ)`. Timed read passes evaluate a non-cancelling per-pass checksum (`cpu-bw-read-checksum-v1`) checked against an independent closed-form oracle, while write and copy attempts undergo cold parallel full-buffer post-validation after timing stops (`pre_copy_sentinel` before copy prevents stale destination bytes from passing). Measurements record original Mach ticks (`cpu_raw`), bounded loop checkpoints (`K=max(1,ceil(count/8))`), and separate `results_complete` and `run_accepted` predicates. See the [CPU Bandwidth Whitepaper](CPU_BANDWIDTH_WHITEPAPER.md) for the complete mathematical, validation, and schema specification.

These results are useful for comparing thread scaling, operation types, working-set sizes, machines, and software revisions under matched conditions. Read, write, and copy values are effective payload rates. In particular, copy payload accounting describes logical workload bytes (`2 * passes * bytes`) rather than observed traffic on a physical bus.

## Metal GPU Memory Bandwidth

Standalone `-G`/`--gpu-bandwidth` mode (`mode: "gpu_bandwidth"`, `schema_version: 2`, `methodology_version: "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"`) measures effective read, write, and copy payload rates for versioned Metal compute kernels. GPU command-buffer timestamps define the primary timing interval. Read and write count one full-buffer payload per pass; copy counts both its read and write sides. Copy operates between Metal buffers and is not a CPU-to-GPU transfer test.

The buffers use private Metal storage on Apple Silicon unified memory. “Private” means GPU-only resource access through the API; it neither means separate VRAM nor proves physical DRAM residency. The mode requires unified memory and `MTLGPUFamilyApple7` capability or a compatible later family. Capability support is not a performance guarantee.

Automatic mode calibrates work per operation, while explicit iterations provide fixed work. Measurements include warmup, preconditioning, GPU timing, and dual-mod32 validation, so they describe steady-state warm-memory kernel execution rather than cold-cache behavior. GPU caches, dispatch overhead, other GPU activity, thermals, power state, the driver, and runtime compilation can all affect results.

Schema 2 records `component_identities` (`gpu-bandwidth-components-v1`, `gpu-linear-word-mod32-tg-reduce-v2`, MSL `2.3`, `gpu-dual-mod32-v2`, `gpu-dual-mod32-v1`, `bounded-loop-snapshots-v1`), `software` (`version`, `timestamp`), `build_manifest` (`binary_sha256`), bounded `K=max(1,ceil(count/8))` loop checkpoints + single post-release terminal snapshot (`checkpoint_lifecycle`), `results_complete`, and `run_accepted`. Saved artifacts are independently verifiable in O(1) via `script-examples/verify_gpu_bandwidth_result.py` (`make test-gpu-verifier`).

CPU and GPU GB/s should not be compared as if they were the same workload: their kernels, parallelism, resource models, and clocks differ. See the [GPU Bandwidth Whitepaper](GPU_BANDWIDTH_WHITEPAPER.md) for the full timing, resource, validation, and provenance contracts.

## Synthetic LLM Memory Profile

Standalone `--llm-memory` uses generic backend/phase/layout/work-unit vocabulary. Eight profiles are active: CPU and
Metal each support decode and prefill with contiguous or paged KV. Results use JSON schema 2. Exact methodologies are
`llm-memory-v2-cpu-decode-contiguous`, `llm-memory-v2-cpu-decode-paged`,
`llm-memory-v2-cpu-prefill-contiguous`, `llm-memory-v2-cpu-prefill-paged`,
`llm-memory-v2-metal-decode-contiguous`, `llm-memory-v2-metal-decode-paged`,
`llm-memory-v2-metal-prefill-contiguous`, and `llm-memory-v2-metal-prefill-paged`. Metal is explicitly selected with
`--llm-memory-backend metal`, rejects `--threads`, and never receives an implicit CPU fallback.

All four active Metal profiles are governed by runtime capability checks.

Each active phase executes three scenarios:

- `weights_only` reads the active-weight mapping once per work unit;
- `kv_only` performs the phase-specific K/V write and reads;
- `mixed` performs both traffic components in one timed scenario. CPU uses worker-local layer order inside one
  synchronized worker interval; Metal uses its scenario-specialized grid-stride kernel inside one GPU timestamp interval.

Every active Metal profile specializes one pipeline for each scenario and uses one workload dispatch per task, with
every requested work unit looped inside that kernel. `GPUStartTime`/`GPUEndTime` define authoritative elapsed time.
Reset, expected dual-mod32 checksum construction, and phase-neutral `kv_write` validation are excluded.
Metal prefill publishes its checked lane-local serial range-helper count and rejects overflow or more than 1,048,576
visits per lane before the checksum oracle or GPU dispatch. Contiguous tasks count their applicable weight/K/V range
visits; paged `weights_only` counts `T * L`, while paged KV-bearing owner kernels report zero and use the semantic-lookup
cap (`268,435,456` timed lookups per task, alongside Metal's `65,536` work-units-per-dispatch cap and shared `64 GiB`
task-accounted-byte guardrail).
Private/tracked W/K/V resources use exact-tail
segments no larger than 256 MiB and a Tier 2 argument buffer. Both paged Metal profiles additionally use block-aligned
K/V segments, segmented private table storage, named-lane volatile table loads with threadgroup
publication/barriers, and excluded padding-canary validation. Both paged Metal KV-bearing profiles assign
layer/batch/logical-block owners with a deterministic cyclic threadgroup map (`2*N + 1` semantic lookups per layer/batch
pair in decode and `N + 2*M` in prefill) and report their exact `actual-threadgroup-cost` accounted-byte vector,
minimum, maximum, and imbalance without claiming weighted balance. Every Metal `weights_only` task instead uses its
weight-vector grid-stride ownership and reports the same exact cost unit. Contiguous KV-bearing grids do not publish
threadgroup-cost evidence.
Runtime admission requires unified memory, Apple7-or-later
capability, Tier 2 argument buffers, `maxBufferLength >= 256 MiB`, and MSL 2.3 runtime compilation. Unsupported
capability does not authorize CPU fallback. Runtime compiler, pipeline, resource, or task failures remain terminal
failed/invalid evidence rather than changing backend. Metal results remain synthetic effective payload rates; GPU
cache/SLC/DRAM residency is not measured.

The result records the canonical embedded MSL revision, its exact runtime SHA-256, and the selected profile's
scenario-pipeline, parameter-ABI, and runtime layout-probe evidence. Metal paged prefill records executor
`llm-metal-executor-v1-prefill-paged`, schedule
`llm-metal-prefill-paged-cyclic-block-owner-grid-stride-v1`, timer
`metal-command-buffer-gpu-start-end-v1`, buffer pattern
`llm-paged-physical-buffer-pattern-v1`, write pattern `llm-metal-prefill-paged-full-prompt-affine32-v1`, and checksum
`llm-metal-paged-prefill-dual-mod32-lookup-address-mix-v1`.

With active-weight bytes `W`, layer count `L`, KV heads `h_kv`, head dimension `d_h`, KV element bytes `s_kv`, batch
`B`, and visible context `A`, define `K = L * 2 * h_kv * d_h * s_kv`. Per-work-unit effective model payload is `W` for
weights-only, `B*A*K + B*K` for KV-only, and `W + B*A*K + B*K` for mixed. The versioned crossover/classification
compares `W` with KV-read payload `B*A*K`; exact equality alone is `near_crossover`, and no class identifies a measured
hardware bottleneck.

For prefill, `--prompt-tokens P` and `--attention-query-tile-tokens Q` are required with `P >= 1` and `1 <= Q <= P`;
`--context-tokens` is rejected. One `prefill_operation` rewrites all `P` K/V records for every batch sequence, then
reads each causal prefix at tile ends `e_j = min((j+1)*Q, P)`. With `C = ceil(P/Q)` and
`S(P,Q) = sum(e_j)`, weight read is `W`, KV write is `B*P*K`, and KV read is `B*S(P,Q)*K`. Thus prefill payload is
`W`, `B*(P+S(P,Q))*K`, or `W+B*(P+S(P,Q))*K` for weights-only, KV-only, or mixed. `Q=P` reads one full prefix and
`Q=1` yields `S=triangular(P)`. Causal-pair and logical-FMA counts are audit metadata only; no FMA is executed.
CPU prefill also reports scenario-specific cost-balanced partition identities and exact per-worker minimum, maximum,
and imbalance evidence with `worker-cost` units. Contiguous Metal prefill performs the same logical full-prompt write
and tiled-prefix visits inside one scenario-specialized dispatch. A weight-bearing scenario makes one weight pass per
operation. Its checksum and source-hash-bound loop audit cover separate correctness properties.

CPU execution allocates active weights and K/V resources at their full derived sizes in ordinary cacheable anonymous
memory; Metal uses exact-tail private/tracked W/K/V segments on unified memory. Initialization and pre-touch occur before
measurement. Contiguous layout is layer, batch sequence, token, head, then head dimension. `--kv-layout` defaults to
contiguous, which rejects `--kv-block-tokens`. Paged layout uses complete
`G`-token physical blocks plus one uint32 block table and requires exactly one explicit positive power-of-two
`--kv-block-tokens G` no greater than `UINT32_MAX`; `G` may exceed the active phase length. For phase length `A`
(decode context or prefill prompt), `R = h_kv*d_h*s_kv`, and `N = ceil(A/G)`, K physical bytes are `L*B*N*G*R`, K
logical bytes remain `L*B*A*R`, and their difference is reported padding; V is identical. The table has `B*N` entries
and is a seeded, versioned bijection over the same physical-ID domain. MHA, GQA, and MQA are represented by
query-head/KV-head geometry, but physical KV payload is determined by the KV-head count.

Paged KV-bearing scenarios perform `L*B*(2*N+1)` explicit timed table loads per decode step: one paired append lookup,
`N` K-block lookups, and `N` V-block lookups per layer/batch pair. The four bytes per lookup are separately reported
layout metadata and count toward task admission, but never enter effective-model-payload GB/s. `weights_only` does not
touch the table. Terminal suffix padding is initialized and canary-validated but is neither timed payload nor accessed
by the kernel.

For paged prefill, let `m_j = ceil(e_j/G)` and `M = sum(m_j)`. A KV-bearing operation performs
`L*B*(N+2*M)` timed loads: `N` paired-write lookups plus separate `M` K-prefix and `M` V-prefix lookups per layer/batch
pair. Partial prefixes stop at the exact tile end instead of widening to a full terminal block, and the lookup total is
independent of CPU worker or Metal threadgroup count. On Metal, each logical block has one cyclic threadgroup owner for
all work units and semantic visits, so grid sizing does not duplicate table loads.

The frozen SplitMix64/Fisher-Yates permutation is validated and hashed before execution. Paged data patterns depend on
pool, physical ID, and physical offset, while the timed checksum binds logical table index, loaded physical ID,
semantic visit kind, and work-unit ordinal. Decode current-token writes or prefill final-ordinal prompt samples, plus
padding canaries, are validated after each task. Metal paged prefill therefore requires both full-prompt write validity
and applicable terminal-padding validity before publishing a measured result.
Permutation generation, initialization, expected-checksum construction, and post-validation remain outside the
synchronized CPU timing interval or Metal GPU interval. Both backends publish independent observations in
`execution.validation.checks[]`, with named structure, phase/scenario-specific write, and padding checks. Each check
records applicability, evaluation, validity, and a reason; every applicable check must be evaluated and valid for a
measurement to be accepted. These bounded checks and the timed checksum do not certify the complete memory-access
trace or prove that every possible corruption would be detected.

The reported decimal GB/s is exact logical effective model payload divided by backend-authoritative elapsed time:
synchronized worker time for CPU or `GPUStartTime`/`GPUEndTime` for Metal. A synthetic work unit is one `decode_step`
or one full-prompt `prefill_operation`, not an inference token. The mode does not run GEMM/GEMV, dequantization, RoPE,
attention math, softmax, layer normalization, framework dispatch, model loading, ANE work, or GPU execution outside the
defined Metal kernels. Prefill results do not predict TTFT. The mode also does not model growing
context, runtime page allocation,
sliding-window KV, prefix sharing,
speculative decoding, or compute-memory overlap. The active paged layout measures frozen table indirection and physical
scatter; it is not a runtime allocator and does not provide prefix sharing, eviction, copy-on-write, or sliding-window
behavior. Full-size
resources reduce the risk of accidentally benchmarking a recycled proxy buffer, but they do not prove physical DRAM
service.

The three scenarios are independently calibrated when `--iterations` is omitted and then frozen before loop zero.
Canonical frozen-plan warmups run once before loop zero. Scenario order rotates across count loops; the default count
of three gives each scenario one first, middle, and last position. This balances positions, not directed predecessor
pairs or carryover effects across scenario and loop boundaries. Only measured records with accepted timing, checksum,
applicable validation checks, and backend completion evidence enter aggregates. Each scenario's
`accepted_measurement_ids` defines the shared population for all its metrics; rates are calculated per measurement
before aggregation.

For direct LLM file output, let `K=max(1,ceil(count/8))`. An atomic progress snapshot is written after every Kth fully
completed loop, at most eight times, followed by a command-terminal snapshot on success, graceful interruption, or
representable failure. An abrupt exit can lose up to `3K` completed measurement attempts since the last successful
snapshot. A failed checkpoint is terminal and is not retried. `--llm-memory --sweep` file output instead checkpoints
the combined schema-1 sweep envelope atomically after each attempted run without intra-run LLM snapshots. Exact
`--output -` skips intermediate snapshot preparation, preserves task-boundary stop observations, and emits only one
final document (schema 2 directly, or one schema-1 sweep envelope).

Schema 2 stores canonical plans and expected checksums once, with measurement and calibration references to those
plans. `build_manifest` records available build-time Git, compiler, flags, target, SDK, and minimum-OS provenance,
plus the executable file's SHA-256 when available. CPU `execution.timing.cpu_raw` retains original Mach start, stop,
and delta ticks and the timebase for independent elapsed-time reconstruction; unavailable evidence is null.
Metal retains GPU timestamps. Build hashes bind reported content to a file; they do not authenticate execution.

The independent [LLM artifact verifier](../script-examples/verify_llm_result.py) checks both direct schema-2 results
across the eight current profiles and schema-1 LLM sweep envelopes (`configuration.mode == "sweep"`,
`configuration.base_mode == "llm_memory"`, `configuration.sweep_schema_version == 1`), using independent arithmetic for
geometry, work, checksums, timing, rates, accepted populations, statistics, and sweep plan/homogeneity rules under one
shared artifact budget. Run `python3 script-examples/verify_llm_result.py result.json`; optional `--require-raw-timing`
requires CPU raw timing evidence and `--binary PATH` checks the supplied file's hash without executing it. The verdict
separates artifact consistency from run acceptance. Unsupported profiles, unavailable required evidence, and resource
limits produce an unsupported verdict, not successful verification. An artifact cannot establish the original process
exit status or prove physical DRAM service. See the [Machine-Readable CLI API](API.md#independent-llm-artifact-verifier)
for limits and exit codes.

`results_complete` requires every planned measurement to be measured. `run_accepted` additionally requires complete
run status and no known checkpoint or command failure, with required timing, checksum, validation, and backend
completion/lifecycle evidence accepted. Acceptance is independent of position balance, sample count, CV, duration,
and environment: a correct count-one run can be accepted while `scenario_order_balance_complete` is false.
Retain the process exit status and terminal context as well as the artifact; an older snapshot cannot report a later
failure.

Comparisons require matching backend/phase/layout, schema/methodology and component identities, model/phase geometry,
fixed or automatic work policy, frozen work-plan identity, seeds, software, hardware, applicable worker counts,
conditioning, and output/checkpoint cadence, with sufficiently similar thermal/power/load conditions. Require accepted
runs and non-null selected metrics; inspect sample count, variability, duration, and environment separately. A
position-balanced comparison additionally requires `scenario_order_balance_complete`. Paged cohorts require matching
block size, physical/padding/table geometry, and permutation identity/hash; contiguous and paged samples are not
interchangeable. See the [LLM Memory Profile Whitepaper](LLM_MEMORY_PROFILE_WHITEPAPER.md) for formulas, timing,
validation boundaries, and interpretation.

## Memory and Cache Latency

Standalone `-L`/`--cpu-latency` mode (`mode: "cpu_latency"`, schema 1, `cpu-latency-v1-arm64-calibrated-seeded-balanced`, default `--count 3`) uses single-threaded dependent pointer-chase chains: each load determines the address of the next. This serial dependency suppresses memory-level parallelism and measures load-to-use latency rather than throughput.

Latency targets detected L1 and L2 cache-sized working sets (or `--cache-size`) and main memory (`--buffer-size 0` or `--cache-size 0` selectively omits a target while requiring at least one active target). Chains are built deterministically via `splitmix64-fisher-yates-rejection-v1`, cyclically rotated so `indices[0] == 0`, hashed into `chain_permutation_sha256`, prevalidated as a single Hamiltonian cycle, and protected with `mprotect(PROT_READ)`. Custom stride and locality experiments are part of this capability:

- `--latency-stride-bytes` controls the 8-byte-aligned virtual distance between chain nodes.
- `--latency-tlb-locality-kb` controls the locality window used to build the chain.
- `--latency-chain-mode` selects the chain-ordering policy (`auto`, `global-random`, `random-box`, `same-random-in-box`, or `diff-random-in-box`).
- `--iterations` sets a fixed number of complete chain cycles (`1..1,000,000,000`); omission calibrates toward 250 ms (`[100 ms, 300 ms]`).

Each per-loop headline value comes from one retained continuous pointer-chase timing pass returning to node `0` (`main-final-pointer`). A separate sample pass runs by default with 1,000 windows (`--latency-samples 0` disables sampling); sample windows continue from the preceding window's terminal pointer, verify every window's exact end node, and form a `pooled_sample_distribution` that neither defines nor weights the headline.

Explicitly passing `--compare-locality` (which requires `--buffer-size > 0` and `--latency-stride-bytes <= 8192`) runs 3 paired comparison rounds per loop before target measurements comparing a 16 KiB `random-box` chain against a `global-random` chain. Its delta (`median(global) - median(16k)`) combines cache, address-locality, and translation effects; it is not an isolated page-table-walk cost or a TLB-capacity result. A seed reproduces chain and schedule identity, not identical timings. See the [Latency Whitepaper](LATENCY_WHITEPAPER.md) for construction, validation, and timing details.

## Access-Pattern Analysis

Standalone `-P`/`--patterns` mode (`mode: "patterns"`, schema 1, `patterns-v1-arm64-phase-calibrated-seeded-balanced`, exact 11-option whitelist, default `--count 3`) compares effective `read`, `write`, and `copy` payload bandwidth across seven canonical access geometries: `sequential_forward`, `sequential_reverse`, `strided_64`, `strided_4096`, `strided_16384`, `strided_2mb`, and `random`.

The suite exposes sensitivity to access order, spatial locality, regularity, 32-byte-access / 64-byte-partitioned stride transitions, and worker count. Differences can motivate hypotheses about cache reuse, hardware prefetching, translation, scheduling, or memory-controller behavior, but the tool does not directly control or measure the prefetcher and cannot identify one mechanism as the cause. `strided_2mb` denotes a 2 MiB virtual-address stride (`large_page_backing_verified: false`, `large_page_backing_status: "not-verified"`) and does not prove physical superpage backing; use `--analyze-tlb` for controlled translation-boundary questions.

When `--buffer-size` is smaller than `stride_bytes + 32` (for example, `1 MiB` or `2 MiB` for `strided_2mb`), that pattern is published as `status: "skipped"` (`reason_code: "buffer-too-small-for-stride-transition"`) in `resolved_plan` and `aggregates` rather than failing the run, and omitted from `calibration`, `measurements[]`, and `loop_records[]`. Active strided patterns may reduce `effective_workers` so each worker performs at least two 32-byte accesses (one stride transition). Oversized buffers exceeding strict `memory_budget` (`known_owned_peak_bytes <= admitted_budget_bytes`) are rejected (`memory-budget-exceeded`) without silent downsizing.

Before timing starts, `src` is populated with a slot-tagged O(1) GF(2) pattern (`patterns-buffer-pattern-v1`) and protected via `mprotect(PROT_READ)`. Random workloads generate per-worker 32-byte-aligned index tables via `splitmix64-coprime-fisher-yates-v1` (with `random_indices_sha256` and a `<= 8 MiB` sorted validation copy). When `--iterations` is omitted, excluded calibration (`0.150 s` target in `[0.100 s, 0.250 s]`, max `2` corrections) runs once before loop `0`, plans freeze atomically in `frozen_plan_refs`, and `frozen_measurement_warmup` warms each active `(pattern, op)` before loop `0`. Repeated `--count` loops rotate both active patterns and `read`/`write`/`copy` operations in a 2-axis cyclic Latin-square schedule. Timed reads verify non-cancelling per-worker and folded `patterns-read-checksum-v1` values against O(1) sequential and 2D partial-cycle strided oracles; write (`memory_write_pattern_loop_asm`, `memory_write_reverse_pattern_loop_asm`, `memory_write_strided_phased_pattern_loop_asm`, `memory_write_random_pattern_loop_asm`) and copy runs use unique odd `write_pattern` / `pre_op_sentinel` values and undergo parallel cold 100% touched-byte and 100% untouched-sentinel post-validation (`execution.validation.checks[]` with 6 checks), recording Mach `cpu_raw` ticks and `K=max(1,ceil(count/8))` bounded loop checkpoints. See the [Patterns Whitepaper](PATTERNS_WHITEPAPER.md) for the complete mathematical, validation, and schema specification.

## TLB Analysis

Standalone `-T`/`--analyze-tlb` mode (`mode: "analyze_tlb"`, schema 5, `tlb-analysis-v5-arm64-paired-seeded-audited`, exact 9-option whitelist) estimates translation-related boundaries by sweeping exact active-page counts. At each point it compares a one-node-per-page spread chain with a packed control matched for node count and active cache-line footprint. The primary signal is their same-round `spread - packed` translation delta.

All schedule shuffles, task/layout seed derivations, page-native chains (`splitmix64-fisher-yates-rejection-v1`), convergence evaluations, and changepoint/validation bootstraps use deterministic `SplitMix64` RNG (`src/core/audit/deterministic_rng.h`). Before each measurement leg, the executor restores `PROT_READ | PROT_WRITE` (`restore_tlb_buffer_rw`), constructs and independently validates the chain (`chain_permutation_sha256` over little-endian `uint64_t` physical offsets), prefaults pages single-threaded (`prefault_tlb_pages`), locks the mapping read-only via `mprotect(PROT_READ)` (`chain_protected_read_only`), and executes `memory_latency_chase_asm` for both pilot and calibrated passes with `MachTimingSnapshot` ticks (`pilot_cpu_raw`, `cpu_raw`) and terminal end-pointer verification (`pilot_end_pointer_verified`, `end_pointer_verified`).

Pairs are measured in a reproducible cyclic-Latin order across adaptive rounds. Confidence intervals, two-point persistence checks, and an independent validation pass gate accepted boundary candidates. Density profiles (`low`, `medium`, `high`) trade runtime for measurement depth and refinement. Direct file targets write bounded pass-boundary atomic checkpoints (`base`, non-empty `refinement`/`validation`) plus a terminal snapshot (`checkpoint_lifecycle`), while `--output -` emits one final schema-5 payload to stdout and routes human output to stderr. Consumers check separate `results_complete`, `run_accepted`, and `conclusions_valid` predicates, and offline verification is supported via `script-examples/verify_tlb_result.py` (`make test-tlb-verifier`).

Results can include likely L1/L2 boundary candidates and inferred entry ranges, spread/packed controls, translation deltas, locality sensitivity, confidence, ambiguity, and rejected-candidate evidence. These are empirical estimates, not guaranteed architectural capacities. Cache and locality effects can remain because user space cannot observe every translation structure directly. The large-locality comparison is neither direct DRAM latency nor an isolated page-table-walk measurement.

See the [TLB Analysis Whitepaper](TLB_ANALYSIS_WHITEPAPER.md) for the methodology, schema 5, and verification contract.

## Core-to-Core Cache-Line Handoff

Standalone `-C`/`--analyze-core2core` mode (`mode: "analyze_core2core"`, schema 3, `core2core-v4-arm64-calibrated-balanced-128b-audited`, exact 7-option whitelist) measures the effective elapsed time of a repeated two-thread acquire/release token-exchange protocol with 128-byte shared-state isolation (`shared_state_isolation_bytes: 128`). The result includes the protocol instructions, coherence behavior, and scheduler effects; it is not a direct observation of physical cache-line migration or an isolated coherence-fabric latency. The mode reports a continuous round-trip headline (`median-p50` across `--count` loops, default `3`), an estimated one-way value (`0.5 * round_trip_ns`), repeatability across loops, and a separate distribution of sample-window means (`--latency-samples`, default `1000`, with `0` disabling sample windows).

Scheduler-hint scenarios (`no_affinity_hint`, `same_affinity_tag`, `different_affinity_tags`) receive their own excluded calibrated work plans (`work_plan.calibrated`, `calibration_cpu_raw`), and their order rotates across loops in cyclic Latin-square order to reduce systematic position bias. Measurements retain Mach `timing.mach_timebase`, per-loop `headline_cpu_raw` and `sample_window_delta_ticks[]`, `build_manifest`, and start/end `environment` snapshots; direct file targets write bounded completed-loop atomic checkpoints (`K=max(1,ceil(count/8))`) plus one terminal snapshot (`checkpoint_lifecycle`), while exact `--output -` emits one final schema-3 payload on stdout. macOS user space cannot guarantee exact physical-core pinning, so results are scheduler-influenced handoff measurements rather than definitive topology probes. Consumers check separate `results_complete` and `run_accepted` predicates; for affinity-policy comparisons, additionally require `interpretation.affinity_hint_comparison_interpretable == true` (meaning `run_accepted == true` and successful affinity API returns in every measured affinity record, while QoS outcomes are still inspected separately). Independent verification is supported via `script-examples/verify_core_to_core_result.py` (`make test-core2core-verifier`).

See the [Core-to-Core Whitepaper](CORE_TO_CORE_WHITEPAPER.md) for the assembly protocol, schema 3, and result contract.

## Parameter Sweeps and JSON Evidence

Built-in sweeps execute supported parameter lists without shell orchestration. `--cpu-bandwidth` can sweep `buffer-size`, `cache-size`, and `threads`; `--cpu-latency` can sweep `buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, and `latency-chain-mode` (not `threads`); `--patterns` can sweep `buffer-size` and `threads`; `--analyze-tlb` supports `latency-stride-bytes`, `latency-chain-mode`, and `tlb-density`; `--analyze-core2core` supports `count` and `latency-samples`; and `--llm-memory` supports `context-tokens` (decode), `prompt-tokens` and `attention-query-tile-tokens` (prefill), and `kv-block-tokens` (paged KV).
Multiple sweep options form a Cartesian product, and combined output requires `--output`. GPU schema 2 does not support sweeps.

JSON is designed as auditable evidence, not merely a list of numbers. It preserves the resolved configuration, work and seed identity, measurements, statistics, status, and enough completion information to distinguish complete, partial, interrupted, and unavailable results. Missing measurements are nullable rather than represented by numeric zero.

Every result-producing direct mode and supported sweep reserves the exact target `--output -` for
machine-readable output: stdout contains one final JSON document and the post-parse human transcript is routed to
stderr. An empty output value disables JSON for a direct command but is missing/invalid for a sweep. Every other
non-empty value is a file target, including `./-` and flag-shaped names such as `-G`. File output is atomic; CPU
bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, LLM, and sweep files retain their mode-specific checkpoints, while stdout remains
final-only. Direct CPU bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, and LLM stdout skip intermediate snapshot preparation while preserving
task-boundary stop observations.
The current support matrix and process acceptance procedure are in the [Machine-Readable CLI API](API.md).

CPU bandwidth (`-B`), CPU latency (`-L`), and patterns (`-P`) results use schema version `1` (`mode: "cpu_bandwidth"` with
`methodology_version: "cpu-bandwidth-v1-arm64-calibrated-seeded-balanced"`, `mode: "cpu_latency"` with
`methodology_version: "cpu-latency-v1-arm64-calibrated-seeded-balanced"`, and `mode: "patterns"` with
`methodology_version: "patterns-v1-arm64-phase-calibrated-seeded-balanced"`), standalone TLB analysis (`-T`) uses
top-level schema version `5` (`mode: "analyze_tlb"` with `methodology_version: "tlb-analysis-v5-arm64-paired-seeded-audited"`),
standalone core-to-core analysis (`-C`) uses top-level schema version `3` (`mode: "analyze_core2core"` with
`methodology_version: "core2core-v4-arm64-calibrated-balanced-128b-audited"`), and standalone GPU bandwidth (`-G`) uses
top-level schema version `2` (`mode: "gpu_bandwidth"` with
`methodology_version: "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"`),
all preserving raw `configuration.output_file`, `build_manifest`, timing evidence (`cpu_raw` / `calibration_cpu_raw` /
`headline_cpu_raw` / `sample_window_delta_ticks[]` / Metal GPU timestamps), `checkpoint_lifecycle`,
`results_complete`, and `run_accepted`. Alongside `-M` LLM schema 2 (`verify_llm_result.py`, `make test-llm-verifier`),
all seven modes are independently verifiable via `script-examples/verify_cpu_bandwidth_result.py`,
`script-examples/verify_cpu_latency_result.py`, `script-examples/verify_patterns_result.py`,
`script-examples/verify_tlb_result.py`, `script-examples/verify_core_to_core_result.py`, and
`script-examples/verify_gpu_bandwidth_result.py`
(`make test-patterns-verifier`, `make test-cpu-verifiers`, `make test-tlb-verifier`, `make test-core2core-verifier`,
`make test-gpu-verifier`, and `make test-llm-verifier`). Bundled `script-examples/` scripts
accept compatible producer releases after validating schema 1, mode, methodology identity, `status == "complete"`,
`results_complete == true`, `run_accepted == true`, and consumed field shapes, retaining `software.version` as provenance
only without translating legacy standard JSON layouts. (`plot_analyzetlb.py` supports TLB schema 5 with `run_accepted == true`
alongside historical TLB schemas 1–4.)

Sweep output retains completed evidence even when a later run stops. Consumers should check the mode-specific status and completeness indicators before using aggregate conclusions. Exact schemas, checkpoint behavior, and inspection examples are in the [User Manual](MANUAL.md#json-output-format) and [Technical Specification](TECHNICAL_SPECIFICATION.md#18-json-output-contract).

## Interpretation and Further Documentation

Results depend on scheduling, background load, thermals, power management, working-set size, and software state. For comparisons:

1. Keep commands, seeds, versions, relevant hardware settings, and run conditions matched.
2. Prevent sleep and minimize unrelated activity during long runs.
3. Prefer repeated loops; examine variability and tail percentiles alongside medians.
4. Use sufficiently large buffers for main-memory-focused work while retaining the effective-payload interpretation boundary.
5. Compare multiple strides and locality settings before attributing a latency change to translation or prefetch behavior.
6. Treat `--non-cacheable` as a best-effort cache-discouraging hint, not true uncached memory.
7. Reject incomplete runs when valid conclusions require complete evidence.

For example:

```bash
caffeinate -i -d memory_benchmark --cpu-bandwidth --count 10 --buffer-size 1024 --output baseline.json
```

For a direct machine-consumer run:

```bash
memory_benchmark --patterns --buffer-size 512 --count 5 --seed 42 --output - \
  >patterns.json 2>patterns.log
```

See the [Machine-Readable CLI API](API.md) for process integration, the [User Manual](MANUAL.md) for complete option
semantics and workflows, the [Technical Specification](TECHNICAL_SPECIFICATION.md) for implementation contracts, and
the mode-specific whitepapers for measurement methodology.
