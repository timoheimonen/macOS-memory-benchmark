# macOS Memory Benchmark - User Manual

## Table of Contents

1. [Introduction](#introduction)
2. [Quick Start](#quick-start)
3. [Key Concepts](#key-concepts)
4. [Command-Line Options](#command-line-options)
5. [Mode Compatibility](#mode-compatibility)
6. [Common Workflows](#common-workflows)
7. [Understanding Console Output](#understanding-console-output)
8. [Working with JSON Output](#working-with-json-output)
9. [Visualization Scripts](#visualization-scripts)
10. [Running Under Active System Load](#running-under-active-system-load)
11. [Best Practices and Pitfalls](#best-practices-and-pitfalls)
12. [Troubleshooting](#troubleshooting)
13. [Additional Resources](#additional-resources)

---

## Introduction

`macOS-memory-benchmark` is a low-level Apple Silicon benchmark tool for:

- Effective CPU read/write/copy payload bandwidth for cache-sized and main-memory-sized working sets
- Dependent pointer-chase latency for cache-sized and large working sets
- Memory access pattern analysis (sequential/strided/random)
- Standalone paired TLB analysis
- Standalone core-to-core cache-line handoff latency analysis
- Standalone Metal GPU memory read/write/copy bandwidth
- Standalone synthetic CPU and capability-gated Metal LLM decode/prefill profiling with both KV layouts
- Cartesian parameter sweeps for supported benchmark modes

Target platform is **macOS on Apple Silicon**.

This manual focuses on practical usage, workflows, console interpretation, and troubleshooting. For authoritative contracts and methodology internals, see:

- [README.md](../README.md) — quick start and repository overview
- [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md) — exhaustive CLI flag reference, defaults, numeric bounds, mode whitelists, and sweep rules
- [API.md](API.md) — machine-readable CLI transport, JSON schemas, checkpoints, acceptance predicates, and verifier contracts
- [CAPABILITIES.md](CAPABILITIES.md) — measurement scope and interpretation boundaries
- [TECHNICAL_SPECIFICATION.md](TECHNICAL_SPECIFICATION.md) — architecture, execution flow, and memory model
- Mode whitepapers: [CPU Bandwidth](CPU_BANDWIDTH_WHITEPAPER.md), [Latency](LATENCY_WHITEPAPER.md), [Patterns](PATTERNS_WHITEPAPER.md), [TLB Analysis](TLB_ANALYSIS_WHITEPAPER.md), [Core-to-Core](CORE_TO_CORE_WHITEPAPER.md), [GPU Bandwidth](GPU_BANDWIDTH_WHITEPAPER.md), and [LLM Memory Profile](LLM_MEMORY_PROFILE_WHITEPAPER.md)

---

## Quick Start

### Prerequisites

- Apple Silicon Mac running macOS 26 or later
- Xcode Command Line Tools
- GoogleTest for C++ tests; Python 3 for build provenance and the Python tests in the aggregate `make test-all` gate. `jq` is
  optional for JSON inspection and the jq-backed latency-script path.
- For `--gpu-bandwidth`: a unified-memory Metal device supporting `MTLGPUFamilyApple7` or a compatible later family.
  Capability support is distinct from a controlled performance-validation cohort.
- For LLM Metal: Apple7-or-later capability, unified memory, Tier 2 argument buffers, and
  `maxBufferLength >= 256 MiB`.

`GTEST_DIR` may select another GoogleTest installation. Its static archives must not require a newer macOS version than
the benchmark build's deployment target.

Install tools:

```bash
xcode-select --install
```

### Install

Homebrew:

```bash
brew install timoheimonen/macOS-memory-benchmark/memory-benchmark
```

Build from source:

```bash
git clone https://github.com/timoheimonen/macOS-memory-benchmark.git
cd macOS-memory-benchmark
make
```

Test and coverage targets:

```bash
make test                  # deterministic unit suite
make test-script-examples  # current script-example JSON entry paths
make test-patterns-verifier # independent patterns artifact & mutation tests
make test-cpu-verifiers    # independent CPU bandwidth, CPU latency & patterns verifier tests
make test-tlb-verifier     # independent TLB schema-5 artifact & mutation tests
make test-core2core-verifier # independent core-to-core schema-3 artifact & mutation tests
make test-gpu-verifier     # independent GPU schema-2 artifact & mutation tests
make test-llm-verifier     # independent LLM artifact contract and mutation tests
make test-integration      # real Apple Silicon/CLI workflows
make test-all              # all GTest cases, then script-example, LLM verifier, CPU verifier, TLB verifier, core-to-core verifier, and GPU verifier tests
make coverage-unit        # isolated LLVM report under /tmp
make coverage-all
```

Coverage reports are written to `/tmp/membenchmark-coverage-{unit,all}/report.txt`. The denominator contains
production C++ and Objective-C++ only and excludes tests, GoogleTest, the bundled JSON header, generated files, and
assembly. The macOS 26.0 build links the system Metal and Foundation frameworks. GPU kernels are embedded MSL 2.3
source compiled at runtime; the optional offline Metal Toolchain is not required.

`make test-all` requires Python 3 for its script-example, LLM verifier, CPU verifier, TLB verifier, core-to-core verifier, and GPU verifier tests. It does not require `jq`.

### First run

Running with no arguments shows help and exits `0` (passing modifier options without a primary mode flag fails with an
error instead of falling back to help):

```bash
memory_benchmark
```

To run the standalone audited CPU bandwidth benchmark:

```bash
memory_benchmark --cpu-bandwidth
```

To run the standalone audited CPU pointer-chasing latency benchmark:

```bash
memory_benchmark --cpu-latency
```

To run the standalone GPU bandwidth suite:

```bash
memory_benchmark --gpu-bandwidth
```

To run a bounded fixed-work synthetic LLM decode-memory profile:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --iterations 1 --count 3
```

To run the same decode geometry with 16-token physical KV blocks:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --kv-layout paged --kv-block-tokens 16 --iterations 1 --count 3 --seed 42
```

To run contiguous full-prompt prefill with 64-token query tiles:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --phase prefill \
  --prompt-tokens 512 --attention-query-tile-tokens 64 \
  --iterations 1 --count 3
```

If built from source, use `./memory_benchmark` instead.

All command examples in this manual use the installed/`PATH` form (`memory_benchmark ...`).
If running from an uninstalled local source build, prefix commands with `./`.

For longer runs, prevent sleep:

```bash
caffeinate -i -d memory_benchmark --cpu-bandwidth --count 10 --buffer-size 1024
```

---

## Key Concepts

### Bandwidth vs latency

- **Bandwidth (GB/s)**: effective workload payload divided by measured time, not directly observed physical traffic
- **Latency (ns)**: per-access delay, measured using dependent pointer chasing

Both matter: some workloads are throughput-bound, others are access-latency-bound.

### GPU effective memory bandwidth

GPU mode measures the versioned Metal compute kernels' effective read, write, and copy payload rate. It uses two
suite-resident private/tracked data buffers in Apple Silicon unified memory plus a small shared/tracked status buffer.
`MTLStorageModePrivate` limits CPU access to the Metal resource; it does not mean a discrete VRAM allocation.

The exact numerator is:

| Operation | Exact payload per pass |
|---|---:|
| Read | `buffer_size_bytes` |
| Write | `buffer_size_bytes` |
| Copy | `2 × buffer_size_bytes` |

The reported decimal GB/s is `exact_payload_bytes / gpu_elapsed_seconds / 1e9`. Copy ping-pongs A→B and B→A and is
aggregate read-plus-write throughput. It is not a CPU↔GPU transfer measurement. The primary duration is one completed
Metal command buffer's `GPUEndTime - GPUStartTime`, not host wall time.

GPU samples have steady-state warm-memory semantics. Initialization, one same-shape warmup, deterministic
preconditioning, and validation are excluded from the primary time. GPU caches are not flushed, and the implementation
cannot prove physical traffic: JSON always records `dram_residency: "unverified"`. A 64 MB or larger private buffer may
still be cache- or dispatch-dominated. CPU and GPU GB/s values are not directly comparable because their kernels, timing
boundaries, parallelism, cache behavior, resource modes, and validation overhead differ.

### Synthetic LLM memory payload

LLM-memory schema 2 uses generic backend/phase/layout/work-unit vocabulary. Theoretical attention context
uses query-head count `h_q`; actual prefix-read geometry uses tile `Q`. They are different inputs. Theoretical
causal/attention/FMA overflow becomes null with `arithmetic-overflow` in `resolved_plan.model_context.prefill`;
actual byte/lookup/size overflow still rejects the workload. No FMA computation is performed. This revision activates all eight
backend/phase/layout profiles: CPU and Metal each support decode and prefill with contiguous or paged KV. Prefill uses
`work_unit_kind: "prefill_operation"`; decode uses `"decode_step"`. Metal never falls back to CPU.

All four active Metal profiles are governed by runtime capability checks.

`--kv-layout` defaults to `contiguous`. Paged layout requires `--kv-block-tokens <G>` (or `--sweep kv-block-tokens=...`,
not both). `G` must be positive, a power of two, and no greater than `UINT32_MAX`; it may be larger than the active
phase's sequence length. Contiguous layout rejects both `--kv-block-tokens` and `--sweep kv-block-tokens=...`, so a
block size is never silently ignored or defaulted.

Each selected profile measures three memory-only scenarios for one explicitly supplied phase geometry. `weights_only`
reads all active weights once per work unit. `kv_only` performs the phase-specific K/V writes and reads. `mixed`
performs both kinds of work in one timed scenario. CPU uses worker-local layer order inside one synchronized worker
interval; Metal uses its scenario-specialized grid-stride kernel inside one GPU timestamp interval. In decode, the K/V
schedule appends the current token's K and V records and reads the complete fixed visible history. In prefill, both
backends and layouts use the full-prompt population and tiled-prefix schedule defined separately below.

For decode, let `W` be active-weight bytes per decode step, `L` the layer count, `h_kv` the KV-head count, `d_h` the
head dimension, `s_kv` the KV element width, `B` the batch size, and `A` the fixed visible context including the
current token. Define `R = h_kv * d_h * s_kv`, the size of one K or V token record in one layer, and:

```text
K = L * 2 * h_kv * d_h * s_kv
KV read / decode work unit   = B * A * K
KV append / decode work unit = B * K
```

The effective model payloads per work unit are `W`, `B*A*K + B*K`, and `W + B*A*K + B*K` for weights-only, KV-only,
and mixed. Reported GB/s divides those exact logical W/K/V bytes by backend-authoritative time: synchronized worker time
for CPU or `GPUStartTime`/`GPUEndTime` for Metal. The traffic crossover
`W / (B*K)` and the
versioned current-context classification compare weight bytes with KV-read bytes only; exact equality is
`near_crossover`. They do not locate a measured hardware bottleneck.

Contiguous K/V uses `[layer][batch][token][kv_head][head_dimension]` order and has equal logical and physical lengths.
Paged K/V uses complete physical blocks and one shared uint32 block table. For block size `G`:

```text
N = ceil(A / G)
physical blocks per layer = B * N
block bytes = G * R
last block tokens = A - (N - 1) * G
last block valid bytes = last block tokens * R
K logical bytes = L * B * A * R
K physical bytes = L * B * N * block bytes
K layout padding bytes = K physical bytes - K logical bytes
block table entries = B * N
block table bytes = 4 * block table entries
```

V has the same byte counts. Each batch sequence's final physical block is allocated in full. Its unused suffix is
initialized, pre-touched, protected by a canary, and excluded from timed work and effective model payload. The table is
a bijection over physical IDs `0 .. B*N-1`. A versioned SplitMix64/Fisher-Yates rejection shuffle derives it once from
the command seed. Entries are four-byte uint32 values, `UINT32_MAX` is reserved as an invalid sentinel, and `B*N` may
not exceed `UINT32_MAX`. The table's domain, resolved seed, algorithm, entry count, and little-endian SHA-256 are frozen
for the whole command. Warmup, calibration, and every scenario/loop use the same table.

Paged `weights_only` does not touch the table. For paged decode, `kv_only` and `mixed` perform one paired append lookup,
`N` K-scan lookups, and `N` V-scan lookups for every layer/batch pair:

```text
lookups / decode work unit = L * B * (2 * N + 1)
metadata bytes / decode work unit = 4 * lookups
accounted bytes = effective model payload bytes + metadata bytes
```

Each lookup is an explicit uint32 load inside the timed CPU assembly or Metal MSL kernel, followed by physical-address
calculation. Metadata bytes count toward the 64 GiB task guardrail but not the GB/s numerator. The paged checksum binds
logical table index, loaded physical ID, append/K/V visit kind, and work-unit ordinal; physical initialization also
depends on pool, physical ID,
and physical offset. Post-task validation checks current-token writes and padding canaries without adding to elapsed
time.

CPU contiguous-decode checks every byte of both K/V append records for all layers and batches
against the final task-local ordinal `T-1`, after timer stop and all worker joins. A mismatch yields
`decode-post-validation-failed`: the invalid attempt is retained with null rates and excluded from
aggregates. The timed workload and checksum algorithm are unchanged. KV-write evidence applies only
to KV-bearing scenarios; schema 2 retains independent write, structure and applicable padding verdicts with the
existing sampling limits. No new memory scan or stronger fault-coverage claim follows from naming these checks. CPU paged decode weights-only checks its append slots and padding; CPU paged prefill weights-only checks padding,
not valid prompt contents.
See the [CPU final-state evidence contract](API.md#result-schemas-and-completion) for field and null semantics.


Treat a matching LLM checksum as a bounded consistency check. All four CPU weight paths have demonstrated
within-span parity collisions, and the shared Metal helper has two affine lanes that depend on the same content sum.
The Metal helper test is not a full-backend acceptance test. Separate final-state checks can reject a task whose
checksum still matches; such a task keeps null rates and stays outside aggregates. Prefill checks selected final-state
locations, not every prompt byte. CPU paged decode weights-only checks append slots and padding, while paged prefill weights-only checks padding only. Metal
weights-only does not perform those KV checks. Source hashes and generated event lists describe a build, not a GPU
runtime trace. Consult the [profile fault matrix](LLM_MEMORY_PROFILE_WHITEPAPER.md#checksum-fault-model-and-evidence-limits)
for detected mutations, conditional coverage, and blind spots; use the [API contract](API.md#result-schemas-and-completion)
for status/null/acceptance rules.

For prefill, prompt length `P` and query-tile length `Q` are explicit. Define `C = ceil(P/Q)`, tile ends
`e_j = min((j+1)*Q, P)`, and `S(P,Q) = sum(e_j)`. One full-prompt work unit has:

```text
KV write / prefill operation = B * P * K
KV read / prefill operation  = B * S(P,Q) * K
```

Prefill payload is `W`, `B*(P+S(P,Q))*K`, or `W+B*(P+S(P,Q))*K` for weights-only, KV-only, or mixed. Each owner writes
its prompt tokens in ascending order, K then V for each token, before that owner's reads; no global worker barrier is
implied. Each increasing tile then reads the complete owned K prefix followed by the complete owned V prefix. `Q=P`
scans one full prefix; `Q=1` gives `S=triangular(P)`. Reported causal-pair and logical attention/FMA counts are theoretical
model context, not executed compute or measured memory traffic. The intended checksum accumulation includes each
tile-read visit; equality alone does not establish every executed visit. For a KV-bearing CPU task, excluded
post-validation checks each owner's deterministic first/middle/last canonical-word samples, including bytes clipped to
owner boundaries, against the final operation ordinal `T-1`. For a KV-bearing Metal prefill task, it checks
representative/boundary byte locations per layer/batch sequence in both K and V against that ordinal; paged Metal
additionally validates applicable terminal padding canaries. Neither path rereads every prompt record.

For paged prefill, define `N = ceil(P/G)`, `m_j = ceil(e_j/G)`, and `M = sum(m_j)`. Each layer/batch pair performs `N`
paired K/V block lookups while populating the prompt, followed by `M` K-prefix and `M` V-prefix lookups across the
tiles:

```text
lookups / prefill work unit = L * B * (N + 2 * M)
metadata bytes / prefill work unit = 4 * lookups
accounted bytes = effective model payload bytes + metadata bytes
```

Partial tile prefixes visit only the exact valid bytes through `e_j`, including a partial terminal block. The timed
checksum binds logical table index, loaded physical ID, visit kind, and operation ordinal non-separably. Paged prefill
therefore preserves the same logical payload as contiguous prefill while reporting table-read metadata separately.
Post-validation checks final-ordinal prompt samples and the physical pools' terminal padding canaries. On Metal, the
row-major `L*B*N` owner ordinals use a deterministic cyclic threadgroup assignment for every work unit and semantic
visit. The grid reports the exact per-threadgroup accounted-byte vector, minimum, maximum, and imbalance without
claiming weighted balance; changing the threadgroup count does not duplicate lookups.

CPU uses full-size ordinary cacheable mappings; Metal uses exact-tail private/tracked segments on unified memory.
Initialization/pre-touch, same-shape warmup, calibration, JSON, expected-checksum construction, and post-validation are
outside elapsed time; permutation preparation and worker creation are additional CPU exclusions. Full-size resources
prevent a small proxy buffer from masquerading as a larger model, but they do not prove physical DRAM service. A
synthetic decode step or full-prompt prefill operation is not an inference token. Prefill does not predict TTFT. The
profile excludes Transformer math, model/framework dispatch, ANE work, GPU execution outside the defined Metal
kernels, growing context, runtime page allocation, prefix sharing, sliding-window KV, and compute-memory overlap.

### Memory hierarchy behavior

- L1 and L2 normally serve accesses with much lower latency than a main-memory-sized working set
- Small test buffers can become cache-dominated
- Larger working sets reduce cache dominance but do not prove that every access was served by physical DRAM
- Auto cache tests target full detected L1/L2 capacity, then apply stride/page alignment (so printed buffer sizes can be slightly smaller)

### Pointer-chase latency and TLB locality

Latency tests use dependent pointer-chase chains. `--latency-tlb-locality-kb` controls how the chain is constructed:

- `1024` (default): randomized within 1 MB windows, plus randomized window order
- `0`: fully global random chain
- when the effective chain mode uses locality, non-zero values must be multiples of system page size

`--latency-chain-mode` controls pointer-chain ordering policy:

- `auto` (default): preserves current behavior (`random-box` when locality > 0, `global-random` when locality = 0)
- `global-random`: full-buffer random permutation
- `random-box`: random order within locality boxes and random box traversal order
- `same-random-in-box`: same in-box random pattern reused across boxes (increasing box order)
- `diff-random-in-box`: independently randomized in-box pattern per box (increasing box order)

Explicit box modes require non-zero `--latency-tlb-locality-kb`; `auto` accepts zero and resolves to `global-random`.

`--latency-stride-bytes` controls spacing between chain nodes. Smaller stride biases toward same-page reuse;
larger stride increases page turnover pressure.

Use `0` when you explicitly want a global-random chain. It can increase page turnover, but it does not isolate
translation effects.

In `--cpu-latency` mode, explicitly passing `--compare-locality` (which requires `--buffer-size > 0` and
`--latency-stride-bytes <= 8192`) runs `3` paired comparison rounds per loop before target measurements comparing a
16 KiB `random-box` chain against a `global-random` chain, and reports:

- `16KB P50` (`aggregates.locality_comparison.locality_16k_latency_ns`)
- `Global P50` (`aggregates.locality_comparison.global_random_latency_ns`)
- `Delta` (`aggregates.locality_comparison.locality_latency_delta_ns = median(global) - median(16k)`)

Each round rebuilds both layouts from recorded derived seeds and uses the frozen main-memory `complete_chain_cycles`.
The delta combines locality, cache, and translation effects and is not an isolated page-walk cost; use `--analyze-tlb`
for controlled translation-boundary conclusions. Without `--compare-locality`, `locality_comparison` is `null`.

### Pattern benchmarks

Standalone patterns mode (`-P`/`--patterns`, schema 1, `mode: "patterns"`, `methodology_version: "patterns-v1-arm64-phase-calibrated-seeded-balanced"`) measures audited effective `read`, `write`, and `copy` bandwidth across seven canonical access geometries:

- `sequential_forward`
- `sequential_reverse`
- `strided_64` (64-byte stride)
- `strided_4096` (4096-byte stride)
- `strided_16384` (16 KiB stride)
- `strided_2mb` (2 MiB virtual stride)
- `random` (32-byte-aligned per-worker unique permutation)

Pattern bandwidth is effective payload bandwidth, not inferred physical DRAM or cache-bus traffic. Each valid access processes a 32-byte payload (half of a 64-byte cache line, not a complete cache-line payload). Copy counts both the read and write sides, for 64 payload bytes per logical copy access (`exact_payload_bytes = 2 * total_accesses * 32`). Reported `bandwidth_gb_s` uses exact completed payload divided by Mach `cpu_raw` elapsed seconds (`10^9` bytes/s).

Before timing begins, persistent `src` and `dst` `mmap` buffers are allocated with `AllocatedBufferEvidence` (`madvise` `MADV_RANDOM` under `-u`, else `MADV_WILLNEED`). `src` is populated with the slot-tagged O(1) GF(2) pattern `patterns-buffer-pattern-v1` and protected read-only via `mprotect(PROT_READ)`. Before `copy` attempts (and `write` attempts where `has_untouched_dst_bytes` is true), `dst` is filled outside the timer with a unique odd `pre_op_sentinel`. Timed `read` passes compute non-cancelling per-worker and folded `patterns-read-checksum-v1` accumulators checked against O(1) sequential and 2D partial-cycle strided oracles; `write` (using `memory_write_pattern_loop_asm`, `memory_write_reverse_pattern_loop_asm`, `memory_write_strided_phased_pattern_loop_asm`, and `memory_write_random_pattern_loop_asm`) and `copy` attempts use unique odd `write_pattern` values and undergo parallel cold post-validation over 100% of touched bytes and 100% of untouched sentinel bytes (`execution.validation.checks[]` with 6 checks).

Strided plans use deterministic 64-byte-partitioned worker spans (`partition_patterns_64b`). On every pass, the ARM64 strided kernel advances the starting phase by 32 bytes modulo `stride_bytes`, so sparse tests do not repeatedly hit only phase-zero slots. Because pass-to-pass phase rotation varies per-pass access counts when `span_bytes` is not a full stride multiple, JSON `resolved_plan.operation_plans[]` records `accesses_per_pass` (phase 0), `min_accesses_per_pass`, `max_accesses_per_pass`, `completed_phase_cycles`, `total_accesses`, and `exact_payload_bytes` (while each `measurements[]` row records `completed_passes` and `completed_exact_payload_bytes`). Do not compute exact totals by multiplying `accesses_per_pass * passes`; use `total_accesses` and `exact_payload_bytes`. Stride labels are virtual byte distances, not page-size claims: `native_page_size_bytes` and `stride_equals_native_page_size` record whether a stride matches the OS page size (`16384` on Apple Silicon), and `strided_2mb` reports `large_page_backing_verified: false` / `large_page_backing_status: "not-verified"`.

Every active strided worker must perform at least two 32-byte accesses (one stride transition). If requested workers cannot satisfy that rule, `effective_workers` is reduced for that strided pattern. When `buffer_bytes < stride_bytes + 32` (for `strided_2mb`, `buffer_bytes < 2 MiB + 32 B`, such as 1 MiB or 2 MiB buffers), the pattern is published as `status: "skipped"` (`reason_code: "buffer-too-small-for-stride-transition"`) in `resolved_plan` and `aggregates` rather than failing the run, and omitted from `calibration`, `measurements[]`, and `loop_records[]`.

For `random`, selected accesses per pass are `min(total_slots, clamp(total_slots, 1000, 1_000_000))` where `total_slots = buffer_bytes / 32`, distributed proportionally across 64-byte worker spans. Each worker generates its own 32-byte-aligned offsets via `splitmix64-coprime-fisher-yates-v1` from `random_domain_seed` (with canonical `random_indices_sha256` and a `<= 8 MiB` sorted copy for untouched-sentinel checks) before calibration or timing starts.

Timing starts only after every worker completes best-effort `QOS_CLASS_USER_INTERACTIVE` setup and reaches the synchronized start gate, and stops after the last worker issues `dsb ish` and `HighResTimer::stop()` (`dsb ish; isb` + `mach_absolute_time()`). Unless `--iterations` is supplied, excluded auto-calibration runs once before loop `0` (`calibration_shape_warmup`, `pilot`, up to `2` `correction` steps targeting `0.150 s` in `[0.100 s, 0.250 s]`, plus optional `single_unit_confirmation_warmup`/`single_unit_confirmation`), freezes `frozen_plan_refs` atomically, and runs one `frozen_measurement_warmup` per active `(pattern, op)` before loop `0` (there are no per-loop warmups inside timed loops).

Across repeated `--count` loops (default `3`), both active patterns (`loop % active_patterns.size()`) and operations (`loop % 3`) rotate in a 2-axis cyclic Latin-square schedule (`pattern_order_balance_complete` and `operation_order_balance_complete`). Headline `aggregates.patterns.<kind>.<op>.value` is the P50 median of `measured` loops (alongside `relative_to_forward_pct` and full `statistics`); CV warnings trigger at `n >= 3` above `5.0%` for streaming patterns (`sequential_forward`, `sequential_reverse`, `strided_64`) and above `10.0%` for sparse patterns (`strided_4096`, `strided_16384`, `strided_2mb`, `random`). Unavailable or skipped metrics store `null` plus explicit `status`/`reason_code`, never `0`. See [PATTERNS_WHITEPAPER.md](PATTERNS_WHITEPAPER.md) for the complete specification.

---

## Command-Line Options

All seven primary modes share one descriptor-driven CLI parser. Long value-taking options accept both space-separated (`--buffer-size 512`, `--output -`) and inline (`--buffer-size=512`, `--output=-`, `--sweep=buffer-size=128,256`) syntax; boolean and primary-mode flags reject inline values, and single-dash options are one-character space-separated flags only. Every option except repeatable `-S`/`--sweep` may appear at most once per command.

Running `memory_benchmark` with no arguments prints help to `stdout` and exits `0`; passing modifier options without a primary mode flag fails with `EXIT_FAILURE`. Every primary mode accepts `-h`/`--help` (for example, `memory_benchmark --llm-memory -h`) to inspect its exact whitelist and usage.

For the exhaustive 38-flag reference, defaults, numeric limits, exact per-mode whitelists, and parsing/validation rules, see [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md#all-flags) and [Validation Rules and Constraints](PARAMETER_MATRIX.md#validation-rules-and-constraints).

### Primary modes

| Mode | Purpose | Default `--count` | Sweep support | Exact option whitelist |
|---|---|---:|---|---|
| `-B`, `--cpu-bandwidth` | Audited CPU read/write/copy bandwidth (main memory + L1/L2 or `--cache-size`) | `3` | Yes (`buffer-size`, `cache-size`, `threads`) | [CPU Bandwidth Mode](PARAMETER_MATRIX.md#cpu-bandwidth-mode) (12 options) |
| `-L`, `--cpu-latency` | Audited CPU pointer-chase latency (L1/L2 or `--cache-size` + main memory) with optional `--compare-locality` | `3` | Yes (`buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, `latency-chain-mode`) | [CPU Latency Mode](PARAMETER_MATRIX.md#cpu-latency-mode) (16 options) |
| `-P`, `--patterns` | Audited 7-pattern CPU access-pattern bandwidth (`sequential_*`, `strided_*`, `random`) | `3` | Yes (`buffer-size`, `threads`) | [Patterns Mode](PARAMETER_MATRIX.md#patterns-mode) (11 options) |
| `-T`, `--analyze-tlb` | Standalone paired spread/packed TLB analysis with adaptive rounds and bootstrap CIs | adaptive | Yes (`latency-stride-bytes`, `latency-chain-mode`, `tlb-density`) | [TLB Analysis Mode](PARAMETER_MATRIX.md#tlb-analysis-mode) (9 options) |
| `-C`, `--analyze-core2core` | Standalone two-thread acquire/release token-handoff latency across scheduler-hint scenarios | `3` | Yes (`count`, `latency-samples`) | [Core-to-Core Analysis Mode](PARAMETER_MATRIX.md#core-to-core-analysis-mode) (7 options) |
| `-G`, `--gpu-bandwidth` | Standalone Metal GPU read/write/copy effective compute-payload bandwidth | `3` | No | [GPU Bandwidth Mode](PARAMETER_MATRIX.md#gpu-bandwidth-mode) (7 options) |
| `-M`, `--llm-memory` | Standalone CPU or capability-gated Metal synthetic LLM decode/prefill memory profile | `3` | Yes (`context-tokens`, `prompt-tokens`, `attention-query-tile-tokens`, `kv-block-tokens`) | [LLM Memory Mode](PARAMETER_MATRIX.md#llm-memory-mode) (23 options) |

### Commonly used options

| Category | Options | Practical summary |
|---|---|---|
| Core controls | `-b`/`--buffer-size <MB>`, `-i`/`--iterations <N>`, `-r`/`--count <N>`, `-t`/`--threads <N>`, `--seed <uint64>` | Main buffer defaults to `512` MB (`0` omits main memory in `-B`/`-L`; min `64` MB in `-G`). Omitting `--iterations` auto-calibrates work (`150 ms` for `-B`/`-P`/`-G`/`-M`, `250 ms` for `-L`); an explicit value locks fixed work. `--threads` defaults to detected CPU cores for main memory/patterns/CPU LLM (cache targets default to `1` in `-B`); rejected by `-L` and Metal `-M`. `--seed` reproduces workload/chain/schedule identity. |
| Cache & memory hints | `-k`/`--cache-size <KB>`, `-u`/`--non-cacheable` | `--cache-size` (`16..1048576` KB, or `0` to omit cache targets in `-B`/`-L`) replaces auto L1/L2 detection with a single `custom` target. `--non-cacheable` applies best-effort `madvise(MADV_RANDOM)` hints in `-B`/`-L`/`-P` (not true uncached memory). |
| Latency & TLB | `-n`/`--latency-samples <N>`, `-s`/`--latency-stride-bytes <B>`, `-m`/`--latency-chain-mode <mode>`, `-l`/`--latency-tlb-locality-kb <KB>`, `--compare-locality`, `-D`/`--tlb-density <low\|medium\|high>` | `--latency-samples` defaults to `1000` (`0` disables sample windows; headlines always come from the separate continuous pass). Stride defaults to `256` B; locality defaults to `1024` KB (`0` selects global-random under `auto`). `--compare-locality` runs paired 16 KiB vs. global-random rounds in `-L`. `--tlb-density` (`medium` default) sets `-T` point/round depth. |
| LLM geometry & backend | `--llm-memory-backend <cpu\|metal>`, `--weight-size-mb`, `--layers`, `--query-heads`, `--kv-heads`, `--head-dim`, `--phase <decode\|prefill>`, `--context-tokens`, `--prompt-tokens`, `--attention-query-tile-tokens`, `--kv-layout <contiguous\|paged>`, `--kv-block-tokens`, `--kv-element-bytes <1\|2\|4>`, `--batch-size` | Common model geometry (`--weight-size-mb`, `--layers`, `--query-heads`, `--kv-heads`, `--head-dim`) is required. Decode requires `--context-tokens`; prefill requires `--phase prefill`, `--prompt-tokens`, and `--attention-query-tile-tokens`. Paged KV requires power-of-two `--kv-block-tokens` (rejected by contiguous layout). Metal never falls back to CPU. |
| Output & sweeps | `-o`/`--output <target>`, `-S`/`--sweep <key=a,b>`, `-X`/`--sweep-max-runs <N>`, `-h`/`--help` | `-o <file>` writes atomic checkpoints + final JSON; `-o -` writes one final JSON document to `stdout` and routes human output to `stderr`. Repeatable `-S`/`--sweep` runs a Cartesian sweep (requires non-empty `-o`; default cap `256`, or `16` for `-T`). When `stderr` is an interactive TTY, all modes and sweeps display a synchronous single-line progress bar strictly between timed windows. |

---

## Mode Compatibility

Key rules enforced by the CLI parser and preflight validators:

- **Primary modes are mutually exclusive:** specify exactly one of `-B`, `-L`, `-P`, `-T`, `-C`, `-G`, or `-M`.
- **Strict per-mode whitelists:** any option outside the active mode's whitelist (for example, `--threads` with `--cpu-latency` or Metal `--llm-memory`, `--non-cacheable` with `--gpu-bandwidth` or `--llm-memory`, or cache/latency flags with `--patterns`) fails immediately with `Unsupported option '<token>': ...`.
- **No direct + sweep collision:** combining a direct flag and `--sweep` for the same key (such as `--buffer-size 512 --sweep buffer-size=256,512`) is rejected across all sweep-capable modes.
- **No GPU sweeps:** `--gpu-bandwidth` is standalone-only and rejects `--sweep` and `--sweep-max-runs`.
- **At least one target:** `-B` and `-L` allow `--buffer-size 0` or `--cache-size 0` to omit a target, but not both simultaneously.

For the full mode-by-option matrix, sweep-key compatibility table, and every invalid-flag case, see [Compatibility Matrix](PARAMETER_MATRIX.md#compatibility-matrix), [Sweep Compatibility](PARAMETER_MATRIX.md#sweep-compatibility), and [Compatibility and Incompatibility Cases](PARAMETER_MATRIX.md#compatibility-and-incompatibility-cases).

### Representative valid commands

```bash
# Audited CPU bandwidth with custom cache target and explicit threads
memory_benchmark --cpu-bandwidth --buffer-size 512 --cache-size 4096 --threads 4 --count 5 --output bw_custom.json

# Audited CPU latency with paired 16 KiB vs. global-random comparison
memory_benchmark --cpu-latency --compare-locality --count 5 --output cpu_lat_locality.json

# Direct automation: one final JSON document on stdout, human log on stderr
memory_benchmark --patterns --count 5 --buffer-size 512 --output - >patterns.json 2>patterns.log

# Standalone TLB analysis and core-to-core handoff analysis
memory_benchmark --analyze-tlb --seed 123456789 --output tlb_analysis.json
memory_benchmark --analyze-core2core --count 5 --latency-samples 2000 --output core2core.json

# Standalone Metal GPU bandwidth (fixed work)
memory_benchmark --gpu-bandwidth --buffer-size 512 --iterations 24 --count 9 --seed 123456789 --output gpu_fixed.json

# Standalone LLM memory profile (Metal paged prefill)
memory_benchmark --llm-memory --llm-memory-backend metal --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --phase prefill --prompt-tokens 512 \
  --attention-query-tile-tokens 64 --kv-layout paged --kv-block-tokens 16 \
  --iterations 1 --count 3 --seed 42 --output llm_metal_prefill_paged.json

# Cartesian parameter sweep (schema-1 envelope embedding per-run payloads)
memory_benchmark --cpu-latency --count 5 --sweep buffer-size=256,512,1024 \
  --sweep latency-tlb-locality-kb=16,1024,0 --output latency_sweep.json
```

### Common invalid combinations

```bash
memory_benchmark --threads 4                                        # missing primary mode flag
memory_benchmark --cpu-bandwidth --cpu-latency                      # multiple primary modes
memory_benchmark --cpu-latency --threads 4                          # latency is single-threaded
memory_benchmark --cpu-bandwidth --buffer-size 0 --cache-size 0     # all targets omitted
memory_benchmark --gpu-bandwidth --sweep buffer-size=64,128 -o g.json # GPU does not support sweeps
memory_benchmark --cpu-bandwidth --buffer-size 512 --sweep buffer-size=256,512 -o s.json # direct + sweep conflict
```

---

## Common Workflows

### Quick baseline

```bash
memory_benchmark --cpu-bandwidth
memory_benchmark --cpu-latency
```

Good for a fast health check (both default to `--count 3`).

### Statistical baseline (recommended)

```bash
caffeinate -i -d memory_benchmark --cpu-bandwidth --count 10 --buffer-size 1024 --output bw_baseline.json
caffeinate -i -d memory_benchmark --cpu-latency --count 10 --buffer-size 1024 --output lat_baseline.json
```

Use this for comparisons across machines or software versions.

### GPU bandwidth characterization

Start with the user-facing automatic policy:

```bash
caffeinate -i -d memory_benchmark --gpu-bandwidth --buffer-size 512 --count 9 --seed 123456789 --output gpu_auto.json
```

For a strict same-work cohort, resolve and deliberately lock one valid pass count, then keep buffer size, iterations,
count, seed, hardware/GPU, macOS build, kernel source SHA-256, MSL/options, resource options, and frozen plan identity the
same. For example:

```bash
caffeinate -i -d memory_benchmark --gpu-bandwidth --buffer-size 512 --iterations 24 --count 9 --seed 123456789 --output gpu_fixed.json
```

The example is a protocol shape, not a published 24-pass performance baseline for every GPU. Require nominal thermal
state, Low Power Mode off, complete/valid schema state, and CV at or below 5% before calling one process stable. A new
macOS build or GPU is a new cohort. The repository does not infer verified DRAM traffic or a minimum GB/s from these
commands; a separate Instruments counter capture can provide audit evidence but is not the production value source.

### Synthetic LLM memory characterization

Supply active weights and attention geometry explicitly; the command has no built-in model preset. Start with automatic
scenario-specific calibration and the default balanced count:

```bash
caffeinate -i -d memory_benchmark --llm-memory --weight-size-mb 4096 --layers 32 \
  --query-heads 32 --kv-heads 8 --head-dim 128 --kv-element-bytes 2 \
  --context-tokens 8192 --batch-size 1 --count 3 --seed 123456789 --output llm_auto.json
```

For a strict same-work cohort, select an explicit decode work-unit count that fits all three scenario limits and keep
every model, worker, seed, software, hardware, and environment field matched:

```bash
caffeinate -i -d memory_benchmark --llm-memory --weight-size-mb 4096 --layers 32 \
  --query-heads 32 --kv-heads 8 --head-dim 128 --kv-element-bytes 2 \
  --context-tokens 8192 --batch-size 1 --threads 4 --iterations 1 --count 6 \
  --seed 123456789 --output llm_fixed.json
```

For a Metal cohort, select the backend explicitly, omit `--threads`, and keep the Metal device/capability, MSL revision
and source hash, pipeline/grid, resource segmentation, work count, and seed evidence matched:

```bash
caffeinate -i -d memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 4096 --layers 32 --query-heads 32 --kv-heads 8 \
  --head-dim 128 --kv-element-bytes 2 --context-tokens 8192 --batch-size 1 \
  --iterations 1 --count 6 --seed 123456789 --output llm_metal_fixed.json
```

Metal and CPU results are separate methodology cohorts. Do not combine their samples or compare their checksum values.
Metal private storage is unified-memory API policy, not evidence of separate VRAM or DRAM residency.

To characterize paged indirection, make the layout and block size explicit and retain the same seed:

```bash
caffeinate -i -d memory_benchmark --llm-memory --weight-size-mb 4096 --layers 32 \
  --query-heads 32 --kv-heads 8 --head-dim 128 --kv-element-bytes 2 \
  --context-tokens 8192 --batch-size 1 --kv-layout paged --kv-block-tokens 16 \
  --threads 4 --iterations 1 --count 6 --seed 123456789 --output llm_paged_fixed.json
```

The 4 GiB/32-layer/8-KV-head example derives 128 KiB of combined K+V per visible token. At context 8192, KV read is
1 GiB per decode work unit; the weight/KV-read payload crossover is 32768 visible tokens. Those are formula checks, not
expected performance values. Inspect the three scenario headlines separately, scenario order balance, exact work-plan
identity, checksums, CV, environment warnings, and the schema acceptance predicate before comparison. A paged cohort
must additionally match `G`, physical block geometry, permutation identity/hash, and paged component identities. Do not
combine contiguous and paged samples into one distribution.

For prefill, select P/Q explicitly and keep them fixed within a cohort:

```bash
caffeinate -i -d memory_benchmark --llm-memory --weight-size-mb 4096 --layers 32 \
  --query-heads 32 --kv-heads 8 --head-dim 128 --kv-element-bytes 2 \
  --phase prefill --prompt-tokens 8192 --attention-query-tile-tokens 128 \
  --batch-size 1 --threads 4 --iterations 1 --count 6 --seed 123456789 \
  --output llm_prefill_fixed.json
```

Do not compare different Q values as the same workload: Q changes exact prefix-read multiplicity. A prefill latency is
milliseconds per synthetic full-prompt operation, not TTFT.

### Pattern analysis

```bash
memory_benchmark --patterns --count 10 --buffer-size 512 --seed 123456789 --output patterns.json
```

Shows how effective payload bandwidth changes under different access patterns. Reuse the same explicit seed and command
line for comparisons; inspect the median, CV, requested/effective worker counts, and measurement status in the output.

### Manual pattern stability matrix

Run this matrix separately from routine unit/integration tests on an idle Apple Silicon system. Earlier matrix records
used a four-worker profile that was then called the "P-core default" because its worker count matched the four detected
P-cores on that machine. Treat it as an **explicit 4-worker profile with unpinned placement**, not as the current default
or proof that workers ran on P-cores. The commands below are recipes and do not claim new results for cells without a
separately recorded run.

| Buffer | Thread profiles | Count | Purpose |
|---|---|---:|---|
| 8 MiB | 1, explicit 4-worker profile, detected-core default | 10 | Cache-resident and sparse-stride regression |
| 64 MiB | 1, explicit 4-worker profile, detected-core default | 10 | Transition around cluster-cache-sized workloads |
| 512 MiB | 1, explicit 4-worker profile, detected-core default | 10 | Main-memory-focused pattern stability |
| 1 GiB | explicit 4-worker profile, detected-core default | 5 | Large working set and thermal/order behavior |

Use one explicit seed for the complete matrix. Omit `--threads` for the current detected-core default; use `--threads 1`
for the single-worker case and `--threads 4` for the recorded explicit 4-worker profile. The count happened to match the
detected P-core count on that machine; QoS remains best-effort and worker placement is not pinned. For example:

```bash
# Repeat for buffer sizes/thread configurations in the table.
caffeinate -i -d ./memory_benchmark --patterns --buffer-size 64 --threads 1 \
  --count 10 --seed 123456789 --output pattern-stability-64m-t1.json

# Current detected-core default: intentionally omit --threads.
caffeinate -i -d ./memory_benchmark --patterns --buffer-size 64 \
  --count 10 --seed 123456789 --output pattern-stability-64m-detected-default.json

# Explicit 4-worker profile; count matched detected P-cores, placement remained unpinned.
caffeinate -i -d ./memory_benchmark --patterns --buffer-size 64 --threads 4 \
  --count 10 --seed 123456789 --output pattern-stability-64m-workers-t4.json
```

Record the environment before comparing files: hardware/CPU, macOS and benchmark version, power source/mode, thermal
state, active displays and notable background load, command, seed, and start time. Then record one row per
pattern/operation using this template:

| Pattern | Operation | Status | Median GB/s | CV % | Requested/effective workers | Median duration s | Phase-zero / min-max accesses | Phase period | Passes | Exact `total_accesses` / `exact_payload_bytes` | `logical_working_set_bytes` | Notes |
|---|---|---|---:|---:|---|---:|---|---:|---:|---|---:|---|
| _example: strided_2mb_ | _read_ | _measured/skipped/..._ | _from `aggregates.patterns`_ | _from `statistics`_ | _requested/effective_ | _from `measurements[]`_ | _from `operation_plans[]`_ | _from `resolved_plan`_ | _from `operation_plans[]`_ | _from `operation_plans[]`_ | _from `operation_plans[]`_ | _noise/status reason_ |

Check that measured samples have positive duration and internally consistent exact payload accounting, sparse cases
report their effective worker reduction, and unavailable cases use explicit status rather than zero. As a stability
review target, investigate CV above 5% for sequential/64-byte stride or above 10% for sparse/random operations. Record
the observed result and conditions even when a target is missed; do not rewrite a noisy run as a pass.

### Latency analysis with TLB-locality control

```bash
# default locality mode (1 MB window)
memory_benchmark --cpu-latency --buffer-size 1024 --latency-samples 5000 --count 10 --output lat_default_1mb.json

# global random chain
memory_benchmark --cpu-latency --buffer-size 1024 --latency-samples 5000 --latency-tlb-locality-kb 0 --count 10 --output lat_global.json

# same in-box random pattern (good for prefetch-vs-TLB comparisons)
memory_benchmark --cpu-latency --buffer-size 1024 --latency-samples 5000 --latency-tlb-locality-kb 16 --latency-chain-mode same-random-in-box --count 10 --output lat_same_box.json
```

### Paired locality comparison (`--compare-locality`)

```bash
memory_benchmark --cpu-latency --compare-locality --count 3 --output lat_compare.json
```

This prints the target `P50` latency headlines plus the paired `Locality Comparison: 16KB P50=..., Global P50=..., Delta=...`
summary over `3` alternating-seed paired rounds per loop.

### Canonical standalone TLB analysis

```bash
memory_benchmark --analyze-tlb --output tlb_analysis.json
```

Quick first checks in the output file:

- `l1_tlb_detection.boundary_locality_kb`
- `l2_tlb_detection.boundary_locality_kb`
- `status`, `results_complete`, `run_accepted`, and `conclusions_valid`
- `large_locality_paired_comparison.translation_delta_p50_ns`
- `large_locality_paired_comparison.active_cache_line_footprint_bytes`

### Custom cache target

```bash
memory_benchmark --cpu-bandwidth --cache-size 4096 --threads 1 --count 5 --output bw_cache_4mb.json
memory_benchmark --cpu-latency --cache-size 4096 --count 5 --output lat_cache_4mb.json
```

### Cache-size sweep + trend plotting

```bash
./script-examples/latency_test_script.sh
python3 script-examples/plot_cache_percentiles.py script-examples/final_output.txt --metric median
```

### Built-in sweep JSON

```bash
memory_benchmark --cpu-latency --count 5 --sweep buffer-size=256,512,1024 --sweep latency-stride-bytes=64,256 --output latency_sweep.json
```

The command above creates six runs (`base_mode: "cpu_latency"`) and stores each run's CPU latency schema-1 JSON under
`runs[].result`. CPU bandwidth sweeps use `base_mode: "cpu_bandwidth"` and support `buffer-size`, `cache-size`, and
`threads`. TLB-analysis sweeps use the same envelope with `base_mode: "analyze_tlb"` and support `latency-stride-bytes`,
`latency-chain-mode`, and `tlb-density`. Core-to-core sweeps use the same envelope with
`base_mode: "analyze_core2core"` and support only `count` and `latency-samples`. LLM-memory sweeps use the same
schema-1 envelope with `base_mode: "llm_memory"`, embed each run's schema-2 result under `runs[].result`, and
support `context-tokens`, `kv-block-tokens`, `prompt-tokens`, and `attention-query-tile-tokens`.

---

## Understanding Console Output

Every successfully started direct mode and parameter sweep begins with one shared version, copyright, and GPL
banner before mode-specific configuration or status output. Nested runs within a sweep do not repeat it. Help output
retains the separate usage preamble; parse and preflight failures emit concise single-line `Error: ...` diagnostics on
stderr without dumping full usage text or the runtime banner.

The numbered result sections below describe result-producing modes, including the standalone CPU bandwidth, CPU latency,
patterns, GPU, and LLM profiles.

### 1) Configuration section

Shows active settings and detected hardware.

Important fields:

- Buffer size and active targets (`Target [Main Memory]`, `Target [L1 Cache]`, `Target [L2 Cache]`, or `Target [Custom Cache]`)
- Work policy (`automatic_calibration` or `explicit_fixed_work`), loop count, and sample/worker counts
- Base seed (`user` or `generated`) and non-cacheable hint status
- In `--cpu-latency`: page size, effective/requested chain mode, stride, TLB locality KB, and `compare_locality` (`enabled` or `disabled`)
- Detected or custom cache sizes

### 2) CPU bandwidth (`-B` / `--cpu-bandwidth`)

Prints `CPU Bandwidth Mode (schema v1)` followed by `--- CPU Bandwidth Results (<status>, <measured>/<planned> measured) ---`
and per-target (`Main Memory`, `L1 Cache`, `L2 Cache`, `Custom Cache`) lines for `Read`, `Write`, and `Copy`:

```text
  Main Memory:
    Read : P50=... GB/s (min=..., max=..., CV=..., MAD=..., n=...)
    Write: P50=... GB/s (min=..., max=..., CV=..., MAD=..., n=...)
    Copy : P50=... GB/s (min=..., max=..., CV=..., MAD=..., n=...)
```

Quality warning tokens (such as `environment-not-nominal`, `main-thread-qos-not-applied`, `worker-qos-not-applied`,
`madvise-random-not-applied`, `<target>-<op>-duration-<quality>`, `<target>-<op>-high-cv` when CV > 5.0%) are emitted
on stderr.

### 3) CPU latency (`-L` / `--cpu-latency`)

Prints `CPU Latency Mode (schema v1)` followed by `--- CPU Latency Results (<status>, <measured>/<planned> measured) ---`
and one line per active target (`L1 Cache`, `L2 Cache`, `Custom Cache`, `Main Memory`) plus optional `PooledSamples`
(when `--latency-samples > 0`) and optional `Locality Comparison` (when `--compare-locality` is passed):

```text
  L1 Cache    : P50=... ns (min=..., max=..., CV=..., MAD=..., n=...) | PooledSamples P50=... ns (P90=..., P99=..., n=...)
  L2 Cache    : P50=... ns (min=..., max=..., CV=..., MAD=..., n=...) | PooledSamples P50=... ns (P90=..., P99=..., n=...)
  Main Memory : P50=... ns (min=..., max=..., CV=..., MAD=..., n=...) | PooledSamples P50=... ns (P90=..., P99=..., n=...)
  Locality Comparison: 16KB P50=... ns, Global P50=... ns, Delta=... ns
```

The target `P50` headline comes from the continuous pointer-chase pass returning to node `0`. `PooledSamples` summarizes
the separate continuous sample-window pass and does not weight the headline. `Locality Comparison` summarizes `3 * loop_count`
paired rounds (`Delta = median(global) - median(16k)`), which is not an isolated page-table-walk penalty; use
`--analyze-tlb` for controlled translation analysis.

### 4) Cache targets

L1/L2 or custom cache sections are included automatically unless `--cache-size 0` omits them.

### 5) Pattern benchmark output (`-P` / `--patterns`)

Prints `Patterns Mode (schema v1)`, hardware/buffer/work-policy/seed/non-cacheable metadata, per-pattern active or
`skipped (<reason>)` geometry lines, and `--- Patterns Benchmark Results (<status>, <measured>/<planned> measured) ---`
with per-pattern `Read`, `Write`, and `Copy` lines:

```text
  Sequential Forward:
    Read : P50=... GB/s (min=..., max=..., CV=..., MAD=..., n=...)
    Write: P50=... GB/s (min=..., max=..., CV=..., MAD=..., n=...)
    Copy : P50=... GB/s (min=..., max=..., CV=..., MAD=..., n=...)
  Strided 2MiB:
    Read : P50=... GB/s (...% vs forward) (min=..., max=..., CV=..., MAD=..., n=...)   # or: skipped (buffer-too-small-for-stride-transition)
```

Deduplicated quality warning tokens (`environment-not-nominal`, `main-thread-qos-not-applied`, `worker-qos-not-applied`,
`madvise-random-not-applied`, `<pattern>-<op>-duration-<quality>`, `<pattern>-<op>-high-cv`) are emitted on `stderr`.
Unavailable operations print `unavailable (<reason>)`, never `0 GB/s`.

Do not treat a low strided or random result as proof of prefetch behavior, cache thrashing, or a TLB boundary. Pattern
mode does not isolate those mechanisms, and the console intentionally does not emit those diagnoses. Use
`--analyze-tlb` for controlled paired TLB analysis, and use matched buffer/stride/thread experiments for broader cache or
prefetch hypotheses.

### 6) Statistics and CV thresholds (`--count > 1`)

JSON `aggregates` include:

- `average`
- `median` (P50)
- `p90`, `p95`, `p99`
- `stddev` (sample standard deviation, `n - 1`)
- `coefficient_of_variation_pct` (CV)
- `median_absolute_deviation` (MAD)
- `min` / `max`

For noisy systems, prioritize median and P95/P99 rather than single fastest/slowest values.

`--cpu-bandwidth` emits a `high-cv` warning when CV exceeds `5.0%`, while `--cpu-latency` emits a `high-cv` warning
when CV exceeds `7.5%`. These thresholds are diagnostic only: the benchmark does not filter outliers or invalidate
`run_accepted`.

Pattern statistics emit noise warnings above a pattern-specific CV threshold: 5% for sequential and 64-byte stride,
and 10% for 4096-byte, 16 KiB, 2 MiB, and random patterns. Treat a warning as a request to repeat under steadier
conditions or increase `--count`; it does not invalidate the sample automatically.

### 7) Standalone TLB analysis

`--analyze-tlb` keeps the default console report compact while retaining complete diagnostics in JSON:

- `Run` identifies CPU, page size, stride, profile, requested/effective chain mode, and seed on one line.
- `Resources` reports buffer-lock and QoS outcomes plus estimated peak versus the memory budget.
- `Sweep` reports the IEC-formatted locality range and whether the 512 MiB comparison is available.
- Each locality occupies one line: paired translation delta first, followed by spread/packed P50 controls and active cache-line footprint.
- A shared legend defines `*` as a below-64-node short-cycle diagnostic; per-point page counts and full chain diagnostics remain in JSON.
- Work estimates show points, adaptive round range, and rough duration. Pointer-access envelopes remain in JSON.
- The final report contains one compact run identifier, the refinement count when refinement points were inserted,
  completion status, L1/L2 conclusions, and a large-locality paired comparison only after its pass completed
  successfully with valid data.
- `quick` conclusions carry a visible screening-estimate note and should be confirmed with `medium` or `high` before being treated as hardware boundaries.

Displayed TLB sizes use `KiB`/`MiB`, and sub-resolution negative deltas are rendered as `0.00 ns` rather than `-0.00 ns`.
The large-locality result remains cache-hot paired translation stress, not DRAM latency or an isolated page-table-walk cost.

### 8) Standalone GPU bandwidth

`--gpu-bandwidth` prints a separate Metal section rather than the CPU main-memory table:

- Device name, private/tracked resource policy, loop count, and whether the headline is a single value or median
- Read and write effective compute payload GB/s
- Copy aggregate read-plus-write payload GB/s
- Read/write/copy CV when at least three measured values exist
- An interpretation note that DRAM residency is unverified and results can be cache/dispatch dominated

CV above 5%, non-nominal thermal/Low Power Mode state, incomplete three-position order balance, and an automatic/fixed
duration outside 100–250 ms are warnings. They do not cause performance-based retry or sample filtering. A missing or
invalid measurement is not printed as zero and remains status-bearing/null in JSON.

### 9) Synthetic LLM memory profile

`--llm-memory` prints a separate report for CPU decode/prefill or an active Metal profile containing:

- backend, phase/work unit, KV layout, cacheable semantics, and exact active-weight/KV-read/KV-write bytes;
- for Metal, device/capability evidence, W/K/V segment counts, exact segment capacity, Tier 2 argument-buffer length,
  actual committed/known-peak/admitted memory, pipeline/grid geometry, authoritative GPU elapsed time, checksum,
  phase-neutral `kv_write` validation, and applicable canary status;
- decode visible context and its two-decimal traffic crossover, or prefill P/Q/C, prefix visits, causal pairs, and
  logical attention/FMA audit counts; decode-only crossover fields are not repurposed for prefill;
- for paged layout, `G`, blocks per sequence, terminal valid bytes, physical K/V lengths, padding, table size,
  permutation identity, and timed lookup/metadata counts; the report states that metadata is excluded from the GB/s
  numerator;
- up to one measured headline per weights-only, KV-only, and mixed scenario, with phase-specific work-unit latency and
  effective model-payload GB/s; JSON uses the backend-neutral fields `synthetic_work_unit_latency_seconds`,
  `synthetic_memory_work_units_per_second`, and `effective_model_payload_gb_s`, without calling any value tokens/s;
- warnings for incomplete position balance, non-nominal environment, QoS failure, cache-dominant working sets, high
  effective-model-payload CV, or duration outside the intended window. Console statistics include n, median, min/max,
  CV and MAD; JSON additionally retains descriptive P90/P95/P99, without treating them as confidence levels;
- an interpretation reminder that the payload is logical and memory-only, not physical DRAM traffic or model inference.

Paged suffix padding is capacity and validation evidence, not payload. A padding-canary or write/checksum mismatch makes
the affected measurement invalid and does not trigger a retry.

Missing, interrupted, invalid, or failed scenarios do not receive fabricated numeric console headlines; their exact
status, reason, and null observations remain in JSON, and command failure retains its diagnostic. The corresponding JSON
traffic classification uses version `llm-exact-weight-vs-kv-read-payload-v1`; `near_crossover` means exact equality
between weight and KV-read payload. It is not a tolerance band or a measured bottleneck diagnosis.

**Note:** CPU latency schema-1 `resolved_plan.chain_identities.<target>` records `node_count`, `stride_bytes`,
`chain_mode`, `tlb_locality_kb`, `chain_seed_uint64_decimal`, and `chain_permutation_sha256`. Standalone TLB schema 5
records buffer-relative chain diagnostics such as requested/effective/actual virtual-page counts, `pointer_nodes`,
`unique_cache_lines`, `spread_chain`, `packed_chain`, `chain_permutation_sha256`, and `chain_protected_read_only`. These
fields do not describe physical-page identities or prove physical placement. They are retained in JSON, not the compact
console report.

---

## Working with JSON Output

Every result-producing direct mode and supported sweep can emit structured JSON to either a file or `stdout`:

- **File target (`-o results.json`):** writes atomic intermediate checkpoints plus one terminal snapshot (bounded completed-loop checkpoints for `-B`, `-L`, `-P`, `-C`, `-G`, and `-M`; pass-boundary checkpoints for `-T`; per-run checkpoints for sweeps). Relative paths resolve under the current working directory and parent directories are created automatically. Use `./-` to write a literal file named `-`.
- **Stdout target (`-o -`):** reserves `stdout` for one final two-space-indented UTF-8 JSON document and routes the human-readable transcript to `stderr` without intermediate snapshots. Parse, preflight, and pre-initialization failures leave `stdout` empty. Use a real file when crash-resilient checkpoints are needed.
- **Disabled:** omitting `-o` (or passing an empty value to a direct command) disables JSON output. Sweeps require a non-empty `-o` target.

See [Invocation and stream contract](API.md#invocation-and-stream-contract) and [Checkpoints and final snapshots](API.md#checkpoints-and-final-snapshots) for exact transport, path-policy, and checkpoint semantics.

### Schema overview by mode

| Mode | JSON `mode` | Schema | Sweep support | Canonical schema & field contract |
|---|---|---:|---|---|
| `-B`, `--cpu-bandwidth` | `cpu_bandwidth` | `1` | Yes | [CPU bandwidth schema 1](API.md#cpu-bandwidth-schema-1) |
| `-L`, `--cpu-latency` | `cpu_latency` | `1` | Yes | [CPU latency schema 1](API.md#cpu-latency-schema-1) |
| `-P`, `--patterns` | `patterns` | `1` | Yes | [Patterns schema 1](API.md#patterns-schema-1) |
| `-T`, `--analyze-tlb` | `analyze_tlb` | `5` | Yes | [TLB analysis schema 5](API.md#tlb-analysis-schema-5) |
| `-C`, `--analyze-core2core` | `analyze_core2core` | `3` | Yes | [Core-to-core schema 3](API.md#core-to-core-schema-3) |
| `-G`, `--gpu-bandwidth` | `gpu_bandwidth` | `2` | No | [GPU bandwidth schema 2](API.md#gpu-bandwidth-schema-2) |
| `-M`, `--llm-memory` | `llm_memory` | `2` | Yes | [LLM memory profile schema 2](API.md#llm-memory-profile-schema-2) |
| `-S`, `--sweep` | `sweep_schema_version: 1` | `1` | Envelope | [Sweep envelope contract (schema 1)](API.md#sweep-envelope-contract-schema-1) |

### Acceptance before reading metrics

Never rely on process exit code alone: a graceful `SIGINT`/`SIGTERM` exits `0` after writing partial JSON. Before consuming metrics, verify the mode's acceptance predicate (`status == "complete"`, `results_complete == true`, `run_accepted == true`, plus `conclusions_valid == true` for `-T` and sweeps) and check unavailable metrics (`null`, never `0`). See [Consumer acceptance procedure](API.md#consumer-acceptance-procedure) and [Shell capture and jq inspection examples](API.md#shell-capture-and-jq-inspection-examples) for the complete per-mode predicates and queries.

### Practical `jq` recipes

```bash
# 1. Capture JSON on stdout while saving the human transcript on stderr
memory_benchmark --cpu-bandwidth --buffer-size 512 --count 5 --output - \
  >cpu_bw.json 2>cpu_bw.log

# 2. Gate acceptance and read main-memory read median (GB/s)
jq -e 'select(.schema_version == 1 and .mode == "cpu_bandwidth" and
              .status == "complete" and .results_complete == true and .run_accepted == true) |
       .aggregates.targets.main_memory.read.statistics.median' cpu_bw.json

# 3. Inspect CPU latency pooled P95 and paired locality delta (requires --compare-locality)
jq '{p95_ns: .aggregates.targets.main_memory.pooled_sample_distribution.statistics.p95,
     locality_delta_ns: .aggregates.locality_comparison.locality_latency_delta_ns}' cpu_lat.json

# 4. Inspect accepted GPU schema-2 headlines
jq -e 'select(.mode == "gpu_bandwidth" and .schema_version == 2 and
              .status == "complete" and .results_complete == true and .run_accepted == true) |
       .aggregates | with_entries(.value = {headline_gb_s: .value.headline_gb_s,
                                            sample_count: .value.sample_count})' gpu_bandwidth.json

# 5. Gate a schema-1 sweep envelope before reading runs[].result
jq -e 'select(.configuration.sweep_schema_version == 1 and
              .status == "complete" and .conclusions_valid == true)' sweep.json
```

---

## Visualization Scripts

Plotting requires Python 3 and `matplotlib`; the M4/M5 comparison script additionally requires `numpy`:

```bash
python3 -m pip install matplotlib numpy
```

The bundled CPU script-examples accept outputs from compatible software releases. Before reading a selected metric path,
each requires a non-empty `software.version` string as provenance, `schema_version == 1`, `mode` (`"cpu_bandwidth"` or
`"cpu_latency"`), the exact methodology identity (`cpu-bandwidth-v1-arm64-calibrated-seeded-balanced` or
`cpu-latency-v1-arm64-calibrated-seeded-balanced`), `status == "complete"`, `results_complete == true`, `run_accepted == true`,
a string `configuration.output_file`, and the expected types for the fields it consumes. Exact software-version equality
is not a compatibility condition. These scripts do not translate legacy standard schema-3/2, unversioned historical JSON,
other modes, or other methodology identities. The separately governed `plot_analyzetlb.py` requires `status == "complete"`,
`results_complete == true`, `run_accepted == true`, and `conclusions_valid == true` on current TLB schema 5 while retaining
independent historical support for TLB schemas 1–4. CPU plotters do not accept GPU payloads (and `plot_analyzetlb.py`
explicitly rejects `mode == "gpu_bandwidth"` across all schema versions).

### Independent CPU, TLB, Core-to-Core, and GPU artifact verifiers (`verify_cpu_*_result.py`, `verify_patterns_result.py`, `verify_tlb_result.py`, `verify_core_to_core_result.py`, `verify_gpu_bandwidth_result.py`)

Verify saved `-B` (`cpu_bandwidth`), `-L` (`cpu_latency`), `-P` (`patterns`), `-T` (`analyze_tlb` schema 5), `-C`
(`analyze_core2core` schema 3), or `-G` (`gpu_bandwidth` schema 2) direct artifacts (or schema-1 sweep envelopes for
CPU/TLB/core-to-core) independently without executing the benchmark:

```bash
python3 script-examples/verify_cpu_bandwidth_result.py cpu_bw.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_cpu_latency_result.py cpu_lat.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_patterns_result.py patterns.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_tlb_result.py tlb_analysis.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_core_to_core_result.py core2core.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_gpu_bandwidth_result.py gpu_bandwidth.json --binary ./memory_benchmark --require-gpu-timing
make test-patterns-verifier
make test-cpu-verifiers
make test-tlb-verifier
make test-core2core-verifier
make test-gpu-verifier
```

`--binary PATH` hashes the binary against `build_manifest.binary_sha256` without running it; `--require-raw-timing`
rejects missing `cpu_raw` (plus `pilot_cpu_raw` for TLB, and `calibration_cpu_raw` / `headline_cpu_raw` for core-to-core)
Mach ticks; `--require-gpu-timing` (on `verify_gpu_bandwidth_result.py`) rejects missing `"gpu-timestamps"` across
completed calibrations and measurements; `verify_cpu_latency_result.py` also accepts `--max-chain-nodes N` (default `8,388,608`);
`verify_patterns_result.py` accepts `--max-random-indices N` (default `1,000,000`); `verify_tlb_result.py` accepts
`--max-work N` (default `20,000,000`, `0` to skip chain-oracle reconstruction); and `verify_core_to_core_result.py` and
`verify_gpu_bandwidth_result.py` accept `--max-work N` (default `1,000,000`). Exit `0` means consistent and accepted (`run_accepted: true`), exit `1`
means inconsistent or consistently unaccepted, and exit `2` means unsupported schema/methodology or bounded
resource/evidence limit. See [API.md](API.md#independent-cpu-artifact-verifiers),
[API.md](API.md#independent-tlb-artifact-verifier), [API.md](API.md#independent-core-to-core-artifact-verifier), and
[API.md](API.md#independent-gpu-artifact-verifier) for
full details.

### `script-examples/latency_test_script.sh`

What it does:

- Invokes `--cpu-latency` across multiple custom cache sizes and `--latency-tlb-locality-kb` values
- Writes per-run JSON files under `script-examples/tmp/`
- Extracts `.aggregates.targets.custom.pooled_sample_distribution.statistics` from complete, accepted `cpu_latency`
  schema-1 files into `script-examples/final_output.txt`
- Uses `jq` for that local sanity check and extraction when available, with Python 3 as the fallback
- Clears `tmp` after extraction
- Returns a non-zero status after cleanup if any benchmark failed, an expected output is missing, or a schema-1 result
  is incomplete, unaccepted, or cannot be parsed

The script prefers the executable built at the repository root, falls back to `memory_benchmark` from `PATH` when that
file is unavailable, and honors an explicit `BENCHMARK_CMD=/path/to/memory_benchmark` override. Every selected producer
must emit complete, accepted `cpu_latency` schema 1; incompatible output is rejected before metric extraction.

`latency_test_script_stride_tlb.sh` applies the same local-binary/override policy, runs `--cpu-latency` across cache size,
configured locality, and stride, uses embedded Python 3 to verify schema-1 contract acceptance and extract
`pooled_sample_distribution.statistics`, `resolved_plan.chain_identities.custom.node_count`, and
`environment.page_size_bytes`, retains its timestamped JSON files, and returns non-zero unless every planned run produces
one complete CSV row.

### CPU comparison and hierarchy plotters

Both plotters require explicit compatible schema-1 JSON inputs (`--metric` defaults to `median`):

```bash
python3 script-examples/plot_M4vsM5_benchmark_comparison.py \
  --m4-bandwidth-file m4-bw.json --m4-latency-file m4-lat.json \
  --m5-bandwidth-file m5-bw.json --m5-latency-file m5-lat.json
python3 script-examples/plot_benchmark-memory-latency-hierarchy.py \
  --file cpu-latency-compare-locality.json
```

`plot_M4vsM5_benchmark_comparison.py` takes four explicit inputs (also aliased as `--m4-bandwidth`, `--m4-latency`,
`--m5-bandwidth`, `--m5-latency`) so bandwidth (`mode: "cpu_bandwidth"`) and latency (`mode: "cpu_latency"` with
`--compare-locality`) are verified independently and matched by `environment.processor_name`.
`plot_benchmark-memory-latency-hierarchy.py` takes a `cpu_latency` schema-1 JSON generated with `--compare-locality`
(reading `aggregates.targets.{l1,l2}` and `aggregates.locality_comparison` for `median` or `locality_comparison.rounds`
for other `ALLOWED_METRICS`), or an explicit `-L --compare-locality` console-text file (for `--metric median` only).

There are no archived JSON defaults. The hierarchy plotter's separate console-text parser recognizes current `-L`
console labels only and provides neither JSON schema compatibility nor support for historical label spellings.

### `script-examples/plot_cache_percentiles.py`

The repository includes a small valid `final_output.txt` example for an immediate smoke test.
`latency_test_script.sh` replaces that file with measured output.

Input format: `final_output.txt` blocks like:

```text
TLB Locality: 16 KB, Cache Size: 32 KB
----------------------------------------
{ ... statistics json ... }
```

Usage:

```bash
python3 script-examples/plot_cache_percentiles.py script-examples/final_output.txt --metric median
```

Supported metrics:

- `median`
- `p90`
- `p95`
- `p99`
- `average`
- `min`
- `max`
- `stddev`

---

## Running Under Active System Load

If you benchmark while other macOS apps are heavily active, treat results as **contention-influenced**, not hardware peak values.

Use this process:

1. Keep your background load profile as consistent as possible across comparison runs.
2. Increase statistical depth (`--count 10` or higher, larger `--latency-samples`).
3. Compare **median/P95/P99**, not single-loop min/max.
4. Keep exact command lines identical across systems/runs.
5. Record context (apps active, external displays, power mode) with the result files.

### Historical Mac mini M4 sample (version 0.53.7)

The repository's historical `results/0.53.7/MacMiniM4_benchmark.json` sample reports approximately:

- Main memory read: ~116 GB/s
- Main memory write: ~66 GB/s
- Main memory copy: ~106 GB/s

Under heavy concurrent load, expect lower throughput and higher variance than this historical sample. It is an empirical
0.53.7 result, not a guaranteed current-methodology baseline. Historical pattern files from earlier methodology
versions are not a stability baseline for current patterns schema 1 and should not be compared numerically with
`patterns-v1-arm64-phase-calibrated-seeded-balanced` results without accounting for the methodology change.

---

## Best Practices and Pitfalls

### Best practices

- Use `caffeinate -i -d` for long runs.
- Use larger buffers (`512 MB` to `1024 MB+`) for main-memory-focused work. They reduce cache dominance but do not
  prove physical DRAM service.
- Use `--count > 1` and inspect percentiles.
- For cache-focused runs, prefer `--threads 1` unless testing aggregate behavior.
- For pattern comparisons, keep seed, buffer, requested threads, count, and iteration/calibration policy identical.
- Keep the detected-core default when preserving historical default-profile comparability. To match a prior worker count,
  request that count explicitly and label it as an unpinned worker-count profile, not a core-placement profile.
- Inspect status, effective threads, exact payload/work metadata, median, and CV together.
- For GPU comparisons, require identical mode/schema/methodology, hardware/GPU, macOS build, MSL/options, kernel source
  SHA-256, resource modes, and fixed work-plan identity. Treat automatic-policy and fixed-work cohorts separately.
- Keep GPU reference runs at nominal thermal state with Low Power Mode off and minimal competing GPU work. A separate
  counter capture is useful audit evidence, but its instrumented timing is not the production headline.
- For LLM comparisons, require identical schema plus exact backend/phase/layout/methodology and component identities,
  model and phase geometry, batch, requested/effective CPU workers, fixed or automatic policy, frozen work-plan
  identity, seed, hardware, software, and environment. Paged comparisons also require identical block size, physical
  geometry, table/permutation identity, and padding. Prefer a count divisible by three and require every planned
  measurement to be measured plus `run_accepted: true`. Apply balance/CV/environment requirements as a separate
  comparison-quality policy; correct one-loop runs can pass producer acceptance.
- Size contiguous LLM experiments from `W + K_mapping + V_mapping`; size paged experiments from `W + K_physical +
  V_physical + block_table`, then include the recorded transient, auxiliary, and page-rounded peak before launch. A
  non-empty JSON target also reserves the recorded DOM/serialization peak in orchestration auxiliary bytes. Start with
  a bounded small command to verify the pipeline, then use the intended full model geometry; do not substitute a
  recycled small buffer for a large-model claim.

### Common pitfalls

- **Small buffers for main-memory claims**: often cache-dominated; buffer size alone does not establish physical DRAM
  service.
- **Assuming `--non-cacheable` is true uncached memory**: it is only a hint.
- **Comparing runs with different parameters**: invalidates conclusions.
- **Interpreting global-random and locality-window latency as identical tests**: chain construction differs intentionally.
- **Treating effective payload GB/s as physical bus traffic**: copy counts logical read+write payload, and hardware may
  transfer or cache data differently.
- **Calling `strided_2mb` a superpage test**: the stride is 2 MiB, but physical large-page backing is not verified.
- **Inferring prefetch, cache-thrash, or TLB diagnoses from pattern ratios alone**: use controlled follow-up experiments;
  use `--analyze-tlb` for the supported TLB analysis.
- **Calling GPU private storage VRAM or GPU GB/s verified DRAM bandwidth**: Apple Silicon private resources live in
  unified system memory, and schema 2 deliberately says `dram_residency: "unverified"`.
- **Treating GPU copy as one-way or CPU↔GPU bandwidth**: its exact numerator counts both the buffer read and write.
- **Comparing CPU and GPU GB/s directly**: the shared unit and 2× copy convention do not align timing, kernels, cache,
  resource mode, dispatch, or validation semantics.
- **Calling an LLM synthetic work unit a token or model throughput**: the work unit is a decode step or full-prompt
  prefill operation, while the
  profile omits Transformer compute, model/framework execution, ANE work, GPU work outside the defined Metal
  kernels, and compute-memory overlap.
- **Treating LLM crossover/classification as a hardware bottleneck**: it compares exact weight and KV-read logical
  payload only; equality is the complete `near_crossover` rule.
- **Adding paged table bytes to effective-model-payload GB/s**: table loads are timed and reported as metadata, but the
  numerator remains exact logical W/K/V payload.
- **Treating paged layout as a serving allocator**: the table is generated once and frozen; there is no runtime page
  allocation, prefix sharing, eviction, copy-on-write, or sliding window.
- **Splitting mixed time into independent weight and KV bandwidths**: mixed is one layer-interleaved timed workload;
  use weights-only and KV-only as the component baselines.
- **Assuming full-size LLM mappings prove DRAM traffic**: ordinary cacheable mappings and large working sets remain
  cache-inclusive, and the schema exposes no physical memory-traffic counter.

---

## Troubleshooting

### "Incompatible flags" errors

Check mode combinations in [Mode Compatibility](#mode-compatibility).

### `--latency-tlb-locality-kb` rejected

For `auto`/box modes, use `0` (which resolves `auto` to global random) or a non-zero exact multiple of system page size;
explicit box modes require the non-zero form. Explicit `global-random` ignores the locality value.

### `--latency-chain-mode` rejected

Use one of: `auto`, `global-random`, `random-box`, `same-random-in-box`, `diff-random-in-box`.
If using a box mode (`random-box`, `same-random-in-box`, `diff-random-in-box`), also set `--latency-tlb-locality-kb` to a non-zero page-multiple value.

### Buffer size warnings/capping

`--cpu-bandwidth`, `--cpu-latency`, `--patterns`, and `--gpu-bandwidth` enforce strict `memory_budget` preflight checks
and reject oversized requests (`memory-budget-exceeded`) without silently truncating the working set. `--analyze-tlb`
automatically selects the largest `1024/512/256 MiB` candidate whose predicted peak fits the conservative TLB memory
budget (`min(30% available, available - 1024 MiB)` or `384 MiB` fallback) via `tlb_runtime_policy` rather than accepting
`--buffer-size`.

### `--count` rejected or `measurement-limit-exceeded`

`--cpu-bandwidth`, `--cpu-latency`, and `--patterns` accept `--count 1..100000`, and `--gpu-bandwidth` accepts
`1..33333`. A larger value fails during parsing (`Invalid value for <option>: <value> (must be between 1 and <max>)`)
with empty stdout and no JSON. An in-range count can still exceed the 100,000-measurement limit of one run once it is
multiplied by the measurements per loop (`active targets * 3` in `--cpu-bandwidth`, `active targets` in `--cpu-latency`,
`active patterns * 3` in `--patterns`). That work plan is rejected with `reason_code: "measurement-limit-exceeded"`, a
non-zero exit status, and a `failed` document when JSON output is enabled. Lower `--count`, or reduce the active targets
with `--buffer-size 0` or `--cache-size 0` where supported.

### GPU mode reports unsupported

GPU schema 2 requires `MTLCreateSystemDefaultDevice`, `hasUnifiedMemory`, and Apple7-family capability. With a real
`--output` file, a valid command writes an `unsupported` audit checkpoint even when no measurement starts; with exact
`--output -`, it emits that initialized payload once at the command boundary. Both return a non-zero process status. This
is different from a CLI validation or backend-factory error before result initialization, which does not create result
JSON and leaves stdout empty. Passing the capability check means the kernel contract is admitted; it does not make an
unvalidated device a performance baseline.

The `unsupported` document carries no measurement schedule: `measurements` and `loop_records` are empty arrays and
`counters.planned_measurements` is `0`, while `counters.planned_loops` keeps the requested `--count`. The same shape
applies to any `failed` result that ended without allocated suite resources (`max-buffer-length-exceeded`,
`memory-budget-exceeded`, or a failed allocation), so read the top-level `status` and `reason_code` together with
`backend` and `memory_budget` instead of looking for per-measurement rows.

### GPU result is incomplete or interrupted

Check top-level `status`, `reason_code`, completeness booleans, counters, and each measurement's status. Graceful
interruption deliberately returns process success while schema conclusions remain false. A measurement already started
may remain valid and numeric because completion wins; not-started slots are interrupted/null. Never accept a result only
because the process exit code was zero.

### LLM mode fails before producing JSON

Parser/configuration errors, one-work-unit payload-limit failures, output-session initialization or backend-factory
errors, work-plan/JSON-output-peak/memory-budget rejection, CPU paged block-table mapping/materialization/protection
failures, and CPU timer creation (`timer-unavailable`) occur before runner-result initialization. A stdout target is
intentionally empty (and no direct JSON file is created) on these paths; use the process status and stderr reason. Once
the work plan is finalized, backend capability checks (`unsupported`), backend initialization (other than
`timer-unavailable`), plan resolution, resource preparation (weight/K/V mapping, initialization, descriptor preparation,
and Metal compilation/pipeline/allocation/upload/validation), and post-plan setup exceptions emit terminal schema-2 JSON
on non-empty file or stdout targets while returning a non-zero exit status. Check
that all common model options and the selected phase's geometry options are present (directly or via `--sweep`, never
both), all serialized integer configuration inputs (and active `--sweep-max-runs`) fit within `2^53 - 1` (with
`--count <= floor((2^53 - 1) / 3)`), query heads are divisible by KV
heads, and each scenario fits the backend work-unit cap and 64 GiB task-accounted-byte limit. For paged layout, also
require one positive power-of-two `--kv-block-tokens` value (or `--sweep kv-block-tokens=...`) at or below `UINT32_MAX`;
for contiguous layout, remove that option. Confirm that the
page-rounded weight, physical K/V, optional table, transient, and auxiliary peak fits the reported available-memory
policy.

CPU LLM results retain the original Mach tick boundaries and timebase for duration reconstruction.
The build embeds compiler, flags, SDK/deployment target and Git provenance; the command hashes the
executable once before tasks. These fields bind available artifacts and do not constitute signed
execution attestation. See the [LLM process contract](API.md) for availability and numeric rules.
Python 3 is required to generate build provenance.

A saved schema-2 artifact or schema-1 LLM sweep envelope can be checked without running the benchmark:

```bash
python3 script-examples/verify_llm_result.py llm-result.json --binary ./memory_benchmark --require-raw-timing
```

The optional binary is hashed, never executed. The verdict distinguishes artifact consistency, run acceptance,
independent checksum reconstruction, raw timing availability and binary binding (and, for schema-1 LLM sweeps, emits
`artifact_kind: "llm_sweep"` with per-run `run_verdicts` under the shared artifact budget). A consistent failed or
unaccepted run/sweep exits 1;
an unsupported schema or exceeded verifier work budget exits 2. Only a consistent accepted artifact exits 0.
See the [bounded verifier contract](API.md#independent-llm-artifact-verifier) for limits and float tolerances.

### LLM result is incomplete, invalid, or not comparable

Check top-level backend/phase/layout/methodology, status/reason, `results_complete`, `run_accepted`, scenario-order
balance, counters, every
measurement's status/reason, checksum evidence, duration quality, QoS, and environment warnings. A started task may
finish after an interrupt, but remaining slots are interrupted/null. Count one can be correct and accepted while
remaining unsuitable for a comparison policy requiring position balance. High CV, cache-dominant working sets, or non-nominal thermal/
power state do not turn a measurement into zero; they remain explicit quality warnings.

For paged results, also inspect the permutation identity/hash, physical K/V lengths, layout padding, table protection,
lookup/metadata counts, phase-specific K/V-write post-validation, and padding-canary result. For KV-bearing tasks,
decode validates the current-token write; prefill checks representative canonical-word/boundary samples against the
final operation ordinal, rather than all prompt contents. CPU paged decode weights-only checks append slots and padding,
CPU paged prefill weights-only checks padding only, and Metal weights-only performs neither KV-write nor padding checks. A different block
size or permutation is a different comparison cohort even when logical model geometry is unchanged.

If an otherwise identical command fails memory admission only after a non-empty `--output` target is added, include the
conservative JSON DOM/serialization peak in the diagnosis. It scales with planned measurement records, retained
calibration attempts, effective worker checksum trees and once-per-canonical-plan identities/expectations. For prefill it also
scales with the scenario-specific ownership-scope identity set, including layer/batch scopes; reduce the
model/count/worker demand or free memory rather than treating the reserve as measured payload.

### Script cannot find benchmark binary

The script first uses the repository-root `memory_benchmark` when it is executable, then tries `memory_benchmark` from
`PATH`. If neither is suitable, set `BENCHMARK_CMD` to an executable path. The selected binary must produce complete,
accepted `cpu_latency` schema 1.

### Plot script says no blocks found

Make sure you are passing `script-examples/final_output.txt` generated by the latency sweep script.

---

## Additional Resources

- [README.md](../README.md) - project overview, install, examples
- [API.md](API.md) - machine-readable process contract, stdout/stderr transport, schemas, and verifier contract
- [CAPABILITIES.md](CAPABILITIES.md) - measurement capability overview and interpretation notes
- [PARAMETER_MATRIX.md](PARAMETER_MATRIX.md) - complete flag list, mode compatibility tables, numeric limits, and sweep rules
- [CPU_BANDWIDTH_WHITEPAPER.md](CPU_BANDWIDTH_WHITEPAPER.md) - audited CPU bandwidth methodology deep dive
- [LATENCY_WHITEPAPER.md](LATENCY_WHITEPAPER.md) - audited pointer-chase latency methodology deep dive
- [PATTERNS_WHITEPAPER.md](PATTERNS_WHITEPAPER.md) - audited 7-pattern ARM64 methodology deep dive
- [TLB_ANALYSIS_WHITEPAPER.md](TLB_ANALYSIS_WHITEPAPER.md) - TLB analysis methodology and JSON schema
- [CORE_TO_CORE_WHITEPAPER.md](CORE_TO_CORE_WHITEPAPER.md) - Core-to-Core Cache-Line Handoff Latency Benchmark: methodology, assembly protocol, scheduler-hint scenarios, and JSON contract
- [GPU_BANDWIDTH_WHITEPAPER.md](GPU_BANDWIDTH_WHITEPAPER.md) - Metal GPU memory-bandwidth methodology, validation,
  schema 2, capability boundaries, and maintenance policy
- [LLM_MEMORY_PROFILE_WHITEPAPER.md](LLM_MEMORY_PROFILE_WHITEPAPER.md) - synthetic CPU and Metal
  decode/prefill methodology for both layouts, execution, schema 2, validation, and interpretation limits
- [TECHNICAL_SPECIFICATION.md](TECHNICAL_SPECIFICATION.md) - architecture and implementation details
- [CHANGELOG.md](../CHANGELOG.md) - release history

Repository sample result files:

Recorded 0.63.0 LLM schema-1 examples:

- [Apple M5 CPU-decode working-set comparison note](../results/0.63.0/AppleM5_LLM_working_set_scaling.md)
- [Apple M5, 256 MiB weights and 32,768-token context](../results/0.63.0/apple_m5_cpu_decode_contiguous_weights_256mib_context_32768.json)
- [Apple M5, 1,024 MiB weights and 131,072-token context](../results/0.63.0/apple_m5_cpu_decode_contiguous_weights_1024mib_context_131072.json)

The pair is an empirical working-set scaling example. The runs have different model geometry and frozen work plans,
so treat them as side-by-side examples rather than one pooled performance distribution.

The following are retained historical records. Archived standard JSON among them is not accepted by current
`script-examples/` consumers.

- `results/0.53.7/MacMiniM4_benchmark.json`
- `results/0.53.7/MacMiniM4_patterns.json`
- `results/0.53.7/MacMiniM4_core2core.json`
- `results/0.53.8/MacMiniM4_analyze-tlb-chain-mode-random-box.json`

Command help:

```bash
memory_benchmark -h
```
