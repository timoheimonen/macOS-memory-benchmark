# Measurement Capabilities

`memory_benchmark` characterizes memory-system behavior on Apple Silicon Macs running macOS 26 or later using native
ARM64 CPU paths and standalone Metal compute paths. It is designed for controlled comparisons and microarchitectural
investigation, not for producing one synthetic performance score.

Bandwidth is reported as **effective workload payload divided by measured time**. It is not a hardware-counter
measurement of physical DRAM or cache-bus traffic. A large working set can make a run more useful for
main-memory-focused analysis, but buffer size alone does not prove where every byte was served.

| Capability | What it measures | What it does not establish |
|---|---|---|
| CPU bandwidth (`-B` / `--cpu-bandwidth`) | Effective ARM64 read, write, and copy payload rate for main-memory or cache-sized working sets | Physical DRAM traffic, cache residency, or memory-controller utilization |
| GPU bandwidth (`-G` / `--gpu-bandwidth`) | Effective Metal compute-kernel read, write, and copy payload rate timed by GPU command-buffer timestamps | Verified DRAM residency, separate VRAM performance, or CPU-to-GPU transfer rate |
| CPU latency (`-L` / `--cpu-latency`) | Dependent pointer-chase load-to-use latency across cache and main-memory working sets | Bulk bandwidth or an isolated TLB/page-walk cost |
| Access patterns (`-P` / `--patterns`) | Read, write, and copy payload-rate sensitivity across 7 access orders, regularity, and virtual strides | Which single cache, prefetch, translation, or scheduling mechanism caused a difference |
| TLB analysis (`-T` / `--analyze-tlb`) | Paired spread/packed pointer-chase latency deltas across active page counts and empirical boundary estimates | Guaranteed architectural TLB sizes or direct DRAM latency |
| Core-to-core (`-C` / `--analyze-core2core`) | Effective round-trip time of a repeated two-thread acquire/release token exchange under scheduler hints | Isolated physical cache-line migration or coherence-path latency, exact physical-core placement, or a definitive topology map |
| LLM memory profile (`-M` / `--llm-memory`) | Effective logical model-payload rate and synthetic work-unit latency for CPU or capability-gated Metal decode/prefill with contiguous or paged KV | Transformer computation, inference tokens/s, TTFT, physical DRAM traffic, runtime page allocation, ANE execution, or framework performance |
| JSON output (`--output`) and sweeps (`--sweep`) | Auditable measurement evidence via atomic files or one final stdout document, with offline verification for all seven modes | Comparability when commands, software, hardware, or run conditions differ |

## CPU Memory and Cache Bandwidth

Standalone `-B`/`--cpu-bandwidth` measures ARM64 read, write (`stnp`/`stp` pattern kernels), and copy throughput across
main memory, automatically detected L1 and L2 working sets, or a custom cache-sized target; main memory or cache targets
can be selectively omitted while keeping at least one active target.

Excluded calibration targets a steady per-operation window when pass counts are omitted, or runs fixed explicit
iterations. Repeated loops reuse frozen plans and rotate active targets and `read`/`write`/`copy` operations in a
cyclic Latin-square schedule to distribute position effects. Main memory defaults to all detected logical CPU cores,
while cache targets default to one worker unless overridden; worker QoS is a best-effort macOS scheduler hint, not
physical-core pinning.

Before timing starts, source mappings are filled with a deterministic seeded pattern and locked read-only. Timed reads
verify a non-cancelling per-pass checksum against a closed-form oracle, while writes and copies undergo cold full-buffer
post-validation after timing stops (with a pre-copy sentinel preventing stale destination bytes from passing). Copy
payload accounting reflects logical workload bytes (`2 * passes * bytes`) rather than physical bus traffic.

See the [CPU Bandwidth Whitepaper](CPU_BANDWIDTH_WHITEPAPER.md) for methodology and validation math, the
[Parameter Matrix](PARAMETER_MATRIX.md) for CLI bounds and sweeps, and the [Machine-Readable CLI API](API.md) for
schema, checkpoints, and verification.

## Metal GPU Memory Bandwidth

Standalone `-G`/`--gpu-bandwidth` measures effective read, write, and copy payload rates for embedded Metal compute
kernels, timed primarily by GPU command-buffer timestamps. Read and write count one full-buffer payload per pass; copy
counts both its read and write sides and operates strictly between Metal buffers (not a CPU-to-GPU transfer test).

Buffers use private Metal storage on Apple Silicon unified memory, which means GPU-only API access—not separate VRAM or
verified physical DRAM residency. Runtime admission requires unified memory and `MTLGPUFamilyApple7` or compatible
later capability; capability support is not a performance guarantee.

Automatic mode calibrates work per operation while explicit iterations fix the pass count. Measurements include warmup,
preconditioning, GPU timing, and dual-mod32 validation, so results characterize steady-state warm-memory kernel
execution rather than cold-cache behavior. GPU caches, dispatch overhead, concurrent GPU activity, thermals, power
state, the driver, and runtime compilation can all affect results. CPU and GPU GB/s should not be compared as if they
were the same workload: their kernels, parallelism, resource models, and clocks differ.

See the [GPU Bandwidth Whitepaper](GPU_BANDWIDTH_WHITEPAPER.md) for timing, resource, and validation contracts, the
[Parameter Matrix](PARAMETER_MATRIX.md) for CLI options, and the [Machine-Readable CLI API](API.md) for schema,
checkpoints, and verification.

## Synthetic LLM Memory Profile

Standalone `-M`/`--llm-memory` characterizes synthetic LLM weight and KV-cache traffic across eight active profiles:
CPU and capability-gated Metal backends each support `decode` and `prefill` phases with `contiguous` or `paged` KV
layouts. Metal requires explicit backend selection, rejects CPU thread-count flags, and never falls back to CPU; runtime
admission requires unified memory, Apple7-or-later capability, Tier 2 argument buffers, `maxBufferLength >= 256 MiB`,
and MSL 2.3 runtime compilation.

Each active phase executes three scenarios—`weights_only`, `kv_only`, and `mixed`—using calibrated or fixed counts of
synthetic work units (`decode_step` for decode, or one full-prompt write plus tiled causal-prefix reads per
`prefill_operation` for prefill). Repeated loops rotate scenario order to balance first/middle/last positions (not
directed carryover effects). Effective decimal GB/s is exact logical model payload divided by backend-authoritative
elapsed time (synchronized CPU Mach timing or Metal `GPUStartTime`/`GPUEndTime`).

Weight and KV buffers are allocated at full derived sizes before measurement (ordinary cacheable anonymous memory on
CPU; exact-tail private unified-memory segments and Tier 2 argument buffers on Metal). Contiguous layout stores KV in
layer/batch/token/head/head-dim order, whereas paged layout allocates complete `G`-token physical blocks plus a frozen,
seeded `uint32` block-table bijection. Paged KV-bearing scenarios perform explicit timed table lookups—reported
separately as layout metadata and excluded from effective-model-payload GB/s—and protect unused terminal suffix padding
with canaries. Both backends verify timed checksums and cold post-task write/padding checks outside the timing interval;
these bounded checks do not certify a complete memory-access trace.

**Scope and non-goals:** A synthetic work unit is not an inference token. The mode does not execute GEMM/GEMV,
dequantization, RoPE, attention math, softmax, layer normalization, framework dispatch, model loading, ANE work, or GPU
work outside its defined Metal kernels, and prefill results do not predict TTFT. It does not prove physical DRAM
service, nor does it model growing context, dynamic runtime page allocation, prefix sharing, eviction, copy-on-write,
sliding-window KV, speculative decoding, or compute-memory overlap.

See the [LLM Memory Profile Whitepaper](LLM_MEMORY_PROFILE_WHITEPAPER.md) for payload formulas, paged lookup math,
validation boundaries, and comparison rules, the [Parameter Matrix](PARAMETER_MATRIX.md) for CLI options and sweeps,
and the [Machine-Readable CLI API](API.md) for schema, checkpoints, acceptance predicates, and independent verification.

## Memory and Cache Latency

Standalone `-L`/`--cpu-latency` uses single-threaded dependent pointer-chase chains where each load determines the next
address, suppressing memory-level parallelism to measure load-to-use latency rather than throughput. Targets cover
detected L1/L2 caches (or a custom cache size) and main memory, with selective omission of either group as long as at
least one target remains active.

Chains are built deterministically with configurable virtual stride, locality window, and chain-ordering policy,
prevalidated as a single Hamiltonian cycle, and locked read-only before timing. Each loop's headline latency comes from
one continuous pointer-chase pass returning to node `0`. An optional separate sample pass continues across windows from
each preceding window's terminal pointer to form a pooled sample distribution that never defines or weights the
headline.

Optional `--compare-locality` runs paired comparison rounds per loop contrasting a 16 KiB `random-box` chain against a
`global-random` chain. Its delta combines cache, address-locality, and translation effects; it is neither an isolated
page-table-walk cost nor a TLB-capacity measurement. A seed reproduces chain and schedule identity, not identical
timings.

See the [Latency Whitepaper](LATENCY_WHITEPAPER.md) for chain construction and timing details, the
[Parameter Matrix](PARAMETER_MATRIX.md) for CLI bounds and sweeps, and the [Machine-Readable CLI API](API.md) for
schema, checkpoints, and verification.

## Access-Pattern Analysis

Standalone `-P`/`--patterns` compares effective `read`, `write`, and `copy` payload bandwidth across seven canonical
access geometries: `sequential_forward`, `sequential_reverse`, `strided_64`, `strided_4096`, `strided_16384`,
`strided_2mb`, and `random`.

The suite exposes sensitivity to access order, spatial locality, regularity, stride transitions, and worker count.
Differences can motivate hypotheses about cache reuse, hardware prefetching, translation, scheduling, or
memory-controller behavior, but the tool does not directly control or measure hardware prefetchers and cannot isolate
one mechanism as the cause. `strided_2mb` denotes a 2 MiB virtual-address stride and does not verify physical superpage
backing; use `--analyze-tlb` for controlled translation-boundary questions.

When the configured buffer is too small for a stride transition, that pattern is explicitly recorded as skipped rather
than failing the run, and oversized buffers exceeding the memory budget are rejected without silent downsizing. Source
buffers are deterministically initialized and locked read-only, repeated loops rotate both patterns and operations in a
two-axis cyclic Latin-square schedule, timed reads check closed-form oracles, and writes/copies undergo cold full-buffer
touched/untouched-sentinel post-validation.

See the [Patterns Whitepaper](PATTERNS_WHITEPAPER.md) for oracle math and validation contracts, the
[Parameter Matrix](PARAMETER_MATRIX.md) for CLI bounds and sweeps, and the [Machine-Readable CLI API](API.md) for
schema, checkpoints, and verification.

## TLB Analysis

Standalone `-T`/`--analyze-tlb` estimates translation-related boundaries by sweeping exact active-page counts. At each
point it compares a one-node-per-page spread pointer-chase chain against a packed control matched for node count and
active cache-line footprint; the primary signal is their same-round `spread - packed` translation delta.

Chains are deterministically constructed, independently validated, prefaulted single-threaded, and locked read-only
before executing calibrated pointer-chase passes with end-pointer verification. Pairs run in a reproducible cyclic-Latin
order across adaptive rounds, and density profiles (`low`, `medium`, `high`) trade runtime for measurement depth and
refinement. Bootstrap confidence intervals, two-point persistence checks, and an independent validation pass gate
accepted boundary candidates.

Reported L1/L2 boundary candidates, inferred entry ranges, and locality sensitivity are empirical estimates, not
guaranteed architectural capacities. Cache and locality effects can remain because user space cannot observe hardware
translation structures directly, and large-locality comparisons are neither direct DRAM latency nor isolated
page-table-walk measurements.

See the [TLB Analysis Whitepaper](TLB_ANALYSIS_WHITEPAPER.md) for methodology and boundary detection, the
[Parameter Matrix](PARAMETER_MATRIX.md) for CLI options and sweeps, and the [Machine-Readable CLI API](API.md) for
schema, checkpoints, acceptance predicates, and verification.

## Core-to-Core Cache-Line Handoff

Standalone `-C`/`--analyze-core2core` measures the effective elapsed time of a repeated two-thread acquire/release
token-exchange protocol with 128-byte shared-state isolation. The mode reports a continuous round-trip headline, an
estimated one-way value (`0.5 * round_trip_ns`), loop-to-loop repeatability, and an optional distribution of
sample-window means.

Three scheduler-hint scenarios (`no_affinity_hint`, `same_affinity_tag`, `different_affinity_tags`) receive separate
excluded calibrations and rotate across loops in cyclic Latin-square order to reduce position bias. Because macOS user
space cannot guarantee exact physical-core pinning, results reflect protocol instructions, coherence behavior, and
scheduler effects—not isolated physical cache-line migration, pure coherence-fabric latency, or a definitive topology
map. Affinity-policy comparisons require successful affinity API returns across measured records in addition to run
acceptance.

See the [Core-to-Core Whitepaper](CORE_TO_CORE_WHITEPAPER.md) for the assembly protocol and interpretation limits, the
[Parameter Matrix](PARAMETER_MATRIX.md) for CLI options and sweeps, and the [Machine-Readable CLI API](API.md) for
schema, checkpoints, and verification.

## Parameter Sweeps and JSON Evidence

Built-in Cartesian `--sweep` runs execute supported parameter lists without shell orchestration across all modes except
standalone GPU bandwidth (`-G`), combining results into one sweep envelope (requiring `--output`). Retained sweep
evidence preserves completed runs even if a later run stops.

JSON output is designed as auditable evidence rather than a bare list of numbers: artifacts record resolved
configuration, work and seed identity, raw timing and build provenance, measurements, statistics, nullable missing
values, and separate completeness and acceptance predicates. Across every result-producing direct mode and supported
sweep, `--output -` emits one final JSON document to `stdout` while routing human output to `stderr`, whereas file
targets use atomic writes with mode-specific bounded checkpoints. Independent Python verifiers validate artifacts
offline for all seven modes.

See the [Machine-Readable CLI API](API.md) for exact schemas, stream/file transport, checkpoint policies, acceptance
predicates, and verifiers, and the [Parameter Matrix](PARAMETER_MATRIX.md) for supported sweep dimensions and limits.

## Interpretation and Further Documentation

Results depend on scheduling, background load, thermals, power management, working-set size, and software state. For
comparisons:

1. Keep commands, seeds, versions, relevant hardware settings, and run conditions matched.
2. Prevent sleep and minimize unrelated activity during long runs.
3. Prefer repeated loops; examine variability and tail percentiles alongside medians.
4. Use sufficiently large buffers for main-memory-focused work while retaining the effective-payload interpretation boundary.
5. Compare multiple strides and locality settings before attributing a latency change to translation or prefetch behavior.
6. Treat `--non-cacheable` as a best-effort cache-discouraging hint, not true uncached memory.
7. Reject incomplete or unaccepted runs when valid conclusions require complete evidence.

For example:

```bash
caffeinate -i -d memory_benchmark --cpu-bandwidth --count 10 --buffer-size 1024 --output baseline.json
```

For a direct machine-consumer run:

```bash
memory_benchmark --patterns --buffer-size 512 --count 5 --seed 42 --output - \
  >patterns.json 2>patterns.log
```

See the [Machine-Readable CLI API](API.md) for process integration and schemas, the
[Parameter Matrix](PARAMETER_MATRIX.md) for exhaustive CLI flags and compatibility, the [User Manual](MANUAL.md) for
workflows and troubleshooting, the [Technical Specification](TECHNICAL_SPECIFICATION.md) for cross-mode architecture,
and the mode-specific whitepapers for measurement methodology.
