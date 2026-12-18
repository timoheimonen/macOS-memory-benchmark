# macOS Memory Benchmark

![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-000000?logo=apple) ![CLI](https://img.shields.io/badge/CLI-Tool-00A8CC?logo=terminal) ![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue) ![Assembly](https://img.shields.io/badge/Assembly-ARM64-6E4C13) ![C++](https://img.shields.io/badge/C++-00599C?logo=cplusplus&logoColor=white)

`memory_benchmark` is a low-level command-line tool for measuring CPU and Metal GPU memory bandwidth, synthetic LLM
decode and prefill memory traffic, cache and main-memory latency, access-pattern performance, TLB behavior, and
two-thread cache-line handoff protocol latency on Apple Silicon Macs.

It is designed for controlled microarchitectural investigation rather than a single synthetic score. CPU measurement
paths use native ARM64 kernels; the standalone GPU and LLM Metal modes use runtime-compiled Metal compute kernels. Runs
expose calibration, workload, completion, and repeatability metadata so results can be audited and compared.

![Cache latency on a MacBook Air M5 across working-set sizes, pointer strides, and TLB-locality configurations](pictures/MacBookAirM5_latency_vs_cache-stride-tlb.png)

*Cache latency on a MacBook Air M5 across working-set sizes, pointer strides, and TLB-locality configurations. Generated from multiple JSON result files using the included plotting tools.*

## Why This Tool?

- **Apple Silicon native:** C++17 and ARM64 assembly measurement paths for macOS.
- **Bandwidth and latency:** main-memory and cache read/write/copy throughput plus dependent pointer-chase latency.
- **Access-pattern analysis:** sequential, reverse, strided, and random workloads with read checksums, write/copy post-validation, and exact effective-payload accounting.
- **Dedicated TLB analysis:** paired spread/packed pointer chains with adaptive rounds, bootstrap confidence intervals, and independent boundary validation.
- **Core-to-core analysis:** calibrated two-thread acquire/release token-exchange measurements with scheduler-hint diagnostics.
- **Metal GPU bandwidth:** standalone runtime-compiled Metal read/write/copy compute kernels timed with GPU timestamps and verified with independent checksums.
- **Synthetic LLM memory profile:** CPU and capability-gated Metal measurements of fixed-context decode and full-prompt
  prefill with contiguous or deterministic paged KV.
- **Reproducible and auditable experiments:** explicit seeds, repeated balanced loops, built-in Cartesian parameter sweeps,
  build/timing provenance, atomic JSON file checkpoints, and final machine-readable stdout for every result-producing
  direct mode and supported sweep.

See [Measurement Capabilities](documents/CAPABILITIES.md) for the full measurement scope and interpretation guidance.

## Platform Requirements

- macOS 26 or later on Apple Silicon (ARM64)
- Xcode Command Line Tools for source builds
- GoogleTest from Homebrew for the test suite
- Python 3 for build provenance and the Python tests included in the aggregate `make test-all` gate; `jq` is optional for JSON
  inspection and the jq-backed latency-script path
- Metal modes: a unified-memory device with `MTLGPUFamilyApple7` or compatible later-family capability; LLM Metal also
  requires Tier 2 argument buffers and `maxBufferLength >= 256 MiB`

The build targets macOS 26.0 and links the system Metal and Foundation frameworks. GPU kernels are embedded MSL 2.3
source compiled at runtime, so the optional offline Metal Toolchain is not required. Passing a Metal capability check
admits the runtime contract; it does not by itself establish a validated hardware baseline.

Source builds require an Xcode toolchain and macOS SDK that recognize the macOS 26 deployment target. `GTEST_DIR` may
select another GoogleTest installation, whose static archives must not require a newer macOS version than the build.

## Install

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

When using a source build without installing it to `PATH`, replace `memory_benchmark` in the examples with `./memory_benchmark`.

## Quick Start

Show the complete command-line reference:

```bash
memory_benchmark -h
```

Run the standalone audited CPU bandwidth benchmark:

```bash
memory_benchmark --cpu-bandwidth
```

Run the standalone audited CPU pointer-chasing latency benchmark:

```bash
memory_benchmark --cpu-latency
```

Run the standalone Metal GPU bandwidth suite:

```bash
memory_benchmark --gpu-bandwidth
```

Run a bounded fixed-work synthetic LLM decode-memory profile:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --iterations 1 --count 3
```

Run the same three synthetic decode scenarios on Metal with contiguous KV:

```bash
memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 64 --layers 4 --query-heads 8 --kv-heads 2 \
  --head-dim 64 --context-tokens 512 --iterations 1 --count 3
```

Metal LLM-memory is runtime-capability-gated. It uses GPU command-buffer timestamps, accepts no `--threads` option, and
never falls back to CPU.

Run a tiled-prefix prefill operation on Metal with contiguous KV:

```bash
memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 64 --layers 4 --query-heads 8 --kv-heads 2 \
  --head-dim 64 --phase prefill --prompt-tokens 512 \
  --attention-query-tile-tokens 64 --iterations 1 --count 3
```

Select deterministic paged KV for the same Metal prefill workload:

```bash
memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 64 --layers 4 --query-heads 8 --kv-heads 2 \
  --head-dim 64 --phase prefill --prompt-tokens 512 \
  --attention-query-tile-tokens 64 --kv-layout paged \
  --kv-block-tokens 16 --iterations 1 --count 3 --seed 42
```

Run bounded paged decode on Metal with a reproducible block-table permutation:

```bash
memory_benchmark --llm-memory --llm-memory-backend metal \
  --weight-size-mb 64 --layers 4 --query-heads 8 --kv-heads 2 \
  --head-dim 64 --context-tokens 513 --kv-layout paged \
  --kv-block-tokens 16 --iterations 1 --count 3 --seed 42
```

Select the paged KV layout with an explicit power-of-two block size in tokens:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --kv-layout paged --kv-block-tokens 16 --iterations 1 --count 3 --seed 42
```

Query heads classify the model; they do not add executed attention math. The prefill query tile
defines synthetic prefix rereads, not a real inference kernel’s cache or SRAM tiling.

Run one full-prompt prefill operation per scenario with two-token attention query tiles:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --phase prefill \
  --prompt-tokens 512 --attention-query-tile-tokens 2 \
  --iterations 1 --count 3
```

For longer runs, prevent system sleep and collect repeated measurements:

```bash
caffeinate -i -d memory_benchmark --cpu-bandwidth --count 10 --buffer-size 1024 --output baseline.json
```

For automation, every result-producing direct mode and supported sweep accepts the exact output target
`-`. JSON is written once to stdout and the human-readable transcript is written to stderr:

```bash
memory_benchmark --cpu-bandwidth --count 5 --buffer-size 512 --output - \
  >bandwidth.json 2>bandwidth.log
```

An empty output value disables JSON for a direct command but is missing/invalid for a sweep. Every other non-empty value
is a file target, including `./-` and flag-shaped names such as `-G`. Use a real file when crash-resilient intermediate
checkpoints are required; see the [Machine-Readable CLI API](documents/API.md) support matrix and acceptance contract.

## Benchmark Modes

| Mode | Purpose |
|---|---|
| `-B`, `--cpu-bandwidth` | Audited CPU read/write/copy bandwidth for main memory and L1/L2 (or `--cache-size`) with read checksums and full-buffer write/copy validation. |
| `-L`, `--cpu-latency` | Audited CPU pointer-chasing latency for L1/L2 (or `--cache-size`) and main memory with canonical hashed chains, optional `--compare-locality`, and sample windows. |
| `-P`, `--patterns` | Audited CPU access-pattern bandwidth across sequential-forward, sequential-reverse, strided (64 B, 4096 B, 16384 B, 2 MiB virtual), and random workloads. |
| `-T`, `--analyze-tlb` | Audited paired spread/packed TLB analysis with adaptive rounds, bootstrap confidence intervals, and independent boundary validation. |
| `-C`, `--analyze-core2core` | Audited two-thread acquire/release token-handoff latency analysis with best-effort macOS scheduler hints. |
| `-G`, `--gpu-bandwidth` | Audited Metal GPU read/write/copy effective compute-payload bandwidth with GPU timestamps and checksum validation. |
| `-M`, `--llm-memory` | Synthetic LLM memory profile for CPU or Metal decode/prefill with contiguous or paged KV. |
| `-S`, `--sweep <key=a,b>` | Cartesian parameter sweep for supported CPU, pattern, TLB, core-to-core, and LLM-memory modes; requires `--output` (`--gpu-bandwidth` does not support sweeps). |

Primary modes are intentionally separate and accept different option sets. All seven primary modes share one
descriptor-driven CLI parser: long value-taking options accept both space-separated (`--buffer-size 512`, `--output -`)
and inline (`--buffer-size=512`, `--output=-`, `--sweep=buffer-size=128,256`) syntax, all seven modes accept `-h`/`--help`,
running `memory_benchmark` with no arguments shows help and exits `0`, and passing modifier options without a primary
mode flag fails with a non-zero exit status. Use `memory_benchmark -h` or the
[Parameter Compatibility Matrix](documents/PARAMETER_MATRIX.md) for defaults, valid combinations, and the complete option
reference.

LLM-memory requires explicit model and phase geometry. CPU and capability-gated Metal backends support decode and
prefill with contiguous or deterministic paged KV; Metal rejects explicit `--threads` and never falls back to CPU.
See the [Parameter Compatibility Matrix](documents/PARAMETER_MATRIX.md#llm-memory-mode) for the complete option
whitelist, defaults, and validation rules, and the
[User Manual](documents/MANUAL.md#synthetic-llm-memory-characterization) for practical workflows. The
[LLM Memory Profile Whitepaper](documents/LLM_MEMORY_PROFILE_WHITEPAPER.md) defines the exact payload formulas, timed
boundaries, paged lookup accounting, validation, and comparison protocol.

When `--iterations` is omitted, CPU bandwidth, pattern, GPU, and LLM workloads calibrate toward 150 ms, while
`--cpu-latency` calibrates complete pointer-chain cycles toward 250 ms; an explicit value selects fixed work. CPU latency
headlines use a separate continuous pointer-chase pass returning to node `0` and are not derived from the sampled latency
distribution. See the [User Manual](documents/MANUAL.md) for per-mode calibration and sampling details.

## Representative Workflows

Repeated CPU bandwidth baseline with JSON output:

```bash
caffeinate -i -d memory_benchmark --cpu-bandwidth --count 10 --buffer-size 1024 --output baseline.json
```

Reproducible access-pattern comparison:

```bash
memory_benchmark --patterns --count 10 --buffer-size 512 --seed 123456789 --output patterns.json
```

CPU latency sweep over buffer size and pointer-chain locality:

```bash
memory_benchmark --cpu-latency --count 5 \
  --sweep buffer-size=256,512,1024 \
  --sweep latency-tlb-locality-kb=16,1024,0 \
  --output latency_sweep.json
```

The same sweep can be consumed as one final schema-1 envelope on stdout by changing the target to `--output -`. Use a
real file when recoverable per-attempt checkpoints are required.

Standalone TLB analysis:

```bash
memory_benchmark --analyze-tlb --seed 123456789 --output tlb_analysis.json
```

Core-to-core handoff analysis with deeper sampling:

```bash
memory_benchmark --analyze-core2core --count 5 --latency-samples 2000 --output core2core.json
```

Reproducible fixed-work GPU run:

```bash
caffeinate -i -d memory_benchmark --gpu-bandwidth --buffer-size 512 \
  --iterations 24 --count 9 --seed 123456789 --output gpu_bandwidth.json
```

The same GPU schema 2 payload can be captured as final-only stdout:

```bash
memory_benchmark --gpu-bandwidth --buffer-size 512 --count 3 --seed 42 --output - \
  >gpu_bandwidth.json 2>gpu_bandwidth.log
```

Reproducible fixed-work LLM memory profile with bounded completed-loop and command-terminal atomic file snapshots:

```bash
caffeinate -i -d memory_benchmark --llm-memory --weight-size-mb 4096 --layers 32 \
  --query-heads 32 --kv-heads 8 --head-dim 128 --context-tokens 8192 \
  --iterations 1 --count 3 --seed 42 --output llm_memory.json
```

To measure the same logical decode geometry through a seeded paged layout, add:

```text
--kv-layout paged --kv-block-tokens 16
```

For prefill, replace the decode context with explicit prompt/tile geometry:

```text
--phase prefill --prompt-tokens 8192 --attention-query-tile-tokens 128
```

Add `--kv-layout paged --kv-block-tokens 16` to combine that prefill geometry with deterministic paged KV.

The same LLM schema 2 payload can be captured once from final-only stdout:

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --context-tokens 512 \
  --iterations 1 --count 3 --seed 42 --output - \
  >llm_memory.json 2>llm_memory.log
```

Cartesian LLM-memory sweep across context lengths and paged block sizes (schema 1 sweep envelope embedding schema 2
per-run payloads):

```bash
memory_benchmark --llm-memory --weight-size-mb 64 --layers 4 \
  --query-heads 8 --kv-heads 2 --head-dim 64 --kv-layout paged \
  --sweep context-tokens=512,2048 --sweep kv-block-tokens=16,64 \
  --iterations 1 --count 3 --seed 42 --output llm_sweep.json
```

More workflows, including custom cache targets, latency-chain controls, density profiles, and sweep keys, are documented in the [User Manual](documents/MANUAL.md).

## Interpreting Results

Treat benchmark values as measurements of the configured workload under the observed system conditions, not as immutable hardware specifications.

- **Controlled comparisons:** Match commands, seeds, software versions, background load, power state, and thermal
  conditions when comparing runs. Prefer repeated loops (`--count > 1`): the median (P50) is the headline, alongside
  tail percentiles and variability metrics where applicable.
- **Cache vs. DRAM:** Use sufficiently large buffers for main-memory-focused CPU experiments. Small working sets can be
  cache-dominated, while buffer size alone does not prove physical DRAM service. `--non-cacheable` applies best-effort
  cache-discouraging `madvise` hints and does not create truly uncached memory.
- **Access patterns:** Pattern GB/s is exact **effective kernel payload bandwidth**, not observed physical cache-bus or
  DRAM traffic. `strided_2mb` is a 2 MiB virtual-address stride and does not prove superpage backing.
- **GPU vs. CPU:** GPU GB/s is exact **effective compute-payload bandwidth** divided by Metal GPU time (private storage
  is unified memory rather than separate VRAM, copy counts read plus write payload, and DRAM residency is unverified).
  CPU and GPU GB/s values are not directly comparable because kernels, timing boundaries, parallelism, resource modes,
  and validation work differ.
- **LLM memory profile:** LLM GB/s is exact **logical effective model payload** divided by synchronized CPU worker time
  or Metal GPU time, and does not prove physical DRAM service. In paged mode, block-table loads run inside the timed
  path but are excluded from the GB/s numerator; `weights_only` and `kv_only` are component baselines, while `mixed` is
  one timed workload and must not be split into independent weight- and KV-bandwidth claims.
- **LLM scope limits:** One work unit is a single decode step or full-prompt prefill operation, not an inference token,
  and prefill does not predict TTFT. The profile excludes Transformer compute, framework dispatch, compute-memory
  overlap, ANE paths, runtime page allocation, prefix sharing, sliding-window KV, growing context, and model loading;
  traffic classification (`near_crossover`, etc.) compares exact payload bytes only. See the
  [LLM Memory Profile Whitepaper](documents/LLM_MEMORY_PROFILE_WHITEPAPER.md) for schedule and classification rules.
- **TLB and locality:** TLB-locality controls pointer-chain construction, not hardware TLB residency. CPU latency
  `--compare-locality` combines cache, locality, and translation effects; use `--analyze-tlb` for controlled
  translation-boundary conclusions.
- **Core-to-core:** Results are scheduler-influenced acquire/release token-protocol measurements. They do not directly
  observe physical cache-line migration or isolate coherence-fabric latency, and macOS user space cannot guarantee
  physical core pinning.

### JSON Output and Acceptance

- **Explicit state, no zero-fill:** JSON output records completion and acceptance fields (`status`, `results_complete`,
  `run_accepted`, and `conclusions_valid` where applicable) and uses `null` instead of `0` for unavailable metrics.
  Reject incomplete, partial, or interrupted runs before drawing conclusions.
- **Acceptance is not statistical sufficiency:** A complete one-loop run can have `run_accepted: true` while position
  balance is incomplete or variance is too high for a reliable comparison. Always inspect sample count, observed CV,
  duration quality, and environment metadata separately.
- **Transport and atomic checkpoints:** Passing `--output -` reserves stdout for one final JSON document and routes the
  human transcript to stderr. File targets are updated atomically with intermediate checkpoints (bounded loop snapshots
  for direct modes, pass-boundary checkpoints for `--analyze-tlb`, and per-run checkpoints for schema-1 sweep envelopes).
- **Interactive TTY progress:** When `stderr` is an interactive terminal (`isatty(STDERR_FILENO) == 1` and `TERM` is not
  `dumb`), all seven benchmark modes and sweeps display a synchronous single-line progress bar on `stderr` updated
  strictly between timed measurement windows. Non-TTY streams omit the progress bar automatically, and `stdout` JSON
  output and timed measurements remain unaffected.
- **Schemas, provenance, and scripts:** Each mode publishes its own schema version, methodology identifier,
  `build_manifest`, and raw timing evidence (Mach ticks for CPU modes; Metal GPU timestamps for GPU/Metal modes).
  Bundled `script-examples/` require matching current schema, mode/methodology, and acceptance fields, treat
  `software.version` as provenance only, and do not translate legacy JSON layouts.

For exact per-mode schema versions, `methodology_version` strings, checkpoint cadence bounds, and the consumer
acceptance procedure, see the [Machine-Readable CLI API](documents/API.md) alongside the
[User Manual](documents/MANUAL.md), [Technical Specification](documents/TECHNICAL_SPECIFICATION.md), and mode
whitepapers.

## Plotting Results

The repository includes scripts for cache/locality sweeps and percentile plots. Plotting requires Python 3 and `matplotlib`; the M4/M5 comparison script also uses `numpy`.

```bash
python3 -m pip install matplotlib numpy
./script-examples/latency_test_script.sh
python3 script-examples/plot_cache_percentiles.py \
  script-examples/final_output.txt --metric median
```

The sweep script prefers the repository's local `./memory_benchmark`, then falls back to `memory_benchmark` from
`PATH`; set `BENCHMARK_CMD=/path/to/memory_benchmark` to override either choice. Whichever producer is selected must
emit a complete compatible CPU latency schema-1 result (`mode: "cpu_latency"`) with the expected methodology. The sweep
helpers return a non-zero status if a planned run fails or does not produce a complete, parseable result.

The two CPU result plotters require explicit compatible schema-1 inputs (with `--metric` defaulting to `median`; archived
historical JSON is retained as historical evidence and is not a compatible input):

```bash
python3 script-examples/plot_M4vsM5_benchmark_comparison.py \
  --m4-bandwidth-file m4-bw.json --m4-latency-file m4-lat.json \
  --m5-bandwidth-file m5-bw.json --m5-latency-file m5-lat.json
python3 script-examples/plot_benchmark-memory-latency-hierarchy.py \
  --file cpu-latency-compare-locality.json
```

The hierarchy plotter also accepts an explicit `-L --compare-locality` console-text statistics file through `--file`
(for `--metric median` only); that separate text parser recognizes the current `-L` console labels only and is neither
JSON-schema nor historical-label compatibility. See the [User Manual](documents/MANUAL.md#visualization-scripts) for
supported inputs and metrics.

## Documentation

- [Machine-Readable CLI API](documents/API.md): `--output` / `--output -` transport, stdout/stderr stream contracts, all 7 mode JSON schemas and schema-1 sweep envelopes, bounded checkpoints, consumer acceptance predicates, `jq` recipes, and independent artifact verifiers.
- [Parameter Compatibility Matrix](documents/PARAMETER_MATRIX.md): exhaustive CLI flag list, defaults, exact numeric bounds, per-mode option whitelists, compatibility/incompatibility rules, and sweep keys.
- [User Manual](documents/MANUAL.md): practical user guide covering quick start, key concepts, common workflows, console output interpretation, JSON/`jq` basics, visualization scripts, active-load guidance, best practices, and troubleshooting.
- [Technical Specification](documents/TECHNICAL_SPECIFICATION.md): system architecture, execution flow, memory model, timing/build-provenance internals, and output contracts.
- [Measurement Capabilities](documents/CAPABILITIES.md): high-level measurement scope, hardware/backend boundaries, and interpretation limits.
- [Project Structure](documents/PROJECT_STRUCTURE.md): complete repository file map and test-suite inventory.
- Mode whitepapers (per-mode scientific methodology, payload/oracle math, validation models, and interpretation boundaries):
  - [CPU Bandwidth Whitepaper](documents/CPU_BANDWIDTH_WHITEPAPER.md): audited ARM64 bandwidth methodology, O(1) GF(2) read checksums, and full-buffer validation.
  - [Latency Whitepaper](documents/LATENCY_WHITEPAPER.md): audited dependent pointer-chase methodology, chain hashing, sample windows, and `--compare-locality`.
  - [Patterns Whitepaper](documents/PATTERNS_WHITEPAPER.md): audited 7-pattern ARM64 methodology, slot-tagged GF(2) read checksums, 2D partial-cycle strided oracles, and cold touched/untouched-sentinel post-validation.
  - [TLB Analysis Whitepaper](documents/TLB_ANALYSIS_WHITEPAPER.md): paired spread/packed analysis, boundary rules, and bootstrap confidence model.
  - [Core-to-Core Whitepaper](documents/CORE_TO_CORE_WHITEPAPER.md): LDAR/STLR handoff protocol and scheduler-hint scenarios.
  - [GPU Bandwidth Whitepaper](documents/GPU_BANDWIDTH_WHITEPAPER.md): Metal compute-payload methodology, timing, validation, resource model, and interpretation limits.
  - [LLM Memory Profile Whitepaper](documents/LLM_MEMORY_PROFILE_WHITEPAPER.md): CPU and Metal decode/prefill traffic, timing, checksum, and interpretation contracts.
- [Apple M5 LLM CPU-decode working-set samples](results/0.63.0/AppleM5_LLM_working_set_scaling.md): two complete
  0.63.0 JSON runs and their observed working-set scaling.

Runtime behavior and `memory_benchmark -h` are the authoritative sources when documentation differs.

## Development and Testing

Install GoogleTest and run the deterministic unit suite:

```bash
brew install googletest
make test
```

Run the focused script-example entry test, real Apple Silicon integration tests, or the complete suite:

```bash
make test-script-examples
make test-integration
make test-all
```

`make test-all` requires Python 3; it runs all GTest cases followed by the script-example, independent LLM verifier
(`test-llm-verifier`), independent CPU bandwidth/latency/patterns verifier (`test-cpu-verifiers`, plus standalone
`make test-patterns-verifier`), independent TLB verifier (`test-tlb-verifier`), independent core-to-core verifier
(`test-core2core-verifier`), and independent GPU verifier (`test-gpu-verifier`) suites. `jq` is not required by the test gate.

Generate isolated LLVM production-source coverage reports under `/tmp`:

```bash
make coverage-unit
make coverage-all
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance and [Project Structure](documents/PROJECT_STRUCTURE.md) for
repository navigation and the current test-suite map. C++ reference documentation can be generated with `make docs`.

CPU bandwidth, CPU latency, patterns, TLB analysis, core-to-core, and CPU LLM results retain the original Mach tick boundaries and timebase for duration
reconstruction. The build embeds compiler, flags, SDK/deployment target and Git provenance; the command hashes the
executable once before tasks. These fields bind available artifacts and do not constitute signed execution attestation.
See the [Machine-Readable CLI API](documents/API.md) for availability and numeric rules. Python 3 is required to generate
build provenance.

Verify a saved CPU bandwidth, CPU latency, patterns, TLB, core-to-core, GPU, or LLM result (direct or supported sweep) independently (standard library only):

```bash
python3 script-examples/verify_cpu_bandwidth_result.py cpu-bandwidth.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_cpu_latency_result.py cpu-latency.json --binary ./memory_benchmark --require-raw-timing
python3 script-examples/verify_patterns_result.py patterns.json --binary ./memory_benchmark --require-raw-timing
make test-patterns-verifier
make test-cpu-verifiers
python3 script-examples/verify_tlb_result.py tlb-analysis.json --binary ./memory_benchmark --require-raw-timing
make test-tlb-verifier
python3 script-examples/verify_core_to_core_result.py core2core.json --binary ./memory_benchmark --require-raw-timing
make test-core2core-verifier
python3 script-examples/verify_gpu_bandwidth_result.py gpu-bandwidth.json --binary ./memory_benchmark --require-gpu-timing
make test-gpu-verifier
python3 script-examples/verify_llm_result.py llm-result.json --binary ./memory_benchmark --require-raw-timing
make test-llm-verifier
```

The verifiers report artifact consistency separately from run acceptance and identify missing timing/build evidence.
Their bounded arithmetic reconstructs logical work, checksums, and pointer chains; they do not attest execution or
measure physical DRAM traffic. See [the CPU verifier contracts](documents/API.md#independent-cpu-artifact-verifiers) and
[the GPU verifier contract](documents/API.md#independent-gpu-artifact-verifier) in `documents/API.md`.

## Scope and Safety

This project intentionally does not target Intel Macs or other operating systems, provide a GUI, or host a public leaderboard/backend.

The benchmark performs sustained, intensive memory operations. Use it at your own risk; the author is not responsible for instability, data loss, or hardware issues resulting from use.

## License

Copyright 2025-2026 Timo Heimonen \<timo.heimonen@proton.me\>

Licensed under the [GNU General Public License v3.0 or later](LICENSE).
