# Parameter Compatibility Matrix

Applies to the current repository implementation.

Runtime platform: macOS 26 or later on Apple Silicon (ARM64).

Complete reference for all CLI flags, argument types, defaults, numeric and alignment bounds, per-mode option
whitelists, sweep compatibility, and invalid-combination validation rules across all seven mutually exclusive primary
modes.

## All Flags

All 38 recognized CLI options across the seven primary modes are listed below. Short and long forms are equivalent;
options marked `—` in the short-alias column are long-only.

| Short alias | Long option | Value | Default & Exact Bounds | Description |
|-------------|-------------|-------|------------------------|-------------|
| `-B` | `--cpu-bandwidth` | — | Primary mode (12-option whitelist) | Run standalone audited CPU memory bandwidth benchmark (`cpu-bandwidth-v1-arm64-calibrated-seeded-balanced`, schema 1) |
| `-L` | `--cpu-latency` | — | Primary mode (16-option whitelist) | Run standalone audited CPU pointer-chasing latency benchmark (`cpu-latency-v1-arm64-calibrated-seeded-balanced`, schema 1) |
| `-P` | `--patterns` | — | Primary mode (11-option whitelist) | Run standalone audited CPU access-pattern benchmark (`patterns-v1-arm64-phase-calibrated-seeded-balanced`, schema 1) |
| `-T` | `--analyze-tlb` | — | Primary mode (9-option whitelist) | Run standalone audited TLB analysis (`tlb-analysis-v5-arm64-paired-seeded-audited`, schema 5) |
| `-C` | `--analyze-core2core` | — | Primary mode (7-option whitelist) | Run standalone audited two-thread acquire/release token-protocol handoff analysis (`core2core-v4-arm64-calibrated-balanced-128b-audited`, schema 3) |
| `-G` | `--gpu-bandwidth` | — | Primary mode (7-option whitelist) | Run standalone audited Metal GPU memory bandwidth (`gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited`, schema 2) |
| `-M` | `--llm-memory` | — | Primary mode (23-option whitelist) | Run standalone CPU/Metal synthetic LLM memory profile (`llm-memory-v2-<backend>-<phase>-<layout>`, schema 2) |
| — | `--llm-memory-backend` | `cpu\|metal` | Default `cpu`; exact lowercase | LLM execution backend; CPU and capability-gated Metal both support decode/prefill with contiguous or paged KV |
| — | `--weight-size-mb` | `<MiB>` | Required in `-M`; `1..2^53 - 1` (`9,007,199,254,740,991`) | Active weight size in MiB for LLM-memory mode (checked MiB-to-byte conversion) |
| — | `--layers` | `<count>` | Required in `-M`; `1..2^53 - 1` | Transformer layer count for LLM-memory mode |
| — | `--query-heads` | `<count>` | Required in `-M`; `1..2^53 - 1`; `>= kv-heads` and divisible by `kv-heads` | Query-head count; defines theoretical attention context (no attention computation is executed) |
| — | `--kv-heads` | `<count>` | Required in `-M`; `1..2^53 - 1` | Physical KV-head count |
| — | `--head-dim` | `<count>` | Required in `-M`; `1..2^53 - 1` | Elements per K or V head vector |
| — | `--kv-element-bytes` | `1\|2\|4` | Default `2`; only `1`, `2`, or `4` accepted | LLM KV element width in bytes |
| — | `--phase` | `decode\|prefill` | Default `decode`; exact lowercase | LLM workload phase; selects a versioned work-unit contract |
| — | `--context-tokens` | `<count>` | Required for decode (unless swept); `1..2^53 - 1` | Fixed visible decode context including the current synthetic token; rejected for prefill |
| — | `--prompt-tokens` | `<P>` | Required for prefill (unless swept); `1..2^53 - 1` | Full-prompt token count `P`; rejected for decode |
| — | `--attention-query-tile-tokens` | `<Q>` | Required for prefill (unless swept); `1 <= Q <= P`, `<= 2^53 - 1` | Query-tile size controlling synthetic prefix rereads (not inference-kernel tiling); rejected for decode |
| — | `--batch-size` | `<count>` | Default `1`; `1..2^53 - 1` | LLM batch-sequence count per work unit |
| — | `--kv-layout` | `contiguous\|paged` | Default `contiguous`; exact lowercase | LLM KV storage layout |
| — | `--kv-block-tokens` | `<G>` | Required for paged (unless swept); positive power of two `<= UINT32_MAX` (`4,294,967,295`) | Paged KV block size in tokens; may exceed the active phase length; rejected for contiguous KV |
| `-i` | `--iterations` | `<count>` | Default omitted (auto-calibrate). `-B`/`-L`/`-P`: `1..1,000,000,000` (`-L` also `cycles * node_count <= 4,000,000,000`); `-G`: `1..min(16384, floor(64 GiB / (2 * buffer_bytes)))`; `-M`: `1..min(cap, floor(64 GiB / accounted_bytes))` (`1,000,000,000` CPU, `65,536` Metal + prefill/paged caps) | Exact measured R/W/Copy pass count (`-B`, `-P`, `-G`), complete pointer-chain cycles (`-L`), or scenario work-unit count (`-M`). Omission calibrates toward 150 ms (`[0.100 s, 0.250 s]`, max 2 corrections) in `-B`/`-P`/`-G`/`-M`, or 250 ms (`[0.100 s, 0.300 s]`, max 2 corrections, floored at `min(16, max_cycles)`) in `-L` |
| `-b` | `--buffer-size` | `<MB>` | Default `512` MB (`1,048,576` B/MB). `-B`/`-L`: `0..2^53 - 1` (`0` omits main memory); `-P`: `1..2^53 - 1` (`0` rejected); `-G`: `64..ULONG_MAX` (checked MB→bytes overflow, `maxBufferLength`, and suite budget) | Main-memory buffer size in MB (per buffer; peak 2× in `-B`/`-P`/`-G`, 1× in `-L`). Never silently truncated or reduced |
| `-r` | `--count` | `<count>` | Default `3` across all count-supporting modes. `-B`/`-L`/`-P`: `1..100000`; `-G`: `1..33333`; `-C`: `1..INT_MAX` (`2,147,483,647`); `-M`: `1..floor((2^53 - 1) / 3)` (`3,002,399,751,580,330`) | Positive full benchmark loop count. `-B`/`-L`/`-P` further require total planned measurements `<= 100000` (`measurement-limit-exceeded`) |
| — | `--seed` | `<uint64>` | Default omitted (one nonzero seed generated once per command); `0..UINT64_MAX` (`18,446,744,073,709,551,615`) | Reproducible base seed (`0` allowed) for `-B`, `-L`, `-P`, `-T`, `-G`, or `-M`; shared across all runs in a sweep. Reproduces workload/schedule/chain identity, not performance |
| `-n` | `--latency-samples` | `<count>` | Default `1000`; `0..INT_MAX` (`2,147,483,647`) | Separate latency sample-window count in `-L` and `-C`. `0` disables sample windows; does not define the continuous headline |
| `-s` | `--latency-stride-bytes` | `<bytes>` | Default `256`; positive, 8-byte aligned (`% 8 == 0`). `-L`: `8..UINT32_MAX` (`<= 8192` with `--compare-locality`); `-T`: `8..page_size_bytes` (`16384` B on Apple Silicon; page-size divisibility not required) | Pointer-chain stride in bytes |
| `-m` | `--latency-chain-mode` | `<mode>` | Default `auto`; case-insensitive with `-`/`_`/space aliases | Pointer-chain construction policy: `auto`, `global-random`, `random-box`, `same-random-in-box`, or `diff-random-in-box`. `-T` rejects `global-random` |
| `-l` | `--latency-tlb-locality-kb` | `<KB>` | Default `1024`; `0..2^53 - 1` in `-L` | Latency-chain locality window in KB. With `auto`, `0` selects `global-random`; locality-using modes require a positive multiple of system page size spanning `>= 2` stride steps; explicit `global-random` ignores this value |
| — | `--compare-locality` | — | Default off (`-L` only) | Run 3 paired 16 KiB `random-box` vs `global-random` comparison rounds per loop before target measurements (requires `--buffer-size > 0`, `--latency-stride-bytes <= 8192`, and `16384 % page_size_bytes == 0`) |
| `-D` | `--tlb-density` | `low\|medium\|high` | Default `medium`; exact lowercase (`-T` only) | Standalone TLB runtime profile (`low`/`quick`, `medium`/`standard`, `high`/`exhaustive`; profile descriptions are not CLI input tokens) |
| `-t` | `--threads` | `<count>` | `-B`/`-P`: `1..UINT32_MAX` (`4,294,967,295`); CPU `-M`: `1..2^53 - 1`; rejected by `-L` and Metal `-M` | Requested bandwidth worker count. `-B` defaults to logical cores for `main_memory` and `1` for caches (explicit applies to all targets, capped per target); `-P` defaults to logical cores and clamps `effective_workers` per pattern; CPU `-M` defaults to detected workers and preserves requested/available/effective counts separately |
| `-k` | `--cache-size` | `<KB>` | Default omitted (auto-detect L1/L2); `0` or `16..1048576` KB (`16 KiB..1 GiB`) in `-B` and `-L` | Custom cache target replacing auto L1/L2 detection with `custom`, or `0` to omit all cache targets |
| `-u` | `--non-cacheable` | — | Default off (`-B`, `-L`, `-P` only) | Apply best-effort `madvise(MADV_RANDOM)` cache-discouraging allocation hints; does not create truly uncached memory |
| `-o` | `--output` | `<target>` | Default empty (console-only for direct runs; required non-empty for sweeps) | JSON output target. Exact `-` writes one final document to stdout and routes human output to stderr; empty disables direct JSON; every other non-empty token (including `./-` and `-G`) is an atomic checkpointed file |
| `-S` | `--sweep` | `<key=a,b>` | Repeatable once per distinct key; requires non-empty `--output` | Add a Cartesian sweep parameter (mode-specific keys; cannot combine with matching direct flag; rejected by `-G`) |
| `-X` | `--sweep-max-runs` | `<count>` | Default `256` (`16` with `-T`). `-B`/`-L`/`-P`/`-T` and active `-M --sweep`: `1..2^53 - 1`; `-C`: `1..INT_MAX`; direct `-M` without `--sweep`: any positive `size_t` (no effect); rejected by `-G` | Positive generated-run limit for Cartesian sweeps; accepted without `--sweep` with no effect |
| `-h` | `--help` | — | Accepted standalone and in all 7 modes | Prints help to stdout and exits `0` after syntactic, whitelist, duplicate, missing-value, and value-parse validation (before semantic checks, OS queries, seed generation, or output-session setup) |

The chain-mode names in the table are the canonical forms written to output. Parsing is case-insensitive, treats hyphens,
spaces, and underscores as equivalent separators, and also accepts the legacy aliases `global`,
`random-in-box-random-box`, `same-random-in-box-increasing-box`, and `diff-random-in-box-increasing-box`. TLB analysis
rejects every spelling that resolves to `global-random`. In contrast, TLB density accepts only the exact lowercase input
values `low`, `medium`, and `high`; `quick`/`standard`/`exhaustive` are profile descriptions, not input values.

## Compatibility Matrix

### Mode Mutual Exclusion

Exactly one distinct primary mode flag is required for benchmark execution. Combining any two distinct primary mode flags
fails during mode pre-scan before mode execution.

| | `--cpu-bandwidth` (`-B`) | `--cpu-latency` (`-L`) | `--patterns` (`-P`) | `--analyze-tlb` (`-T`) | `--analyze-core2core` (`-C`) | `--gpu-bandwidth` (`-G`) | `--llm-memory` (`-M`) |
|---|---|---|---|---|---|---|---|
| `--cpu-bandwidth` (`-B`) | ✅ | ❌ mutually exclusive | ❌ | ❌ | ❌ | ❌ | ❌ |
| `--cpu-latency` (`-L`) | ❌ mutually exclusive | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| `--patterns` (`-P`) | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| `--analyze-tlb` (`-T`) | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |
| `--analyze-core2core` (`-C`) | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| `--gpu-bandwidth` (`-G`) | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| `--llm-memory` (`-M`) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |

## Per-Mode Option Whitelists

Every primary mode uses a standalone exact option whitelist enforced by `parse_cli_options`. Options outside the active
mode's whitelist fail with a single-line stderr diagnostic naming the offending token (`Unsupported option '<token>': ...`).
Short and long aliases are equivalent, and every non-sweep option may appear at most once.

### CPU Bandwidth Mode

CPU bandwidth (`-B` / `--cpu-bandwidth`, schema 1, `cpu-bandwidth-v1-arm64-calibrated-seeded-balanced`) uses an exact
**12-option whitelist** (`kCpuBandwidthOptionSpecs`). Active targets appear in canonical order
`("main_memory", "l1", "l2", "custom")` regardless of CLI flag order.

| Option | Compatible | Notes |
|--------|------------|-------|
| `-B, --cpu-bandwidth` | ✅ primary | Primary mode selector (single occurrence) |
| `-b, --buffer-size <MB>` | ✅ | Default `512` (`0..9007199254740991`); `0` omits `main_memory` (requires at least one cache target to remain active). Oversized buffers are rejected at strict `memory_budget` preflight (`memory-budget-exceeded`) without silent truncation |
| `-k, --cache-size <KB>` | ✅ | `16..1048576` KB replaces auto L1/L2 detection with `custom`; `0` omits all cache targets (`--buffer-size 0 --cache-size 0` is rejected) |
| `-t, --threads <n>` | ✅ | `1..4294967295` (`1..UINT32_MAX`); omitted uses detected logical cores for `main_memory` and `1` for cache targets; explicit applies to all targets and is capped per target to `min(desired, available_workers, max(1, target_bytes / 64))` |
| `-i, --iterations <n>` | ✅ | `1..1000000000` fixed passes per operation; omission enables excluded duration calibration toward 150 ms (`[0.100 s, 0.250 s]`, max 2 corrections) |
| `-r, --count <n>` | ✅ | `1..100000` (`kCpuBandwidthMaxMeasurements`); default `3`. Work plan further requires `count * active targets * 3 <= 100000` (`measurement-limit-exceeded`). Cyclic Latin-square order rotates targets (`loop % num_targets`) and operations (`loop % 3`) |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); generated once when omitted and shared across sweep runs |
| `-u, --non-cacheable` | ✅ | Best-effort `madvise(MADV_RANDOM)` allocation hint |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-1 stdout JSON; empty disables direct JSON (invalid for sweeps); any other non-empty token is an atomic file checkpointed every `K=max(1,ceil(count/8))` completed loops and at terminal |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `buffer-size`, `cache-size`, `threads`; cannot combine with matching direct flag; preflights all combinations before run `0` |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`); default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints dedicated `-B` help to stdout and exits `0` after syntactic/whitelist/value checks (including with `--output -`) |
| All others (latency/pattern/TLB/core2core/GPU/LLM modifiers) | ❌ | Rejected by the standalone 12-option whitelist (`Unsupported option '<token>': ...`) |

### CPU Latency Mode

CPU latency (`-L` / `--cpu-latency`, schema 1, `cpu-latency-v1-arm64-calibrated-seeded-balanced`) uses an exact
**16-option whitelist** (`kCpuLatencyOptionSpecs`). Active targets appear in canonical order
`("l1", "l2", "custom", "main_memory")` regardless of CLI flag order.

| Option | Compatible | Notes |
|--------|------------|-------|
| `-L, --cpu-latency` | ✅ primary | Primary mode selector (single occurrence) |
| `-b, --buffer-size <MB>` | ✅ | Default `512` (`0..9007199254740991`); `0` omits `main_memory` (requires at least one cache target to remain active; rejected with `--compare-locality`). Strict `memory_budget` preflight without silent truncation |
| `-k, --cache-size <KB>` | ✅ | `16..1048576` KB replaces auto L1/L2 detection with `custom`; `0` omits all cache targets (`--buffer-size 0 --cache-size 0` is rejected) |
| `-i, --iterations <n>` | ✅ | `1..1000000000` fixed complete chain cycles (`access_count = cycles * node_count <= 4,000,000,000`, so `max_cycles = floor(4,000,000,000 / node_count)`); omission enables excluded calibration toward 250 ms (`[0.100 s, 0.300 s]`, max 2 corrections, floored at `min(16, max_cycles)` cycles and `16,384` initial pilot accesses) |
| `-r, --count <n>` | ✅ | `1..100000` (`kCpuLatencyMaxMeasurements`); default `3`. Work plan further requires `count * active targets <= 100000` (`measurement-limit-exceeded`). Cyclic target rotation balances when `loop_count % num_targets == 0` |
| `-n, --latency-samples <n>` | ✅ | `0..2147483647` (`0..INT_MAX`); default `1000`. `0` disables sample windows; positive values run a separate continuous sample pass (`effective = min(requested, access_count)`) |
| `-s, --latency-stride-bytes <B>` | ✅ | `8..4294967295` (`8..UINT32_MAX`), 8-byte aligned (`% 8 == 0`); default `256`. Active targets and locality windows require `>= 2` pointer nodes (`target_bytes / stride >= 2`); `--compare-locality` requires `<= 8192` |
| `-m, --latency-chain-mode <mode>` | ✅ | `auto` (default), `global-random`, `random-box`, `same-random-in-box`, `diff-random-in-box`. `auto` resolves to `global-random` when locality is `0`, else `random-box` |
| `-l, --latency-tlb-locality-kb <KB>` | ✅ | `0..9007199254740991` (`0..2^53 - 1`); default `1024`. Locality-using modes require `tlb_locality_kb * 1024` to be `> 0`, non-overflowing, an exact multiple of `page_size_bytes`, and `>= 2 * stride_bytes`; explicit `global-random` ignores this value |
| `--compare-locality` | ✅ | Explicit opt-in; runs 3 paired 16 KiB `random-box` vs `global-random` rounds per loop before target measurements. Requires `--buffer-size > 0`, `--latency-stride-bytes <= 8192`, and `16384 % page_size_bytes == 0` |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); generated once when omitted and shared across sweep runs |
| `-u, --non-cacheable` | ✅ | Best-effort `madvise(MADV_RANDOM)` allocation hint |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-1 stdout JSON; empty disables direct JSON (invalid for sweeps); any other non-empty token is an atomic file checkpointed every `K=max(1,ceil(count/8))` completed loops and at terminal |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, `latency-chain-mode`; cannot combine with matching direct flag; preflights all combinations before run `0` |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`); default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints dedicated `-L` help to stdout and exits `0` after syntactic/whitelist/value checks (including with `--output -`) |
| `--threads` and all other modifiers | ❌ | Rejected by the standalone 16-option whitelist (`Unsupported option '<token>': ...`) |

### Patterns Mode

Patterns mode (`-P` / `--patterns`, schema 1, `patterns-v1-arm64-phase-calibrated-seeded-balanced`) uses an exact
**11-option whitelist** (`kPatternsOptionSpecs`).

| Option | Compatible | Notes |
|--------|------------|-------|
| `-P, --patterns` | ✅ primary | Primary mode selector (single occurrence) |
| `-b, --buffer-size <MB>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`), default `512` (**`0` is rejected**). Oversized buffers are rejected at strict `memory_budget` preflight (`memory-budget-exceeded`) without silent capping. When `buffer_bytes < 2 MiB + 32 B`, `strided_2mb` is `status: "skipped"` (`buffer-too-small-for-stride-transition`) |
| `-t, --threads <n>` | ✅ | `1..4294967295` (`1..UINT32_MAX`); omitted uses detected logical CPU cores. `requested_workers` is preserved while `effective_workers` is clamped per pattern (`min(requested, available, max_aligned)` plus `>= 2` strided accesses/worker for strided patterns) |
| `-i, --iterations <n>` | ✅ | `1..1000000000` fixed pass count per operation; omission enables excluded duration calibration toward 150 ms (`[0.100 s, 0.250 s]`, max 2 adjustments) |
| `-r, --count <n>` | ✅ | `1..100000` (`kPatternMaxMeasurements`); default `3`. Work plan further requires `count * active patterns * 3 <= 100000` (`measurement-limit-exceeded`). Two-axis cyclic Latin-square order rotates active patterns (`loop % active_patterns.size()`) and operations (`loop % 3`) |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); derives domain-separated `src`, `random`, and `pre_op_sentinel` seeds; generated once when omitted and shared across sweep runs |
| `-u, --non-cacheable` | ✅ | Best-effort `madvise(MADV_RANDOM)` allocation hint |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-1 stdout JSON; empty disables direct JSON (invalid for sweeps); any other non-empty token is an atomic file checkpointed every `K=max(1,ceil(count/8))` completed loops and at terminal |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `buffer-size` (`1..2^53 - 1`), `threads` (`1..UINT32_MAX`); cannot combine with matching direct flag; preflights all generated combinations before run `0` |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`); default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints dedicated `-P` help (`print_patterns_help`) to stdout and exits `0` after syntactic/whitelist/value checks (including with `--output -`) |
| All others (cache/latency/TLB/core2core/GPU/LLM modifiers) | ❌ | Rejected by the standalone 11-option whitelist (`Unsupported option '<token>': ...`) |

### TLB Analysis Mode

TLB analysis (`-T` / `--analyze-tlb`, schema 5, `tlb-analysis-v5-arm64-paired-seeded-audited`) uses an exact
**9-option whitelist** (`kTlbOptionSpecs`).

| Option | Compatible | Notes |
|--------|------------|-------|
| `-T, --analyze-tlb` | ✅ primary | Primary mode selector (single occurrence) |
| `-D, --tlb-density <low\|medium\|high>` | ✅ | Exact lowercase `low` (`quick`: up to 15 base points, no refinement, 7–12 rounds, 5 ms target), `medium` (`standard`, default: up to 15 base points + optional refinement, 10–20 rounds, 10 ms target), or `high` (`exhaustive`: up to 29 base points + optional refinement, 15–30 rounds, 20 ms target) |
| `-s, --latency-stride-bytes <bytes>` | ✅ | Positive, 8-byte aligned (`% 8 == 0`), and `<= page_size_bytes` (`16384` B on Apple Silicon); default `256`; exact page-size divisibility is not required (spread builder rounds spacing up to a 64-byte cache-line multiple) |
| `-m, --latency-chain-mode <mode>` | ✅ | `auto` (default), `random-box`, `same-random-in-box`, `diff-random-in-box` (aliases accepted); `global-random` is rejected (`error_analyze_tlb_global_random_unsupported`) |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); generated once when omitted and shared across all runs in a sweep |
| `-o, --output <target>` | ✅ | Exact `-` emits one final schema-5 document (or schema-1 sweep envelope) on stdout; empty disables direct JSON (invalid for sweeps); every other non-empty token (including `./-` and `-G`) is an atomic file checkpointed at completed pass boundaries (`base`, non-empty `refinement`/`validation`) and command terminal |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `latency-stride-bytes`, `latency-chain-mode`, `tlb-density`; cannot be combined with the matching direct flag; all combinations preflight-validated against page size and `global-random` before run `0` |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`); default `16`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints dedicated `-T` help (`print_tlb_analysis_help`) to stdout and exits `0` after syntactic/whitelist/duplicate/value checks, before semantic validation, OS queries, timer creation, seed generation, or output-session setup (including with `--output -`) |
| All others (`-b`, `-k`, `-t`, `-i`, `-r`, `-n`, `-l`, `-u`, `--compare-locality`, core-to-core/GPU/LLM modifiers) | ❌ | Rejected by the standalone 9-option whitelist (`Unsupported option '<token>': ...`) |

### Core-to-Core Analysis Mode

Core-to-core analysis (`-C` / `--analyze-core2core`, schema 3, `core2core-v4-arm64-calibrated-balanced-128b-audited`)
uses an exact **7-option whitelist** (`kCoreToCoreOptionSpecs`).

| Option | Compatible | Notes |
|--------|------------|-------|
| `-C, --analyze-core2core` | ✅ primary | Primary mode selector (single occurrence) |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-3 JSON (or schema-1 sweep envelope) on stdout; empty disables direct JSON (invalid for sweeps); every other non-empty value is a file (including `./-` and `-G`) with bounded atomic checkpoints every `K=max(1,ceil(count/8))` completed loops and at command terminal |
| `-r, --count <n>` | ✅ | Positive integer (`1..2147483647`, `1..INT_MAX`); default `3`. Cyclic Latin-square scenario order rotates across loops and the scenario headline is the loop median P50 |
| `-n, --latency-samples <n>` | ✅ | Non-negative integer (`0..2147483647`, `0..INT_MAX`); default `1000`. `0` disables sample windows; positive values run separate 1 ms auto-calibrated sample windows per scenario/loop (2,000-round-trip minimum) and do not define the continuous headline |
| `-S, --sweep <key=a,b>` | ✅ | Requires non-empty `--output`; supported keys: `count` (`1..INT_MAX`), `latency-samples` (`0..INT_MAX`); cannot be combined with the matching direct option |
| `-X, --sweep-max-runs <n>` | ✅ | `1..2147483647` (`1..INT_MAX`); default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints general help to stdout and exits `0` after syntactic/whitelist/duplicate/value checks, without running core-to-core analysis or opening output sessions (including with `--output -`) |
| All others | ❌ | Rejected by the standalone 7-option whitelist (`Unsupported option '<token>': ...`) |

### GPU Bandwidth Mode

GPU bandwidth (`-G` / `--gpu-bandwidth`, schema 2, `gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited`)
uses an exact **7-option whitelist** (`kGpuOptionSpecs`) and has no sweep support.

| Option | Compatible | Notes |
|--------|------------|-------|
| `-G, --gpu-bandwidth` | ✅ primary | Primary mode selector (single occurrence) |
| `-b, --buffer-size <MB>` | ✅ | Default `512` MB per private buffer (`1,048,576` B/MB); hard minimum `64` MB; LP64-safe `[0, ULONG_MAX]` parsing before enforcing the 64 MB minimum and checked MB→bytes overflow. Requested size is never silently reduced |
| `-i, --iterations <n>` | ✅ | Positive exact full-buffer pass/dispatch count. Omission calibrates each operation toward 150 ms (`[0.100 s, 0.250 s]`); explicit values must fit both 16,384 dispatches and 64 GiB exact payload, with copy 2× defining the strict shared CLI ceiling (`min(16384, floor(64 GiB / (2 * buffer_bytes)))`) |
| `-r, --count <n>` | ✅ | `1..33333` (`Constants::GPU_MAX_LOOP_COUNT`: three measurements per loop under the 100,000-measurement guardrail); default `3`; order rotates read/write/copy and balances only in complete multiples of three |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); generated once when omitted; domain-separated operation seeds are recorded |
| `-o, --output <target>` | ✅ | Exact `-` emits one final schema-2 document on stdout; empty disables direct JSON; `./-`, `-G`, and every other non-empty value are files with bounded atomic checkpoints every `K=max(1,ceil(count/8))` completed loops plus one post-release command-terminal snapshot (`checkpoint_lifecycle`) |
| `-h, --help` | ✅ | Prints dedicated GPU-mode help to stdout and exits `0` without Metal work (including with `--output -`) |
| `--sweep`, `--sweep-max-runs` | ❌ | No GPU sweep support in schema 2 |
| `--threads`, cache/latency/pattern/TLB/core-to-core/LLM modifiers | ❌ | Outside the standalone 7-option whitelist |

GPU config validation (including the 64 MB minimum, checked MB→bytes overflow, explicit iteration ceiling, and strict
number parsing) happens before Metal initialization and does not write result JSON. After valid parsing, initialized
backend/capability and compilation/allocation/work-plan failures are status-bearing GPU schema-2 results when a
non-empty `--output` target enables JSON; a backend-factory failure before result initialization leaves stdout empty.
Grid geometry is not a CLI parameter: schema 2 uses the frozen 8,192-threadgroup maximum and records both that maximum and
the resolved grid in each work plan.

### LLM Memory Mode

LLM memory (`-M` / `--llm-memory`, schema 2, `llm-memory-v2-<backend>-<phase>-<layout>`) uses an exact
**23-option whitelist** (`kLlmOptionSpecs`). The five common model options must occur once; every optional single-value
flag and the mode or help selector may occur at most once, while `-S`/`--sweep` may be repeated once per distinct sweep
key.

Backend defaults to `cpu`; Metal is selected with `--llm-memory-backend metal`. Both backends support `decode` and
`prefill` with either `contiguous` or `paged` KV layout, for eight active backend/phase/layout profiles (the four Metal
profiles are runtime-capability-gated and never fall back to CPU). Phase defaults to `decode`: decode requires
`--context-tokens` (unless supplied via `--sweep context-tokens=...`); prefill requires `--prompt-tokens P` (unless
supplied via `--sweep prompt-tokens=...`) and `--attention-query-tile-tokens Q` (unless supplied via
`--sweep attention-query-tile-tokens=...`), with `P >= 1` and `1 <= Q <= P`. Cross-phase geometry (direct or swept) is
rejected. `--kv-layout` defaults to `contiguous`: paged layout requires `--kv-block-tokens <G>` (unless supplied via
`--sweep kv-block-tokens=...`), while contiguous layout rejects both. `G` must be a positive power of two no greater
than `UINT32_MAX` and may exceed the active phase length. Combining a direct flag and `--sweep` for the same parameter
is rejected. All cross-option rules are order-independent.

Every serialized integer configuration field (and `--sweep-max-runs` when `--sweep` is active) must not exceed the
IEEE-754 exact safe integer ceiling `2^53 - 1` (`9,007,199,254,740,991`; `reason_code=json-integer-out-of-range`), and
`--count` is further bounded by `floor((2^53 - 1) / 3)` (`3,002,399,751,580,330`).

| Option | Compatible | Notes |
|--------|------------|-------|
| `-M, --llm-memory` | ✅ primary | Primary mode selector (single occurrence) |
| `--llm-memory-backend <cpu\|metal>` | ✅ | Default `cpu`. Both backends support decode/prefill with contiguous or paged KV. Metal performs no CPU fallback, reports capability absence as terminal `unsupported`, and reports runtime compiler/pipeline/resource/task failure as terminal `failed`/`invalid` evidence |
| `--weight-size-mb <MiB>` | ✅ required | Positive active weight size (`1..2^53 - 1`); checked MiB-to-byte conversion |
| `--layers <n>` | ✅ required | Positive layer count (`1..2^53 - 1`) |
| `--query-heads <n>` | ✅ required | Positive (`1..2^53 - 1`); must be `>= kv-heads` and evenly divisible by `kv-heads`. Defines theoretical attention context; no attention computation is executed |
| `--kv-heads <n>` | ✅ required | Positive physical KV-head count (`1..2^53 - 1`) |
| `--head-dim <n>` | ✅ required | Positive K/V head-vector element count (`1..2^53 - 1`) |
| `--phase <decode\|prefill>` | ✅ | Default `decode`; selects a versioned work-unit contract |
| `--context-tokens <n>` | ✅ decode only | Positive fixed visible context (`1..2^53 - 1`) including the current synthetic token; required for decode unless supplied via `--sweep context-tokens=...`; cannot be combined with `--sweep context-tokens=...` |
| `--prompt-tokens <P>` | ✅ prefill only | Positive full-prompt length (`1..2^53 - 1`); no default; required for prefill unless supplied via `--sweep prompt-tokens=...`; cannot be combined with `--sweep prompt-tokens=...` |
| `--attention-query-tile-tokens <Q>` | ✅ prefill only | Required with prefill unless supplied via `--sweep attention-query-tile-tokens=...`; `1 <= Q <= P` (`<= 2^53 - 1`), with no default; cannot be combined with `--sweep attention-query-tile-tokens=...`. Controls executed synthetic prefix rereads, not inference-kernel tiling |
| `--kv-element-bytes <1\|2\|4>` | ✅ | Default `2`; every other width is rejected |
| `--batch-size <n>` | ✅ | Positive (`1..2^53 - 1`); default `1` |
| `--kv-layout <contiguous\|paged>` | ✅ | Default `contiguous`; both layouts are executable for decode and prefill on CPU and Metal |
| `--kv-block-tokens <G>` | ✅ paged only | Required with paged unless supplied via `--sweep kv-block-tokens=...`; cannot be combined with `--sweep kv-block-tokens=...`; contiguous rejects both. Positive power of two `<= UINT32_MAX`; may exceed the active phase length |
| `-t, --threads <n>` | ✅ CPU only | Positive requested workers (`1..2^53 - 1`); omission uses detected workers. Metal rejects the option and does not perform worker detection; worker/QoS evidence is null with applicability false |
| `-i, --iterations <n>` | ✅ | Positive exact work units per scenario; omission selects excluded per-scenario calibration toward 150 ms (`[0.100 s, 0.250 s]`, 8 MiB pilot floor when guardrails permit). CPU fits `1,000,000,000` work units and `64 GiB` task-accounted bytes; Metal additionally caps one dispatch at `65,536` work units. Metal prefill caps lane-local serial range-helper visits at `1,048,576` per task (including `T*L` for paged `weights_only`); paged Metal profiles also enforce semantic-lookup (`268,435,456`/task), owner-ordinal (`65,536`/threadgroup), threadgroup (`8,192`), and per-visit vector-iteration (`1,048,576`) caps |
| `-r, --count <n>` | ✅ | Positive cyclic loop count (`1..floor((2^53 - 1) / 3) = 3,002,399,751,580,330`); default `3` |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); a nonzero seed is generated once when omitted and shared across all runs in a sweep |
| `-o, --output <target>` | ✅ | Empty disables JSON for direct commands (invalid for `--sweep`); exact `-` emits one final schema-2 document (or one final schema-1 sweep envelope with `--sweep`); `./-`, flag-shaped values, and every other non-empty non-sentinel value are atomic file targets. A non-empty direct target or any sweep nested run adds conservative JSON output peak to memory admission |
| `-S, --sweep <key=a,b>` | ✅ | Repeatable Cartesian sweep over distinct keys: `context-tokens` (decode), `prompt-tokens` and `attention-query-tile-tokens` (prefill), and `kv-block-tokens` (paged KV). Cannot be combined with matching direct flag; requires non-empty `--output`; every generated combination is preflight-validated before execution |
| `-X, --sweep-max-runs <n>` | ✅ | Positive generated-run limit; default `256`. When `--sweep` is active, must also be `<= 2^53 - 1` (`json-integer-out-of-range`). Accepted without `--sweep` (any positive `size_t`, without enforcing `2^53 - 1`) with no effect |
| `-h, --help` | ✅ | Prints dedicated `-M` help to stdout and exits `0` before enforcing required inputs or resolving worker/seed/session/QoS state; malformed, unknown, or duplicate tokens still fail |
| `--non-cacheable` and all buffer/cache/latency/TLB/pattern/core-to-core/GPU modifiers | ❌ | Outside the standalone 23-option whitelist (`Unsupported option '<token>': ...`) |

Preflight rejects checked weight/KV geometry that overflows or makes even one scenario work unit exceed the 64 GiB
task-accounted-byte ceiling (paged KV includes timed block-table lookup traffic in task-accounted bytes while keeping
model-only bytes in throughput). Theoretical prefill causal-pair, attention-pair, and FMA count overflow produces JSON
`null` with reason `arithmetic-overflow` and does not by itself reject an otherwise valid workload.
See [API output checkpoints](API.md#checkpoints-and-final-snapshots) for the full checkpoint persistence contract.

## Sweep Compatibility

### Sweep Keys by Mode

`--sweep` runs a Cartesian product over one or more parameter lists and emits the shared schema-1 sweep envelope
(`configuration.mode: "sweep"`, `configuration.sweep_schema_version: 1`) with per-run payloads under `runs[].result`
retaining each mode's native schema version.

| Base mode | Supported sweep keys | Not supported |
|-----------|----------------------|---------------|
| `--cpu-bandwidth` (`-B`) | `buffer-size`, `cache-size`, `threads` | latency keys, `tlb-density`, `count`, `latency-samples`, LLM sweep keys |
| `--cpu-latency` (`-L`) | `buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, `latency-chain-mode` | `threads`, `tlb-density`, `count`, `latency-samples`, LLM sweep keys |
| `--patterns` (`-P`) | `buffer-size`, `threads` | `cache-size`, latency keys, `tlb-density`, `count`, `latency-samples`, LLM sweep keys |
| `--analyze-tlb` (`-T`) | `latency-stride-bytes`, `latency-chain-mode`, `tlb-density` | `buffer-size`, `cache-size`, `threads`, `latency-tlb-locality-kb`, `count`, `latency-samples`, LLM sweep keys |
| `--analyze-core2core` (`-C`) | `count`, `latency-samples` | `buffer-size`, `cache-size`, `threads`, latency chain/locality/stride keys, `tlb-density`, LLM sweep keys |
| `--gpu-bandwidth` (`-G`) | none | GPU schema 2 rejects all `--sweep` keys and `--sweep-max-runs` |
| `--llm-memory` (`-M`) | `context-tokens` (decode), `prompt-tokens` and `attention-query-tile-tokens` (prefill), `kv-block-tokens` (paged KV); applicable keys combine in Cartesian products | All other sweep keys and non-applicable phase/layout keys; combining a direct flag and `--sweep` for the same parameter is rejected |

### Sweep Rules and Preflight Constraints

- **Required non-empty output**: `--sweep` always requires a non-empty `--output <target>`; an empty value is
  missing/invalid. Exact `-` emits one final combined JSON envelope to stdout; every other non-empty target is an
  atomically checkpointed file (including `./-` and flag-shaped names such as `-G`).
- **List syntax**: Comma-separated sweep value lists (`<key=v1,v2,...>`) reject empty leading, middle, and trailing items.
- **Generated-run cap (`--sweep-max-runs`)**: Default is `16` with `--analyze-tlb` and `256` otherwise. Upper bounds are
  `2^53 - 1` (`9,007,199,254,740,991`) in `-B`, `-L`, `-P`, `-T`, and active `-M --sweep` (`json-integer-out-of-range`
  for LLM), and `INT_MAX` (`2,147,483,647`) in `-C`. Accepted without `--sweep` with no effect (in direct `-M` without
  `--sweep`, any positive `size_t` is accepted without enforcing `2^53 - 1`). Rejected by `-G`.
- **Unique keys & direct-option conflicts**: Each sweep parameter key may appear at most once across all sweep-capable
  modes (`sweep parameter specified more than once: <key>`). Combining a direct flag and `--sweep` for the same parameter
  is uniformly rejected across all six sweep-capable modes (`Cannot specify both --<opt> and --sweep <key>`).
- **Full preflight before run `0`**: Direct options outside `--sweep` serve as fixed values for every generated run, the
  resolved command seed is shared across all runs, and every generated combination is preflight-validated before run `0`
  starts (including target omission, memory budget, `--compare-locality`/locality-window compatibility in `-B`/`-L`,
  page-size/non-`global-random` rules in `-T`, and `1 <= Q <= P`, power-of-two `G <= UINT32_MAX`, `2^53 - 1` safe
  integer bounds, and scenario work/guardrail limits in `-M`).
- **Checkpointing & completion predicates**: Real-file sweeps checkpoint atomically after each attempted run without
  intra-run loop snapshots; stdout sweeps perform logical checkpoint transitions as lazy no-ops and emit one final
  envelope. `attempted_runs` equals stored `runs[]` entries; any partial, interrupted, unsupported, or failed attempt
  stops further runs without incrementing `completed_runs`. Completion requires mode-specific valid nested results
  (`schema_version: 1` for `-B`/`-L`/`-P` with `configuration.output_file: ""` and scheduled measurements `measured`;
  `schema_version: 5` for `-T`; `schema_version: 3` for `-C`; `schema_version: 2` for `-M` with all planned
  measurements `measured`; plus `status: "complete"`, `results_complete: true`, and `run_accepted: true`). The
  authoritative schema-1 sweep acceptance predicate is `status == "complete" && conclusions_valid == true` (producers
  maintain `completed_runs == planned_runs`).

## Validation Rules and Constraints

### CLI Syntax, Inline Values, and Arity

- **Shared descriptor parser (`cli_parser.cpp`)**: All seven primary modes share `parse_cli_options` over declarative
  `CliOptionSpec` tables.
- **Long vs. short forms**: Long options require two dashes (`--`); short options are exactly one character and cannot
  be bundled. Value-taking long options accept both space-separated (`--buffer-size 512`, `--output -`) and inline
  (`--buffer-size=512`, `--output=-`, `--output=`, `--sweep=buffer-size=128,256`) syntax across all seven modes.
- **Rejected inline and legacy forms**: Passing an inline value to a boolean or primary-mode flag (such as
  `--cpu-bandwidth=1`, `--cpu-latency=1`, `--compare-locality=1`, or `--help=1`) is rejected
  (`Option --... does not take a value`). Legacy single-dash long names (`-buffersize`) and single-dash inline forms
  (`-b=512`) are rejected as unknown/unsupported options.
- **Single-occurrence arity**: Every option except `-S`/`--sweep` — including primary mode selectors (`-B`, `-L`, `-P`,
  `-T`, `-C`, `-G`, `-M`), boolean flags (`--compare-locality`, `-u`, `-h`), and all single-value options — may appear at
  most once across all seven modes. Only `-S`/`--sweep` is repeatable (once per distinct key).
- **Mode pre-scan opaque value skipping (`mode_selector.cpp`)**: The primary-mode pre-scan skips one opaque following
  value token for every known space-separated value-taking option across all seven modes (`is_known_cli_value_option`),
  so flag-shaped values such as `--cpu-bandwidth --buffer-size -G`, `--output -G`, or `--cpu-latency --sweep -T` route to
  the active mode rather than triggering a false primary-mode conflict; `--mode=value` routes to that mode for a clean
  unexpected-value diagnostic.
- **Concise diagnostics**: All seven mode parsers emit concise single-line `Error: ...` diagnostics on `stderr` without
  dumping full usage text, and explicitly name disallowed options (`Unsupported option '<token>': ...`).
- **Uniform `-h`/`--help` behavior**: Accepted standalone and in all seven modes. Syntactic, whitelist, duplicate,
  missing-value, and value-parse validation runs first (so `--help --unknown`, `-h --help`, and `--help --iterations`
  fail); once valid, help is printed to stdout and exits `0` before required-option checks, semantic validation, OS
  queries, timer creation, seed generation, or output-session setup (including `--output - --help` and `--help --output -`).

### Numeric Parsing and Safe-Integer Bounds

- **Complete decimal tokens**: Numeric values must be complete base-10 tokens without leading/trailing whitespace, a
  leading `+`, trailing characters, or overflow.
- **Sign rejection**: Unsigned `--seed` tokens and standalone `-B`, `-L`, `-P`, and `-M` numeric options reject either
  sign (`+` or `-`).
- **IEEE-754 JSON safe-integer bound**: Serialized `-M` integer configuration fields (and `--sweep-max-runs` when
  `--sweep` is active) must not exceed `2^53 - 1` (`9,007,199,254,740,991`; `reason_code=json-integer-out-of-range`), and
  `-M --count` is bounded by `floor((2^53 - 1) / 3)` (`3,002,399,751,580,330`). `-B`/`-L`/`-P` `--buffer-size` and
  `-B`/`-L`/`-P`/`-T` `--sweep-max-runs` also enforce `<= 2^53 - 1`.
- **`--count` overflow diagnostics**: Outside `-M`, a `--count` value above the mode's upper bound fails during parsing
  with `Invalid value for <option>: <value> (must be between 1 and <max>)` (`<option>` is `--count`, except `-G` names
  the spelling typed, `-r` or `--count`); `-M` reports `reason_code=json-integer-out-of-range`.

### Target Omission, Locality, and Memory-Budget Constraints

- **Zero-disabling semantics (`-B` and `-L`)**: `--buffer-size 0` omits `main_memory`; `--cache-size 0` omits cache
  targets (`l1`/`l2`/`custom`); `--buffer-size 0 --cache-size 0` is rejected because at least one target must remain
  active.
- **Latency stride & locality (`-L` and `-T`)**: `--latency-stride-bytes` must be `> 0` and 8-byte aligned (`% 8 == 0`).
  In `-L`, every active target and any active locality window must retain `>= 2` stride-spaced pointer nodes, and
  locality-using chain modes require `--latency-tlb-locality-kb * 1024` to be `> 0`, non-overflowing, and an exact
  multiple of `page_size_bytes` (explicit `global-random` ignores `--latency-tlb-locality-kb`). In `-T`, stride must not
  exceed `page_size_bytes` (`16384` B on Apple Silicon), without requiring page-size divisibility.
- **Strict memory-budget admission (no silent truncation)**:
  - `-B`, `-L`, `-P`: `known_owned_peak_bytes <= floor(0.80 * available_memory_bytes)` (or `2048 MiB` fallback when
    available memory is `0`); oversized requests fail with `memory-budget-exceeded`. `-P` additionally charges
    `index_structure_bytes = 2 * selected_random * sizeof(size_t)` for random worker indices and the sorted validation copy.
  - `-G`: Each buffer must fit `MTLDevice.maxBufferLength`, and `2 * buffer + 4096` auxiliary bytes must fit
    `floor(0.80 * available_memory_bytes)` (or `2048 MiB` fallback). `recommendedMaxWorkingSetSize` is advisory only.
  - `-T`: Selects the largest of `1024/512/256 MiB` whose `buffer + 1 MiB + 256 B * (buffer / page_size)` fits
    `min(30% available, available - 1024 MiB)` (or `available / 2` when `<= 1024 MiB`, `384 MiB` fallback).
  - `-M`: Admits page-rounded full-size weight and physical K/V mappings, block table, descriptors, retained
    planner/transient storage, checksum storage, orchestration storage, and conservative JSON output peak when JSON is
    enabled.

### Compatibility and Incompatibility Cases

| Pair / Case | Result & Reason |
|-------------|-----------------|
| Any two primary mode flags (e.g., `-B` + `-L`, `-G` + `-B`, `-B` + `-P`) | ❌ Primary modes are mutually exclusive |
| `--cpu-bandwidth --buffer-size 0 --cache-size 0` | ❌ At least one bandwidth target must remain enabled |
| `--cpu-bandwidth` + latency/pattern/TLB/core2core/GPU/LLM modifiers | ❌ Outside the standalone 12-option whitelist (`Unsupported option ...`) |
| `--cpu-latency --buffer-size 0 --cache-size 0` | ❌ At least one latency target must remain enabled |
| `--cpu-latency` + `--threads` | ❌ Latency tests are single-threaded; outside the 16-option whitelist (`Unsupported option ...`) |
| `--cpu-latency --compare-locality` with `--buffer-size 0`, `--latency-stride-bytes > 8192`, or `16384 % page_size_bytes != 0` | ❌ Paired locality comparison requires main memory (`--buffer-size > 0`), stride `<= 8192` bytes, and page-aligned 16 KiB window |
| `--cpu-latency` with box chain mode (`random-box`, `same-random-in-box`, `diff-random-in-box`) and `--latency-tlb-locality-kb 0` | ❌ Box chain modes require a positive page-multiple `--latency-tlb-locality-kb` |
| Removed pre-split combined-mode and subset flags (`--benchmark`, `-W`, `--only-bandwidth`, `--only-latency`) | ❌ Rejected as unknown (`Unknown option: ...`) or unsupported (`Unsupported option ...`); use `-B` or `-L` |
| `--patterns --buffer-size 0` | ❌ Patterns mode requires `--buffer-size >= 1` (`0` is rejected) |
| `--patterns` + `--cache-size` or any option outside its 11-option whitelist | ❌ Outside the standalone 11-option whitelist (`Unsupported option ...`) |
| `--tlb-density` without `--analyze-tlb` | ❌ TLB density is parsed only by standalone `-T` |
| `--analyze-tlb --latency-chain-mode global-random` (or `--sweep latency-chain-mode=global-random`) | ❌ Rejected (`error_analyze_tlb_global_random_unsupported`) |
| `--gpu-bandwidth` + `--sweep`, `--sweep-max-runs`, `--threads`, or any option outside its 7-option whitelist | ❌ Outside the standalone 7-option whitelist; GPU schema 2 has no sweep support |
| `--gpu-bandwidth --buffer-size < 64` | ❌ Hard minimum is `64` MB per private buffer |
| `--llm-memory` + `--non-cacheable` or any option outside its 23-option whitelist | ❌ Outside the standalone 23-option whitelist (`Unsupported option ...`) |
| `--llm-memory --kv-layout paged` without `--kv-block-tokens` or `--sweep kv-block-tokens=...` | ❌ Paged KV requires an explicit positive power-of-two block size `<= UINT32_MAX` |
| `--llm-memory --kv-layout contiguous` with `--kv-block-tokens <G>` or `--sweep kv-block-tokens=...` | ❌ Block size has no meaning for contiguous KV and is rejected |
| `--llm-memory --phase decode` with prefill geometry (direct or swept), or prefill with `--context-tokens` (direct or swept) | ❌ Phase-specific geometry is not interchangeable |
| `--llm-memory --llm-memory-backend metal --threads <n>` | ❌ Metal has no CPU-worker contract and rejects explicit threads |
| `--llm-memory --sweep` with `--sweep-max-runs > 2^53 - 1` (`9,007,199,254,740,991`) | ❌ Exceeds IEEE-754 exact safe integer range (`json-integer-out-of-range`) |
| `--llm-memory` valid Metal/CPU profiles (`--llm-memory-backend metal` or `cpu` with `decode` or `prefill` and `contiguous` or `paged`) | ✅ All eight backend/phase/layout profiles are active when required phase/layout geometry is valid |
| Direct option + `--sweep` for the same parameter (all 6 sweep-capable modes) | ❌ Conflicting direct and sweep specification (`Cannot specify both --<opt> and --sweep <key>`) |
| `--sweep` without `--output`, or with an empty output value | ❌ Sweep mode requires a non-empty combined JSON output target |
| `--sweep` generated runs > `--sweep-max-runs`, or duplicate `--sweep` key, or empty comma item | ❌ Rejected before run `0` |
| Inline value on boolean/mode flag (`--cpu-bandwidth=1`, `--compare-locality=1`, `--help=1`) or single-dash inline value (`-b=512`) | ❌ Boolean/mode flags do not take a value (`Option --... does not take a value`); single-dash inline forms are rejected |
| Duplicated single-occurrence flag (including `-B`, `-L`, `-P`, `-T`, `-C`, `-G`, `-M`, `--compare-locality`, `-u`, `-h`) | ❌ Single-occurrence options may appear at most once across all seven modes |
| Modifier option(s) without a primary mode flag (e.g., `--seed 42`, `--threads 1`, `--buffer-size 512`) | ❌ Primary mode required (bare `memory_benchmark` with no arguments prints help) |

### No Arguments vs. No Mode Flag

Running `memory_benchmark` with **no arguments** (`argc <= 1`) prints general help to stdout and exits `0`.

Running with one or more modifier options but **no primary mode flag** (`--cpu-bandwidth`, `--cpu-latency`, `--patterns`,
`--analyze-tlb`, `--analyze-core2core`, `--gpu-bandwidth`, or `--llm-memory`) — and without `-h`/`--help` — fails
with `EXIT_FAILURE`, empty stdout, and a centralized error on stderr (`--seed requires --cpu-bandwidth, --cpu-latency,
--patterns, --analyze-tlb, --gpu-bandwidth, or --llm-memory`, or `A primary mode option is required (--cpu-bandwidth,
--cpu-latency, --patterns, --analyze-tlb, --analyze-core2core, --gpu-bandwidth, or --llm-memory)`). Syntactic parser
errors (unknown options, duplicates, missing/unexpected values, malformed numbers) still fail first during parsing
against `kGeneralOptionSpecs`: mode-only flags such as `--tlb-density`, `--compare-locality`, and LLM-specific geometry
options are unknown unless their owning primary mode flag selects that mode's standalone parser.
