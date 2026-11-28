# Parameter Compatibility Matrix

Applies to the current repository implementation.

Runtime platform: macOS 26 or later on Apple Silicon (ARM64).

## All Flags

| Short alias | Long option | Value | Description |
|-------------|-------------|-------|-------------|
| `-B` | `--cpu-bandwidth` | — | Run the standalone audited CPU memory bandwidth benchmark |
| `-L` | `--cpu-latency` | — | Run the standalone audited CPU pointer-chasing latency benchmark |
| `-P` | `--patterns` | — | Run the standalone audited CPU access-pattern benchmark |
| `-T` | `--analyze-tlb` | — | Run standalone audited TLB analysis (schema 5) |
| `-C` | `--analyze-core2core` | — | Run standalone audited two-thread acquire/release token-protocol handoff analysis (schema 3) |
| `-G` | `--gpu-bandwidth` | — | Run standalone audited Metal GPU memory bandwidth (schema 2) |
| `-M` | `--llm-memory` | — | Run the standalone CPU/Metal synthetic LLM memory profile |
| — | `--llm-memory-backend` | `cpu\|metal` | LLM execution backend; default `cpu`; CPU and capability-gated Metal support decode/prefill with contiguous or paged KV |
| — | `--weight-size-mb` | `<MiB>` | Required positive active weight size for LLM-memory mode |
| — | `--layers` | `<count>` | Required positive LLM layer count |
| — | `--query-heads` | `<count>` | Required positive query-head count; at least the KV-head count and divisible by it; defines theoretical attention context |
| — | `--kv-heads` | `<count>` | Required positive physical KV-head count |
| — | `--head-dim` | `<count>` | Required positive K/V head-vector element count |
| — | `--kv-element-bytes` | `1\|2\|4` | LLM KV element width; default `2` |
| — | `--phase` | `decode\|prefill` | LLM phase; default `decode` |
| — | `--context-tokens` | `<count>` | Required only for decode; fixed visible context including the current synthetic token |
| — | `--prompt-tokens` | `<P>` | Required only for prefill; positive full-prompt token count |
| — | `--attention-query-tile-tokens` | `<Q>` | Required only for prefill; query-tile size in `1..P` controls synthetic prefix rereads |
| — | `--batch-size` | `<count>` | Positive LLM batch-sequence count; default `1` |
| — | `--kv-layout` | `contiguous\|paged` | LLM KV layout; default `contiguous` |
| — | `--kv-block-tokens` | `<G>` | Required only for paged KV: a positive power of two no greater than `UINT32_MAX`; may exceed the active phase length |
| `-i` | `--iterations` | `<count>` | Positive exact R/W/Copy pass count (complete chain cycles in `--cpu-latency`, or LLM scenario work-unit count). Maximum is `1,000,000,000` in `--cpu-bandwidth`, `--cpu-latency`, and `--patterns`, and work-dependent ceilings in GPU and LLM modes. Omission enables automatic calibration in the applicable mode |
| `-b` | `--buffer-size` | `<MB>` | Default `512` MB. `--cpu-bandwidth` and `--cpu-latency` permit `0` (`0..2^53 - 1`) to omit main memory while at least one cache target remains active; `--patterns` accepts `1..2^53 - 1` (`0` rejected) and enforces strict `memory_budget` without capping; `--gpu-bandwidth` minimum is `64` MB |
| `-r` | `--count` | `<count>` | Positive loop count; default `3` for `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-core2core`, `--gpu-bandwidth`, and `--llm-memory`. Maximum is `100000` (the per-run measurement limit) in `--cpu-bandwidth`, `--cpu-latency`, and `--patterns`, `33333` (three measurements per loop under the 100,000-measurement guardrail) in `--gpu-bandwidth`, `INT_MAX` in `--analyze-core2core`, and `floor((2^53 - 1) / 3)` (`3,002,399,751,580,330`) in `--llm-memory` |
| — | `--seed` | `<uint64>` | Unsigned 64-bit reproducibility seed (`0..UINT64_MAX`) for `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-tlb`, `--gpu-bandwidth`, or `--llm-memory`; generated once when omitted |
| `-n` | `--latency-samples` | `<count>` | Sample-window count up to `INT_MAX` (`2,147,483,647`); default `1000` in `--cpu-latency` and `--analyze-core2core`. `0` disables sample windows in both `--cpu-latency` and `--analyze-core2core` |
| `-s` | `--latency-stride-bytes` | `<bytes>` | Positive, pointer-aligned (`8`-byte aligned) latency-chain stride; default `256` bytes. Maximum is `UINT32_MAX` (`4,294,967,295`) in `--cpu-latency`, and at most the system page size in `--analyze-tlb` |
| `-m` | `--latency-chain-mode` | `<mode>` | Chain policy: `auto` (default), `global-random`, `random-box`, `same-random-in-box`, or `diff-random-in-box` |
| `-l` | `--latency-tlb-locality-kb` | `<KB>` | Latency-chain locality window; default `1024` KB (`0..2^53 - 1` in `--cpu-latency`). With `auto`, `0` selects `global-random` |
| — | `--compare-locality` | — | In `--cpu-latency`, run paired 16 KiB `random-box` vs `global-random` comparison rounds (requires `--buffer-size > 0` and `--latency-stride-bytes <= 8192`) |
| `-D` | `--tlb-density` | `low\|medium\|high` | Standalone TLB runtime profile; default `medium` |
| `-t` | `--threads` | `<count>` | Positive requested bandwidth worker count. `--cpu-bandwidth` and `--patterns` accept `1..UINT32_MAX` (`4,294,967,295`; `--cpu-bandwidth` defaults to logical cores for main memory and `1` for caches, explicit applies to all targets; `--patterns` defaults to logical cores, preserves `requested_workers`, and clamps `effective_workers` per pattern); CPU LLM accepts `1..(2^53 - 1)` and preserves requested, detected, and executable effective counts separately, while `--cpu-latency` and Metal LLM reject this option |
| `-k` | `--cache-size` | `<KB>` | Custom cache target: `16..1048576` KB, or `0` in `--cpu-bandwidth` and `--cpu-latency` to omit cache targets |
| `-u` | `--non-cacheable` | — | Apply best-effort `madvise(MADV_RANDOM)` cache-discouraging allocation hints; does not create truly uncached memory |
| `-o` | `--output` | `<target>` | Result target syntax. Exact `-` selects one final stdout document for result-producing modes. An empty direct value disables JSON; every other non-empty value is a file. Direct `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-core2core`, `--gpu-bandwidth`, and `--llm-memory` file outputs snapshot every `K=max(1,ceil(count/8))` completed loops and at command terminal; direct `--analyze-tlb` file outputs checkpoint atomically at completed pass boundaries (`base`, non-empty `refinement`/`validation`) and command terminal; sweep files checkpoint after each attempted run without intra-run snapshots |
| `-S` | `--sweep` | `<key=a,b>` | Add a Cartesian sweep parameter; repeat once per distinct key and use with `--output` |
| `-X` | `--sweep-max-runs` | `<count>` | Positive generated-run limit; default `256`, or `16` with `--analyze-tlb`; effective only with `--sweep`. Upper bound is `2^53 - 1` (`9,007,199,254,740,991`) in `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-tlb`, and active `--llm-memory --sweep`; `INT_MAX` in `--analyze-core2core`; rejected by `--gpu-bandwidth` |
| `-h` | `--help` | — | Show help across all seven primary modes (including `--analyze-tlb`) after syntactic, whitelist, duplicate, and value-parse validation |

Short and long forms are equivalent. The compatibility tables below use long forms as canonical names; the standalone
tables also repeat their exact whitelist aliases. LLM model-geometry options, `--compare-locality`, and `--seed` have no
short aliases. Long options require two dashes, short options are exactly one character, and short options cannot be
bundled. Value-taking long options accept both space-separated (`--buffer-size 512`, `--output -`) and inline
(`--buffer-size=512`, `--output=-`, `--output=`, `--sweep=buffer-size=128,256`) syntax across all seven modes; passing an
inline value to a boolean or mode flag (such as `--cpu-bandwidth=1`, `--cpu-latency=1`, `--compare-locality=1`, or
`--help=1`) is rejected (`Option --... does not take a value`), and legacy single-dash long names (`-buffersize`) or
single-dash inline forms (`-b=512`) remain rejected. Every single-occurrence option — including primary mode selectors
(`-B`, `-L`, `-P`, `-T`, `-C`, `-G`, `-M`), boolean flags (`--compare-locality`, `-u`, `-h`), and single-value options —
may appear at most once across all seven modes; only `-S`/`--sweep` may be repeated for distinct parameter keys. All
seven mode parsers emit concise single-line `Error: ...` diagnostics on stderr without dumping full usage text, and
standalone whitelist modes (`--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-tlb`, `--analyze-core2core`,
`--gpu-bandwidth`, `--llm-memory`) explicitly name the offending option (`Unsupported option '<token>': ...`). Numeric
values must be complete decimal tokens without whitespace, a leading `+`, or trailing characters; unsigned seeds and
standalone `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, and `--llm-memory` numeric options reject either sign. Serialized `--llm-memory`
integer configuration fields (and `--sweep-max-runs` when `--sweep` is active) must not exceed the IEEE-754 exact safe
integer bound `2^53 - 1` (`9,007,199,254,740,991`; `reason_code=json-integer-out-of-range`), and `--count` is further
bounded by `floor((2^53 - 1) / 3)` (`3,002,399,751,580,330`).

The chain-mode names in the table are the canonical forms written to output. Parsing is case-insensitive, treats hyphens,
spaces, and underscores as equivalent separators, and also accepts the legacy aliases `global`,
`random-in-box-random-box`, `same-random-in-box-increasing-box`, and `diff-random-in-box-increasing-box`. TLB analysis
rejects every spelling that resolves to `global-random`. In contrast, TLB density accepts only the exact lowercase input
values `low`, `medium`, and `high`; quick/standard/exhaustive are profile descriptions, not input values.

## Compatibility Matrix

### Mode Flags (exactly one distinct primary mode required for benchmark execution)

| | `--cpu-bandwidth` | `--cpu-latency` | `--patterns` | `--analyze-tlb` | `--analyze-core2core` | `--gpu-bandwidth` | `--llm-memory` |
|---|---|---|---|---|---|---|---|
| `--cpu-bandwidth` | ✅ | ❌ mutually exclusive | ❌ | ❌ | ❌ | ❌ | ❌ |
| `--cpu-latency` | ❌ mutually exclusive | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| `--patterns` | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| `--analyze-tlb` | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |
| `--analyze-core2core` | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| `--gpu-bandwidth` | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| `--llm-memory` | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |

### Modifiers with `--cpu-bandwidth` (standalone mode)

CPU bandwidth (`-B` / `--cpu-bandwidth`) uses an exact 12-option whitelist. Short and long aliases are equivalent, and every non-sweep option may appear at most once.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `-b, --buffer-size <MB>` | ✅ | Default `512` (`0..9007199254740991`); `0` omits `main_memory` (requires at least one cache target to remain active). Oversized buffers are rejected at strict `memory_budget` preflight without silent truncation |
| `-k, --cache-size <KB>` | ✅ | `16..1048576` KB replaces auto L1/L2 detection with `custom`; `0` omits cache targets (`--buffer-size 0 --cache-size 0` is rejected) |
| `-t, --threads <n>` | ✅ | `1..4294967295`; omitted uses detected logical cores for `main_memory` and `1` for cache targets; explicit applies to all targets and is capped per target to `min(desired, available_workers, max(1, target_bytes / 64))` |
| `-i, --iterations <n>` | ✅ | `1..1000000000` fixed passes per operation; omission enables excluded duration calibration toward 150 ms (`[0.100s, 0.250s]`) |
| `-r, --count <n>` | ✅ | `1..100000` (`kCpuBandwidthMaxMeasurements`); default `3`. The work plan further requires `count * active targets * 3 <= 100000` (`measurement-limit-exceeded`). Cyclic Latin-square order rotates targets (`loop % num_targets`) and operations (`loop % 3`) |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX`; generated once when omitted and shared across sweep runs |
| `-u, --non-cacheable` | ✅ | Best-effort `madvise(MADV_RANDOM)` allocation hint |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-1 stdout JSON; empty disables direct JSON (invalid for sweeps); any other non-empty token is an atomic checkpointed file |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `buffer-size`, `cache-size`, `threads`; cannot combine with matching direct flag |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991`; default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints `-B` help to stdout and exits `0` after syntactic/whitelist/value checks (including with `--output -`) |
| All others (latency/pattern/TLB/core2core/GPU/LLM modifiers) | ❌ | Rejected by the standalone whitelist (`Unsupported option '<token>': ...`) |

### Modifiers with `--cpu-latency` (standalone mode)

CPU latency (`-L` / `--cpu-latency`) uses an exact 16-option whitelist. Short and long aliases are equivalent, and every non-sweep option may appear at most once.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `-b, --buffer-size <MB>` | ✅ | Default `512` (`0..9007199254740991`); `0` omits `main_memory` (requires at least one cache target to remain active; rejected with `--compare-locality`) |
| `-k, --cache-size <KB>` | ✅ | `16..1048576` KB replaces auto L1/L2 detection with `custom`; `0` omits cache targets (`--buffer-size 0 --cache-size 0` is rejected) |
| `-i, --iterations <n>` | ✅ | `1..1000000000` fixed complete chain cycles (`access_count = cycles * node_count`); omission enables excluded calibration toward 250 ms (`[0.100s, 0.300s]`) |
| `-r, --count <n>` | ✅ | `1..100000` (`kCpuLatencyMaxMeasurements`); default `3`. The work plan further requires `count * active targets <= 100000` (`measurement-limit-exceeded`). Cyclic target rotation balances when `loop_count % num_targets == 0` |
| `-n, --latency-samples <n>` | ✅ | `0..2147483647`; default `1000`. `0` disables sample windows; positive values run a separate continuous sample pass (`effective = min(requested, access_count)`) |
| `-s, --latency-stride-bytes <B>` | ✅ | `8..4294967295`, 8-byte aligned; default `256`. Active targets/locality windows require `>= 2` nodes; `--compare-locality` requires `<= 8192` |
| `-m, --latency-chain-mode <mode>` | ✅ | `auto` (default), `global-random`, `random-box`, `same-random-in-box`, `diff-random-in-box`. `auto` resolves to `global-random` when locality is `0`, else `random-box` |
| `-l, --latency-tlb-locality-kb <KB>` | ✅ | `0..9007199254740991`; default `1024`. Locality-using modes require a positive multiple of system page size; explicit `global-random` ignores this value |
| `--compare-locality` | ✅ | Explicit opt-in; runs 3 paired 16 KiB `random-box` vs `global-random` rounds per loop before target measurements. Requires `--buffer-size > 0` and `--latency-stride-bytes <= 8192` |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX`; generated once when omitted and shared across sweep runs |
| `-u, --non-cacheable` | ✅ | Best-effort `madvise(MADV_RANDOM)` allocation hint |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-1 stdout JSON; empty disables direct JSON (invalid for sweeps); any other non-empty token is an atomic checkpointed file |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, `latency-chain-mode`; cannot combine with matching direct flag |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991`; default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints `-L` help to stdout and exits `0` after syntactic/whitelist/value checks (including with `--output -`) |
| `--threads` and all other modifiers | ❌ | Rejected by the standalone whitelist (`Unsupported option '<token>': ...`) |

### Modifiers with `--patterns` (standalone mode)

Patterns mode (`-P` / `--patterns`) uses an exact 11-option whitelist (`patterns-v1-arm64-phase-calibrated-seeded-balanced`, schema 1). Short and long aliases are equivalent, `--seed` is long-only, and every non-sweep option may appear at most once.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `-b, --buffer-size <MB>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`), default `512` (`0` is rejected). Oversized buffers are rejected at strict `memory_budget` preflight (`memory-budget-exceeded`) without silent capping. When `buffer_bytes < 2 MiB + 32 B`, `strided_2mb` is `status: "skipped"` (`buffer-too-small-for-stride-transition`) |
| `-t, --threads <n>` | ✅ | `1..4294967295` (`1..UINT32_MAX`); omitted uses detected logical CPU cores. `requested_workers` is preserved while `effective_workers` is clamped per pattern (`min(requested, available, max_aligned)` and strided `>= 2` accesses/worker) |
| `-i, --iterations <n>` | ✅ | `1..1000000000` fixed pass count per operation; omission enables excluded duration calibration toward 150 ms (`[0.100s, 0.250s]`, max 2 adjustments) |
| `-r, --count <n>` | ✅ | `1..100000` (`kPatternMaxMeasurements`); default `3`. The work plan further requires `count * active patterns * 3 <= 100000` (`measurement-limit-exceeded`). Two-axis cyclic Latin-square order rotates active patterns (`loop % active_patterns.size()`) and operations (`loop % 3`) |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX`; derives domain-separated `src`, `random`, and `pre_op_sentinel` seeds; generated once when omitted and shared across sweep runs |
| `-u, --non-cacheable` | ✅ | Best-effort `madvise(MADV_RANDOM)` allocation hint |
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-1 stdout JSON; empty disables direct JSON (invalid for sweeps); any other non-empty token is an atomic file checkpointed every `K=max(1,ceil(count/8))` completed loops and at terminal |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `buffer-size`, `threads`; cannot combine with matching direct flag; preflights all generated combinations before run 0 |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991`; default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints dedicated `-P` help (`print_patterns_help`) to stdout and exits `0` after syntactic/whitelist/value checks (including with `--output -`) |
| All others (cache/latency/TLB/core2core/GPU/LLM modifiers) | ❌ | Rejected by the standalone whitelist (`Unsupported option '<token>': ...`) |

### Modifiers with `--analyze-tlb` (standalone mode)

TLB analysis (`-T` / `--analyze-tlb`) uses an exact **9-option whitelist** (`tlb-analysis-v5-arm64-paired-seeded-audited`, schema 5). Short and long aliases are equivalent, `--seed` is long-only, and every non-sweep option may appear at most once.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `-D, --tlb-density <low\|medium\|high>` | ✅ | Exact lowercase `low`, `medium` (default), or `high`. (`quick`/`standard`/`exhaustive` are profile names in output, not CLI inputs) |
| `-s, --latency-stride-bytes <bytes>` | ✅ | Positive, 8-byte aligned, and no larger than system page size (`16384` B on Apple Silicon); default `256`; exact page-size divisibility is not required |
| `-m, --latency-chain-mode <mode>` | ✅ | `auto` (default), `random-box`, `same-random-in-box`, `diff-random-in-box` (aliases accepted); `global-random` is rejected (`error_analyze_tlb_global_random_unsupported`) |
| `--seed <uint64>` | ✅ | `0..UINT64_MAX` (`0` allowed); generated once when omitted and shared across all runs in a sweep |
| `-o, --output <target>` | ✅ | Exact `-` emits one final schema-5 document (or schema-1 sweep envelope) on stdout; empty disables direct JSON (invalid for sweeps); every other non-empty token (including `./-` and `-G`) is an atomic file checkpointed at completed pass boundaries (`base`, non-empty `refinement`/`validation`) and command terminal |
| `-S, --sweep <key=v1,v2,...>` | ✅ | Requires non-empty `--output`; supported keys: `latency-stride-bytes`, `latency-chain-mode`, `tlb-density`; cannot be combined with the matching direct flag; all combinations preflight-validated against page size and `global-random` before run `0` |
| `-X, --sweep-max-runs <n>` | ✅ | `1..9007199254740991` (`1..2^53 - 1`); default `16`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints dedicated `-T` / `--analyze-tlb` help (`print_tlb_analysis_help`) to stdout and exits `0` after syntactic/whitelist/duplicate/value checks, before semantic validation, OS queries, timer creation, seed generation, or output-session setup (including with `--output -`) |
| All others (`-b`, `-k`, `-t`, `-i`, `-r`, `-n`, `-l`, `-u`, `--compare-locality`, core-to-core/GPU/LLM modifiers) | ❌ | Rejected by the standalone 9-option whitelist (`Unsupported option '<token>': ...`) |

### Modifiers with `--analyze-core2core` (standalone mode)

Core-to-core analysis (`-C` / `--analyze-core2core`) uses an exact **7-option whitelist** (`core2core-v4-arm64-calibrated-balanced-128b-audited`, schema 3). Short and long aliases are equivalent, and every non-sweep option may appear at most once.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `-o, --output <target>` | ✅ | Exact `-` selects one final schema-3 JSON (or schema-1 sweep envelope) on stdout; an empty direct value disables JSON (invalid for sweeps); every other non-empty value is a file (including `./-` and `-G`) with bounded atomic checkpoints every `K=max(1,ceil(count/8))` completed loops and at command terminal |
| `-r, --count <n>` | ✅ | Positive integer (`1..2147483647`); default `3`. Cyclic Latin-square scenario order rotates across loops and the scenario headline is the loop median P50 |
| `-n, --latency-samples <n>` | ✅ | Non-negative integer (`0..2147483647`); default `1000`. `0` disables sample windows; positive values run separate 1 ms auto-calibrated sample windows per scenario/loop and do not define the continuous headline |
| `-S, --sweep <key=a,b>` | ✅ | Requires non-empty `--output`; supported keys: `count` (`1..INT_MAX`), `latency-samples` (`0..INT_MAX`); cannot be combined with the matching direct option |
| `-X, --sweep-max-runs <n>` | ✅ | `1..2147483647`; default `256`; accepted without `--sweep` with no effect |
| `-h, --help` | ✅ | Prints general help to stdout and exits `0` after syntactic/whitelist/duplicate/value checks, without running core-to-core analysis or opening output sessions (including with `--output -`) |
| All others | ❌ | Rejected by the standalone whitelist (`Unsupported option '<token>': ...`) |

### Modifiers with `--gpu-bandwidth` (standalone mode)

GPU schema 2 (`gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited`) has an exact 7-option whitelist. Short and long aliases are equivalent, and duplicate occurrences are rejected.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `-b, --buffer-size <MB>` | ✅ | Default `512` MB per private buffer; hard minimum `64` MB; requested size is never silently reduced |
| `-i, --iterations <n>` | ✅ | Exact full-buffer pass/dispatch count. Omission calibrates each operation toward 150 ms; explicit values must fit 16,384 dispatches and 64 GiB exact payload, with copy 2× defining the strict shared ceiling |
| `-r, --count <n>` | ✅ | `1..33333` (`Constants::GPU_MAX_LOOP_COUNT`: three measurements per loop under the 100,000-measurement guardrail); GPU-local default `3`; order rotates read/write/copy and balances only in complete multiples of three |
| `--seed <uint64>` | ✅ | Exact base seed; generated once when omitted; domain-separated operation seeds are recorded |
| `-o, --output <target>` | ✅ | Exact `-` emits one final schema 2 document on stdout; an empty value disables direct JSON; `./-`, `-G`, and every other non-empty value are files with bounded atomic checkpoints every `K=max(1,ceil(count/8))` completed loops plus a single post-release command-terminal snapshot (`checkpoint_lifecycle`) |
| `-h, --help` | ✅ | Prints GPU-mode help and exits without Metal work |
| `--sweep`, `--sweep-max-runs` | ❌ | No GPU sweep support in schema 2 |
| `--threads`, cache/latency/pattern/TLB/core-to-core modifiers | ❌ | Outside the standalone whitelist |
| Any other primary mode | ❌ | Primary modes are mutually exclusive |

GPU config validation, including the 64 MB minimum and strict number parsing, happens before Metal initialization and
does not write result JSON. After valid parsing, initialized backend/capability and compilation/allocation/work-plan
failures are status-bearing GPU schema 2 results (`build_manifest`, `component_identities`, `checkpoint_lifecycle`,
`run_accepted`) when a non-empty `--output` target enables JSON; a backend-factory failure before result initialization
leaves stdout empty. For exact `-`, intermediate checkpoints remain lazy no-ops and the terminal payload retains raw
`configuration.output_file: "-"`; a real file writes atomic `"progress"` snapshots every `K=max(1,ceil(count/8))` completed
loops plus one post-release `"terminal"` snapshot (with non-retried `checkpoint-write-failed` -> `run_accepted: false`).
Grid geometry is not a CLI parameter: schema 2 uses the frozen 8192-threadgroup maximum and records both that maximum and
the resolved grid in each work plan.

### Modifiers with `--llm-memory` (standalone mode)

The LLM parser has an exact whitelist. The five common model options must occur once; every optional single-value flag
and the mode or help selector may occur at most once, while `-S`/`--sweep` may be repeated once per distinct sweep key.
Backend defaults to CPU; Metal is selected with `--llm-memory-backend metal`. Both backends support decode and prefill
with either KV layout, for eight active backend/phase/layout profiles. The four Metal profiles are capability-gated.
Phase defaults to decode. Decode requires `--context-tokens` (unless supplied via `--sweep context-tokens=...`);
prefill requires `--prompt-tokens P` (unless supplied via `--sweep prompt-tokens=...`) and
`--attention-query-tile-tokens Q` (unless supplied via `--sweep attention-query-tile-tokens=...`), with `P >= 1` and
`1 <= Q <= P`. Cross-phase geometry (direct or swept) is rejected. `--kv-layout` defaults to `contiguous`. Paged layout
requires `--kv-block-tokens <G>` (unless supplied via `--sweep kv-block-tokens=...`); contiguous layout rejects both.
`G` must be a positive power of two no greater than `UINT32_MAX`, and `G` may exceed the active phase length. Combining
a direct flag and `--sweep` for the same parameter is rejected. These rules are order-independent. Every serialized
integer configuration field (and `--sweep-max-runs` when `--sweep` is active) must not exceed `2^53 - 1`
(`9,007,199,254,740,991`; `json-integer-out-of-range`), and `--count` is further bounded by
`floor((2^53 - 1) / 3)` (`3,002,399,751,580,330`). After checked configuration preflight (across every generated
combination in a sweep) and memory-budget admission, the command allocates the layout-specific resources and runs the
three scenarios. Direct LLM output uses schema 2 and `llm-memory-v2-<backend>-<phase>-<layout>` methodology identifiers;
`--llm-memory --sweep` emits the shared schema-1 sweep envelope (`base_mode: "llm_memory"`) embedding each run's
schema-2 result under `runs[].result`.

| Modifier | Compatible | Notes |
|----------|------------|-------|
| `--llm-memory-backend <cpu\|metal>` | ✅ | Default `cpu`. Both backends support decode/prefill with contiguous or paged KV. Metal performs no CPU fallback, reports capability absence as terminal `unsupported`, and reports runtime compiler/pipeline/resource/task failure as terminal `failed`/`invalid` evidence |
| `--weight-size-mb <MiB>` | ✅ required | Positive active weight size (`<= 2^53 - 1`); checked MiB-to-byte conversion |
| `--layers <n>` | ✅ required | Positive layer count (`<= 2^53 - 1`) |
| `--query-heads <n>` | ✅ required | Positive (`<= 2^53 - 1`); must be at least and evenly divisible by KV heads. Defines theoretical attention context; no attention computation is executed |
| `--kv-heads <n>` | ✅ required | Positive physical KV-head count (`<= 2^53 - 1`) |
| `--head-dim <n>` | ✅ required | Positive K/V head-vector element count (`<= 2^53 - 1`) |
| `--phase <decode\|prefill>` | ✅ | Default `decode`; selects a versioned work-unit contract |
| `--context-tokens <n>` | ✅ decode only | Positive fixed visible context (`<= 2^53 - 1`) including the current synthetic token; required for decode unless supplied via `--sweep context-tokens=...`; cannot be combined with `--sweep context-tokens=...` |
| `--prompt-tokens <P>` | ✅ prefill only | Positive full-prompt length (`<= 2^53 - 1`); no default; required for prefill unless supplied via `--sweep prompt-tokens=...`; cannot be combined with `--sweep prompt-tokens=...` |
| `--attention-query-tile-tokens <Q>` | ✅ prefill only | Required with prefill unless supplied via `--sweep attention-query-tile-tokens=...`; `1 <= Q <= P` (`<= 2^53 - 1`), with no default; cannot be combined with `--sweep attention-query-tile-tokens=...`. Controls executed synthetic prefix rereads; it does not specify inference-kernel tiling |
| `--kv-element-bytes <1\|2\|4>` | ✅ | Default `2`; every other width is rejected |
| `--batch-size <n>` | ✅ | Positive (`<= 2^53 - 1`); default `1` |
| `--kv-layout <contiguous\|paged>` | ✅ | Default `contiguous`; both layouts are executable for decode and prefill on CPU and Metal |
| `--kv-block-tokens <G>` | ✅ paged only | Required with paged unless supplied via `--sweep kv-block-tokens=...`; cannot be combined with `--sweep kv-block-tokens=...`; contiguous rejects both. Positive power of two, at most `UINT32_MAX`; may exceed the active phase length |
| `-t, --threads <n>` | ✅ CPU only | Positive requested workers (`<= 2^53 - 1`); omission uses detected workers. Metal rejects the option and does not perform worker detection; worker/QoS evidence is null with applicability false |
| `-i, --iterations <n>` | ✅ | Positive exact work units per scenario; omission selects excluded per-scenario calibration toward 150 ms. CPU values fit the common `1,000,000,000`-work-unit and `64 GiB`-accounted-byte task guardrails; Metal additionally caps one dispatch at `65,536` work units. Metal prefill caps lane-local serial range-helper visits at `1,048,576` per task, including `T*L` for paged `weights_only`; paged Metal profiles also enforce semantic-lookup (`268,435,456`/task), owner-ordinal (`65,536`/threadgroup), threadgroup (`8,192`), and per-visit vector-iteration (`1,048,576`) caps |
| `-r, --count <n>` | ✅ | Positive cyclic loop count (`<= floor((2^53 - 1) / 3) = 3,002,399,751,580,330`); default `3` |
| `--seed <uint64>` | ✅ | Exact base seed including zero; a non-zero seed is generated once when omitted and shared across all runs in a sweep |
| `-o, --output <target>` | ✅ | Empty disables JSON for direct commands (invalid for `--sweep`); exact `-` emits one final schema 2 document (or one final schema 1 sweep envelope with `--sweep`); `./-`, flag-shaped values, and every other non-empty non-sentinel value are atomic file targets. A non-empty direct target or any sweep nested run adds the conservative JSON output peak to memory admission |
| `-S, --sweep <key=a,b>` | ✅ | Repeatable Cartesian sweep over distinct keys: `context-tokens` (decode), `prompt-tokens` and `attention-query-tile-tokens` (prefill), and `kv-block-tokens` (paged KV). Cannot be combined with the matching direct flag; requires non-empty `--output`; every generated combination is preflight-validated before execution |
| `-X, --sweep-max-runs <n>` | ✅ | Positive generated-run limit; default `256`. When `--sweep` is active, must also be `<= 2^53 - 1` (`json-integer-out-of-range`). Accepted without `--sweep` (any positive `size_t`, without enforcing `2^53 - 1`) with no effect |
| `-h, --help` | ✅ | Prints dedicated help before enforcing required inputs or resolving worker/seed/session/QoS state; malformed, unknown, or duplicate tokens still fail |
| `--non-cacheable` | ❌ | Outside the standalone whitelist |
| Buffer/cache/latency/TLB/pattern/core-to-core/GPU modifiers | ❌ | Outside the standalone whitelist |
| Any other primary mode | ❌ | Primary modes are mutually exclusive |

Direct LLM file output writes an atomic progress snapshot after every `K=max(1,ceil(count/8))` fully completed loops
(at most eight progress snapshots), plus a command-terminal snapshot on success, graceful interruption, or representable
failure. An abrupt exit can lose up to `3K` completed measurement attempts since the last successful snapshot. A failed
checkpoint stops the command without retry; a late command exception after successful terminal persistence may write
one corrective failure snapshot. `--llm-memory --sweep` file targets instead checkpoint the schema-1 sweep envelope
atomically after each attempted run and do not write intra-run loop snapshots. Stdout builds only the final document or
sweep envelope, and disabled direct output builds no JSON document.
See [API output checkpoints](API.md#checkpoints-and-final-snapshots) for the full persistence contract.

The parser rejects checked weight/KV geometry that overflows or makes even one scenario work unit exceed the 64 GiB
task-accounted-byte ceiling. For paged KV, task-accounted bytes include logical model bytes plus timed block-table lookup
traffic, while throughput remains model bytes divided by timed seconds. Before allocation, the planner separately admits
page-rounded full-size weight and physical K/V mappings, the block table, descriptors, retained planner/transient storage,
checksum storage, and orchestration storage against the current memory budget. All four CPU and all four
Metal phase/layout profiles are active. Metal uses Tier 2 argument-buffer indirection, GPU command-buffer timestamps,
dual-mod32 checksum validation, and excluded phase-neutral `kv_write` validation. Contiguous uses exact-tail W/K/V
segments. Metal prefill allows at most 1,048,576 serial range-helper visits per lane and rejects a larger or overflowing
task before checksum-oracle work or GPU dispatch. Contiguous tasks count all applicable serial ranges; paged
`weights_only` counts `T*L`, while paged KV-bearing tasks use their separately capped owner schedule. Contiguous prefill
otherwise logically visits
all prompt K/V records before its tiled-prefix reads; a weight-bearing scenario performs one weight pass per operation.
Both paged Metal phases use whole-block K/V segmentation, segmented private table storage, cyclic one-threadgroup
ownership, and terminal-block padding canaries. Decode records exact `L*B*(2*N+1)` lookup evidence. Prefill records
exact `L*B*(N+2*M)` lookup evidence, where `M` sums the blocks reached by every query-tile prefix, and reports exact
per-threadgroup `actual-threadgroup-cost` accounted-byte vector, minimum, maximum, and imbalance. Every Metal
`weights_only` task reports the same cost unit for its weight-vector grid-stride schedule; contiguous KV-bearing grids
publish no threadgroup-cost evidence. Full-prompt write samples and applicable padding canaries must validate after each
KV-active task. This is a cyclic assignment, not a weighted balance. The command does not fall back to another backend,
phase, or layout.

Prefill theoretical causal-pair, attention-pair, and FMA counts are descriptive model context. Overflow in those
calculations produces JSON `null` with reason `arithmetic-overflow` and does not by itself reject an otherwise valid
workload. Actual byte, prefix-read, lookup, and allocation arithmetic must still pass checked validation.

### Sweep Compatibility

`--sweep` runs a Cartesian product over one or more parameter lists. It always requires a non-empty
`--output <target>`; an empty value is missing/invalid. Exact `-` emits one final combined JSON document to stdout.
Every other non-empty target is an atomically checkpointed file, including `./-` and flag-shaped names such as `-G`.
The envelope uses `configuration.mode: "sweep"`, with per-run payloads under `runs[].result`. General, core-to-core,
and LLM-memory envelopes use `configuration.sweep_schema_version: 1`; each nested result keeps its own mode schema version.

| Base mode | Supported sweep keys | Not supported |
|-----------|----------------------|---------------|
| `--cpu-bandwidth` | `buffer-size`, `cache-size`, `threads` | latency keys, `tlb-density`, `count`, `latency-samples`, LLM sweep keys |
| `--cpu-latency` | `buffer-size`, `cache-size`, `latency-tlb-locality-kb`, `latency-stride-bytes`, `latency-chain-mode` | `threads`, `tlb-density`, `count`, `latency-samples`, LLM sweep keys |
| `--patterns` | `buffer-size`, `threads` | `cache-size`, latency keys, `tlb-density`, `count`, `latency-samples`, LLM sweep keys |
| `--analyze-tlb` | `latency-stride-bytes`, `latency-chain-mode`, `tlb-density` | `buffer-size`, `cache-size`, `threads`, `latency-tlb-locality-kb`, `count`, `latency-samples`, LLM sweep keys |
| `--analyze-core2core` | `count`, `latency-samples` | `buffer-size`, `cache-size`, `threads`, latency chain/locality/stride keys, `tlb-density`, LLM sweep keys |
| `--gpu-bandwidth` | none | GPU schema 2 rejects all sweep keys and `--sweep-max-runs` |
| `--llm-memory` | `context-tokens` (decode), `prompt-tokens` and `attention-query-tile-tokens` (prefill), `kv-block-tokens` (paged KV); applicable keys combine in Cartesian products | All other sweep keys and non-applicable phase/layout keys; combining a direct flag and `--sweep` for the same parameter is rejected |

Additional sweep rules:

- `--sweep-max-runs <n>` limits the generated Cartesian product; default is `16` with `--analyze-tlb` and `256` otherwise.
  Upper bounds are `2^53 - 1` (`9,007,199,254,740,991`) in `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-tlb`, and active `--llm-memory --sweep`
  (`json-integer-out-of-range` for LLM), and `INT_MAX` (`--analyze-core2core`).
- In `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, core-to-core, and LLM modes, `--sweep-max-runs` is
  accepted without `--sweep` but has no effect in that case (in direct `--llm-memory` without `--sweep`, any positive
  `size_t` is accepted without enforcing `2^53 - 1`). The GPU standalone parser rejects it.
- A sweep parameter key may appear only once; duplicate keys are rejected before execution with the centralized `sweep parameter specified more than once: <key>` diagnostic across all sweep-capable modes.
- `--sweep latency-chain-mode=global-random` is invalid with `--analyze-tlb`.
- Direct options outside `--sweep` are used as fixed values for every generated run, and every generated combination is
  preflight-validated before the first run starts (including `1 <= Q <= P`, power-of-two `G <= UINT32_MAX`, `2^53 - 1`
  safe integer bounds, and scenario work/guardrail limits for `--llm-memory`, as well as target omission and
  `--compare-locality` / locality-window compatibility in `--cpu-bandwidth` and `--cpu-latency`). The resolved command
  seed is shared across all runs in the sweep.
- Across all sweep-capable modes (`--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-tlb`, `--analyze-core2core`,
  and `--llm-memory`), providing both a direct flag and `--sweep` for the same parameter is rejected as a conflict
  (`Cannot specify both --<opt> and --sweep <key>`).
- A real-file sweep is atomically checkpointed after every attempted run without an additional terminal rewrite (and
  without intra-run loop snapshots). An empty run plan or a stop observed before a run also checkpoints a terminal envelope
  without adding a `runs[]` entry or incrementing `attempted_runs`. A stdout sweep still performs every corresponding
  logical checkpoint transition without invoking the persistence payload builder or serializing an intermediate document;
  one final envelope is emitted after orchestration. `attempted_runs` equals stored `runs` entries; partial, interrupted,
  and failed attempts remain in that array but stop further execution and do not increment `completed_runs`. A CPU
  bandwidth attempt is complete only with nested `mode: "cpu_bandwidth"`, `schema_version: 1`, `status: "complete"`,
  `results_complete: true`, `run_accepted: true`, and `configuration.output_file: ""`; a CPU latency attempt is complete
  only with nested `mode: "cpu_latency"`, `schema_version: 1`, `status: "complete"`, `results_complete: true`,
  `run_accepted: true`, and `configuration.output_file: ""`. A pattern attempt requires nested `mode: "patterns"`,
  `schema_version: 1`, `status: "complete"`, `results_complete: true`, `run_accepted: true`, `configuration.output_file: ""`,
  and a non-empty `measurements[]` array in which every scheduled entry is `status: "measured"`; TLB requires nested `mode: "analyze_tlb"`, `schema_version: 5`, `status: "complete"`, `results_complete: true`, and `run_accepted: true`;
  core-to-core requires nested `mode: "analyze_core2core"`, `schema_version: 3`, `status: "complete"`, `results_complete: true`, and `run_accepted: true`; LLM-memory
  requires nested `mode: "llm_memory"`, `schema_version: 2`, `status: "complete"`, `results_complete: true`,
  `run_accepted: true`, and every planned `measurements[]` entry having `status: "measured"`. The authoritative schema-1
  sweep acceptance predicate is exactly `status == "complete" && conclusions_valid == true`. Producers maintain
  `completed_runs == planned_runs` for an envelope satisfying that predicate; consumers may check the equality separately
  as a defensive consistency check, but it is not another completeness condition. A nested TLB status of `"interrupted"`,
  `"unsupported"`, `"failed"`, or `"partial"` retains the nested payload and maps its `reason_code` (or fallback
  `nested-tlb-run-*` / `nested-tlb-result-incomplete`) to the sweep attempt `status_reason`. A nested
  LLM-memory `status: "unsupported"` (or CPU `status: "unsupported"`) maps to a failed sweep attempt while retaining the
  nested payload; pre-initialization failures record `result: null` with the specific stable `status_reason`, and an
  interruption during pre-runner or backend resource preparation records `result: null`, `status: "interrupted"`,
  `status_reason: "preparation-interrupted"`, and exit status `0`.

### Compatibility and Incompatibility Cases

| Pair | Reason |
|------|--------|
| `--cpu-bandwidth` + `--cpu-latency` (or any two primary mode flags) | Primary modes are mutually exclusive |
| `--cpu-bandwidth --buffer-size 0 --cache-size 0` | At least one bandwidth target must remain enabled |
| `--cpu-bandwidth` + `--latency-samples` / `--latency-stride-bytes` / `--latency-chain-mode` / `--latency-tlb-locality-kb` / `--compare-locality` | Outside the standalone `--cpu-bandwidth` whitelist (`Unsupported option ...`) |
| `--cpu-latency --buffer-size 0 --cache-size 0` | At least one latency target must remain enabled |
| `--cpu-latency` + `--threads` | Latency tests are single-threaded; outside the `--cpu-latency` whitelist (`Unsupported option ...`) |
| `--cpu-latency --compare-locality` with `--buffer-size 0` or `--latency-stride-bytes > 8192` | Paired locality comparison requires main memory (`--buffer-size > 0`) and stride `<= 8192` bytes |
| `--cpu-latency` with box chain mode (`random-box`, `same-random-in-box`, `diff-random-in-box`) and `--latency-tlb-locality-kb 0` | Box chain modes require a positive page-multiple `--latency-tlb-locality-kb` |
| Removed pre-split combined-mode and subset flags | Rejected as unknown (`Unknown option: ...`) or unsupported (`Unsupported option ...`); use `-B`/`--cpu-bandwidth` or `-L`/`--cpu-latency` |
| `--patterns` + `--cache-size` / `--latency-samples` / `--latency-stride-bytes` / `--latency-chain-mode` / `--latency-tlb-locality-kb` (or any option outside the 11-option whitelist) | Outside the standalone `--patterns` 11-option whitelist (`Unsupported option ...`) |
| `--tlb-density` without `--analyze-tlb` | TLB density is parsed only by the standalone TLB mode |
| `--gpu-bandwidth` + any other primary mode | GPU is a standalone primary mode |
| `--gpu-bandwidth` + any option outside `buffer-size`, `iterations`, `count`, `seed`, `output`, `help` | GPU schema 2 exact whitelist |
| `--llm-memory` + any other primary mode | LLM-memory is a standalone primary mode |
| `--llm-memory` + any option outside `llm-memory-backend`, its model/phase geometry, `kv-element-bytes`, `batch-size`, `kv-layout`, `kv-block-tokens`, `threads`, `iterations`, `count`, `seed`, `output`, `sweep`, `sweep-max-runs`, `help` | LLM exact whitelist |
| `--llm-memory --kv-layout paged` without `--kv-block-tokens` or `--sweep kv-block-tokens=...` | Paged KV requires an explicit positive power-of-two block size no greater than `UINT32_MAX` |
| `--llm-memory --kv-layout contiguous` with `--kv-block-tokens <G>` or `--sweep kv-block-tokens=...` | Block size has no meaning for contiguous KV and is rejected |
| `--llm-memory --phase decode` with prefill geometry (direct or swept), or prefill with `--context-tokens` (direct or swept) | Phase-specific geometry is not interchangeable |
| Direct option + `--sweep` for the same parameter (all sweep-capable modes: `--cpu-bandwidth`, `--cpu-latency`, `--patterns`, `--analyze-tlb`, `--analyze-core2core`, `--llm-memory`) | Conflicting direct and sweep specification (`Cannot specify both --<opt> and --sweep <key>`) |
| `--llm-memory --sweep` with `--sweep-max-runs > 2^53 - 1` (`9,007,199,254,740,991`) | Exceeds the exact IEEE-754 JSON safe integer range (`json-integer-out-of-range`) |
| `--llm-memory --llm-memory-backend metal --phase prefill` | Valid Metal contiguous-prefill profile when paged options are absent; requires normal `P`/`Q` geometry |
| `--llm-memory --llm-memory-backend metal --phase prefill --kv-layout paged --kv-block-tokens <G>` | Valid Metal paged-prefill profile; requires normal `P`/`Q` geometry and explicit valid `G` |
| `--llm-memory --llm-memory-backend metal --threads <n>` | Metal has no CPU-worker contract and rejects explicit threads |
| `--llm-memory --phase prefill --kv-layout paged --kv-block-tokens <G>` | Valid CPU paged-prefill profile; requires the normal prefill `P`/`Q` geometry and explicit valid `G` |
| `--llm-memory --llm-memory-backend metal --phase decode --kv-layout paged --kv-block-tokens <G>` | Valid Metal paged-decode profile; requires normal decode context and explicit valid `G` |
| `--sweep` without `--output`, or with an empty output value | Sweep mode requires a non-empty combined JSON output target |
| `--sweep` generated runs > `--sweep-max-runs` | Guardrail against accidental large Cartesian sweeps |
| Inline value on boolean/mode flag (e.g. `--cpu-bandwidth=1`, `--cpu-latency=1`, `--compare-locality=1`, `--help=1`) or single-dash inline value (`-b=512`) | Boolean/mode flags do not take a value (`Option --... does not take a value`); single-dash inline forms are rejected |
| Duplicated single-occurrence flag (including `-B`, `-L`, `-P`, `-T`, `-C`, `-G`, `-M`, `--compare-locality`, `-u`, `-h`) | Single-occurrence options may appear at most once across all seven modes |
| Modifier option(s) without a primary mode flag (e.g. `--seed 42`, `--threads 1`, `--buffer-size 512`) | Primary mode required (bare `memory_benchmark` with no arguments prints help) |

### No Arguments vs. No Mode Flag

Running `memory_benchmark` with **no arguments** prints general help to stdout and exits `0`.

Running with one or more modifier options but **no primary mode flag** (`--cpu-bandwidth`, `--cpu-latency`, `--patterns`,
`--analyze-tlb`, `--analyze-core2core`, `--gpu-bandwidth`, or `--llm-memory`) — and without `-h`/`--help` — fails
with `EXIT_FAILURE`, empty stdout, and a centralized error on stderr (`--seed requires --cpu-bandwidth, --cpu-latency,
--patterns, --analyze-tlb, --gpu-bandwidth, or --llm-memory`, or `A primary mode option is required (--cpu-bandwidth,
--cpu-latency, --patterns, --analyze-tlb, --analyze-core2core, --gpu-bandwidth, or --llm-memory)`). Syntactic parser
errors (unknown options, duplicates, missing/unexpected values, malformed numbers) still fail first during parsing: for
example, `--tlb-density` is unknown unless `--analyze-tlb` selects the standalone TLB parser, and `--compare-locality`
is unknown unless `--cpu-latency` selects the standalone CPU latency parser.
