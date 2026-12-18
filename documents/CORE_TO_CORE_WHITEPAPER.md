# Core-to-Core Cache-Line Handoff Latency Benchmark

**memory_benchmark — Technical Whitepaper**

*Applies to the current repository implementation; archived examples may use older methodologies*

---

## TL;DR

`-C` / `--analyze-core2core` measures the effective round-trip latency of a repeated ARM64 acquire/release token
protocol between two POSIX threads. The result includes the complete polling and handoff loop plus coherence and
scheduler effects; it is not an isolated measurement of one physical cache-line migration or the coherence fabric.
Software version 0.58.0 introduced the change from fixed work in a fixed scenario order to the auditable
v2 calibrated/balanced design. Version 0.61.1 introduced distinct 128-byte token and control blocks (`core2core-v3`).
The current implementation upgrades the audited protocol to unified top-level JSON schema 3 and methodology
`core2core-v4-arm64-calibrated-balanced-128b-audited`:

- every scheduler-hint scenario receives its own excluded pilot after a long calibration warmup;
- final warmup, continuous headline, and separate sample windows use pilot-derived duration targets with fixed minimum
  work (`--latency-samples 0` disables sample windows);
- scenario order rotates across repeated loops;
- core-to-core mode defaults to three measured loops;
- the scenario headline is the median P50 of completed continuous loop measurements;
- CV and MAD describe repeatability, with a diagnostic warning above 7.5% headline CV;
- unified top-level JSON schema 3 records the work plan, Mach raw-tick timing evidence (`calibration_cpu_raw`,
  `headline_cpu_raw`, `sample_window_delta_ticks[]`), `build_manifest`, `environment`, bounded loop
  `checkpoint_lifecycle`, every attempted loop, completion state, `results_complete`, `run_accepted`, and observed
  thread hints, and is independently verifiable via `script-examples/verify_core_to_core_result.py`;
- unavailable measurements are status-bearing `null` values, never numeric latency zeroes.

The benchmark still cannot hard-pin threads to exact macOS core IDs. Its results describe a scheduler-influenced token
handoff protocol, not a guaranteed physical-core topology.

---

## 1. Measurement Scope

The shared-state object uses 128-byte alignment and isolation slots. A 32-bit turn token occupies the first slot,
while start and control flags occupy a separate slot at least 128 bytes away. The initiator waits for its token, stores
the responder token, and waits for the responder to return ownership. The responder mirrors the handoff. One round trip
ends when the initiator receives the returned token.

For one continuous headline window:

```text
round_trip_latency_ns = total_timed_ns / headline_round_trips
one_way_estimate_ns   = round_trip_latency_ns / 2
```

The one-way value is an estimate, not an independently timed direction. It assumes symmetry and can be misleading if
the scheduler places the workers on different core types or migrates them during a window.

The round-trip value is the effective cost of the complete token protocol. It includes `LDAR` polling, `STLR` stores,
comparisons, branches, loop bookkeeping, cache-coherence activity, and any scheduler influence during the timed window.
It is not a direct measurement of one physical cache-line transfer, raw load-to-use latency, or coherence-interconnect
latency.

Three scenarios exercise the same handoff kernel with different scheduler hints:

1. `no_affinity_hint`
2. `same_affinity_tag`
3. `different_affinity_tags`

Both workers request `QOS_CLASS_USER_INTERACTIVE`. The latter two scenarios additionally request Mach affinity tags.
Those tags are advisory and do not identify or pin a physical core.

---

## 2. ARM64 Handoff Kernel

The hot loop is implemented as hand-written assembly in `src/asm/core_to_core_latency.s`, so a C++ compiler cannot
remove or transform it. `LDAR` and `STLR` provide the ARM architectural acquire/release ordering used by the token
protocol:

```asm
c2c_initiator_wait_turn:
    ldar w8, [x0]
    cmp  w8, w2
    b.ne c2c_initiator_wait_turn

    stlr w3, [x0]

c2c_initiator_wait_return:
    ldar w8, [x0]
    cmp  w8, w2
    b.ne c2c_initiator_wait_return

    subs x1, x1, #1
    b.ne c2c_initiator_loop
```

The responder performs one acquire-spin and one release-store per iteration. The turn token and the start/control flags
begin in separate 128-byte-aligned isolation blocks, preventing them from occupying the same 128-byte block. This is a
conservative false-sharing boundary for current Apple Silicon targets, not a runtime cache-line-size measurement.

Timing uses `HighResTimer`, whose start/stop path applies the project's ARM64 timing fences before reading
`mach_absolute_time()`. Thread creation, scheduler-hint calls, readiness synchronization, and thread joining remain
outside every timed window.

---

## 3. Calibrated Measurement Methodology

### 3.1 Per-scenario excluded pilot

Before any measured `--count` loop, each scenario is calibrated independently. Its pilot execution contains:

| Pilot phase | Round trips | Timed? | Included in reported values? |
|---|---:|---|---|
| Calibration warmup | 1,000,000 | No | No |
| Calibration pilot | 100,000 | Yes | No |
| Sample windows | 0 | — | No |

The million-round-trip calibration warmup is intended to reduce startup and transient effects before the pilot estimates
round-trip cost; it does not prove that the system reached a steady state. Pilot latency is excluded from both the
continuous headline population and the sample-window population.

The three pilots run once in fixed scenario order before the balanced measured schedule. Each pilot uses a newly created
worker pair, and every later measured scenario execution creates another pair. Pilot affinity/QoS application outcomes
are not serialized; only the excluded pilot timing and the resolved work plan are retained.

One scenario's pilot resolves one `CoreToCoreWorkPlan`, and the same plan is reused for that scenario in every measured
loop. This avoids changing workload size in response to normal loop-to-loop noise.

### 3.2 Work-plan calculation

For each target, round trips are scaled from the pilot and rounded upward:

```text
resolved_round_trips = ceil(pilot_round_trips * target_seconds / pilot_elapsed_seconds)
resolved_round_trips = clamp(resolved_round_trips, minimum_round_trips, 100,000,000)
```

| Final phase | Duration target | Minimum round trips | Timing semantics |
|---|---:|---:|---|
| Warmup | 25 ms | 20,000 | Untimed, immediately before headline |
| Continuous headline | 250 ms | 1,000,000 | One continuous timed window per scenario/loop |
| Sample window | 1 ms | 2,000 | Each requested window timed separately |

The 20,000/1,000,000/2,000 values are minimum work, not fixed work. Slow or fast systems may retain a minimum or receive
a larger calibrated count. Calibration targets each phase's nominal duration from the excluded pilot; it neither
normalizes nor guarantees the observed duration. The 100,000,000 guardrail applies independently to the resolved final
warmup count, headline count, and per-sample-window count, not to their combined work.

The continuous headline duration is classified as:

- `within-target-window` for 100-300 ms;
- `below-target-window` below 100 ms;
- `above-target-window` above 300 ms;
- `invalid-elapsed` for a non-positive or non-finite elapsed value.

Duration quality is audit metadata. A finite positive measurement outside the intended window remains measured; the
classification tells consumers that its timing envelope was not ideal.

### 3.3 Measured execution

For one scenario in one loop:

1. create responder and initiator threads;
2. apply QoS and optional affinity hints inside each worker;
3. wait until both workers reach the readiness gate;
4. release the start gate;
5. execute the calibrated final warmup without timing;
6. time one continuous calibrated headline window;
7. time `--latency-samples` separate calibrated sample windows (`0` disables sample windows);
8. join both workers and validate the headline and all requested sample-window elapsed values as one record.

The responder is given the exact combined number of warmup, headline, and sample-window handoffs, with overflow checks.
The initiator and responder therefore finish the same token exchange without a partially consumed batch.

Record validity is all-or-nothing. A record is `measured` only when its headline and every requested sample window are
valid. Otherwise it contributes neither a continuous headline nor sample-window values to scenario aggregates.

### 3.4 Safe worker startup

The responder is started first. If responder creation fails, no worker needs cleanup. If initiator creation fails after
the responder is waiting, the main thread sets a cancellation flag, releases the start gate, and joins the responder.
The waiting worker observes cancellation and returns instead of remaining stranded indefinitely.

Direct core-to-core execution blocks the benchmark termination signals before creating workers and restores the previous
signal mask afterward. This keeps the signal-handling policy consistent with the rest of the benchmark and lets the main
thread observe graceful interruption between completed measurements.

---

## 4. Balanced Scenario Schedule

The old fixed order could confound a scenario with first/last-position, frequency, thermal, or background-load effects.
Software version 0.58.0 introduced rotation of the starting scenario by loop:

| Loop index | Scenario order |
|---:|---|
| 0 | no affinity hint → same tag → different tags |
| 1 | same tag → different tags → no affinity hint |
| 2 | different tags → no affinity hint → same tag |
| 3 | repeats loop 0 |

This cyclic Latin-square-style schedule gives each scenario each order position once per three loops. For counts that are
not multiples of three, the schedule remains deterministic but position counts cannot be perfectly equal.

Calibration pilots precede this measured schedule and do not enter its aggregates. JSON records `loop_index` and
`order_position` for every attempted scenario measurement.

---

## 5. Headline and Distribution Statistics

The benchmark maintains two distinct populations.

### 5.1 Continuous loop headlines

Each completed scenario/loop contributes one average round-trip value from its single continuous headline window. The
scenario headline is:

```text
median P50 across completed continuous loop headlines
```

One completed loop is its own median. Multiple completed loops additionally receive average, median, P90, P95, P99,
sample standard deviation, coefficient of variation (CV), median absolute deviation (MAD), minimum, and maximum. Values
are not filtered as outliers.

If headline CV exceeds 7.5%, the console prints a diagnostic warning. The warning does not discard values or by itself
change a measured scenario to invalid.

### 5.2 Separate sample-window-mean distribution

Every requested sample window contributes its average round-trip latency to `samples_ns`. These window means are pooled
only for a separate distribution with the same statistical fields. They do not replace, weight, or modify the continuous
loop headline, and they do not expose the distribution or tail latency of individual handoffs within a window.

Each measured loop record stores the start index and count of the sample-window means it contributed, allowing a
consumer to reconstruct loop boundaries within the pooled array. A non-measured record contributes no sample-window
values and has a serialized range count of zero.

### 5.3 One-way estimate

Every one-way estimate is exactly half of its corresponding round-trip value. The aggregate one-way distribution is
therefore derived from measured round-trip headlines; it is not an additional benchmark phase.

---

## 6. Scheduler-Hint Interpretation

macOS user space cannot guarantee exact physical-core pinning. The output therefore preserves both the requested policy
and what each API call reported:

- `qos_applied` and raw `qos_code`;
- `affinity_requested`;
- `affinity_applied` and raw `affinity_code`;
- `affinity_tag`.

Schema 3 stores these fields in every loop record (`loop_records[].thread_hints.{initiator,responder}`), because repeated
thread creation can produce different observed outcomes. The scenario-level `thread_hints` object summarizes the
scenario policy and all-measured-loop outcomes (`qos_requested`, `affinity_requested`, `initiator_affinity_tag`,
`responder_affinity_tag`, `all_measured_initiator_qos_applied`, `all_measured_responder_qos_applied`,
`all_measured_initiator_affinity_applied`, `all_measured_responder_affinity_applied`); loop records remain authoritative
for per-attempt audit.

`interpretation.affinity_hint_comparison_interpretable` is true only when:

1. the command is accepted (`run_accepted == true`, meaning `status == "complete" && results_complete && !checkpoint_failed`);
2. at least one measured record requested affinity; and
3. both workers reported successful affinity-tag API calls in every measured record that requested affinity.

Even when true, this field means only that the requested affinity API calls in measured records succeeded. It does not
incorporate QoS success, pilot hint outcomes, or observed physical placement, and it does not prove hard pinning. When
false, differences between affinity scenarios must not be presented as evidence of the requested affinity policy.

---

## 7. Completion and Failure Semantics

Measurement status values are `not_run`, `measured`, `interrupted`, `invalid`, and `failed`. A status reason accompanies
non-successful paths. Examples include timer creation failure, invalid/overflowing work, allocation failure, worker
startup failure, and invalid elapsed time.

The unified top-level JSON payload records:

- `status`: `complete`, `partial`, `interrupted`, or `failed`;
- `reason_code`: stable completion or failure reason token;
- `results_complete`: true only when the complete command realized every planned measurement;
- `run_accepted`: true only when `status == "complete" && results_complete && !checkpoint_failed`;
- `counters`: `planned_scenarios`, `completed_scenarios`, `planned_loops`, `attempted_loops`, `completed_loops`,
  `planned_measurements`, `attempted_measurements`, `terminal_measurements`, `measured_measurements`,
  `planned_round_trips` (decimal string), and `completed_round_trips` (decimal string);
- `scenario_order_balance_complete`: true only when `results_complete == true` and `loop_count % 3 == 0`.

Each scenario separately records planned/completed loops and status/reason. Aggregate value arrays include only measured
values. When no valid continuous headline exists, `headline_round_trip_ns` is `null`. Failed, invalid, interrupted, and
not-run measurements are never synthesized as numeric zeroes.

The aggregate contribution is all-or-nothing per scenario/loop record: an invalid headline or requested sample window
makes the record non-measured, leaves its sample range count at zero, and contributes neither headline nor sample
values.

Direct file targets use the shared bounded loop snapshot policy (`K = max(1, ceil(loop_count / 8))`, at most eight `"progress"` writes plus one `"terminal"` snapshot; `run_policy_version: "bounded-loop-snapshots-v1"`), while exact `--output -` emits one final schema-3 document to stdout and routes human output to stderr. Consumers must require `results_complete` and `run_accepted` rather than treating output presence or process exit code alone as proof of a complete comparison. See [API.md#checkpoints-and-final-snapshots](API.md#checkpoints-and-final-snapshots), [API.md#invocation-and-stream-contract](API.md#invocation-and-stream-contract), and [API.md#pre-result-failures-help-and-exit-codes](API.md#pre-result-failures-help-and-exit-codes) for full transport, atomic checkpoint, `checkpoint-write-failed`, and interruption exit rules.

---

## 8. JSON Schema 3

The mode identifier is top-level `mode: "analyze_core2core"` with `schema_version: 3` and
`methodology_version: "core2core-v4-arm64-calibrated-balanced-128b-audited"` (`src/core_to_core/core_to_core_latency_json.cpp`,
22 top-level keys in canonical `nlohmann::ordered_json` order). For the full key list, structural JSON illustration,
`quality_warnings[]` tokens, and `jq` acceptance queries, see [API.md#core-to-core-schema-3](API.md#core-to-core-schema-3)
and [API.md#consumer-acceptance-procedure](API.md#consumer-acceptance-procedure); a complete captured hardware fixture
resides at `tests/fixtures/core2core-schema-v3-complete-current.json`.

### 8.1 Work plan

`work_plan` (`calibrated`, `calibration_warmup_round_trips`, `calibration_round_trips`, `calibration_elapsed_seconds`,
`calibration_round_trip_ns`, `warmup_round_trips`, `headline_round_trips`, `sample_window_round_trips`) makes
calibration auditable per scenario alongside `calibration_cpu_raw`. A consumer should not assume all scenarios received
equal work counts.

### 8.2 Loop records

`loop_records` are the authoritative link between scenario schedule, measurement status, Mach `headline_cpu_raw`,
duration quality, pooled sample boundaries (`sample_window_range`), per-window Mach `sample_window_delta_ticks[]`, and
observed worker hints. A measured record's range identifies all sample-window means it contributed; a non-measured record
contributes none and has range count zero and an empty `sample_window_delta_ticks` array. Nullable values distinguish
unavailable results from real measured latency. `samples_ns.statistics` contains the full 11-key common statistics set
whenever `values` is non-empty (and `null` when `--latency-samples 0` or no measured loops exist).

### 8.3 Completion metadata

For comparisons, require `schema_version == 3`, `mode == "analyze_core2core"`,
`methodology_version == "core2core-v4-arm64-calibrated-balanced-128b-audited"`, `status == "complete"`,
`results_complete == true`, and `run_accepted == true`. For affinity-scenario interpretation, additionally require
`interpretation.affinity_hint_comparison_interpretable == true` and retain the caveat that no physical core IDs are
controlled.

---

## 9. Mode-Specific Parameters and Sweep Behavior

Standalone `-C` / `--analyze-core2core` accepts an exact **7-option whitelist** (`kCoreToCoreOptionSpecs`:
`-C`/`--analyze-core2core`, `-r`/`--count`, `-n`/`--latency-samples`, `-o`/`--output`, `-S`/`--sweep` over `count` and
`latency-samples`, `-X`/`--sweep-max-runs` default `256`, and `-h`/`--help`). See
[PARAMETER_MATRIX.md#core-to-core-analysis-mode](PARAMETER_MATRIX.md#core-to-core-analysis-mode) for the full flag
bounds, syntax/arity rules, and conflict diagnostics, and
[API.md#sweep-envelope-contract-schema-1](API.md#sweep-envelope-contract-schema-1) for schema-1 sweep transport and
checkpointing.

Core-to-core mode defaults to three measured loops (`--count 3`, matching the three-loop default across all
count-supporting modes). At the default 1,000 sample windows per scenario and loop (`--latency-samples 1000`), the 1 ms
target represents about 9 seconds of sampling across three scenarios and three loops; continuous headlines add about
2.25 seconds, and final warmups, per-scenario calibration, thread startup, and scheduler effects add further time. Bare
`-C` therefore intentionally runs longer for immediate loop median and CV/MAD repeatability evidence; pass
`--latency-samples 0` to disable sample windows when only the continuous headline is needed.

In sweep mode (`configuration.base_mode: "analyze_core2core"`), `classify_core_to_core_completion()`
(`src/core/sweep/sweep_runner.cpp`) increments `completed_runs` only when the nested result satisfies
`mode == "analyze_core2core"`, `schema_version == 3`, `status == "complete"`, `results_complete == true`, and
`run_accepted == true`; partial, interrupted, unsupported, and failed entries remain auditable in `runs[]` without
counting toward `completed_runs`.

Examples:

```bash
memory_benchmark -C --count 5 --output core2core.json
memory_benchmark -C --count 3 --latency-samples 0 --output - >core2core.json 2>core2core.log
memory_benchmark -C --count 3 --sweep latency-samples=500,1000,2000 --output core2core_sweep.json
```

---

## 10. Comparability With Older Results

Archived 0.53.x/0.57.x core-to-core files used fixed 20,000/1,000,000/2,000 work and fixed scenario order. Versions
0.58.0 through 0.61.0 used the calibrated/balanced v2 methodology with 64-byte token/control separation. Version 0.61.1
advanced the methodology identity to v3 for the corrected 128-byte isolation boundary with JSON schema 2. The current
implementation advances the methodology to `core2core-v4-arm64-calibrated-balanced-128b-audited` and unified top-level
JSON schema 3, preserving the 128-byte isolation layout and ARM64 acquire/release kernels while adding `build_manifest`,
start/end host `environment`, Mach `cpu_raw` timing (`calibration_cpu_raw`, `headline_cpu_raw`,
`sample_window_delta_ticks[]`), bounded loop `checkpoint_lifecycle`, `run_accepted`, and `--latency-samples 0` support.

JSON schema version and measurement methodology are separate contracts: schema 3 serializes the audit data but does not
itself calibrate work, identify the isolation layout, or define the measurement procedure. Use `methodology_version`,
not schema version alone, to decide comparability, and do not merge populations with different methodology identifiers
without explicitly labeling and justifying that difference.

Older result files remain useful as historical observations. Their hardware-specific values should not be read as
validation of current affinity behavior, current scheduler placement, or current-methodology duration quality.

---

## 11. Testing and Verification

Relevant deterministic coverage includes:

- work-plan targets derived from an excluded pilot and exact duration-window boundary classification;
- responder-work overflow rejection before thread startup;
- scenario-order rotation and `scenario_order_balance_complete`;
- loop-record sample ranges (`sample_window_range`) and `sample_window_delta_ticks[]` aligned with `samples_ns`, plus
  `--latency-samples 0` behavior;
- CLI short/long options, `--option=value` syntax, duplicate flag rejection, supported sweeps (`count`, `latency-samples`),
  duplicate sweep-key and direct-vs-sweep conflict rejection, and run-count guards;
- calibrated console/audit messages;
- `CoreToCoreRunnerTestHooks`, Mach `cpu_raw` capture, bounded `K=max(1,ceil(loop_count/8))` checkpoints, checkpoint
  failure (`checkpoint-write-failed` -> `run_accepted: false`), and graceful interruption handling;
- schema-3 work plans, loop records, completion fields, nullable values, `run_accepted`, and affinity interpretability;
- `SweepRunnerTest` (`tests/test_sweep_runner.cpp`) coverage of `classify_core_to_core_completion()`.

The runner integration test checks responder cleanup when initiator startup fails and real two-thread execution with
`--latency-samples 0` and positive sample counts. Executable CLI integration tests (`tests/test_executable_cli.cpp`) and
the standalone Tier 1–4 acceptance suite (`tests/test_core_to_core_e2e_acceptance.py`) exercise the real two-thread ARM64
handoff and verify calibrated schema-3 JSON output, bounded checkpoints, sweep completion metadata, stdout routing, and
graceful `SIGINT`/`SIGTERM` interruption.

Independent artifact verification is provided by `script-examples/verify_core_to_core_result.py` (see
[API.md#independent-core-to-core-artifact-verifier](API.md#independent-core-to-core-artifact-verifier) for CLI options,
bounds, verified invariants, and exit codes), tested against the golden schema-3 fixture
`tests/fixtures/core2core-schema-v3-complete-current.json` and semantic/tamper mutations in
`tests/test_core_to_core_verifier.py` (`make test-core2core-verifier`, wired into `make test-all`). These paths cover
both pure contract logic and hardware/runtime-sensitive behavior.

For manual validation, prefer several loops and inspect:

- all three scenario work plans;
- `duration_quality` for every completed headline;
- headline CV/MAD rather than only one median;
- per-loop hint outcomes;
- command/sweep completion metadata;
- affinity interpretability before comparing hint scenarios.

---

## 12. Limitations

1. **No hard core pinning:** macOS may place or migrate either worker; exact P-P, P-E, E-E, cluster, or die paths are not
   selected by this tool.
2. **Affinity tags are advisory:** an applied call is not proof of a physical placement, and a rejected call makes the
   affinity-scenario comparison uninterpretable.
3. **One-way latency is derived:** half round trip assumes symmetric directions.
4. **Sample windows average many handoffs:** their statistics describe window means, not instantaneous single-handoff
   values or fine-grained handoff tails.
5. **System state matters:** thermal state, frequency policy, background load, and scheduler activity can move both
   headline and sample-window means. Calibration targets a duration but does not normalize or guarantee it, and it does
   not normalize environmental noise.
6. **No topology annotation:** the mode does not record the actual core type, cluster, or die used during a window.
7. **macOS/Apple Silicon implementation:** Mach thread policy, pthread QoS, Mach timing, and ARM64 assembly make the
   current implementation platform-specific.

---

## Appendix A — Constants

| Constant | Value | Meaning |
|---|---:|---|
| `CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES` | 128 | Token/control alignment and minimum slot separation |
| `CORE_TO_CORE_DEFAULT_LOOP_COUNT` | 3 | Core-to-core-only default measured loop count |
| `CORE_TO_CORE_DEFAULT_LATENCY_SAMPLE_COUNT` | 1,000 | Default sample windows per scenario/loop |
| `CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS` | 1,000,000 | Excluded warmup before each scenario pilot |
| `CORE_TO_CORE_CALIBRATION_ROUND_TRIPS` | 100,000 | Excluded timed pilot work |
| `CORE_TO_CORE_WARMUP_TARGET_SECONDS` | 0.025 | Final warmup duration target |
| `CORE_TO_CORE_HEADLINE_TARGET_SECONDS` | 0.250 | Continuous headline duration target |
| `CORE_TO_CORE_HEADLINE_MIN_SECONDS` | 0.100 | Intended headline lower bound |
| `CORE_TO_CORE_HEADLINE_MAX_SECONDS` | 0.300 | Intended headline upper bound |
| `CORE_TO_CORE_SAMPLE_TARGET_SECONDS` | 0.001 | Separate sample-window target |
| `CORE_TO_CORE_WARMUP_ROUND_TRIPS` | 20,000 | Final warmup minimum |
| `CORE_TO_CORE_HEADLINE_ROUND_TRIPS` | 1,000,000 | Continuous headline minimum |
| `CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS` | 2,000 | Sample-window minimum |
| `CORE_TO_CORE_MAX_ROUND_TRIPS` | 100,000,000 | Independent cap for each resolved phase count |
| `CORE_TO_CORE_CV_WARNING_PCT` | 7.5 | Headline repeatability warning threshold |
| `CORE_TO_CORE_JSON_SCHEMA_VERSION` | 3 | Core-to-core schema version |
| `CORE_TO_CORE_METHODOLOGY_VERSION` | `core2core-v4-arm64-calibrated-balanced-128b-audited` | Methodology identifier |
| `CORE_TO_CORE_COMPONENT_IDENTITY_VERSION` | `core2core-components-v1` | Component identity version |
| `CORE_TO_CORE_ASM_PROTOCOL_VERSION` | `core2core-arm64-ldar-stlr-128b-v1` | ARM64 acquire/release 128B protocol version |
| `CORE_TO_CORE_SCHEDULE_POLICY` | `cyclic-latin-square-across-count-loops` | Scenario order rotation policy |
| `CORE_TO_CORE_RUN_POLICY_VERSION` | `bounded-loop-snapshots-v1` | Bounded completed-loop checkpoint policy |

---

## Appendix B — Source Map

For the complete file-by-file module inventory, see
[PROJECT_STRUCTURE.md#22-srccore_to_core--standalone-core-to-core-latency-mode](PROJECT_STRUCTURE.md#22-srccore_to_core--standalone-core-to-core-latency-mode)
(`src/core_to_core/`), [PROJECT_STRUCTURE.md#21-srcasm--arm64-assembly-kernels](PROJECT_STRUCTURE.md#21-srcasm--arm64-assembly-kernels)
(`src/asm/core_to_core_latency.s`), [PROJECT_STRUCTURE.md#6-script-examples--run-and-plotting-helpers](PROJECT_STRUCTURE.md#6-script-examples--run-and-plotting-helpers)
(`script-examples/verify_core_to_core_result.py`), and [PROJECT_STRUCTURE.md#3-tests--test-suite](PROJECT_STRUCTURE.md#3-tests--test-suite)
(`tests/test_core_to_core_*`).
