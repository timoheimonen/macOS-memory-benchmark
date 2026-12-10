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

When a non-empty `--output` target is set, direct execution writes the in-memory audit payload even after a measurement
failure or graceful interruption, provided a payload was built. An empty direct value disables JSON. Consumers should
require `results_complete` and `run_accepted` rather than treating output presence or process success alone as proof of a
complete comparison. Parse/preflight or output-target initialization failures occur before the result state exists and
leave a requested stdout target empty.

For ordinary direct file targets, `snapshot_interval_loops = K = max(1, ceil(loop_count / 8))`: atomic `"progress"`
snapshots are written after every `K`th completed loop when `loop_index + 1 < loop_count` (at most eight progress
writes), followed by one `"terminal"` snapshot (`checkpoint_lifecycle`, `run_policy_version: "bounded-loop-snapshots-v1"`).
A file checkpoint failure is terminal and never retried (`checkpoint_failed = true`, `reason_code = "checkpoint-write-failed"`,
`run_accepted = false`, `EXIT_FAILURE`). Exact target `--output -` skips intermediate snapshot serialization
(`stdout_intermediate_checkpoints_are_lazy: true`) and emits the same schema-3 object once to stdout while routing the
runtime banner, progress, report, and diagnostics to stderr. Every other non-empty value is a file target, including
`./-` and flag-shaped names such as `-G`.

---

## 8. JSON Schema 3

The mode identifier is top-level `mode: "analyze_core2core"` with `schema_version: 3` and
`methodology_version: "core2core-v4-arm64-calibrated-balanced-128b-audited"`. The following is an abbreviated structural
excerpt showing all 22 top-level keys in exact serialized order; remaining scenario entries, loop records, sample-array
members, and detailed environment/statistical fields are abbreviated.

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
  "build_manifest": {
    "manifest_version": 1,
    "status": "available",
    "reason_code": "valid",
    "binary_sha256": "<64-hex-sha256>"
  },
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
    "headline_duration_window_seconds": {
      "minimum": 0.1,
      "maximum": 0.3
    },
    "sample_window_target_seconds": 0.001,
    "scenario_schedule": "cyclic-latin-square-across-count-loops",
    "headline_aggregate": "median-p50",
    "repeatability_cv_warning_pct": 7.5,
    "output_file": "core2core.json",
    "argv": ["./memory_benchmark", "-C", "--count", "3", "--latency-samples", "2", "-o", "core2core.json"],
    "resolved_sources": {
      "count": "explicit",
      "latency_samples": "explicit"
    }
  },
  "timing": {
    "mach_timebase": {
      "numer": 125,
      "denom": 3
    }
  },
  "scenarios": [
    {
      "name": "no_affinity_hint",
      "status": "measured",
      "status_reason": null,
      "planned_loops": 3,
      "completed_loops": 3,
      "work_plan": {
        "calibrated": true,
        "calibration_warmup_round_trips": 1000000,
        "calibration_round_trips": 100000,
        "calibration_elapsed_seconds": 0.01,
        "calibration_round_trip_ns": 100.0,
        "warmup_round_trips": 250000,
        "headline_round_trips": 2500000,
        "sample_window_round_trips": 10000
      },
      "calibration_cpu_raw": {
        "start_ticks": "100000",
        "stop_ticks": "102400",
        "delta_ticks": "2400",
        "timebase_numer": 125,
        "timebase_denom": 3
      },
      "round_trip_ns": {
        "values": [99.0, 100.0, 101.0],
        "statistics": {
          "sample_count": 3,
          "average": 100.0,
          "min": 99.0,
          "max": 101.0,
          "median": 100.0,
          "p90": 100.8,
          "p95": 100.9,
          "p99": 100.98,
          "stddev": 1.0,
          "coefficient_of_variation_pct": 1.0,
          "median_absolute_deviation": 1.0
        }
      },
      "headline_round_trip_ns": 100.0,
      "headline_statistic": "median-p50",
      "one_way_estimate_ns": {
        "values": [49.5, 50.0, 50.5],
        "statistics": {
          "sample_count": 3,
          "average": 50.0,
          "min": 49.5,
          "max": 50.5,
          "median": 50.0,
          "p90": 50.4,
          "p95": 50.45,
          "p99": 50.49,
          "stddev": 0.5,
          "coefficient_of_variation_pct": 1.0,
          "median_absolute_deviation": 0.5
        }
      },
      "samples_ns": {
        "values": [100.2, 99.8],
        "statistics": {"sample_count": 2, "median": 100.0}
      },
      "thread_hints": {
        "qos_requested": true,
        "affinity_requested": false,
        "initiator_affinity_tag": 0,
        "responder_affinity_tag": 0,
        "all_measured_initiator_qos_applied": true,
        "all_measured_responder_qos_applied": true,
        "all_measured_initiator_affinity_applied": false,
        "all_measured_responder_affinity_applied": false
      },
      "loop_records": [
        {
          "loop_index": 0,
          "order_position": 0,
          "status": "measured",
          "status_reason": null,
          "headline_elapsed_seconds": 0.2475,
          "headline_cpu_raw": {
            "start_ticks": "200000",
            "stop_ticks": "6140000",
            "delta_ticks": "5940000",
            "timebase_numer": 125,
            "timebase_denom": 3
          },
          "round_trip_ns": 99.0,
          "one_way_estimate_ns": 49.5,
          "duration_quality": "within-target-window",
          "sample_window_range": {"start_index": 0, "count": 2},
          "sample_window_delta_ticks": ["24048", "23952"],
          "thread_hints": {
            "initiator": {
              "qos_applied": true,
              "qos_code": 0,
              "affinity_requested": false,
              "affinity_applied": false,
              "affinity_code": 0,
              "affinity_tag": 0
            },
            "responder": {
              "qos_applied": true,
              "qos_code": 0,
              "affinity_requested": false,
              "affinity_applied": false,
              "affinity_code": 0,
              "affinity_tag": 0
            }
          }
        }
      ]
    }
  ],
  "status": "complete",
  "reason_code": "complete",
  "results_complete": true,
  "run_accepted": true,
  "counters": {
    "planned_scenarios": 3,
    "completed_scenarios": 3,
    "planned_loops": 3,
    "attempted_loops": 3,
    "completed_loops": 3,
    "planned_measurements": 9,
    "attempted_measurements": 9,
    "terminal_measurements": 9,
    "measured_measurements": 9,
    "planned_round_trips": "34500000",
    "completed_round_trips": "34500000"
  },
  "interruption_requested": false,
  "scenario_order_balance_complete": true,
  "diagnostic": null,
  "interpretation": {
    "hard_pinning_supported": false,
    "affinity_tags_are_hints": true,
    "affinity_hint_comparison_interpretable": false,
    "shared_state_isolation_bytes": 128,
    "sample_windows_run_as_separate_pass_after_headline": true,
    "comparability_requires": [
      "same-methodology-version",
      "same-asm-protocol-version",
      "same-work-plan",
      "same-software-version",
      "sufficiently-similar-hardware",
      "sufficiently-similar-thermal-and-power-state"
    ]
  },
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
  "environment": {
    "processor_name": "<processor-name>",
    "macos_version": "<os-version>",
    "logical_core_count": 10,
    "start": {"thermal_state": "nominal"},
    "end": {"thermal_state": "nominal"}
  },
  "quality_warnings": [],
  "execution_time_sec": 4.2
}
```

The numbers are structural examples, not recorded performance results. Only the first of three scenario entries and its
first loop record are shown, and `build_manifest`, `environment`, and `samples_ns.statistics` are abbreviated;
`samples_ns.statistics` contains the full 11-key common statistics set whenever `values` is non-empty (and `null` when
`latency_samples == 0` or no measured loops exist).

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
unavailable results from real measured latency.

### 8.3 Completion metadata

For comparisons, require `schema_version == 3`, `mode == "analyze_core2core"`,
`methodology_version == "core2core-v4-arm64-calibrated-balanced-128b-audited"`, `status == "complete"`,
`results_complete == true`, and `run_accepted == true`. For affinity-scenario interpretation, additionally require
`interpretation.affinity_hint_comparison_interpretable == true` and retain the caveat that no physical core IDs are
controlled.

---

## 9. CLI and Sweep Behavior

```text
memory_benchmark -C [options]
memory_benchmark --analyze-core2core [options]

Options:
  -r, --count <n>             Measured loop count (core-to-core default: 3)
  -n, --latency-samples <n>   Separate sample windows per scenario/loop (`0` disables; default: 1000)
  -o, --output <target>       Exact - for final stdout JSON; empty disables direct JSON
  -S, --sweep <key=a,b>       Sweep count or latency-samples
  -X, --sweep-max-runs <n>    Generated-run guard (default: 256)
  -h, --help                  Print help
```

Standard benchmark options are rejected in this standalone mode with a concise single-line stderr diagnostic naming the
offending option (`Unsupported option '<token>': ...`) without dumping the full usage text. Built on the shared
descriptor-driven CLI parser (`src/core/config/cli_parser.h` / `.cpp`), long value-taking options accept both
space-separated (`--count 5`, `--output -`) and inline (`--count=5`, `--output=-`, `--sweep=count=1,2`) forms, while
inline values on boolean/mode flags (`--analyze-core2core=1`, `--help=1`), single-dash inline forms (`-r=5`), and
duplicate single-occurrence flags (including `-C` and `-h`) are rejected. `-h`/`--help` runs full syntactic, whitelist,
duplicate, missing-value, and value-parse checks before printing human-facing help to stdout and exiting `0` (including
with `--output -`). Sweep mode requires `--output`, supports only `count` and `latency-samples`, and forms their
Cartesian product. Each sweep parameter key may appear only once (duplicates fail with
`sweep parameter specified more than once: <key>`), and combining a direct flag (`--count` or `--latency-samples`) with
`--sweep` for the same key is rejected as a conflict (`Cannot specify both --<opt> and --sweep <key>`).

Core-to-core mode defaults to three measured loops (matching the three-loop default across all count-supporting modes).
At the default 1,000 sample windows per scenario and loop, the 1 ms target represents about 9 seconds of sampling
across three scenarios and three loops. Continuous headlines add about 2.25 seconds, and final warmups, per-scenario
calibration, thread startup, and scheduler effects add further time. Bare `-C` therefore intentionally runs longer
for immediate loop median and CV/MAD repeatability evidence; pass `--latency-samples 0` to disable sample windows when
only the continuous headline is needed.

Examples:

```bash
memory_benchmark -C --count 5 --output core2core.json
memory_benchmark --analyze-core2core --count 3 --latency-samples 2000 --output core2core_deep.json
memory_benchmark -C --count 1 --latency-samples 1 --output - >core2core.json 2>core2core.log
memory_benchmark -C --count 3 --sweep latency-samples=500,1000,2000 --output core2core_sweep.json
memory_benchmark -C --sweep latency-samples=500,1000 --output - >core2core_sweep.json 2>core2core_sweep.log
```

Core-to-core sweep mode requires a non-empty `--output <target>`; an empty value is missing/invalid. Exact `-` emits one
final envelope on stdout and routes the human transcript to stderr. Every other non-empty value is a file target,
including `./-` and flag-shaped names such as `-G`.

A real-file core-to-core sweep is written through the atomic temporary-file-and-rename path after every attempted run,
without an additional outer final write or checkpoint retry. An empty run plan or a stop observed before a run also
checkpoints a terminal envelope without adding a `runs[]` entry or incrementing `attempted_runs`. A stdout sweep
performs the same logical checkpoint transitions without invoking the lazy checkpoint builder, then emits one terminal
envelope. The envelope records `configuration.sweep_schema_version: 1`, `status`, `status_reason`, `planned_runs`,
`attempted_runs`,
`completed_runs`, and `conclusions_valid`. Every run entry has its own `status` and `status_reason`. Only entries whose
nested `mode == "analyze_core2core"`, `schema_version == 3`, `status == "complete"`, `results_complete == true`, and
`run_accepted == true` increment `completed_runs` (`classify_core_to_core_completion` in
`src/core/sweep/sweep_runner.cpp`); partial, interrupted, unsupported, and failed entries remain auditable but do not. An
interruption or later failure therefore does not erase previously checkpointed runs. The authoritative schema-1 sweep
acceptance predicate is exactly `status == "complete" && conclusions_valid == true`. Producers maintain
`completed_runs == planned_runs` for an envelope satisfying that predicate; consumers may check the equality separately as
a defensive consistency check, but it is not an additional completeness condition.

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

Independent artifact verification is provided by `script-examples/verify_core_to_core_result.py` (with `--binary`,
`--require-raw-timing`, and `--max-work`, default `1,000,000`), tested against the golden schema-3 fixture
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

| File | Role |
|---|---|
| `src/core_to_core/core_to_core_latency.h` | Public configuration, status, work-plan, loop-record, and result types |
| `src/core_to_core/core_to_core_latency_internal.h` | Planner/scheduler/runner testable interface (`CoreToCoreRunnerTestHooks`) |
| `src/core_to_core/core_to_core_latency_runner.cpp` | Calibration, worker execution, schedule, bounded checkpoints, statistics, and console report |
| `src/core_to_core/core_to_core_latency_cli.cpp` | Descriptor-driven standalone parsing (`cli_parser.h`), `--latency-samples 0` support, sweep/conflict validation, exception containment, command output-session ownership, and signal-mask setup |
| `src/core_to_core/core_to_core_latency_json.h` / `.cpp` | Schema 3 serialization (22 top-level keys, `build_manifest`, `environment`, Mach `cpu_raw`, `checkpoint_lifecycle`, and affinity interpretability) |
| `src/core_to_core/core_to_core_sweep_runner.h` / `.cpp` | Cartesian sweep execution, logical checkpoints, and final-envelope retention |
| `src/core/audit/build_manifest.h` / `.cpp` | Runtime provenance manifest builder (`build_runtime_provenance_manifest_json`) |
| `src/core/audit/checkpoint_policy.h` | Bounded loop checkpoint cadence (`K=max(1,ceil(N/8))`) and `checkpoint_lifecycle` builder |
| `src/core/audit/host_environment.h` / `.mm` | Start/end `NSProcessInfo` thermal/power/memory snapshot and runtime executable SHA-256 |
| `src/core/config/cli_parser.cpp` | Shared descriptor-driven CLI option parser and error formatter |
| `src/core/config/constants.h` | Shared-state isolation and core-to-core methodology/schema-3 constants |
| `src/core/config/sweep_utils.cpp` | Shared sweep-value parsing and Cartesian run-count validation |
| `src/core/sweep/sweep_runner.cpp` | Shared sweep engine and Schema-3 `classify_core_to_core_completion()` |
| `src/asm/core_to_core_latency.s` | ARM64 initiator/responder hot loops |
| `src/output/console/messages/core_to_core_messages.cpp` | User-facing core-to-core messages |
| `src/output/json/json_output/file_writer.cpp` | Shared atomic temporary-file-and-rename writer |
| `src/output/json/json_output/json_output_session.cpp` | File/stdout target ownership, lazy checkpoint dispatch, and human-stream routing |
| `script-examples/verify_core_to_core_result.py` | Independent Python schema-3 direct and schema-1 sweep artifact verifier |
| `script-examples/cpu_verify_common.py` | Shared strict JSON, Mach timing, statistics, manifest, environment, and sweep checks |
| `tests/test_cli_parser.cpp` | Shared CLI option parser and `--option=value` coverage |
| `tests/test_core_to_core_cli.cpp` | CLI (`--latency-samples 0`) and sweep/conflict validation coverage |
| `tests/test_messages.cpp` (`CoreToCoreMessagesTest`) | Console message contract coverage |
| `tests/test_core_to_core_runner.cpp` | Calibration, schedule, `CoreToCoreRunnerTestHooks`, bounded checkpoints, and hardware integration coverage |
| `tests/test_json_schema.cpp` | Core-to-core schema-3 and audit-trail coverage |
| `tests/test_sweep_runner.cpp` | `classify_core_to_core_completion()` schema-3 coverage |
| `tests/test_executable_cli.cpp` | Executable-level CLI and live `-C` direct/sweep integration coverage |
| `tests/test_core_to_core_verifier.py` | Independent verifier unit, fixture, lifecycle, sweep, and tamper-mutation suite |
| `tests/test_core_to_core_e2e_acceptance.py` | Standalone Tier 1–4 live-binary core-to-core E2E acceptance suite |
