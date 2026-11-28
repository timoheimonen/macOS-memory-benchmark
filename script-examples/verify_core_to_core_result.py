#!/usr/bin/env python3
"""Verify one standalone analyze-core2core schema-3 artifact or schema-1 sweep
envelope independently of the C++ producer.

Usage:
  python3 script-examples/verify_core_to_core_result.py result.json [--binary memory_benchmark] [--require-raw-timing] [--max-work N]
Exit 0: consistent accepted artifact; 1: inconsistent or unaccepted; 2: unsupported.
"""

import math
import sys

from cpu_verify_common import (
    _VALUE_OPTIONS,
    DEFAULT_MAX_WORK,
    MAX_SAFE_INT,
    U32,
    VALID_MEASUREMENT_STATUSES,
    Budget,
    Rejected,
    argv_present_flags,
    check_checkpoint_lifecycle,
    check_environment,
    check_manifest,
    check_resolved_sources,
    check_run_acceptance,
    check_statistics_block,
    close,
    compute_statistics,
    enforce_require_raw_timing,
    equal,
    hash_binary,
    integer,
    require,
    run_verifier_cli,
    verify_cpu_raw_timing,
    verify_sweep_envelope,
)

SCHEMA_VERSION = 3
MODE_NAME = "analyze_core2core"
METHODOLOGY_VERSION = "core2core-v4-arm64-calibrated-balanced-128b-audited"
INT32_MAX = 2_147_483_647

MIN_WARMUP_ROUND_TRIPS = 20_000
MIN_HEADLINE_ROUND_TRIPS = 1_000_000
MIN_SAMPLE_WINDOW_ROUND_TRIPS = 2_000
MAX_ROUND_TRIPS_PER_PHASE = 100_000_000
CALIBRATION_WARMUP_ROUND_TRIPS = 1_000_000
CALIBRATION_ROUND_TRIPS = 100_000
WARMUP_TARGET_SECONDS = 0.025
HEADLINE_TARGET_SECONDS = 0.250
HEADLINE_MIN_SECONDS = 0.100
HEADLINE_MAX_SECONDS = 0.300
SAMPLE_WINDOW_TARGET_SECONDS = 0.001
REPEATABILITY_CV_WARNING_PCT = 7.5
SHARED_STATE_ISOLATION_BYTES = 128

EXPECTED_TOP_LEVEL_KEYS = frozenset({
    "schema_version",
    "mode",
    "methodology_version",
    "component_identities",
    "software",
    "build_manifest",
    "configuration",
    "timing",
    "scenarios",
    "status",
    "reason_code",
    "results_complete",
    "run_accepted",
    "counters",
    "interruption_requested",
    "scenario_order_balance_complete",
    "diagnostic",
    "interpretation",
    "checkpoint_lifecycle",
    "environment",
    "quality_warnings",
    "execution_time_sec",
})

EXPECTED_COMPONENTS = {
    "version": "core2core-components-v1",
    "asm_protocol_version": "core2core-arm64-ldar-stlr-128b-v1",
    "schedule_policy": "cyclic-latin-square-across-count-loops",
    "run_policy_version": "bounded-loop-snapshots-v1",
}

EXPECTED_CONFIG_KEYS = frozenset({
    "loop_count",
    "latency_samples",
    "minimum_warmup_round_trips",
    "minimum_headline_round_trips",
    "minimum_sample_window_round_trips",
    "maximum_round_trips_per_phase",
    "calibration_warmup_round_trips",
    "calibration_round_trips",
    "warmup_target_seconds",
    "headline_target_seconds",
    "headline_duration_window_seconds",
    "sample_window_target_seconds",
    "scenario_schedule",
    "headline_aggregate",
    "repeatability_cv_warning_pct",
    "output_file",
    "argv",
    "resolved_sources",
})

EXPECTED_RESOLVED_SOURCE_TOKENS = {
    "count": ("explicit", "default", "sweep"),
    "latency_samples": ("explicit", "default", "sweep"),
}

C2C_FLAG_MAP = {
    "count": ("-r", "--count"),
    "latency_samples": ("-n", "--latency-samples"),
}

CANONICAL_SCENARIOS = (
    ("no_affinity_hint", False, 0, 0),
    ("same_affinity_tag", True, 1, 1),
    ("different_affinity_tags", True, 1, 2),
)

EXPECTED_SCENARIO_KEYS = frozenset({
    "name",
    "status",
    "status_reason",
    "planned_loops",
    "completed_loops",
    "work_plan",
    "calibration_cpu_raw",
    "round_trip_ns",
    "headline_round_trip_ns",
    "headline_statistic",
    "one_way_estimate_ns",
    "samples_ns",
    "thread_hints",
    "loop_records",
})

EXPECTED_WORK_PLAN_KEYS = frozenset({
    "calibrated",
    "calibration_warmup_round_trips",
    "calibration_round_trips",
    "calibration_elapsed_seconds",
    "calibration_round_trip_ns",
    "warmup_round_trips",
    "headline_round_trips",
    "sample_window_round_trips",
})

EXPECTED_LOOP_RECORD_KEYS = frozenset({
    "loop_index",
    "order_position",
    "status",
    "status_reason",
    "headline_elapsed_seconds",
    "headline_cpu_raw",
    "round_trip_ns",
    "one_way_estimate_ns",
    "duration_quality",
    "sample_window_range",
    "sample_window_delta_ticks",
    "thread_hints",
})

EXPECTED_COMPARABILITY = [
    "same-methodology-version",
    "same-asm-protocol-version",
    "same-work-plan",
    "same-software-version",
    "sufficiently-similar-hardware",
    "sufficiently-similar-thermal-and-power-state",
]


def calculate_duration_scaled_count(
    pilot_duration_seconds,
    pilot_count,
    target_duration_seconds,
    minimum_count,
    maximum_count=MAX_ROUND_TRIPS_PER_PHASE,
):
    """Recompute NumericUtils::calculate_duration_scaled_count (quantum=1)."""
    if (
        type(pilot_duration_seconds) not in (int, float)
        or not math.isfinite(pilot_duration_seconds)
        or pilot_duration_seconds <= 0.0
        or pilot_count <= 0
        or minimum_count <= 0
        or maximum_count < minimum_count
    ):
        return 0
    scaled = float(pilot_count) * float(target_duration_seconds) / float(pilot_duration_seconds)
    count = maximum_count if scaled >= float(maximum_count) else math.ceil(scaled)
    return max(count, minimum_count)


def classify_duration_quality(elapsed_seconds):
    """Classify headline duration relative to [HEADLINE_MIN_SECONDS, HEADLINE_MAX_SECONDS]."""
    if type(elapsed_seconds) not in (int, float) or not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0.0:
        return "invalid-elapsed"
    if elapsed_seconds < HEADLINE_MIN_SECONDS:
        return "below-target-window"
    if elapsed_seconds > HEADLINE_MAX_SECONDS:
        return "above-target-window"
    return "within-target-window"


def _check_thread_hint_side(hint, reason="thread-hints-invalid"):
    require(
        isinstance(hint, dict)
        and set(hint.keys())
        == {"qos_applied", "qos_code", "affinity_requested", "affinity_applied", "affinity_code", "affinity_tag"},
        reason,
    )
    require(type(hint["qos_applied"]) is bool, reason)
    require(type(hint["qos_code"]) is int, reason)
    require(type(hint["affinity_requested"]) is bool, reason)
    require(type(hint["affinity_applied"]) is bool, reason)
    require(type(hint["affinity_code"]) is int, reason)
    require(type(hint["affinity_tag"]) is int, reason)


def _check_value_stats_block(block, reason="aggregate-invalid"):
    require(isinstance(block, dict) and set(block.keys()) == {"values", "statistics"}, reason)
    require(isinstance(block["values"], list), reason)
    for v in block["values"]:
        require(type(v) in (int, float) and math.isfinite(v), reason)


def _check_timebase_matches(raw, run_numer, run_denom):
    if raw is None:
        return
    require(run_numer is not None and run_denom is not None, "timebase-mismatch")
    equal(integer(raw.get("timebase_numer"), maximum=U32), run_numer, "timebase-mismatch")
    equal(integer(raw.get("timebase_denom"), maximum=U32), run_denom, "timebase-mismatch")


def _env_snapshot_non_nominal(snap):
    return (
        snap["thermal_state"] not in ("nominal", "unavailable")
        or (snap["low_power_mode_available"] and snap["low_power_mode_enabled"])
    )


def _extract_argv_output_target(argv):
    """Return the effective -o / --output value from argv, or None if absent."""
    out_val = None
    seen = False
    idx = 1
    while idx < len(argv):
        tok = argv[idx]
        if tok.startswith("--") and "=" in tok:
            opt, val = tok.split("=", 1)
            if opt == "--output":
                require(not seen, "configuration-invalid")
                seen = True
                out_val = val
            idx += 1
            continue
        if tok in ("-o", "--output"):
            require(not seen, "configuration-invalid")
            require(idx + 1 < len(argv), "configuration-invalid")
            seen = True
            out_val = argv[idx + 1]
            idx += 2
            continue
        if tok in _VALUE_OPTIONS:
            idx += 2
        else:
            idx += 1
    return out_val


def verify_single(
    doc,
    binary=None,
    require_raw=False,
    budget=None,
    binary_digest=None,
    max_work=DEFAULT_MAX_WORK,
    allow_sweep_nested=False,
):
    """Verify a single analyze_core2core schema-3 artifact."""
    require(isinstance(doc, dict), "invalid-input")
    if type(doc.get("schema_version")) is not int or doc["schema_version"] != SCHEMA_VERSION:
        raise Rejected("unsupported-schema", True)
    if doc.get("mode") != MODE_NAME:
        raise Rejected("unsupported-mode", True)
    if doc.get("methodology_version") != METHODOLOGY_VERSION:
        raise Rejected("unsupported-methodology", True)

    require(set(doc.keys()) == EXPECTED_TOP_LEVEL_KEYS, "top-level-keys-invalid")

    if budget is None:
        budget = Budget(max_work)
    work_before = budget.remaining

    equal(doc.get("component_identities"), EXPECTED_COMPONENTS, "component-mismatch")

    sw = doc.get("software")
    require(isinstance(sw, dict) and set(sw.keys()) == {"version", "timestamp"}, "software-invalid")
    require(isinstance(sw["version"], str) and len(sw["version"]) > 0, "software-invalid")
    require(isinstance(sw["timestamp"], str) and len(sw["timestamp"]) > 0, "software-invalid")

    diag = doc.get("diagnostic")
    require(diag is None or (isinstance(diag, str) and len(diag) > 0), "diagnostic-invalid")

    exec_sec = doc.get("execution_time_sec")
    require(type(exec_sec) in (int, float) and math.isfinite(exec_sec) and exec_sec >= 0.0, "elapsed-invalid")

    cfg = doc.get("configuration")
    require(isinstance(cfg, dict), "configuration-invalid")
    require(set(cfg.keys()) == EXPECTED_CONFIG_KEYS, "configuration-invalid")
    loop_count = integer(cfg.get("loop_count"), maximum=INT32_MAX)
    require(loop_count >= 1, "configuration-invalid")
    latency_samples = integer(cfg.get("latency_samples"), maximum=INT32_MAX)
    equal(cfg.get("minimum_warmup_round_trips"), MIN_WARMUP_ROUND_TRIPS, "configuration-invalid")
    equal(cfg.get("minimum_headline_round_trips"), MIN_HEADLINE_ROUND_TRIPS, "configuration-invalid")
    equal(cfg.get("minimum_sample_window_round_trips"), MIN_SAMPLE_WINDOW_ROUND_TRIPS, "configuration-invalid")
    equal(cfg.get("maximum_round_trips_per_phase"), MAX_ROUND_TRIPS_PER_PHASE, "configuration-invalid")
    equal(cfg.get("calibration_warmup_round_trips"), CALIBRATION_WARMUP_ROUND_TRIPS, "configuration-invalid")
    equal(cfg.get("calibration_round_trips"), CALIBRATION_ROUND_TRIPS, "configuration-invalid")
    close(cfg.get("warmup_target_seconds"), WARMUP_TARGET_SECONDS, "configuration-invalid")
    close(cfg.get("headline_target_seconds"), HEADLINE_TARGET_SECONDS, "configuration-invalid")
    hdw = cfg.get("headline_duration_window_seconds")
    require(isinstance(hdw, dict) and set(hdw.keys()) == {"minimum", "maximum"}, "configuration-invalid")
    close(hdw.get("minimum"), HEADLINE_MIN_SECONDS, "configuration-invalid")
    close(hdw.get("maximum"), HEADLINE_MAX_SECONDS, "configuration-invalid")
    close(cfg.get("sample_window_target_seconds"), SAMPLE_WINDOW_TARGET_SECONDS, "configuration-invalid")
    equal(cfg.get("scenario_schedule"), EXPECTED_COMPONENTS["schedule_policy"], "configuration-invalid")
    equal(cfg.get("headline_aggregate"), "median-p50", "configuration-invalid")
    close(cfg.get("repeatability_cv_warning_pct"), REPEATABILITY_CV_WARNING_PCT, "configuration-invalid")
    require(isinstance(cfg.get("output_file"), str), "configuration-invalid")
    require(
        isinstance(cfg.get("argv"), list) and all(isinstance(a, str) for a in cfg["argv"]),
        "configuration-invalid",
    )
    resolved = cfg.get("resolved_sources")
    check_resolved_sources(
        resolved,
        cfg,
        EXPECTED_RESOLVED_SOURCE_TOKENS,
        C2C_FLAG_MAP,
    )
    if allow_sweep_nested:
        require(any(v == "sweep" for v in resolved.values()), "resolved-sources-invalid")
        equal(cfg["output_file"], "", "sweep-nested-output-file-mismatch")
    else:
        require("sweep" not in resolved.values(), "resolved-sources-invalid")
    argv = cfg["argv"]
    if argv:
        flags = argv_present_flags(argv)
        argv_out = _extract_argv_output_target(argv)
        if allow_sweep_nested:
            require("-S" in flags or "--sweep" in flags, "configuration-invalid")
        else:
            require("-S" not in flags and "--sweep" not in flags, "configuration-invalid")
            if argv_out is None or argv_out == "":
                require(cfg["output_file"] == "", "checkpoint-policy")
            elif argv_out == "-":
                require(cfg["output_file"] == "-", "checkpoint-policy")
            else:
                require(cfg["output_file"] not in ("", "-"), "checkpoint-policy")

    env = doc.get("environment")
    check_environment(env)

    timing = doc.get("timing")
    require(isinstance(timing, dict) and set(timing.keys()) == {"mach_timebase"}, "timing-invalid")
    tb = timing["mach_timebase"]
    if tb is None:
        run_numer = None
        run_denom = None
    else:
        require(isinstance(tb, dict) and set(tb.keys()) == {"numer", "denom"}, "timing-invalid")
        run_numer = integer(tb.get("numer"), maximum=U32)
        run_denom = integer(tb.get("denom"), maximum=U32)
        require(run_numer > 0 and run_denom > 0, "timebase-invalid")

    scenarios = doc.get("scenarios")
    require(isinstance(scenarios, list) and len(scenarios) == len(CANONICAL_SCENARIOS), "scenario-invalid")

    doc_status = doc.get("status")
    doc_reason_code = doc.get("reason_code")
    require(isinstance(doc_reason_code, str) and len(doc_reason_code) > 0, "run-status-mismatch")

    levels = []
    global_records = []
    scenario_cv_warnings = set()
    scenario_duration_warnings = set()
    any_worker_qos_missing = False
    any_affinity_hint_missing = False
    observed_requested_affinity_hint = False
    all_requested_affinity_applied = True
    planned_round_trips_total = 0
    completed_round_trips_total = 0
    any_loop_records = False
    all_calibrated = True
    failed_or_invalid_scenarios = 0

    for s_idx, (scen, (exp_name, exp_aff_req, exp_init_tag, exp_resp_tag)) in enumerate(
        zip(scenarios, CANONICAL_SCENARIOS)
    ):
        budget(1)
        require(isinstance(scen, dict) and set(scen.keys()) == EXPECTED_SCENARIO_KEYS, "scenario-invalid")
        equal(scen.get("name"), exp_name, "scenario-order-mismatch")
        scen_status = scen.get("status")
        require(scen_status in VALID_MEASUREMENT_STATUSES, "scenario-status-invalid")
        if scen_status in ("failed", "invalid"):
            failed_or_invalid_scenarios += 1
        scen_reason = scen.get("status_reason")
        require(scen_reason is None or (isinstance(scen_reason, str) and len(scen_reason) > 0), "scenario-status-invalid")
        equal(scen.get("planned_loops"), loop_count, "scenario-invalid")
        equal(scen.get("headline_statistic"), "median-p50", "scenario-invalid")

        wp = scen.get("work_plan")
        require(isinstance(wp, dict) and set(wp.keys()) == EXPECTED_WORK_PLAN_KEYS, "work-plan-invalid")
        calibrated = wp.get("calibrated")
        require(type(calibrated) is bool, "work-plan-invalid")

        cal_raw = scen.get("calibration_cpu_raw")
        if calibrated:
            equal(wp.get("calibration_warmup_round_trips"), CALIBRATION_WARMUP_ROUND_TRIPS, "work-plan-invalid")
            equal(wp.get("calibration_round_trips"), CALIBRATION_ROUND_TRIPS, "work-plan-invalid")
            cal_elapsed = wp.get("calibration_elapsed_seconds")
            require(
                type(cal_elapsed) in (int, float) and math.isfinite(cal_elapsed) and cal_elapsed > 0.0,
                "calibration-mismatch",
            )
            _check_timebase_matches(cal_raw, run_numer, run_denom)
            levels.append(verify_cpu_raw_timing(cal_raw, cal_elapsed))
            if cal_raw is not None:
                require(integer(cal_raw["delta_ticks"], decimal=True) > 0, "calibration-mismatch")
            close(
                wp.get("calibration_round_trip_ns"),
                (float(cal_elapsed) * 1e9) / float(CALIBRATION_ROUND_TRIPS),
                "calibration-mismatch",
            )

            exp_warmup = calculate_duration_scaled_count(
                cal_elapsed, CALIBRATION_ROUND_TRIPS, WARMUP_TARGET_SECONDS, MIN_WARMUP_ROUND_TRIPS
            )
            exp_headline = calculate_duration_scaled_count(
                cal_elapsed, CALIBRATION_ROUND_TRIPS, HEADLINE_TARGET_SECONDS, MIN_HEADLINE_ROUND_TRIPS
            )
            exp_sample = calculate_duration_scaled_count(
                cal_elapsed, CALIBRATION_ROUND_TRIPS, SAMPLE_WINDOW_TARGET_SECONDS, MIN_SAMPLE_WINDOW_ROUND_TRIPS
            )
            warmup_rt = integer(wp.get("warmup_round_trips"), maximum=MAX_ROUND_TRIPS_PER_PHASE)
            headline_rt = integer(wp.get("headline_round_trips"), maximum=MAX_ROUND_TRIPS_PER_PHASE)
            sample_rt = integer(wp.get("sample_window_round_trips"), maximum=MAX_ROUND_TRIPS_PER_PHASE)
            equal(warmup_rt, exp_warmup, "work-plan-scaling-mismatch")
            equal(headline_rt, exp_headline, "work-plan-scaling-mismatch")
            equal(sample_rt, exp_sample, "work-plan-scaling-mismatch")
            planned_round_trips_total += (warmup_rt + headline_rt + latency_samples * sample_rt) * loop_count
        else:
            all_calibrated = False
            equal(wp.get("calibration_warmup_round_trips"), 0, "work-plan-invalid")
            equal(wp.get("calibration_round_trips"), 0, "work-plan-invalid")
            require(wp.get("calibration_elapsed_seconds") is None, "work-plan-invalid")
            require(wp.get("calibration_round_trip_ns") is None, "work-plan-invalid")
            equal(wp.get("warmup_round_trips"), 0, "work-plan-invalid")
            equal(wp.get("headline_round_trips"), 0, "work-plan-invalid")
            equal(wp.get("sample_window_round_trips"), 0, "work-plan-invalid")
            warmup_rt = 0
            headline_rt = 0
            sample_rt = 0
            if cal_raw is not None:
                levels.append(verify_cpu_raw_timing(cal_raw, None))
                if scen_reason != "inconsistent-mach-timebase" and doc_reason_code != "inconsistent-mach-timebase":
                    _check_timebase_matches(cal_raw, run_numer, run_denom)

        records = scen.get("loop_records")
        require(isinstance(records, list) and len(records) <= loop_count, "loop-record-invalid")
        if records:
            any_loop_records = True
            require(calibrated, "work-plan-invalid")

        rt_block = scen.get("round_trip_ns")
        ow_block = scen.get("one_way_estimate_ns")
        samples_block = scen.get("samples_ns")
        _check_value_stats_block(rt_block, "aggregate-invalid")
        _check_value_stats_block(ow_block, "aggregate-invalid")
        _check_value_stats_block(samples_block, "pooled-sample-invalid")
        pooled_sample_values = samples_block["values"]

        scen_rt_vals = []
        scen_ow_vals = []
        expected_sample_start = 0
        has_measured = False
        all_init_qos = True
        all_resp_qos = True
        all_init_aff = exp_aff_req
        all_resp_aff = exp_aff_req

        for expected_li, rec in enumerate(records):
            budget(1)
            require(isinstance(rec, dict) and set(rec.keys()) == EXPECTED_LOOP_RECORD_KEYS, "loop-record-invalid")
            li = integer(rec.get("loop_index"), maximum=MAX_SAFE_INT)
            op = integer(rec.get("order_position"), maximum=2)
            equal(li, expected_li, "loop-order-mismatch")
            require(li < loop_count, "loop-order-mismatch")
            equal(op, (s_idx - li) % 3, "schedule-order-mismatch")

            rec_status = rec.get("status")
            require(rec_status in ("measured", "invalid", "failed"), "measurement-status")
            rec_reason = rec.get("status_reason")
            require(
                rec_reason is None or (isinstance(rec_reason, str) and len(rec_reason) > 0),
                "measurement-status",
            )

            sw_range = rec.get("sample_window_range")
            require(
                isinstance(sw_range, dict) and set(sw_range.keys()) == {"start_index", "count"},
                "sample-range-mismatch",
            )
            start_idx = integer(sw_range.get("start_index"), maximum=MAX_SAFE_INT)
            sw_count = integer(sw_range.get("count"), maximum=INT32_MAX)
            equal(start_idx, expected_sample_start, "sample-range-mismatch")

            delta_ticks = rec.get("sample_window_delta_ticks")
            require(isinstance(delta_ticks, list), "sample-window-invalid")

            th = rec.get("thread_hints")
            require(isinstance(th, dict) and set(th.keys()) == {"initiator", "responder"}, "thread-hints-invalid")
            init_h = th["initiator"]
            resp_h = th["responder"]
            _check_thread_hint_side(init_h)
            _check_thread_hint_side(resp_h)

            if rec_status == "measured":
                require(rec_reason is None, "measurement-status")
                has_measured = True
                equal(init_h["affinity_requested"], exp_aff_req, "thread-hints-invalid")
                equal(resp_h["affinity_requested"], exp_aff_req, "thread-hints-invalid")
                equal(init_h["affinity_tag"], exp_init_tag, "thread-hints-invalid")
                equal(resp_h["affinity_tag"], exp_resp_tag, "thread-hints-invalid")
                if not exp_aff_req:
                    require(not init_h["affinity_applied"] and not resp_h["affinity_applied"], "thread-hints-invalid")
                    require(init_h["affinity_code"] == 0 and resp_h["affinity_code"] == 0, "thread-hints-invalid")
                else:
                    if not init_h["affinity_applied"]:
                        require(init_h["affinity_code"] != 0, "thread-hints-invalid")
                    if not resp_h["affinity_applied"]:
                        require(resp_h["affinity_code"] != 0, "thread-hints-invalid")

                h_elapsed = rec.get("headline_elapsed_seconds")
                require(
                    type(h_elapsed) in (int, float) and math.isfinite(h_elapsed) and h_elapsed > 0.0,
                    "elapsed-invalid",
                )
                h_raw = rec.get("headline_cpu_raw")
                _check_timebase_matches(h_raw, run_numer, run_denom)
                levels.append(verify_cpu_raw_timing(h_raw, h_elapsed))
                if h_raw is not None:
                    require(integer(h_raw["delta_ticks"], decimal=True) > 0, "elapsed-invalid")

                exp_rt = (float(h_elapsed) * 1e9) / float(headline_rt)
                got_rt = rec.get("round_trip_ns")
                close(got_rt, exp_rt, "latency-mismatch")
                got_ow = rec.get("one_way_estimate_ns")
                close(got_ow, float(got_rt) * 0.5, "latency-mismatch")

                dq = rec.get("duration_quality")
                equal(dq, classify_duration_quality(h_elapsed), "duration-quality-mismatch")
                if dq != "within-target-window":
                    scenario_duration_warnings.add(f"{exp_name}-duration-{dq}")

                equal(sw_count, latency_samples, "sample-count-mismatch")
                equal(len(delta_ticks), latency_samples, "sample-count-mismatch")
                require(start_idx + sw_count <= len(pooled_sample_values), "sample-range-mismatch")
                require(run_numer is not None and run_denom is not None, "timebase-invalid")

                for idx_s, dt_str in enumerate(delta_ticks):
                    budget(1)
                    dt = integer(dt_str, decimal=True)
                    require(dt > 0, "sample-timing-mismatch")
                    expected_sample_ns = (float(dt) * float(run_numer) / float(run_denom)) / float(sample_rt)
                    close(pooled_sample_values[start_idx + idx_s], expected_sample_ns, "sample-timing-mismatch")

                expected_sample_start += sw_count
                scen_rt_vals.append(got_rt)
                scen_ow_vals.append(got_ow)
                completed_round_trips_total += warmup_rt + headline_rt + sw_count * sample_rt

                all_init_qos = all_init_qos and init_h["qos_applied"]
                all_resp_qos = all_resp_qos and resp_h["qos_applied"]
                if not init_h["qos_applied"] or not resp_h["qos_applied"]:
                    any_worker_qos_missing = True
                if exp_aff_req:
                    all_init_aff = all_init_aff and init_h["affinity_applied"]
                    all_resp_aff = all_resp_aff and resp_h["affinity_applied"]
                if init_h["affinity_requested"] or resp_h["affinity_requested"]:
                    observed_requested_affinity_hint = True
                    if not init_h["affinity_applied"] or not resp_h["affinity_applied"]:
                        all_requested_affinity_applied = False
                        any_affinity_hint_missing = True
            else:
                require(rec.get("headline_elapsed_seconds") is None, "metric-null")
                require(rec.get("round_trip_ns") is None, "metric-null")
                require(rec.get("one_way_estimate_ns") is None, "metric-null")
                require(rec.get("duration_quality") is None, "metric-null")
                equal(sw_count, 0, "sample-count-mismatch")
                equal(delta_ticks, [], "sample-window-invalid")
                levels.append(verify_cpu_raw_timing(rec.get("headline_cpu_raw"), None))
                if rec_reason != "inconsistent-mach-timebase" and doc_reason_code != "inconsistent-mach-timebase":
                    _check_timebase_matches(rec.get("headline_cpu_raw"), run_numer, run_denom)

            global_records.append((li, op, s_idx, rec))

        equal(scen.get("completed_loops"), len(scen_rt_vals), "counter-mismatch")
        equal(len(rt_block["values"]), len(scen_rt_vals), "aggregate-value-mismatch")
        for got_v, exp_v in zip(rt_block["values"], scen_rt_vals):
            close(got_v, exp_v, "aggregate-value-mismatch")
        exp_rt_stats = compute_statistics(rt_block["values"])
        check_statistics_block(rt_block["statistics"], exp_rt_stats)
        if exp_rt_stats is None:
            require(scen.get("headline_round_trip_ns") is None, "aggregate-null")
        else:
            close(scen.get("headline_round_trip_ns"), exp_rt_stats["median"], "aggregate-headline-mismatch")

        equal(len(ow_block["values"]), len(scen_ow_vals), "aggregate-value-mismatch")
        for got_v, exp_v in zip(ow_block["values"], scen_ow_vals):
            close(got_v, exp_v, "aggregate-value-mismatch")
        exp_ow_stats = compute_statistics(ow_block["values"])
        check_statistics_block(ow_block["statistics"], exp_ow_stats)

        equal(len(pooled_sample_values), expected_sample_start, "sample-count-mismatch")
        exp_sample_stats = compute_statistics(pooled_sample_values)
        check_statistics_block(
            samples_block["statistics"],
            exp_sample_stats,
            count_reason="pooled-sample-statistic-mismatch",
            stat_reason="pooled-sample-statistic-mismatch",
        )

        if (
            len(scen_rt_vals) >= 3
            and exp_rt_stats is not None
            and exp_rt_stats["coefficient_of_variation_pct"] is not None
            and exp_rt_stats["coefficient_of_variation_pct"] > REPEATABILITY_CV_WARNING_PCT
        ):
            scenario_cv_warnings.add(f"{exp_name}-high-cv")

        if not has_measured:
            all_init_qos = False
            all_resp_qos = False
            all_init_aff = False
            all_resp_aff = False
        expected_scen_th = {
            "qos_requested": True,
            "affinity_requested": exp_aff_req,
            "initiator_affinity_tag": exp_init_tag,
            "responder_affinity_tag": exp_resp_tag,
            "all_measured_initiator_qos_applied": all_init_qos,
            "all_measured_responder_qos_applied": all_resp_qos,
            "all_measured_initiator_affinity_applied": all_init_aff,
            "all_measured_responder_affinity_applied": all_resp_aff,
        }
        equal(scen.get("thread_hints"), expected_scen_th, "thread-hints-invalid")

    if any_loop_records:
        require(all_calibrated, "work-plan-invalid")

    global_records.sort(key=lambda item: (item[0], item[1]))
    stopped = False
    ordered_rows = []
    for step, (li, op, s_idx, rec) in enumerate(global_records):
        exp_li, exp_op = divmod(step, len(CANONICAL_SCENARIOS))
        equal((li, op), (exp_li, exp_op), "schedule-order-mismatch")
        equal(s_idx, (exp_li + exp_op) % len(CANONICAL_SCENARIOS), "schedule-order-mismatch")
        require(not stopped, "invalid-execution-prefix")
        if rec["status"] != "measured":
            stopped = True
        ordered_rows.append(rec)

    if any(r.get("status") in ("failed", "invalid") for r in ordered_rows):
        require(doc_status == "failed", "run-status-mismatch")

    counters = doc.get("counters")
    expected_counter_keys = frozenset({
        "planned_scenarios",
        "completed_scenarios",
        "planned_loops",
        "attempted_loops",
        "completed_loops",
        "planned_measurements",
        "attempted_measurements",
        "terminal_measurements",
        "measured_measurements",
        "planned_round_trips",
        "completed_round_trips",
    })
    require(isinstance(counters, dict) and set(counters.keys()) == expected_counter_keys, "counter-mismatch")

    completed_scenarios = sum(1 for scen in scenarios if scen["status"] == "measured")
    attempted_loops = len({li for li, _, _, rec in global_records if rec["status"] != "not_run"})
    measured_by_loop = {}
    for li, _, _, rec in global_records:
        if rec["status"] == "measured":
            measured_by_loop[li] = measured_by_loop.get(li, 0) + 1
    completed_loops = sum(1 for cnt in measured_by_loop.values() if cnt == len(CANONICAL_SCENARIOS))
    attempted_measurements = sum(1 for _, _, _, rec in global_records if rec["status"] != "not_run")
    terminal_measurements = sum(
        1 for _, _, _, rec in global_records if rec["status"] in ("measured", "invalid", "failed")
    )
    measured_measurements = sum(1 for _, _, _, rec in global_records if rec["status"] == "measured")

    equal(counters.get("planned_scenarios"), len(CANONICAL_SCENARIOS), "counter-mismatch")
    equal(counters.get("completed_scenarios"), completed_scenarios, "counter-mismatch")
    equal(counters.get("planned_loops"), loop_count, "counter-mismatch")
    equal(counters.get("attempted_loops"), attempted_loops, "counter-mismatch")
    equal(counters.get("completed_loops"), completed_loops, "counter-mismatch")
    equal(counters.get("planned_measurements"), len(CANONICAL_SCENARIOS) * loop_count, "counter-mismatch")
    equal(counters.get("attempted_measurements"), attempted_measurements, "counter-mismatch")
    equal(counters.get("terminal_measurements"), terminal_measurements, "counter-mismatch")
    equal(counters.get("measured_measurements"), measured_measurements, "counter-mismatch")
    equal(counters.get("planned_round_trips"), str(planned_round_trips_total), "counter-mismatch")
    equal(counters.get("completed_round_trips"), str(completed_round_trips_total), "counter-mismatch")

    life = doc.get("checkpoint_lifecycle")
    check_checkpoint_lifecycle(life, loop_count, doc_status)
    if not life["checkpoint_failed"]:
        equal(life["prior_successful_file_writes"], life["prior_file_writer_attempts"], "checkpoint-counts")
    if cfg["output_file"] in ("", "-"):
        equal(life["prior_file_writer_attempts"], 0, "checkpoint-counts")
        equal(life["prior_successful_file_writes"], 0, "checkpoint-counts")
        require(not life["checkpoint_failed"], "checkpoint-failure")
    elif doc_status == "complete":
        expected_prior = (loop_count - 1) // life["snapshot_interval_loops"]
        equal(life["prior_file_writer_attempts"], expected_prior, "checkpoint-counts")
        equal(life["prior_successful_file_writes"], expected_prior, "checkpoint-counts")

    accepted_run = check_run_acceptance(
        doc,
        measured_measurements,
        len(CANONICAL_SCENARIOS) * loop_count,
        attempted_measurements,
        ordered_rows,
    )

    if doc_status == "complete":
        equal(doc_reason_code, "complete", "run-status-mismatch")
        equal(life["current_request"], "terminal", "checkpoint-policy")
        for scen in scenarios:
            equal(scen["status"], "measured", "scenario-status-invalid")
            require(scen["status_reason"] is None, "scenario-status-invalid")
    elif doc_status == "interrupted":
        equal(doc_reason_code, "interruption-requested", "run-status-mismatch")
        equal(life["current_request"], "terminal", "checkpoint-policy")
        require(run_numer is not None and run_denom is not None, "timebase-invalid")
        seen_uncalibrated = False
        for scen in scenarios:
            equal(scen["status"], "interrupted", "scenario-status-invalid")
            equal(scen["status_reason"], "interruption-requested", "scenario-status-invalid")
            if not scen["work_plan"]["calibrated"]:
                seen_uncalibrated = True
                require(scen["calibration_cpu_raw"] is None, "calibration-mismatch")
            elif seen_uncalibrated:
                raise Rejected("work-plan-invalid")
    elif doc_status == "partial":
        equal(doc_reason_code, "partial-results", "run-status-mismatch")
        require(not life["checkpoint_failed"], "run-status-mismatch")
        require(cfg["output_file"] not in ("", "-"), "checkpoint-policy")
        require(loop_count > 1, "checkpoint-counts")
        equal(life["current_request"], "progress", "checkpoint-policy")
        require(
            attempted_measurements % (len(CANONICAL_SCENARIOS) * life["snapshot_interval_loops"]) == 0,
            "checkpoint-counts",
        )
        expected_prior = (attempted_loops // life["snapshot_interval_loops"]) - 1
        equal(life["prior_file_writer_attempts"], expected_prior, "checkpoint-counts")
        equal(life["prior_successful_file_writes"], expected_prior, "checkpoint-counts")
        for scen in scenarios:
            equal(scen["status"], "not_run", "scenario-status-invalid")
            require(scen["status_reason"] is None, "scenario-status-invalid")
    elif doc_status == "failed":
        if life["checkpoint_failed"]:
            equal(doc_reason_code, "checkpoint-write-failed", "run-status-mismatch")
            if doc["results_complete"]:
                equal(life["current_request"], "terminal", "checkpoint-policy")
                require(not doc["interruption_requested"], "interruption-flag")
                expected_prior = (loop_count - 1) // life["snapshot_interval_loops"]
                equal(life["prior_successful_file_writes"], expected_prior, "checkpoint-counts")
                require(
                    life["prior_file_writer_attempts"] in (expected_prior, expected_prior + 1),
                    "checkpoint-counts",
                )
                for scen in scenarios:
                    equal(scen["status"], "measured", "scenario-status-invalid")
                    require(scen["status_reason"] is None, "scenario-status-invalid")
            else:
                failing_scenarios = []
                for idx_s, scen in enumerate(scenarios):
                    if scen["status"] in ("failed", "invalid"):
                        require(scen["status_reason"] is not None, "scenario-status-invalid")
                        failing_scenarios.append((idx_s, scen))
                if any(r.get("status") in ("failed", "invalid") for r in ordered_rows):
                    equal(life["current_request"], "terminal", "checkpoint-policy")
                    require(run_numer is not None and run_denom is not None, "timebase-invalid")
                    require(not doc["interruption_requested"], "interruption-flag")
                    equal(len(failing_scenarios), 1, "scenario-status-invalid")
                    f_idx, f_scen = failing_scenarios[0]
                    require(
                        f_scen["status_reason"]
                        not in ("complete", "partial-results", "interruption-requested", "checkpoint-write-failed"),
                        "scenario-status-invalid",
                    )
                    require(
                        len(f_scen["loop_records"]) > 0
                        and f_scen["loop_records"][-1]["status"] == f_scen["status"],
                        "scenario-status-invalid",
                    )
                    if f_scen["loop_records"][-1]["status_reason"] is not None:
                        equal(
                            f_scen["loop_records"][-1]["status_reason"],
                            f_scen["status_reason"],
                            "scenario-status-invalid",
                        )
                    for idx_s, scen in enumerate(scenarios):
                        if idx_s != f_idx:
                            equal(scen["status"], "not_run", "scenario-status-invalid")
                            equal(scen["status_reason"], f_scen["status_reason"], "scenario-status-invalid")
                elif len(failing_scenarios) == 1 and attempted_measurements == 0:
                    equal(life["current_request"], "terminal", "checkpoint-policy")
                    require(run_numer is not None and run_denom is not None, "timebase-invalid")
                    require(not doc["interruption_requested"], "interruption-flag")
                    f_idx, f_scen = failing_scenarios[0]
                    require(not f_scen["work_plan"]["calibrated"], "scenario-status-invalid")
                    require(
                        f_scen["status_reason"]
                        not in ("complete", "partial-results", "interruption-requested", "checkpoint-write-failed"),
                        "scenario-status-invalid",
                    )
                    for idx_s, scen in enumerate(scenarios):
                        if idx_s < f_idx:
                            require(scen["work_plan"]["calibrated"], "work-plan-invalid")
                        elif idx_s > f_idx:
                            require(not scen["work_plan"]["calibrated"], "work-plan-invalid")
                            require(scen["calibration_cpu_raw"] is None, "calibration-mismatch")
                        if idx_s != f_idx:
                            equal(scen["status"], "not_run", "scenario-status-invalid")
                            equal(scen["status_reason"], f_scen["status_reason"], "scenario-status-invalid")
                else:
                    equal(len(failing_scenarios), 0, "scenario-status-invalid")
                    if doc["interruption_requested"]:
                        equal(life["current_request"], "terminal", "checkpoint-policy")
                        require(run_numer is not None and run_denom is not None, "timebase-invalid")
                        seen_uncalibrated = False
                        for scen in scenarios:
                            equal(scen["status"], "interrupted", "scenario-status-invalid")
                            equal(scen["status_reason"], "interruption-requested", "scenario-status-invalid")
                            if not scen["work_plan"]["calibrated"]:
                                seen_uncalibrated = True
                                require(scen["calibration_cpu_raw"] is None, "calibration-mismatch")
                            elif seen_uncalibrated:
                                raise Rejected("work-plan-invalid")
                    elif attempted_measurements == 0:
                        equal(life["current_request"], "terminal", "checkpoint-policy")
                        require(not any(s["work_plan"]["calibrated"] for s in scenarios), "scenario-status-invalid")
                        equal(life["prior_successful_file_writes"], 0, "checkpoint-counts")
                        require(life["prior_file_writer_attempts"] in (0, 1), "checkpoint-counts")
                        pre_reason = scenarios[0]["status_reason"]
                        require(
                            pre_reason is not None
                            and pre_reason
                            not in ("complete", "partial-results", "interruption-requested", "checkpoint-write-failed"),
                            "scenario-status-invalid",
                        )
                        for scen in scenarios:
                            require(scen["calibration_cpu_raw"] is None, "calibration-mismatch")
                            equal(scen["status"], "not_run", "scenario-status-invalid")
                            equal(scen["status_reason"], pre_reason, "scenario-status-invalid")
                    else:
                        require(loop_count > 1, "checkpoint-counts")
                        equal(life["current_request"], "progress", "checkpoint-policy")
                        require(run_numer is not None and run_denom is not None, "timebase-invalid")
                        require(
                            attempted_measurements % (len(CANONICAL_SCENARIOS) * life["snapshot_interval_loops"]) == 0,
                            "checkpoint-counts",
                        )
                        expected_prior = (attempted_loops // life["snapshot_interval_loops"]) - 1
                        equal(life["prior_successful_file_writes"], expected_prior, "checkpoint-counts")
                        require(
                            life["prior_file_writer_attempts"] in (expected_prior, expected_prior + 1),
                            "checkpoint-counts",
                        )
                        for scen in scenarios:
                            equal(scen["status"], "not_run", "scenario-status-invalid")
                            equal(scen["status_reason"], "checkpoint-write-failed", "scenario-status-invalid")
        else:
            equal(life["current_request"], "terminal", "checkpoint-policy")
            require(not doc["results_complete"], "results-complete-mismatch")
            require(not doc["interruption_requested"], "interruption-flag")
            require(
                doc_reason_code
                not in ("complete", "partial-results", "interruption-requested", "checkpoint-write-failed"),
                "run-status-mismatch",
            )
            require(failed_or_invalid_scenarios <= 1, "scenario-status-invalid")
            failing_scenarios = []
            for idx_s, scen in enumerate(scenarios):
                if scen["status"] in ("failed", "invalid"):
                    require(scen["status_reason"] is not None, "scenario-status-invalid")
                    failing_scenarios.append((idx_s, scen))
                else:
                    equal(scen["status"], "not_run", "scenario-status-invalid")
                    require(scen["status_reason"] is not None, "scenario-status-invalid")
                equal(scen["status_reason"], doc_reason_code, "run-status-mismatch")
            if attempted_measurements > 0:
                require(run_numer is not None and run_denom is not None, "timebase-invalid")
                equal(len(failing_scenarios), 1, "scenario-status-invalid")
                _, f_scen = failing_scenarios[0]
                require(
                    len(f_scen["loop_records"]) > 0
                    and f_scen["loop_records"][-1]["status"] == f_scen["status"],
                    "scenario-status-invalid",
                )
                if f_scen["loop_records"][-1]["status_reason"] is not None:
                    equal(
                        f_scen["loop_records"][-1]["status_reason"],
                        f_scen["status_reason"],
                        "scenario-status-invalid",
                    )
            else:
                if len(failing_scenarios) == 1:
                    require(run_numer is not None and run_denom is not None, "timebase-invalid")
                    f_idx, f_scen = failing_scenarios[0]
                    require(not f_scen["work_plan"]["calibrated"], "scenario-status-invalid")
                    for idx_s, scen in enumerate(scenarios):
                        if idx_s < f_idx:
                            require(scen["work_plan"]["calibrated"], "work-plan-invalid")
                        elif idx_s > f_idx:
                            require(not scen["work_plan"]["calibrated"], "work-plan-invalid")
                            require(scen["calibration_cpu_raw"] is None, "calibration-mismatch")
                else:
                    require(not any(s["work_plan"]["calibrated"] for s in scenarios), "scenario-status-invalid")
                    for scen in scenarios:
                        require(scen["calibration_cpu_raw"] is None, "calibration-mismatch")
    else:
        raise Rejected("run-status")

    results_complete = doc["results_complete"]
    expected_balance = bool(results_complete and loop_count > 0 and (loop_count % len(CANONICAL_SCENARIOS) == 0))
    equal(doc.get("scenario_order_balance_complete"), expected_balance, "order-balance-mismatch")

    expected_interp = {
        "hard_pinning_supported": False,
        "affinity_tags_are_hints": True,
        "affinity_hint_comparison_interpretable": bool(
            accepted_run and observed_requested_affinity_hint and all_requested_affinity_applied
        ),
        "shared_state_isolation_bytes": SHARED_STATE_ISOLATION_BYTES,
        "sample_windows_run_as_separate_pass_after_headline": True,
        "comparability_requires": EXPECTED_COMPARABILITY,
    }
    equal(doc.get("interpretation"), expected_interp, "interpretation-invalid")

    qw = doc.get("quality_warnings")
    require(
        isinstance(qw, list) and all(isinstance(w, str) and len(w) > 0 for w in qw),
        "quality-warnings-invalid",
    )
    require(len(qw) == len(set(qw)), "quality-warnings-invalid")

    expected_warnings = set()
    if _env_snapshot_non_nominal(env["start"]) or _env_snapshot_non_nominal(env["end"]):
        expected_warnings.add("environment-not-nominal")
    mqos = env["main_thread_qos"]
    if mqos["requested"] and not mqos["applied"]:
        expected_warnings.add("main-thread-qos-not-applied")
    if results_complete and not expected_balance:
        expected_warnings.add("scenario-order-not-balanced")
    if any_worker_qos_missing:
        expected_warnings.add("worker-qos-not-applied")
    if any_affinity_hint_missing:
        expected_warnings.add("affinity-hints-not-applied")
    expected_warnings.update(scenario_duration_warnings)
    expected_warnings.update(scenario_cv_warnings)
    require(set(qw) == expected_warnings, "quality-warnings-invalid")

    enforce_require_raw_timing(require_raw, levels)
    manifest = doc.get("build_manifest")
    if binary_digest is None and binary is not None:
        binary_digest = hash_binary(binary)
    build_level = check_manifest(manifest, binary_digest=binary_digest)

    return dict(
        artifact_consistent=True,
        run_accepted=accepted_run,
        reason_code="valid" if accepted_run else "run-not-accepted",
        artifact_kind=MODE_NAME,
        checks=dict(
            checksum="unavailable",
            timing=(
                "elapsed-only"
                if "elapsed-only" in levels
                else ("cpu-raw-ticks" if levels else "unavailable")
            ),
            build=build_level,
        ),
        oracle_work_used=work_before - budget.remaining,
    )


def _validate_c2c_count(value):
    require(type(value) is int and 1 <= value <= INT32_MAX, "sweep-parameter-value-invalid")
    return value


def _validate_c2c_latency_samples(value):
    require(type(value) is int and 0 <= value <= INT32_MAX, "sweep-parameter-value-invalid")
    return value


SWEEP_PARAM_SPECS = {
    "count": ("loop_count", _validate_c2c_count),
    "latency-samples": ("latency_samples", _validate_c2c_latency_samples),
}

SWEEP_RESOLVED_SOURCE_MAP = {
    "count": "count",
    "latency-samples": "latency_samples",
}

FIXED_CONFIG_KEYS = (
    "minimum_warmup_round_trips",
    "minimum_headline_round_trips",
    "minimum_sample_window_round_trips",
    "maximum_round_trips_per_phase",
    "calibration_warmup_round_trips",
    "calibration_round_trips",
    "warmup_target_seconds",
    "headline_target_seconds",
    "headline_duration_window_seconds",
    "sample_window_target_seconds",
    "scenario_schedule",
    "headline_aggregate",
    "repeatability_cv_warning_pct",
    "argv",
    "resolved_sources",
)


def _verify_sweep_run(
    doc,
    binary=None,
    require_raw=False,
    budget=None,
    binary_digest=None,
    max_work=DEFAULT_MAX_WORK,
):
    return verify_single(
        doc,
        binary=binary,
        require_raw=require_raw,
        budget=budget,
        binary_digest=binary_digest,
        max_work=max_work,
        allow_sweep_nested=True,
    )


def verify_sweep(doc, binary=None, require_raw=False, budget=None, max_work=DEFAULT_MAX_WORK):
    """Verify an analyze_core2core schema-1 sweep envelope."""
    if budget is None:
        budget = Budget(max_work)
    return verify_sweep_envelope(
        doc,
        base_mode=MODE_NAME,
        param_specs=SWEEP_PARAM_SPECS,
        verify_single_fn=_verify_sweep_run,
        fixed_config_keys=FIXED_CONFIG_KEYS,
        binary=binary,
        require_raw=require_raw,
        budget=budget,
        extra_verify_kwargs={"max_work": max_work},
        sweep_resolved_source_map=SWEEP_RESOLVED_SOURCE_MAP,
    )


def verify(doc, binary=None, require_raw=False, budget=None, max_work=DEFAULT_MAX_WORK):
    """Verify either a direct analyze_core2core schema-3 artifact or a sweep envelope."""
    require(isinstance(doc, dict), "invalid-input")
    cfg = doc.get("configuration")
    if isinstance(cfg, dict) and cfg.get("mode") == "sweep":
        return verify_sweep(doc, binary=binary, require_raw=require_raw, budget=budget, max_work=max_work)
    return verify_single(doc, binary=binary, require_raw=require_raw, budget=budget, max_work=max_work)


def _extra_args(parser):
    parser.add_argument(
        "--max-work",
        type=int,
        default=DEFAULT_MAX_WORK,
        help=f"Maximum oracle work units across single runs or sweeps (default: {DEFAULT_MAX_WORK})",
    )


def _verify_cli(doc, args):
    if args.max_work < 1:
        raise Rejected("invalid-input")
    return verify(doc, binary=args.binary, require_raw=args.require_raw_timing, max_work=args.max_work)


def main():
    return run_verifier_cli(_verify_cli, __doc__, extra_args_fn=_extra_args)


if __name__ == "__main__":
    sys.exit(main())
