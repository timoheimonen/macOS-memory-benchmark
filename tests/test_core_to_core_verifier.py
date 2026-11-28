"""Independent work-plan scaling, cyclic Latin-square schedule, Mach raw-tick
timing, statistics, schema-v3 fixture verification, --max-work bounded oracle,
truncated/interrupted/failed lifecycle states, sweep envelopes, and systematic
semantic tamper mutation tests for verify_core_to_core_result.py.
"""

import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "script-examples"))

import cpu_verify_common as common
import verify_core_to_core_result as verifier

FIXTURE_PATH = ROOT / "tests/fixtures/core2core-schema-v3-complete-current.json"


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _strip_cli_value_flag(argv, flags):
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in flags:
            i += 2
            continue
        if any(tok.startswith(f + "=") for f in flags if f.startswith("--")):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _recompute_quality_warnings(doc):
    env = doc["environment"]
    warnings = []

    def add(tok):
        if tok not in warnings:
            warnings.append(tok)

    for snap_key in ("start", "end"):
        snap = env[snap_key]
        if snap["thermal_state"] not in ("nominal", "unavailable") or (
            snap["low_power_mode_available"] and snap["low_power_mode_enabled"]
        ):
            add("environment-not-nominal")

    mqos = env["main_thread_qos"]
    if mqos["requested"] and not mqos["applied"]:
        add("main-thread-qos-not-applied")
    if doc["results_complete"] and not doc["scenario_order_balance_complete"]:
        add("scenario-order-not-balanced")

    for scen in doc["scenarios"]:
        for rec in scen["loop_records"]:
            if rec["status"] != "measured":
                continue
            th = rec["thread_hints"]
            if not th["initiator"]["qos_applied"] or not th["responder"]["qos_applied"]:
                add("worker-qos-not-applied")
            if (th["initiator"]["affinity_requested"] and not th["initiator"]["affinity_applied"]) or (
                th["responder"]["affinity_requested"] and not th["responder"]["affinity_applied"]
            ):
                add("affinity-hints-not-applied")
            dq = rec["duration_quality"]
            if dq and dq != "within-target-window":
                add(f"{scen['name']}-duration-{dq}")

        vals = scen["round_trip_ns"]["values"]
        if scen["completed_loops"] >= 3 and len(vals) >= 3:
            stats = scen["round_trip_ns"]["statistics"]
            if (
                stats is not None
                and stats["coefficient_of_variation_pct"] is not None
                and stats["coefficient_of_variation_pct"] > verifier.REPEATABILITY_CV_WARNING_PCT
            ):
                add(f"{scen['name']}-high-cv")

    return warnings


def _rebuild_scenario_aggregates_and_counters(doc):
    loop_count = doc["configuration"]["loop_count"]
    planned_rt = 0
    completed_rt = 0

    for scen in doc["scenarios"]:
        wp = scen["work_plan"]
        if wp["calibrated"]:
            planned_rt += (
                wp["warmup_round_trips"]
                + wp["headline_round_trips"]
                + doc["configuration"]["latency_samples"] * wp["sample_window_round_trips"]
            ) * loop_count

        rt_vals = []
        ow_vals = []
        sample_vals = []
        numer = doc["timing"]["mach_timebase"]["numer"] if doc["timing"]["mach_timebase"] else 125
        denom = doc["timing"]["mach_timebase"]["denom"] if doc["timing"]["mach_timebase"] else 3

        for rec in scen["loop_records"]:
            rec["sample_window_range"]["start_index"] = len(sample_vals)
            if rec["status"] != "measured":
                rec["sample_window_range"]["count"] = 0
                continue
            rec["sample_window_range"]["count"] = len(rec["sample_window_delta_ticks"])
            for dt_str in rec["sample_window_delta_ticks"]:
                ns = float(int(dt_str)) * float(numer) / float(denom) / float(wp["sample_window_round_trips"])
                sample_vals.append(ns)
            rt_vals.append(rec["round_trip_ns"])
            ow_vals.append(rec["one_way_estimate_ns"])
            completed_rt += (
                wp["warmup_round_trips"]
                + wp["headline_round_trips"]
                + rec["sample_window_range"]["count"] * wp["sample_window_round_trips"]
            )

        scen["planned_loops"] = loop_count
        scen["completed_loops"] = len(rt_vals)
        rt_stats = common.compute_statistics(rt_vals)
        ow_stats = common.compute_statistics(ow_vals)
        s_stats = common.compute_statistics(sample_vals)
        scen["round_trip_ns"] = {"values": rt_vals, "statistics": rt_stats}
        scen["headline_round_trip_ns"] = rt_stats["median"] if rt_stats is not None else None
        scen["one_way_estimate_ns"] = {"values": ow_vals, "statistics": ow_stats}
        scen["samples_ns"] = {"values": sample_vals, "statistics": s_stats}

        measured_recs = [r for r in scen["loop_records"] if r["status"] == "measured"]
        if not measured_recs:
            scen["thread_hints"].update(
                all_measured_initiator_qos_applied=False,
                all_measured_responder_qos_applied=False,
                all_measured_initiator_affinity_applied=False,
                all_measured_responder_affinity_applied=False,
            )
        else:
            aff_req = scen["thread_hints"]["affinity_requested"]
            scen["thread_hints"].update(
                all_measured_initiator_qos_applied=all(
                    r["thread_hints"]["initiator"]["qos_applied"] for r in measured_recs
                ),
                all_measured_responder_qos_applied=all(
                    r["thread_hints"]["responder"]["qos_applied"] for r in measured_recs
                ),
                all_measured_initiator_affinity_applied=bool(
                    aff_req and all(r["thread_hints"]["initiator"]["affinity_applied"] for r in measured_recs)
                ),
                all_measured_responder_affinity_applied=bool(
                    aff_req and all(r["thread_hints"]["responder"]["affinity_applied"] for r in measured_recs)
                ),
            )

    all_recs = [rec for s in doc["scenarios"] for rec in s["loop_records"]]
    measured_by_loop = {}
    for rec in all_recs:
        if rec["status"] == "measured":
            measured_by_loop[rec["loop_index"]] = measured_by_loop.get(rec["loop_index"], 0) + 1

    doc["counters"] = {
        "planned_scenarios": 3,
        "completed_scenarios": sum(1 for s in doc["scenarios"] if s["status"] == "measured"),
        "planned_loops": loop_count,
        "attempted_loops": len({r["loop_index"] for r in all_recs if r["status"] != "not_run"}),
        "completed_loops": sum(1 for c in measured_by_loop.values() if c == 3),
        "planned_measurements": 3 * loop_count,
        "attempted_measurements": sum(1 for r in all_recs if r["status"] != "not_run"),
        "terminal_measurements": sum(1 for r in all_recs if r["status"] in ("measured", "invalid", "failed")),
        "measured_measurements": sum(1 for r in all_recs if r["status"] == "measured"),
        "planned_round_trips": str(planned_rt),
        "completed_round_trips": str(completed_rt),
    }
    results_complete = (
        doc["status"] != "interrupted"
        and doc["counters"]["measured_measurements"] == 3 * loop_count
        and doc["counters"]["completed_scenarios"] == 3
    )
    doc["results_complete"] = results_complete
    doc["run_accepted"] = (
        doc["status"] == "complete"
        and results_complete
        and not doc["checkpoint_lifecycle"]["checkpoint_failed"]
    )
    doc["scenario_order_balance_complete"] = bool(results_complete and loop_count > 0 and loop_count % 3 == 0)

    if not doc["run_accepted"]:
        doc["interpretation"]["affinity_hint_comparison_interpretable"] = False
    else:
        obs_req = False
        all_ok = True
        for s in doc["scenarios"]:
            for r in s["loop_records"]:
                if r["status"] != "measured":
                    continue
                ih = r["thread_hints"]["initiator"]
                rh = r["thread_hints"]["responder"]
                if ih["affinity_requested"] or rh["affinity_requested"]:
                    obs_req = True
                    if not ih["affinity_applied"] or not rh["affinity_applied"]:
                        all_ok = False
        doc["interpretation"]["affinity_hint_comparison_interpretable"] = obs_req and all_ok

    doc["quality_warnings"] = _recompute_quality_warnings(doc)


def make_truncated(mode):
    """Build a consistent interrupted, partial, failed, or checkpoint-write-failed schema-3 doc."""
    doc = load_fixture()

    if mode == "interrupted":
        # Interrupted after loop 0 completed (3 records), before loop 1
        for scen in doc["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] == 0]
            scen["status"] = "interrupted"
            scen["status_reason"] = "interruption-requested"
        doc["status"] = "interrupted"
        doc["reason_code"] = "interruption-requested"
        doc["interruption_requested"] = True
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "interrupted-calibration":
        # Interrupted after scenario 0 calibrated, before scenario 1 calibrated
        for idx, scen in enumerate(doc["scenarios"]):
            scen["loop_records"] = []
            scen["status"] = "interrupted"
            scen["status_reason"] = "interruption-requested"
            if idx > 0:
                scen["calibration_cpu_raw"] = None
                scen["work_plan"] = {
                    "calibrated": False,
                    "calibration_warmup_round_trips": 0,
                    "calibration_round_trips": 0,
                    "calibration_elapsed_seconds": None,
                    "calibration_round_trip_ns": None,
                    "warmup_round_trips": 0,
                    "headline_round_trips": 0,
                    "sample_window_round_trips": 0,
                }
        doc["status"] = "interrupted"
        doc["reason_code"] = "interruption-requested"
        doc["interruption_requested"] = True
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "partial":
        # Mid-run bounded progress snapshot after loop 0: scenarios retain status "not_run", status_reason None
        for scen in doc["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] == 0]
            scen["status"] = "not_run"
            scen["status_reason"] = None
        doc["status"] = "partial"
        doc["reason_code"] = "partial-results"
        doc["interruption_requested"] = False
        doc["checkpoint_lifecycle"]["current_request"] = "progress"
        doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "checkpoint-write-failed":
        # Progress checkpoint failure after loop 0
        for scen in doc["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] == 0]
            scen["status"] = "not_run"
            scen["status_reason"] = "checkpoint-write-failed"
        doc["status"] = "failed"
        doc["reason_code"] = "checkpoint-write-failed"
        doc["diagnostic"] = "checkpoint write failed"
        doc["interruption_requested"] = False
        doc["checkpoint_lifecycle"]["checkpoint_failed"] = True
        doc["checkpoint_lifecycle"]["current_request"] = "progress"
        doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "terminal-checkpoint-write-failed":
        # Terminal checkpoint failure after all 3 loops completed: scenarios remain "measured"
        doc["status"] = "failed"
        doc["reason_code"] = "checkpoint-write-failed"
        doc["diagnostic"] = "checkpoint write failed"
        doc["interruption_requested"] = False
        doc["checkpoint_lifecycle"]["checkpoint_failed"] = True
        doc["checkpoint_lifecycle"]["current_request"] = "terminal"
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "failed":
        # Loop 1 order_position=1 fails on different_affinity_tags; scenario 0 (loop_index=1, order_position=2) not started.
        # Loop 0 completed across all 3 scenarios; loop 1 order_position=0 (same_affinity_tag) completed.
        # M1 caveat: unfailed scenarios (no_affinity_hint & same_affinity_tag) retain status "not_run" + reason,
        # while their loop_records[] and counters remain accurate!
        for s_idx, scen in enumerate(doc["scenarios"]):
            kept = []
            for rec in scen["loop_records"]:
                if rec["loop_index"] == 0:
                    kept.append(rec)
                elif rec["loop_index"] == 1:
                    if s_idx == 1:  # order_position == 0 in loop 1
                        kept.append(rec)
                    elif s_idx == 2:  # order_position == 1 in loop 1 -> fails
                        bad = copy.deepcopy(rec)
                        bad["status"] = "invalid"
                        bad["status_reason"] = "inconsistent-mach-timebase"
                        bad["headline_elapsed_seconds"] = None
                        bad["round_trip_ns"] = None
                        bad["one_way_estimate_ns"] = None
                        bad["duration_quality"] = None
                        bad["sample_window_range"] = {"start_index": len(scen["samples_ns"]["values"]), "count": 0}
                        bad["sample_window_delta_ticks"] = []
                        bad["headline_cpu_raw"]["timebase_numer"] = 999
                        kept.append(bad)
            scen["loop_records"] = kept
            if s_idx == 2:
                scen["status"] = "invalid"
                scen["status_reason"] = "inconsistent-mach-timebase"
            else:
                scen["status"] = "not_run"
                scen["status_reason"] = "inconsistent-mach-timebase"
        doc["status"] = "failed"
        doc["reason_code"] = "inconsistent-mach-timebase"
        doc["interruption_requested"] = False
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "failed-precalibration":
        # Pre-calibration failure (e.g., timer-creation-failed): no scenario calibrated, all "not_run"
        doc["timing"]["mach_timebase"] = None
        for scen in doc["scenarios"]:
            scen["loop_records"] = []
            scen["calibration_cpu_raw"] = None
            scen["work_plan"] = {
                "calibrated": False,
                "calibration_warmup_round_trips": 0,
                "calibration_round_trips": 0,
                "calibration_elapsed_seconds": None,
                "calibration_round_trip_ns": None,
                "warmup_round_trips": 0,
                "headline_round_trips": 0,
                "sample_window_round_trips": 0,
            }
            scen["status"] = "not_run"
            scen["status_reason"] = "timer-creation-failed"
        doc["status"] = "failed"
        doc["reason_code"] = "timer-creation-failed"
        doc["diagnostic"] = "failed to initialize Mach timebase"
        doc["interruption_requested"] = False
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "failed-calibration":
        # Scenario 0 calibrated, scenario 1 fails calibration pilot, scenario 2 never starts calibration
        for idx, scen in enumerate(doc["scenarios"]):
            scen["loop_records"] = []
            if idx == 0:
                scen["status"] = "not_run"
                scen["status_reason"] = "inconsistent-mach-timebase"
            elif idx == 1:
                scen["status"] = "invalid"
                scen["status_reason"] = "inconsistent-mach-timebase"
                scen["calibration_cpu_raw"]["timebase_numer"] = 999
                scen["work_plan"] = {
                    "calibrated": False,
                    "calibration_warmup_round_trips": 0,
                    "calibration_round_trips": 0,
                    "calibration_elapsed_seconds": None,
                    "calibration_round_trip_ns": None,
                    "warmup_round_trips": 0,
                    "headline_round_trips": 0,
                    "sample_window_round_trips": 0,
                }
            else:
                scen["status"] = "not_run"
                scen["status_reason"] = "inconsistent-mach-timebase"
                scen["calibration_cpu_raw"] = None
                scen["work_plan"] = {
                    "calibrated": False,
                    "calibration_warmup_round_trips": 0,
                    "calibration_round_trips": 0,
                    "calibration_elapsed_seconds": None,
                    "calibration_round_trip_ns": None,
                    "warmup_round_trips": 0,
                    "headline_round_trips": 0,
                    "sample_window_round_trips": 0,
                }
        doc["status"] = "failed"
        doc["reason_code"] = "inconsistent-mach-timebase"
        doc["interruption_requested"] = False
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "failed-measurement":
        # Mid-loop measurement failure with status "failed" and null headline_cpu_raw (e.g., timer-creation-failed)
        for s_idx, scen in enumerate(doc["scenarios"]):
            kept = []
            for rec in scen["loop_records"]:
                if rec["loop_index"] == 0:
                    kept.append(rec)
                elif rec["loop_index"] == 1:
                    if s_idx == 1:
                        kept.append(rec)
                    elif s_idx == 2:
                        bad = copy.deepcopy(rec)
                        bad["status"] = "failed"
                        bad["status_reason"] = "timer-creation-failed"
                        bad["headline_elapsed_seconds"] = None
                        bad["headline_cpu_raw"] = None
                        bad["round_trip_ns"] = None
                        bad["one_way_estimate_ns"] = None
                        bad["duration_quality"] = None
                        bad["sample_window_range"] = {"start_index": len(scen["samples_ns"]["values"]), "count": 0}
                        bad["sample_window_delta_ticks"] = []
                        kept.append(bad)
            scen["loop_records"] = kept
            if s_idx == 2:
                scen["status"] = "failed"
                scen["status_reason"] = "timer-creation-failed"
            else:
                scen["status"] = "not_run"
                scen["status_reason"] = "timer-creation-failed"
        doc["status"] = "failed"
        doc["reason_code"] = "timer-creation-failed"
        doc["interruption_requested"] = False
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    if mode == "failed-measurement-terminal-checkpoint":
        # Dual failure: measurement fails mid-run, then terminal checkpoint write also fails
        doc = make_truncated("failed-measurement")
        doc["reason_code"] = "checkpoint-write-failed"
        doc["diagnostic"] = "checkpoint write failed"
        doc["checkpoint_lifecycle"]["checkpoint_failed"] = True
        doc["checkpoint_lifecycle"]["current_request"] = "terminal"
        doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        _rebuild_scenario_aggregates_and_counters(doc)
        return doc

    raise ValueError(f"Unknown truncate mode: {mode}")


class CoreToCoreVerifierTests(unittest.TestCase):
    def assert_reason(self, doc, reason, unsupported=None, **kwargs):
        with self.assertRaises(common.Rejected) as caught:
            verifier.verify(doc, **kwargs)
        self.assertEqual(caught.exception.reason, reason)
        if unsupported is not None:
            self.assertEqual(caught.exception.unsupported, unsupported)

    def test_valid_fixture_cli_raw_timing_and_stdin(self):
        doc = load_fixture()
        verdict = verifier.verify(doc, require_raw=True)
        self.assertTrue(verdict["artifact_consistent"])
        self.assertTrue(verdict["run_accepted"])
        self.assertEqual(verdict["reason_code"], "valid")
        self.assertEqual(verdict["artifact_kind"], "analyze_core2core")
        self.assertEqual(verdict["checks"]["checksum"], "unavailable")
        self.assertEqual(verdict["checks"]["timing"], "cpu-raw-ticks")
        self.assertEqual(verdict["checks"]["build"], "manifest-only")
        self.assertGreater(verdict["oracle_work_used"], 0)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "script-examples/verify_core_to_core_result.py"),
                str(FIXTURE_PATH),
                "--require-raw-timing",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        cli_verdict = json.loads(proc.stdout)
        self.assertTrue(cli_verdict["run_accepted"])
        self.assertTrue(cli_verdict["artifact_consistent"])

        stdin_proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "script-examples/verify_core_to_core_result.py"),
                "-",
                "--require-raw-timing",
            ],
            input=FIXTURE_PATH.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(stdin_proc.returncode, 0, stdin_proc.stdout + stdin_proc.stderr)
        self.assertTrue(json.loads(stdin_proc.stdout)["run_accepted"])

    def test_work_plan_scaling_and_latin_square_goldens(self):
        # Exact pilot scaling goldens
        self.assertEqual(verifier.calculate_duration_scaled_count(0.010, 100_000, 0.025, 20_000), 250_000)
        self.assertEqual(verifier.calculate_duration_scaled_count(0.010, 100_000, 0.250, 1_000_000), 2_500_000)
        self.assertEqual(verifier.calculate_duration_scaled_count(0.010, 100_000, 0.001, 2_000), 10_000)
        # Floor clamp
        self.assertEqual(verifier.calculate_duration_scaled_count(1.0, 100_000, 0.250, 1_000_000), 1_000_000)
        # Ceiling clamp at 100,000,000
        self.assertEqual(verifier.calculate_duration_scaled_count(1e-6, 100_000, 0.250, 1_000_000), 100_000_000)
        # Invalid pilot duration
        self.assertEqual(verifier.calculate_duration_scaled_count(0.0, 100_000, 0.250, 1_000_000), 0)
        self.assertEqual(verifier.calculate_duration_scaled_count(-0.1, 100_000, 0.250, 1_000_000), 0)
        self.assertEqual(verifier.calculate_duration_scaled_count(math.nan, 100_000, 0.250, 1_000_000), 0)

        # Cyclic Latin-square schedule across fixture loops 0, 1, 2
        doc = load_fixture()
        expected_orders = {0: [0, 1, 2], 1: [1, 2, 0], 2: [2, 0, 1]}
        for loop_idx in range(3):
            realized = [None, None, None]
            for s_idx, scen in enumerate(doc["scenarios"]):
                rec = scen["loop_records"][loop_idx]
                realized[rec["order_position"]] = s_idx
            self.assertEqual(realized, expected_orders[loop_idx])

        # Duration quality classifications
        self.assertEqual(verifier.classify_duration_quality(0.05), "below-target-window")
        self.assertEqual(verifier.classify_duration_quality(0.10), "within-target-window")
        self.assertEqual(verifier.classify_duration_quality(0.25), "within-target-window")
        self.assertEqual(verifier.classify_duration_quality(0.30), "within-target-window")
        self.assertEqual(verifier.classify_duration_quality(0.35), "above-target-window")
        self.assertEqual(verifier.classify_duration_quality(0.0), "invalid-elapsed")

    def test_zero_latency_samples_stdout_and_unbalanced_count(self):
        # 1. -n 0 (zero latency samples)
        zero_doc = load_fixture()
        zero_doc["configuration"]["latency_samples"] = 0
        zero_doc["configuration"]["argv"] = ["./memory_benchmark", "-C", "--count", "3", "--latency-samples", "0", "-o", "-"]
        zero_doc["configuration"]["output_file"] = "-"
        zero_doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        zero_doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        for scen in zero_doc["scenarios"]:
            for rec in scen["loop_records"]:
                rec["sample_window_range"] = {"start_index": 0, "count": 0}
                rec["sample_window_delta_ticks"] = []
        _rebuild_scenario_aggregates_and_counters(zero_doc)
        v_zero = verifier.verify(zero_doc, require_raw=True)
        self.assertTrue(v_zero["run_accepted"])
        self.assertIsNone(zero_doc["scenarios"][0]["samples_ns"]["statistics"])

        # 2. loop_count = 2 -> scenario_order_balance_complete = False, "scenario-order-not-balanced" emitted
        unbal_doc = load_fixture()
        unbal_doc["configuration"]["loop_count"] = 2
        unbal_doc["configuration"]["argv"] = ["./memory_benchmark", "-C", "--count", "2", "--latency-samples", "5", "-o", "out.json"]
        unbal_doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        unbal_doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 1
        for scen in unbal_doc["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] < 2]
        _rebuild_scenario_aggregates_and_counters(unbal_doc)
        self.assertFalse(unbal_doc["scenario_order_balance_complete"])
        self.assertIn("scenario-order-not-balanced", unbal_doc["quality_warnings"])
        v_unbal = verifier.verify(unbal_doc, require_raw=True)
        self.assertTrue(v_unbal["run_accepted"])

    def test_max_work_bounded_oracle_and_cli_exit_2(self):
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "script-examples/verify_core_to_core_result.py"),
                str(FIXTURE_PATH),
                "--max-work",
                "1",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        verdict = json.loads(res.stdout)
        self.assertIsNone(verdict["artifact_consistent"])
        self.assertFalse(verdict["run_accepted"])
        self.assertEqual(verdict["reason_code"], "unsupported-work-limit")

        bad_res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "script-examples/verify_core_to_core_result.py"),
                str(FIXTURE_PATH),
                "--max-work",
                "0",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_res.returncode, 1, bad_res.stdout + bad_res.stderr)
        self.assertEqual(json.loads(bad_res.stdout)["reason_code"], "invalid-input")

    def test_truncated_lifecycle_states_consistent_not_accepted(self):
        with tempfile.TemporaryDirectory(prefix="c2c-trunc-") as directory:
            for mode in (
                "interrupted",
                "interrupted-calibration",
                "partial",
                "checkpoint-write-failed",
                "terminal-checkpoint-write-failed",
                "failed",
                "failed-calibration",
            ):
                with self.subTest(mode=mode):
                    doc = make_truncated(mode)
                    verdict = verifier.verify(doc, require_raw=True)
                    self.assertTrue(verdict["artifact_consistent"])
                    self.assertFalse(verdict["run_accepted"])
                    self.assertEqual(verdict["reason_code"], "run-not-accepted")

                    p = Path(directory) / f"{mode}.json"
                    p.write_text(json.dumps(doc), encoding="utf-8")
                    res = subprocess.run(
                        [sys.executable, str(ROOT / "script-examples/verify_core_to_core_result.py"), str(p)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
                    cli_v = json.loads(res.stdout)
                    self.assertTrue(cli_v["artifact_consistent"])
                    self.assertFalse(cli_v["run_accepted"])

            for mode in ("failed-precalibration", "failed-measurement", "failed-measurement-terminal-checkpoint"):
                with self.subTest(mode=mode):
                    doc = make_truncated(mode)
                    verdict = verifier.verify(doc, require_raw=False)
                    self.assertTrue(verdict["artifact_consistent"])
                    self.assertFalse(verdict["run_accepted"])
                    self.assertEqual(verdict["reason_code"], "run-not-accepted")

                    p = Path(directory) / f"{mode}.json"
                    p.write_text(json.dumps(doc), encoding="utf-8")
                    res = subprocess.run(
                        [sys.executable, str(ROOT / "script-examples/verify_core_to_core_result.py"), str(p)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
                    cli_v = json.loads(res.stdout)
                    self.assertTrue(cli_v["artifact_consistent"])
                    self.assertFalse(cli_v["run_accepted"])

            # Verify M1 caveat specifically: unfailed scenarios with prior completed loops retain status "not_run"
            failed_doc = make_truncated("failed")
            self.assertEqual(failed_doc["scenarios"][0]["status"], "not_run")
            self.assertEqual(failed_doc["scenarios"][0]["completed_loops"], 1)
            self.assertEqual(failed_doc["scenarios"][1]["status"], "not_run")
            self.assertEqual(failed_doc["scenarios"][1]["completed_loops"], 2)
            self.assertEqual(failed_doc["scenarios"][2]["status"], "invalid")

    def test_missing_raw_timing_and_binary_binding(self):
        # Missing calibration_cpu_raw
        no_cal_raw = load_fixture()
        no_cal_raw["scenarios"][0]["calibration_cpu_raw"] = None
        self.assert_reason(no_cal_raw, "unsupported-missing-raw-timing", unsupported=True, require_raw=True)
        v_el1 = verifier.verify(no_cal_raw, require_raw=False)
        self.assertTrue(v_el1["run_accepted"])
        self.assertEqual(v_el1["checks"]["timing"], "elapsed-only")

        # Missing headline_cpu_raw
        no_head_raw = load_fixture()
        no_head_raw["scenarios"][1]["loop_records"][0]["headline_cpu_raw"] = None
        self.assert_reason(no_head_raw, "unsupported-missing-raw-timing", unsupported=True, require_raw=True)
        v_el2 = verifier.verify(no_head_raw, require_raw=False)
        self.assertTrue(v_el2["run_accepted"])
        self.assertEqual(v_el2["checks"]["timing"], "elapsed-only")

        # Binary binding match & mismatch
        with tempfile.TemporaryDirectory(prefix="c2c-bin-") as directory:
            bin_path = Path(directory) / "memory_benchmark"
            bin_path.write_bytes(b"core2core-verifier-test-binary")
            doc = load_fixture()
            doc["build_manifest"]["binary_sha256"] = hashlib.sha256(b"core2core-verifier-test-binary").hexdigest()
            self.assertEqual(verifier.verify(doc, binary=bin_path)["checks"]["build"], "binary-bound")
            doc["build_manifest"]["binary_sha256"] = "0" * 64
            self.assert_reason(doc, "binary-hash-mismatch", unsupported=False, binary=bin_path)

    def test_systematic_tamper_mutations(self):
        def make_all_affinity_applied(d):
            for s in d["scenarios"]:
                for r in s["loop_records"]:
                    if r["thread_hints"]["initiator"]["affinity_requested"]:
                        r["thread_hints"]["initiator"]["affinity_applied"] = True
                    if r["thread_hints"]["responder"]["affinity_requested"]:
                        r["thread_hints"]["responder"]["affinity_applied"] = True
            _rebuild_scenario_aggregates_and_counters(d)

        def make_schedule_gap(d):
            d["scenarios"][0]["loop_records"].pop()
            _rebuild_scenario_aggregates_and_counters(d)

        def make_invalid_prefix(d):
            rec = d["scenarios"][0]["loop_records"][0]
            rec.update(
                status="failed",
                status_reason="err",
                headline_elapsed_seconds=None,
                round_trip_ns=None,
                one_way_estimate_ns=None,
                duration_quality=None,
                sample_window_range={"start_index": 0, "count": 0},
                sample_window_delta_ticks=[],
            )
            for idx_r, r in enumerate(d["scenarios"][0]["loop_records"][1:]):
                r["sample_window_range"]["start_index"] = idx_r * d["configuration"]["latency_samples"]
            _rebuild_scenario_aggregates_and_counters(d)

        def make_worker_qos_missing_only(d):
            d["scenarios"][0]["loop_records"][0]["thread_hints"]["initiator"]["qos_applied"] = False
            d["scenarios"][0]["thread_hints"]["all_measured_initiator_qos_applied"] = False

        mutations = [
            # Schema / Mode / Methodology / Top-level / Components
            ("unsupported-schema", lambda d: d.update(schema_version=2), True),
            ("unsupported-schema", lambda d: d.update(schema_version=True), True),
            ("unsupported-mode", lambda d: d.update(mode="cpu_latency"), True),
            ("unsupported-methodology", lambda d: d.update(methodology_version="core2core-v3"), True),
            ("top-level-keys-invalid", lambda d: d.update(extra_key=1), False),
            ("component-mismatch", lambda d: d["component_identities"].update(asm_protocol_version="bad"), False),
            ("software-invalid", lambda d: d["software"].update(version=""), False),
            ("diagnostic-invalid", lambda d: d.update(diagnostic=""), False),
            ("elapsed-invalid", lambda d: d.update(execution_time_sec=-1.0), False),
            # Configuration & resolved_sources
            ("configuration-invalid", lambda d: d["configuration"].update(loop_count=0), False),
            ("integer-encoding", lambda d: d["configuration"].update(loop_count=True), False),
            ("integer-range", lambda d: d["configuration"].update(latency_samples=-1), False),
            ("configuration-invalid", lambda d: d["configuration"].update(scenario_schedule="other"), False),
            ("configuration-invalid", lambda d: d["configuration"].update(repeatability_cv_warning_pct=5.0), False),
            ("resolved-sources-invalid", lambda d: d["configuration"]["resolved_sources"].pop("count"), False),
            ("resolved-sources-invalid", lambda d: d["configuration"]["resolved_sources"].update(count="auto"), False),
            ("resolved-sources-invalid", lambda d: d["configuration"]["resolved_sources"].update(count="default"), False),
            ("resolved-sources-invalid", lambda d: d["configuration"]["resolved_sources"].update(count="sweep"), False),
            ("resolved-sources-invalid", lambda d: d["configuration"].update(argv=["./memory_benchmark", "-C", "-o", "x.json"]), False),
            # Timing, Work Plan, Calibration
            ("timing-invalid", lambda d: d["timing"].update(extra=1), False),
            ("timebase-invalid", lambda d: d["timing"]["mach_timebase"].update(numer=0), False),
            ("timebase-mismatch", lambda d: d["scenarios"][0]["calibration_cpu_raw"].update(timebase_numer=1), False),
            ("tick-delta-mismatch", lambda d: d["scenarios"][0]["calibration_cpu_raw"].update(delta_ticks="1"), False),
            ("elapsed-mismatch", lambda d: d["scenarios"][0]["work_plan"].update(calibration_elapsed_seconds=0.5), False),
            ("calibration-mismatch", lambda d: d["scenarios"][0]["work_plan"].update(calibration_round_trip_ns=999.0), False),
            ("work-plan-scaling-mismatch", lambda d: d["scenarios"][0]["work_plan"].update(headline_round_trips=1_000_000), False),
            ("work-plan-invalid", lambda d: d["scenarios"][0]["work_plan"].update(calibrated=False), False),
            # Scenarios, Latin-square order, Prefix & Counters
            ("scenario-invalid", lambda d: d["scenarios"].pop(), False),
            ("scenario-order-mismatch", lambda d: d["scenarios"][0].update(name="same_affinity_tag"), False),
            ("schedule-order-mismatch", lambda d: d["scenarios"][0]["loop_records"][0].update(order_position=1), False),
            ("schedule-order-mismatch", make_schedule_gap, False),
            ("invalid-execution-prefix", make_invalid_prefix, False),
            ("counter-mismatch", lambda d: d["counters"].update(completed_loops=2), False),
            ("counter-mismatch", lambda d: d["counters"].update(planned_round_trips="1"), False),
            ("counter-mismatch", lambda d: d["counters"].update(completed_round_trips="1"), False),
            ("order-balance-mismatch", lambda d: d.update(scenario_order_balance_complete=False), False),
            # Headline, Sample Windows & Statistics
            ("tick-delta-mismatch", lambda d: d["scenarios"][0]["loop_records"][0]["headline_cpu_raw"].update(delta_ticks="1"), False),
            ("timebase-mismatch", lambda d: d["scenarios"][0]["loop_records"][0]["headline_cpu_raw"].update(timebase_denom=99), False),
            ("latency-mismatch", lambda d: d["scenarios"][0]["loop_records"][0].update(round_trip_ns=999.0), False),
            ("latency-mismatch", lambda d: d["scenarios"][0]["loop_records"][0].update(one_way_estimate_ns=999.0), False),
            ("duration-quality-mismatch", lambda d: d["scenarios"][0]["loop_records"][0].update(duration_quality="below-target-window"), False),
            ("sample-range-mismatch", lambda d: d["scenarios"][0]["loop_records"][1]["sample_window_range"].update(start_index=0), False),
            ("sample-count-mismatch", lambda d: d["scenarios"][0]["loop_records"][0]["sample_window_delta_ticks"].pop(), False),
            ("sample-timing-mismatch", lambda d: d["scenarios"][0]["samples_ns"]["values"].__setitem__(0, 99999.0), False),
            ("aggregate-value-mismatch", lambda d: d["scenarios"][0]["round_trip_ns"]["values"].__setitem__(0, 99999.0), False),
            ("aggregate-headline-mismatch", lambda d: d["scenarios"][0].update(headline_round_trip_ns=99999.0), False),
            ("aggregate-statistic-mismatch", lambda d: d["scenarios"][0]["round_trip_ns"]["statistics"].update(median=99999.0), False),
            ("aggregate-statistic-mismatch", lambda d: d["scenarios"][0]["one_way_estimate_ns"]["statistics"].update(average=99999.0), False),
            ("pooled-sample-statistic-mismatch", lambda d: d["scenarios"][0]["samples_ns"]["statistics"].update(p90=99999.0), False),
            # Thread hints, Interpretation & Quality Warnings
            ("thread-hints-invalid", lambda d: d["scenarios"][0]["thread_hints"].update(qos_requested=False), False),
            ("thread-hints-invalid", lambda d: d["scenarios"][1]["loop_records"][0]["thread_hints"]["initiator"].update(affinity_tag=9), False),
            ("interpretation-invalid", lambda d: d["interpretation"].update(hard_pinning_supported=True), False),
            ("interpretation-invalid", lambda d: d["interpretation"].update(affinity_tags_are_hints=False), False),
            ("interpretation-invalid", lambda d: d["interpretation"].update(shared_state_isolation_bytes=64), False),
            ("interpretation-invalid", lambda d: d["interpretation"].update(affinity_hint_comparison_interpretable=True), False),
            ("quality-warnings-invalid", lambda d: d.update(quality_warnings=["unknown-warning"]), False),
            ("quality-warnings-invalid", lambda d: d["quality_warnings"].append(d["quality_warnings"][0]), False),
            ("quality-warnings-invalid", lambda d: d.update(quality_warnings=[]), False),
            ("quality-warnings-invalid", lambda d: d["environment"]["start"].update(thermal_state="serious"), False),
            ("quality-warnings-invalid", lambda d: d["environment"]["main_thread_qos"].update(requested=True, applied=False), False),
            ("quality-warnings-invalid", make_worker_qos_missing_only, False),
            # Checkpoint, Environment, Acceptance & Null containers
            ("checkpoint-policy", lambda d: d["checkpoint_lifecycle"].update(snapshot_interval_loops=2), False),
            ("checkpoint-current-persistence", lambda d: d["checkpoint_lifecycle"].update(current_persistence_success=True), False),
            ("checkpoint-counts", lambda d: d["checkpoint_lifecycle"].update(prior_file_writer_attempts=0, prior_successful_file_writes=0), False),
            ("run-acceptance-mismatch", lambda d: d.update(run_accepted=False), False),
            ("run-status-mismatch", lambda d: d.update(status="partial"), False),
            ("environment-invalid", lambda d: d.update(environment=None), False),
            ("configuration-invalid", lambda d: d.update(configuration=None), False),
            ("scenario-invalid", lambda d: d.update(scenarios=None), False),
            ("manifest-invalid", lambda d: d.update(build_manifest=None), False),
        ]

        for idx, (reason, mutate, unsup) in enumerate(mutations):
            with self.subTest(idx=idx, reason=reason):
                doc = load_fixture()
                mutate(doc)
                self.assert_reason(doc, reason, unsupported=unsup)

        # Positive affinity_hint_comparison_interpretable = True when all requested affinity hints applied
        aff_ok = load_fixture()
        make_all_affinity_applied(aff_ok)
        self.assertTrue(aff_ok["interpretation"]["affinity_hint_comparison_interpretable"])
        self.assertNotIn("affinity-hints-not-applied", aff_ok["quality_warnings"])
        self.assertTrue(verifier.verify(aff_ok, require_raw=True)["run_accepted"])

    def test_regression_loop_order_and_failure_state_mutations(self):
        # Probe 4c: intra-scenario loop_records[0] & [1] swapped with parallel values & sample_window_range swap
        swapped = load_fixture()
        scen0 = swapped["scenarios"][0]
        r0, r1, r2 = scen0["loop_records"]
        n_samp = swapped["configuration"]["latency_samples"]
        r0["sample_window_range"]["start_index"] = n_samp
        r1["sample_window_range"]["start_index"] = 0
        scen0["loop_records"] = [r1, r0, r2]
        scen0["round_trip_ns"]["values"][0], scen0["round_trip_ns"]["values"][1] = (
            scen0["round_trip_ns"]["values"][1],
            scen0["round_trip_ns"]["values"][0],
        )
        scen0["one_way_estimate_ns"]["values"][0], scen0["one_way_estimate_ns"]["values"][1] = (
            scen0["one_way_estimate_ns"]["values"][1],
            scen0["one_way_estimate_ns"]["values"][0],
        )
        s_vals = scen0["samples_ns"]["values"]
        scen0["samples_ns"]["values"] = s_vals[n_samp : 2 * n_samp] + s_vals[0:n_samp] + s_vals[2 * n_samp :]
        self.assert_reason(swapped, "loop-order-mismatch", unsupported=False)

        with tempfile.TemporaryDirectory(prefix="c2c-probe4c-") as directory:
            p = Path(directory) / "probe4c.json"
            p.write_text(json.dumps(swapped), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(ROOT / "script-examples/verify_core_to_core_result.py"), str(p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            cli_v = json.loads(res.stdout)
            self.assertFalse(cli_v["artifact_consistent"])
            self.assertEqual(cli_v["reason_code"], "loop-order-mismatch")

        # Probe 9m: status="failed" without checkpoint_failed but results_complete=True
        probe_9m = load_fixture()
        probe_9m["status"] = "failed"
        probe_9m["reason_code"] = "fake-failure"
        probe_9m["run_accepted"] = False
        probe_9m["interpretation"]["affinity_hint_comparison_interpretable"] = False
        for scen in probe_9m["scenarios"]:
            scen["status"] = "not_run"
            scen["status_reason"] = "fake-failure"
        probe_9m["counters"]["completed_scenarios"] = 0
        self.assert_reason(probe_9m, "results-complete-mismatch", unsupported=False)

        # Probe 9n: status="failed" without checkpoint_failed, attempted_measurements > 0, 0 failed/invalid scenarios
        probe_9n = load_fixture()
        probe_9n["status"] = "failed"
        probe_9n["reason_code"] = "fake-failure"
        for scen in probe_9n["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] < 2]
            scen["status"] = "not_run"
            scen["status_reason"] = "fake-failure"
        _rebuild_scenario_aggregates_and_counters(probe_9n)
        self.assertGreater(probe_9n["counters"]["attempted_measurements"], 0)
        self.assert_reason(probe_9n, "scenario-status-invalid", unsupported=False)

        # Probe 9y: scenarios[1].status="failed" while all scenarios[1].loop_records remain "measured"
        probe_9y = copy.deepcopy(probe_9n)
        probe_9y["scenarios"][1]["status"] = "failed"
        probe_9y["scenarios"][1]["status_reason"] = "fake-failure"
        self.assert_reason(probe_9y, "scenario-status-invalid", unsupported=False)

        # Probe 9w_true_last: status="partial" with terminal loop_record status="failed"
        probe_9w = make_truncated("partial")
        last_rec_w = probe_9w["scenarios"][2]["loop_records"][-1]
        last_rec_w.update(
            status="failed",
            status_reason="timer-creation-failed",
            headline_elapsed_seconds=None,
            headline_cpu_raw=None,
            round_trip_ns=None,
            one_way_estimate_ns=None,
            duration_quality=None,
            sample_window_range={"start_index": 0, "count": 0},
            sample_window_delta_ticks=[],
        )
        _rebuild_scenario_aggregates_and_counters(probe_9w)
        self.assert_reason(probe_9w, "run-status-mismatch", unsupported=False)

        # Probe 9x_true_last: status="interrupted" with terminal loop_record status="failed"
        probe_9x = make_truncated("interrupted")
        last_rec_x = probe_9x["scenarios"][2]["loop_records"][-1]
        last_rec_x.update(
            status="failed",
            status_reason="timer-creation-failed",
            headline_elapsed_seconds=None,
            headline_cpu_raw=None,
            round_trip_ns=None,
            one_way_estimate_ns=None,
            duration_quality=None,
            sample_window_range={"start_index": 0, "count": 0},
            sample_window_delta_ticks=[],
        )
        _rebuild_scenario_aggregates_and_counters(probe_9x)
        self.assert_reason(probe_9x, "run-status-mismatch", unsupported=False)

        # Calibration/pre-calibration impossible failure state combinations
        bad_cal_fail = load_fixture()
        for idx, scen in enumerate(bad_cal_fail["scenarios"]):
            scen["loop_records"] = []
            scen["status"] = "failed" if idx == 1 else "not_run"
            scen["status_reason"] = "calibration-scaling-failed"
        bad_cal_fail["status"] = "failed"
        bad_cal_fail["reason_code"] = "calibration-scaling-failed"
        _rebuild_scenario_aggregates_and_counters(bad_cal_fail)
        self.assert_reason(bad_cal_fail, "scenario-status-invalid", unsupported=False)

        bad_precal_fail = load_fixture()
        for scen in bad_precal_fail["scenarios"]:
            scen["loop_records"] = []
            scen["status"] = "not_run"
            scen["status_reason"] = "timer-creation-failed"
        bad_precal_fail["status"] = "failed"
        bad_precal_fail["reason_code"] = "timer-creation-failed"
        _rebuild_scenario_aggregates_and_counters(bad_precal_fail)
        self.assert_reason(bad_precal_fail, "scenario-status-invalid", unsupported=False)

    def test_regression_non_complete_state_machine_mutations(self):
        # Defect C (T2g_stdout & T2g_disabled): checkpoint_failed=True on non-persistent target ("-" or "")
        for out_target in ("-", ""):
            with self.subTest(defect="T2g", output_file=out_target):
                t2g = make_truncated("failed-precalibration")
                argv = _strip_cli_value_flag(t2g["configuration"]["argv"], ("-o", "--output"))
                if out_target == "-":
                    argv.extend(["-o", "-"])
                t2g["configuration"]["argv"] = argv
                t2g["configuration"]["output_file"] = out_target
                t2g["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
                t2g["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
                t2g["checkpoint_lifecycle"]["checkpoint_failed"] = True
                t2g["reason_code"] = "checkpoint-write-failed"
                for scen in t2g["scenarios"]:
                    scen["status"] = "not_run"
                    scen["status_reason"] = "checkpoint-write-failed"
                _rebuild_scenario_aggregates_and_counters(t2g)
                self.assert_reason(t2g, "checkpoint-failure", unsupported=False)

        # Defect B (T2i): interrupted with non-prefix calibration [False, True, False]
        t2i = make_truncated("interrupted-calibration")
        cal_wp_1 = copy.deepcopy(load_fixture()["scenarios"][1]["work_plan"])
        cal_raw_1 = copy.deepcopy(load_fixture()["scenarios"][1]["calibration_cpu_raw"])
        t2i["scenarios"][0]["calibration_cpu_raw"] = None
        t2i["scenarios"][0]["work_plan"] = copy.deepcopy(t2i["scenarios"][2]["work_plan"])
        t2i["scenarios"][1]["work_plan"] = cal_wp_1
        t2i["scenarios"][1]["calibration_cpu_raw"] = cal_raw_1
        _rebuild_scenario_aggregates_and_counters(t2i)
        self.assert_reason(t2i, "work-plan-invalid", unsupported=False)

        # Interrupted calibration with uncalibrated scenario retaining non-null calibration_cpu_raw
        t2i_raw = make_truncated("interrupted-calibration")
        t2i_raw["scenarios"][1]["calibration_cpu_raw"] = copy.deepcopy(
            load_fixture()["scenarios"][1]["calibration_cpu_raw"]
        )
        self.assert_reason(t2i_raw, "calibration-mismatch", unsupported=False)

        # Defect A (T2j): checkpoint_failed=True with failed loop_record and all scenarios "not_run"
        t2j = make_truncated("failed-measurement")
        t2j["checkpoint_lifecycle"]["checkpoint_failed"] = True
        t2j["checkpoint_lifecycle"]["current_request"] = "terminal"
        t2j["reason_code"] = "checkpoint-write-failed"
        for scen in t2j["scenarios"]:
            scen["status"] = "not_run"
            scen["status_reason"] = "checkpoint-write-failed"
        _rebuild_scenario_aggregates_and_counters(t2j)
        self.assert_reason(t2j, "scenario-status-invalid", unsupported=False)
        with tempfile.TemporaryDirectory(prefix="c2c-t2j-") as directory:
            p = Path(directory) / "t2j.json"
            p.write_text(json.dumps(t2j), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(ROOT / "script-examples/verify_core_to_core_result.py"), str(p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            cli_v = json.loads(res.stdout)
            self.assertFalse(cli_v["artifact_consistent"])
            self.assertEqual(cli_v["reason_code"], "scenario-status-invalid")

        # Dual measurement + terminal checkpoint failure with non-failing scenario status tampered to "measured"
        dual_bad_scen = make_truncated("failed-measurement-terminal-checkpoint")
        dual_bad_scen["scenarios"][0]["status"] = "measured"
        dual_bad_scen["counters"]["completed_scenarios"] = 1
        self.assert_reason(dual_bad_scen, "scenario-status-invalid", unsupported=False)

        # Calibration failure + terminal checkpoint failure (consistent, unaccepted) and tampered variant
        cal_ckpt = make_truncated("failed-calibration")
        cal_ckpt["reason_code"] = "checkpoint-write-failed"
        cal_ckpt["diagnostic"] = "checkpoint write failed"
        cal_ckpt["checkpoint_lifecycle"]["checkpoint_failed"] = True
        cal_ckpt["checkpoint_lifecycle"]["current_request"] = "terminal"
        cal_ckpt["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        cal_ckpt["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        _rebuild_scenario_aggregates_and_counters(cal_ckpt)
        v_cal_ckpt = verifier.verify(cal_ckpt, require_raw=True)
        self.assertTrue(v_cal_ckpt["artifact_consistent"])
        self.assertFalse(v_cal_ckpt["run_accepted"])

        # Defect D (T2k & T2k2): status="failed" with not checkpoint_failed and spoofed reason_code
        for bad_reason in ("complete", "checkpoint-write-failed", "partial-results", "interruption-requested"):
            with self.subTest(defect="T2k", reason_code=bad_reason):
                t2k = make_truncated("failed-measurement")
                t2k["reason_code"] = bad_reason
                self.assert_reason(t2k, "run-status-mismatch", unsupported=False)

        # Mismatched doc.reason_code vs failing scenario status_reason
        t2k_mismatch = make_truncated("failed-measurement")
        t2k_mismatch["reason_code"] = "other-failure-reason"
        self.assert_reason(t2k_mismatch, "run-status-mismatch", unsupported=False)

        # Mismatched doc.reason_code vs pre-calibration scenario status_reason
        t2k_precal = make_truncated("failed-precalibration")
        t2k_precal["reason_code"] = "other-failure-reason"
        self.assert_reason(t2k_precal, "run-status-mismatch", unsupported=False)

        # Defect 1 (S4): status="failed" + checkpoint_failed=True + results_complete=True + interruption_requested=True
        s4 = make_truncated("terminal-checkpoint-write-failed")
        s4["interruption_requested"] = True
        self.assert_reason(s4, "interruption-flag", unsupported=False)

        # Defect 2 (S2, S3, S16): mid-run progress checkpoint failure invariants
        s2 = make_truncated("checkpoint-write-failed")
        s2["configuration"]["loop_count"] = 1
        s2["configuration"]["argv"] = [
            "./memory_benchmark",
            "-C",
            "--count",
            "1",
            "--latency-samples",
            "5",
            "-o",
            "out.json",
        ]
        s2["scenarios"][1]["loop_records"] = []
        s2["scenarios"][2]["loop_records"] = []
        _rebuild_scenario_aggregates_and_counters(s2)
        self.assert_reason(s2, "checkpoint-counts", unsupported=False)

        s3 = make_truncated("checkpoint-write-failed")
        s3["scenarios"][1]["loop_records"] = []
        s3["scenarios"][2]["loop_records"] = []
        _rebuild_scenario_aggregates_and_counters(s3)
        self.assert_reason(s3, "checkpoint-counts", unsupported=False)

        s16 = make_truncated("checkpoint-write-failed")
        s16["checkpoint_lifecycle"]["current_request"] = "terminal"
        self.assert_reason(s16, "checkpoint-policy", unsupported=False)

        # Defect 3 (S6, S7, S15): status="partial" target, loop_count, current_request, and cadence invariants
        for out_target in ("-", ""):
            with self.subTest(defect="S6", output_file=out_target):
                s6 = make_truncated("partial")
                argv = _strip_cli_value_flag(s6["configuration"]["argv"], ("-o", "--output"))
                if out_target == "-":
                    argv.extend(["-o", "-"])
                s6["configuration"]["argv"] = argv
                s6["configuration"]["output_file"] = out_target
                self.assert_reason(s6, "checkpoint-policy", unsupported=False)

        s7 = make_truncated("partial")
        s7["configuration"]["loop_count"] = 1
        s7["configuration"]["argv"] = [
            "./memory_benchmark",
            "-C",
            "--count",
            "1",
            "--latency-samples",
            "5",
            "-o",
            "out.json",
        ]
        s7["scenarios"][1]["loop_records"] = []
        s7["scenarios"][2]["loop_records"] = []
        _rebuild_scenario_aggregates_and_counters(s7)
        self.assert_reason(s7, "checkpoint-counts", unsupported=False)

        s15 = make_truncated("partial")
        s15["scenarios"][1]["loop_records"] = []
        s15["scenarios"][2]["loop_records"] = []
        _rebuild_scenario_aggregates_and_counters(s15)
        self.assert_reason(s15, "checkpoint-counts", unsupported=False)

        s_partial_req = make_truncated("partial")
        s_partial_req["checkpoint_lifecycle"]["current_request"] = "terminal"
        self.assert_reason(s_partial_req, "checkpoint-policy", unsupported=False)

        # Defect 4 (S9): status="failed" (not checkpoint_failed, attempted_measurements > 0) rec reason vs scenario reason
        s9 = make_truncated("failed-measurement")
        s9["reason_code"] = "spoofed-reason"
        for scen in s9["scenarios"]:
            scen["status_reason"] = "spoofed-reason"
        self.assert_reason(s9, "scenario-status-invalid", unsupported=False)

        # Defect 5 (S11b): loop_records must only contain terminal executed statuses ("measured", "invalid", "failed")
        for bad_rec_status in ("not_run", "interrupted"):
            with self.subTest(defect="S11b", rec_status=bad_rec_status):
                s11b = make_truncated("interrupted")
                extra_rec = copy.deepcopy(s11b["scenarios"][1]["loop_records"][0])
                extra_rec.update(
                    loop_index=1,
                    order_position=0,
                    status=bad_rec_status,
                    status_reason="interruption-requested" if bad_rec_status == "interrupted" else None,
                    headline_elapsed_seconds=None,
                    headline_cpu_raw=None,
                    round_trip_ns=None,
                    one_way_estimate_ns=None,
                    duration_quality=None,
                    sample_window_range={"start_index": len(s11b["scenarios"][1]["samples_ns"]["values"]), "count": 0},
                    sample_window_delta_ticks=[],
                )
                s11b["scenarios"][1]["loop_records"].append(extra_rec)
                _rebuild_scenario_aggregates_and_counters(s11b)
                self.assert_reason(s11b, "measurement-status", unsupported=False)

    def make_sweep(self, counts=(1, 2), sample_counts=(0, 2)):
        base_doc = load_fixture()
        base_doc["configuration"]["output_file"] = ""
        argv = _strip_cli_value_flag(base_doc["configuration"]["argv"], ("-r", "--count", "-n", "--latency-samples", "-o", "--output"))
        argv.extend([
            "-S", f"count={','.join(str(c) for c in counts)}",
            "-S", f"latency-samples={','.join(str(n) for n in sample_counts)}",
            "-o", "sweep.json",
        ])
        base_doc["configuration"]["argv"] = argv
        base_doc["configuration"]["resolved_sources"] = {"count": "sweep", "latency_samples": "sweep"}
        base_doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        base_doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0

        runs = []
        idx = 0
        for c in counts:
            for n in sample_counts:
                doc = copy.deepcopy(base_doc)
                doc["configuration"]["loop_count"] = c
                doc["configuration"]["latency_samples"] = n
                doc["checkpoint_lifecycle"]["snapshot_interval_loops"] = max(1, (c + 7) // 8)
                for scen in doc["scenarios"]:
                    scen["loop_records"] = [copy.deepcopy(r) for r in scen["loop_records"] if r["loop_index"] < c]
                    for rec in scen["loop_records"]:
                        rec["sample_window_delta_ticks"] = rec["sample_window_delta_ticks"][:n]
                _rebuild_scenario_aggregates_and_counters(doc)
                runs.append({
                    "index": idx,
                    "parameters": {"count": c, "latency-samples": n},
                    "status": "complete",
                    "status_reason": None,
                    "result": doc,
                })
                idx += 1

        return {
            "configuration": {
                "mode": "sweep",
                "base_mode": "analyze_core2core",
                "sweep_schema_version": 1,
                "run_count": len(runs),
                "sweep_max_runs": 16,
                "sweep_parameters": {
                    "count": list(counts),
                    "latency-samples": list(sample_counts),
                },
            },
            "planned_runs": len(runs),
            "attempted_runs": len(runs),
            "completed_runs": len(runs),
            "status": "complete",
            "status_reason": None,
            "conclusions_valid": True,
            "execution_time_sec": 1.0,
            "timestamp": base_doc["software"]["timestamp"],
            "version": base_doc["software"]["version"],
            "runs": runs,
        }

    def test_sweep_envelope_single_hash_budget_and_mutations(self):
        sweep = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
        verdict = verifier.verify(json.loads(json.dumps(sweep, sort_keys=True)), require_raw=True)
        self.assertTrue(verdict["artifact_consistent"])
        self.assertTrue(verdict["run_accepted"])
        self.assertEqual(verdict["artifact_kind"], "analyze_core2core_sweep")
        self.assertEqual(verdict["completed_runs"], 4)
        self.assertEqual(verdict["checks"], {"checksum": "unavailable", "timing": "cpu-raw-ticks", "build": "manifest-only"})

        with tempfile.NamedTemporaryFile() as bin_file:
            bin_file.write(b"c2c-sweep-binary")
            bin_file.flush()
            digest = hashlib.sha256(b"c2c-sweep-binary").hexdigest()
            for r in sweep["runs"]:
                r["result"]["build_manifest"]["binary_sha256"] = digest
            with mock.patch.object(common, "hash_binary", wraps=common.hash_binary) as mocked:
                v = verifier.verify(sweep, binary=Path(bin_file.name), require_raw=True)
                self.assertEqual(v["checks"]["build"], "binary-bound")
                self.assertEqual(mocked.call_count, 1)

        single_work = verifier.verify(self.make_sweep(counts=(1,), sample_counts=(0,)))["oracle_work_used"]
        multi_run = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
        self.assert_reason(
            multi_run,
            "unsupported-work-limit",
            unsupported=True,
            budget=common.Budget(limit=single_work + 1),
        )

        sweep_mutations = [
            ("unsupported-sweep-schema", lambda e: e["configuration"].update(sweep_schema_version=2), True),
            ("unsupported-mode", lambda e: e["configuration"].update(base_mode="cpu_latency"), True),
            ("sweep-parameter-value-invalid", lambda e: e["configuration"]["sweep_parameters"].update({"count": [0, 1]}), False),
            ("sweep-parameter-value-invalid", lambda e: e["configuration"]["sweep_parameters"].update({"latency-samples": [-1, 1]}), False),
            ("sweep-parameter-value-invalid", lambda e: e["configuration"]["sweep_parameters"].update({"count": [True]}), False),
            ("sweep-nested-output-file-mismatch", lambda e: e["runs"][0]["result"]["configuration"].update(output_file="out.json"), False),
            ("sweep-nested-parameter-mismatch", lambda e: e["runs"][1].update(result=copy.deepcopy(e["runs"][0]["result"])), False),
            ("sweep-base-config-mismatch", lambda e: e["runs"][1]["result"]["build_manifest"].update(compiler="other"), False),
            ("sweep-invalid-execution-prefix", lambda e: e["runs"][0].update(status="failed", status_reason="err", result=None), False),
            ("resolved-sources-invalid", lambda e: e["runs"][0]["result"]["configuration"]["resolved_sources"].update(count="explicit"), False),
            ("resolved-sources-invalid", lambda e: e["runs"][0]["result"]["configuration"]["resolved_sources"].update(latency_samples="default"), False),
        ]
        for idx, (reason, mutate, unsup) in enumerate(sweep_mutations):
            with self.subTest(idx=idx, reason=reason):
                env = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
                mutate(env)
                self.assert_reason(env, reason, unsupported=unsup)

    def test_regression_challenger4_checkpoint_and_timebase_mutations(self):
        # Defect 1 (E1a, E1b, E9, E3, E7, E8): current_request must be "terminal" except partial & progress-ckpt-fail
        for bad_req in ("progress", "late-command-error-correction"):
            with self.subTest(defect="E1", current_request=bad_req):
                e1 = load_fixture()
                e1["checkpoint_lifecycle"]["current_request"] = bad_req
                self.assert_reason(e1, "checkpoint-policy", unsupported=False)

        e9 = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
        e9["runs"][0]["result"]["checkpoint_lifecycle"]["current_request"] = "progress"
        self.assert_reason(e9, "checkpoint-policy", unsupported=False)

        e3 = make_truncated("interrupted")
        e3["checkpoint_lifecycle"]["current_request"] = "progress"
        self.assert_reason(e3, "checkpoint-policy", unsupported=False)

        e7 = make_truncated("failed-measurement")
        e7["checkpoint_lifecycle"]["current_request"] = "progress"
        self.assert_reason(e7, "checkpoint-policy", unsupported=False)

        # B4 positive baseline (interrupted + terminal checkpoint failure) and E8 mutation
        b4 = make_truncated("interrupted-calibration")
        b4["status"] = "failed"
        b4["reason_code"] = "checkpoint-write-failed"
        b4["diagnostic"] = "checkpoint write failed"
        b4["checkpoint_lifecycle"]["checkpoint_failed"] = True
        b4["checkpoint_lifecycle"]["current_request"] = "terminal"
        b4["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        b4["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        _rebuild_scenario_aggregates_and_counters(b4)
        v_b4 = verifier.verify(b4, require_raw=True)
        self.assertTrue(v_b4["artifact_consistent"])
        self.assertFalse(v_b4["run_accepted"])

        e8 = copy.deepcopy(b4)
        e8["checkpoint_lifecycle"]["current_request"] = "progress"
        self.assert_reason(e8, "checkpoint-policy", unsupported=False)

        for mode in ("terminal-checkpoint-write-failed", "failed-measurement-terminal-checkpoint"):
            with self.subTest(defect="terminal_ckpt_req", mode=mode):
                doc = make_truncated(mode)
                doc["checkpoint_lifecycle"]["current_request"] = "progress"
                self.assert_reason(doc, "checkpoint-policy", unsupported=False)

        # Defect 2 (E2a, E2b, E2c, E4): exact prior checkpoint counts & prior_successful == prior_attempts
        e2a = load_fixture()
        e2a["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 2
        e2a["checkpoint_lifecycle"]["prior_successful_file_writes"] = 1
        self.assert_reason(e2a, "checkpoint-counts", unsupported=False)

        e2c = load_fixture()
        e2c["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        e2c["checkpoint_lifecycle"]["prior_successful_file_writes"] = 1
        self.assert_reason(e2c, "checkpoint-counts", unsupported=False)

        n1_base = load_fixture()
        n1_base["configuration"]["loop_count"] = 1
        n1_base["configuration"]["argv"] = ["./memory_benchmark", "-C", "--count", "1", "--latency-samples", "5", "-o", "out.json"]
        n1_base["checkpoint_lifecycle"]["snapshot_interval_loops"] = 1
        n1_base["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        n1_base["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        for scen in n1_base["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] == 0]
        _rebuild_scenario_aggregates_and_counters(n1_base)
        self.assertTrue(verifier.verify(n1_base, require_raw=True)["run_accepted"])

        e2b = copy.deepcopy(n1_base)
        e2b["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 5
        e2b["checkpoint_lifecycle"]["prior_successful_file_writes"] = 5
        self.assert_reason(e2b, "checkpoint-counts", unsupported=False)

        # Partial K=2, loop_count=9, attempted_loops=2 (attempted_measurements=6) -> expected_prior=0
        b_partial = load_fixture()
        b_partial["configuration"]["loop_count"] = 9
        b_partial["configuration"]["argv"] = ["./memory_benchmark", "-C", "--count", "9", "--latency-samples", "5", "-o", "out.json"]
        b_partial["status"] = "partial"
        b_partial["reason_code"] = "partial-results"
        b_partial["interruption_requested"] = False
        b_partial["checkpoint_lifecycle"]["snapshot_interval_loops"] = 2
        b_partial["checkpoint_lifecycle"]["current_request"] = "progress"
        b_partial["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        b_partial["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        for scen in b_partial["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] < 2]
            scen["status"] = "not_run"
            scen["status_reason"] = None
        _rebuild_scenario_aggregates_and_counters(b_partial)
        v_bp = verifier.verify(b_partial, require_raw=True)
        self.assertTrue(v_bp["artifact_consistent"])
        self.assertFalse(v_bp["run_accepted"])

        for att, suc in ((1, 0), (1, 1)):
            with self.subTest(defect="E4", attempts=att, successes=suc):
                e4 = copy.deepcopy(b_partial)
                e4["checkpoint_lifecycle"]["prior_file_writer_attempts"] = att
                e4["checkpoint_lifecycle"]["prior_successful_file_writes"] = suc
                self.assert_reason(e4, "checkpoint-counts", unsupported=False)

        # Mid-run progress checkpoint failure: S10 (loop 0, attempts=0) vs loop 1 (expected_prior=1)
        s10 = make_truncated("checkpoint-write-failed")
        s10["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        s10["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        v_s10 = verifier.verify(s10, require_raw=True)
        self.assertTrue(v_s10["artifact_consistent"])
        self.assertFalse(v_s10["run_accepted"])

        prog_loop2 = load_fixture()
        prog_loop2["status"] = "failed"
        prog_loop2["reason_code"] = "checkpoint-write-failed"
        prog_loop2["diagnostic"] = "checkpoint write failed"
        prog_loop2["interruption_requested"] = False
        prog_loop2["checkpoint_lifecycle"]["checkpoint_failed"] = True
        prog_loop2["checkpoint_lifecycle"]["current_request"] = "progress"
        prog_loop2["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        prog_loop2["checkpoint_lifecycle"]["prior_successful_file_writes"] = 1
        for scen in prog_loop2["scenarios"]:
            scen["loop_records"] = [r for r in scen["loop_records"] if r["loop_index"] < 2]
            scen["status"] = "not_run"
            scen["status_reason"] = "checkpoint-write-failed"
        _rebuild_scenario_aggregates_and_counters(prog_loop2)
        v_pl2 = verifier.verify(prog_loop2, require_raw=True)
        self.assertTrue(v_pl2["artifact_consistent"])
        self.assertFalse(v_pl2["run_accepted"])

        for att, suc in ((0, 0), (2, 0), (3, 1)):
            with self.subTest(defect="progress_ckpt_loop2", attempts=att, successes=suc):
                bad_pl2 = copy.deepcopy(prog_loop2)
                bad_pl2["checkpoint_lifecycle"]["prior_file_writer_attempts"] = att
                bad_pl2["checkpoint_lifecycle"]["prior_successful_file_writes"] = suc
                self.assert_reason(bad_pl2, "checkpoint-counts", unsupported=False)

        # Defect 3 (E5, E6): post-initialization states must retain non-null timing.mach_timebase
        e5 = make_truncated("interrupted-calibration")
        e5["timing"]["mach_timebase"] = None
        e5["scenarios"][0]["calibration_cpu_raw"] = None
        e5["scenarios"][0]["work_plan"] = copy.deepcopy(e5["scenarios"][1]["work_plan"])
        _rebuild_scenario_aggregates_and_counters(e5)
        self.assert_reason(e5, "timebase-invalid", unsupported=False)

        e6 = make_truncated("failed-calibration")
        e6["timing"]["mach_timebase"] = None
        e6["scenarios"][0]["calibration_cpu_raw"] = None
        e6["scenarios"][1]["calibration_cpu_raw"] = None
        self.assert_reason(e6, "timebase-invalid", unsupported=False)

        e8_tb = copy.deepcopy(e5)
        e8_tb["status"] = "failed"
        e8_tb["reason_code"] = "checkpoint-write-failed"
        e8_tb["diagnostic"] = "checkpoint write failed"
        e8_tb["checkpoint_lifecycle"]["checkpoint_failed"] = True
        e8_tb["checkpoint_lifecycle"]["current_request"] = "terminal"
        e8_tb["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        e8_tb["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        self.assert_reason(e8_tb, "timebase-invalid", unsupported=False)

    def test_regression_challenger5_edge_case_mutations(self):
        # Defect N5: argv vs output_file target-kind consistency in direct mode
        for bad_out in ("", "-"):
            with self.subTest(defect="N5_o_file_spoofed", output_file=bad_out):
                n5 = load_fixture()
                n5["configuration"]["output_file"] = bad_out
                n5["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
                n5["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
                self.assert_reason(n5, "checkpoint-policy", unsupported=False)

        n5_eq = load_fixture()
        n5_eq["configuration"]["argv"] = [
            "./memory_benchmark",
            "-C",
            "--count",
            "3",
            "--latency-samples",
            "5",
            "--output=out.json",
        ]
        self.assertTrue(verifier.verify(n5_eq, require_raw=True)["run_accepted"])
        n5_eq["configuration"]["output_file"] = ""
        n5_eq["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        n5_eq["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        self.assert_reason(n5_eq, "checkpoint-policy", unsupported=False)

        for bad_out in ("out.json", ""):
            with self.subTest(defect="N5_o_dash_spoofed", output_file=bad_out):
                n5_dash = load_fixture()
                n5_dash["configuration"]["argv"] = [
                    "./memory_benchmark",
                    "-C",
                    "--count",
                    "3",
                    "--latency-samples",
                    "5",
                    "-o",
                    "-",
                ]
                n5_dash["configuration"]["output_file"] = bad_out
                if bad_out == "":
                    n5_dash["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
                    n5_dash["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
                self.assert_reason(n5_dash, "checkpoint-policy", unsupported=False)

        n5_no_o_ok = load_fixture()
        n5_no_o_ok["configuration"]["argv"] = _strip_cli_value_flag(
            n5_no_o_ok["configuration"]["argv"], ("-o", "--output")
        )
        n5_no_o_ok["configuration"]["output_file"] = ""
        n5_no_o_ok["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        n5_no_o_ok["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        self.assertTrue(verifier.verify(n5_no_o_ok, require_raw=True)["run_accepted"])

        for bad_out in ("out.json", "-"):
            with self.subTest(defect="N5_no_o_spoofed", output_file=bad_out):
                n5_no_o_bad = copy.deepcopy(n5_no_o_ok)
                n5_no_o_bad["configuration"]["output_file"] = bad_out
                self.assert_reason(n5_no_o_bad, "checkpoint-policy", unsupported=False)

        n5_dangling = load_fixture()
        n5_dangling["configuration"]["argv"] = [
            "./memory_benchmark",
            "-C",
            "--count",
            "3",
            "--latency-samples",
            "5",
            "-o",
        ]
        self.assert_reason(n5_dangling, "configuration-invalid", unsupported=False)

        n5_flag_file = load_fixture()
        n5_flag_file["configuration"]["argv"] = [
            "./memory_benchmark",
            "-C",
            "--count",
            "3",
            "--latency-samples",
            "5",
            "-o",
            "./-",
        ]
        n5_flag_file["configuration"]["output_file"] = "./-"
        self.assertTrue(verifier.verify(n5_flag_file, require_raw=True)["run_accepted"])

        # Defect N4: strictly positive sample timing (delta_ticks > 0)
        n4 = load_fixture()
        n4["scenarios"][0]["loop_records"][0]["sample_window_delta_ticks"][0] = "0"
        _rebuild_scenario_aggregates_and_counters(n4)
        self.assertEqual(n4["scenarios"][0]["samples_ns"]["values"][0], 0.0)
        self.assert_reason(n4, "sample-timing-mismatch", unsupported=False)

        # Defect N2: measured loop records must have null status_reason
        n2 = load_fixture()
        n2["scenarios"][0]["loop_records"][0]["status_reason"] = "timer-creation-failed"
        self.assert_reason(n2, "measurement-status", unsupported=False)

        # Defect N3: unrequested affinity hints cannot be applied or carry non-zero code
        n3_init = load_fixture()
        n3_init["scenarios"][0]["loop_records"][0]["thread_hints"]["initiator"]["affinity_applied"] = True
        self.assert_reason(n3_init, "thread-hints-invalid", unsupported=False)

        n3_resp = load_fixture()
        n3_resp["scenarios"][0]["loop_records"][0]["thread_hints"]["responder"]["affinity_applied"] = True
        self.assert_reason(n3_resp, "thread-hints-invalid", unsupported=False)

        n3_code = load_fixture()
        n3_code["scenarios"][0]["loop_records"][0]["thread_hints"]["initiator"]["affinity_code"] = 1
        self.assert_reason(n3_code, "thread-hints-invalid", unsupported=False)

        # Defect N1: terminal checkpoint failure must enforce prior checkpoint counts
        n1_ok_plus1 = make_truncated("terminal-checkpoint-write-failed")
        n1_ok_plus1["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 3
        n1_ok_plus1["checkpoint_lifecycle"]["prior_successful_file_writes"] = 2
        v_n1_ok = verifier.verify(n1_ok_plus1, require_raw=True)
        self.assertTrue(v_n1_ok["artifact_consistent"])
        self.assertFalse(v_n1_ok["run_accepted"])

        for att, suc in ((99, 0), (0, 0), (1, 1), (4, 2)):
            with self.subTest(defect="N1", attempts=att, successes=suc):
                n1_bad = make_truncated("terminal-checkpoint-write-failed")
                n1_bad["checkpoint_lifecycle"]["prior_file_writer_attempts"] = att
                n1_bad["checkpoint_lifecycle"]["prior_successful_file_writes"] = suc
                self.assert_reason(n1_bad, "checkpoint-counts", unsupported=False)

    def test_regression_challenger6_and_adv_mutations(self):
        # Defects P1 / P1b / P1c / P1d / P2: reject -S/--sweep in argv and "sweep" in resolved_sources on direct runs
        p1 = load_fixture()
        p1["configuration"]["argv"] = [
            "./memory_benchmark", "-C", "--count", "3", "--latency-samples", "5", "-S", "count=3", "-o", "out.json"
        ]
        p1["configuration"]["output_file"] = ""
        p1["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        p1["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        self.assert_reason(p1, "configuration-invalid", unsupported=False)

        p1b = load_fixture()
        p1b["configuration"]["argv"] = ["./memory_benchmark", "-C", "--sweep=count=3", "-o", "out.json"]
        p1b["configuration"]["resolved_sources"] = {"count": "default", "latency_samples": "default"}
        p1b["configuration"]["output_file"] = ""
        p1b["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        p1b["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        self.assert_reason(p1b, "configuration-invalid", unsupported=False)

        p1c = copy.deepcopy(p1)
        p1c["configuration"]["output_file"] = "-"
        self.assert_reason(p1c, "configuration-invalid", unsupported=False)

        p1d = load_fixture()
        p1d["configuration"]["argv"] = ["./memory_benchmark", "-C", "-S", "count=3", "-n", "5", "-o", "out.json"]
        p1d["configuration"]["resolved_sources"] = {"count": "sweep", "latency_samples": "explicit"}
        p1d["configuration"]["output_file"] = ""
        p1d["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        p1d["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
        self.assert_reason(p1d, "resolved-sources-invalid", unsupported=False)

        for out_val in ("out.json", "-"):
            with self.subTest(defect="P2", output_file=out_val):
                p2 = copy.deepcopy(p1d)
                p2["configuration"]["output_file"] = out_val
                self.assert_reason(p2, "resolved-sources-invalid", unsupported=False)

        # Nested sweep checks via verify_single(..., allow_sweep_nested=True) and verify_sweep
        nested_bad_rs = copy.deepcopy(p1)
        with self.assertRaises(common.Rejected) as caught_rs:
            verifier.verify_single(nested_bad_rs, allow_sweep_nested=True)
        self.assertEqual(caught_rs.exception.reason, "resolved-sources-invalid")

        nested_bad_out = copy.deepcopy(p1d)
        nested_bad_out["configuration"]["output_file"] = "out.json"
        with self.assertRaises(common.Rejected) as caught_out:
            verifier.verify_single(nested_bad_out, allow_sweep_nested=True)
        self.assertEqual(caught_out.exception.reason, "sweep-nested-output-file-mismatch")

        sweep_no_sweep_rs = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
        for r in sweep_no_sweep_rs["runs"]:
            r["result"]["configuration"]["argv"] = [
                "./memory_benchmark", "-C", "-r", str(r["parameters"]["count"]),
                "-n", str(r["parameters"]["latency-samples"]), "-o", "sweep.json"
            ]
            r["result"]["configuration"]["resolved_sources"] = {"count": "explicit", "latency_samples": "explicit"}
        self.assert_reason(sweep_no_sweep_rs, "resolved-sources-invalid", unsupported=False)

        sweep_no_s_flag = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
        sweep_no_s_flag["runs"][0]["result"]["configuration"]["argv"] = ["./memory_benchmark", "-C", "-o", "sweep.json"]
        self.assert_reason(sweep_no_s_flag, "resolved-sources-invalid", unsupported=False)

        # ADV_dup_o_dash: duplicate -o / --output / --output= rejected; -o -o (filename "-o") allowed
        dup_argvs = [
            (["./memory_benchmark", "-C", "-r", "3", "-n", "5", "-o", "out.json", "-o", "-"], "-", 0),
            (["./memory_benchmark", "-C", "-r", "3", "-n", "5", "-o", "-", "-o", "-"], "-", 0),
            (["./memory_benchmark", "-C", "-r", "3", "-n", "5", "--output=out.json", "-o", "b.json"], "b.json", 2),
            (["./memory_benchmark", "-C", "-r", "3", "-n", "5", "-o", "a.json", "--output=b.json"], "b.json", 2),
        ]
        for bad_argv, out_val, ckpt_cnt in dup_argvs:
            with self.subTest(defect="ADV_dup_o_dash", argv=bad_argv):
                dup_doc = load_fixture()
                dup_doc["configuration"]["argv"] = bad_argv
                dup_doc["configuration"]["output_file"] = out_val
                dup_doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = ckpt_cnt
                dup_doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = ckpt_cnt
                self.assert_reason(dup_doc, "configuration-invalid", unsupported=False)

        dup_sweep = self.make_sweep(counts=(1, 2), sample_counts=(0, 2))
        dup_sweep["runs"][0]["result"]["configuration"]["argv"].extend(["-o", "-"])
        self.assert_reason(dup_sweep, "configuration-invalid", unsupported=False)

        dash_o_file = load_fixture()
        dash_o_file["configuration"]["argv"] = ["./memory_benchmark", "-C", "--count", "3", "--latency-samples", "5", "-o", "-o"]
        dash_o_file["configuration"]["output_file"] = "-o"
        self.assertTrue(verifier.verify(dash_o_file, require_raw=True)["run_accepted"])

        # Defects P4 / P4b: delta_ticks == 0 rejected on headline_cpu_raw and calibration_cpu_raw
        p4 = load_fixture()
        rec0 = p4["scenarios"][0]["loop_records"][0]
        rec0["headline_cpu_raw"]["stop_ticks"] = rec0["headline_cpu_raw"]["start_ticks"]
        rec0["headline_cpu_raw"]["delta_ticks"] = "0"
        rec0["headline_elapsed_seconds"] = 1e-16
        h_rt = p4["scenarios"][0]["work_plan"]["headline_round_trips"]
        rec0["round_trip_ns"] = (1e-16 * 1e9) / float(h_rt)
        rec0["one_way_estimate_ns"] = 0.5 * rec0["round_trip_ns"]
        rec0["duration_quality"] = verifier.classify_duration_quality(1e-16)
        _rebuild_scenario_aggregates_and_counters(p4)
        self.assert_reason(p4, "elapsed-invalid", unsupported=False)

        p4b = load_fixture()
        scen0 = p4b["scenarios"][0]
        scen0["calibration_cpu_raw"]["stop_ticks"] = scen0["calibration_cpu_raw"]["start_ticks"]
        scen0["calibration_cpu_raw"]["delta_ticks"] = "0"
        wp0 = scen0["work_plan"]
        wp0["calibration_elapsed_seconds"] = 1e-16
        wp0["calibration_round_trip_ns"] = (1e-16 * 1e9) / float(verifier.CALIBRATION_ROUND_TRIPS)
        wp0["warmup_round_trips"] = verifier.calculate_duration_scaled_count(
            1e-16, verifier.CALIBRATION_ROUND_TRIPS, verifier.WARMUP_TARGET_SECONDS, verifier.MIN_WARMUP_ROUND_TRIPS
        )
        wp0["headline_round_trips"] = verifier.calculate_duration_scaled_count(
            1e-16, verifier.CALIBRATION_ROUND_TRIPS, verifier.HEADLINE_TARGET_SECONDS, verifier.MIN_HEADLINE_ROUND_TRIPS
        )
        wp0["sample_window_round_trips"] = verifier.calculate_duration_scaled_count(
            1e-16, verifier.CALIBRATION_ROUND_TRIPS, verifier.SAMPLE_WINDOW_TARGET_SECONDS, verifier.MIN_SAMPLE_WINDOW_ROUND_TRIPS
        )
        for rec in scen0["loop_records"]:
            rec["round_trip_ns"] = (rec["headline_elapsed_seconds"] * 1e9) / float(wp0["headline_round_trips"])
            rec["one_way_estimate_ns"] = 0.5 * rec["round_trip_ns"]
        _rebuild_scenario_aggregates_and_counters(p4b)
        self.assert_reason(p4b, "calibration-mismatch", unsupported=False)

        # Defect P10: pre-calibration terminal checkpoint failure prior counts
        p10_base = make_truncated("failed-precalibration")
        p10_base["checkpoint_lifecycle"]["checkpoint_failed"] = True
        p10_base["checkpoint_lifecycle"]["current_request"] = "terminal"
        p10_base["reason_code"] = "checkpoint-write-failed"
        p10_base["diagnostic"] = "checkpoint write failed"
        for att in (0, 1):
            with self.subTest(defect="P10_ok", attempts=att):
                p10_ok = copy.deepcopy(p10_base)
                p10_ok["checkpoint_lifecycle"]["prior_file_writer_attempts"] = att
                p10_ok["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
                v_p10 = verifier.verify(p10_ok, require_raw=False)
                self.assertTrue(v_p10["artifact_consistent"])
                self.assertFalse(v_p10["run_accepted"])

        for att, suc in ((99, 99), (1, 1), (2, 0)):
            with self.subTest(defect="P10_bad", attempts=att, successes=suc):
                p10_bad = copy.deepcopy(p10_base)
                p10_bad["checkpoint_lifecycle"]["prior_file_writer_attempts"] = att
                p10_bad["checkpoint_lifecycle"]["prior_successful_file_writes"] = suc
                self.assert_reason(p10_bad, "checkpoint-counts", unsupported=False)

        # Defect P3: extra unknown keys in statistics blocks
        for block_key, expected_reason in (
            ("round_trip_ns", "aggregate-statistic-mismatch"),
            ("one_way_estimate_ns", "aggregate-statistic-mismatch"),
            ("samples_ns", "pooled-sample-statistic-mismatch"),
        ):
            with self.subTest(defect="P3", block=block_key):
                p3 = load_fixture()
                p3["scenarios"][0][block_key]["statistics"]["extra_stat"] = 123.45
                self.assert_reason(p3, expected_reason, unsupported=False)

        # Defect P12: affinity_requested and not affinity_applied => affinity_code != 0
        for side in ("initiator", "responder"):
            with self.subTest(defect="P12", side=side):
                p12 = load_fixture()
                p12["scenarios"][1]["loop_records"][0]["thread_hints"][side]["affinity_applied"] = False
                p12["scenarios"][1]["loop_records"][0]["thread_hints"][side]["affinity_code"] = 0
                _rebuild_scenario_aggregates_and_counters(p12)
                self.assert_reason(p12, "thread-hints-invalid", unsupported=False)


if __name__ == "__main__":
    unittest.main()
