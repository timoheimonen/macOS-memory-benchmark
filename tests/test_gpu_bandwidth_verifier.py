"""Independent O(1) vs brute-force differential checks, golden vectors,
schema-v2 fixture verification, --max-work bounded oracle, truncated/failed/
checkpoint-failed lifecycle states, strict JSON limits, and semantic tamper
mutation tests for verify_gpu_bandwidth_result.py.
"""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "script-examples"))

import cpu_verify_common as common
import verify_gpu_bandwidth_result as verifier

FIXTURE_PATH = ROOT / "tests/fixtures/gpu-bandwidth-schema-v2-complete-current.json"
VERIFIER_SCRIPT = ROOT / "script-examples/verify_gpu_bandwidth_result.py"


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _strip_cli_flag(argv, flags):
    out = []
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok in flags:
            idx += 2
            continue
        if any(tok.startswith(f + "=") for f in flags if f.startswith("--")):
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def brute_force_pattern_bytes(byte_count, seed, pattern_tag, pattern_pass):
    """Exact byte-by-byte buffer population matching MSL gpu_fill_pattern / gpu_write_bandwidth."""
    buf = bytearray(byte_count)
    vector_count = byte_count // 16
    tail_bytes = byte_count % 16

    for vec_idx in range(vector_count):
        base_word = vec_idx * 4
        for lane in range(4):
            w = verifier.pattern_word(base_word + lane, seed, pattern_tag, pattern_pass)
            off = (base_word + lane) * 4
            buf[off : off + 4] = w.to_bytes(4, "little")

    if tail_bytes != 0:
        tail_off = vector_count * 16
        tail_words = (tail_bytes + 3) // 4
        for tw in range(tail_words):
            consumed = tw * 4
            count = min(4, tail_bytes - consumed)
            w_idx = vector_count * 4 + tw
            val = verifier.pattern_word(w_idx, seed, pattern_tag, pattern_pass)
            for b in range(count):
                buf[tail_off + consumed + b] = (val >> (b * 8)) & 0xFF
    return buf


def brute_force_buffer_reduce(buf, *, timed, ew1=1, ew2=1, tok1=0, tok2=0):
    """Exact MSL word-by-word timed/final reduction over a byte buffer."""
    byte_count = len(buf)
    vector_count = byte_count // 16
    tail_bytes = byte_count % 16
    a1 = 0
    a2 = 0

    def acc_word(val, w_idx):
        nonlocal a1, a2
        w_idx32 = w_idx & common.U32
        if timed:
            a1 = (a1 + val + w_idx32 * verifier.TIMED_INDEX_FIRST) & common.U32
            a2 = (
                a2
                + val * verifier.TIMED_VALUE_SECOND
                + w_idx32 * verifier.TIMED_INDEX_SECOND
            ) & common.U32
        else:
            a1 = (a1 + val + w_idx32 * verifier.CHECKSUM_INDEX_FIRST) & common.U32
            a2 = (
                a2
                + val * verifier.CHECKSUM_VALUE_SECOND
                + w_idx32 * verifier.CHECKSUM_INDEX_SECOND
            ) & common.U32

    for vec_idx in range(vector_count):
        base_word = vec_idx * 4
        for lane in range(4):
            off = (base_word + lane) * 4
            val = int.from_bytes(buf[off : off + 4], "little")
            acc_word(val, base_word + lane)

    if tail_bytes != 0:
        tail_off = vector_count * 16
        tail_words = (tail_bytes + 3) // 4
        for tw in range(tail_words):
            consumed = tw * 4
            count = min(4, tail_bytes - consumed)
            val = 0
            for b in range(count):
                val |= buf[tail_off + consumed + b] << (b * 8)
            acc_word(val, vector_count * 4 + tw)

    if timed:
        a1 = (a1 * ew1 + tok1) & common.U32
        a2 = (a2 * ew2 + tok2) & common.U32
    return a1, a2


def brute_force_gpu_oracle(operation, byte_count, op_seed, passes):
    """Full end-to-end byte-buffer simulation of Metal GPU read/write/copy + checksum."""
    acc1 = 0
    acc2 = 0
    if operation == "read":
        buf_a = brute_force_pattern_bytes(byte_count, op_seed, verifier.READ_SOURCE_PATTERN_TAG, 0)
        for p in range(passes):
            ew1, ew2, tok1, tok2 = verifier.derive_timed_accumulator_domains(
                operation, byte_count, op_seed, p, 0
            )
            p1, p2 = brute_force_buffer_reduce(buf_a, timed=True, ew1=ew1, ew2=ew2, tok1=tok1, tok2=tok2)
            acc1 = (acc1 + p1) & common.U32
            acc2 = (acc2 + p2) & common.U32
        return (acc1, acc2), None

    if operation == "write":
        buf_a = bytearray(byte_count)
        for p in range(passes):
            buf_a = brute_force_pattern_bytes(byte_count, op_seed, verifier.WRITE_PATTERN_TAG, p)
            ew1, ew2, tok1, tok2 = verifier.derive_timed_accumulator_domains(
                operation, byte_count, op_seed, p, 0
            )
            p1, p2 = brute_force_buffer_reduce(buf_a, timed=True, ew1=ew1, ew2=ew2, tok1=tok1, tok2=tok2)
            acc1 = (acc1 + p1) & common.U32
            acc2 = (acc2 + p2) & common.U32
        chk = brute_force_buffer_reduce(buf_a, timed=False)
        return (acc1, acc2), chk

    # copy: alternates direction buf_a -> buf_b (even p) and buf_b -> buf_a (odd p)
    buf_a = brute_force_pattern_bytes(byte_count, op_seed, verifier.COPY_SOURCE_PATTERN_TAG, 0)
    buf_b = bytearray(byte_count)
    last_out = buf_a
    for p in range(passes):
        direction = p & 1
        src, dst = (buf_a, buf_b) if direction == 0 else (buf_b, buf_a)
        dst[:] = src
        last_out = dst
        ew1, ew2, tok1, tok2 = verifier.derive_timed_accumulator_domains(
            operation, byte_count, op_seed, p, direction
        )
        p1, p2 = brute_force_buffer_reduce(dst, timed=True, ew1=ew1, ew2=ew2, tok1=tok1, tok2=tok2)
        acc1 = (acc1 + p1) & common.U32
        acc2 = (acc2 + p2) & common.U32
    chk = brute_force_buffer_reduce(last_out, timed=False)
    return (acc1, acc2), chk


def _rebuild_aggregates_counters_and_warnings(doc):
    rows = doc["measurements"]
    loop_count = doc["configuration"]["loop_count"]
    attempted_measurements = sum(1 for m in rows if m["warmup"]["status"] != "not-run")
    terminal_measurements = sum(1 for m in rows if m["status"] != "not-run")
    completed_measurements = sum(
        1
        for m in rows
        if m["timed"]["status"] == "success"
        and m["timed"]["command_buffer_status"] == "completed"
        and m["validation"]["validation_status"] != "not-run"
    )
    validated_measurements = sum(1 for m in rows if m["status"] == "measured")

    for l_idx, rec in enumerate(doc["loop_records"]):
        slice_rows = rows[l_idx * 3 : (l_idx + 1) * 3]
        rec["measurements"] = copy.deepcopy(slice_rows)
        rec["realized_order"] = [
            m["operation"] for m in slice_rows if m["warmup"]["status"] != "not-run"
        ]

    attempted_loops = sum(1 for rec in doc["loop_records"] if rec["realized_order"])
    completed_loops = sum(
        1
        for rec in doc["loop_records"]
        if all(m["status"] == "measured" for m in rec["measurements"])
    )

    doc["counters"].update(
        planned_loops=loop_count,
        attempted_loops=attempted_loops,
        completed_loops=completed_loops,
        planned_measurements=len(rows),
        attempted_measurements=attempted_measurements,
        terminal_measurements=terminal_measurements,
        completed_measurements=completed_measurements,
        validated_measurements=validated_measurements,
    )

    warnings = []
    for op in verifier.OPERATIONS:
        vals = [m["value_gb_s"] for m in rows if m["operation"] == op and m["status"] == "measured"]
        n = len(vals)
        stats = common.compute_statistics(vals)
        agg = doc["aggregates"][op]
        agg["sample_count"] = n
        agg["values_gb_s"] = vals
        agg["status"] = "unavailable" if n == 0 else ("complete" if n == loop_count else "partial")
        agg["headline_semantics"] = "median-p50" if n > 1 else "single-measurement"
        if stats is None:
            agg["headline_gb_s"] = None
            agg["statistics"] = None
            agg["stability_quality"] = "insufficient-samples"
        else:
            agg["headline_gb_s"] = vals[0] if n == 1 else stats["median"]
            agg["statistics"] = {
                k: v for k, v in stats.items() if k != "sample_count"
            }
            cv = stats["coefficient_of_variation_pct"]
            if n < 3:
                agg["stability_quality"] = "insufficient-samples"
            elif cv is not None and cv > verifier.GPU_CV_WARNING_THRESHOLD_PCT:
                agg["stability_quality"] = "noisy"
                warnings.append(f"{op}-high-cv")
            else:
                agg["stability_quality"] = "stable"

    all_validated = len(rows) > 0 and validated_measurements == len(rows)
    results_complete = all_validated and not doc["interruption_requested"]
    doc["results_complete"] = results_complete
    doc["run_accepted"] = (
        doc["status"] == "complete"
        and results_complete
        and not doc["checkpoint_lifecycle"]["checkpoint_failed"]
    )
    doc["operation_order_balance_complete"] = all_validated and (completed_loops % 3 == 0)
    if results_complete and not doc["operation_order_balance_complete"]:
        warnings.append("operation-order-not-balanced")

    snaps = [doc["environment"]["start"], doc["environment"]["end"]]
    for m in rows:
        snaps.extend((m["environment_before"], m["environment_after"]))
    if any(
        s["thermal_state"] not in ("nominal", "unavailable")
        or (s["low_power_mode_available"] and s["low_power_mode_enabled"])
        for s in snaps
    ):
        warnings.append("environment-not-nominal")
    if doc["backend"]["allocation"]["exceeds_recommended_working_set"]:
        warnings.append("recommended-working-set-exceeded")
    doc["quality_warnings"] = warnings


def _make_empty_resource():
    return {
        "label": "",
        "storage_mode": "",
        "cpu_cache_mode": "",
        "hazard_tracking_mode": "",
        "resource_options_uint64_decimal": "0",
        "length_bytes": "0",
    }


def _make_unstarted_allocation():
    empty_res = _make_empty_resource()
    return {
        "status": "failed",
        "reason_code": "allocation-not-attempted",
        "error": {"domain": None, "code": 0, "description": None},
        "requested_buffer_size_bytes": "0",
        "auxiliary_bytes": "0",
        "required_total_bytes": "0",
        "memory_budget_bytes": "0",
        "current_allocated_size_before_bytes": "0",
        "current_allocated_size_peak_bytes": "0",
        "current_allocated_size_after_release_bytes": "0",
        "recommended_working_set_available": False,
        "recommended_working_set_headroom_bytes": None,
        "recommended_working_set_headroom_fraction": None,
        "exceeds_recommended_working_set": False,
        "buffer_a": copy.deepcopy(empty_res),
        "buffer_b": copy.deepcopy(empty_res),
        "status_buffer": copy.deepcopy(empty_res),
    }


def _make_uncalculated_memory_budget():
    return {
        "valid": False,
        "reason_code": "memory-budget-not-calculated",
        "requested_buffer_bytes": "0",
        "auxiliary_bytes": "0",
        "required_total_bytes": "0",
        "available_memory_bytes": "0",
        "memory_budget_bytes": "0",
        "used_fallback": False,
    }


def _make_unstarted_phase():
    return {
        "status": "not-run",
        "reason_code": "not-run",
        "command_buffer_status": "not-run",
        "command_buffer_count": 0,
        "compute_encoder_count": 0,
        "dispatch_count": 0,
        "data_initialization_dispatch_count": 0,
        "benchmark_operation_dispatch_count": 0,
        "validation_dispatch_count": 0,
        "status_reset_count": 0,
        "error": {"domain": None, "code": 0, "description": None},
    }


def _make_unstarted_timed():
    out = _make_unstarted_phase()
    out.update(
        gpu_start_seconds=None,
        gpu_end_seconds=None,
        gpu_elapsed_seconds=None,
        host_wall_seconds=None,
        host_submit_seconds=None,
        host_wait_end_seconds=None,
        queue_delay_seconds=None,
        expected_timed_accumulator=None,
        actual_timed_accumulator=None,
    )
    return out


def _make_unstarted_validation():
    out = _make_unstarted_phase()
    out.update(
        validation_status="not-run",
        timed_accumulator_algorithm="gpu-dual-mod32-v2",
        final_checksum_algorithm="not-applicable",
        expected_final_checksum=None,
        actual_final_checksum=None,
    )
    return out


def _attach_unstarted_schedule(doc):
    """Give doc the fixture's 3-loop schedule as never-attempted slots bound to doc's plans and backend."""
    template = load_fixture()
    doc["measurements"] = template["measurements"]
    doc["loop_records"] = template["loop_records"]
    for m in doc["measurements"]:
        plan = doc["work_plans"][verifier.OPERATIONS.index(m["operation"])]
        m["status"] = "not-run"
        m["reason_code"] = "not-run"
        m["value_gb_s"] = None
        m["work_plan"] = copy.deepcopy(plan)
        m["work_policy"] = "automatic-frozen-work" if plan["valid"] else "not-resolved"
        m["duration_quality"] = "not-run"
        m["warmup"] = _make_unstarted_phase()
        m["precondition"] = _make_unstarted_phase()
        m["timed"] = _make_unstarted_timed()
        m["validation"] = _make_unstarted_validation()
        for rk in ("buffer_a", "buffer_b", "status_buffer"):
            m["resources"][rk] = copy.deepcopy(doc["backend"]["allocation"][rk])
        m["kernel_revision"] = doc["backend"]["compilation"]["kernel_revision"]
        m["kernel_source_sha256"] = doc["backend"]["compilation"]["kernel_source_sha256"]
    _rebuild_aggregates_counters_and_warnings(doc)


def make_truncated(mode):
    """Derive a valid partial/interrupted/failed/checkpoint-failed/unsupported Schema-2 doc."""
    doc = load_fixture()
    if mode in (
        "partial",
        "interrupted",
        "failed",
        "failed-accumulator-mismatch",
        "failed-checksum-mismatch",
        "progress-checkpoint-failed",
    ):
        keep = (
            3
            if mode in ("partial", "progress-checkpoint-failed", "failed", "failed-accumulator-mismatch")
            else 2
        )
        for idx, m in enumerate(doc["measurements"]):
            if idx < keep:
                continue
            m["status"] = (
                "not-run"
                if mode == "partial"
                else "interrupted" if mode == "interrupted" else "failed"
            )
            m["reason_code"] = (
                "not-run"
                if mode == "partial"
                else "interruption-before-task"
                if mode == "interrupted"
                else "not-run-after-runtime-failure"
            )
            m["value_gb_s"] = None
            m["duration_quality"] = "not-run"
            m["warmup"] = _make_unstarted_phase()
            m["precondition"] = _make_unstarted_phase()
            m["timed"] = _make_unstarted_timed()
            m["validation"] = _make_unstarted_validation()

        if mode == "partial":
            doc["status"] = "partial"
            doc["reason_code"] = "partial-results"
            doc["checkpoint_lifecycle"].update(
                current_request="progress",
                prior_file_writer_attempts=0,
                prior_successful_file_writes=0,
            )
        elif mode == "interrupted":
            doc["status"] = "interrupted"
            doc["reason_code"] = "interruption-requested"
            doc["interruption_requested"] = True
            doc["checkpoint_lifecycle"].update(
                current_request="terminal",
                prior_file_writer_attempts=0,
                prior_successful_file_writes=0,
            )
        elif mode == "progress-checkpoint-failed":
            doc["status"] = "failed"
            doc["reason_code"] = "checkpoint-write-failed"
            doc["checkpoint_lifecycle"].update(
                checkpoint_failed=True,
                current_request="progress",
                prior_file_writer_attempts=0,
                prior_successful_file_writes=0,
            )
        elif mode == "failed-accumulator-mismatch":
            m_fail = doc["measurements"][2]
            m_fail["status"] = "invalid"
            m_fail["reason_code"] = "timed-accumulator-mismatch"
            m_fail["value_gb_s"] = None
            prev = int(m_fail["timed"]["actual_timed_accumulator"]["first_uint32_decimal"])
            m_fail["timed"]["actual_timed_accumulator"]["first_uint32_decimal"] = str((prev + 1) & common.U32)
            m_fail["validation"] = _make_unstarted_validation()
            m_fail["validation"]["status"] = "success"
            m_fail["validation"]["reason_code"] = "timed-accumulator-mismatch"
            m_fail["validation"]["validation_status"] = "mismatch"
            m_fail["validation"]["final_checksum_algorithm"] = "gpu-dual-mod32-v1"
            doc["status"] = "failed"
            doc["reason_code"] = "timed-accumulator-mismatch"
            doc["checkpoint_lifecycle"].update(
                current_request="terminal",
                prior_file_writer_attempts=0,
                prior_successful_file_writes=0,
            )
        elif mode == "failed-checksum-mismatch":
            m_fail = doc["measurements"][1]
            m_fail["status"] = "invalid"
            m_fail["reason_code"] = "final-checksum-mismatch"
            m_fail["value_gb_s"] = None
            m_fail["validation"]["reason_code"] = "final-checksum-mismatch"
            m_fail["validation"]["validation_status"] = "mismatch"
            prev = int(m_fail["validation"]["actual_final_checksum"]["first_uint32_decimal"])
            m_fail["validation"]["actual_final_checksum"]["first_uint32_decimal"] = str((prev + 1) & common.U32)
            doc["status"] = "failed"
            doc["reason_code"] = "final-checksum-mismatch"
            doc["checkpoint_lifecycle"].update(
                current_request="terminal",
                prior_file_writer_attempts=0,
                prior_successful_file_writes=0,
            )
        else:
            # In-run failure at measurement index 2 (after 2 measured slots)
            m_fail = doc["measurements"][2]
            m_fail["status"] = "invalid"
            m_fail["reason_code"] = "invalid-gpu-timestamp"
            m_fail["value_gb_s"] = None
            m_fail["timed"]["gpu_start_seconds"] = 0.0
            m_fail["timed"]["gpu_end_seconds"] = 0.0
            m_fail["timed"]["gpu_elapsed_seconds"] = 0.0
            m_fail["duration_quality"] = "invalid-duration"
            m_fail["validation"] = _make_unstarted_validation()
            m_fail["validation"]["status"] = "success"
            m_fail["validation"]["reason_code"] = "not-run-timer-invalid"
            m_fail["validation"]["validation_status"] = "not-run-timer-invalid"
            doc["status"] = "failed"
            doc["reason_code"] = "invalid-gpu-timestamp"
            doc["checkpoint_lifecycle"].update(
                current_request="terminal",
                prior_file_writer_attempts=0,
                prior_successful_file_writes=0,
            )
        _rebuild_aggregates_counters_and_warnings(doc)
        return doc

    if mode == "terminal-checkpoint-failed":
        doc["status"] = "failed"
        doc["reason_code"] = "checkpoint-write-failed"
        doc["checkpoint_lifecycle"]["checkpoint_failed"] = True
        doc["checkpoint_lifecycle"]["current_request"] = "terminal"
        _rebuild_aggregates_counters_and_warnings(doc)
        return doc

    if mode == "unsupported":
        doc["status"] = "unsupported"
        doc["reason_code"] = "metal-device-unavailable"
        doc["backend"]["initialization_status"] = "unsupported"
        doc["backend"]["reason_code"] = "metal-device-unavailable"
        doc["backend"]["compilation"]["kernel_revision"] = ""
        doc["backend"]["compilation"]["kernel_source_sha256"] = ""
        doc["backend"]["allocation"] = _make_unstarted_allocation()
        doc["memory_budget"] = _make_uncalculated_memory_budget()
        for wp in doc["work_plans"]:
            wp["valid"] = False
            wp["reason_code"] = "not-resolved"
            wp["plan_identity"] = ""
        for op in verifier.OPERATIONS:
            doc["excluded_calibration_attempts"][op] = []
        # A run that ends before a successful resource allocation publishes no schedule.
        doc["measurements"] = []
        doc["loop_records"] = []
        doc["checkpoint_lifecycle"].update(
            current_request="terminal",
            prior_file_writer_attempts=0,
            prior_successful_file_writes=0,
        )
        _rebuild_aggregates_counters_and_warnings(doc)
        return doc

    raise ValueError(f"Unknown truncated mode: {mode}")


def make_explicit_fixed_work_doc(loop_count=3, output_file="explicit.json"):
    """Construct a valid explicit -i 2 artifact derived from the real fixture."""
    doc = load_fixture()
    doc["configuration"]["iterations"] = 2
    doc["configuration"]["work_policy"] = "explicit-fixed-work"
    doc["configuration"]["loop_count"] = loop_count
    doc["configuration"]["output_file"] = output_file
    argv = _strip_cli_flag(doc["configuration"]["argv"], {"-r", "--count", "-o", "--output"})
    argv.extend(["-i", "2", "-r", str(loop_count)])
    if output_file is not None:
        argv.extend(["-o", output_file])
    doc["configuration"]["argv"] = argv

    for op in verifier.OPERATIONS:
        doc["excluded_calibration_attempts"][op] = []

    for wp in doc["work_plans"]:
        op = wp["operation"]
        wp["passes"] = 2
        wp["dispatch_count"] = 2
        wp["exact_payload_bytes"] = str(int(wp["bytes_per_pass"]) * 2)
        wp["calibration_policy"] = "explicit-fixed-work"
        wp["plan_identity"] = verifier.reconstruct_plan_identity(wp)

    base_measurements = doc["measurements"][:3]
    new_measurements = []
    new_loops = []
    for l_idx in range(loop_count):
        planned = [verifier.OPERATIONS[(l_idx + pos) % 3] for pos in range(3)]
        loop_ms = []
        for pos, op in enumerate(planned):
            template = copy.deepcopy(next(m for m in base_measurements if m["operation"] == op))
            wp = copy.deepcopy(next(w for w in doc["work_plans"] if w["operation"] == op))
            template["loop_index"] = l_idx
            template["operation_order_position"] = pos
            template["work_policy"] = "explicit-fixed-work"
            template["work_plan"] = wp

            buf_bytes = int(wp["effective_buffer_bytes"])
            op_seed = int(wp["operation_seed_uint64_decimal"])
            acc1, acc2 = verifier.expected_timed_accumulator(op, buf_bytes, op_seed, 2)
            t = template["timed"]
            t["dispatch_count"] = 2
            t["benchmark_operation_dispatch_count"] = 2
            t["gpu_start_seconds"] = 100.0 + l_idx * 10.0 + pos
            t["gpu_elapsed_seconds"] = 0.002 + 0.0001 * l_idx
            t["gpu_end_seconds"] = t["gpu_start_seconds"] + t["gpu_elapsed_seconds"]
            t["host_wall_seconds"] = t["gpu_elapsed_seconds"] + 0.0005
            t["host_wait_end_seconds"] = t["host_submit_seconds"] + t["host_wall_seconds"]
            t["expected_timed_accumulator"] = {
                "first_uint32_decimal": str(acc1),
                "second_uint32_decimal": str(acc2),
            }
            t["actual_timed_accumulator"] = copy.deepcopy(t["expected_timed_accumulator"])
            template["duration_quality"] = verifier.classify_gpu_duration_quality(
                t["gpu_elapsed_seconds"],
                2,
                verifier.calculate_gpu_pass_limits(buf_bytes, op),
            )
            template["value_gb_s"] = int(wp["exact_payload_bytes"]) / t["gpu_elapsed_seconds"] / 1e9

            chk = verifier.expected_final_checksum(op, buf_bytes, op_seed, 2)
            if chk is not None:
                template["validation"]["expected_final_checksum"] = {
                    "first_uint32_decimal": str(chk[0]),
                    "second_uint32_decimal": str(chk[1]),
                }
                template["validation"]["actual_final_checksum"] = copy.deepcopy(
                    template["validation"]["expected_final_checksum"]
                )
            new_measurements.append(template)
            loop_ms.append(copy.deepcopy(template))
        new_loops.append(
            {
                "loop_index": l_idx,
                "planned_order": planned,
                "realized_order": list(planned),
                "measurements": loop_ms,
            }
        )

    doc["measurements"] = new_measurements
    doc["loop_records"] = new_loops

    interval = max(1, (loop_count + 7) // 8)
    doc["checkpoint_lifecycle"]["snapshot_interval_loops"] = interval
    if output_file in (None, "-"):
        doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 0
        doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = 0
    else:
        prior = (loop_count - 1) // interval
        doc["checkpoint_lifecycle"]["prior_file_writer_attempts"] = prior
        doc["checkpoint_lifecycle"]["prior_successful_file_writes"] = prior

    _rebuild_aggregates_counters_and_warnings(doc)
    return doc


class GpuBandwidthVerifierTests(unittest.TestCase):
    def assert_reason(self, doc, reason, unsupported=None, **kwargs):
        with self.assertRaises(common.Rejected) as caught:
            verifier.verify(doc, **kwargs)
        self.assertEqual(caught.exception.reason, reason)
        if unsupported is not None:
            self.assertEqual(caught.exception.unsupported, unsupported)

    def test_valid_fixture_cli_and_stdin(self):
        doc = load_fixture()
        verdict = verifier.verify(doc, require_gpu_timing=True)
        self.assertTrue(verdict["artifact_consistent"])
        self.assertTrue(verdict["run_accepted"])
        self.assertEqual(verdict["artifact_kind"], "gpu_bandwidth")
        self.assertEqual(verdict["checks"]["checksum"], "independent-oracle")
        self.assertEqual(verdict["checks"]["timing"], "gpu-timestamps")
        self.assertEqual(verdict["checks"]["build"], "manifest-only")
        self.assertGreater(verdict["oracle_work_used"], 0)

        proc = subprocess.run(
            [
                sys.executable,
                str(VERIFIER_SCRIPT),
                str(FIXTURE_PATH),
                "--require-gpu-timing",
                "--require-raw-timing",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["run_accepted"])

        stdin_proc = subprocess.run(
            [sys.executable, str(VERIFIER_SCRIPT), "-", "--require-gpu-timing"],
            input=FIXTURE_PATH.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(stdin_proc.returncode, 0, stdin_proc.stdout + stdin_proc.stderr)
        self.assertTrue(json.loads(stdin_proc.stdout)["run_accepted"])

    def test_o1_oracle_matches_brute_force_including_unaligned_tails(self):
        byte_sizes = (1, 3, 4, 7, 15, 16, 17, 31, 33, 64, 4097)
        passes_list = (1, 2, 3, 7)
        for byte_count in byte_sizes:
            for op in verifier.OPERATIONS:
                op_seed = verifier.derive_operation_seed(424242, op)
                for passes in passes_list:
                    with self.subTest(op=op, byte_count=byte_count, passes=passes):
                        bf_acc, bf_chk = brute_force_gpu_oracle(op, byte_count, op_seed, passes)
                        o1_acc = verifier.expected_timed_accumulator(op, byte_count, op_seed, passes)
                        o1_chk = verifier.expected_final_checksum(op, byte_count, op_seed, passes)
                        self.assertEqual(o1_acc, bf_acc)
                        self.assertEqual(o1_chk, bf_chk)

    def test_cpp_golden_vectors_512mib_seed_6102026(self):
        """Exact golden vectors matching tests/test_gpu_work_plan.cpp:339-346."""
        buffer_bytes = 512 * 1024 * 1024
        base_seed = 6102026
        expected_24 = {
            "read": (1292850922, 1629732278),
            "write": (1684113256, 3742197060),
            "copy": (1151773566, 3961788034),
        }
        expected_64 = {
            "read": (2454305124, 2861025294),
            "write": (1933397850, 2368268164),
            "copy": (1074271602, 2541544478),
        }
        for op in verifier.OPERATIONS:
            op_seed = verifier.derive_operation_seed(base_seed, op)
            self.assertEqual(
                verifier.expected_timed_accumulator(op, buffer_bytes, op_seed, 24),
                expected_24[op],
            )
            self.assertEqual(
                verifier.expected_timed_accumulator(op, buffer_bytes, op_seed, 64),
                expected_64[op],
            )

    def test_work_plan_limits_and_35_field_identity(self):
        small_read = verifier.calculate_gpu_pass_limits(1024 * 1024, "read")
        self.assertTrue(small_read["dispatch_cap_is_limiting"])
        self.assertFalse(small_read["payload_cap_is_limiting"])
        self.assertEqual(small_read["effective_maximum_passes"], 16384)

        med_copy = verifier.calculate_gpu_pass_limits(64 * 1024 * 1024, "copy")
        self.assertFalse(med_copy["dispatch_cap_is_limiting"])
        self.assertTrue(med_copy["payload_cap_is_limiting"])
        self.assertEqual(med_copy["effective_maximum_passes"], 512)

        doc = load_fixture()
        for wp in doc["work_plans"]:
            rebuilt = verifier.reconstruct_plan_identity(wp)
            self.assertEqual(rebuilt, wp["plan_identity"])
            self.assertEqual(len(rebuilt.split("|")), 36)  # prefix + 35 key=value fields

    def test_explicit_iterations_stdout_disabled_and_unbalanced_variants(self):
        for label, doc in (
            ("explicit-file", make_explicit_fixed_work_doc(loop_count=3, output_file="out.json")),
            ("explicit-stdout", make_explicit_fixed_work_doc(loop_count=3, output_file="-")),
            ("explicit-disabled", make_explicit_fixed_work_doc(loop_count=3, output_file=None)),
            ("explicit-unbalanced", make_explicit_fixed_work_doc(loop_count=2, output_file="out.json")),
        ):
            with self.subTest(variant=label):
                verdict = verifier.verify(doc, require_gpu_timing=True)
                self.assertTrue(verdict["artifact_consistent"])
                self.assertTrue(verdict["run_accepted"])
                if label == "explicit-unbalanced":
                    self.assertIn("operation-order-not-balanced", doc["quality_warnings"])
                    self.assertFalse(doc["operation_order_balance_complete"])

    def test_lifecycle_states_consistent_but_not_accepted(self):
        for mode in (
            "partial",
            "interrupted",
            "failed",
            "failed-accumulator-mismatch",
            "failed-checksum-mismatch",
            "progress-checkpoint-failed",
            "terminal-checkpoint-failed",
            "unsupported",
        ):
            with self.subTest(mode=mode):
                doc = make_truncated(mode)
                verdict = verifier.verify(doc, require_gpu_timing=False)
                self.assertTrue(verdict["artifact_consistent"])
                self.assertFalse(verdict["run_accepted"])
                if mode == "terminal-checkpoint-failed":
                    self.assertTrue(doc["results_complete"])
                    self.assertEqual(doc["status"], "failed")
                    self.assertEqual(doc["reason_code"], "checkpoint-write-failed")

        # Terminal checkpoint failure also permits attempts = expected_prior + 1
        post_attempt = make_truncated("terminal-checkpoint-failed")
        post_attempt["checkpoint_lifecycle"]["prior_file_writer_attempts"] += 1
        self.assertTrue(verifier.verify(post_attempt)["artifact_consistent"])

        # --require-gpu-timing rejects unattempted unsupported & timer-invalid runs with exit 2
        for mode in ("unsupported", "failed"):
            with self.subTest(require_gpu_timing_mode=mode):
                self.assert_reason(
                    make_truncated(mode),
                    "unsupported-missing-gpu-timing",
                    unsupported=True,
                    require_gpu_timing=True,
                )

        # Failure before backend initialization (runner exception while capturing provenance): the backend keeps
        # its default failed / backend-not-initialized state, the build manifest is unavailable, and no schedule
        # is published.
        pre_init = make_truncated("unsupported")
        pre_init["status"] = "failed"
        pre_init["reason_code"] = "runner-exception"
        pre_init["backend"]["initialization_status"] = "failed"
        pre_init["backend"]["reason_code"] = "backend-not-initialized"
        pre_init["build_manifest"] = {
            "manifest_version": 1,
            "status": "unavailable",
            "reason_code": "build-provenance-not-provided",
            "binary_sha256": None,
            "git_commit": None,
            "git_dirty": None,
            "compiler": None,
            "compile_flags": None,
            "link_flags": None,
            "target_arch": None,
            "sdk": None,
            "min_os": None,
        }
        pre_init_verdict = verifier.verify(pre_init)
        self.assertTrue(pre_init_verdict["artifact_consistent"])
        self.assertFalse(pre_init_verdict["run_accepted"])

    def test_max_work_budget_and_sweep_rejection(self):
        doc = load_fixture()
        self.assert_reason(doc, "unsupported-work-limit", unsupported=True, max_work=1)

        with tempfile.TemporaryDirectory(prefix="gpu-bw-budget-", dir="/tmp") as tmpdir:
            p = Path(tmpdir) / "doc.json"
            p.write_text(json.dumps(doc), encoding="utf-8")

            proc_limit = subprocess.run(
                [sys.executable, str(VERIFIER_SCRIPT), str(p), "--max-work", "1"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_limit.returncode, 2)
            self.assertEqual(json.loads(proc_limit.stdout)["reason_code"], "unsupported-work-limit")

            proc_zero = subprocess.run(
                [sys.executable, str(VERIFIER_SCRIPT), str(p), "--max-work", "0"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_zero.returncode, 1)
            self.assertEqual(json.loads(proc_zero.stdout)["reason_code"], "invalid-input")

            sweep_doc = {
                "configuration": {"mode": "sweep", "base_mode": "gpu_bandwidth", "sweep_schema_version": 1},
                "status": "complete",
            }
            p.write_text(json.dumps(sweep_doc), encoding="utf-8")
            proc_sw = subprocess.run(
                [sys.executable, str(VERIFIER_SCRIPT), str(p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_sw.returncode, 2)
            self.assertEqual(json.loads(proc_sw.stdout)["reason_code"], "unsupported-sweep")

    def test_strict_json_and_binary_binding(self):
        with tempfile.TemporaryDirectory(prefix="gpu-bw-strict-", dir="/tmp") as tmpdir:
            d = Path(tmpdir)
            p = d / "in.json"

            p.write_text('{"schema_version":2,"schema_version":2}')
            with self.assertRaises(common.Rejected) as caught:
                common.load_strict_json(p)
            self.assertEqual(caught.exception.reason, "duplicate-json-key")

            p.write_text('{"schema_version":2,"x":NaN}')
            with self.assertRaises(common.Rejected) as caught:
                common.load_strict_json(p)
            self.assertEqual(caught.exception.reason, "nonfinite-json-number")

            p.write_text("[" * 66 + "0" + "]" * 66)
            with self.assertRaises(common.Rejected) as caught:
                common.load_strict_json(p)
            self.assertEqual(caught.exception.reason, "unsupported-structure-limit")
            self.assertTrue(caught.exception.unsupported)

            p.write_text(json.dumps(load_fixture()))
            with mock.patch.object(common, "MAX_INPUT", 100):
                with self.assertRaises(common.Rejected) as caught:
                    common.load_strict_json(p)
                self.assertEqual(caught.exception.reason, "unsupported-input-limit")
                self.assertTrue(caught.exception.unsupported)

            bin_path = d / "memory_benchmark"
            bin_path.write_bytes(b"known-gpu-binary")
            doc = load_fixture()
            doc["build_manifest"]["binary_sha256"] = hashlib.sha256(b"known-gpu-binary").hexdigest()
            self.assertEqual(verifier.verify(doc, binary=bin_path)["checks"]["build"], "binary-bound")
            doc["build_manifest"]["binary_sha256"] = "0" * 64
            self.assert_reason(doc, "binary-hash-mismatch", binary=bin_path)
            doc["build_manifest"]["binary_sha256"] = None
            doc["build_manifest"]["status"] = "partial"
            self.assert_reason(doc, "binary-hash-unavailable", binary=bin_path)

    def test_tamper_mutations(self):
        base = load_fixture()
        read_idx = next(i for i, m in enumerate(base["measurements"]) if m["operation"] == "read")
        write_idx = next(i for i, m in enumerate(base["measurements"]) if m["operation"] == "write")
        copy_idx = next(i for i, m in enumerate(base["measurements"]) if m["operation"] == "copy")

        def bad_prefix(d):
            trunc = make_truncated("interrupted")
            trunc["measurements"][4] = load_fixture()["measurements"][4]
            d.clear()
            d.update(trunc)

        def swap_latin_square(d):
            d["measurements"][0]["operation"] = "write"

        def desync_loop_slice(d):
            d["loop_records"][0]["measurements"][0]["value_gb_s"] = 1.0

        cases = [
            ("unsupported-schema", lambda d: d.update(schema_version=1), True),
            ("unsupported-schema", lambda d: d.update(schema_version=True), True),
            ("unsupported-mode", lambda d: d.update(mode="cpu_bandwidth"), True),
            ("unsupported-methodology", lambda d: d.update(methodology_version="bad"), True),
            ("top-level-keys-invalid", lambda d: d.update(extra_key=1), False),
            ("top-level-keys-invalid", lambda d: d.pop("quality_warnings"), False),
            ("component-mismatch", lambda d: d["component_identities"].update(version="bad"), False),
            ("software-invalid", lambda d: d["software"].update(version=""), False),
            ("metadata-invalid", lambda d: d.update(dram_residency="verified"), False),
            ("methodology-invalid", lambda d: d["methodology"].update(maximum_threadgroups_per_grid=1), False),
            ("configuration-invalid", lambda d: d["configuration"].update(buffer_size_bytes="1"), False),
            ("configuration-invalid", lambda d: d["configuration"].update(output_file=""), False),
            ("configuration-invalid", lambda d: d["configuration"]["argv"].append("-S"), False),
            ("environment-invalid", lambda d: d["environment"]["start"].update(low_power_mode_enabled=None), False),
            ("environment-thermal-state", lambda d: d["environment"]["end"].update(thermal_state="hot"), False),
            ("backend-invalid", lambda d: d["backend"]["compilation"].update(kernel_source_sha256="bad"), False),
            ("resource-evidence-invalid", lambda d: d["backend"]["allocation"]["buffer_a"].update(storage_mode="shared"), False),
            ("memory-budget-arithmetic", lambda d: d["memory_budget"].update(required_total_bytes="1"), False),
            ("seed-mismatch", lambda d: d["work_plans"][0].update(operation_seed_uint64_decimal="1"), False),
            ("work-plan-geometry-mismatch", lambda d: d["work_plans"][0].update(grid_threads=1), False),
            ("plan-bytes-mismatch", lambda d: d["work_plans"][0].update(exact_payload_bytes="1"), False),
            ("plan-identity-mismatch", lambda d: d["work_plans"][0].update(plan_identity="tampered"), False),
            ("calibration-invalid", lambda d: d["excluded_calibration_attempts"]["read"][0].update(purpose="wrong"), False),
            ("expected-timed-accumulator-mismatch", lambda d: d["measurements"][read_idx]["timed"]["expected_timed_accumulator"].update(first_uint32_decimal="0"), False),
            ("actual-timed-accumulator-mismatch", lambda d: d["measurements"][read_idx]["timed"]["actual_timed_accumulator"].update(first_uint32_decimal="0"), False),
            ("expected-final-checksum-mismatch", lambda d: d["measurements"][write_idx]["validation"]["expected_final_checksum"].update(first_uint32_decimal="0"), False),
            ("actual-final-checksum-mismatch", lambda d: d["measurements"][copy_idx]["validation"]["actual_final_checksum"].update(second_uint32_decimal="0"), False),
            ("gpu-timing-invalid", lambda d: d["measurements"][0]["timed"].update(gpu_elapsed_seconds=999.0), False),
            ("gpu-timing-invalid", lambda d: d["measurements"][0]["timed"].update(gpu_start_seconds=-1.0), False),
            ("rate-mismatch", lambda d: d["measurements"][0].update(value_gb_s=1.0), False),
            ("duration-quality-mismatch", lambda d: d["measurements"][0].update(duration_quality="above-target-window"), False),
            ("latin-square-order-mismatch", swap_latin_square, False),
            ("loop-measurements-mismatch", desync_loop_slice, False),
            ("realized-order-mismatch", lambda d: d["loop_records"][0]["realized_order"].pop(), False),
            ("invalid-execution-prefix", bad_prefix, False),
            ("counter-mismatch", lambda d: d["counters"].update(validated_measurements=0), False),
            ("aggregate-count-mismatch", lambda d: d["aggregates"]["read"].update(sample_count=0), False),
            ("aggregate-headline-mismatch", lambda d: d["aggregates"]["read"].update(headline_gb_s=1.0), False),
            ("aggregate-statistic-mismatch", lambda d: d["aggregates"]["read"]["statistics"].update(median=1.0), False),
            ("aggregate-quality-mismatch", lambda d: d["aggregates"]["copy"].update(stability_quality="noisy"), False),
            ("checkpoint-counts", lambda d: d["checkpoint_lifecycle"].update(prior_file_writer_attempts=99), False),
            ("checkpoint-current-persistence", lambda d: d["checkpoint_lifecycle"].update(current_persistence_success=True), False),
            ("run-acceptance-mismatch", lambda d: d.update(run_accepted=False), False),
            ("results-complete-mismatch", lambda d: d.update(results_complete=False), False),
            ("order-balance-mismatch", lambda d: d.update(operation_order_balance_complete=False), False),
            ("quality-warnings-invalid", lambda d: (d["environment"]["start"].update(thermal_state="serious"), d.update(quality_warnings=[])), False),
            ("quality-warnings-invalid", lambda d: d["quality_warnings"].append("fabricated-warning"), False),
            ("integer-encoding", lambda d: d["work_plans"][0].update(base_seed_uint64_decimal="01"), False),
        ]

        for reason, mutate, unsup in cases:
            with self.subTest(reason=reason):
                doc = load_fixture()
                mutate(doc)
                self.assert_reason(doc, reason, unsup)

    def test_valid_calibration_and_preflight_lifecycle_edge_cases(self):
        # 1b. Pre-budget max-buffer-length-exceeded failure (allocation-not-attempted)
        max_buf_fail = make_truncated("unsupported")
        base = load_fixture()
        max_buf_fail["status"] = "failed"
        max_buf_fail["reason_code"] = "max-buffer-length-exceeded"
        max_buf_fail["backend"]["initialization_status"] = "success"
        max_buf_fail["backend"]["reason_code"] = "success"
        max_buf_fail["backend"]["compilation"] = copy.deepcopy(base["backend"]["compilation"])
        max_buf_verdict = verifier.verify(max_buf_fail)
        self.assertTrue(max_buf_verdict["artifact_consistent"])
        self.assertFalse(max_buf_verdict["run_accepted"])

        # 1c. Memory budget rejected before allocation (allocation-not-attempted): two 64 MB buffers plus the
        # auxiliary buffer exceed the budget derived from 128 MB of available memory
        budget_fail = copy.deepcopy(max_buf_fail)
        budget_fail["reason_code"] = "memory-budget-exceeded"
        budget_fail["backend"]["device"]["available_memory_bytes"] = "134217728"
        budget_fail["memory_budget"] = copy.deepcopy(base["memory_budget"])
        budget_fail["memory_budget"].update(
            valid=False,
            reason_code="memory-budget-exceeded",
            available_memory_bytes="134217728",
            memory_budget_bytes="107374182",
        )
        budget_verdict = verifier.verify(budget_fail)
        self.assertTrue(budget_verdict["artifact_consistent"])
        self.assertFalse(budget_verdict["run_accepted"])

        # 1. Pre-calibration allocation failure
        alloc_fail = make_truncated("unsupported")
        alloc_fail["status"] = "failed"
        alloc_fail["reason_code"] = "metal-resource-allocation-failed"
        alloc_fail["backend"] = copy.deepcopy(base["backend"])
        alloc_fail["backend"]["allocation"]["status"] = "failed"
        alloc_fail["backend"]["allocation"]["reason_code"] = "metal-resource-allocation-failed"
        alloc_fail["backend"]["allocation"]["buffer_a"] = _make_empty_resource()
        alloc_fail["backend"]["allocation"]["buffer_b"] = _make_empty_resource()
        alloc_fail["backend"]["allocation"]["status_buffer"] = _make_empty_resource()
        alloc_fail["memory_budget"] = copy.deepcopy(base["memory_budget"])
        alloc_fail_verdict = verifier.verify(alloc_fail)
        self.assertTrue(alloc_fail_verdict["artifact_consistent"])
        self.assertFalse(alloc_fail_verdict["run_accepted"])

        # 2. Interrupted mid-calibration after read calibration finished
        cal_int = copy.deepcopy(alloc_fail)
        cal_int["status"] = "interrupted"
        cal_int["reason_code"] = "interruption-requested"
        cal_int["interruption_requested"] = True
        cal_int["backend"]["allocation"] = copy.deepcopy(base["backend"]["allocation"])
        cal_int["work_plans"][0] = copy.deepcopy(base["work_plans"][0])
        cal_int["excluded_calibration_attempts"]["read"] = copy.deepcopy(
            base["excluded_calibration_attempts"]["read"]
        )
        # The allocation succeeded, so this run carries its complete schedule.
        _attach_unstarted_schedule(cal_int)
        for m in cal_int["measurements"]:
            m["status"] = "interrupted"
            m["reason_code"] = "interruption-before-task"
        _rebuild_aggregates_counters_and_warnings(cal_int)
        self.assertFalse(verifier.verify(cal_int)["run_accepted"])

        # 3. Failed during write duration-trial calibration
        cal_fail = copy.deepcopy(cal_int)
        cal_fail["status"] = "failed"
        cal_fail["reason_code"] = "timed-accumulator-mismatch"
        cal_fail["interruption_requested"] = False
        cal_fail["excluded_calibration_attempts"]["write"] = copy.deepcopy(
            base["excluded_calibration_attempts"]["write"][:2]
        )
        w_fail = cal_fail["excluded_calibration_attempts"]["write"][1]
        w_fail["valid"] = False
        w_fail["reason_code"] = "timed-accumulator-mismatch"
        prev = int(w_fail["timed"]["actual_timed_accumulator"]["first_uint32_decimal"])
        w_fail["timed"]["actual_timed_accumulator"]["first_uint32_decimal"] = str((prev + 1) & common.U32)
        w_fail["validation"] = _make_unstarted_validation()
        w_fail["validation"]["status"] = "success"
        w_fail["validation"]["reason_code"] = "timed-accumulator-mismatch"
        w_fail["validation"]["validation_status"] = "mismatch"
        w_fail["validation"]["final_checksum_algorithm"] = "gpu-dual-mod32-v1"
        for m in cal_fail["measurements"]:
            m["status"] = "failed"
            m["reason_code"] = "not-run-after-runtime-failure"
        _rebuild_aggregates_counters_and_warnings(cal_fail)
        self.assertFalse(verifier.verify(cal_fail)["run_accepted"])

        # 3b. The schedule exists if and only if backend.allocation.status is success
        for label, src in (
            ("unsupported", make_truncated("unsupported")),
            ("max-buffer-length-exceeded", max_buf_fail),
            ("memory-budget-exceeded", budget_fail),
            ("allocation-failed", alloc_fail),
        ):
            with self.subTest(rows_without_allocation=label):
                forged = copy.deepcopy(src)
                _attach_unstarted_schedule(forged)
                self.assert_reason(forged, "measurement-count-mismatch")

        donor = make_truncated("unsupported")
        _attach_unstarted_schedule(donor)
        loops_only = make_truncated("unsupported")
        loops_only["loop_records"] = donor["loop_records"]
        self.assert_reason(loops_only, "loop-record-count-mismatch")

        stale_counter = make_truncated("unsupported")
        stale_counter["counters"]["planned_measurements"] = 9
        self.assert_reason(stale_counter, "counter-mismatch")

        # The requested count stays in planned_loops at the --count bound while no schedule is published
        capped = make_truncated("unsupported")
        capped["configuration"]["loop_count"] = 33333
        capped_argv = capped["configuration"]["argv"]
        capped_argv[capped_argv.index("-r") + 1] = "33333"
        capped["checkpoint_lifecycle"]["snapshot_interval_loops"] = 4167
        _rebuild_aggregates_counters_and_warnings(capped)
        self.assertEqual(capped["counters"]["planned_loops"], 33333)
        self.assertEqual(capped["counters"]["planned_measurements"], 0)
        capped_verdict = verifier.verify(capped)
        self.assertTrue(capped_verdict["artifact_consistent"])
        self.assertFalse(capped_verdict["run_accepted"])
        capped["counters"]["planned_loops"] = 0
        self.assert_reason(capped, "counter-mismatch")

        no_rows = copy.deepcopy(cal_fail)
        no_rows["measurements"] = []
        no_rows["loop_records"] = []
        _rebuild_aggregates_counters_and_warnings(no_rows)
        self.assert_reason(no_rows, "measurement-count-mismatch")

        no_loops = copy.deepcopy(cal_fail)
        no_loops["loop_records"] = []
        self.assert_reason(no_loops, "loop-record-count-mismatch")

        # 4. Valid auto-calibration with correction-trial-1 after below-target-window
        with_corr = copy.deepcopy(base)
        read_att = with_corr["excluded_calibration_attempts"]["read"]
        dt = copy.deepcopy(read_att[1])
        corr = copy.deepcopy(read_att[1])
        dt["passes"] = max(1, dt["passes"] // 2)
        dt["work_plan"]["passes"] = dt["passes"]
        dt["work_plan"]["dispatch_count"] = dt["passes"]
        dt["work_plan"]["exact_payload_bytes"] = str(int(dt["work_plan"]["bytes_per_pass"]) * dt["passes"])
        dt["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(dt["work_plan"])
        dt["exact_payload_bytes"] = dt["work_plan"]["exact_payload_bytes"]
        dt["timed"]["dispatch_count"] = dt["passes"]
        dt["timed"]["benchmark_operation_dispatch_count"] = dt["passes"]
        dt["timed"]["gpu_elapsed_seconds"] = 0.05
        dt["timed"]["gpu_end_seconds"] = dt["timed"]["gpu_start_seconds"] + 0.05
        dt["duration_quality"] = "below-target-window"
        dt_acc = verifier.expected_timed_accumulator(
            "read",
            int(dt["work_plan"]["effective_buffer_bytes"]),
            int(dt["work_plan"]["operation_seed_uint64_decimal"]),
            dt["passes"],
        )
        dt["timed"]["expected_timed_accumulator"] = {
            "first_uint32_decimal": str(dt_acc[0]),
            "second_uint32_decimal": str(dt_acc[1]),
        }
        dt["timed"]["actual_timed_accumulator"] = copy.deepcopy(dt["timed"]["expected_timed_accumulator"])
        corr["purpose"] = "correction-trial-1"
        with_corr["excluded_calibration_attempts"]["read"] = [read_att[0], dt, corr]
        self.assertTrue(verifier.verify(with_corr, require_gpu_timing=True)["run_accepted"])

    def test_semantic_trust_boundary_bypass_regressions(self):
        def _propagate_shared_storage(d):
            d["backend"]["allocation"]["buffer_a"]["storage_mode"] = "shared"
            for wp in d["work_plans"]:
                wp["resource_options"]["data_storage_mode"] = "shared"
                wp["plan_identity"] = verifier.reconstruct_plan_identity(wp)
            for op in verifier.OPERATIONS:
                for att in d["excluded_calibration_attempts"][op]:
                    att["work_plan"]["resource_options"]["data_storage_mode"] = "shared"
                    att["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(att["work_plan"])
            for m in d["measurements"]:
                m["work_plan"]["resource_options"]["data_storage_mode"] = "shared"
                m["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(m["work_plan"])
                m["resources"]["buffer_a"]["storage_mode"] = "shared"
            for rec in d["loop_records"]:
                for m in rec["measurements"]:
                    m["work_plan"]["resource_options"]["data_storage_mode"] = "shared"
                    m["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(m["work_plan"])
                    m["resources"]["buffer_a"]["storage_mode"] = "shared"

        # Hunt 8: Forged failed backend + failed allocation + shared buffer on complete run
        hunt8 = load_fixture()
        hunt8["backend"]["initialization_status"] = "failed"
        hunt8["backend"]["reason_code"] = "forged"
        hunt8["backend"]["device"]["device_name"] = ""
        hunt8["backend"]["compilation"]["kernel_source_sha256"] = ""
        hunt8["environment"]["macos_product_version"] = ""
        hunt8["environment"]["physical_memory_bytes"] = "0"
        hunt8["backend"]["allocation"]["status"] = "failed"
        hunt8["backend"]["allocation"]["reason_code"] = "forged"
        _propagate_shared_storage(hunt8)
        self.assert_reason(hunt8, "backend-invalid", require_gpu_timing=True)

        # Hunt 1: Init succeeded, but forged allocation.status="failed" + shared buffer on complete run
        hunt1 = load_fixture()
        hunt1["backend"]["allocation"]["status"] = "failed"
        hunt1["backend"]["allocation"]["reason_code"] = "forged"
        _propagate_shared_storage(hunt1)
        self.assert_reason(hunt1, "measurement-count-mismatch", require_gpu_timing=True)
        # The same forgery with its schedule removed still cannot carry calibration evidence
        hunt1_stripped = copy.deepcopy(hunt1)
        hunt1_stripped["measurements"] = []
        hunt1_stripped["loop_records"] = []
        _rebuild_aggregates_counters_and_warnings(hunt1_stripped)
        self.assert_reason(hunt1_stripped, "allocation-invalid", require_gpu_timing=True)

        # Allocation memory_budget_bytes desync from memory_budget
        alloc_desync = load_fixture()
        alloc_desync["backend"]["allocation"]["memory_budget_bytes"] = str(
            int(alloc_desync["memory_budget"]["memory_budget_bytes"]) + 1
        )
        self.assert_reason(alloc_desync, "allocation-invalid")

        # Complete explicit run with invalid work_plan[2]
        bad_wp_complete = make_explicit_fixed_work_doc(loop_count=3)
        bad_wp_complete["work_plans"][2]["valid"] = False
        bad_wp_complete["work_plans"][2]["plan_identity"] = ""
        for m in bad_wp_complete["measurements"]:
            if m["operation"] == "copy":
                m["work_plan"] = copy.deepcopy(bad_wp_complete["work_plans"][2])
                m["work_policy"] = "not-resolved"
        for rec in bad_wp_complete["loop_records"]:
            for m in rec["measurements"]:
                if m["operation"] == "copy":
                    m["work_plan"] = copy.deepcopy(bad_wp_complete["work_plans"][2])
                    m["work_policy"] = "not-resolved"
        self.assert_reason(bad_wp_complete, "work-plan-invalid")

        # Hunt 5: memory_budget.valid = False on complete run
        hunt5 = load_fixture()
        hunt5["memory_budget"]["valid"] = False
        hunt5["memory_budget"]["reason_code"] = "memory-budget-overflow"
        self.assert_reason(hunt5, "memory-budget-invalid", require_gpu_timing=True)

        hunt5_within = load_fixture()
        hunt5_within["memory_budget"]["valid"] = False
        self.assert_reason(hunt5_within, "memory-budget-arithmetic")

        hunt5_exceeded_lie = make_truncated("unsupported")
        hunt5_exceeded_lie["status"] = "failed"
        hunt5_exceeded_lie["reason_code"] = "memory-budget-exceeded"
        hunt5_exceeded_lie["backend"]["initialization_status"] = "success"
        hunt5_exceeded_lie["backend"]["reason_code"] = "success"
        hunt5_exceeded_lie["backend"]["compilation"] = copy.deepcopy(load_fixture()["backend"]["compilation"])
        hunt5_exceeded_lie["memory_budget"] = copy.deepcopy(load_fixture()["memory_budget"])
        hunt5_exceeded_lie["memory_budget"]["valid"] = False
        hunt5_exceeded_lie["memory_budget"]["reason_code"] = "memory-budget-exceeded"
        self.assert_reason(hunt5_exceeded_lie, "memory-budget-arithmetic")

        # Hunt 3: Calibration attempt valid=False + tampered accumulator on complete run
        hunt3_tamper = load_fixture()
        hunt3_tamper["excluded_calibration_attempts"]["read"][0]["valid"] = False
        hunt3_tamper["excluded_calibration_attempts"]["read"][0]["timed"]["actual_timed_accumulator"][
            "first_uint32_decimal"
        ] = "999"
        self.assert_reason(hunt3_tamper, "actual-timed-accumulator-mismatch", require_gpu_timing=True)

        hunt3_flag_only = load_fixture()
        hunt3_flag_only["excluded_calibration_attempts"]["read"][0]["valid"] = False
        self.assert_reason(hunt3_flag_only, "calibration-invalid", require_gpu_timing=True)

        # Validation status mismatch with matching accumulator/checksum must fail
        acc_mismatch_lying = make_truncated("failed-accumulator-mismatch")
        acc_mismatch_lying["measurements"][2]["timed"]["actual_timed_accumulator"] = copy.deepcopy(
            acc_mismatch_lying["measurements"][2]["timed"]["expected_timed_accumulator"]
        )
        acc_mismatch_lying["loop_records"][0]["measurements"] = copy.deepcopy(
            acc_mismatch_lying["measurements"][:3]
        )
        self.assert_reason(acc_mismatch_lying, "actual-timed-accumulator-mismatch")

        chk_mismatch_lying = make_truncated("failed-checksum-mismatch")
        chk_mismatch_lying["measurements"][1]["validation"]["actual_final_checksum"] = copy.deepcopy(
            chk_mismatch_lying["measurements"][1]["validation"]["expected_final_checksum"]
        )
        chk_mismatch_lying["loop_records"][0]["measurements"] = copy.deepcopy(
            chk_mismatch_lying["measurements"][:3]
        )
        self.assert_reason(chk_mismatch_lying, "actual-final-checksum-mismatch")

        # Hunt 9: Wiped excluded_calibration_attempts on automatic-calibration complete run
        hunt9 = load_fixture()
        hunt9["excluded_calibration_attempts"] = {"read": [], "write": [], "copy": []}
        self.assert_reason(hunt9, "calibration-invalid", require_gpu_timing=True)

        hunt9_pilot_only = load_fixture()
        hunt9_pilot_only["excluded_calibration_attempts"]["read"] = hunt9_pilot_only[
            "excluded_calibration_attempts"
        ]["read"][:1]
        self.assert_reason(hunt9_pilot_only, "calibration-invalid")

        # Hunt 4: Bogus correction-trial-1 after within-target-window duration-trial
        hunt4 = load_fixture()
        bogus_corr = copy.deepcopy(hunt4["excluded_calibration_attempts"]["read"][1])
        bogus_corr["purpose"] = "correction-trial-1"
        hunt4["excluded_calibration_attempts"]["read"].append(bogus_corr)
        self.assert_reason(hunt4, "calibration-invalid", require_gpu_timing=True)

        # Hunt 4b: Bogus correction-trial-1 after payload-cap-below-target
        hunt4_cap = load_fixture()
        dt_cap = copy.deepcopy(hunt4_cap["excluded_calibration_attempts"]["read"][1])
        max_disp = dt_cap["work_plan"]["effective_maximum_passes"]
        dt_cap["passes"] = max_disp
        dt_cap["work_plan"]["passes"] = max_disp
        dt_cap["work_plan"]["dispatch_count"] = max_disp
        dt_cap["work_plan"]["exact_payload_bytes"] = str(int(dt_cap["work_plan"]["bytes_per_pass"]) * max_disp)
        dt_cap["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(dt_cap["work_plan"])
        dt_cap["exact_payload_bytes"] = dt_cap["work_plan"]["exact_payload_bytes"]
        dt_cap["timed"]["dispatch_count"] = max_disp
        dt_cap["timed"]["benchmark_operation_dispatch_count"] = max_disp
        dt_cap["timed"]["gpu_elapsed_seconds"] = 0.05
        dt_cap["timed"]["gpu_end_seconds"] = dt_cap["timed"]["gpu_start_seconds"] + 0.05
        dt_cap["duration_quality"] = "payload-cap-below-target"
        cap_acc = verifier.expected_timed_accumulator(
            "read",
            int(dt_cap["work_plan"]["effective_buffer_bytes"]),
            int(dt_cap["work_plan"]["operation_seed_uint64_decimal"]),
            max_disp,
        )
        dt_cap["timed"]["expected_timed_accumulator"] = {
            "first_uint32_decimal": str(cap_acc[0]),
            "second_uint32_decimal": str(cap_acc[1]),
        }
        dt_cap["timed"]["actual_timed_accumulator"] = copy.deepcopy(dt_cap["timed"]["expected_timed_accumulator"])
        bogus_after_cap = copy.deepcopy(hunt4_cap["excluded_calibration_attempts"]["read"][1])
        bogus_after_cap["purpose"] = "correction-trial-1"
        hunt4_cap["excluded_calibration_attempts"]["read"] = [
            hunt4_cap["excluded_calibration_attempts"]["read"][0],
            dt_cap,
            bogus_after_cap,
        ]
        self.assert_reason(hunt4_cap, "calibration-invalid", require_gpu_timing=True)

        # Hunt 4c: correction-trial-1 after below-target-window with non-increasing passes
        hunt4_non_inc = load_fixture()
        dt_low = copy.deepcopy(hunt4_non_inc["excluded_calibration_attempts"]["read"][1])
        dt_low["timed"]["gpu_elapsed_seconds"] = 0.05
        dt_low["timed"]["gpu_end_seconds"] = dt_low["timed"]["gpu_start_seconds"] + 0.05
        dt_low["duration_quality"] = "below-target-window"
        bogus_same = copy.deepcopy(dt_low)
        bogus_same["purpose"] = "correction-trial-1"
        bogus_same["timed"]["gpu_elapsed_seconds"] = hunt4_non_inc["excluded_calibration_attempts"]["read"][1]["timed"]["gpu_elapsed_seconds"]
        bogus_same["timed"]["gpu_end_seconds"] = bogus_same["timed"]["gpu_start_seconds"] + bogus_same["timed"]["gpu_elapsed_seconds"]
        bogus_same["duration_quality"] = "within-target-window"
        hunt4_non_inc["excluded_calibration_attempts"]["read"] = [
            hunt4_non_inc["excluded_calibration_attempts"]["read"][0],
            dt_low,
            bogus_same,
        ]
        self.assert_reason(hunt4_non_inc, "calibration-invalid", require_gpu_timing=True)

        # Hunt 10: Frozen work_plans[0] desynced from final calibration attempt
        hunt10 = load_fixture()
        pilot = copy.deepcopy(hunt10["excluded_calibration_attempts"]["read"][0])
        pilot["purpose"] = "duration-trial"
        hunt10["excluded_calibration_attempts"]["read"] = [
            hunt10["excluded_calibration_attempts"]["read"][0],
            pilot,
        ]
        self.assert_reason(hunt10, "calibration-invalid", require_gpu_timing=True)

    def test_iteration3_semantic_and_lifecycle_bypass_regressions(self):
        # Hunt M: configuration.output_file vs configuration.argv consistency
        hunt_m = make_explicit_fixed_work_doc(loop_count=9, output_file="-")
        hunt_m["configuration"]["argv"] = _strip_cli_flag(
            hunt_m["configuration"]["argv"], {"-o", "--output"}
        ) + ["-o", "real.json"]
        self.assert_reason(hunt_m, "configuration-invalid", require_gpu_timing=True)

        hunt_m_omitted = make_explicit_fixed_work_doc(loop_count=3, output_file="out.json")
        hunt_m_omitted["configuration"]["argv"] = _strip_cli_flag(
            hunt_m_omitted["configuration"]["argv"], {"-o", "--output"}
        )
        self.assert_reason(hunt_m_omitted, "configuration-invalid")

        hunt_m_empty_mismatch = make_explicit_fixed_work_doc(loop_count=3, output_file=None)
        hunt_m_empty_mismatch["configuration"]["argv"].extend(["-o", ""])
        self.assertTrue(verifier.verify(hunt_m_empty_mismatch, require_gpu_timing=True)["run_accepted"])

        hunt_m_inline_empty = make_explicit_fixed_work_doc(loop_count=3, output_file=None)
        hunt_m_inline_empty["configuration"]["argv"].append("--output=")
        self.assertTrue(verifier.verify(hunt_m_inline_empty, require_gpu_timing=True)["run_accepted"])

        hunt_m_empty_spoof = make_explicit_fixed_work_doc(loop_count=3, output_file="real.json")
        hunt_m_empty_spoof["configuration"]["argv"] = _strip_cli_flag(
            hunt_m_empty_spoof["configuration"]["argv"], {"-o", "--output"}
        ) + ["-o", ""]
        self.assert_reason(hunt_m_empty_spoof, "configuration-invalid")

        for flag_target in ("-B", "./-"):
            with self.subTest(flag_target=flag_target):
                flag_doc = make_explicit_fixed_work_doc(loop_count=3, output_file=flag_target)
                self.assertTrue(verifier.verify(flag_doc, require_gpu_timing=True)["run_accepted"])

        # Hunt G: recommended working-set headroom & exceeds_recommended_working_set consistency
        hunt_g = load_fixture()
        hunt_g["backend"]["allocation"]["recommended_working_set_headroom_bytes"] = "-1048576"
        hunt_g["backend"]["allocation"]["recommended_working_set_headroom_fraction"] = -0.1
        hunt_g["backend"]["allocation"]["exceeds_recommended_working_set"] = False
        self.assert_reason(hunt_g, "allocation-invalid", require_gpu_timing=True)

        hunt_g_bool = load_fixture()
        alloc_g = hunt_g_bool["backend"]["allocation"]
        small_rec_ws = int(alloc_g["required_total_bytes"]) // 2
        before_g = int(alloc_g["current_allocated_size_before_bytes"])
        req_total_g = int(alloc_g["required_total_bytes"])
        neg_headroom = small_rec_ws - before_g - req_total_g
        hunt_g_bool["backend"]["device"]["recommended_max_working_set_size_bytes"] = str(small_rec_ws)
        alloc_g["recommended_working_set_headroom_bytes"] = str(neg_headroom)
        alloc_g["recommended_working_set_headroom_fraction"] = float(neg_headroom) / float(small_rec_ws)
        alloc_g["exceeds_recommended_working_set"] = False
        self.assert_reason(hunt_g_bool, "allocation-invalid", require_gpu_timing=True)

        hunt_g_bool["backend"]["allocation"]["exceeds_recommended_working_set"] = True
        hunt_g_bool["quality_warnings"].append("recommended-working-set-exceeded")
        self.assertTrue(verifier.verify(hunt_g_bool, require_gpu_timing=True)["run_accepted"])

        hunt_g_avail = load_fixture()
        hunt_g_avail["backend"]["allocation"]["recommended_working_set_available"] = False
        hunt_g_avail["backend"]["allocation"]["recommended_working_set_headroom_bytes"] = None
        hunt_g_avail["backend"]["allocation"]["recommended_working_set_headroom_fraction"] = None
        self.assert_reason(hunt_g_avail, "allocation-invalid", require_gpu_timing=True)

        # Hunt L: resource labels & non-zero private resource_options on successful allocation
        hunt_l_label = load_fixture()
        hunt_l_label["backend"]["allocation"]["buffer_a"]["label"] = ""
        for m in hunt_l_label["measurements"]:
            m["resources"]["buffer_a"]["label"] = ""
        for rec in hunt_l_label["loop_records"]:
            for m in rec["measurements"]:
                m["resources"]["buffer_a"]["label"] = ""
        self.assert_reason(hunt_l_label, "resource-evidence-invalid")

        hunt_l_opts = load_fixture()
        hunt_l_opts["backend"]["allocation"]["buffer_a"]["resource_options_uint64_decimal"] = "0"
        for wp in hunt_l_opts["work_plans"]:
            wp["resource_options"]["data_uint64_decimal"] = "0"
            wp["plan_identity"] = verifier.reconstruct_plan_identity(wp)
        for op in verifier.OPERATIONS:
            for att in hunt_l_opts["excluded_calibration_attempts"][op]:
                att["work_plan"]["resource_options"]["data_uint64_decimal"] = "0"
                att["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(att["work_plan"])
        for m in hunt_l_opts["measurements"]:
            m["work_plan"]["resource_options"]["data_uint64_decimal"] = "0"
            m["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(m["work_plan"])
            m["resources"]["buffer_a"]["resource_options_uint64_decimal"] = "0"
        for rec in hunt_l_opts["loop_records"]:
            for m in rec["measurements"]:
                m["work_plan"]["resource_options"]["data_uint64_decimal"] = "0"
                m["work_plan"]["plan_identity"] = verifier.reconstruct_plan_identity(m["work_plan"])
                m["resources"]["buffer_a"]["resource_options_uint64_decimal"] = "0"
        self.assert_reason(hunt_l_opts, "resource-evidence-invalid")

        # Hunt K: zeroed warmup/precondition/validation dispatches on completed phases
        hunt_k_warmup = load_fixture()
        hunt_k_warmup["measurements"][0]["warmup"]["dispatch_count"] = 0
        hunt_k_warmup["measurements"][0]["warmup"]["benchmark_operation_dispatch_count"] = 0
        hunt_k_warmup["measurements"][0]["warmup"]["data_initialization_dispatch_count"] = 0
        hunt_k_warmup["loop_records"][0]["measurements"][0] = copy.deepcopy(hunt_k_warmup["measurements"][0])
        self.assert_reason(hunt_k_warmup, "warmup-invalid", require_gpu_timing=True)

        hunt_k_precond = load_fixture()
        hunt_k_precond["measurements"][0]["precondition"]["dispatch_count"] = 0
        hunt_k_precond["measurements"][0]["precondition"]["data_initialization_dispatch_count"] = 0
        hunt_k_precond["loop_records"][0]["measurements"][0] = copy.deepcopy(hunt_k_precond["measurements"][0])
        self.assert_reason(hunt_k_precond, "precondition-invalid", require_gpu_timing=True)

        hunt_k_val = load_fixture()
        write_idx = next(i for i, m in enumerate(hunt_k_val["measurements"]) if m["operation"] == "write")
        hunt_k_val["measurements"][write_idx]["validation"]["validation_dispatch_count"] = 0
        l_idx, pos = divmod(write_idx, 3)
        hunt_k_val["loop_records"][l_idx]["measurements"][pos] = copy.deepcopy(hunt_k_val["measurements"][write_idx])
        self.assert_reason(hunt_k_val, "validation-invalid", require_gpu_timing=True)

        # Hunt F: forged timed ancillary dispatch counts & host clock invariants
        hunt_f_init = load_fixture()
        hunt_f_init["measurements"][0]["timed"]["data_initialization_dispatch_count"] = 99
        hunt_f_init["loop_records"][0]["measurements"][0] = copy.deepcopy(hunt_f_init["measurements"][0])
        self.assert_reason(hunt_f_init, "timed-invalid", require_gpu_timing=True)

        hunt_f_reset = load_fixture()
        hunt_f_reset["measurements"][0]["timed"]["status_reset_count"] = 1
        hunt_f_reset["loop_records"][0]["measurements"][0] = copy.deepcopy(hunt_f_reset["measurements"][0])
        self.assert_reason(hunt_f_reset, "timed-invalid", require_gpu_timing=True)

        hunt_f_clock = load_fixture()
        hunt_f_clock["measurements"][0]["timed"]["host_wait_end_seconds"] = (
            hunt_f_clock["measurements"][0]["timed"]["host_submit_seconds"] - 10.0
        )
        hunt_f_clock["loop_records"][0]["measurements"][0] = copy.deepcopy(hunt_f_clock["measurements"][0])
        self.assert_reason(hunt_f_clock, "gpu-timing-invalid", require_gpu_timing=True)

        hunt_f_wall = load_fixture()
        hunt_f_wall["measurements"][0]["timed"]["host_wall_seconds"] += 5.0
        hunt_f_wall["loop_records"][0]["measurements"][0] = copy.deepcopy(hunt_f_wall["measurements"][0])
        self.assert_reason(hunt_f_wall, "gpu-timing-invalid", require_gpu_timing=True)

        # Hunt E: complete run requires reason_code == "complete"
        hunt_e = load_fixture()
        hunt_e["reason_code"] = "checkpoint-write-failed"
        self.assert_reason(hunt_e, "run-status-mismatch", require_gpu_timing=True)

        # Hunt A: any failed or invalid measurement requires run_status == "failed"
        hunt_a = make_truncated("partial")
        hunt_a["measurements"][3]["status"] = "failed"
        hunt_a["measurements"][3]["reason_code"] = "not-run-after-runtime-failure"
        _rebuild_aggregates_counters_and_warnings(hunt_a)
        self.assert_reason(hunt_a, "run-status-mismatch")

        # Hunt B: interrupted run must not leave unexecuted slots as "not-run"
        hunt_b = make_truncated("interrupted")
        hunt_b["measurements"][3]["status"] = "not-run"
        hunt_b["measurements"][3]["reason_code"] = "not-run"
        _rebuild_aggregates_counters_and_warnings(hunt_b)
        self.assert_reason(hunt_b, "run-status-mismatch")

        # Hunt C: not-run measurement cannot carry completed timed / passed validation
        hunt_c = make_truncated("partial")
        completed_src = load_fixture()["measurements"][3]
        hunt_c["measurements"][3]["timed"] = copy.deepcopy(completed_src["timed"])
        hunt_c["measurements"][3]["validation"] = copy.deepcopy(completed_src["validation"])
        hunt_c["loop_records"][1]["measurements"][0] = copy.deepcopy(hunt_c["measurements"][3])
        self.assert_reason(hunt_c, "measurement-status-mismatch")

        # Hunt D: failed checkpoint attempt counted in attempts cannot also count in successes
        hunt_d_term = make_truncated("terminal-checkpoint-failed")
        hunt_d_term["checkpoint_lifecycle"]["prior_file_writer_attempts"] += 1
        hunt_d_term["checkpoint_lifecycle"]["prior_successful_file_writes"] += 1
        self.assert_reason(hunt_d_term, "checkpoint-counts")

        hunt_d_prog = make_truncated("progress-checkpoint-failed")
        hunt_d_prog["checkpoint_lifecycle"]["prior_file_writer_attempts"] = 1
        hunt_d_prog["checkpoint_lifecycle"]["prior_successful_file_writes"] = 1
        self.assert_reason(hunt_d_prog, "checkpoint-counts")


if __name__ == "__main__":
    unittest.main()
