#!/usr/bin/env python3
"""Verify one standalone GPU memory bandwidth schema-2 artifact independently
of the C++/Objective-C++ producer.

Usage:
  python3 script-examples/verify_gpu_bandwidth_result.py result.json [--binary memory_benchmark] [--require-gpu-timing] [--max-work N]
Exit 0: consistent accepted artifact; 1: inconsistent or unaccepted; 2: unsupported.
"""

import hashlib
import math
import re

from cpu_verify_common import (
    DEFAULT_MAX_WORK,
    MAX_SAFE_INT,
    U32,
    U64,
    VALID_THERMAL_STATES,
    Budget,
    Rejected,
    argv_present_flags,
    check_checkpoint_lifecycle,
    check_manifest,
    close,
    compute_statistics,
    equal,
    hash_binary,
    integer,
    require,
    run_verifier_cli,
    splitmix64_mix,
)

SCHEMA_VERSION = 2
MODE_NAME = "gpu_bandwidth"
METHODOLOGY_VERSION = (
    "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"
)
INT32_MAX = 2_147_483_647
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
MIB = 1024 * 1024
FALLBACK_MEMORY_MB = 2048
MEMORY_LIMIT_FACTOR = 0.80
GPU_CALIBRATION_TARGET_SECONDS = 0.150
GPU_CALIBRATION_MIN_SECONDS = 0.100
GPU_CALIBRATION_MAX_SECONDS = 0.250
GPU_CALIBRATION_MAX_CORRECTIONS = 2
GPU_CALIBRATION_MIN_PILOT_BYTES = 8 * MIB
GPU_MAX_DISPATCHES_PER_MEASUREMENT = 16384
GPU_MAX_EXACT_PAYLOAD_BYTES = 64 * 1024 * MIB
GPU_VECTOR_WIDTH_BYTES = 16
GPU_THREADS_PER_THREADGROUP_CAP = 256
GPU_MAX_THREADGROUPS_PER_GRID = 8192
GPU_AUXILIARY_BUFFER_BYTES = 4096
GPU_CV_WARNING_THRESHOLD_PCT = 5.0

OPERATIONS = ("read", "write", "copy")
OPERATION_INDEX = {op: idx for idx, op in enumerate(OPERATIONS)}
GPU_SEED_DOMAINS = {
    "read": 0x4750555F52454144,
    "write": 0x4750555752495445,
    "copy": 0x4750555F434F5059,
}

# Modulo-2^32 constants matching src/gpu_bandwidth/gpu_kernels_source.h
PATTERN_SEED_HIGH_MUL = 0x9E3779B9
PATTERN_INDEX_MUL = 0x85EBCA6B
PATTERN_TAG_MUL = 0xC2B2AE35
PATTERN_PASS_MUL = 0x27D4EB2F

TIMED_INDEX_FIRST = 0x165667B1
TIMED_VALUE_SECOND = 0x9E3779B1
TIMED_INDEX_SECOND = 0x7F4A7C15

TIMED_KEY_SEED_HIGH_FIRST = 0x9E3779B9
TIMED_KEY_BUF_LOW_FIRST = 0x85EBCA6B
TIMED_KEY_BUF_HIGH_FIRST = 0xC2B2AE35
TIMED_KEY_PASS_FIRST = 0xD3A2646C
TIMED_KEY_OP_FIRST = 0xFD7046C5
TIMED_KEY_DIR_FIRST = 0xB55A4F09

TIMED_KEY_SEED_LOW_SECOND = 0x9E3779B1
TIMED_KEY_BUF_LOW_SECOND = 0x7F4A7C15
TIMED_KEY_BUF_HIGH_SECOND = 0x94D049BB
TIMED_KEY_PASS_SECOND = 0xBF58476D
TIMED_KEY_OP_SECOND = 0x632BE59B
TIMED_KEY_DIR_SECOND = 0x27D4EB2F

TIMED_ELEMENT_DOMAIN_FIRST = 0xA511E9B3
TIMED_ELEMENT_DOMAIN_SECOND = 0x63D83595
TIMED_DISPATCH_DOMAIN_FIRST = 0x243F6A89
TIMED_DISPATCH_DOMAIN_SECOND = 0xB7E15163

CHECKSUM_INDEX_FIRST = 0x6D2B79F5
CHECKSUM_VALUE_SECOND = 0x1B873593
CHECKSUM_INDEX_SECOND = 0x85EBCA77

READ_SOURCE_PATTERN_TAG = 0x11
COPY_SOURCE_PATTERN_TAG = 0x22
WRITE_PATTERN_TAG = 0x44

OPERATION_TAGS = {"read": 1, "write": 2, "copy": 3}

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_SIGNED_DECIMAL_RE = re.compile(r"0|-?[1-9][0-9]*")

_GPU_VALUE_OPTIONS = frozenset({
    "-b",
    "--buffer-size",
    "-i",
    "--iterations",
    "-r",
    "--count",
    "-o",
    "--output",
    "--seed",
})

VALID_GPU_RUN_STATUSES = (
    "not-started",
    "complete",
    "partial",
    "interrupted",
    "failed",
    "unsupported",
)
VALID_GPU_MEASUREMENT_STATUSES = (
    "not-run",
    "measured",
    "interrupted",
    "invalid",
    "failed",
)
VALID_BACKEND_STATUSES = ("not-run", "success", "failed", "unsupported")
VALID_COMMAND_STATUSES = ("not-run", "completed", "error")
VALID_VALIDATION_STATUSES = (
    "not-run",
    "passed",
    "mismatch",
    "error",
    "not-run-timer-invalid",
)
VALID_DURATION_QUALITIES = (
    "not-run",
    "within-target-window",
    "below-target-window",
    "above-target-window",
    "dispatch-cap-below-target",
    "payload-cap-below-target",
    "single-pass-exceeds-window",
    "invalid-duration",
    "invalid-work-plan",
)
VALID_CALIBRATION_PURPOSES = (
    "pilot",
    "duration-trial",
    "correction-trial-1",
    "correction-trial-2",
)
VALID_MEMORY_BUDGET_REASONS = (
    "memory-budget-not-calculated",
    "within-memory-budget",
    "memory-budget-exceeded",
    "memory-requirement-overflow",
    "memory-budget-overflow",
)

EXPECTED_TOP_LEVEL_KEYS = frozenset({
    "schema_version",
    "mode",
    "methodology_version",
    "component_identities",
    "software",
    "build_manifest",
    "status",
    "reason_code",
    "interruption_requested",
    "results_complete",
    "run_accepted",
    "operation_order_balance_complete",
    "execution_time_sec",
    "dram_residency",
    "payload_semantics",
    "copy_payload_semantics",
    "methodology",
    "configuration",
    "counters",
    "checkpoint_lifecycle",
    "environment",
    "backend",
    "memory_budget",
    "work_plans",
    "excluded_calibration_attempts",
    "measurements",
    "loop_records",
    "aggregates",
    "quality_warnings",
})

EXPECTED_COMPONENTS = {
    "version": "gpu-bandwidth-components-v1",
    "kernel_revision": "gpu-linear-word-mod32-tg-reduce-v2",
    "msl_language_version": "2.3",
    "timed_accumulator_algorithm": "gpu-dual-mod32-v2",
    "final_checksum_algorithm": "gpu-dual-mod32-v1",
    "run_policy_version": "bounded-loop-snapshots-v1",
}

EXPECTED_METHODOLOGY_KEYS = frozenset({
    "primary_timing",
    "measured_command_buffers_per_attempt",
    "measured_compute_encoders_per_attempt",
    "compute_encoder_dispatch_type",
    "pass_mapping",
    "grid_stride_mapping_version",
    "warmup_policy",
    "data_resource_policy",
    "calibration_target_seconds",
    "calibration_min_seconds",
    "calibration_max_seconds",
    "calibration_max_corrections",
    "calibration_min_pilot_payload_bytes",
    "maximum_dispatches_per_measurement",
    "maximum_exact_payload_bytes",
    "maximum_threadgroups_per_grid",
    "timed_observable_reduction",
    "reduction_traffic_in_payload",
    "reduction_traffic_in_gpu_time",
    "final_validation",
})

EXPECTED_CONFIG_KEYS = frozenset({
    "buffer_size_mb",
    "buffer_size_bytes",
    "iterations",
    "work_policy",
    "loop_count",
    "base_seed_uint64_decimal",
    "seed_source",
    "output_file",
    "argv",
})

EXPECTED_COUNTER_KEYS = frozenset({
    "planned_loops",
    "attempted_loops",
    "completed_loops",
    "planned_measurements",
    "attempted_measurements",
    "terminal_measurements",
    "completed_measurements",
    "validated_measurements",
})

EXPECTED_ENV_KEYS = frozenset({
    "macos_product_version",
    "macos_build",
    "hardware_model",
    "physical_memory_bytes",
    "main_thread_qos",
    "start",
    "end",
})

EXPECTED_ENV_SNAPSHOT_KEYS = frozenset({
    "thermal_state",
    "low_power_mode_available",
    "low_power_mode_enabled",
    "current_allocated_size_bytes",
})

EXPECTED_BACKEND_KEYS = frozenset({
    "initialization_status",
    "reason_code",
    "error",
    "device",
    "compilation",
    "allocation",
})

EXPECTED_DEVICE_KEYS = frozenset({
    "device_name",
    "registry_id_uint64_decimal",
    "has_unified_memory",
    "required_apple7_family_supported",
    "supported_families",
    "max_buffer_length_bytes",
    "recommended_max_working_set_size_bytes",
    "current_allocated_size_at_initialization_bytes",
    "available_memory_bytes",
    "available_memory_source",
    "pipelines",
})

EXPECTED_PIPELINE_KEYS = ("read", "write", "copy", "initialization", "validation")

EXPECTED_COMPILATION_KEYS = frozenset({
    "compilation_mode",
    "msl_language_version",
    "floating_point_math",
    "preprocessor_macros",
    "kernel_revision",
    "kernel_source_sha256",
    "compiler_diagnostics",
    "compiler_identifier",
    "build_sdk",
    "deployment_target",
})

EXPECTED_ALLOCATION_KEYS = frozenset({
    "status",
    "reason_code",
    "error",
    "requested_buffer_size_bytes",
    "auxiliary_bytes",
    "required_total_bytes",
    "memory_budget_bytes",
    "current_allocated_size_before_bytes",
    "current_allocated_size_peak_bytes",
    "current_allocated_size_after_release_bytes",
    "recommended_working_set_available",
    "recommended_working_set_headroom_bytes",
    "recommended_working_set_headroom_fraction",
    "exceeds_recommended_working_set",
    "buffer_a",
    "buffer_b",
    "status_buffer",
})

EXPECTED_RESOURCE_KEYS = frozenset({
    "label",
    "storage_mode",
    "cpu_cache_mode",
    "hazard_tracking_mode",
    "resource_options_uint64_decimal",
    "length_bytes",
})

EXPECTED_MEMORY_BUDGET_KEYS = frozenset({
    "valid",
    "reason_code",
    "requested_buffer_bytes",
    "auxiliary_bytes",
    "required_total_bytes",
    "available_memory_bytes",
    "memory_budget_bytes",
    "used_fallback",
})

EXPECTED_WORK_PLAN_KEYS = frozenset({
    "valid",
    "reason_code",
    "operation",
    "requested_buffer_bytes",
    "effective_buffer_bytes",
    "base_seed_uint64_decimal",
    "operation_seed_uint64_decimal",
    "passes",
    "payload_multiplier",
    "bytes_per_pass",
    "exact_payload_bytes",
    "maximum_passes_by_dispatch",
    "maximum_passes_by_payload",
    "effective_maximum_passes",
    "dispatch_cap_is_limiting",
    "payload_cap_is_limiting",
    "vector_width_bytes",
    "vector_count",
    "tail_bytes",
    "thread_execution_width",
    "max_total_threads_per_threadgroup",
    "threads_per_threadgroup",
    "required_threadgroups_per_grid",
    "maximum_threadgroups_per_grid",
    "threadgroups_per_grid",
    "grid_threads",
    "dispatch_count",
    "measured_command_buffer_count",
    "measured_compute_encoder_count",
    "resource_options",
    "kernel_revision",
    "kernel_source_sha256",
    "msl_language_version",
    "methodology_version",
    "timing_policy",
    "pass_mapping",
    "warmup_policy",
    "calibration_policy",
    "duration_quality_policy",
    "timed_accumulator_algorithm",
    "final_checksum_algorithm",
    "plan_identity",
})

EXPECTED_WORK_PLAN_RESOURCE_OPTIONS_KEYS = frozenset({
    "data_uint64_decimal",
    "status_uint64_decimal",
    "data_storage_mode",
    "data_hazard_tracking_mode",
    "status_storage_mode",
    "status_hazard_tracking_mode",
})

EXPECTED_PHASE_KEYS = frozenset({
    "status",
    "reason_code",
    "command_buffer_status",
    "command_buffer_count",
    "compute_encoder_count",
    "dispatch_count",
    "data_initialization_dispatch_count",
    "benchmark_operation_dispatch_count",
    "validation_dispatch_count",
    "status_reset_count",
    "error",
})

EXPECTED_TIMED_KEYS = EXPECTED_PHASE_KEYS | frozenset({
    "gpu_start_seconds",
    "gpu_end_seconds",
    "gpu_elapsed_seconds",
    "host_wall_seconds",
    "host_submit_seconds",
    "host_wait_end_seconds",
    "queue_delay_seconds",
    "expected_timed_accumulator",
    "actual_timed_accumulator",
})

EXPECTED_VALIDATION_KEYS = EXPECTED_PHASE_KEYS | frozenset({
    "validation_status",
    "timed_accumulator_algorithm",
    "final_checksum_algorithm",
    "expected_final_checksum",
    "actual_final_checksum",
})

EXPECTED_MEASUREMENT_KEYS = frozenset({
    "status",
    "reason_code",
    "value_gb_s",
    "units",
    "operation",
    "loop_index",
    "operation_order_position",
    "work_policy",
    "duration_quality",
    "work_plan",
    "warmup",
    "precondition",
    "timed",
    "validation",
    "environment_before",
    "environment_after",
    "resources",
    "kernel_revision",
    "kernel_source_sha256",
    "msl_language_version",
})

EXPECTED_CALIBRATION_ATTEMPT_KEYS = frozenset({
    "operation",
    "purpose",
    "passes",
    "exact_payload_bytes",
    "work_plan",
    "terminal",
    "valid",
    "reason_code",
    "duration_quality",
    "warmup",
    "precondition",
    "timed",
    "validation",
})

EXPECTED_LOOP_RECORD_KEYS = frozenset({
    "loop_index",
    "planned_order",
    "realized_order",
    "measurements",
})

EXPECTED_AGGREGATE_KEYS = frozenset({
    "operation",
    "status",
    "sample_count",
    "headline_semantics",
    "headline_gb_s",
    "values_gb_s",
    "statistics",
    "stability_quality",
    "cv_warning_threshold_pct",
})

EXPECTED_STATISTICS_KEYS = frozenset({
    "average",
    "min",
    "max",
    "median",
    "p90",
    "p95",
    "p99",
    "stddev",
    "coefficient_of_variation_pct",
    "median_absolute_deviation",
})


def _signed_int64_decimal(value):
    require(
        isinstance(value, str)
        and len(value) <= 21
        and _SIGNED_DECIMAL_RE.fullmatch(value) is not None,
        "integer-encoding",
    )
    number = int(value)
    require(INT64_MIN <= number <= INT64_MAX, "integer-range")
    return number


def _finite_number(value, reason):
    require(type(value) in (int, float) and math.isfinite(value), reason)
    return float(value)


def derive_operation_seed(base_seed, operation):
    """Derive deterministic per-operation seed matching gpu_work_plan.cpp."""
    domain = GPU_SEED_DOMAINS[operation]
    return splitmix64_mix((base_seed & U64) ^ domain)


def avalanche_mod32(value):
    """32-bit finalizer matching metal_gpu_backend.mm::avalanche_mod32."""
    v = value & U32
    v = ((v ^ (v >> 16)) * 0x7FEB352D) & U32
    v = ((v ^ (v >> 15)) * 0x846CA68B) & U32
    return (v ^ (v >> 16)) & U32


def triangular_mod32(count):
    """Modulo-2^32 sum of 0 .. count - 1."""
    if count <= 1:
        return 0
    return ((count * (count - 1)) // 2) & U32


def pattern_word(word_index, seed, pattern_tag, pattern_pass):
    """Compute affine 32-bit pattern word matching Metal pattern_word()."""
    seed_low = seed & U32
    seed_high = (seed >> 32) & U32
    return (
        seed_low
        + seed_high * PATTERN_SEED_HIGH_MUL
        + (word_index & U32) * PATTERN_INDEX_MUL
        + (pattern_tag & U32) * PATTERN_TAG_MUL
        + (pattern_pass & U32) * PATTERN_PASS_MUL
    ) & U32


def summarize_pattern(byte_count, seed, pattern_tag, pattern_pass):
    """O(1) affine pattern value_sum and index_sum matching summarize_pattern()."""
    full_words = byte_count // 4
    partial_bytes = byte_count % 4
    base = pattern_word(0, seed, pattern_tag, pattern_pass)
    index_sum = triangular_mod32(full_words)
    value_sum = ((full_words & U32) * base + PATTERN_INDEX_MUL * index_sum) & U32
    if partial_bytes != 0:
        mask = (1 << (partial_bytes * 8)) - 1
        tail_val = pattern_word(full_words, seed, pattern_tag, pattern_pass) & mask
        value_sum = (value_sum + tail_val) & U32
        index_sum = (index_sum + (full_words & U32)) & U32
    return value_sum, index_sum


def derive_timed_accumulator_domains(operation, byte_count, op_seed, pass_index, direction):
    """Derive pass-specific odd weights and nonzero dispatch tokens."""
    seed_low = op_seed & U32
    seed_high = (op_seed >> 32) & U32
    bc_low = byte_count & U32
    bc_high = (byte_count >> 32) & U32
    op_tag = OPERATION_TAGS[operation]
    p_idx = pass_index & U32
    d_val = direction & U32

    first_key = (
        seed_low
        + seed_high * TIMED_KEY_SEED_HIGH_FIRST
        + bc_low * TIMED_KEY_BUF_LOW_FIRST
        + bc_high * TIMED_KEY_BUF_HIGH_FIRST
        + p_idx * TIMED_KEY_PASS_FIRST
        + op_tag * TIMED_KEY_OP_FIRST
        + d_val * TIMED_KEY_DIR_FIRST
    ) & U32
    second_key = (
        seed_high
        + seed_low * TIMED_KEY_SEED_LOW_SECOND
        + bc_low * TIMED_KEY_BUF_LOW_SECOND
        + bc_high * TIMED_KEY_BUF_HIGH_SECOND
        + p_idx * TIMED_KEY_PASS_SECOND
        + op_tag * TIMED_KEY_OP_SECOND
        + d_val * TIMED_KEY_DIR_SECOND
    ) & U32

    return (
        avalanche_mod32(first_key ^ TIMED_ELEMENT_DOMAIN_FIRST) | 1,
        avalanche_mod32(second_key ^ TIMED_ELEMENT_DOMAIN_SECOND) | 1,
        avalanche_mod32(first_key ^ TIMED_DISPATCH_DOMAIN_FIRST) | 1,
        avalanche_mod32(second_key ^ TIMED_DISPATCH_DOMAIN_SECOND) | 1,
    )


def expected_timed_accumulator(operation, byte_count, op_seed, passes, budget=None):
    """Compute independent O(1)-per-pass dual-mod32 timed accumulator."""
    if budget is not None:
        budget(passes)
    if operation == "write":
        pattern_tag = WRITE_PATTERN_TAG
    elif operation == "copy":
        pattern_tag = COPY_SOURCE_PATTERN_TAG
    else:
        pattern_tag = READ_SOURCE_PATTERN_TAG

    static_summary = None
    if operation != "write":
        static_summary = summarize_pattern(byte_count, op_seed, pattern_tag, 0)

    acc1 = 0
    acc2 = 0
    for p in range(passes):
        if static_summary is not None:
            value_sum, index_sum = static_summary
        else:
            value_sum, index_sum = summarize_pattern(byte_count, op_seed, pattern_tag, p & U32)
        direction = (p & 1) if operation == "copy" else 0
        ew1, ew2, tok1, tok2 = derive_timed_accumulator_domains(
            operation, byte_count, op_seed, p & U32, direction
        )
        acc1 = (acc1 + ((value_sum + TIMED_INDEX_FIRST * index_sum) * ew1) + tok1) & U32
        acc2 = (
            acc2 + ((value_sum * TIMED_VALUE_SECOND + index_sum * TIMED_INDEX_SECOND) * ew2) + tok2
        ) & U32
    return acc1, acc2


def expected_final_checksum(operation, byte_count, op_seed, passes):
    """Compute O(1) final validation checksum for write/copy operations."""
    if operation == "read":
        return None
    if operation == "write":
        pattern_tag = WRITE_PATTERN_TAG
        pattern_pass = (passes - 1) & U32
    else:
        pattern_tag = COPY_SOURCE_PATTERN_TAG
        pattern_pass = 0
    value_sum, index_sum = summarize_pattern(byte_count, op_seed, pattern_tag, pattern_pass)
    chk1 = (value_sum + index_sum * CHECKSUM_INDEX_FIRST) & U32
    chk2 = (value_sum * CHECKSUM_VALUE_SECOND + index_sum * CHECKSUM_INDEX_SECOND) & U32
    return chk1, chk2


def calculate_gpu_pass_limits(buffer_size_bytes, operation):
    """Mirror calculate_gpu_pass_limits() from src/gpu_bandwidth/gpu_work_plan.cpp."""
    multiplier = 2 if operation == "copy" else 1
    bytes_per_pass = buffer_size_bytes * multiplier
    max_by_payload = GPU_MAX_EXACT_PAYLOAD_BYTES // bytes_per_pass
    max_by_dispatch = GPU_MAX_DISPATCHES_PER_MEASUREMENT
    effective_max = min(max_by_dispatch, max_by_payload)
    return dict(
        payload_multiplier=multiplier,
        bytes_per_pass=bytes_per_pass,
        maximum_passes_by_dispatch=max_by_dispatch,
        maximum_passes_by_payload=max_by_payload,
        effective_maximum_passes=effective_max,
        dispatch_cap_is_limiting=max_by_dispatch <= max_by_payload,
        payload_cap_is_limiting=max_by_payload <= max_by_dispatch,
    )


def calculate_gpu_pilot_passes(limits):
    """Mirror calculate_gpu_pilot_passes()."""
    bpp = limits["bytes_per_pass"]
    raw = (GPU_CALIBRATION_MIN_PILOT_BYTES + bpp - 1) // bpp
    return min(limits["effective_maximum_passes"], max(1, raw))


def classify_gpu_duration_quality(elapsed_seconds, passes, limits):
    """Mirror classify_gpu_duration_quality()."""
    if passes <= 0 or passes > limits["effective_maximum_passes"]:
        return "invalid-work-plan"
    if (
        type(elapsed_seconds) not in (int, float)
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds <= 0.0
    ):
        return "invalid-duration"
    if GPU_CALIBRATION_MIN_SECONDS <= elapsed_seconds <= GPU_CALIBRATION_MAX_SECONDS:
        return "within-target-window"
    if elapsed_seconds < GPU_CALIBRATION_MIN_SECONDS:
        if passes == limits["effective_maximum_passes"]:
            return (
                "dispatch-cap-below-target"
                if limits["dispatch_cap_is_limiting"]
                else "payload-cap-below-target"
            )
        return "below-target-window"
    if passes == 1:
        return "single-pass-exceeds-window"
    return "above-target-window"


def reconstruct_plan_identity(plan):
    """Reconstruct exact 35-field gpu-work-plan-v1 identity string."""
    res_opts = plan["resource_options"]
    fields = (
        ("operation", plan["operation"]),
        ("requested_buffer_bytes", plan["requested_buffer_bytes"]),
        ("effective_buffer_bytes", plan["effective_buffer_bytes"]),
        ("passes", str(plan["passes"])),
        ("bytes_per_pass", plan["bytes_per_pass"]),
        ("exact_payload_bytes", plan["exact_payload_bytes"]),
        ("base_seed", plan["base_seed_uint64_decimal"]),
        ("operation_seed", plan["operation_seed_uint64_decimal"]),
        ("vector_width_bytes", str(plan["vector_width_bytes"])),
        ("vector_count", plan["vector_count"]),
        ("tail_bytes", str(plan["tail_bytes"])),
        ("thread_execution_width", str(plan["thread_execution_width"])),
        ("max_total_threads_per_threadgroup", str(plan["max_total_threads_per_threadgroup"])),
        ("threads_per_threadgroup", str(plan["threads_per_threadgroup"])),
        ("maximum_threadgroups_per_grid", str(plan["maximum_threadgroups_per_grid"])),
        ("threadgroups_per_grid", str(plan["threadgroups_per_grid"])),
        ("grid_threads", str(plan["grid_threads"])),
        ("dispatch_count", str(plan["dispatch_count"])),
        ("data_resource_options", res_opts["data_uint64_decimal"]),
        ("status_resource_options", res_opts["status_uint64_decimal"]),
        ("data_storage_mode", res_opts["data_storage_mode"]),
        ("data_hazard_tracking_mode", res_opts["data_hazard_tracking_mode"]),
        ("status_storage_mode", res_opts["status_storage_mode"]),
        ("status_hazard_tracking_mode", res_opts["status_hazard_tracking_mode"]),
        ("kernel_revision", plan["kernel_revision"]),
        ("kernel_source_sha256", plan["kernel_source_sha256"]),
        ("msl_language_version", plan["msl_language_version"]),
        ("methodology_version", plan["methodology_version"]),
        ("timing_policy", plan["timing_policy"]),
        ("pass_mapping", plan["pass_mapping"]),
        ("warmup_policy", plan["warmup_policy"]),
        ("calibration_policy", plan["calibration_policy"]),
        ("duration_quality_policy", plan["duration_quality_policy"]),
        ("timed_accumulator_algorithm", plan["timed_accumulator_algorithm"]),
        ("final_checksum_algorithm", plan["final_checksum_algorithm"]),
    )
    return "gpu-work-plan-v1|" + "|".join(f"{k}={v}" for k, v in fields)


def _check_error_diagnostic(err, reason):
    require(isinstance(err, dict) and set(err.keys()) == {"domain", "code", "description"}, reason)
    require(err["domain"] is None or isinstance(err["domain"], str), reason)
    require(type(err["code"]) is int, reason)
    require(err["description"] is None or isinstance(err["description"], str), reason)


def _check_dual_checksum(obj, reason="checksum-encoding"):
    require(
        isinstance(obj, dict)
        and set(obj.keys()) == {"first_uint32_decimal", "second_uint32_decimal"},
        reason,
    )
    first = integer(obj["first_uint32_decimal"], decimal=True, maximum=U32)
    second = integer(obj["second_uint32_decimal"], decimal=True, maximum=U32)
    return first, second


def _check_env_snapshot(snap, reason="environment-invalid"):
    require(isinstance(snap, dict) and set(snap.keys()) == EXPECTED_ENV_SNAPSHOT_KEYS, reason)
    require(snap["thermal_state"] in VALID_THERMAL_STATES, "environment-thermal-state")
    require(type(snap["low_power_mode_available"]) is bool, reason)
    lpm = snap["low_power_mode_enabled"]
    require(lpm is None or type(lpm) is bool, reason)
    if snap["low_power_mode_available"]:
        require(type(lpm) is bool, reason)
    else:
        require(lpm is None, reason)
    integer(snap["current_allocated_size_bytes"], decimal=True)


def _env_snapshot_non_nominal(snap):
    return (
        snap["thermal_state"] not in ("nominal", "unavailable")
        or (snap["low_power_mode_available"] and snap["low_power_mode_enabled"])
    )


def _check_resource_metadata(res, reason="resource-evidence-invalid"):
    require(isinstance(res, dict) and set(res.keys()) == EXPECTED_RESOURCE_KEYS, reason)
    for k in ("label", "storage_mode", "cpu_cache_mode", "hazard_tracking_mode"):
        require(isinstance(res[k], str), reason)
    integer(res["resource_options_uint64_decimal"], decimal=True)
    return integer(res["length_bytes"], decimal=True)


def _check_methodology(meth):
    require(isinstance(meth, dict) and set(meth.keys()) == EXPECTED_METHODOLOGY_KEYS, "methodology-invalid")
    equal(meth["primary_timing"], "command_buffer_gpu_end_time_minus_gpu_start_time", "methodology-invalid")
    equal(meth["measured_command_buffers_per_attempt"], 1, "methodology-invalid")
    equal(meth["measured_compute_encoders_per_attempt"], 1, "methodology-invalid")
    equal(meth["compute_encoder_dispatch_type"], "serial", "methodology-invalid")
    equal(meth["pass_mapping"], "one-full-buffer-pass-per-dispatch", "methodology-invalid")
    equal(meth["grid_stride_mapping_version"], "gpu-grid-stride-v1", "methodology-invalid")
    equal(meth["warmup_policy"], "steady-state-warm-memory", "methodology-invalid")
    equal(meth["data_resource_policy"], "private-tracked-suite-resident-pair", "methodology-invalid")
    close(meth["calibration_target_seconds"], GPU_CALIBRATION_TARGET_SECONDS, "methodology-invalid")
    close(meth["calibration_min_seconds"], GPU_CALIBRATION_MIN_SECONDS, "methodology-invalid")
    close(meth["calibration_max_seconds"], GPU_CALIBRATION_MAX_SECONDS, "methodology-invalid")
    equal(meth["calibration_max_corrections"], GPU_CALIBRATION_MAX_CORRECTIONS, "methodology-invalid")
    equal(
        meth["calibration_min_pilot_payload_bytes"],
        str(GPU_CALIBRATION_MIN_PILOT_BYTES),
        "methodology-invalid",
    )
    equal(
        meth["maximum_dispatches_per_measurement"],
        GPU_MAX_DISPATCHES_PER_MEASUREMENT,
        "methodology-invalid",
    )
    equal(meth["maximum_exact_payload_bytes"], str(GPU_MAX_EXACT_PAYLOAD_BYTES), "methodology-invalid")
    equal(meth["maximum_threadgroups_per_grid"], GPU_MAX_THREADGROUPS_PER_GRID, "methodology-invalid")
    equal(meth["timed_observable_reduction"], "dual-mod32-threadgroup-reduction-v2", "methodology-invalid")
    equal(meth["reduction_traffic_in_payload"], False, "methodology-invalid")
    equal(meth["reduction_traffic_in_gpu_time"], True, "methodology-invalid")
    equal(meth["final_validation"], "dual-mod32-v1", "methodology-invalid")


def _extract_gpu_argv_output_target(argv):
    """Extract the effective -o / --output value from argv matching cli_parser.cpp."""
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
        if tok in _GPU_VALUE_OPTIONS:
            idx += 2
        else:
            idx += 1
    return out_val


def _check_configuration(cfg):
    require(isinstance(cfg, dict) and set(cfg.keys()) == EXPECTED_CONFIG_KEYS, "configuration-invalid")
    buf_mb = integer(cfg["buffer_size_mb"], maximum=U64)
    buf_bytes = integer(cfg["buffer_size_bytes"], decimal=True, maximum=U64)
    equal(buf_bytes, buf_mb * MIB, "configuration-invalid")
    iters = cfg["iterations"]
    if iters is not None:
        it_val = integer(iters, maximum=GPU_MAX_DISPATCHES_PER_MEASUREMENT)
        require(it_val >= 1, "configuration-invalid")
    equal(
        cfg["work_policy"],
        "explicit-fixed-work" if iters is not None else "automatic-calibration",
        "configuration-invalid",
    )
    loop_count = integer(cfg["loop_count"], maximum=INT32_MAX)
    require(loop_count >= 1, "configuration-invalid")
    base_seed = integer(cfg["base_seed_uint64_decimal"], decimal=True, maximum=U64)
    require(cfg["seed_source"] in ("user", "generated"), "configuration-invalid")
    out_file = cfg["output_file"]
    require(out_file is None or (isinstance(out_file, str) and len(out_file) > 0), "configuration-invalid")
    argv = cfg["argv"]
    require(isinstance(argv, list) and all(isinstance(a, str) for a in argv), "configuration-invalid")
    if argv:
        require(buf_mb >= 64, "configuration-invalid")
        flags = argv_present_flags(argv)
        require("-G" in flags or "--gpu-bandwidth" in flags, "configuration-invalid")
        require("-S" not in flags and "--sweep" not in flags, "configuration-invalid")
        equal("-i" in flags or "--iterations" in flags, iters is not None, "configuration-invalid")
        equal("--seed" in flags, cfg["seed_source"] == "user", "configuration-invalid")
        out_arg = _extract_gpu_argv_output_target(argv)
        equal("-o" in flags or "--output" in flags, out_arg is not None, "configuration-invalid")
        expected_out = None if (out_arg is None or out_arg == "") else out_arg
        equal(out_file, expected_out, "configuration-invalid")
    else:
        require(buf_mb >= 1, "configuration-invalid")
    return dict(
        buffer_size_mb=buf_mb,
        buffer_size_bytes=buf_bytes,
        iterations=iters,
        work_policy=cfg["work_policy"],
        loop_count=loop_count,
        base_seed=base_seed,
        output_file=out_file,
    )


def _check_environment(env, init_status):
    require(isinstance(env, dict) and set(env.keys()) == EXPECTED_ENV_KEYS, "environment-invalid")
    for k in ("macos_product_version", "macos_build", "hardware_model"):
        require(isinstance(env[k], str), "environment-invalid")
    phys = integer(env["physical_memory_bytes"], decimal=True)
    if init_status == "success":
        require(len(env["macos_product_version"]) > 0, "environment-invalid")
        require(len(env["hardware_model"]) > 0, "environment-invalid")
        require(phys > 0, "environment-invalid")
    qos = env["main_thread_qos"]
    require(
        isinstance(qos, dict) and set(qos.keys()) == {"requested", "applied", "code"},
        "environment-invalid",
    )
    require(type(qos["requested"]) is bool, "environment-invalid")
    require(type(qos["applied"]) is bool, "environment-invalid")
    require(type(qos["code"]) is int, "environment-invalid")
    _check_env_snapshot(env["start"])
    _check_env_snapshot(env["end"])


def _check_backend(backend, cfg, components):
    require(isinstance(backend, dict) and set(backend.keys()) == EXPECTED_BACKEND_KEYS, "backend-invalid")
    init_status = backend["initialization_status"]
    require(init_status in VALID_BACKEND_STATUSES, "backend-invalid")
    require(isinstance(backend["reason_code"], str) and len(backend["reason_code"]) > 0, "backend-invalid")
    _check_error_diagnostic(backend["error"], "backend-invalid")

    dev = backend["device"]
    require(isinstance(dev, dict) and set(dev.keys()) == EXPECTED_DEVICE_KEYS, "backend-invalid")
    require(isinstance(dev["device_name"], str), "backend-invalid")
    integer(dev["registry_id_uint64_decimal"], decimal=True)
    require(type(dev["has_unified_memory"]) is bool, "backend-invalid")
    require(type(dev["required_apple7_family_supported"]) is bool, "backend-invalid")
    require(
        isinstance(dev["supported_families"], list)
        and all(isinstance(f, str) for f in dev["supported_families"]),
        "backend-invalid",
    )
    max_buf = integer(dev["max_buffer_length_bytes"], decimal=True)
    rec_ws = integer(dev["recommended_max_working_set_size_bytes"], decimal=True)
    integer(dev["current_allocated_size_at_initialization_bytes"], decimal=True)
    avail_mem = integer(dev["available_memory_bytes"], decimal=True)
    require(isinstance(dev["available_memory_source"], str), "backend-invalid")

    pipes = dev["pipelines"]
    require(isinstance(pipes, dict) and set(pipes.keys()) == set(EXPECTED_PIPELINE_KEYS), "backend-invalid")
    for pkey in EXPECTED_PIPELINE_KEYS:
        p = pipes[pkey]
        require(
            isinstance(p, dict)
            and set(p.keys()) == {"label", "thread_execution_width", "max_total_threads_per_threadgroup"},
            "backend-invalid",
        )
        require(isinstance(p["label"], str), "backend-invalid")
        tew = integer(p["thread_execution_width"], maximum=U32)
        mtt = integer(p["max_total_threads_per_threadgroup"], maximum=U32)
        if init_status == "success":
            require(len(p["label"]) > 0 and tew > 0 and mtt > 0, "backend-invalid")

    if init_status == "success":
        require(len(dev["device_name"]) > 0 and max_buf > 0, "backend-invalid")
        require(dev["has_unified_memory"] is True, "backend-invalid")
        require(dev["required_apple7_family_supported"] is True, "backend-invalid")

    comp = backend["compilation"]
    require(isinstance(comp, dict) and set(comp.keys()) == EXPECTED_COMPILATION_KEYS, "backend-invalid")
    equal(comp["compilation_mode"], "runtime-source", "backend-invalid")
    equal(comp["msl_language_version"], components["msl_language_version"], "backend-invalid")
    equal(comp["floating_point_math"], "not_applicable_integer_only", "backend-invalid")
    equal(comp["preprocessor_macros"], "none", "backend-invalid")
    require(isinstance(comp["kernel_revision"], str), "backend-invalid")
    require(isinstance(comp["kernel_source_sha256"], str), "backend-invalid")
    if comp["kernel_revision"]:
        equal(comp["kernel_revision"], components["kernel_revision"], "component-mismatch")
    if comp["kernel_source_sha256"]:
        require(_HEX64_RE.fullmatch(comp["kernel_source_sha256"]) is not None, "backend-invalid")
    if init_status == "success":
        equal(comp["kernel_revision"], components["kernel_revision"], "component-mismatch")
        require(_HEX64_RE.fullmatch(comp["kernel_source_sha256"]) is not None, "backend-invalid")
    require(comp["compiler_diagnostics"] is None or isinstance(comp["compiler_diagnostics"], str), "backend-invalid")
    for k in ("compiler_identifier", "build_sdk", "deployment_target"):
        require(isinstance(comp[k], str), "backend-invalid")

    alloc = backend["allocation"]
    require(isinstance(alloc, dict) and set(alloc.keys()) == EXPECTED_ALLOCATION_KEYS, "allocation-invalid")
    alloc_status = alloc["status"]
    require(alloc_status in VALID_BACKEND_STATUSES, "allocation-invalid")
    require(isinstance(alloc["reason_code"], str) and len(alloc["reason_code"]) > 0, "allocation-invalid")
    _check_error_diagnostic(alloc["error"], "allocation-invalid")
    req_bytes = integer(alloc["requested_buffer_size_bytes"], decimal=True)
    aux_bytes = integer(alloc["auxiliary_bytes"], decimal=True)
    req_total = integer(alloc["required_total_bytes"], decimal=True)
    alloc_budget = integer(alloc["memory_budget_bytes"], decimal=True)
    before_bytes = integer(alloc["current_allocated_size_before_bytes"], decimal=True)
    integer(alloc["current_allocated_size_peak_bytes"], decimal=True)
    integer(alloc["current_allocated_size_after_release_bytes"], decimal=True)
    require(type(alloc["recommended_working_set_available"]) is bool, "allocation-invalid")
    require(type(alloc["exceeds_recommended_working_set"]) is bool, "allocation-invalid")
    if alloc_status == "success":
        equal(alloc["recommended_working_set_available"], rec_ws > 0, "allocation-invalid")
    if alloc["recommended_working_set_available"]:
        require(rec_ws > 0, "allocation-invalid")
        headroom_bytes = _signed_int64_decimal(alloc["recommended_working_set_headroom_bytes"])
        headroom_fraction = _finite_number(alloc["recommended_working_set_headroom_fraction"], "allocation-invalid")
        headroom = rec_ws - before_bytes - req_total
        clamped_headroom = max(INT64_MIN, min(headroom, INT64_MAX))
        equal(headroom_bytes, clamped_headroom, "allocation-invalid")
        close(headroom_fraction, float(headroom) / float(rec_ws), "allocation-invalid")
        equal(alloc["exceeds_recommended_working_set"], headroom < 0, "allocation-invalid")
    else:
        require(alloc["recommended_working_set_headroom_bytes"] is None, "allocation-invalid")
        require(alloc["recommended_working_set_headroom_fraction"] is None, "allocation-invalid")
        equal(alloc["exceeds_recommended_working_set"], False, "allocation-invalid")

    len_a = _check_resource_metadata(alloc["buffer_a"])
    len_b = _check_resource_metadata(alloc["buffer_b"])
    len_s = _check_resource_metadata(alloc["status_buffer"])
    alloc_attempted = alloc_status != "not-run" and not (
        alloc_status == "failed" and alloc["reason_code"] == "allocation-not-attempted"
    )
    if alloc_attempted:
        require(init_status == "success", "backend-invalid")
    if alloc_status == "success":
        equal(req_bytes, cfg["buffer_size_bytes"], "allocation-invalid")
        equal(req_total, 2 * req_bytes + aux_bytes, "allocation-invalid")
        require(req_total <= alloc_budget, "allocation-invalid")
        equal(len_a, req_bytes, "resource-evidence-invalid")
        equal(len_b, req_bytes, "resource-evidence-invalid")
        equal(len_s, aux_bytes, "resource-evidence-invalid")
        require(len(alloc["buffer_a"]["label"]) > 0, "resource-evidence-invalid")
        require(len(alloc["buffer_b"]["label"]) > 0, "resource-evidence-invalid")
        require(len(alloc["status_buffer"]["label"]) > 0, "resource-evidence-invalid")
        require(integer(alloc["buffer_a"]["resource_options_uint64_decimal"], decimal=True) > 0, "resource-evidence-invalid")
        require(integer(alloc["buffer_b"]["resource_options_uint64_decimal"], decimal=True) > 0, "resource-evidence-invalid")
        equal(alloc["buffer_a"]["storage_mode"], "private", "resource-evidence-invalid")
        equal(alloc["buffer_b"]["storage_mode"], "private", "resource-evidence-invalid")
        equal(alloc["buffer_a"]["hazard_tracking_mode"], "tracked", "resource-evidence-invalid")
        equal(alloc["buffer_b"]["hazard_tracking_mode"], "tracked", "resource-evidence-invalid")
        equal(alloc["status_buffer"]["storage_mode"], "shared", "resource-evidence-invalid")
        equal(alloc["status_buffer"]["hazard_tracking_mode"], "tracked", "resource-evidence-invalid")

    return dict(
        init_status=init_status,
        alloc_status=alloc_status,
        alloc_attempted=alloc_attempted,
        alloc_budget=alloc_budget,
        max_buffer_length_bytes=max_buf,
        available_memory_bytes=avail_mem,
        recommended_max_working_set_size_bytes=rec_ws,
        pipelines=pipes,
        compilation=comp,
        allocation=alloc,
    )


def _check_memory_budget(mb, cfg_buffer_bytes, backend_info):
    require(isinstance(mb, dict) and set(mb.keys()) == EXPECTED_MEMORY_BUDGET_KEYS, "memory-budget-invalid")
    require(type(mb["valid"]) is bool, "memory-budget-invalid")
    reason = mb["reason_code"]
    require(reason in VALID_MEMORY_BUDGET_REASONS, "memory-budget-invalid")
    req_bytes = integer(mb["requested_buffer_bytes"], decimal=True)
    aux_bytes = integer(mb["auxiliary_bytes"], decimal=True)
    req_total = integer(mb["required_total_bytes"], decimal=True)
    avail = integer(mb["available_memory_bytes"], decimal=True)
    budget_bytes = integer(mb["memory_budget_bytes"], decimal=True)
    require(type(mb["used_fallback"]) is bool, "memory-budget-invalid")

    if reason != "memory-budget-not-calculated":
        require(backend_info["init_status"] == "success", "backend-invalid")
        require(cfg_buffer_bytes <= backend_info["max_buffer_length_bytes"], "memory-budget-arithmetic")
        equal(avail, backend_info["available_memory_bytes"], "memory-budget-arithmetic")
        equal(req_bytes, cfg_buffer_bytes, "memory-budget-arithmetic")
        if reason != "memory-requirement-overflow":
            equal(req_total, 2 * req_bytes + aux_bytes, "memory-budget-arithmetic")
            if reason != "memory-budget-overflow":
                if avail == 0:
                    equal(mb["used_fallback"], True, "memory-budget-arithmetic")
                    equal(budget_bytes, FALLBACK_MEMORY_MB * MIB, "memory-budget-arithmetic")
                else:
                    equal(mb["used_fallback"], False, "memory-budget-arithmetic")
                    expected_budget = int(float(avail) * MEMORY_LIMIT_FACTOR)
                    require(abs(budget_bytes - expected_budget) <= 1, "memory-budget-arithmetic")
    if mb["valid"]:
        equal(reason, "within-memory-budget", "memory-budget-arithmetic")
        require(req_total <= budget_bytes, "memory-budget-arithmetic")
    else:
        require(reason != "within-memory-budget", "memory-budget-arithmetic")
        if reason == "memory-budget-exceeded":
            require(req_total > budget_bytes, "memory-budget-arithmetic")

    if backend_info["alloc_attempted"]:
        require(mb["valid"] is True, "memory-budget-invalid")
        alloc = backend_info["allocation"]
        equal(backend_info["alloc_budget"], budget_bytes, "allocation-invalid")
        equal(integer(alloc["requested_buffer_size_bytes"], decimal=True), req_bytes, "allocation-invalid")
        equal(integer(alloc["auxiliary_bytes"], decimal=True), aux_bytes, "allocation-invalid")
        equal(integer(alloc["required_total_bytes"], decimal=True), req_total, "allocation-invalid")

    return dict(valid=mb["valid"], reason_code=reason, memory_budget_bytes=budget_bytes)


def _check_work_plan(plan, expected_op, cfg, backend_info, *, is_calibration=False):
    require(isinstance(plan, dict) and set(plan.keys()) == EXPECTED_WORK_PLAN_KEYS, "work-plan-invalid")
    require(type(plan["valid"]) is bool, "work-plan-invalid")
    require(isinstance(plan["reason_code"], str), "work-plan-invalid")
    equal(plan["operation"], expected_op, "work-plan-invalid")

    req_bytes = integer(plan["requested_buffer_bytes"], decimal=True)
    eff_bytes = integer(plan["effective_buffer_bytes"], decimal=True)
    base_seed = integer(plan["base_seed_uint64_decimal"], decimal=True)
    op_seed = integer(plan["operation_seed_uint64_decimal"], decimal=True)
    passes = integer(plan["passes"], maximum=U32)
    payload_mul = integer(plan["payload_multiplier"], maximum=U32)
    bpp = integer(plan["bytes_per_pass"], decimal=True)
    exact_payload = integer(plan["exact_payload_bytes"], decimal=True)
    max_disp = integer(plan["maximum_passes_by_dispatch"], maximum=U32)
    max_pay = integer(plan["maximum_passes_by_payload"], maximum=MAX_SAFE_INT)
    eff_max = integer(plan["effective_maximum_passes"], maximum=MAX_SAFE_INT)
    require(type(plan["dispatch_cap_is_limiting"]) is bool, "work-plan-invalid")
    require(type(plan["payload_cap_is_limiting"]) is bool, "work-plan-invalid")
    vec_width = integer(plan["vector_width_bytes"], maximum=U32)
    vec_count = integer(plan["vector_count"], decimal=True)
    tail_bytes = integer(plan["tail_bytes"], maximum=15)
    tew = integer(plan["thread_execution_width"], maximum=U32)
    mtt = integer(plan["max_total_threads_per_threadgroup"], maximum=U32)
    tpg = integer(plan["threads_per_threadgroup"], maximum=U32)
    req_tg = integer(plan["required_threadgroups_per_grid"], maximum=U64)
    max_tg = integer(plan["maximum_threadgroups_per_grid"], maximum=U32)
    tg_grid = integer(plan["threadgroups_per_grid"], maximum=U32)
    grid_threads = integer(plan["grid_threads"], maximum=U64)
    disp_count = integer(plan["dispatch_count"], maximum=U32)
    m_cmd = integer(plan["measured_command_buffer_count"], maximum=U32)
    m_enc = integer(plan["measured_compute_encoder_count"], maximum=U32)

    res_opts = plan["resource_options"]
    require(
        isinstance(res_opts, dict) and set(res_opts.keys()) == EXPECTED_WORK_PLAN_RESOURCE_OPTIONS_KEYS,
        "work-plan-invalid",
    )
    integer(res_opts["data_uint64_decimal"], decimal=True)
    integer(res_opts["status_uint64_decimal"], decimal=True)
    for k in (
        "data_storage_mode",
        "data_hazard_tracking_mode",
        "status_storage_mode",
        "status_hazard_tracking_mode",
    ):
        require(isinstance(res_opts[k], str), "work-plan-invalid")

    for k in (
        "kernel_revision",
        "kernel_source_sha256",
        "msl_language_version",
        "methodology_version",
        "timing_policy",
        "pass_mapping",
        "warmup_policy",
        "calibration_policy",
        "duration_quality_policy",
        "timed_accumulator_algorithm",
        "final_checksum_algorithm",
        "plan_identity",
    ):
        require(isinstance(plan[k], str), "work-plan-invalid")

    if not plan["valid"]:
        equal(plan["plan_identity"], "", "plan-identity-mismatch")
        return None

    equal(req_bytes, cfg["buffer_size_bytes"], "plan-bytes-mismatch")
    equal(eff_bytes, req_bytes, "plan-bytes-mismatch")
    equal(base_seed, cfg["base_seed"], "seed-mismatch")
    equal(op_seed, derive_operation_seed(base_seed, expected_op), "seed-mismatch")

    limits = calculate_gpu_pass_limits(eff_bytes, expected_op)
    equal(payload_mul, limits["payload_multiplier"], "plan-bytes-mismatch")
    equal(bpp, limits["bytes_per_pass"], "plan-bytes-mismatch")
    equal(max_disp, limits["maximum_passes_by_dispatch"], "work-plan-invalid")
    equal(max_pay, limits["maximum_passes_by_payload"], "work-plan-invalid")
    equal(eff_max, limits["effective_maximum_passes"], "work-plan-invalid")
    equal(plan["dispatch_cap_is_limiting"], limits["dispatch_cap_is_limiting"], "work-plan-invalid")
    equal(plan["payload_cap_is_limiting"], limits["payload_cap_is_limiting"], "work-plan-invalid")
    require(1 <= passes <= eff_max, "work-plan-invalid")
    if cfg["iterations"] is not None and not is_calibration:
        equal(passes, cfg["iterations"], "work-plan-invalid")
    equal(exact_payload, bpp * passes, "plan-bytes-mismatch")
    equal(disp_count, passes, "work-plan-invalid")
    equal(m_cmd, 1, "work-plan-invalid")
    equal(m_enc, 1, "work-plan-invalid")

    equal(vec_width, GPU_VECTOR_WIDTH_BYTES, "work-plan-geometry-mismatch")
    equal(vec_count, eff_bytes // GPU_VECTOR_WIDTH_BYTES, "work-plan-geometry-mismatch")
    equal(tail_bytes, eff_bytes % GPU_VECTOR_WIDTH_BYTES, "work-plan-geometry-mismatch")

    pipe = backend_info["pipelines"][expected_op]
    equal(tew, pipe["thread_execution_width"], "work-plan-geometry-mismatch")
    equal(mtt, pipe["max_total_threads_per_threadgroup"], "work-plan-geometry-mismatch")
    require(tew > 0 and mtt > 0, "work-plan-geometry-mismatch")
    expected_tpg = (min(GPU_THREADS_PER_THREADGROUP_CAP, mtt) // tew) * tew
    equal(tpg, expected_tpg, "work-plan-geometry-mismatch")
    expected_req_tg = (vec_count + tpg - 1) // tpg if vec_count > 0 else 0
    equal(req_tg, expected_req_tg, "work-plan-geometry-mismatch")
    equal(max_tg, GPU_MAX_THREADGROUPS_PER_GRID, "work-plan-geometry-mismatch")
    expected_tg_grid = max(1, min(req_tg, max_tg))
    equal(tg_grid, expected_tg_grid, "work-plan-geometry-mismatch")
    equal(grid_threads, tg_grid * tpg, "work-plan-geometry-mismatch")

    comp = backend_info["compilation"]
    equal(plan["kernel_revision"], comp["kernel_revision"], "component-mismatch")
    equal(plan["kernel_source_sha256"], comp["kernel_source_sha256"], "component-mismatch")
    equal(plan["msl_language_version"], comp["msl_language_version"], "component-mismatch")
    equal(plan["methodology_version"], METHODOLOGY_VERSION, "unsupported-methodology")
    equal(plan["timing_policy"], "one-command-buffer-one-serial-encoder", "work-plan-invalid")
    equal(plan["pass_mapping"], "one-full-buffer-pass-per-dispatch", "work-plan-invalid")
    equal(plan["warmup_policy"], "excluded-full-buffer-warmup-before-each-attempt", "work-plan-invalid")
    expected_cal_pol = (
        "explicit-fixed-work"
        if cfg["iterations"] is not None
        else "automatic-150ms-100-250ms-max-two-corrections"
    )
    equal(plan["calibration_policy"], expected_cal_pol, "work-plan-invalid")
    equal(
        plan["duration_quality_policy"],
        "report-without-performance-retry-after-freeze",
        "work-plan-invalid",
    )
    equal(plan["timed_accumulator_algorithm"], EXPECTED_COMPONENTS["timed_accumulator_algorithm"], "component-mismatch")
    expected_final_alg = (
        "not-applicable"
        if expected_op == "read"
        else EXPECTED_COMPONENTS["final_checksum_algorithm"]
    )
    equal(plan["final_checksum_algorithm"], expected_final_alg, "component-mismatch")

    alloc = backend_info["allocation"]
    equal(res_opts["data_uint64_decimal"], alloc["buffer_a"]["resource_options_uint64_decimal"], "work-plan-invalid")
    equal(res_opts["status_uint64_decimal"], alloc["status_buffer"]["resource_options_uint64_decimal"], "work-plan-invalid")
    equal(res_opts["data_storage_mode"], alloc["buffer_a"]["storage_mode"], "work-plan-invalid")
    equal(res_opts["data_hazard_tracking_mode"], alloc["buffer_a"]["hazard_tracking_mode"], "work-plan-invalid")
    equal(res_opts["status_storage_mode"], alloc["status_buffer"]["storage_mode"], "work-plan-invalid")
    equal(res_opts["status_hazard_tracking_mode"], alloc["status_buffer"]["hazard_tracking_mode"], "work-plan-invalid")

    expected_identity = reconstruct_plan_identity(plan)
    equal(plan["plan_identity"], expected_identity, "plan-identity-mismatch")
    equal(
        hashlib.sha256(plan["plan_identity"].encode("utf-8")).hexdigest(),
        hashlib.sha256(expected_identity.encode("utf-8")).hexdigest(),
        "plan-identity-mismatch",
    )

    return dict(
        operation=expected_op,
        buffer_size_bytes=eff_bytes,
        operation_seed=op_seed,
        passes=passes,
        exact_payload_bytes=exact_payload,
        limits=limits,
    )


def _check_phase_base(phase, expected_keys, reason="phase-invalid"):
    require(isinstance(phase, dict) and set(phase.keys()) == expected_keys, reason)
    require(phase["status"] in VALID_BACKEND_STATUSES, reason)
    require(isinstance(phase["reason_code"], str) and len(phase["reason_code"]) > 0, reason)
    require(phase["command_buffer_status"] in VALID_COMMAND_STATUSES, reason)
    for k in (
        "command_buffer_count",
        "compute_encoder_count",
        "dispatch_count",
        "data_initialization_dispatch_count",
        "benchmark_operation_dispatch_count",
        "validation_dispatch_count",
        "status_reset_count",
    ):
        integer(phase[k], maximum=U32)
    _check_error_diagnostic(phase["error"], reason)


def _check_phase_unstarted_counts(phase, reason, *, allow_status_reset=False):
    equal(phase["command_buffer_status"], "not-run", reason)
    equal(phase["command_buffer_count"], 0, reason)
    equal(phase["compute_encoder_count"], 0, reason)
    equal(phase["dispatch_count"], 0, reason)
    equal(phase["data_initialization_dispatch_count"], 0, reason)
    equal(phase["benchmark_operation_dispatch_count"], 0, reason)
    equal(phase["validation_dispatch_count"], 0, reason)
    if not allow_status_reset:
        equal(phase["status_reset_count"], 0, reason)


def _verify_attempt_phases(
    *,
    op,
    plan_summary,
    warmup,
    precondition,
    timed,
    validation,
    duration_quality,
    is_measured,
    oracle_cache,
    budget,
    levels,
):
    _check_phase_base(warmup, EXPECTED_PHASE_KEYS, "warmup-invalid")
    _check_phase_base(precondition, EXPECTED_PHASE_KEYS, "precondition-invalid")
    _check_phase_base(timed, EXPECTED_TIMED_KEYS, "timed-invalid")
    _check_phase_base(validation, EXPECTED_VALIDATION_KEYS, "validation-invalid")

    require(duration_quality in VALID_DURATION_QUALITIES, "duration-quality-invalid")
    require(
        validation["validation_status"] in VALID_VALIDATION_STATUSES,
        "validation-invalid",
    )
    equal(
        validation["timed_accumulator_algorithm"],
        EXPECTED_COMPONENTS["timed_accumulator_algorithm"],
        "component-mismatch",
    )

    expected_init_dispatches = 2 if op == "copy" else 1
    if warmup["status"] == "not-run":
        _check_phase_unstarted_counts(warmup, "warmup-invalid")
    warmup_completed = warmup["command_buffer_status"] == "completed"
    if warmup_completed:
        equal(warmup["status"], "success", "warmup-invalid")
        equal(warmup["command_buffer_count"], 1, "warmup-invalid")
        equal(warmup["compute_encoder_count"], 1, "warmup-invalid")
        equal(warmup["data_initialization_dispatch_count"], expected_init_dispatches, "warmup-invalid")
        equal(warmup["benchmark_operation_dispatch_count"], 1, "warmup-invalid")
        equal(warmup["validation_dispatch_count"], 0, "warmup-invalid")
        equal(warmup["status_reset_count"], 1, "warmup-invalid")
        equal(warmup["dispatch_count"], expected_init_dispatches + 1, "warmup-invalid")
    else:
        equal(precondition["status"], "not-run", "precondition-invalid")
        equal(timed["status"], "not-run", "timed-invalid")
        equal(validation["status"], "not-run", "validation-invalid")
        equal(validation["validation_status"], "not-run", "validation-invalid")

    if precondition["status"] == "not-run":
        _check_phase_unstarted_counts(precondition, "precondition-invalid")
    precondition_completed = precondition["command_buffer_status"] == "completed"
    if precondition_completed:
        require(warmup_completed, "precondition-invalid")
        equal(precondition["status"], "success", "precondition-invalid")
        equal(precondition["command_buffer_count"], 1, "precondition-invalid")
        equal(precondition["compute_encoder_count"], 1, "precondition-invalid")
        equal(precondition["data_initialization_dispatch_count"], expected_init_dispatches, "precondition-invalid")
        equal(precondition["benchmark_operation_dispatch_count"], 0, "precondition-invalid")
        equal(precondition["validation_dispatch_count"], 0, "precondition-invalid")
        equal(precondition["status_reset_count"], 1, "precondition-invalid")
        equal(precondition["dispatch_count"], expected_init_dispatches, "precondition-invalid")
    else:
        equal(timed["status"], "not-run", "timed-invalid")
        equal(validation["status"], "not-run", "validation-invalid")
        equal(validation["validation_status"], "not-run", "validation-invalid")

    if timed["status"] == "not-run":
        _check_phase_unstarted_counts(timed, "timed-invalid")
    timed_completed = timed["command_buffer_status"] == "completed"
    if not timed_completed:
        for k in (
            "gpu_start_seconds",
            "gpu_end_seconds",
            "gpu_elapsed_seconds",
            "host_wall_seconds",
            "host_submit_seconds",
            "host_wait_end_seconds",
            "queue_delay_seconds",
            "expected_timed_accumulator",
            "actual_timed_accumulator",
        ):
            require(timed[k] is None, "timed-invalid")
        require(not is_measured, "measurement-status-mismatch")
        equal(validation["status"], "not-run", "validation-invalid")
        equal(validation["validation_status"], "not-run", "validation-invalid")
    else:
        require(warmup_completed, "warmup-invalid")
        require(precondition_completed, "precondition-invalid")
        require(plan_summary is not None, "work-plan-invalid")
        equal(timed["status"], "success", "timed-invalid")
        equal(timed["command_buffer_count"], 1, "timed-invalid")
        equal(timed["compute_encoder_count"], 1, "timed-invalid")
        equal(timed["dispatch_count"], plan_summary["passes"], "timed-invalid")
        equal(timed["data_initialization_dispatch_count"], 0, "timed-invalid")
        equal(timed["benchmark_operation_dispatch_count"], plan_summary["passes"], "timed-invalid")
        equal(timed["validation_dispatch_count"], 0, "timed-invalid")
        equal(timed["status_reset_count"], 0, "timed-invalid")

        gpu_start = _finite_number(timed["gpu_start_seconds"], "gpu-timing-invalid")
        gpu_end = _finite_number(timed["gpu_end_seconds"], "gpu-timing-invalid")
        gpu_elapsed = _finite_number(timed["gpu_elapsed_seconds"], "gpu-timing-invalid")
        host_wall = _finite_number(timed["host_wall_seconds"], "gpu-timing-invalid")
        host_submit = _finite_number(timed["host_submit_seconds"], "gpu-timing-invalid")
        host_wait_end = _finite_number(timed["host_wait_end_seconds"], "gpu-timing-invalid")
        require(host_wait_end >= host_submit, "gpu-timing-invalid")
        require(host_wall >= 0.0, "gpu-timing-invalid")
        host_diff = host_wait_end - host_submit
        host_tol = max(
            1e-9,
            abs(host_wall) * 1e-9,
            max(abs(host_submit), abs(host_wait_end)) * 1e-12,
        )
        require(abs(host_diff - host_wall) <= host_tol, "gpu-timing-invalid")
        if timed["queue_delay_seconds"] is not None:
            _finite_number(timed["queue_delay_seconds"], "gpu-timing-invalid")

        exp_acc = _check_dual_checksum(timed["expected_timed_accumulator"], "timed-accumulator-invalid")
        act_acc = _check_dual_checksum(timed["actual_timed_accumulator"], "timed-accumulator-invalid")

        cache_key = (
            op,
            plan_summary["buffer_size_bytes"],
            plan_summary["operation_seed"],
            plan_summary["passes"],
        )
        if cache_key not in oracle_cache:
            oracle_acc = expected_timed_accumulator(
                op,
                plan_summary["buffer_size_bytes"],
                plan_summary["operation_seed"],
                plan_summary["passes"],
                budget=budget,
            )
            oracle_chk = expected_final_checksum(
                op,
                plan_summary["buffer_size_bytes"],
                plan_summary["operation_seed"],
                plan_summary["passes"],
            )
            oracle_cache[cache_key] = (oracle_acc, oracle_chk)
        oracle_acc, oracle_chk = oracle_cache[cache_key]
        equal(exp_acc, oracle_acc, "expected-timed-accumulator-mismatch")

        timer_valid = (
            gpu_start >= 0.0
            and gpu_end > gpu_start
            and gpu_elapsed > 0.0
            and host_wall > 0.0
            and abs((gpu_end - gpu_start) - gpu_elapsed)
            <= max(1e-12, abs(gpu_end - gpu_start) * 1e-9)
        )
        if timer_valid:
            levels.append("gpu-timestamps")
            expected_dq = classify_gpu_duration_quality(
                gpu_elapsed, plan_summary["passes"], plan_summary["limits"]
            )
            equal(duration_quality, expected_dq, "duration-quality-mismatch")
            if validation["validation_status"] == "passed":
                equal(act_acc, exp_acc, "actual-timed-accumulator-mismatch")
            elif (
                validation["validation_status"] == "mismatch"
                and validation["command_buffer_status"] == "not-run"
            ):
                require(act_acc != exp_acc, "actual-timed-accumulator-mismatch")
        else:
            levels.append("invalid-gpu-timestamp")
            require(not is_measured, "gpu-timing-invalid")
            equal(validation["validation_status"], "not-run-timer-invalid", "validation-invalid")

        if is_measured:
            require(timer_valid, "gpu-timing-invalid")
            equal(act_acc, exp_acc, "actual-timed-accumulator-mismatch")

    val_completed = validation["command_buffer_status"] == "completed"
    if not val_completed:
        if validation["command_buffer_status"] == "not-run":
            _check_phase_unstarted_counts(
                validation,
                "validation-invalid",
                allow_status_reset=(validation["validation_status"] == "error"),
            )
        require(validation["expected_final_checksum"] is None, "final-checksum-invalid")
        require(validation["actual_final_checksum"] is None, "final-checksum-invalid")
    else:
        require(timed_completed and timer_valid, "validation-invalid")
        require(op in ("write", "copy"), "final-checksum-invalid")
        require(plan_summary is not None, "work-plan-invalid")
        equal(validation["status"], "success", "validation-invalid")
        equal(validation["command_buffer_count"], 1, "validation-invalid")
        equal(validation["compute_encoder_count"], 1, "validation-invalid")
        equal(validation["dispatch_count"], 1, "validation-invalid")
        equal(validation["data_initialization_dispatch_count"], 0, "validation-invalid")
        equal(validation["benchmark_operation_dispatch_count"], 0, "validation-invalid")
        equal(validation["validation_dispatch_count"], 1, "validation-invalid")
        equal(validation["status_reset_count"], 1, "validation-invalid")
        equal(act_acc, exp_acc, "actual-timed-accumulator-mismatch")
        equal(
            validation["final_checksum_algorithm"],
            EXPECTED_COMPONENTS["final_checksum_algorithm"],
            "component-mismatch",
        )
        exp_chk = _check_dual_checksum(validation["expected_final_checksum"], "final-checksum-invalid")
        act_chk = _check_dual_checksum(validation["actual_final_checksum"], "final-checksum-invalid")
        cache_key = (
            op,
            plan_summary["buffer_size_bytes"],
            plan_summary["operation_seed"],
            plan_summary["passes"],
        )
        if cache_key not in oracle_cache:
            oracle_acc = expected_timed_accumulator(
                op,
                plan_summary["buffer_size_bytes"],
                plan_summary["operation_seed"],
                plan_summary["passes"],
                budget=budget,
            )
            oracle_chk = expected_final_checksum(
                op,
                plan_summary["buffer_size_bytes"],
                plan_summary["operation_seed"],
                plan_summary["passes"],
            )
            oracle_cache[cache_key] = (oracle_acc, oracle_chk)
        _, oracle_chk = oracle_cache[cache_key]
        equal(exp_chk, oracle_chk, "expected-final-checksum-mismatch")
        if validation["validation_status"] == "passed":
            equal(act_chk, exp_chk, "actual-final-checksum-mismatch")
        elif validation["validation_status"] == "mismatch":
            require(act_chk != exp_chk, "actual-final-checksum-mismatch")
        if is_measured:
            equal(act_chk, exp_chk, "actual-final-checksum-mismatch")

    if is_measured:
        equal(validation["status"], "success", "validation-invalid")
        equal(validation["validation_status"], "passed", "validation-invalid")
        if op == "read":
            equal(validation["command_buffer_status"], "not-run", "validation-invalid")
            equal(validation["final_checksum_algorithm"], "not-applicable", "component-mismatch")
        else:
            equal(validation["command_buffer_status"], "completed", "validation-invalid")
            equal(
                validation["final_checksum_algorithm"],
                EXPECTED_COMPONENTS["final_checksum_algorithm"],
                "component-mismatch",
            )


def _check_calibration_attempts(
    cal,
    cfg,
    backend_info,
    plan_summaries,
    work_plans_raw,
    run_status,
    oracle_cache,
    budget,
    levels,
):
    require(isinstance(cal, dict) and set(cal.keys()) == set(OPERATIONS), "calibration-invalid")
    total_attempts = 0
    seen_incomplete_op = False
    for op_idx, op in enumerate(OPERATIONS):
        attempts = cal[op]
        require(isinstance(attempts, list), "calibration-invalid")
        total_attempts += len(attempts)
        if total_attempts > 1024:
            raise Rejected("unsupported-measurement-limit", True)
        if cfg["iterations"] is not None:
            require(len(attempts) == 0, "calibration-invalid")
            if seen_incomplete_op:
                require(plan_summaries[op] is None, "work-plan-invalid")
            elif plan_summaries[op] is None:
                seen_incomplete_op = True
            continue

        if seen_incomplete_op:
            require(len(attempts) == 0, "calibration-invalid")
            require(plan_summaries[op] is None, "work-plan-invalid")
            continue

        expected_purposes = VALID_CALIBRATION_PURPOSES
        for idx, att in enumerate(attempts):
            require(
                isinstance(att, dict) and set(att.keys()) == EXPECTED_CALIBRATION_ATTEMPT_KEYS,
                "calibration-invalid",
            )
            equal(att["operation"], op, "calibration-invalid")
            require(idx < len(expected_purposes), "calibration-invalid")
            equal(att["purpose"], expected_purposes[idx], "calibration-invalid")
            equal(att["terminal"], True, "calibration-invalid")
            require(type(att["valid"]) is bool, "calibration-invalid")
            require(isinstance(att["reason_code"], str) and len(att["reason_code"]) > 0, "calibration-invalid")
            passes = integer(att["passes"], maximum=GPU_MAX_DISPATCHES_PER_MEASUREMENT)
            require(passes >= 1, "calibration-invalid")
            exact_bytes = integer(att["exact_payload_bytes"], decimal=True)

            plan_summary = _check_work_plan(
                att["work_plan"], op, cfg, backend_info, is_calibration=True
            )
            require(plan_summary is not None, "calibration-invalid")
            equal(passes, plan_summary["passes"], "calibration-invalid")
            equal(exact_bytes, plan_summary["exact_payload_bytes"], "calibration-invalid")
            if att["purpose"] == "pilot":
                equal(passes, calculate_gpu_pilot_passes(plan_summary["limits"]), "calibration-invalid")

            _verify_attempt_phases(
                op=op,
                plan_summary=plan_summary,
                warmup=att["warmup"],
                precondition=att["precondition"],
                timed=att["timed"],
                validation=att["validation"],
                duration_quality=att["duration_quality"],
                is_measured=att["valid"],
                oracle_cache=oracle_cache,
                budget=budget,
                levels=levels,
            )

            all_phases_passed = (
                att["warmup"]["status"] == "success"
                and att["warmup"]["command_buffer_status"] == "completed"
                and att["precondition"]["status"] == "success"
                and att["precondition"]["command_buffer_status"] == "completed"
                and att["timed"]["command_buffer_status"] == "completed"
                and att["validation"]["status"] == "success"
                and att["validation"]["validation_status"] == "passed"
            )
            if all_phases_passed:
                require(att["valid"] is True, "calibration-invalid")

            if idx + 1 < len(attempts):
                require(att["valid"] is True, "calibration-invalid")
                if idx >= 1:
                    require(
                        att["duration_quality"] in ("below-target-window", "above-target-window"),
                        "calibration-invalid",
                    )
                    next_passes = integer(attempts[idx + 1]["passes"], maximum=GPU_MAX_DISPATCHES_PER_MEASUREMENT)
                    if att["duration_quality"] == "below-target-window":
                        require(next_passes > passes, "calibration-invalid")
                    else:
                        require(next_passes < passes, "calibration-invalid")

        if any(not att["valid"] for att in attempts):
            require(run_status == "failed", "run-status-mismatch")

        if plan_summaries[op] is not None:
            require(len(attempts) >= 2, "calibration-invalid")
            require(all(att["valid"] is True for att in attempts), "calibration-invalid")
            equal(attempts[-1]["work_plan"], work_plans_raw[op_idx], "calibration-invalid")
        else:
            seen_incomplete_op = True
            if run_status != "failed":
                require(all(att["valid"] is True for att in attempts), "calibration-invalid")

    return total_attempts > 0


def _check_gpu_statistics_block(got_stats, expected_stats):
    if expected_stats is None:
        require(got_stats is None, "aggregate-null")
        return
    require(isinstance(got_stats, dict), "aggregate-statistic-mismatch")
    require(set(got_stats.keys()) == EXPECTED_STATISTICS_KEYS, "aggregate-statistic-mismatch")
    for key in EXPECTED_STATISTICS_KEYS:
        exp_val = expected_stats[key]
        if exp_val is None:
            require(got_stats[key] is None, "aggregate-statistic-mismatch")
        else:
            close(got_stats[key], exp_val, "aggregate-statistic-mismatch")


def _check_gpu_checkpoint_bounds(doc, cfg, completed_loops):
    life = doc["checkpoint_lifecycle"]
    loop_count = cfg["loop_count"]
    run_status = doc["status"]
    check_checkpoint_lifecycle(life, loop_count, run_status)

    req = life["current_request"]
    require(req in ("progress", "terminal"), "checkpoint-policy")
    attempts = life["prior_file_writer_attempts"]
    successes = life["prior_successful_file_writes"]
    failed = life["checkpoint_failed"]
    interval = life["snapshot_interval_loops"]
    output_file = cfg["output_file"]

    if output_file is None or output_file == "-":
        equal(attempts, 0, "checkpoint-counts")
        equal(successes, 0, "checkpoint-counts")
        equal(failed, False, "checkpoint-failure")
        equal(req, "terminal", "checkpoint-policy")
        return

    max_progress_possible = min(completed_loops, max(0, loop_count - 1)) // interval
    if not failed:
        equal(successes, attempts, "checkpoint-counts")
        if run_status == "complete":
            equal(req, "terminal", "checkpoint-policy")
            equal(attempts, (loop_count - 1) // interval, "checkpoint-counts")
        elif run_status == "partial" and req == "progress":
            require(
                0 < completed_loops < loop_count and completed_loops % interval == 0,
                "checkpoint-counts",
            )
            equal(attempts, (completed_loops // interval) - 1, "checkpoint-counts")
        else:
            equal(req, "terminal", "checkpoint-policy")
            require(attempts <= max_progress_possible, "checkpoint-counts")
    else:
        equal(doc["reason_code"], "checkpoint-write-failed", "checkpoint-failure")
        require(attempts <= max_progress_possible + 1, "checkpoint-counts")
        require(successes <= max_progress_possible, "checkpoint-counts")
        if attempts == max_progress_possible + 1:
            require(successes < attempts, "checkpoint-counts")
        if req == "terminal" and doc["results_complete"]:
            expected_prior = (loop_count - 1) // interval
            require(attempts in (expected_prior, expected_prior + 1), "checkpoint-counts")
            equal(successes, expected_prior, "checkpoint-counts")
        elif req == "progress":
            require(
                0 < completed_loops < loop_count and completed_loops % interval == 0,
                "checkpoint-counts",
            )
            expected_prior = (completed_loops // interval) - 1
            require(attempts in (expected_prior, expected_prior + 1), "checkpoint-counts")
            equal(successes, expected_prior, "checkpoint-counts")


def verify(
    doc,
    binary=None,
    require_gpu_timing=False,
    budget=None,
    binary_digest=None,
    max_work=DEFAULT_MAX_WORK,
):
    """Verify a standalone GPU memory bandwidth schema-2 artifact."""
    require(isinstance(doc, dict), "invalid-input")

    if isinstance(doc.get("configuration"), dict) and doc["configuration"].get("mode") == "sweep":
        raise Rejected("unsupported-sweep", True)
    if type(doc.get("schema_version")) is not int or doc["schema_version"] != SCHEMA_VERSION:
        raise Rejected("unsupported-schema", True)
    if doc.get("mode") != MODE_NAME:
        raise Rejected("unsupported-mode", True)
    if doc.get("methodology_version") != METHODOLOGY_VERSION:
        raise Rejected("unsupported-methodology", True)

    require(set(doc.keys()) == EXPECTED_TOP_LEVEL_KEYS, "top-level-keys-invalid")
    equal(doc["component_identities"], EXPECTED_COMPONENTS, "component-mismatch")

    sw = doc["software"]
    require(isinstance(sw, dict) and set(sw.keys()) == {"version", "timestamp"}, "software-invalid")
    require(isinstance(sw["version"], str) and len(sw["version"]) > 0, "software-invalid")
    require(isinstance(sw["timestamp"], str) and len(sw["timestamp"]) > 0, "software-invalid")

    if budget is None:
        budget = Budget(max_work)
    work_before = budget.remaining

    equal(doc["dram_residency"], "unverified", "metadata-invalid")
    equal(
        doc["payload_semantics"],
        "effective-kernel-payload-divided-by-metal-gpu-time",
        "metadata-invalid",
    )
    equal(doc["copy_payload_semantics"], "aggregate-read-plus-write", "metadata-invalid")
    if doc["execution_time_sec"] is not None:
        elapsed_host = _finite_number(doc["execution_time_sec"], "execution-time-invalid")
        require(elapsed_host >= 0.0, "execution-time-invalid")

    run_status = doc["status"]
    require(run_status in VALID_GPU_RUN_STATUSES, "run-status")
    require(isinstance(doc["reason_code"], str) and len(doc["reason_code"]) > 0, "run-status")
    require(type(doc["interruption_requested"]) is bool, "interruption-flag")

    _check_methodology(doc["methodology"])
    cfg = _check_configuration(doc["configuration"])
    backend_info = _check_backend(doc["backend"], cfg, doc["component_identities"])
    _check_environment(doc["environment"], backend_info["init_status"])
    mb_info = _check_memory_budget(doc["memory_budget"], cfg["buffer_size_bytes"], backend_info)

    work_plans_raw = doc["work_plans"]
    require(isinstance(work_plans_raw, list) and len(work_plans_raw) == 3, "work-plan-invalid")
    plan_summaries = {}
    for idx, op in enumerate(OPERATIONS):
        plan_summaries[op] = _check_work_plan(work_plans_raw[idx], op, cfg, backend_info)

    oracle_cache = {}
    levels = []
    any_calibration = _check_calibration_attempts(
        doc["excluded_calibration_attempts"],
        cfg,
        backend_info,
        plan_summaries,
        work_plans_raw,
        run_status,
        oracle_cache,
        budget,
        levels,
    )

    measurements = doc["measurements"]
    loop_records = doc["loop_records"]
    require(isinstance(measurements, list), "measurement-invalid")
    require(isinstance(loop_records, list), "loop-record-invalid")
    if len(measurements) > 100_000:
        raise Rejected("unsupported-measurement-limit", True)

    # The producer publishes the loop schedule only for a run whose resource
    # allocation succeeded. A run that ended earlier (for example an
    # unsupported or failed backend, a buffer above the device limit, a
    # rejected memory budget, a failed allocation,
    # planned-measurement-count-overflow, or a runner exception before
    # allocation) carries no loop records and no measurement rows.
    schedule_materialized = backend_info["alloc_status"] == "success"
    planned_loops = cfg["loop_count"]
    expected_planned_measurements = planned_loops * 3 if schedule_materialized else 0
    equal(len(measurements), expected_planned_measurements, "measurement-count-mismatch")
    equal(
        len(loop_records),
        planned_loops if schedule_materialized else 0,
        "loop-record-count-mismatch",
    )

    seen_non_measured = False
    attempted_count = 0
    terminal_count = 0
    completed_count = 0
    validated_count = 0
    op_values = {op: [] for op in OPERATIONS}
    env_snapshots = [doc["environment"]["start"], doc["environment"]["end"]]

    for m_idx, m in enumerate(measurements):
        require(isinstance(m, dict) and set(m.keys()) == EXPECTED_MEASUREMENT_KEYS, "measurement-invalid")
        status = m["status"]
        require(status in VALID_GPU_MEASUREMENT_STATUSES, "measurement-status-invalid")
        require(isinstance(m["reason_code"], str) and len(m["reason_code"]) > 0, "measurement-invalid")
        equal(m["units"], "GB/s", "measurement-invalid")

        loop_idx = integer(m["loop_index"], maximum=INT32_MAX)
        pos = integer(m["operation_order_position"], maximum=2)
        equal(loop_idx, m_idx // 3, "measurement-order-mismatch")
        equal(pos, m_idx % 3, "measurement-order-mismatch")
        expected_op = OPERATIONS[(loop_idx + pos) % 3]
        equal(m["operation"], expected_op, "latin-square-order-mismatch")

        op_idx = OPERATION_INDEX[expected_op]
        equal(m["work_plan"], work_plans_raw[op_idx], "measurement-work-plan-mismatch")
        plan_summary = plan_summaries[expected_op]
        if plan_summary is not None:
            expected_wp_policy = (
                "explicit-fixed-work"
                if cfg["iterations"] is not None
                else "automatic-frozen-work"
            )
        else:
            expected_wp_policy = "not-resolved"
        equal(m["work_policy"], expected_wp_policy, "measurement-work-policy-mismatch")

        attempted = m["warmup"]["status"] != "not-run"
        if seen_non_measured:
            require(not attempted, "invalid-execution-prefix")
        if not attempted or status != "measured":
            seen_non_measured = True

        if attempted:
            attempted_count += 1
        if status != "not-run":
            terminal_count += 1
        timed_completed = (
            m["timed"]["status"] == "success"
            and m["timed"]["command_buffer_status"] == "completed"
            and m["validation"]["validation_status"] != "not-run"
        )
        if timed_completed:
            completed_count += 1
        if status == "measured":
            validated_count += 1

        if status in ("not-run", "interrupted"):
            equal(m["warmup"]["status"], "not-run", "measurement-status-mismatch")
            equal(m["precondition"]["status"], "not-run", "measurement-status-mismatch")
            equal(m["timed"]["status"], "not-run", "measurement-status-mismatch")
            equal(m["timed"]["command_buffer_status"], "not-run", "measurement-status-mismatch")
            equal(m["validation"]["status"], "not-run", "measurement-status-mismatch")
            equal(m["validation"]["command_buffer_status"], "not-run", "measurement-status-mismatch")
            equal(m["validation"]["validation_status"], "not-run", "measurement-status-mismatch")
            equal(m["duration_quality"], "not-run", "duration-quality-mismatch")

        _verify_attempt_phases(
            op=expected_op,
            plan_summary=plan_summary,
            warmup=m["warmup"],
            precondition=m["precondition"],
            timed=m["timed"],
            validation=m["validation"],
            duration_quality=m["duration_quality"],
            is_measured=(status == "measured"),
            oracle_cache=oracle_cache,
            budget=budget,
            levels=levels,
        )

        if status == "measured":
            bw = _finite_number(m["value_gb_s"], "measurement-value-invalid")
            require(bw > 0.0, "measurement-value-invalid")
            expected_bw = (
                float(plan_summary["exact_payload_bytes"])
                / float(m["timed"]["gpu_elapsed_seconds"])
                / 1e9
            )
            close(bw, expected_bw, "rate-mismatch")
            op_values[expected_op].append(bw)
        else:
            require(m["value_gb_s"] is None, "measurement-value-invalid")

        _check_env_snapshot(m["environment_before"])
        _check_env_snapshot(m["environment_after"])
        env_snapshots.append(m["environment_before"])
        env_snapshots.append(m["environment_after"])

        res = m["resources"]
        require(
            isinstance(res, dict) and set(res.keys()) == {"buffer_a", "buffer_b", "status_buffer"},
            "resource-evidence-invalid",
        )
        for rk in ("buffer_a", "buffer_b", "status_buffer"):
            equal(res[rk], backend_info["allocation"][rk], "resource-evidence-invalid")
        equal(m["kernel_revision"], backend_info["compilation"]["kernel_revision"], "component-mismatch")
        equal(m["kernel_source_sha256"], backend_info["compilation"]["kernel_source_sha256"], "component-mismatch")
        equal(m["msl_language_version"], backend_info["compilation"]["msl_language_version"], "component-mismatch")

    attempted_loops = 0
    completed_loops = 0
    for loop_idx, rec in enumerate(loop_records):
        require(isinstance(rec, dict) and set(rec.keys()) == EXPECTED_LOOP_RECORD_KEYS, "loop-record-invalid")
        equal(rec["loop_index"], loop_idx, "loop-record-invalid")
        expected_planned = [OPERATIONS[(loop_idx + p) % 3] for p in range(3)]
        equal(rec["planned_order"], expected_planned, "latin-square-order-mismatch")
        slice_rows = measurements[loop_idx * 3 : (loop_idx + 1) * 3]
        expected_realized = [
            row["operation"] for row in slice_rows if row["warmup"]["status"] != "not-run"
        ]
        equal(rec["realized_order"], expected_realized, "realized-order-mismatch")
        equal(rec["measurements"], slice_rows, "loop-measurements-mismatch")
        if expected_realized:
            attempted_loops += 1
        if all(row["status"] == "measured" for row in slice_rows):
            completed_loops += 1

    counters = doc["counters"]
    require(isinstance(counters, dict) and set(counters.keys()) == EXPECTED_COUNTER_KEYS, "counter-mismatch")
    equal(counters["planned_loops"], planned_loops, "counter-mismatch")
    equal(counters["attempted_loops"], attempted_loops, "counter-mismatch")
    equal(counters["completed_loops"], completed_loops, "counter-mismatch")
    equal(counters["planned_measurements"], expected_planned_measurements, "counter-mismatch")
    equal(counters["attempted_measurements"], attempted_count, "counter-mismatch")
    equal(counters["terminal_measurements"], terminal_count, "counter-mismatch")
    equal(counters["completed_measurements"], completed_count, "counter-mismatch")
    equal(counters["validated_measurements"], validated_count, "counter-mismatch")

    aggregates = doc["aggregates"]
    require(isinstance(aggregates, dict) and set(aggregates.keys()) == set(OPERATIONS), "aggregate-invalid")
    expected_warnings = []
    for op in OPERATIONS:
        agg = aggregates[op]
        require(isinstance(agg, dict) and set(agg.keys()) == EXPECTED_AGGREGATE_KEYS, "aggregate-invalid")
        equal(agg["operation"], op, "aggregate-invalid")
        vals = op_values[op]
        n = len(vals)
        equal(integer(agg["sample_count"]), n, "aggregate-count-mismatch")
        require(
            isinstance(agg["values_gb_s"], list) and len(agg["values_gb_s"]) == n,
            "aggregate-values-mismatch",
        )
        for gv, ev in zip(agg["values_gb_s"], vals):
            close(gv, ev, "aggregate-values-mismatch")

        exp_agg_status = "unavailable" if n == 0 else ("complete" if n == planned_loops else "partial")
        equal(agg["status"], exp_agg_status, "aggregate-status-mismatch")
        equal(
            agg["headline_semantics"],
            "median-p50" if n > 1 else "single-measurement",
            "aggregate-headline-mismatch",
        )
        exp_stats = compute_statistics(vals)
        _check_gpu_statistics_block(agg["statistics"], exp_stats)
        if exp_stats is None:
            require(agg["headline_gb_s"] is None, "aggregate-headline-mismatch")
            equal(agg["stability_quality"], "insufficient-samples", "aggregate-quality-mismatch")
        else:
            exp_headline = vals[0] if n == 1 else exp_stats["median"]
            close(agg["headline_gb_s"], exp_headline, "aggregate-headline-mismatch")
            cv = exp_stats["coefficient_of_variation_pct"]
            if n < 3:
                exp_stab = "insufficient-samples"
            elif cv is not None and cv > GPU_CV_WARNING_THRESHOLD_PCT:
                exp_stab = "noisy"
                expected_warnings.append(f"{op}-high-cv")
            else:
                exp_stab = "stable"
            equal(agg["stability_quality"], exp_stab, "aggregate-quality-mismatch")
        close(agg["cv_warning_threshold_pct"], GPU_CV_WARNING_THRESHOLD_PCT, "aggregate-invalid")

    any_valid_plan = any(plan_summaries[op] is not None for op in OPERATIONS)
    all_valid_plans = all(plan_summaries[op] is not None for op in OPERATIONS)
    if (
        backend_info["alloc_status"] == "success"
        or mb_info["valid"]
        or any_calibration
        or any_valid_plan
        or attempted_count > 0
        or run_status in ("complete", "partial", "interrupted")
    ):
        require(backend_info["init_status"] == "success", "backend-invalid")
    if (
        any_calibration
        or any_valid_plan
        or attempted_count > 0
        or run_status in ("complete", "partial", "interrupted")
    ):
        require(mb_info["valid"] is True, "memory-budget-invalid")
        require(backend_info["alloc_status"] == "success", "allocation-invalid")
    if (
        attempted_count > 0
        or run_status in ("complete", "partial")
        or doc["results_complete"] is True
    ):
        require(all_valid_plans, "work-plan-invalid")

    all_validated = expected_planned_measurements > 0 and validated_count == expected_planned_measurements
    if run_status == "complete":
        require(all_validated and not doc["interruption_requested"], "run-status-mismatch")
        equal(doc["reason_code"], "complete", "run-status-mismatch")
    elif run_status == "partial":
        require(
            0 < attempted_count and not all_validated and not doc["interruption_requested"],
            "run-status-mismatch",
        )
        equal(doc["reason_code"], "partial-results", "run-status-mismatch")
    elif run_status == "interrupted":
        require(doc["interruption_requested"] and not all_validated, "run-status-mismatch")
        equal(doc["reason_code"], "interruption-requested", "run-status-mismatch")
        require(not any(m["status"] == "not-run" for m in measurements), "run-status-mismatch")
        require(all(m["status"] in ("measured", "interrupted") for m in measurements), "run-status-mismatch")
    elif run_status in ("not-started", "unsupported"):
        require(attempted_count == 0, "run-status-mismatch")

    if any(m["status"] in ("invalid", "failed") for m in measurements):
        require(run_status == "failed", "run-status-mismatch")
    if any(m["status"] == "interrupted" for m in measurements):
        require(doc["interruption_requested"], "interruption-flag")

    results_complete = all_validated and not doc["interruption_requested"]
    equal(doc["results_complete"], results_complete, "results-complete-mismatch")

    _check_gpu_checkpoint_bounds(doc, cfg, completed_loops)

    checkpoint_failed = doc["checkpoint_lifecycle"]["checkpoint_failed"]
    accepted_run = run_status == "complete" and results_complete and not checkpoint_failed
    equal(doc["run_accepted"], accepted_run, "run-acceptance-mismatch")

    balance_complete = all_validated and (completed_loops % 3 == 0)
    equal(doc["operation_order_balance_complete"], balance_complete, "order-balance-mismatch")

    if results_complete and not balance_complete:
        expected_warnings.append("operation-order-not-balanced")
    if any(_env_snapshot_non_nominal(s) for s in env_snapshots):
        expected_warnings.append("environment-not-nominal")
    if backend_info["allocation"]["exceeds_recommended_working_set"]:
        expected_warnings.append("recommended-working-set-exceeded")

    qw = doc["quality_warnings"]
    require(
        isinstance(qw, list) and all(isinstance(w, str) and len(w) > 0 for w in qw),
        "quality-warnings-invalid",
    )
    require(len(qw) == len(set(qw)), "quality-warnings-invalid")
    require(set(qw) == set(expected_warnings), "quality-warnings-invalid")

    if require_gpu_timing and ("gpu-timestamps" not in levels or any(lvl != "gpu-timestamps" for lvl in levels)):
        raise Rejected("unsupported-missing-gpu-timing", True)

    if binary_digest is None and binary is not None:
        binary_digest = hash_binary(binary)
    build_level = check_manifest(doc["build_manifest"], binary_digest=binary_digest)

    return dict(
        artifact_consistent=True,
        run_accepted=accepted_run,
        reason_code="valid" if accepted_run else "run-not-accepted",
        artifact_kind=MODE_NAME,
        checks=dict(
            checksum="independent-oracle",
            timing="gpu-timestamps" if "gpu-timestamps" in levels else "unavailable",
            build=build_level,
        ),
        oracle_work_used=work_before - budget.remaining,
    )


def _extra_args(parser):
    parser.add_argument(
        "--require-gpu-timing",
        action="store_true",
        help="Require Metal GPU command-buffer timestamps for completed measurements and calibrations",
    )
    parser.add_argument(
        "--max-work",
        type=int,
        default=DEFAULT_MAX_WORK,
        help=f"Maximum independent oracle pass budget (default: {DEFAULT_MAX_WORK})",
    )


def _verify_cli(doc, args):
    if args.max_work < 1:
        raise Rejected("invalid-input")
    return verify(
        doc,
        binary=args.binary,
        require_gpu_timing=args.require_gpu_timing,
        max_work=args.max_work,
    )


def main():
    return run_verifier_cli(
        _verify_cli,
        "Verify standalone GPU memory bandwidth schema-2 JSON results independently.",
        extra_args_fn=_extra_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
