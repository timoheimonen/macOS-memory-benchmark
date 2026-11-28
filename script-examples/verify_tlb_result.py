#!/usr/bin/env python3
"""Verify one standalone analyze-TLB schema-5 artifact or schema-1 sweep envelope
independently of the C++ producer.

Usage:
  python3 script-examples/verify_tlb_result.py result.json [--binary memory_benchmark] [--require-raw-timing] [--max-work N]
Exit 0: consistent accepted artifact; 1: inconsistent or unaccepted; 2: unsupported.
"""

import hashlib
import math
import sys

from cpu_verify_common import (
    MAX_SAFE_INT,
    U32,
    U64,
    Budget,
    Rejected,
    check_buffer_evidence,
    check_checkpoint_lifecycle,
    check_environment,
    check_manifest,
    check_memory_budget_block,
    check_resolved_sources,
    close,
    enforce_require_raw_timing,
    equal,
    fisher_yates_rejection_shuffle,
    hash_binary,
    integer,
    require,
    run_verifier_cli,
    splitmix64_bounded_draw,
    splitmix64_mix,
    verify_cpu_raw_timing,
    verify_sweep_envelope,
)

SCHEMA_VERSION = 5
MODE_NAME = "analyze_tlb"
METHODOLOGY_VERSION = "tlb-analysis-v5-arm64-paired-seeded-audited"
DEFAULT_TLB_MAX_WORK = 20_000_000

EXPECTED_COMPONENTS = {
    "version": "tlb-analysis-components-v5",
    "work_plan_version": "tlb-analysis-work-plan-v5",
    "chain_generator_version": "splitmix64-fisher-yates-rejection-v1",
    "chain_version": "tlb-chain-v5",
    "run_policy_version": "bounded-pass-snapshots-v1",
}

EXPECTED_RESOLVED_SOURCE_TOKENS = {
    "tlb_density": ("explicit", "default", "sweep"),
    "latency_stride_bytes": ("explicit", "default", "sweep"),
    "latency_chain_mode": ("explicit", "default", "sweep"),
    "seed": ("explicit", "generated"),
}

TLB_FLAG_MAP = {
    "tlb_density": ("-D", "--tlb-density"),
    "latency_stride_bytes": ("-s", "--latency-stride-bytes"),
    "latency_chain_mode": ("-m", "--latency-chain-mode"),
    "seed": ("--seed",),
}

EXPECTED_INTERPRETATION = {
    "dram_residency": "unverified",
    "cache_residency": "unverified",
    "non_cacheable_requested": False,
    "latency_interpretation": (
        "cache-hot pointer-chain timings; virtual locality is not the active data footprint; "
        "values are not direct DRAM latency"
    ),
    "chain_mode_comparability": (
        "compare only results with identical effective chain mode; increasing-page modes are order/prefetch-sensitive"
    ),
    "comparability_requires": [
        "same-methodology-version",
        "same-effective-chain-mode",
        "same-tlb-density-and-stride",
        "same-software-version",
        "sufficiently-similar-hardware",
        "sufficiently-similar-thermal-and-power-state",
    ],
}

ALLOWED_QUALITY_WARNINGS = frozenset({
    "environment-not-nominal",
    "main-thread-qos-not-applied",
    "mlock-failed",
})

PASS_IDS = {
    "base": 0,
    "refinement": 1,
    "validation": 2,
    "large-locality": 3,
}
PASS_NAMES = ("base", "refinement", "validation", "large-locality")

SPREAD_SALT = 0x535052454144
PACKED_SALT = 0x5041434B4544
OFFSET_SALT = 0x4F464653455453
TRAVERSAL_SALT = 0x5452415645525345
L2_BOOTSTRAP_SALT = 0x94D049BB133111EB
VALIDATION_BOOTSTRAP_SALT = 0xD1B54A32D192ED03
PERSISTENCE_STEP_SALT = 0x9E3779B97F4A7C15

BYTES_PER_KB = 1024
BYTES_PER_MB = 1024 * 1024
CACHE_LINE_BYTES = 64
SWEEP_MIN_LOCALITY_BYTES = 16 * BYTES_PER_KB
SWEEP_MAX_LOCALITY_BYTES = 256 * BYTES_PER_MB
REFINEMENT_SUBDIVISIONS = 8
LARGE_LOCALITY_BYTES = 512 * BYTES_PER_MB
LARGE_LOCALITY_MIN_BUFFER_MB = 512

LOW_CANONICAL_LOCALITIES = (
    16 * BYTES_PER_KB,
    64 * BYTES_PER_KB,
    128 * BYTES_PER_KB,
    256 * BYTES_PER_KB,
    512 * BYTES_PER_KB,
    1 * BYTES_PER_MB,
    2 * BYTES_PER_MB,
    4 * BYTES_PER_MB,
    8 * BYTES_PER_MB,
    12 * BYTES_PER_MB,
    16 * BYTES_PER_MB,
    32 * BYTES_PER_MB,
    64 * BYTES_PER_MB,
    128 * BYTES_PER_MB,
    256 * BYTES_PER_MB,
)

HIGH_CANONICAL_LOCALITIES = (
    16 * BYTES_PER_KB,
    32 * BYTES_PER_KB,
    64 * BYTES_PER_KB,
    96 * BYTES_PER_KB,
    128 * BYTES_PER_KB,
    192 * BYTES_PER_KB,
    256 * BYTES_PER_KB,
    384 * BYTES_PER_KB,
    512 * BYTES_PER_KB,
    768 * BYTES_PER_KB,
    1 * BYTES_PER_MB,
    1536 * BYTES_PER_KB,
    2 * BYTES_PER_MB,
    3 * BYTES_PER_MB,
    4 * BYTES_PER_MB,
    6 * BYTES_PER_MB,
    8 * BYTES_PER_MB,
    10 * BYTES_PER_MB,
    12 * BYTES_PER_MB,
    14 * BYTES_PER_MB,
    16 * BYTES_PER_MB,
    24 * BYTES_PER_MB,
    32 * BYTES_PER_MB,
    48 * BYTES_PER_MB,
    64 * BYTES_PER_MB,
    96 * BYTES_PER_MB,
    128 * BYTES_PER_MB,
    192 * BYTES_PER_MB,
    256 * BYTES_PER_MB,
)

RUNTIME_PROFILES = {
    "low": {
        "name": "quick",
        "min_rounds": 7,
        "max_rounds": 12,
        "target_measurement_ns": 5 * 1000 * 1000,
        "minimum_chain_cycles": 8,
        "maximum_accesses": 1 * 1000 * 1000,
        "ci_width_target_ns": 0.50,
        "convergence_bootstrap_resamples": 400,
        "refinement_enabled": False,
    },
    "medium": {
        "name": "standard",
        "min_rounds": 10,
        "max_rounds": 20,
        "target_measurement_ns": 10 * 1000 * 1000,
        "minimum_chain_cycles": 16,
        "maximum_accesses": 2 * 1000 * 1000,
        "ci_width_target_ns": 0.30,
        "convergence_bootstrap_resamples": 600,
        "refinement_enabled": True,
    },
    "high": {
        "name": "exhaustive",
        "min_rounds": 15,
        "max_rounds": 30,
        "target_measurement_ns": 20 * 1000 * 1000,
        "minimum_chain_cycles": 32,
        "maximum_accesses": 5 * 1000 * 1000,
        "ci_width_target_ns": 0.15,
        "convergence_bootstrap_resamples": 1000,
        "refinement_enabled": True,
    },
}

BOOTSTRAP_RESAMPLES = 2000
ROBUST_MIN_EFFECT_NS = 0.5
ROBUST_MIN_NOISE_FLOOR_NS = 0.1
ROBUST_NOISE_MULTIPLIER = 1.5
ROBUST_PERSISTENCE_POINTS = 2
ROBUST_MIN_PAIRED_SAMPLES = 7
HEURISTIC_REL_THRESHOLD = 0.10
HEURISTIC_ABS_THRESHOLD_NS = 2.0
HEURISTIC_PERSISTENCE_WINDOW = 3
HEURISTIC_PERSISTENCE_MAJORITY = 2
HEURISTIC_LAST_POINT_STEP_NS = 8.0
HEURISTIC_LAST_POINT_STEP_PCT = 0.25
PRIVATE_CACHE_MIN_BYTES = 512 * BYTES_PER_KB
STRONG_PRIVATE_CACHE_MIN_BYTES = 768 * BYTES_PER_KB
PRIVATE_CACHE_MAX_BYTES = 2 * BYTES_PER_MB
PILOT_ACCESS_FLOOR = 4096
PILOT_MIN_CYCLES = 2


def normalize_tlb_chain_mode(token):
    """Normalize allowed TLB chain-mode strings (rejecting global-random)."""
    require(isinstance(token, str) and len(token) > 0, "chain-mode-invalid")
    norm = token.replace("-", "_").replace(" ", "_").lower()
    mapping = {
        "auto": "auto",
        "random_box": "random-box",
        "random_in_box_random_box": "random-box",
        "same_random_in_box": "same-random-in-box",
        "same_random_in_box_increasing_box": "same-random-in-box",
        "diff_random_in_box": "diff-random-in-box",
        "diff_random_in_box_increasing_box": "diff-random-in-box",
    }
    require(norm in mapping, "chain-mode-invalid")
    return mapping[norm]


def expected_traversal_policy(effective_chain_mode):
    if effective_chain_mode == "same-random-in-box":
        return "increasing-pages-shared-offset"
    if effective_chain_mode == "diff-random-in-box":
        return "increasing-pages-random-offsets"
    if effective_chain_mode == "random-box":
        return "random-pages-random-offsets"
    raise Rejected("chain-mode-invalid")


def derive_tlb_measurement_seed(base_seed, pass_id, round_index, point_index):
    """Match C++ derive_tlb_measurement_seed(base_seed, pass, round_index, point_index)."""
    v = splitmix64_mix((base_seed ^ pass_id) & U64)
    v = splitmix64_mix((v ^ round_index) & U64)
    return splitmix64_mix((v ^ point_index) & U64)


def derive_tlb_chain_layout_seed(task_seed, layout):
    """Match C++ derive_tlb_chain_layout_seed(task_seed, layout)."""
    salt = SPREAD_SALT if layout == "spread" else PACKED_SALT
    return splitmix64_mix((task_seed ^ salt) & U64)


def calculate_effective_spacing(requested_stride_bytes):
    minimum_spacing = max(requested_stride_bytes, CACHE_LINE_BYTES)
    return ((minimum_spacing + CACHE_LINE_BYTES - 1) // CACHE_LINE_BYTES) * CACHE_LINE_BYTES


def reconstruct_tlb_chain(
    layout_seed,
    requested_pages,
    page_size_bytes,
    requested_stride_bytes,
    layout,
    traversal_policy,
    budget=None,
):
    """Reconstruct physical-offset LE uint64_t permutation SHA-256 and geometry."""
    require(requested_pages >= 1, "chain-geometry-invalid")
    require(
        page_size_bytes >= CACHE_LINE_BYTES and (page_size_bytes % CACHE_LINE_BYTES) == 0,
        "chain-geometry-invalid",
    )
    require(
        requested_stride_bytes >= 8
        and (requested_stride_bytes % 8) == 0
        and requested_stride_bytes <= page_size_bytes,
        "chain-geometry-invalid",
    )
    require(layout in ("spread", "packed"), "chain-geometry-invalid")
    require(
        traversal_policy
        in (
            "random-pages-random-offsets",
            "increasing-pages-shared-offset",
            "increasing-pages-random-offsets",
        ),
        "chain-geometry-invalid",
    )

    # Charge work budget BEFORE allocating chain arrays to prevent OOM on forged counts.
    if budget is not None:
        budget(requested_pages)

    spread_spacing_bytes = calculate_effective_spacing(requested_stride_bytes)
    effective_spacing_bytes = CACHE_LINE_BYTES if layout == "packed" else spread_spacing_bytes

    offset_state = splitmix64_mix((layout_seed ^ OFFSET_SALT) & U64)
    if layout == "spread":
        slot_count = 1 + (page_size_bytes - CACHE_LINE_BYTES) // effective_spacing_bytes
        if traversal_policy == "increasing-pages-shared-offset":
            shared_slot, offset_state = splitmix64_bounded_draw(offset_state, slot_count, budget)
            physical_offsets = [
                p * page_size_bytes + shared_slot * effective_spacing_bytes
                for p in range(requested_pages)
            ]
        else:
            physical_offsets = []
            for p in range(requested_pages):
                slot, offset_state = splitmix64_bounded_draw(offset_state, slot_count, budget)
                physical_offsets.append(p * page_size_bytes + slot * effective_spacing_bytes)
        actual_pages = requested_pages
        pointers_per_page_max = 1
        byte_span = (physical_offsets[-1] - physical_offsets[0]) + 8
    else:
        physical_offsets = [i * effective_spacing_bytes for i in range(requested_pages)]
        last_offset = physical_offsets[-1]
        actual_pages = (last_offset // page_size_bytes) + 1
        pointers_per_page_max = min(requested_pages, page_size_bytes // CACHE_LINE_BYTES)
        byte_span = last_offset + 8

    traversal = list(range(requested_pages))
    if traversal_policy == "random-pages-random-offsets":
        traversal_state = splitmix64_mix((layout_seed ^ TRAVERSAL_SALT) & U64)
        fisher_yates_rejection_shuffle(traversal, traversal_state, budget)

    h = hashlib.sha256()
    for i in range(0, requested_pages, 4096):
        h.update(
            b"".join(
                physical_offsets[idx].to_bytes(8, "little") for idx in traversal[i : i + 4096]
            )
        )

    return {
        "effective_node_spacing_bytes": effective_spacing_bytes,
        "actual_pages": actual_pages,
        "pointer_nodes": requested_pages,
        "unique_cache_lines": requested_pages,
        "pointers_per_page_max": pointers_per_page_max,
        "byte_span": byte_span,
        "chain_permutation_sha256": h.hexdigest(),
    }


def _align_up(value, alignment):
    if alignment == 0:
        return value
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def build_tlb_base_sweep_plan(stride_bytes, page_size_bytes, density):
    """Match C++ build_tlb_base_sweep_plan(stride_bytes, page_size_bytes, density)."""
    min_loc = _align_up(max(SWEEP_MIN_LOCALITY_BYTES, 2 * stride_bytes), page_size_bytes)
    canonical = HIGH_CANONICAL_LOCALITIES if density == "high" else LOW_CANONICAL_LOCALITIES
    localities = [min_loc]
    for c in canonical:
        if min_loc <= c <= SWEEP_MAX_LOCALITY_BYTES:
            aligned = _align_up(c, page_size_bytes)
            if aligned <= SWEEP_MAX_LOCALITY_BYTES:
                localities.append(aligned)
    localities = sorted(set(localities))
    return [
        {
            "point_index": idx,
            "locality_bytes": loc,
            "requested_pages": loc // page_size_bytes,
            "effective_pages": loc // page_size_bytes,
            "stride_bytes": stride_bytes,
            "refinement_source": "base",
            "bracket_lower_bytes": loc,
            "bracket_upper_bytes": loc,
        }
        for idx, loc in enumerate(localities)
    ]


def build_tlb_refinement_points(localities_bytes, boundary_index, min_locality, max_locality, page_size_bytes):
    if not localities_bytes or boundary_index >= len(localities_bytes) or page_size_bytes == 0:
        return []
    boundary = localities_bytes[boundary_index]
    lower = localities_bytes[boundary_index - 1] if boundary_index > 0 else min_locality
    upper = (
        localities_bytes[boundary_index + 1]
        if boundary_index + 1 < len(localities_bytes)
        else min(max_locality, boundary * 2)
    )
    if upper <= lower:
        return []
    existing = set(localities_bytes)
    points = []
    for step in range(1, REFINEMENT_SUBDIVISIONS):
        cand = lower + ((upper - lower) * step) // REFINEMENT_SUBDIVISIONS
        cand -= cand % page_size_bytes
        if lower < cand < upper and min_locality <= cand <= max_locality and cand not in existing:
            points.append(cand)
    return sorted(set(points))


def build_tlb_refinement_plan(
    localities_bytes,
    targets,
    stride_bytes,
    page_size_bytes,
    min_locality,
    max_locality,
    first_point_index,
):
    by_locality = {}
    for boundary_index, source in targets:
        if boundary_index >= len(localities_bytes):
            continue
        lower = localities_bytes[boundary_index - 1] if boundary_index > 0 else min_locality
        upper = (
            localities_bytes[boundary_index + 1]
            if boundary_index + 1 < len(localities_bytes)
            else min(max_locality, localities_bytes[boundary_index] * 2)
        )
        for loc in build_tlb_refinement_points(
            localities_bytes, boundary_index, min_locality, max_locality, page_size_bytes
        ):
            if loc not in by_locality:
                by_locality[loc] = {
                    "locality_bytes": loc,
                    "requested_pages": loc // page_size_bytes,
                    "effective_pages": loc // page_size_bytes,
                    "stride_bytes": stride_bytes,
                    "refinement_source": source,
                    "bracket_lower_bytes": lower,
                    "bracket_upper_bytes": upper,
                }
            else:
                entry = by_locality[loc]
                existing_src = entry["refinement_source"]
                if source and existing_src != source:
                    entry["refinement_source"] = f"{existing_src}+{source}" if existing_src else source
                entry["bracket_lower_bytes"] = min(entry["bracket_lower_bytes"], lower)
                entry["bracket_upper_bytes"] = max(entry["bracket_upper_bytes"], upper)
    points = []
    for i, loc in enumerate(sorted(by_locality)):
        pt = dict(by_locality[loc])
        pt["point_index"] = first_point_index + i
        points.append(pt)
    return points


def build_tlb_validation_plan(
    localities_bytes,
    l1_discovery,
    l2_discovery,
    stride_bytes,
    page_size_bytes,
    first_point_index,
):
    indices = []
    if localities_bytes:
        for det in (l1_discovery, l2_discovery):
            for cand in det["candidates"]:
                if not cand["discovery"]["passed"] or cand["boundary_index"] == 0:
                    continue
                first = cand["boundary_index"] - 1
                last = min(cand["boundary_index"] + 2, len(localities_bytes) - 1)
                indices.extend(range(first, last + 1))
    indices = sorted(set(indices))
    points = []
    for i, idx in enumerate(indices):
        loc = localities_bytes[idx]
        points.append(
            {
                "point_index": first_point_index + i,
                "locality_bytes": loc,
                "requested_pages": loc // page_size_bytes,
                "effective_pages": loc // page_size_bytes,
                "stride_bytes": stride_bytes,
                "refinement_source": "validation",
                "bracket_lower_bytes": localities_bytes[idx - 1] if idx > 0 else loc,
                "bracket_upper_bytes": loc,
            }
        )
    return points


def build_tlb_measurement_schedule(points, round_count, base_seed, pass_id):
    """Match C++ build_tlb_measurement_schedule(points, round_count, base_seed, pass)."""
    if not points or round_count == 0:
        return []
    n = len(points)
    seeded_order = list(range(n))
    order_state = derive_tlb_measurement_seed(base_seed, pass_id, 0, n)
    fisher_yates_rejection_shuffle(seeded_order, order_state)
    schedule = []
    for round_index in range(round_count):
        for order_index in range(n):
            rotated = (order_index + round_index) % n
            local_idx = seeded_order[rotated]
            pt = points[local_idx]
            pt_idx = pt["point_index"]
            schedule.append(
                {
                    "pass_id": pass_id,
                    "point_index": pt_idx,
                    "locality_bytes": pt["locality_bytes"],
                    "round_index": round_index,
                    "order_index": order_index,
                    "seed": derive_tlb_measurement_seed(base_seed, pass_id, round_index, pt_idx),
                    "pair_order": "spread-first" if ((round_index + order_index) % 2 == 0) else "packed-first",
                }
            )
    return schedule


def calculate_tlb_pilot_accesses(node_count):
    if node_count == 0:
        return 0
    min_cycles = node_count * PILOT_MIN_CYCLES
    target = max(PILOT_ACCESS_FLOOR, min_cycles)
    return ((target + node_count - 1) // node_count) * node_count


def calculate_tlb_calibrated_accesses(node_count, pilot_accesses, pilot_duration_ns, profile):
    if (
        node_count == 0
        or pilot_accesses == 0
        or not math.isfinite(pilot_duration_ns)
        or pilot_duration_ns <= 0.0
    ):
        return 0
    minimum_accesses = node_count * profile["minimum_chain_cycles"]
    ns_per_access = pilot_duration_ns / float(pilot_accesses)
    desired_double = float(profile["target_measurement_ns"]) / ns_per_access
    desired = math.ceil(desired_double)
    effective_max = max(profile["maximum_accesses"], minimum_accesses)
    clamped = max(minimum_accesses, min(effective_max, desired))
    rounded = ((clamped + node_count - 1) // node_count) * node_count
    return min(rounded, effective_max - (effective_max % node_count))


def _median(values):
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 0:
        return 0.5 * (s[mid - 1] + s[mid])
    return float(s[mid])


def _trunc_percentile(sorted_values, probability):
    """Exact match to C++ tlb_runtime_policy.cpp / tlb_boundary_detector.cpp percentile()."""
    if not sorted_values:
        return 0.0
    bounded = max(0.0, min(1.0, probability))
    idx = int(bounded * float(len(sorted_values) - 1))
    return float(sorted_values[idx])


def _bootstrap_median_interval(effects, seed, resamples=BOOTSTRAP_RESAMPLES):
    n = len(effects)
    if n == 0:
        return {"lower": 0.0, "upper": 0.0, "paired_sample_count": 0, "bootstrap_resamples": resamples}
    rng_state = seed & U64
    medians = []
    for _ in range(resamples):
        sample = []
        for _ in range(n):
            idx, rng_state = splitmix64_bounded_draw(rng_state, n)
            sample.append(effects[idx])
        medians.append(_median(sample))
    medians.sort()
    return {
        "lower": _trunc_percentile(medians, 0.025),
        "upper": _trunc_percentile(medians, 0.975),
        "paired_sample_count": n,
        "bootstrap_resamples": resamples,
    }


def evaluate_tlb_convergence(samples_by_point, profile, bootstrap_seed):
    if not samples_by_point:
        return False
    min_rounds = profile["min_rounds"]
    resamples = profile["convergence_bootstrap_resamples"]
    target_width = profile["ci_width_target_ns"]
    for idx, samples in enumerate(samples_by_point):
        if len(samples) < min_rounds:
            return False
        interval = _bootstrap_median_interval(samples, (bootstrap_seed ^ idx) & U64, resamples=resamples)
        width = interval["upper"] - interval["lower"]
        if not math.isfinite(width) or width > target_width:
            return False
    return True


def _recency_weighted_average(values, start, end):
    if start >= end or end > len(values):
        return 0.0
    weighted_sum = 0.0
    weight_total = 0.0
    for j in range(start, end):
        w = float(j - start + 1)
        weighted_sum += values[j] * w
        weight_total += w
    return weighted_sum / weight_total if weight_total > 0.0 else 0.0


def _compute_quartiles(values):
    if len(values) < 4:
        return 0.0, 0.0
    s = sorted(values)
    n = len(s)
    return float(s[n // 4]), float(s[(3 * n) // 4])


def _average_baseline_q3(loop_latencies, start, end):
    if start >= end or end > len(loop_latencies):
        return 0.0
    return sum(_compute_quartiles(loop_latencies[j])[1] for j in range(start, end)) / float(end - start)


def _estimate_baseline_iqr_noise(loop_latencies, start, end):
    if end < start + 3 or end > len(loop_latencies):
        return 0.0
    iqrs = []
    for j in range(start, end):
        q1, q3 = _compute_quartiles(loop_latencies[j])
        if q3 > q1:
            iqrs.append(q3 - q1)
    return _median(iqrs) if iqrs else 0.0


def _classify_tlb_confidence(step_ns, step_percent, persistent_jump):
    strong_step = (step_ns >= 4.0) or (step_percent >= 0.15)
    if strong_step and persistent_jump:
        return "High"
    if strong_step or persistent_jump:
        return "Medium"
    return "Low"


def detect_tlb_boundary(locality_bytes, p50_latency_ns, segment_start_index, min_locality_bytes, loop_latencies):
    res = {"detected": False, "segment_start_index": segment_start_index}
    if len(locality_bytes) != len(p50_latency_ns) or len(p50_latency_ns) < 2 or segment_start_index >= len(p50_latency_ns) - 1:
        return res
    has_loop_data = loop_latencies is not None and len(loop_latencies) == len(p50_latency_ns)
    for i in range(segment_start_index + 1, len(p50_latency_ns)):
        baseline_ns = _recency_weighted_average(p50_latency_ns, segment_start_index, i)
        boundary_ns = p50_latency_ns[i]
        step_ns = boundary_ns - baseline_ns
        step_percent = (step_ns / baseline_ns) if baseline_ns > 0.0 else 0.0
        noise_boost = 0.0
        if has_loop_data and i > segment_start_index + 2:
            noise_boost = _estimate_baseline_iqr_noise(loop_latencies, segment_start_index, i)
        threshold_ns = max(HEURISTIC_ABS_THRESHOLD_NS, baseline_ns * HEURISTIC_REL_THRESHOLD, noise_boost)
        if step_ns < threshold_ns or locality_bytes[i] < min_locality_bytes:
            continue
        if has_loop_data:
            cand_q1, _ = _compute_quartiles(loop_latencies[i])
            base_q3 = _average_baseline_q3(loop_latencies, segment_start_index, i)
            if base_q3 > 0.0 and cand_q1 > 0.0 and base_q3 >= cand_q1:
                continue
        window_end = min(i + 1 + HEURISTIC_PERSISTENCE_WINDOW, len(p50_latency_ns))
        persistent_count = sum(
            1 for j in range(i + 1, window_end) if (p50_latency_ns[j] - baseline_ns) >= threshold_ns
        )
        persistent_jump = persistent_count >= HEURISTIC_PERSISTENCE_MAJORITY
        is_last = (i + 1) >= len(p50_latency_ns)
        strong_last = is_last and (
            step_ns >= HEURISTIC_LAST_POINT_STEP_NS or step_percent >= HEURISTIC_LAST_POINT_STEP_PCT
        )
        effective_persistent = persistent_jump or strong_last
        res.update(
            detected=True,
            boundary_index=i,
            boundary_locality_bytes=locality_bytes[i],
            baseline_ns=baseline_ns,
            boundary_latency_ns=boundary_ns,
            step_ns=step_ns,
            step_percent=step_percent,
            persistent_jump=effective_persistent,
            confidence=_classify_tlb_confidence(step_ns, step_percent, effective_persistent),
        )
        return res
    return res


def detect_l1_tlb_boundary(localities, p50_latencies, tlb_guard_bytes, private_cache_knee, loop_latencies):
    direct = detect_tlb_boundary(localities, p50_latencies, 0, tlb_guard_bytes, loop_latencies)
    if not private_cache_knee["detected"]:
        return direct
    if (
        direct["detected"]
        and direct["boundary_index"] == private_cache_knee["boundary_index"]
        and direct["boundary_locality_bytes"] == private_cache_knee["boundary_locality_bytes"]
    ):
        return direct
    if localities and private_cache_knee["boundary_index"] < len(localities) - 1:
        offset_boundary = detect_tlb_boundary(
            localities,
            p50_latencies,
            private_cache_knee["boundary_index"] + 1,
            tlb_guard_bytes,
            loop_latencies,
        )
        if offset_boundary["detected"]:
            return offset_boundary
    return direct


def detect_private_cache_knee(localities, p50_latencies, loop_latencies):
    boundary = detect_tlb_boundary(localities, p50_latencies, 0, PRIVATE_CACHE_MIN_BYTES, loop_latencies)
    if not boundary["detected"] or boundary["boundary_locality_bytes"] > PRIVATE_CACHE_MAX_BYTES:
        return {"detected": False}
    strong = boundary["boundary_locality_bytes"] >= STRONG_PRIVATE_CACHE_MIN_BYTES
    return {
        "detected": True,
        "boundary_index": boundary["boundary_index"],
        "boundary_locality_bytes": boundary["boundary_locality_bytes"],
        "boundary_locality_kb": boundary["boundary_locality_bytes"] // BYTES_PER_KB,
        "step_ns": boundary["step_ns"],
        "step_percent": boundary["step_percent"],
        "confidence": boundary["confidence"],
        "candidate_type": "strong_private_cache" if strong else "early_cache",
        "may_interfere_with_tlb": strong,
    }


def _build_delta_matrix(localities_bytes, records, included_passes):
    round_count = 0
    for rec in records:
        if rec["status"] == "measured" and rec["paired_control"]["available"] and rec["pass"] in included_passes:
            round_count = max(round_count, rec["round_index"] + 1)
    loc_to_col = {loc: idx for idx, loc in enumerate(localities_bytes)}
    matrix = [[math.nan] * len(localities_bytes) for _ in range(round_count)]
    for rec in records:
        if (
            rec["status"] != "measured"
            or not rec["paired_control"]["available"]
            or rec["pass"] not in included_passes
            or rec["round_index"] >= round_count
        ):
            continue
        col = loc_to_col.get(rec["locality_bytes"])
        if col is not None:
            matrix[rec["round_index"]][col] = float(rec["paired_control"]["translation_delta_ns"])
    return matrix


def _paired_point_effects(matrix, baseline_col, target_col):
    effects = []
    for row in matrix:
        if baseline_col >= len(row) or target_col >= len(row):
            continue
        b = row[baseline_col]
        t = row[target_col]
        if math.isfinite(b) and math.isfinite(t):
            effects.append(t - b)
    return effects


def _matrix_column_median(matrix, col):
    vals = [row[col] for row in matrix if col < len(row) and math.isfinite(row[col])]
    return _median(vals)


def _estimate_robust_noise_floor(matrix, segment_start_index, boundary_index):
    abs_effects = []
    for idx in range(segment_start_index + 1, boundary_index):
        for eff in _paired_point_effects(matrix, idx - 1, idx):
            abs_effects.append(abs(eff))
    return max(ROBUST_MIN_NOISE_FLOOR_NS, ROBUST_NOISE_MULTIPLIER * _median(abs_effects))


def _evaluate_robust_evidence(matrix, point_count, segment_start_index, boundary_index, bootstrap_seed):
    effects = _paired_point_effects(matrix, boundary_index - 1, boundary_index)
    effect_ns = _median(effects)
    ci = _bootstrap_median_interval(effects, bootstrap_seed)
    noise_floor = _estimate_robust_noise_floor(matrix, segment_start_index, boundary_index)
    available = len(effects) >= ROBUST_MIN_PAIRED_SAMPLES
    passed = False
    persistence_passed = 0
    reason = ""
    if not available:
        reason = "insufficient-paired-samples"
    elif effect_ns < ROBUST_MIN_EFFECT_NS:
        reason = "effect-below-minimum"
    elif ci["lower"] <= noise_floor:
        reason = "confidence-interval-overlaps-noise-floor"
    elif boundary_index + ROBUST_PERSISTENCE_POINTS >= point_count:
        reason = "insufficient-persistence-points"
    else:
        for offset in range(1, ROBUST_PERSISTENCE_POINTS + 1):
            p_effects = _paired_point_effects(matrix, boundary_index - 1, boundary_index + offset)
            if len(p_effects) < ROBUST_MIN_PAIRED_SAMPLES:
                continue
            p_ci = _bootstrap_median_interval(
                p_effects, (bootstrap_seed ^ ((PERSISTENCE_STEP_SALT * offset) & U64)) & U64
            )
            if _median(p_effects) >= ROBUST_MIN_EFFECT_NS and p_ci["lower"] > noise_floor:
                persistence_passed += 1
        if persistence_passed != ROBUST_PERSISTENCE_POINTS:
            reason = "persistence-not-confirmed"
        else:
            passed = True
    return {
        "available": available,
        "passed": passed,
        "effect_ns": effect_ns,
        "minimum_effect_ns": ROBUST_MIN_EFFECT_NS,
        "noise_floor_ns": noise_floor,
        "effect_ci_95_ns": ci,
        "persistence_points_passed": persistence_passed,
        "persistence_points_required": ROBUST_PERSISTENCE_POINTS,
        "rejection_reason": reason,
    }


def _empty_evidence(rejection_reason):
    return {
        "available": False,
        "passed": False,
        "effect_ns": 0.0,
        "minimum_effect_ns": 0.0,
        "noise_floor_ns": 0.0,
        "effect_ci_95_ns": {"lower": 0.0, "upper": 0.0, "paired_sample_count": 0, "bootstrap_resamples": 0},
        "persistence_points_passed": 0,
        "persistence_points_required": ROBUST_PERSISTENCE_POINTS,
        "rejection_reason": rejection_reason,
    }


def detect_tlb_boundary_robust(
    locality_bytes,
    discovery_matrix,
    validation_matrix,
    segment_start_index,
    min_locality_bytes,
    bootstrap_seed,
):
    """Match C++ detect_tlb_boundary_robust."""
    result = {
        "detected": False,
        "signal": "translation_delta_ns",
        "segment_start_index": segment_start_index,
        "candidates": [],
        "discovery": _empty_evidence(""),
        "validation": _empty_evidence(""),
    }
    if len(locality_bytes) < 2 or segment_start_index >= len(locality_bytes) - 1:
        return result

    selected_discovery_candidate = False
    for index in range(segment_start_index + 1, len(locality_bytes)):
        if locality_bytes[index] < min_locality_bytes:
            continue
        discovery = _evaluate_robust_evidence(
            discovery_matrix,
            len(locality_bytes),
            segment_start_index,
            index,
            (bootstrap_seed ^ index) & U64,
        )
        if discovery["effect_ns"] < ROBUST_MIN_EFFECT_NS:
            continue
        if validation_matrix is not None and discovery["passed"]:
            validation = _evaluate_robust_evidence(
                validation_matrix,
                len(locality_bytes),
                segment_start_index,
                index,
                (bootstrap_seed ^ VALIDATION_BOOTSTRAP_SALT ^ index) & U64,
            )
        elif discovery["passed"]:
            validation = _empty_evidence("validation-pass-not-provided")
        else:
            validation = _empty_evidence("discovery-not-accepted")
        accepted = bool(discovery["passed"] and validation["passed"])
        cand = {
            "accepted": accepted,
            "boundary_index": index,
            "boundary_locality_bytes": locality_bytes[index],
            "bracket_lower_bytes": locality_bytes[index - 1],
            "bracket_upper_bytes": locality_bytes[index],
            "discovery": discovery,
            "validation": validation,
        }
        result["candidates"].append(cand)
        select_cand = (not result["detected"] and accepted) or (
            not selected_discovery_candidate and validation_matrix is None and discovery["passed"]
        )
        if not select_cand:
            continue
        selected_discovery_candidate = True
        result["detected"] = accepted
        result["boundary_index"] = index
        result["boundary_locality_bytes"] = locality_bytes[index]
        result["boundary_locality_kb"] = locality_bytes[index] // BYTES_PER_KB
        result["bracket_lower_bytes"] = locality_bytes[index - 1]
        result["bracket_upper_bytes"] = locality_bytes[index]
        baseline_ns = _matrix_column_median(discovery_matrix, index - 1)
        boundary_lat = _matrix_column_median(discovery_matrix, index)
        step_ns = discovery["effect_ns"]
        result["baseline_ns"] = baseline_ns
        result["boundary_latency_ns"] = boundary_lat
        result["step_ns"] = step_ns
        result["step_percent"] = (step_ns / abs(baseline_ns)) if baseline_ns != 0.0 else 0.0
        result["persistent_jump"] = discovery["persistence_points_passed"] == ROBUST_PERSISTENCE_POINTS
        result["overlaps_private_cache_knee"] = False
        result["discovery"] = discovery
        result["validation"] = validation
        if accepted:
            strong_thresh = max(1.0, 2.0 * discovery["noise_floor_ns"])
            high_conf = (
                discovery["effect_ci_95_ns"]["lower"] >= strong_thresh
                and validation["effect_ci_95_ns"]["lower"] >= strong_thresh
            )
            result["confidence"] = "High" if high_conf else "Medium"
    return result


def _close_evidence(got, exp, reason="boundary-detection-mismatch"):
    require(isinstance(got, dict), reason)
    equal(got.get("available"), exp["available"], reason)
    equal(got.get("passed"), exp["passed"], reason)
    close(got.get("effect_ns"), exp["effect_ns"], reason)
    close(got.get("minimum_effect_ns"), exp["minimum_effect_ns"], reason)
    close(got.get("noise_floor_ns"), exp["noise_floor_ns"], reason)
    got_ci = got.get("effect_ci_95_ns")
    exp_ci = exp["effect_ci_95_ns"]
    require(isinstance(got_ci, dict), reason)
    close(got_ci.get("lower"), exp_ci["lower"], reason)
    close(got_ci.get("upper"), exp_ci["upper"], reason)
    equal(got_ci.get("paired_sample_count"), exp_ci["paired_sample_count"], reason)
    equal(got_ci.get("bootstrap_resamples"), exp_ci["bootstrap_resamples"], reason)
    equal(got.get("persistence_points_passed"), exp["persistence_points_passed"], reason)
    equal(got.get("persistence_points_required"), exp["persistence_points_required"], reason)
    equal(got.get("rejection_reason"), exp["rejection_reason"], reason)


def _check_boundary_detection(got, expected, page_size):
    require(isinstance(got, dict), "boundary-detection-mismatch")
    equal(got.get("detected"), expected["detected"], "boundary-detection-mismatch")
    equal(got.get("signal"), "translation_delta_ns", "boundary-detection-mismatch")
    got_cands = got.get("candidates")
    exp_cands = expected["candidates"]
    require(isinstance(got_cands, list) and len(got_cands) == len(exp_cands), "boundary-detection-mismatch")
    for gc, ec in zip(got_cands, exp_cands):
        require(isinstance(gc, dict), "boundary-detection-mismatch")
        equal(gc.get("accepted"), ec["accepted"], "boundary-detection-mismatch")
        equal(gc.get("boundary_index"), ec["boundary_index"], "boundary-detection-mismatch")
        equal(gc.get("boundary_locality_bytes"), ec["boundary_locality_bytes"], "boundary-detection-mismatch")
        equal(gc.get("bracket_lower_bytes"), ec["bracket_lower_bytes"], "boundary-detection-mismatch")
        equal(gc.get("bracket_upper_bytes"), ec["bracket_upper_bytes"], "boundary-detection-mismatch")
        _close_evidence(gc.get("discovery"), ec["discovery"])
        _close_evidence(gc.get("validation"), ec["validation"])
    if not expected["detected"]:
        equal(
            got.get("reason"),
            "no candidate passed discovery and independent validation",
            "boundary-detection-mismatch",
        )
        return
    for key in (
        "segment_start_index",
        "boundary_index",
        "boundary_locality_bytes",
        "boundary_locality_kb",
        "persistent_jump",
        "bracket_lower_bytes",
        "bracket_upper_bytes",
        "overlaps_private_cache_knee",
        "confidence",
    ):
        equal(got.get(key), expected[key], "boundary-detection-mismatch")
    for key in ("baseline_ns", "boundary_latency_ns", "step_ns", "step_percent"):
        close(got.get(key), expected[key], "boundary-detection-mismatch")
    _close_evidence(got.get("discovery"), expected["discovery"])
    _close_evidence(got.get("validation"), expected["validation"])
    exp_min = expected["bracket_lower_bytes"] // page_size
    exp_max = expected["bracket_upper_bytes"] // page_size
    exp_mid = exp_min + (exp_max - exp_min) // 2
    equal(got.get("inferred_entries_min"), exp_min, "boundary-detection-mismatch")
    equal(got.get("inferred_entries_max"), exp_max, "boundary-detection-mismatch")
    equal(got.get("inferred_entries"), exp_mid, "boundary-detection-mismatch")
    equal(got.get("inferred_entries_method"), "validated-bracket-range-midpoint-estimate", "boundary-detection-mismatch")
    equal(got.get("primary_result"), "inferred_entries_min..inferred_entries_max", "boundary-detection-mismatch")


def _verify_chain_diag(diag, expected_chain, expected_layout, expected_policy, requested_pages, page_size, req_stride):
    require(isinstance(diag, dict), "chain-geometry-invalid")
    equal(diag.get("layout"), expected_layout, "chain-geometry-invalid")
    equal(diag.get("traversal_policy"), expected_policy, "chain-geometry-invalid")
    equal(diag.get("requested_pages"), requested_pages, "chain-geometry-invalid")
    equal(diag.get("actual_pages"), expected_chain["actual_pages"], "chain-geometry-invalid")
    equal(diag.get("pointer_nodes"), expected_chain["pointer_nodes"], "chain-geometry-invalid")
    equal(diag.get("unique_cache_lines"), expected_chain["unique_cache_lines"], "chain-geometry-invalid")
    equal(diag.get("pointers_per_page_max"), expected_chain["pointers_per_page_max"], "chain-geometry-invalid")
    equal(diag.get("byte_span"), expected_chain["byte_span"], "chain-geometry-invalid")
    equal(diag.get("page_size_bytes"), page_size, "chain-geometry-invalid")
    equal(diag.get("requested_stride_bytes"), req_stride, "chain-geometry-invalid")
    equal(
        diag.get("effective_node_spacing_bytes"),
        expected_chain["effective_node_spacing_bytes"],
        "chain-geometry-invalid",
    )
    equal(diag.get("integrity_verified"), True, "chain-geometry-invalid")
    equal(
        diag.get("chain_permutation_sha256"),
        expected_chain["chain_permutation_sha256"],
        "chain-digest-mismatch",
    )


def _verify_leg(
    leg,
    task_seed,
    layout,
    expected_policy,
    requested_pages,
    page_size,
    req_stride,
    profile,
    budget,
    levels,
    run_status,
):
    require(isinstance(leg, dict), "measurement-invalid")
    leg_status = leg.get("status")
    require(leg_status in ("measured", "invalid", "not_run"), "measurement-status")
    if leg_status == "not_run":
        return

    expected_leg_seed = derive_tlb_chain_layout_seed(task_seed, layout)
    equal(leg.get("seed"), str(expected_leg_seed), "seed-mismatch")

    pilot_acc = leg.get("pilot_access_count")
    pilot_dur = leg.get("pilot_duration_ns")
    pilot_raw = leg.get("pilot_cpu_raw")
    pilot_fpv = leg.get("pilot_end_pointer_verified")
    main_acc = leg.get("access_count")
    main_dur = leg.get("duration_ns")
    main_raw = leg.get("cpu_raw")
    main_fpv = leg.get("end_pointer_verified")
    ro = leg.get("chain_protected_read_only")

    if leg_status == "measured":
        require(ro is True, "chain-readonly-protection-failed")
        require(pilot_fpv is True and main_fpv is True, "end-pointer-mismatch")
        expected_pilot_acc = calculate_tlb_pilot_accesses(requested_pages)
        equal(pilot_acc, expected_pilot_acc, "work-mismatch")
        require(type(pilot_dur) in (int, float) and math.isfinite(pilot_dur) and pilot_dur > 0.0, "elapsed-invalid")
        levels.append(verify_cpu_raw_timing(pilot_raw, float(pilot_dur) / 1e9))

        expected_main_acc = calculate_tlb_calibrated_accesses(requested_pages, pilot_acc, float(pilot_dur), profile)
        equal(main_acc, expected_main_acc, "work-mismatch")
        require(type(main_dur) in (int, float) and math.isfinite(main_dur) and main_dur > 0.0, "elapsed-invalid")
        levels.append(verify_cpu_raw_timing(main_raw, float(main_dur) / 1e9))
        close(leg.get("latency_ns"), float(main_dur) / float(main_acc), "latency-mismatch")

        expected_chain = reconstruct_tlb_chain(
            expected_leg_seed,
            requested_pages,
            page_size,
            req_stride,
            layout,
            expected_policy,
            budget=budget,
        )
        equal(leg.get("chain_permutation_sha256"), expected_chain["chain_permutation_sha256"], "chain-digest-mismatch")
        _verify_chain_diag(
            leg.get("chain"),
            expected_chain,
            layout,
            expected_policy,
            requested_pages,
            page_size,
            req_stride,
        )
    else:
        require(run_status == "failed", "run-status-mismatch")
        if pilot_raw is not None:
            pilot_sec = float(pilot_dur) / 1e9 if type(pilot_dur) in (int, float) and math.isfinite(pilot_dur) else None
            levels.append(verify_cpu_raw_timing(pilot_raw, pilot_sec))
        if main_raw is not None:
            main_sec = float(main_dur) / 1e9 if type(main_dur) in (int, float) and math.isfinite(main_dur) else None
            levels.append(verify_cpu_raw_timing(main_raw, main_sec))


def _verify_pass_records(
    pass_name,
    pass_points,
    records,
    summary,
    base_seed,
    effective_mode,
    expected_policy,
    page_size,
    stride,
    profile,
    budget,
    levels,
    run_status,
    interruption_requested,
):
    pass_id = PASS_IDS[pass_name]
    equal(summary.get("point_count"), len(pass_points), "pass-summary-mismatch")
    p_status = summary.get("status")
    require(p_status in ("complete", "interrupted", "failed"), "pass-summary-mismatch")
    converged = summary.get("converged")
    require(type(converged) is bool, "pass-summary-mismatch")
    rounds_completed = integer(summary.get("rounds_completed"), maximum=MAX_SAFE_INT)
    completion_reason = summary.get("completion_reason")

    if p_status == "complete":
        equal(
            completion_reason,
            "ci-target-reached" if converged else "maximum-rounds-reached",
            "pass-summary-mismatch",
        )
        require(profile["min_rounds"] <= rounds_completed <= profile["max_rounds"], "pass-summary-mismatch")
        if rounds_completed < profile["max_rounds"]:
            require(converged is True, "pass-summary-mismatch")
        equal(len(records), rounds_completed * len(pass_points), "measurement-count-mismatch")
    elif p_status == "interrupted":
        equal(completion_reason, "interrupted", "pass-summary-mismatch")
        require(converged is False, "pass-summary-mismatch")
        require(interruption_requested is True, "interruption-flag")
        expected_rounds = len(records) // len(pass_points) if pass_points else 0
        equal(rounds_completed, expected_rounds, "pass-summary-mismatch")
    else:
        equal(completion_reason, "measurement-failed", "pass-summary-mismatch")
        require(converged is False, "pass-summary-mismatch")
        require(run_status == "failed", "run-status-mismatch")
        require(len(records) > 0 and records[-1].get("status") == "invalid", "pass-summary-mismatch")
        expected_rounds = (len(records) - 1) // len(pass_points) if pass_points else 0
        equal(rounds_completed, expected_rounds, "pass-summary-mismatch")

    schedule_rounds = max(rounds_completed + (1 if p_status != "complete" else 0), 1)
    schedule_rounds = min(schedule_rounds, profile["max_rounds"])
    schedule = build_tlb_measurement_schedule(pass_points, schedule_rounds, base_seed, pass_id)
    require(len(records) <= len(schedule), "measurement-count-mismatch")

    pt_idx_to_pos = {pt["point_index"]: i for i, pt in enumerate(pass_points)}
    samples_by_point = [[] for _ in pass_points]
    samples_prev_round = [[] for _ in pass_points]

    for rec, expected_task in zip(records, schedule):
        budget(1)
        equal(rec.get("pass"), pass_name, "schedule-order-mismatch")
        equal(rec.get("point_index"), expected_task["point_index"], "schedule-order-mismatch")
        equal(rec.get("locality_bytes"), expected_task["locality_bytes"], "schedule-order-mismatch")
        equal(rec.get("round_index"), expected_task["round_index"], "schedule-order-mismatch")
        equal(rec.get("order_index"), expected_task["order_index"], "schedule-order-mismatch")
        equal(rec.get("seed"), str(expected_task["seed"]), "seed-mismatch")

        rec_status = rec.get("status")
        require(rec_status in ("measured", "invalid"), "measurement-status")
        paired = rec.get("paired_control")
        require(isinstance(paired, dict), "measurement-invalid")
        require(type(paired.get("available")) is bool, "measurement-invalid")

        requested_pages = expected_task["locality_bytes"] // page_size
        if rec_status == "measured":
            require(paired["available"] is True, "measurement-invalid")
            equal(paired.get("pair_order"), expected_task["pair_order"], "schedule-order-mismatch")
            spread = paired.get("spread")
            packed = paired.get("packed")
            _verify_leg(
                spread,
                expected_task["seed"],
                "spread",
                expected_policy,
                requested_pages,
                page_size,
                stride,
                profile,
                budget,
                levels,
                run_status,
            )
            _verify_leg(
                packed,
                expected_task["seed"],
                "packed",
                expected_policy,
                requested_pages,
                page_size,
                stride,
                profile,
                budget,
                levels,
                run_status,
            )
            delta = float(spread["latency_ns"]) - float(packed["latency_ns"])
            close(paired.get("translation_delta_ns"), delta, "translation-delta-mismatch")
            pos = pt_idx_to_pos[expected_task["point_index"]]
            samples_by_point[pos].append(delta)
            if expected_task["round_index"] + 1 < rounds_completed:
                samples_prev_round[pos].append(delta)
        else:
            require(paired["available"] is False, "measurement-invalid")
            require(paired.get("translation_delta_ns") is None, "measurement-invalid")
            equal(paired.get("pair_order"), expected_task["pair_order"], "schedule-order-mismatch")
            _verify_leg(
                paired.get("spread"),
                expected_task["seed"],
                "spread",
                expected_policy,
                requested_pages,
                page_size,
                stride,
                profile,
                budget,
                levels,
                run_status,
            )
            _verify_leg(
                paired.get("packed"),
                expected_task["seed"],
                "packed",
                expected_policy,
                requested_pages,
                page_size,
                stride,
                profile,
                budget,
                levels,
                run_status,
            )

    if p_status == "complete":
        conv_seed = (base_seed ^ pass_id) & U64
        conv_at_end = evaluate_tlb_convergence(samples_by_point, profile, conv_seed)
        equal(converged, conv_at_end, "convergence-mismatch")
        if converged and rounds_completed > profile["min_rounds"]:
            conv_prev = evaluate_tlb_convergence(samples_prev_round, profile, conv_seed)
            equal(conv_prev, False, "convergence-mismatch")


def _verify_base_work_estimate(bwe, point_count, max_node_count, profile, peak_mem_bytes):
    require(isinstance(bwe, dict), "plan-invalid")
    equal(bwe.get("point_count"), point_count, "plan-invalid")
    equal(bwe.get("minimum_rounds"), profile["min_rounds"], "plan-invalid")
    equal(bwe.get("maximum_rounds"), profile["max_rounds"], "plan-invalid")
    exp_pilot_max = calculate_tlb_pilot_accesses(max_node_count)
    exp_acc_max = max(profile["maximum_accesses"], max_node_count * profile["minimum_chain_cycles"])
    exp_total_max = point_count * profile["max_rounds"] * 2 * (exp_pilot_max + exp_acc_max)
    equal(bwe.get("maximum_pilot_accesses_per_measurement"), exp_pilot_max, "plan-invalid")
    equal(bwe.get("maximum_accesses_per_measurement"), exp_acc_max, "plan-invalid")
    equal(bwe.get("maximum_pointer_accesses"), exp_total_max, "plan-invalid")
    equal(bwe.get("estimated_peak_memory_bytes"), peak_mem_bytes, "plan-invalid")
    meas_sec = float(profile["target_measurement_ns"]) / 1e9
    close(
        bwe.get("rough_minimum_duration_sec"),
        float(point_count) * float(profile["min_rounds"]) * 2.0 * meas_sec * 1.25,
        "plan-invalid",
    )
    close(
        bwe.get("rough_maximum_duration_sec"),
        float(point_count) * float(profile["max_rounds"]) * 2.0 * meas_sec * 1.25,
        "plan-invalid",
    )


def verify_single(
    doc,
    binary=None,
    require_raw=False,
    budget=None,
    binary_digest=None,
    max_work=DEFAULT_TLB_MAX_WORK,
):
    """Verify a single analyze_tlb schema-5 artifact."""
    require(isinstance(doc, dict), "invalid-input")
    if type(doc.get("schema_version")) is not int or doc["schema_version"] != SCHEMA_VERSION:
        raise Rejected("unsupported-schema", True)
    if doc.get("mode") != MODE_NAME:
        raise Rejected("unsupported-mode", True)
    if doc.get("methodology_version") != METHODOLOGY_VERSION:
        raise Rejected("unsupported-methodology", True)

    equal(doc.get("component_identities"), EXPECTED_COMPONENTS, "component-mismatch")
    sw = doc.get("software")
    require(isinstance(sw, dict), "software-invalid")
    require(isinstance(sw.get("version"), str) and len(sw["version"]) > 0, "software-invalid")
    require(isinstance(sw.get("timestamp"), str) and len(sw["timestamp"]) > 0, "software-invalid")

    env = doc.get("environment")
    check_environment(env)
    page_size = integer(env["page_size_bytes"], decimal=True)
    l1_bytes = integer(env["l1_data_cache_bytes"], decimal=True)

    if budget is None:
        budget = Budget(max_work)
    work_before = budget.remaining

    cfg = doc.get("configuration")
    require(isinstance(cfg, dict), "configuration-invalid")
    stride = integer(cfg.get("latency_stride_bytes"), maximum=U32)
    require(stride >= 8 and stride % 8 == 0 and stride <= page_size, "configuration-invalid")
    req_mode = normalize_tlb_chain_mode(cfg.get("latency_chain_mode_requested"))
    eff_mode = normalize_tlb_chain_mode(cfg.get("latency_chain_mode"))
    expected_eff_mode = "random-box" if req_mode == "auto" else req_mode
    equal(eff_mode, expected_eff_mode, "chain-mode-mismatch")
    equal(
        cfg.get("chain_mode_comparability"),
        "compare only results with identical effective chain mode; increasing-page modes are order/prefetch-sensitive",
        "configuration-invalid",
    )

    density = cfg.get("tlb_density")
    require(density in RUNTIME_PROFILES, "configuration-invalid")
    profile = RUNTIME_PROFILES[density]
    equal(cfg.get("runtime_profile"), profile["name"], "configuration-invalid")

    base_seed = integer(cfg.get("base_seed_uint64_decimal"), decimal=True)
    require(cfg.get("seed_source") in ("user", "generated"), "seed-mismatch")
    equal(cfg.get("seed_encoding"), "uint64-decimal-string", "seed-mismatch")
    equal(
        cfg.get("seed_derivation"),
        {
            "measurement_task": "splitmix64(splitmix64(splitmix64(base_seed xor pass) xor round_index) xor point_index)",
            "chain_layout": "splitmix64(task_seed xor layout-domain-constant)",
        },
        "seed-mismatch",
    )

    buf_mb = integer(cfg.get("buffer_size_mb"), maximum=MAX_SAFE_INT)
    require(isinstance(cfg.get("output_file"), str), "configuration-invalid")
    require(
        isinstance(cfg.get("argv"), list) and all(isinstance(a, str) for a in cfg["argv"]),
        "configuration-invalid",
    )
    require(cfg.get("non_cacheable") is False, "resource-evidence-invalid")
    check_resolved_sources(
        cfg.get("resolved_sources"),
        cfg,
        EXPECTED_RESOLVED_SOURCE_TOKENS,
        TLB_FLAG_MAP,
    )

    equal(cfg.get("schedule_policy"), "seeded-cyclic-latin", "configuration-invalid")
    equal(cfg.get("chain_model"), "one-node-per-spread-page-with-packed-control", "configuration-invalid")
    equal(cfg.get("translation_delta_definition"), "same-round spread_latency_ns - packed_latency_ns", "configuration-invalid")
    equal(cfg.get("boundary_signal"), "translation_delta_ns", "configuration-invalid")
    equal(cfg.get("changepoint_method"), "paired-point-median-bootstrap", "configuration-invalid")
    equal(cfg.get("confidence_interval"), "deterministic-percentile-bootstrap-95", "configuration-invalid")
    equal(cfg.get("bootstrap_resamples"), BOOTSTRAP_RESAMPLES, "configuration-invalid")
    close(cfg.get("minimum_effect_ns"), ROBUST_MIN_EFFECT_NS, "configuration-invalid")
    equal(cfg.get("persistence_points_required"), ROBUST_PERSISTENCE_POINTS, "configuration-invalid")
    equal(cfg.get("independent_validation_required"), True, "configuration-invalid")
    equal(
        cfg.get("adaptive_rounds"),
        {
            "minimum": profile["min_rounds"],
            "maximum": profile["max_rounds"],
            "ci_width_target_ns": profile["ci_width_target_ns"],
            "bootstrap_resamples": profile["convergence_bootstrap_resamples"],
        },
        "configuration-invalid",
    )
    equal(
        cfg.get("access_calibration"),
        {
            "target_duration_ns": profile["target_measurement_ns"],
            "minimum_chain_cycles": profile["minimum_chain_cycles"],
            "profile_access_cap": profile["maximum_accesses"],
            "policy": "pilot-timed whole-chain cycles; minimum cycles may exceed profile access cap",
        },
        "configuration-invalid",
    )
    equal(cfg.get("tlb_guard_bytes"), max(2 * l1_bytes, 64 * page_size), "configuration-invalid")
    fine_added = integer(cfg.get("fine_sweep_added_points"), maximum=MAX_SAFE_INT)

    buf_bytes = buf_mb * BYTES_PER_MB
    rp = doc.get("resolved_plan")
    require(isinstance(rp, dict), "plan-invalid")
    rp_valid = rp.get("valid")
    require(type(rp_valid) is bool, "plan-invalid")
    equal(rp_valid, buf_mb > 0, "plan-invalid")
    equal(rp.get("reason_code"), "valid" if rp_valid else "insufficient-memory", "plan-invalid")
    equal(rp.get("plan_identity"), f"tlb-analysis-work-plan-v5|{profile['name']}", "plan-identity-mismatch")
    equal(rp.get("selected_buffer_mb"), buf_mb, "plan-invalid")
    # resolved_plan.buffer records post-teardown RW state; chase-time RO is checked per leg.
    check_buffer_evidence(
        rp.get("buffer"),
        buf_bytes,
        False,
        page_size,
        require_ro=False,
        allow_unallocated=(not rp_valid),
    )

    records = doc.get("measurement_records")
    require(isinstance(records, list), "measurement-invalid")
    if len(records) > 100_000:
        raise Rejected("unsupported-measurement-limit", True)
    require(all(isinstance(r, dict) for r in records), "measurement-invalid")

    mb = doc.get("memory_budget")
    check_memory_budget_block(
        mb,
        min_committed_bytes=buf_bytes,
        require_valid_when_active=(len(records) > 0 or rp_valid),
    )
    equal(
        mb.get("policy"),
        "largest 1024/512/256 MB candidate whose predicted peak fits the available-memory budget",
        "memory-budget-invalid",
    )

    bl = doc.get("buffer_lock")
    require(isinstance(bl, dict), "buffer-lock-invalid")
    locked = bl.get("locked")
    require(type(locked) is bool, "buffer-lock-invalid")
    lock_errno = integer(bl.get("errno"), maximum=U32)
    lock_err = bl.get("error")
    require(isinstance(lock_err, str), "buffer-lock-invalid")
    equal(bl.get("policy"), "best-effort; continue unlocked on failure", "buffer-lock-invalid")
    if locked:
        require(lock_errno == 0 and lock_err == "", "buffer-lock-invalid")
    elif lock_errno != 0:
        require(len(lock_err) > 0, "buffer-lock-invalid")

    base_points = build_tlb_base_sweep_plan(stride, page_size, density)
    expected_base_points_json = [
        {
            "point_index": pt["point_index"],
            "locality_bytes": pt["locality_bytes"],
            "requested_pages": pt["requested_pages"],
            "effective_pages": pt["effective_pages"],
            "stride_bytes": pt["stride_bytes"],
        }
        for pt in base_points
    ]
    equal(rp.get("base_sweep_points"), expected_base_points_json, "plan-invalid")
    max_base_nodes = max(pt["requested_pages"] for pt in base_points)
    peak_mem_bytes = integer(mb["known_owned_peak_bytes"], decimal=True)
    _verify_base_work_estimate(
        cfg.get("base_work_estimate"),
        len(base_points),
        max_base_nodes,
        profile,
        peak_mem_bytes,
    )
    equal(rp.get("base_work_estimate"), cfg.get("base_work_estimate"), "plan-invalid")

    run_status = doc.get("status")
    require(
        run_status in ("complete", "partial", "interrupted", "failed", "unsupported", "not_started"),
        "run-status",
    )
    if rp_valid and run_status != "partial":
        require(
            rp["buffer"].get("read_only_protected") is False
            and rp["buffer"].get("mprotect_errno") == 0,
            "resource-evidence-invalid",
        )
    interruption_requested = doc.get("interruption_requested")
    require(type(interruption_requested) is bool, "interruption-flag")
    results_complete = doc.get("results_complete")
    run_accepted = doc.get("run_accepted")
    conclusions_valid = doc.get("conclusions_valid")
    require(
        type(results_complete) is bool and type(run_accepted) is bool and type(conclusions_valid) is bool,
        "run-acceptance-mismatch",
    )

    pass_summaries = doc.get("pass_summaries")
    require(isinstance(pass_summaries, list), "pass-summary-mismatch")
    require(len(pass_summaries) <= 4, "pass-summary-mismatch")
    seen_passes = []
    grouped_records = {name: [] for name in PASS_NAMES}
    last_pass_idx = -1
    stopped = False
    for rec in records:
        pname = rec.get("pass")
        require(pname in PASS_IDS, "schedule-order-mismatch")
        pid = PASS_IDS[pname]
        require(pid >= last_pass_idx, "schedule-order-mismatch")
        last_pass_idx = pid
        require(not stopped, "invalid-execution-prefix")
        if rec.get("status") != "measured":
            stopped = True
        grouped_records[pname].append(rec)

    summary_by_pass = {}
    prev_summary_idx = -1
    for summary in pass_summaries:
        require(isinstance(summary, dict), "pass-summary-mismatch")
        pname = summary.get("pass")
        require(pname in PASS_IDS, "pass-summary-mismatch")
        pid = PASS_IDS[pname]
        require(pid > prev_summary_idx, "pass-summary-mismatch")
        prev_summary_idx = pid
        seen_passes.append(pname)
        summary_by_pass[pname] = summary

    for pname in PASS_NAMES:
        if grouped_records[pname]:
            require(pname in summary_by_pass, "pass-summary-mismatch")

    expected_policy = expected_traversal_policy(eff_mode)
    levels = []

    # 1) Base pass
    if "base" in summary_by_pass:
        _verify_pass_records(
            "base",
            base_points,
            grouped_records["base"],
            summary_by_pass["base"],
            base_seed,
            eff_mode,
            expected_policy,
            page_size,
            stride,
            profile,
            budget,
            levels,
            run_status,
            interruption_requested,
        )

    base_complete = "base" in summary_by_pass and summary_by_pass["base"]["status"] == "complete"
    base_measured_map = {}
    for rec in grouped_records["base"]:
        if rec["status"] == "measured":
            base_measured_map.setdefault(rec["locality_bytes"], []).append(
                float(rec["paired_control"]["spread"]["latency_ns"])
            )
    base_localities = sorted(base_measured_map)
    base_loops = [base_measured_map[loc] for loc in base_localities]
    base_p50 = [_median(vals) for vals in base_loops]

    tlb_guard_bytes = max(2 * l1_bytes, 64 * page_size)
    refinement_points = []
    if profile["refinement_enabled"] and base_complete and base_localities:
        knee_base = detect_private_cache_knee(base_localities, base_p50, base_loops)
        l1_base = detect_l1_tlb_boundary(base_localities, base_p50, tlb_guard_bytes, knee_base, base_loops)
        l2_base = {"detected": False}
        if l1_base["detected"] and l1_base["boundary_index"] < len(base_localities) - 1:
            l2_seg_start = min(l1_base["boundary_index"] + 2, len(base_localities) - 2)
            l2_guard = max(tlb_guard_bytes, l1_base["boundary_locality_bytes"])
            l2_base = detect_tlb_boundary(base_localities, base_p50, l2_seg_start, l2_guard, base_loops)
        targets = []
        if knee_base["detected"]:
            targets.append((knee_base["boundary_index"], "private-cache"))
        if l1_base["detected"]:
            targets.append((l1_base["boundary_index"], "l1"))
        if l2_base["detected"]:
            targets.append((l2_base["boundary_index"], "l2"))
        refinement_points = build_tlb_refinement_plan(
            base_localities,
            targets,
            stride,
            page_size,
            base_localities[0],
            base_localities[-1],
            len(base_points),
        )

    if "refinement" in summary_by_pass:
        require(len(refinement_points) > 0, "pass-summary-mismatch")
        _verify_pass_records(
            "refinement",
            refinement_points,
            grouped_records["refinement"],
            summary_by_pass["refinement"],
            base_seed,
            eff_mode,
            expected_policy,
            page_size,
            stride,
            profile,
            budget,
            levels,
            run_status,
            interruption_requested,
        )
    refinement_complete = (len(refinement_points) == 0 and base_complete) or (
        "refinement" in summary_by_pass and summary_by_pass["refinement"]["status"] == "complete"
    )
    ref_measured_locs = {
        rec["locality_bytes"]
        for rec in grouped_records["refinement"]
        if rec["status"] == "measured" and rec["locality_bytes"] not in base_measured_map
    }
    equal(fine_added, len(ref_measured_locs), "counter-mismatch")

    all_sweep_points_by_loc = {pt["locality_bytes"]: pt for pt in base_points}
    for pt in refinement_points:
        all_sweep_points_by_loc[pt["locality_bytes"]] = pt

    disc_measured_map = {}
    for rec in grouped_records["base"] + grouped_records["refinement"]:
        if rec["status"] == "measured":
            disc_measured_map.setdefault(rec["locality_bytes"], []).append(rec)
    final_localities = sorted(disc_measured_map)
    final_loops = [
        [float(r["paired_control"]["spread"]["latency_ns"]) for r in disc_measured_map[loc]]
        for loc in final_localities
    ]
    final_p50 = [_median(vals) for vals in final_loops]

    planned_points = len(base_points) + len(refinement_points)
    main_sweep_complete = (
        base_complete
        and refinement_complete
        and not any(r["status"] != "measured" for r in grouped_records["base"] + grouped_records["refinement"])
        and len(final_localities) == planned_points
    )

    discovery_matrix = _build_delta_matrix(final_localities, records, ("base", "refinement"))
    l1_discovery = {"detected": False, "candidates": [], "discovery": _empty_evidence("")}
    l2_discovery = {"detected": False, "candidates": [], "discovery": _empty_evidence("")}
    if main_sweep_complete and not doc["checkpoint_lifecycle"]["checkpoint_failed"] and not interruption_requested:
        l1_discovery = detect_tlb_boundary_robust(
            final_localities,
            discovery_matrix,
            None,
            0,
            tlb_guard_bytes,
            base_seed,
        )
        if l1_discovery["discovery"]["passed"] and l1_discovery["boundary_index"] + 2 < len(final_localities):
            l2_seg_start = l1_discovery["boundary_index"] + 1
            l2_guard = max(tlb_guard_bytes, l1_discovery["boundary_locality_bytes"])
            l2_discovery = detect_tlb_boundary_robust(
                final_localities,
                discovery_matrix,
                None,
                l2_seg_start,
                l2_guard,
                (base_seed ^ L2_BOOTSTRAP_SALT) & U64,
            )

    validation_points = []
    if main_sweep_complete and not doc["checkpoint_lifecycle"]["checkpoint_failed"] and not interruption_requested:
        validation_points = build_tlb_validation_plan(
            final_localities,
            l1_discovery,
            l2_discovery,
            stride,
            page_size,
            len(base_points) + len(refinement_points),
        )

    if "validation" in summary_by_pass:
        require(len(validation_points) > 0, "pass-summary-mismatch")
        _verify_pass_records(
            "validation",
            validation_points,
            grouped_records["validation"],
            summary_by_pass["validation"],
            base_seed,
            eff_mode,
            expected_policy,
            page_size,
            stride,
            profile,
            budget,
            levels,
            run_status,
            interruption_requested,
        )
    validation_measured_locs = {
        rec["locality_bytes"] for rec in grouped_records["validation"] if rec["status"] == "measured"
    }
    validation_complete_flag = (len(validation_points) == 0 and main_sweep_complete) or (
        "validation" in summary_by_pass
        and summary_by_pass["validation"]["status"] == "complete"
        and len(validation_measured_locs) == len(validation_points)
    )

    large_loc_point = {
        "point_index": len(base_points) + len(refinement_points) + len(validation_points),
        "locality_bytes": LARGE_LOCALITY_BYTES,
        "requested_pages": LARGE_LOCALITY_BYTES // page_size,
        "effective_pages": LARGE_LOCALITY_BYTES // page_size,
        "stride_bytes": stride,
        "refinement_source": "large-locality",
    }
    if "large-locality" in summary_by_pass:
        require(buf_mb >= LARGE_LOCALITY_MIN_BUFFER_MB, "pass-summary-mismatch")
        _verify_pass_records(
            "large-locality",
            [large_loc_point],
            grouped_records["large-locality"],
            summary_by_pass["large-locality"],
            base_seed,
            eff_mode,
            expected_policy,
            page_size,
            stride,
            profile,
            budget,
            levels,
            run_status,
            interruption_requested,
        )
    large_loc_planned = (
        buf_mb >= LARGE_LOCALITY_MIN_BUFFER_MB
        and main_sweep_complete
        and validation_complete_flag
        and "large-locality" in summary_by_pass
    )
    large_loc_complete = (
        "large-locality" in summary_by_pass and summary_by_pass["large-locality"]["status"] == "complete"
    )

    # Verify counters (all 22 keys)
    counters = doc.get("counters")
    require(isinstance(counters, dict), "counter-mismatch")
    val_planned_got = integer(counters.get("validation_planned_points"), maximum=MAX_SAFE_INT)
    if main_sweep_complete and (
        "validation" in summary_by_pass or validation_points or run_status == "complete"
    ):
        equal(val_planned_got, len(validation_points), "counter-mismatch")
    else:
        require(val_planned_got in (0, len(validation_points)), "counter-mismatch")

    equal(counters.get("planned_points"), planned_points, "counter-mismatch")
    equal(counters.get("measured_points"), len(final_localities), "counter-mismatch")
    equal(counters.get("validation_measured_points"), len(validation_measured_locs), "counter-mismatch")
    val_required = val_planned_got > 0
    equal(counters.get("validation_required"), val_required, "counter-mismatch")
    if not val_required and run_status == "complete":
        exp_val_status = "not-required"
        exp_val_complete = True
    elif val_required and validation_complete_flag and len(validation_measured_locs) == val_planned_got:
        exp_val_status = "complete"
        exp_val_complete = True
    elif grouped_records["validation"]:
        exp_val_status = "interrupted" if run_status == "interrupted" else "partial"
        exp_val_complete = False
    else:
        exp_val_status = "not-run"
        exp_val_complete = False
    equal(counters.get("validation_status"), exp_val_status, "counter-mismatch")
    equal(counters.get("validation_complete"), exp_val_complete, "counter-mismatch")
    equal(
        counters.get("rounds_per_pass"),
        {"minimum": profile["min_rounds"], "maximum": profile["max_rounds"], "adaptive": True},
        "counter-mismatch",
    )
    total_planned_pts = planned_points + val_planned_got
    min_planned_pairs = total_planned_pts * profile["min_rounds"]
    max_planned_pairs = total_planned_pts * profile["max_rounds"]
    equal(counters.get("minimum_planned_base_validation_pairs"), min_planned_pairs, "counter-mismatch")
    equal(counters.get("maximum_planned_base_validation_pairs"), max_planned_pairs, "counter-mismatch")
    equal(counters.get("planned_base_validation_pairs"), max_planned_pairs, "counter-mismatch")
    equal(counters.get("planned_base_validation_raw_measurements"), max_planned_pairs * 2, "counter-mismatch")

    bv_records = [r for r in records if r["pass"] != "large-locality"]
    ll_records = grouped_records["large-locality"]
    bv_pairs = sum(1 for r in bv_records if r["status"] == "measured" and r["paired_control"]["available"])
    ll_pairs = sum(1 for r in ll_records if r["status"] == "measured" and r["paired_control"]["available"])
    total_pairs = bv_pairs + ll_pairs
    equal(counters.get("completed_base_validation_measurement_records"), len(bv_records), "counter-mismatch")
    equal(counters.get("completed_base_validation_pairs"), bv_pairs, "counter-mismatch")
    equal(counters.get("completed_base_validation_raw_measurements"), bv_pairs * 2, "counter-mismatch")
    equal(counters.get("completed_large_locality_measurement_records"), len(ll_records), "counter-mismatch")
    equal(counters.get("completed_large_locality_pairs"), ll_pairs, "counter-mismatch")
    equal(counters.get("completed_large_locality_raw_measurements"), ll_pairs * 2, "counter-mismatch")
    equal(counters.get("total_completed_measurement_records"), len(records), "counter-mismatch")
    equal(counters.get("total_completed_measurement_pairs"), total_pairs, "counter-mismatch")
    equal(counters.get("total_completed_raw_measurements"), total_pairs * 2, "counter-mismatch")
    equal(
        counters.get("measurement_counter_scope"),
        {
            "base_validation": "base and validation passes",
            "large_locality": "large-locality pass",
            "total": "all serialized measurement passes",
        },
        "counter-mismatch",
    )

    # Verify sweep[]
    sweep = doc.get("sweep")
    require(isinstance(sweep, list), "sweep-summary-mismatch")
    equal(len(sweep), len(final_localities), "sweep-summary-mismatch")
    for pt, loc in zip(sweep, final_localities):
        require(isinstance(pt, dict), "sweep-summary-mismatch")
        equal(pt.get("locality_bytes"), loc, "sweep-summary-mismatch")
        equal(pt.get("locality_kb"), loc // BYTES_PER_KB, "sweep-summary-mismatch")
        if loc in all_sweep_points_by_loc:
            sp = all_sweep_points_by_loc[loc]
            equal(pt.get("point_index"), sp["point_index"], "sweep-summary-mismatch")
            equal(pt.get("requested_pages"), sp["requested_pages"], "sweep-summary-mismatch")
            equal(pt.get("effective_pages"), sp["effective_pages"], "sweep-summary-mismatch")
            equal(pt.get("stride_bytes"), sp["stride_bytes"], "sweep-summary-mismatch")
            equal(pt.get("refinement_source"), sp["refinement_source"], "sweep-summary-mismatch")
            equal(pt.get("bracket_lower_bytes"), sp["bracket_lower_bytes"], "sweep-summary-mismatch")
            equal(pt.get("bracket_upper_bytes"), sp["bracket_upper_bytes"], "sweep-summary-mismatch")

        pt_records = [r for r in bv_records if r["locality_bytes"] == loc]
        equal(pt.get("measurements"), pt_records, "sweep-summary-mismatch")
        disc_recs = [r for r in pt_records if r["pass"] != "validation" and r["status"] == "measured" and r["paired_control"]["available"]]
        val_recs = [r for r in pt_records if r["pass"] == "validation" and r["status"] == "measured" and r["paired_control"]["available"]]
        first_measured = next(
            (r for r in pt_records if r["status"] == "measured" and r["paired_control"]["available"]),
            None,
        )
        if first_measured is not None:
            first_spread_chain = first_measured["paired_control"]["spread"]["chain"]
            first_packed_chain = first_measured["paired_control"]["packed"]["chain"]
            equal(pt.get("actual_pages"), first_spread_chain["actual_pages"], "sweep-summary-mismatch")
            equal(pt.get("packed_actual_pages"), first_packed_chain["actual_pages"], "sweep-summary-mismatch")
            equal(pt.get("pointer_nodes"), first_spread_chain["pointer_nodes"], "sweep-summary-mismatch")
            equal(
                pt.get("spread_pointers_per_page_max"),
                first_spread_chain["pointers_per_page_max"],
                "sweep-summary-mismatch",
            )
            equal(
                pt.get("packed_pointers_per_page_max"),
                first_packed_chain["pointers_per_page_max"],
                "sweep-summary-mismatch",
            )
            equal(
                pt.get("actual_unique_cache_lines"),
                first_spread_chain["unique_cache_lines"],
                "sweep-summary-mismatch",
            )
            equal(pt.get("spread_chain"), first_spread_chain, "sweep-summary-mismatch")
            equal(pt.get("packed_chain"), first_packed_chain, "sweep-summary-mismatch")
        if disc_recs:
            s_lats = [float(r["paired_control"]["spread"]["latency_ns"]) for r in disc_recs]
            p_lats = [float(r["paired_control"]["packed"]["latency_ns"]) for r in disc_recs]
            d_lats = [float(r["paired_control"]["translation_delta_ns"]) for r in disc_recs]
            for key, expected_vals in (
                ("spread_loop_latencies_ns", s_lats),
                ("packed_loop_latencies_ns", p_lats),
                ("translation_deltas_ns", d_lats),
            ):
                got_vals = pt.get(key)
                require(isinstance(got_vals, list) and len(got_vals) == len(expected_vals), "sweep-summary-mismatch")
                for a, b in zip(got_vals, expected_vals):
                    close(a, b, "sweep-summary-mismatch")
            all_disc_ok = all(
                r["status"] == "measured" and r["paired_control"]["available"]
                for r in pt_records
                if r["pass"] != "validation"
            )
            if all_disc_ok:
                close(pt.get("spread_p50_latency_ns"), _median(s_lats), "sweep-summary-mismatch")
                close(pt.get("packed_p50_latency_ns"), _median(p_lats), "sweep-summary-mismatch")
                close(pt.get("translation_delta_p50_ns"), _median(d_lats), "sweep-summary-mismatch")
                req_pages = loc // page_size
                equal(pt.get("active_cache_line_footprint_bytes"), req_pages * CACHE_LINE_BYTES, "sweep-summary-mismatch")
                equal(pt.get("short_cycle_diagnostic"), req_pages < 64, "sweep-summary-mismatch")
            equal(
                pt.get("translation_delta_definition"),
                "same-round spread_latency_ns - packed_latency_ns",
                "sweep-summary-mismatch",
            )
        if val_recs:
            vs_lats = [float(r["paired_control"]["spread"]["latency_ns"]) for r in val_recs]
            vp_lats = [float(r["paired_control"]["packed"]["latency_ns"]) for r in val_recs]
            vd_lats = [float(r["paired_control"]["translation_delta_ns"]) for r in val_recs]
            for key, expected_vals in (
                ("validation_spread_loop_latencies_ns", vs_lats),
                ("validation_packed_loop_latencies_ns", vp_lats),
                ("validation_translation_deltas_ns", vd_lats),
            ):
                got_vals = pt.get(key)
                require(isinstance(got_vals, list) and len(got_vals) == len(expected_vals), "sweep-summary-mismatch")
                for a, b in zip(got_vals, expected_vals):
                    close(a, b, "sweep-summary-mismatch")
            close(pt.get("validation_translation_delta_p50_ns"), _median(vd_lats), "sweep-summary-mismatch")
        else:
            for key in (
                "validation_spread_loop_latencies_ns",
                "validation_packed_loop_latencies_ns",
                "validation_translation_deltas_ns",
                "validation_translation_delta_p50_ns",
            ):
                require(key not in pt, "sweep-summary-mismatch")

    # Verify checkpoint_lifecycle, status, acceptance, conclusions
    life = doc.get("checkpoint_lifecycle")
    check_checkpoint_lifecycle(life, max(1, len(pass_summaries)), run_status)
    checkpoint_failed = life["checkpoint_failed"]
    if run_status == "complete" and cfg["output_file"] not in ("", "-"):
        require(life["prior_file_writer_attempts"] >= 1, "checkpoint-counts")
        if not checkpoint_failed:
            require(life["prior_successful_file_writes"] >= 1, "checkpoint-counts")

    expected_results_complete = bool(
        main_sweep_complete
        and validation_complete_flag
        and (buf_mb < LARGE_LOCALITY_MIN_BUFFER_MB or large_loc_complete)
        and not interruption_requested
        and not any(r["status"] != "measured" for r in records)
        and not checkpoint_failed
    )
    if checkpoint_failed:
        require(run_status == "failed", "run-status-mismatch")
        equal(doc.get("reason_code"), "checkpoint-write-failed", "run-status-mismatch")
        equal(doc.get("diagnostic"), "checkpoint write failed", "run-status-mismatch")
    elif any(r["status"] != "measured" for r in records):
        require(run_status == "failed", "run-status-mismatch")
        require(results_complete is False, "results-complete-mismatch")
    elif run_status == "complete":
        require(not interruption_requested, "run-status-mismatch")
        require(expected_results_complete, "results-complete-mismatch")
        equal(doc.get("reason_code"), "complete", "run-status-mismatch")
    elif run_status == "interrupted":
        require(interruption_requested, "run-status-mismatch")
        require(not expected_results_complete, "run-status-mismatch")
        equal(doc.get("reason_code"), "interruption-requested", "run-status-mismatch")
    else:
        require(not interruption_requested, "run-status-mismatch")
        require(not expected_results_complete, "run-status-mismatch")

    equal(results_complete, expected_results_complete, "results-complete-mismatch")
    expected_accepted = bool(run_status == "complete" and results_complete and not checkpoint_failed)
    equal(run_accepted, expected_accepted, "run-acceptance-mismatch")
    equal(conclusions_valid, run_accepted, "conclusions-suppression-mismatch")

    # Verify boundary detection & conclusions
    if conclusions_valid:
        validation_matrix = _build_delta_matrix(final_localities, records, ("validation",))
        exp_l1 = detect_tlb_boundary_robust(
            final_localities,
            discovery_matrix,
            validation_matrix,
            0,
            tlb_guard_bytes,
            base_seed,
        )
        exp_l2 = detect_tlb_boundary_robust(
            final_localities,
            discovery_matrix,
            validation_matrix,
            exp_l1["boundary_index"] + 1 if exp_l1["detected"] and exp_l1["boundary_index"] + 2 < len(final_localities) else len(final_localities),
            max(tlb_guard_bytes, exp_l1["boundary_locality_bytes"]) if exp_l1["detected"] else tlb_guard_bytes,
            (base_seed ^ L2_BOOTSTRAP_SALT) & U64,
        )
        _check_boundary_detection(doc.get("l1_tlb_detection"), exp_l1, page_size)
        _check_boundary_detection(doc.get("l2_tlb_detection"), exp_l2, page_size)

        exp_knee = detect_private_cache_knee(final_localities, final_p50, final_loops)
        got_knee = doc.get("private_cache_knee")
        require(isinstance(got_knee, dict), "boundary-detection-mismatch")
        equal(got_knee.get("detected"), exp_knee["detected"], "boundary-detection-mismatch")
        if exp_knee["detected"]:
            for k in ("boundary_index", "boundary_locality_bytes", "boundary_locality_kb", "confidence", "candidate_type", "may_interfere_with_tlb"):
                equal(got_knee.get(k), exp_knee[k], "boundary-detection-mismatch")
            close(got_knee.get("step_ns"), exp_knee["step_ns"], "boundary-detection-mismatch")
            close(got_knee.get("step_percent"), exp_knee["step_percent"], "boundary-detection-mismatch")
            if exp_l1["detected"] and exp_l1["boundary_locality_bytes"] > exp_knee["boundary_locality_bytes"]:
                dist_bytes = exp_l1["boundary_locality_bytes"] - exp_knee["boundary_locality_bytes"]
                dist_pages = dist_bytes // page_size
                within_2x = exp_l1["boundary_locality_bytes"] <= 2 * exp_knee["boundary_locality_bytes"]
                elevated = (within_2x or dist_pages < 128) if exp_knee["candidate_type"] == "strong_private_cache" else (dist_pages < 64)
            else:
                dist_bytes = 0
                dist_pages = 0
                elevated = exp_knee["candidate_type"] == "strong_private_cache"
            equal(got_knee.get("interference_elevated"), elevated, "boundary-detection-mismatch")
            equal(got_knee.get("distance_to_l1_bytes"), dist_bytes, "boundary-detection-mismatch")
            equal(got_knee.get("distance_to_l1_pages"), dist_pages, "boundary-detection-mismatch")
    else:
        suppressed = {"detected": False, "reason": "analysis incomplete; conclusions suppressed"}
        equal(doc.get("l1_tlb_detection"), suppressed, "conclusions-suppression-mismatch")
        equal(doc.get("l2_tlb_detection"), suppressed, "conclusions-suppression-mismatch")
        equal(doc.get("private_cache_knee"), suppressed, "conclusions-suppression-mismatch")

    # Verify large_locality_paired_comparison
    llp = doc.get("large_locality_paired_comparison")
    require(isinstance(llp, dict), "large-locality-invalid")
    equal(llp.get("comparison_locality_mb"), LARGE_LOCALITY_BYTES // BYTES_PER_MB, "large-locality-invalid")
    equal(
        llp.get("translation_delta_definition"),
        "median of same-round (spread_latency_ns - packed_latency_ns)",
        "large-locality-invalid",
    )
    equal(
        llp.get("interpretation"),
        "cache-hot paired translation stress; not DRAM latency and not an isolated page-table-walk cost",
        "large-locality-invalid",
    )
    ll_measured = [r for r in ll_records if r["status"] == "measured" and r["paired_control"]["available"]]
    ll_all_measured = bool(ll_records) and len(ll_measured) == len(ll_records)
    exp_ll_avail = bool(conclusions_valid and ll_all_measured)
    equal(llp.get("available"), exp_ll_avail, "large-locality-invalid")
    if exp_ll_avail:
        s_lats = [float(r["paired_control"]["spread"]["latency_ns"]) for r in ll_measured]
        p_lats = [float(r["paired_control"]["packed"]["latency_ns"]) for r in ll_measured]
        d_lats = [float(r["paired_control"]["translation_delta_ns"]) for r in ll_measured]
        close(llp.get("spread_p50_ns"), _median(s_lats), "large-locality-invalid")
        close(llp.get("packed_p50_ns"), _median(p_lats), "large-locality-invalid")
        close(llp.get("translation_delta_p50_ns"), _median(d_lats), "large-locality-invalid")
        first_spread = ll_measured[0]["paired_control"]["spread"]["chain"]
        first_packed = ll_measured[0]["paired_control"]["packed"]["chain"]
        equal(llp.get("spread_actual_pages"), first_spread["actual_pages"], "large-locality-invalid")
        equal(llp.get("packed_actual_pages"), first_packed["actual_pages"], "large-locality-invalid")
        equal(llp.get("unique_cache_lines"), first_spread["unique_cache_lines"], "large-locality-invalid")
        equal(
            llp.get("active_cache_line_footprint_bytes"),
            first_spread["unique_cache_lines"] * CACHE_LINE_BYTES,
            "large-locality-invalid",
        )
        equal(llp.get("pointer_nodes"), first_spread["pointer_nodes"], "large-locality-invalid")
        equal(llp.get("measurements"), ll_records, "large-locality-invalid")
    else:
        require("measurements" not in llp, "large-locality-invalid")
        if not conclusions_valid:
            exp_ll_reason = "analysis incomplete; paired comparison suppressed"
        elif buf_mb < LARGE_LOCALITY_MIN_BUFFER_MB:
            exp_ll_reason = "requires at least 512 MiB analysis buffer"
        else:
            exp_ll_reason = "paired comparison measurement did not complete"
        equal(llp.get("reason"), exp_ll_reason, "large-locality-invalid")

    equal(doc.get("interpretation"), EXPECTED_INTERPRETATION, "interpretation-invalid")

    qw = doc.get("quality_warnings")
    require(isinstance(qw, list) and all(isinstance(w, str) and len(w) > 0 for w in qw), "quality-warnings-invalid")
    require(len(qw) == len(set(qw)), "quality-warnings-invalid")
    require(all(w in ALLOWED_QUALITY_WARNINGS for w in qw), "quality-warnings-invalid")
    env_bad = any(
        env[k]["thermal_state"] not in ("nominal", "unavailable")
        or (env[k]["low_power_mode_available"] and env[k]["low_power_mode_enabled"])
        for k in ("start", "end")
    )
    equal("environment-not-nominal" in qw, env_bad, "quality-warnings-invalid")
    qos = env["main_thread_qos"]
    equal("main-thread-qos-not-applied" in qw, bool(qos["requested"] and not qos["applied"]), "quality-warnings-invalid")
    equal("mlock-failed" in qw, bool((not locked) and lock_errno != 0), "quality-warnings-invalid")

    exec_sec = doc.get("execution_time_sec")
    require(type(exec_sec) in (int, float) and math.isfinite(exec_sec) and exec_sec >= 0.0, "elapsed-invalid")

    enforce_require_raw_timing(require_raw, levels)
    digest = binary_digest if binary_digest is not None else (hash_binary(binary) if binary is not None else None)
    build = check_manifest(doc.get("build_manifest"), binary_digest=digest)

    timing = "cpu-raw-ticks" if levels and all(lv == "cpu-raw-ticks" for lv in levels) else (
        "elapsed-only" if levels else "unavailable"
    )
    return dict(
        artifact_consistent=True,
        run_accepted=run_accepted,
        reason_code="valid" if run_accepted else "run-not-accepted",
        artifact_kind=MODE_NAME,
        checks=dict(
            checksum="independent-oracle",
            timing=timing,
            build=build,
        ),
        oracle_work_used=work_before - budget.remaining,
    )


def _validate_tlb_density(value):
    require(isinstance(value, str) and value in RUNTIME_PROFILES, "sweep-parameter-value-invalid")
    return value


def _validate_tlb_stride_bytes(value):
    require(type(value) is int and value >= 8 and value % 8 == 0 and value <= 65536, "sweep-parameter-value-invalid")
    return value


def _validate_tlb_chain_mode(value):
    try:
        return normalize_tlb_chain_mode(value)
    except Rejected as err:
        raise Rejected("sweep-parameter-value-invalid") from err


SWEEP_PARAM_SPECS = {
    "tlb-density": ("tlb_density", _validate_tlb_density),
    "latency-stride-bytes": ("latency_stride_bytes", _validate_tlb_stride_bytes),
    "latency-chain-mode": ("latency_chain_mode_requested", _validate_tlb_chain_mode),
}

SWEEP_RESOLVED_SOURCE_MAP = {
    "tlb-density": "tlb_density",
    "latency-stride-bytes": "latency_stride_bytes",
    "latency-chain-mode": "latency_chain_mode",
}

FIXED_CONFIG_KEYS = (
    "non_cacheable",
    "base_seed_uint64_decimal",
    "seed_source",
    "argv",
    "resolved_sources",
)


def verify_sweep(doc, binary=None, require_raw=False, budget=None, max_work=DEFAULT_TLB_MAX_WORK):
    if budget is None:
        budget = Budget(max_work)
    return verify_sweep_envelope(
        doc,
        MODE_NAME,
        SWEEP_PARAM_SPECS,
        verify_single,
        FIXED_CONFIG_KEYS,
        binary=binary,
        require_raw=require_raw,
        budget=budget,
        extra_verify_kwargs={"max_work": max_work},
        sweep_resolved_source_map=SWEEP_RESOLVED_SOURCE_MAP,
    )


def verify(doc, binary=None, require_raw=False, budget=None, max_work=DEFAULT_TLB_MAX_WORK):
    require(isinstance(doc, dict), "invalid-input")
    if isinstance(doc.get("configuration"), dict) and doc["configuration"].get("mode") == "sweep":
        return verify_sweep(doc, binary=binary, require_raw=require_raw, budget=budget, max_work=max_work)
    return verify_single(doc, binary=binary, require_raw=require_raw, budget=budget, max_work=max_work)


def _extra_args(parser):
    parser.add_argument(
        "--max-work",
        type=int,
        default=DEFAULT_TLB_MAX_WORK,
        help=f"Maximum oracle work units across single runs or sweeps (default: {DEFAULT_TLB_MAX_WORK})",
    )


def _verify_cli(doc, args):
    if args.max_work < 1:
        raise Rejected("invalid-input")
    return verify(doc, binary=args.binary, require_raw=args.require_raw_timing, max_work=args.max_work)


def main():
    return run_verifier_cli(_verify_cli, __doc__, extra_args_fn=_extra_args)


if __name__ == "__main__":
    sys.exit(main())
