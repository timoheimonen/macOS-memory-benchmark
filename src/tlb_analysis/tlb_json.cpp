// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//

/**
 * @file tlb_json.cpp
 * @brief Schema-5 JSON serialization helpers for standalone TLB analysis mode
 */

#include "tlb_analysis/tlb_json.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "core/audit/build_manifest.h"
#include "core/audit/checkpoint_policy.h"
#include "core/audit/deterministic_rng.h"
#include "core/config/constants.h"
#include "core/config/version.h"
#include "core/memory/memory_utils.h"
#include "output/json/json_output/json_output_api.h"
#include "utils/json_utils.h"
#include "utils/numeric_utils.h"

namespace {

using OrderedJson = nlohmann::ordered_json;

template <typename Integer>
OrderedJson decimal_string(Integer value) {
  return OrderedJson(std::to_string(value));
}

OrderedJson finite_or_null(double value) {
  return std::isfinite(value) ? OrderedJson(value) : OrderedJson(nullptr);
}

OrderedJson cpu_raw_json(const std::optional<MachTimingSnapshot>& raw) {
  if (!raw.has_value()) {
    return nullptr;
  }
  return OrderedJson{{"start_ticks", decimal_string(raw->start_ticks)},
                     {"stop_ticks", decimal_string(raw->stop_ticks)},
                     {"delta_ticks", decimal_string(raw->delta_ticks)},
                     {"timebase_numer", raw->numer},
                     {"timebase_denom", raw->denom}};
}

OrderedJson buffer_evidence_json(const AllocatedBufferEvidence& ev) {
  OrderedJson out;
  out["requested_bytes"] = decimal_string(ev.requested_bytes);
  out["mapped_bytes"] = decimal_string(ev.mapped_bytes);
  out["non_cacheable_requested"] = ev.non_cacheable_requested;
  out["madvise_advice"] = ev.madvise_advice;
  out["madvise_applied"] = ev.madvise_applied;
  out["madvise_errno"] = ev.madvise_errno;
  out["read_only_protected"] = ev.read_only_protected;
  out["mprotect_errno"] = ev.mprotect_errno;
  return out;
}

OrderedJson environment_snapshot_json(
    const AuditHostEnvironmentSnapshot& snap) {
  OrderedJson out;
  out["thermal_state"] =
      snap.thermal_state.empty() ? "unavailable" : snap.thermal_state;
  out["low_power_mode_available"] = snap.low_power_mode_available;
  out["low_power_mode_enabled"] =
      snap.low_power_mode_available ? OrderedJson(snap.low_power_mode_enabled)
                                    : OrderedJson(nullptr);
  out["physical_memory_bytes"] =
      snap.physical_memory_bytes == 0
          ? OrderedJson(nullptr)
          : decimal_string(snap.physical_memory_bytes);
  return out;
}

OrderedJson environment_json(const TlbAnalysisJsonContext& context) {
  const int logical_cores = context.logical_cores > 0
                                ? context.logical_cores
                                : (context.config.logical_cores > 0
                                       ? context.config.logical_cores
                                       : std::max(1, context.perf_cores +
                                                         context.eff_cores));
  const size_t avail_bytes = NumericUtils::saturating_multiply(
      context.available_memory_mb, Constants::BYTES_PER_MB);
  OrderedJson out;
  out["processor_name"] =
      context.cpu_name.empty() ? "unknown" : context.cpu_name;
  out["macos_version"] = context.config.macos_version.empty()
                             ? "unknown"
                             : context.config.macos_version;
  out["performance_core_count"] = context.perf_cores;
  out["efficiency_core_count"] = context.eff_cores;
  out["logical_core_count"] = logical_cores;
  out["page_size_bytes"] = decimal_string(context.page_size_bytes);
  out["l1_data_cache_bytes"] = decimal_string(context.l1_cache_size_bytes);
  out["l2_data_cache_bytes"] = decimal_string(context.l2_cache_size_bytes);
  out["available_memory_bytes"] =
      avail_bytes == 0 ? OrderedJson(nullptr) : decimal_string(avail_bytes);
  out["available_memory_source"] =
      avail_bytes == 0 ? "unavailable" : "mach-free-plus-inactive-rounded-mib";
  out["main_thread_qos"] =
      OrderedJson{{"requested", context.config.main_thread_qos.requested},
                  {"applied", context.config.main_thread_qos.applied},
                  {"code", context.config.main_thread_qos.code}};
  out["start"] = environment_snapshot_json(context.environment_start);
  out["end"] = environment_snapshot_json(context.environment_end);
  return out;
}

bool environment_is_non_nominal(
    const AuditHostEnvironmentSnapshot& snap) noexcept {
  const bool thermal_non_nominal =
      !snap.thermal_state.empty() && snap.thermal_state != "nominal" &&
      snap.thermal_state != "unavailable";
  const bool low_power =
      snap.low_power_mode_available && snap.low_power_mode_enabled;
  return thermal_non_nominal || low_power;
}

void append_unique_warning(std::vector<std::string>& warnings,
                           std::string token) {
  if (!token.empty() &&
      std::find(warnings.begin(), warnings.end(), token) == warnings.end()) {
    warnings.push_back(std::move(token));
  }
}

OrderedJson build_tlb_evidence_json(const TlbBoundaryEvidence& evidence) {
  return {
      {"available", evidence.available},
      {"passed", evidence.passed},
      {"effect_ns", evidence.effect_ns},
      {"minimum_effect_ns", evidence.minimum_effect_ns},
      {"noise_floor_ns", evidence.noise_floor_ns},
      {"effect_ci_95_ns",
       {{"lower", evidence.effect_ci.lower_ns},
        {"upper", evidence.effect_ci.upper_ns},
        {"paired_sample_count", evidence.effect_ci.paired_sample_count},
        {"bootstrap_resamples", evidence.effect_ci.bootstrap_resamples}}},
      {"persistence_points_passed", evidence.persistence_points_passed},
      {"persistence_points_required", evidence.persistence_points_required},
      {"rejection_reason", evidence.rejection_reason},
  };
}

OrderedJson build_tlb_candidate_json(const TlbBoundaryCandidate& candidate) {
  return {
      {"accepted", candidate.accepted},
      {"boundary_index", candidate.boundary_index},
      {"boundary_locality_bytes", candidate.boundary_locality_bytes},
      {"bracket_lower_bytes", candidate.bracket_lower_bytes},
      {"bracket_upper_bytes", candidate.bracket_upper_bytes},
      {"discovery", build_tlb_evidence_json(candidate.discovery)},
      {"validation", build_tlb_evidence_json(candidate.validation)},
  };
}

OrderedJson build_tlb_boundary_json(const TlbBoundaryDetection& boundary,
                                    size_t inferred_entries) {
  OrderedJson boundary_json;
  boundary_json["detected"] = boundary.detected;
  boundary_json["signal"] = "translation_delta_ns";
  boundary_json["candidates"] = OrderedJson::array();
  for (const TlbBoundaryCandidate& candidate : boundary.candidates) {
    boundary_json["candidates"].push_back(build_tlb_candidate_json(candidate));
  }
  if (!boundary.detected) {
    boundary_json["reason"] =
        "no candidate passed discovery and independent validation";
    return boundary_json;
  }

  boundary_json["segment_start_index"] = boundary.segment_start_index;
  boundary_json["boundary_index"] = boundary.boundary_index;
  boundary_json["boundary_locality_bytes"] = boundary.boundary_locality_bytes;
  boundary_json["boundary_locality_kb"] =
      boundary.boundary_locality_bytes / Constants::BYTES_PER_KB;
  boundary_json["baseline_ns"] = boundary.baseline_ns;
  boundary_json["boundary_latency_ns"] = boundary.boundary_latency_ns;
  boundary_json["step_ns"] = boundary.step_ns;
  boundary_json["step_percent"] = boundary.step_percent;
  boundary_json["persistent_jump"] = boundary.persistent_jump;
  boundary_json["bracket_lower_bytes"] = boundary.bracket_lower_bytes;
  boundary_json["bracket_upper_bytes"] = boundary.bracket_upper_bytes;
  boundary_json["overlaps_private_cache_knee"] =
      boundary.overlaps_private_cache_knee;
  boundary_json["confidence"] = boundary.confidence;
  boundary_json["discovery"] = build_tlb_evidence_json(boundary.discovery);
  boundary_json["validation"] = build_tlb_evidence_json(boundary.validation);
  boundary_json["inferred_entries"] = inferred_entries;
  boundary_json["inferred_entries_method"] =
      "validated-bracket-range-midpoint-estimate";
  return boundary_json;
}

OrderedJson build_private_cache_knee_json(const PrivateCacheKneeDetection& knee,
                                          bool interference_elevated,
                                          size_t distance_to_l1_bytes,
                                          size_t distance_to_l1_pages) {
  OrderedJson knee_json;
  knee_json["detected"] = knee.detected;
  if (!knee.detected) {
    return knee_json;
  }

  knee_json["boundary_index"] = knee.boundary_index;
  knee_json["boundary_locality_bytes"] = knee.boundary_locality_bytes;
  knee_json["boundary_locality_kb"] =
      knee.boundary_locality_bytes / Constants::BYTES_PER_KB;
  knee_json["step_ns"] = knee.step_ns;
  knee_json["step_percent"] = knee.step_percent;
  knee_json["confidence"] = knee.confidence;
  knee_json["candidate_type"] = knee.strong_private_cache_candidate
                                    ? "strong_private_cache"
                                    : "early_cache";
  knee_json["may_interfere_with_tlb"] = knee.may_interfere_with_tlb;
  knee_json["interference_elevated"] = interference_elevated;
  knee_json["distance_to_l1_bytes"] = distance_to_l1_bytes;
  knee_json["distance_to_l1_pages"] = distance_to_l1_pages;
  return knee_json;
}

double median_values(std::vector<double> values) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const size_t midpoint = values.size() / 2;
  if ((values.size() % 2) == 0) {
    return 0.5 * (values[midpoint - 1] + values[midpoint]);
  }
  return values[midpoint];
}

OrderedJson build_tlb_chain_diagnostics_json(
    const TlbChainDiagnostics& diagnostics) {
  return {
      {"layout", tlb_chain_layout_to_string(diagnostics.layout)},
      {"traversal_policy",
       tlb_chain_traversal_policy_to_string(diagnostics.traversal_policy)},
      {"requested_pages", diagnostics.requested_pages},
      {"actual_pages", diagnostics.actual_pages},
      {"pointer_nodes", diagnostics.node_count},
      {"unique_cache_lines", diagnostics.unique_cache_lines},
      {"pointers_per_page_max", diagnostics.max_nodes_per_page},
      {"byte_span", diagnostics.byte_span},
      {"page_size_bytes", diagnostics.page_size_bytes},
      {"requested_stride_bytes", diagnostics.requested_stride_bytes},
      {"effective_node_spacing_bytes",
       diagnostics.effective_node_spacing_bytes},
      {"integrity_verified", diagnostics.integrity_verified},
      {"chain_permutation_sha256", diagnostics.chain_permutation_sha256},
  };
}

OrderedJson build_tlb_chain_leg_json(const TlbChainMeasurement& leg) {
  return {
      {"seed", decimal_string(leg.seed)},
      {"status", leg.status},
      {"reason_code", leg.reason_code},
      {"latency_ns", finite_or_null(leg.latency_ns)},
      {"pilot_access_count", leg.pilot_access_count},
      {"pilot_duration_ns", finite_or_null(leg.pilot_duration_ns)},
      {"pilot_cpu_raw", cpu_raw_json(leg.pilot_cpu_raw)},
      {"pilot_end_pointer_verified", leg.pilot_end_pointer_verified},
      {"access_count", leg.access_count},
      {"duration_ns", finite_or_null(leg.duration_ns)},
      {"cpu_raw", cpu_raw_json(leg.main_cpu_raw)},
      {"end_pointer_verified", leg.main_end_pointer_verified},
      {"chain_protected_read_only", leg.chain_protected_read_only},
      {"chain_permutation_sha256", leg.diagnostics.chain_permutation_sha256},
      {"chain", build_tlb_chain_diagnostics_json(leg.diagnostics)},
  };
}

OrderedJson build_tlb_measurement_record_json(
    const TlbMeasurementRecord& record) {
  OrderedJson measurement = {
      {"pass", tlb_measurement_pass_to_string(record.pass)},
      {"point_index", record.point_index},
      {"locality_bytes", record.locality_bytes},
      {"round_index", record.round_index},
      {"order_index", record.order_index},
      {"seed", decimal_string(record.seed)},
      {"status", record.status},
      {"reason_code", record.reason_code},
  };
  if (!record.paired.available && record.status == "measured") {
    measurement["paired_control"] = {{"available", false}};
    return measurement;
  }

  measurement["paired_control"] = {
      {"available", record.paired.available},
      {"pair_order",
       record.paired.spread_measured_first ? "spread-first" : "packed-first"},
      {"spread", build_tlb_chain_leg_json(record.paired.spread)},
      {"packed", build_tlb_chain_leg_json(record.paired.packed)},
      {"translation_delta_ns",
       record.paired.available
           ? finite_or_null(record.paired.translation_delta_ns)
           : OrderedJson(nullptr)},
  };
  return measurement;
}

OrderedJson memory_budget_json(const TlbAnalysisJsonContext& context) {
  TlbMemoryBudget budget = context.memory_budget;
  if (budget.admitted_budget_bytes == 0 && context.memory_budget_mb > 0) {
    const size_t buf_bytes = NumericUtils::saturating_multiply(
        context.selected_buffer_mb, Constants::BYTES_PER_MB);
    const size_t committed =
        (context.buffer_evidence != nullptr &&
         context.buffer_evidence->mapped_bytes > 0)
            ? context.buffer_evidence->mapped_bytes
            : buf_bytes;
    budget = build_tlb_memory_budget(context.available_memory_mb,
                                     context.memory_budget_mb, buf_bytes,
                                     committed,
                                     context.estimated_peak_memory_bytes);
  }
  OrderedJson out;
  out["available_memory_bytes"] = decimal_string(budget.available_memory_bytes);
  out["allowed_memory_bytes"] = decimal_string(budget.allowed_memory_bytes);
  out["admitted_budget_bytes"] = decimal_string(budget.admitted_budget_bytes);
  out["requested_data_bytes"] = decimal_string(budget.requested_data_bytes);
  out["committed_data_bytes"] = decimal_string(budget.committed_data_bytes);
  out["resource_rounding_bytes"] =
      decimal_string(budget.resource_rounding_bytes);
  out["setup_peak_bytes"] = decimal_string(budget.setup_peak_bytes);
  out["transient_peak_bytes"] = decimal_string(budget.transient_peak_bytes);
  out["runtime_peak_bytes"] = decimal_string(budget.runtime_peak_bytes);
  out["known_owned_peak_bytes"] = decimal_string(budget.known_owned_peak_bytes);
  out["used_fallback"] = budget.used_fallback;
  out["valid"] = budget.valid;
  out["reason_code"] = budget.reason_code;
  out["policy"] =
      "largest 1024/512/256 MB candidate whose predicted peak fits the available-memory budget";
  return out;
}

std::string normalize_tlb_status(const std::string& status) {
  if (status == "error") {
    return "failed";
  }
  if (status == "complete" || status == "partial" || status == "interrupted" ||
      status == "failed" || status == "unsupported" ||
      status == "not_started") {
    return status;
  }
  return "failed";
}

}  // namespace

std::vector<std::string> collect_tlb_quality_warning_tokens(
    const TlbAnalysisJsonContext& context) {
  std::vector<std::string> warnings;
  for (const std::string& w : context.quality_warnings) {
    append_unique_warning(warnings, w);
  }
  if (environment_is_non_nominal(context.environment_start) ||
      environment_is_non_nominal(context.environment_end)) {
    append_unique_warning(warnings, "environment-not-nominal");
  }
  if (context.config.main_thread_qos.requested &&
      !context.config.main_thread_qos.applied) {
    append_unique_warning(warnings, "main-thread-qos-not-applied");
  }
  if (!context.buffer_locked && context.buffer_lock_errno != 0) {
    append_unique_warning(warnings, "mlock-failed");
  }
  return warnings;
}

OrderedJson build_tlb_analysis_json(const TlbAnalysisJsonContext& context) {
  const LatencyChainMode effective_chain_mode =
      resolve_latency_chain_mode(context.config.latency_chain_mode,
                                 context.page_walk_baseline_locality_bytes);
  const size_t minimum_rounds = context.runtime_profile.min_rounds > 0
                                    ? context.runtime_profile.min_rounds
                                    : context.maximum_rounds_per_pass;
  const size_t maximum_rounds = context.runtime_profile.max_rounds > 0
                                    ? context.runtime_profile.max_rounds
                                    : context.maximum_rounds_per_pass;
  const std::string runtime_profile_name =
      context.runtime_profile.name.empty() ? "fixed"
                                           : context.runtime_profile.name;

  const std::string normalized_status =
      normalize_tlb_status(context.analysis_status);
  const std::string resolved_reason_code =
      context.reason_code.empty()
          ? (normalized_status == "complete" ? "complete" : normalized_status)
          : context.reason_code;
  const bool run_accepted = context.run_accepted &&
                            normalized_status == "complete" &&
                            context.results_complete &&
                            !context.checkpoint_failed;
  const bool conclusions_valid = run_accepted;

  OrderedJson resolved_sources;
  resolved_sources["tlb_density"] =
      context.config.swept_tlb_density
          ? "sweep"
          : (context.config.user_specified_tlb_density ? "explicit"
                                                       : "default");
  resolved_sources["latency_stride_bytes"] =
      context.config.swept_stride_bytes
          ? "sweep"
          : (context.config.user_specified_latency_stride ? "explicit"
                                                           : "default");
  resolved_sources["latency_chain_mode"] =
      context.config.swept_chain_mode
          ? "sweep"
          : (context.config.user_specified_latency_chain_mode ? "explicit"
                                                               : "default");
  resolved_sources["seed"] =
      context.config.user_specified_tlb_seed ? "explicit" : "generated";

  OrderedJson base_work_estimate_json = {
      {"point_count", context.base_work_estimate.point_count},
      {"minimum_rounds", context.base_work_estimate.min_rounds},
      {"maximum_rounds", context.base_work_estimate.max_rounds},
      {"maximum_pilot_accesses_per_measurement",
       context.base_work_estimate.maximum_pilot_accesses_per_measurement},
      {"maximum_accesses_per_measurement",
       context.base_work_estimate.maximum_accesses_per_measurement},
      {"maximum_pointer_accesses",
       context.base_work_estimate.maximum_pointer_accesses},
      {"estimated_peak_memory_bytes",
       context.base_work_estimate.estimated_peak_memory_bytes},
      {"rough_minimum_duration_sec",
       context.base_work_estimate.estimated_min_duration_sec},
      {"rough_maximum_duration_sec",
       context.base_work_estimate.estimated_max_duration_sec}};

  OrderedJson json_output;
  json_output["schema_version"] = kTlbJsonSchemaVersion;
  json_output["mode"] = kTlbJsonModeName;
  json_output["methodology_version"] = kTlbMethodologyVersion;
  json_output["component_identities"] = {
      {"version", kTlbComponentIdentityVersion},
      {"work_plan_version", kTlbWorkPlanIdentityVersion},
      {"chain_generator_version", kSplitMix64FisherYatesRejectionVersion},
      {"chain_version", kTlbChainIdentityVersion},
      {"run_policy_version", kTlbRunPolicyVersion},
  };
  json_output["software"] = {
      {"version", SOFTVERSION},
      {"timestamp", context.timestamp.empty() ? build_utc_timestamp()
                                              : context.timestamp},
  };
  json_output["build_manifest"] =
      context.build_manifest.is_object()
          ? context.build_manifest
          : unavailable_build_manifest_json();
  json_output["environment"] = environment_json(context);

  json_output[JsonKeys::CONFIGURATION] = {
      {JsonKeys::LATENCY_STRIDE_BYTES, context.stride_bytes},
      {"latency_chain_mode_requested",
       latency_chain_mode_to_string(context.config.latency_chain_mode)},
      {JsonKeys::LATENCY_CHAIN_MODE,
       latency_chain_mode_to_string(effective_chain_mode)},
      {"chain_mode_comparability",
       "compare only results with identical effective chain mode; increasing-page modes are order/prefetch-sensitive"},
      {JsonKeys::TLB_DENSITY,
       tlb_sweep_density_to_string(context.config.tlb_sweep_density)},
      {"runtime_profile", runtime_profile_name},
      {"base_seed_uint64_decimal", decimal_string(context.config.tlb_seed)},
      {"seed_source",
       context.config.user_specified_tlb_seed ? "user" : "generated"},
      {"seed_encoding", "uint64-decimal-string"},
      {"seed_derivation",
       {{"measurement_task",
         "splitmix64(splitmix64(splitmix64(base_seed xor pass) xor round_index) xor point_index)"},
        {"chain_layout",
         "splitmix64(task_seed xor layout-domain-constant)"}}},
      {"buffer_size_mb", context.selected_buffer_mb},
      {"output_file", context.config.output_file},
      {"argv", context.config.argv},
      {"non_cacheable", false},
      {"resolved_sources", std::move(resolved_sources)},
      {"schedule_policy", "seeded-cyclic-latin"},
      {"chain_model", "one-node-per-spread-page-with-packed-control"},
      {"translation_delta_definition",
       "same-round spread_latency_ns - packed_latency_ns"},
      {"boundary_signal", "translation_delta_ns"},
      {"changepoint_method", "paired-point-median-bootstrap"},
      {"confidence_interval", "deterministic-percentile-bootstrap-95"},
      {"bootstrap_resamples", 2000},
      {"minimum_effect_ns", 0.5},
      {"persistence_points_required", 2},
      {"independent_validation_required", true},
      {"adaptive_rounds",
       {{"minimum", minimum_rounds},
        {"maximum", maximum_rounds},
        {"ci_width_target_ns", context.runtime_profile.ci_width_target_ns},
        {"bootstrap_resamples",
         context.runtime_profile.convergence_bootstrap_resamples}}},
      {"access_calibration",
       {{"target_duration_ns", context.runtime_profile.target_measurement_ns},
        {"minimum_chain_cycles",
         context.runtime_profile.minimum_chain_cycles},
        {"profile_access_cap",
         context.runtime_profile.maximum_accesses > 0
             ? context.runtime_profile.maximum_accesses
             : context.profile_access_cap},
        {"policy",
         "pilot-timed whole-chain cycles; minimum cycles may exceed profile access cap"}}},
      {"tlb_guard_bytes", context.tlb_guard_bytes},
      {"fine_sweep_added_points", context.fine_sweep_added_points},
      {"base_work_estimate", base_work_estimate_json},
  };

  json_output["memory_budget"] = memory_budget_json(context);
  json_output["buffer_lock"] = {
      {"locked", context.buffer_locked},
      {"errno", context.buffer_lock_errno},
      {"error", context.buffer_lock_error},
      {"policy", "best-effort; continue unlocked on failure"},
  };

  OrderedJson base_points_json = OrderedJson::array();
  for (const TlbSweepPoint& sp : context.sweep_points) {
    if (sp.refinement_source == "base") {
      base_points_json.push_back({
          {"point_index", sp.point_index},
          {"locality_bytes", sp.locality_bytes},
          {"requested_pages", sp.requested_pages},
          {"effective_pages", sp.effective_pages},
          {"stride_bytes", sp.stride_bytes},
      });
    }
  }
  const size_t planned_buf_bytes = NumericUtils::saturating_multiply(
      context.selected_buffer_mb, Constants::BYTES_PER_MB);
  OrderedJson resolved_buf_json;
  if (context.buffer_evidence != nullptr &&
      (context.buffer_evidence->requested_bytes > 0 || planned_buf_bytes == 0)) {
    resolved_buf_json = buffer_evidence_json(*context.buffer_evidence);
  } else {
    AllocatedBufferEvidence fallback_buf;
    fallback_buf.requested_bytes = planned_buf_bytes;
    fallback_buf.mapped_bytes = planned_buf_bytes;
    fallback_buf.madvise_advice = 3;
    fallback_buf.madvise_applied = planned_buf_bytes > 0;
    resolved_buf_json = buffer_evidence_json(fallback_buf);
  }
  json_output["resolved_plan"] = {
      {"valid", context.selected_buffer_mb > 0},
      {"reason_code",
       context.selected_buffer_mb > 0 ? "valid" : "insufficient-memory"},
      {"plan_identity",
       std::string(kTlbWorkPlanIdentityVersion) + "|" + runtime_profile_name},
      {"selected_buffer_mb", context.selected_buffer_mb},
      {"buffer", std::move(resolved_buf_json)},
      {"base_sweep_points", std::move(base_points_json)},
      {"base_work_estimate", base_work_estimate_json},
  };

  const size_t validation_record_count = static_cast<size_t>(std::count_if(
      context.measurement_records.begin(), context.measurement_records.end(),
      [](const TlbMeasurementRecord& record) {
        return record.pass == TlbMeasurementPass::Validation;
      }));
  const bool validation_required = context.validation_planned_points > 0;
  const bool analysis_complete = (normalized_status == "complete");
  bool reported_validation_complete = false;
  std::string validation_status = "not-run";
  if (!validation_required && analysis_complete) {
    reported_validation_complete = true;
    validation_status = "not-required";
  } else if (validation_required && context.validation_complete &&
             context.validation_measured_points ==
                 context.validation_planned_points) {
    reported_validation_complete = true;
    validation_status = "complete";
  } else if (validation_record_count > 0) {
    validation_status =
        normalized_status == "interrupted" ? "interrupted" : "partial";
  }
  const size_t total_planned_points =
      context.planned_points > std::numeric_limits<size_t>::max() -
                                   context.validation_planned_points
          ? std::numeric_limits<size_t>::max()
          : context.planned_points + context.validation_planned_points;
  const size_t maximum_planned_measurements =
      maximum_rounds != 0 &&
              total_planned_points >
                  std::numeric_limits<size_t>::max() / maximum_rounds
          ? std::numeric_limits<size_t>::max()
          : total_planned_points * maximum_rounds;
  const size_t minimum_planned_measurements =
      minimum_rounds != 0 &&
              total_planned_points >
                  std::numeric_limits<size_t>::max() / minimum_rounds
          ? std::numeric_limits<size_t>::max()
          : total_planned_points * minimum_rounds;
  const size_t completed_base_validation_records =
      static_cast<size_t>(std::count_if(
          context.measurement_records.begin(),
          context.measurement_records.end(),
          [](const TlbMeasurementRecord& record) {
            return record.pass != TlbMeasurementPass::LargeLocality;
          }));
  const size_t completed_large_locality_records =
      context.measurement_records.size() - completed_base_validation_records;
  const size_t completed_base_validation_pairs =
      static_cast<size_t>(std::count_if(
          context.measurement_records.begin(),
          context.measurement_records.end(),
          [](const TlbMeasurementRecord& record) {
            return record.pass != TlbMeasurementPass::LargeLocality &&
                   record.status == "measured" && record.paired.available;
          }));
  const size_t completed_large_locality_pairs =
      static_cast<size_t>(std::count_if(
          context.measurement_records.begin(),
          context.measurement_records.end(),
          [](const TlbMeasurementRecord& record) {
            return record.pass == TlbMeasurementPass::LargeLocality &&
                   record.status == "measured" && record.paired.available;
          }));
  const size_t total_completed_pairs =
      completed_base_validation_pairs >
              std::numeric_limits<size_t>::max() -
                  completed_large_locality_pairs
          ? std::numeric_limits<size_t>::max()
          : completed_base_validation_pairs + completed_large_locality_pairs;
  const auto raw_measurement_count = [](size_t pair_count) {
    return pair_count > std::numeric_limits<size_t>::max() / 2
               ? std::numeric_limits<size_t>::max()
               : pair_count * 2;
  };

  json_output["counters"] = {
      {"planned_points", context.planned_points},
      {"measured_points", context.measured_points},
      {"validation_planned_points", context.validation_planned_points},
      {"validation_measured_points", context.validation_measured_points},
      {"validation_required", validation_required},
      {"validation_status", validation_status},
      {"validation_complete", reported_validation_complete},
      {"rounds_per_pass",
       {{"minimum", minimum_rounds},
        {"maximum", maximum_rounds},
        {"adaptive", context.runtime_profile.max_rounds > 0}}},
      {"minimum_planned_base_validation_pairs", minimum_planned_measurements},
      {"maximum_planned_base_validation_pairs", maximum_planned_measurements},
      {"planned_base_validation_pairs", maximum_planned_measurements},
      {"planned_base_validation_raw_measurements",
       raw_measurement_count(maximum_planned_measurements)},
      {"completed_base_validation_measurement_records",
       completed_base_validation_records},
      {"completed_base_validation_pairs", completed_base_validation_pairs},
      {"completed_base_validation_raw_measurements",
       raw_measurement_count(completed_base_validation_pairs)},
      {"completed_large_locality_measurement_records",
       completed_large_locality_records},
      {"completed_large_locality_pairs", completed_large_locality_pairs},
      {"completed_large_locality_raw_measurements",
       raw_measurement_count(completed_large_locality_pairs)},
      {"total_completed_measurement_records",
       context.measurement_records.size()},
      {"total_completed_measurement_pairs", total_completed_pairs},
      {"total_completed_raw_measurements",
       raw_measurement_count(total_completed_pairs)},
      {"measurement_counter_scope",
       {{"base_validation", "base and validation passes"},
        {"large_locality", "large-locality pass"},
        {"total", "all serialized measurement passes"}}},
  };

  OrderedJson pass_summaries_json = OrderedJson::array();
  for (const TlbPassExecutionSummary& summary : context.pass_summaries) {
    const char* pass_status = "complete";
    const char* completion_reason =
        summary.converged ? "ci-target-reached" : "maximum-rounds-reached";
    if (summary.status == TlbScheduleExecutionStatus::Interrupted) {
      pass_status = "interrupted";
      completion_reason = "interrupted";
    } else if (summary.status == TlbScheduleExecutionStatus::Error) {
      pass_status = "failed";
      completion_reason = "measurement-failed";
    }
    pass_summaries_json.push_back({
        {"pass", tlb_measurement_pass_to_string(summary.pass)},
        {"point_count", summary.point_count},
        {"rounds_completed", summary.rounds_completed},
        {"converged", summary.converged},
        {"status", pass_status},
        {"completion_reason", completion_reason},
    });
  }
  json_output["pass_summaries"] = std::move(pass_summaries_json);

  OrderedJson measurement_records_json = OrderedJson::array();
  for (const TlbMeasurementRecord& record : context.measurement_records) {
    measurement_records_json.push_back(
        build_tlb_measurement_record_json(record));
  }
  json_output["measurement_records"] = std::move(measurement_records_json);

  OrderedJson sweep_json = OrderedJson::array();
  for (size_t i = 0; i < context.localities_bytes.size(); ++i) {
    OrderedJson point;
    point["locality_bytes"] = context.localities_bytes[i];
    point["locality_kb"] =
        context.localities_bytes[i] / Constants::BYTES_PER_KB;
    const auto planned_point = std::find_if(
        context.sweep_points.begin(), context.sweep_points.end(),
        [&](const TlbSweepPoint& candidate) {
          return candidate.locality_bytes == context.localities_bytes[i];
        });
    if (planned_point != context.sweep_points.end()) {
      point["point_index"] = planned_point->point_index;
      point["requested_pages"] = planned_point->requested_pages;
      point["effective_pages"] = planned_point->effective_pages;
      point["stride_bytes"] = planned_point->stride_bytes;
      point["refinement_source"] = planned_point->refinement_source;
      point["bracket_lower_bytes"] = planned_point->bracket_lower_bytes;
      point["bracket_upper_bytes"] = planned_point->bracket_upper_bytes;
    }
    point["measurements"] = OrderedJson::array();
    std::vector<double> spread_latencies_ns;
    std::vector<double> packed_latencies_ns;
    std::vector<double> translation_deltas_ns;
    std::vector<double> validation_spread_latencies_ns;
    std::vector<double> validation_packed_latencies_ns;
    std::vector<double> validation_translation_deltas_ns;
    bool physical_metadata_added = false;
    for (const TlbMeasurementRecord& record : context.measurement_records) {
      if (record.pass == TlbMeasurementPass::LargeLocality ||
          record.locality_bytes != context.localities_bytes[i]) {
        continue;
      }
      point["measurements"].push_back(build_tlb_measurement_record_json(record));
      if (record.status != "measured" || !record.paired.available) {
        continue;
      }
      if (record.pass == TlbMeasurementPass::Validation) {
        validation_spread_latencies_ns.push_back(
            record.paired.spread.latency_ns);
        validation_packed_latencies_ns.push_back(
            record.paired.packed.latency_ns);
        validation_translation_deltas_ns.push_back(
            record.paired.translation_delta_ns);
      } else {
        spread_latencies_ns.push_back(record.paired.spread.latency_ns);
        packed_latencies_ns.push_back(record.paired.packed.latency_ns);
        translation_deltas_ns.push_back(record.paired.translation_delta_ns);
      }
      if (!physical_metadata_added) {
        point["actual_pages"] = record.paired.spread.diagnostics.actual_pages;
        point["packed_actual_pages"] =
            record.paired.packed.diagnostics.actual_pages;
        point["pointer_nodes"] = record.paired.spread.diagnostics.node_count;
        point["spread_pointers_per_page_max"] =
            record.paired.spread.diagnostics.max_nodes_per_page;
        point["packed_pointers_per_page_max"] =
            record.paired.packed.diagnostics.max_nodes_per_page;
        point["actual_unique_cache_lines"] =
            record.paired.spread.diagnostics.unique_cache_lines;
        point["spread_chain"] = build_tlb_chain_diagnostics_json(
            record.paired.spread.diagnostics);
        point["packed_chain"] = build_tlb_chain_diagnostics_json(
            record.paired.packed.diagnostics);
        physical_metadata_added = true;
      }
    }
    if (!spread_latencies_ns.empty()) {
      const TlbPairedPointSummary summary = summarize_tlb_paired_point(
          context.measurement_records, context.localities_bytes[i],
          {TlbMeasurementPass::Base, TlbMeasurementPass::Refinement});
      point["spread_loop_latencies_ns"] = spread_latencies_ns;
      point["packed_loop_latencies_ns"] = packed_latencies_ns;
      point["translation_deltas_ns"] = translation_deltas_ns;
      if (summary.available) {
        point["spread_p50_latency_ns"] = summary.spread_p50_ns;
        point["packed_p50_latency_ns"] = summary.packed_p50_ns;
        point["translation_delta_p50_ns"] = summary.translation_delta_p50_ns;
        point["active_cache_line_footprint_bytes"] =
            summary.active_cache_line_footprint_bytes;
        point["short_cycle_diagnostic"] = summary.short_cycle_diagnostic;
      }
      point["translation_delta_definition"] =
          "same-round spread_latency_ns - packed_latency_ns";
    }
    if (!validation_translation_deltas_ns.empty()) {
      point["validation_spread_loop_latencies_ns"] =
          validation_spread_latencies_ns;
      point["validation_packed_loop_latencies_ns"] =
          validation_packed_latencies_ns;
      point["validation_translation_deltas_ns"] =
          validation_translation_deltas_ns;
      point["validation_translation_delta_p50_ns"] =
          median_values(validation_translation_deltas_ns);
    }
    sweep_json.push_back(std::move(point));
  }
  json_output["sweep"] = std::move(sweep_json);

  if (conclusions_valid) {
    json_output["l1_tlb_detection"] =
        build_tlb_boundary_json(context.l1_boundary, context.l1_entries);
    if (context.l1_boundary.detected) {
      json_output["l1_tlb_detection"]["inferred_entries_min"] =
          context.l1_entries_min;
      json_output["l1_tlb_detection"]["inferred_entries_max"] =
          context.l1_entries_max;
      json_output["l1_tlb_detection"]["primary_result"] =
          "inferred_entries_min..inferred_entries_max";
    }

    json_output["l2_tlb_detection"] =
        build_tlb_boundary_json(context.l2_boundary, context.l2_entries);
    if (context.l2_boundary.detected) {
      json_output["l2_tlb_detection"]["inferred_entries_min"] =
          context.l2_entries_min;
      json_output["l2_tlb_detection"]["inferred_entries_max"] =
          context.l2_entries_max;
      json_output["l2_tlb_detection"]["primary_result"] =
          "inferred_entries_min..inferred_entries_max";
    }

    json_output["private_cache_knee"] = build_private_cache_knee_json(
        context.private_cache_knee, context.private_cache_interference_elevated,
        context.private_cache_to_l1_distance_bytes,
        context.private_cache_to_l1_distance_pages);
  } else {
    const OrderedJson suppressed = {
        {"detected", false},
        {"reason", "analysis incomplete; conclusions suppressed"}};
    json_output["l1_tlb_detection"] = suppressed;
    json_output["l2_tlb_detection"] = suppressed;
    json_output["private_cache_knee"] = suppressed;
  }

  const bool large_locality_comparison_available =
      conclusions_valid && context.page_walk_comparison_completed;
  const TlbPairedPointSummary large_locality_summary =
      summarize_tlb_paired_point(context.measurement_records,
                                 context.page_walk_comparison_locality_bytes,
                                 {TlbMeasurementPass::LargeLocality});
  const bool large_locality_paired_available =
      large_locality_comparison_available && large_locality_summary.available;
  OrderedJson large_locality_paired = {
      {"available", large_locality_paired_available},
      {"comparison_locality_mb",
       context.page_walk_comparison_locality_bytes / Constants::BYTES_PER_MB},
      {"translation_delta_definition",
       "median of same-round (spread_latency_ns - packed_latency_ns)"},
      {"interpretation",
       "cache-hot paired translation stress; not DRAM latency and not an isolated page-table-walk cost"}};
  if (large_locality_paired_available) {
    large_locality_paired["spread_p50_ns"] =
        large_locality_summary.spread_p50_ns;
    large_locality_paired["packed_p50_ns"] =
        large_locality_summary.packed_p50_ns;
    large_locality_paired["translation_delta_p50_ns"] =
        large_locality_summary.translation_delta_p50_ns;
    large_locality_paired["spread_actual_pages"] =
        large_locality_summary.spread_actual_pages;
    large_locality_paired["packed_actual_pages"] =
        large_locality_summary.packed_actual_pages;
    large_locality_paired["unique_cache_lines"] =
        large_locality_summary.unique_cache_lines;
    large_locality_paired["active_cache_line_footprint_bytes"] =
        large_locality_summary.active_cache_line_footprint_bytes;
    large_locality_paired["pointer_nodes"] = large_locality_summary.node_count;
    large_locality_paired["measurements"] = OrderedJson::array();
    for (const TlbMeasurementRecord& record : context.measurement_records) {
      if (record.pass == TlbMeasurementPass::LargeLocality) {
        large_locality_paired["measurements"].push_back(
            build_tlb_measurement_record_json(record));
      }
    }
  } else if (!conclusions_valid) {
    large_locality_paired["reason"] =
        "analysis incomplete; paired comparison suppressed";
  } else if (!context.can_measure_page_walk_penalty) {
    large_locality_paired["reason"] =
        "requires at least 512 MiB analysis buffer";
  } else {
    large_locality_paired["reason"] =
        "paired comparison measurement did not complete";
  }
  json_output["large_locality_paired_comparison"] =
      std::move(large_locality_paired);

  json_output["status"] = normalized_status;
  json_output["reason_code"] = resolved_reason_code;
  json_output["results_complete"] = context.results_complete;
  json_output["run_accepted"] = run_accepted;
  json_output["conclusions_valid"] = conclusions_valid;
  json_output["interruption_requested"] = context.interruption_requested;
  json_output["diagnostic"] =
      context.diagnostic.empty() ? OrderedJson(nullptr)
                                 : OrderedJson(context.diagnostic);

  OrderedJson comparability = OrderedJson::array();
  comparability.push_back("same-methodology-version");
  comparability.push_back("same-effective-chain-mode");
  comparability.push_back("same-tlb-density-and-stride");
  comparability.push_back("same-software-version");
  comparability.push_back("sufficiently-similar-hardware");
  comparability.push_back("sufficiently-similar-thermal-and-power-state");
  json_output["interpretation"] = {
      {"dram_residency", "unverified"},
      {"cache_residency", "unverified"},
      {"non_cacheable_requested", false},
      {"latency_interpretation",
       "cache-hot pointer-chain timings; virtual locality is not the active data footprint; values are not direct DRAM latency"},
      {"chain_mode_comparability",
       "compare only results with identical effective chain mode; increasing-page modes are order/prefetch-sensitive"},
      {"comparability_requires", std::move(comparability)},
  };

  const size_t effective_interval =
      context.snapshot_interval_loops > 0
          ? context.snapshot_interval_loops
          : calculate_bounded_snapshot_interval_loops(
                std::max<size_t>(1, context.pass_summaries.size()));
  json_output["checkpoint_lifecycle"] =
      build_checkpoint_lifecycle_json(CheckpointLifecycleState{
          context.checkpoint_failed,
          context.prior_file_writer_attempts,
          context.prior_successful_file_writes,
          context.snapshot_request.empty() ? "terminal"
                                           : context.snapshot_request,
          effective_interval,
      });

  OrderedJson warnings_json = OrderedJson::array();
  for (const std::string& w : collect_tlb_quality_warning_tokens(context)) {
    warnings_json.push_back(w);
  }
  json_output["quality_warnings"] = std::move(warnings_json);
  json_output[JsonKeys::EXECUTION_TIME_SEC] = context.total_execution_time_sec;

  return json_output;
}

int save_tlb_analysis_to_json(const TlbAnalysisJsonContext& context) {
  if (context.config.output_file.empty()) {
    return EXIT_SUCCESS;
  }

  const OrderedJson json_output = build_tlb_analysis_json(context);

  std::filesystem::path file_path(context.config.output_file);
  if (file_path.is_relative()) {
    file_path = std::filesystem::current_path() / file_path;
  }

  return write_json_to_file(file_path, json_output);
}
