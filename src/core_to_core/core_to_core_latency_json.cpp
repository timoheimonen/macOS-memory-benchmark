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
 * @file core_to_core_latency_json.cpp
 * @brief JSON serialization for standalone core-to-core latency mode (Schema 3)
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 *
 * Builds unified Schema 3 JSON output for cache-line handoff measurements,
 * Mach raw-tick timing evidence, host environment snapshots, build manifest,
 * bounded checkpoint lifecycle, and scheduler-hint diagnostics.
 */

#include "core_to_core/core_to_core_latency_json.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "core/audit/checkpoint_policy.h"
#include "core/config/version.h"
#include "output/json/json_output/json_output_api.h"
#include "utils/descriptive_statistics.h"
#include "utils/json_utils.h"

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

OrderedJson statistics_json(const std::vector<double>& values) {
  if (values.empty()) {
    return nullptr;
  }
  const DescriptiveStatistics stats = calculate_descriptive_statistics(values);
  OrderedJson out;
  out["sample_count"] = stats.sample_count;
  out["average"] = finite_or_null(stats.average);
  out["min"] = finite_or_null(stats.min);
  out["max"] = finite_or_null(stats.max);
  out["median"] = finite_or_null(stats.median);
  out["p90"] = finite_or_null(stats.p90);
  out["p95"] = finite_or_null(stats.p95);
  out["p99"] = finite_or_null(stats.p99);
  out["stddev"] = finite_or_null(stats.stddev);
  out["coefficient_of_variation_pct"] =
      stats.coefficient_of_variation_defined ? finite_or_null(stats.coefficient_of_variation_pct)
                                           : OrderedJson(nullptr);
  out["median_absolute_deviation"] = finite_or_null(stats.median_absolute_deviation);
  return out;
}

OrderedJson build_thread_hint_json(const ThreadHintStatus& hint_status) {
  OrderedJson hint_json;
  hint_json["qos_applied"] = hint_status.qos_applied;
  hint_json["qos_code"] = hint_status.qos_code;
  hint_json["affinity_requested"] = hint_status.affinity_requested;
  hint_json["affinity_applied"] = hint_status.affinity_applied;
  hint_json["affinity_code"] = hint_status.affinity_code;
  hint_json["affinity_tag"] = hint_status.affinity_tag;
  return hint_json;
}

OrderedJson build_work_plan_json(const CoreToCoreWorkPlan& work_plan) {
  return {
      {"calibrated", work_plan.calibrated},
      {"calibration_warmup_round_trips", work_plan.calibration_warmup_round_trips},
      {"calibration_round_trips", work_plan.calibration_round_trips},
      {"calibration_elapsed_seconds",
       work_plan.calibrated ? finite_or_null(work_plan.calibration_elapsed_seconds) : OrderedJson(nullptr)},
      {"calibration_round_trip_ns",
       work_plan.calibrated ? finite_or_null(work_plan.calibration_round_trip_ns) : OrderedJson(nullptr)},
      {"warmup_round_trips", work_plan.warmup_round_trips},
      {"headline_round_trips", work_plan.headline_round_trips},
      {"sample_window_round_trips", work_plan.sample_window_round_trips},
  };
}

OrderedJson build_loop_record_json(const CoreToCoreLoopRecord& record) {
  OrderedJson delta_ticks = OrderedJson::array();
  for (uint64_t dt : record.sample_window_delta_ticks) {
    delta_ticks.push_back(decimal_string(dt));
  }

  OrderedJson loop_json;
  loop_json["loop_index"] = record.loop_index;
  loop_json["order_position"] = record.order_position;
  loop_json["status"] = core_to_core_measurement_status_to_string(record.status);
  loop_json["status_reason"] =
      record.status_reason.empty() ? OrderedJson(nullptr) : OrderedJson(record.status_reason);
  loop_json["headline_elapsed_seconds"] =
      record.headline_elapsed_seconds.has_value() ? finite_or_null(*record.headline_elapsed_seconds)
                                                  : OrderedJson(nullptr);
  loop_json["headline_cpu_raw"] = cpu_raw_json(record.headline_cpu_raw);
  loop_json["round_trip_ns"] =
      record.round_trip_ns.has_value() ? finite_or_null(*record.round_trip_ns) : OrderedJson(nullptr);
  loop_json["one_way_estimate_ns"] =
      record.round_trip_ns.has_value() ? finite_or_null(*record.round_trip_ns * 0.5) : OrderedJson(nullptr);
  loop_json["duration_quality"] =
      record.duration_quality.empty() ? OrderedJson(nullptr) : OrderedJson(record.duration_quality);
  loop_json["sample_window_range"] = {
      {"start_index", record.sample_start_index},
      {"count", record.completed_sample_windows},
  };
  loop_json["sample_window_delta_ticks"] = std::move(delta_ticks);
  loop_json["thread_hints"] = {
      {"initiator", build_thread_hint_json(record.initiator_hint)},
      {"responder", build_thread_hint_json(record.responder_hint)},
  };
  return loop_json;
}

OrderedJson build_scenario_thread_hints_json(const CoreToCoreLatencyScenarioResult& scenario_result) {
  bool has_measured = false;
  bool all_init_qos = true;
  bool all_resp_qos = true;
  bool all_init_aff = scenario_result.affinity_requested;
  bool all_resp_aff = scenario_result.affinity_requested;

  for (const CoreToCoreLoopRecord& record : scenario_result.loop_records) {
    if (record.status != CoreToCoreMeasurementStatus::Measured) {
      continue;
    }
    has_measured = true;
    all_init_qos = all_init_qos && record.initiator_hint.qos_applied;
    all_resp_qos = all_resp_qos && record.responder_hint.qos_applied;
    if (scenario_result.affinity_requested) {
      all_init_aff = all_init_aff && record.initiator_hint.affinity_applied;
      all_resp_aff = all_resp_aff && record.responder_hint.affinity_applied;
    }
  }

  if (!has_measured) {
    all_init_qos = false;
    all_resp_qos = false;
    all_init_aff = false;
    all_resp_aff = false;
  }

  return {
      {"qos_requested", true},
      {"affinity_requested", scenario_result.affinity_requested},
      {"initiator_affinity_tag", scenario_result.initiator_affinity_tag},
      {"responder_affinity_tag", scenario_result.responder_affinity_tag},
      {"all_measured_initiator_qos_applied", all_init_qos},
      {"all_measured_responder_qos_applied", all_resp_qos},
      {"all_measured_initiator_affinity_applied", all_init_aff},
      {"all_measured_responder_affinity_applied", all_resp_aff},
  };
}

OrderedJson build_scenario_json(const CoreToCoreLatencyScenarioResult& scenario_result) {
  OrderedJson scenario_json;
  scenario_json["name"] = scenario_result.scenario_name;
  scenario_json["status"] = core_to_core_measurement_status_to_string(scenario_result.status);
  scenario_json["status_reason"] =
      scenario_result.status_reason.empty() ? OrderedJson(nullptr) : OrderedJson(scenario_result.status_reason);
  scenario_json["planned_loops"] = scenario_result.planned_loops;
  scenario_json["completed_loops"] = scenario_result.completed_loops;
  scenario_json["work_plan"] = build_work_plan_json(scenario_result.work_plan);
  scenario_json["calibration_cpu_raw"] = cpu_raw_json(scenario_result.calibration_cpu_raw);

  OrderedJson round_trip_values = OrderedJson::array();
  for (double val : scenario_result.loop_round_trip_ns) {
    round_trip_values.push_back(finite_or_null(val));
  }
  const OrderedJson headline_stats = statistics_json(scenario_result.loop_round_trip_ns);
  scenario_json["round_trip_ns"] = {
      {JsonKeys::VALUES, std::move(round_trip_values)},
      {JsonKeys::STATISTICS, headline_stats},
  };
  if (!scenario_result.loop_round_trip_ns.empty()) {
    scenario_json["headline_round_trip_ns"] = headline_stats["median"];
  } else {
    scenario_json["headline_round_trip_ns"] = nullptr;
  }
  scenario_json["headline_statistic"] = "median-p50";

  std::vector<double> one_way_values_vec;
  one_way_values_vec.reserve(scenario_result.loop_round_trip_ns.size());
  OrderedJson one_way_values = OrderedJson::array();
  for (double round_trip_ns : scenario_result.loop_round_trip_ns) {
    const double one_way = round_trip_ns * 0.5;
    one_way_values_vec.push_back(one_way);
    one_way_values.push_back(finite_or_null(one_way));
  }
  scenario_json["one_way_estimate_ns"] = {
      {JsonKeys::VALUES, std::move(one_way_values)},
      {JsonKeys::STATISTICS, statistics_json(one_way_values_vec)},
  };

  OrderedJson sample_values = OrderedJson::array();
  for (double val : scenario_result.sample_round_trip_ns) {
    sample_values.push_back(finite_or_null(val));
  }
  scenario_json[JsonKeys::SAMPLES_NS] = {
      {JsonKeys::VALUES, std::move(sample_values)},
      {JsonKeys::STATISTICS, statistics_json(scenario_result.sample_round_trip_ns)},
  };

  scenario_json["thread_hints"] = build_scenario_thread_hints_json(scenario_result);

  OrderedJson loop_records = OrderedJson::array();
  for (const CoreToCoreLoopRecord& record : scenario_result.loop_records) {
    loop_records.push_back(build_loop_record_json(record));
  }
  scenario_json["loop_records"] = std::move(loop_records);

  return scenario_json;
}

bool affinity_hint_comparison_interpretable(const std::vector<CoreToCoreLatencyScenarioResult>& scenario_results) {
  bool observed_requested_hint = false;
  for (const CoreToCoreLatencyScenarioResult& scenario : scenario_results) {
    for (const CoreToCoreLoopRecord& record : scenario.loop_records) {
      if (record.status != CoreToCoreMeasurementStatus::Measured) {
        continue;
      }
      if (!record.initiator_hint.affinity_requested && !record.responder_hint.affinity_requested) {
        continue;
      }
      observed_requested_hint = true;
      if (!record.initiator_hint.affinity_applied || !record.responder_hint.affinity_applied) {
        return false;
      }
    }
  }
  return observed_requested_hint;
}

OrderedJson configuration_json(const CoreToCoreLatencyConfig& config,
                               size_t warmup_round_trips,
                               size_t headline_round_trips,
                               size_t sample_window_round_trips) {
  OrderedJson resolved_sources;
  resolved_sources["count"] =
      config.swept_loop_count ? "sweep" : (config.user_specified_loop_count ? "explicit" : "default");
  resolved_sources["latency_samples"] =
      config.swept_latency_samples ? "sweep" : (config.user_specified_latency_samples ? "explicit" : "default");

  OrderedJson out;
  out[JsonKeys::LOOP_COUNT] = config.loop_count;
  out["latency_samples"] = config.latency_sample_count;
  out["minimum_warmup_round_trips"] = warmup_round_trips;
  out["minimum_headline_round_trips"] = headline_round_trips;
  out["minimum_sample_window_round_trips"] = sample_window_round_trips;
  out["maximum_round_trips_per_phase"] = Constants::CORE_TO_CORE_MAX_ROUND_TRIPS;
  out["calibration_warmup_round_trips"] = Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS;
  out["calibration_round_trips"] = Constants::CORE_TO_CORE_CALIBRATION_ROUND_TRIPS;
  out["warmup_target_seconds"] = Constants::CORE_TO_CORE_WARMUP_TARGET_SECONDS;
  out["headline_target_seconds"] = Constants::CORE_TO_CORE_HEADLINE_TARGET_SECONDS;
  out["headline_duration_window_seconds"] = {
      {"minimum", Constants::CORE_TO_CORE_HEADLINE_MIN_SECONDS},
      {"maximum", Constants::CORE_TO_CORE_HEADLINE_MAX_SECONDS},
  };
  out["sample_window_target_seconds"] = Constants::CORE_TO_CORE_SAMPLE_TARGET_SECONDS;
  out["scenario_schedule"] = Constants::CORE_TO_CORE_SCHEDULE_POLICY;
  out["headline_aggregate"] = "median-p50";
  out["repeatability_cv_warning_pct"] = Constants::CORE_TO_CORE_CV_WARNING_PCT;
  out["output_file"] = config.output_file;
  out["argv"] = config.argv;
  out["resolved_sources"] = std::move(resolved_sources);
  return out;
}

OrderedJson environment_snapshot_json(const AuditHostEnvironmentSnapshot& snap) {
  OrderedJson out;
  out["thermal_state"] = snap.thermal_state.empty() ? "unavailable" : snap.thermal_state;
  out["low_power_mode_available"] = snap.low_power_mode_available;
  out["low_power_mode_enabled"] =
      snap.low_power_mode_available ? OrderedJson(snap.low_power_mode_enabled) : OrderedJson(nullptr);
  out["physical_memory_bytes"] =
      snap.physical_memory_bytes == 0 ? OrderedJson(nullptr) : decimal_string(snap.physical_memory_bytes);
  return out;
}

OrderedJson environment_json(const CoreToCoreLatencyMetadata& metadata) {
  const int perf_cores = std::max(0, metadata.performance_core_count);
  const int eff_cores = std::max(0, metadata.efficiency_core_count);
  const int logical_cores =
      metadata.logical_core_count > 0 ? metadata.logical_core_count : std::max(1, perf_cores + eff_cores);

  OrderedJson out;
  out["processor_name"] = metadata.cpu_name.empty() ? "unknown" : metadata.cpu_name;
  out["macos_version"] = metadata.macos_version.empty() ? "unknown" : metadata.macos_version;
  out["performance_core_count"] = perf_cores;
  out["efficiency_core_count"] = eff_cores;
  out["logical_core_count"] = logical_cores;
  out["page_size_bytes"] = decimal_string(metadata.page_size_bytes);
  out["l1_data_cache_bytes"] = decimal_string(metadata.l1_data_cache_bytes);
  out["l2_data_cache_bytes"] = decimal_string(metadata.l2_data_cache_bytes);
  out["available_memory_bytes"] =
      metadata.available_memory_bytes == 0 ? OrderedJson(nullptr) : decimal_string(metadata.available_memory_bytes);
  out["available_memory_source"] = metadata.available_memory_source;
  out["main_thread_qos"] = {
      {"requested", metadata.main_thread_qos.requested},
      {"applied", metadata.main_thread_qos.applied},
      {"code", metadata.main_thread_qos.code},
  };
  out["start"] = environment_snapshot_json(metadata.environment_start);
  out["end"] = environment_snapshot_json(metadata.environment_end);
  return out;
}

bool environment_is_non_nominal(const AuditHostEnvironmentSnapshot& snap) noexcept {
  const bool thermal_non_nominal =
      !snap.thermal_state.empty() && snap.thermal_state != "nominal" && snap.thermal_state != "unavailable";
  const bool low_power = snap.low_power_mode_available && snap.low_power_mode_enabled;
  return thermal_non_nominal || low_power;
}

void append_unique_warning(std::vector<std::string>& warnings, std::string token) {
  if (!token.empty() && std::find(warnings.begin(), warnings.end(), token) == warnings.end()) {
    warnings.push_back(std::move(token));
  }
}

}  // namespace

std::vector<std::string> collect_core_to_core_quality_warning_tokens(
    const CoreToCoreLatencyJsonContext& context) {
  std::vector<std::string> warnings;

  if (environment_is_non_nominal(context.metadata.environment_start) ||
      environment_is_non_nominal(context.metadata.environment_end)) {
    append_unique_warning(warnings, "environment-not-nominal");
  }
  if (context.metadata.main_thread_qos.requested && !context.metadata.main_thread_qos.applied) {
    append_unique_warning(warnings, "main-thread-qos-not-applied");
  }
  if (context.results_complete && !context.scenario_order_balance_complete) {
    append_unique_warning(warnings, "scenario-order-not-balanced");
  }

  for (const CoreToCoreLatencyScenarioResult& scenario : context.scenario_results) {
    for (const CoreToCoreLoopRecord& record : scenario.loop_records) {
      if (record.status != CoreToCoreMeasurementStatus::Measured) {
        continue;
      }
      if (!record.initiator_hint.qos_applied || !record.responder_hint.qos_applied) {
        append_unique_warning(warnings, "worker-qos-not-applied");
      }
      if ((record.initiator_hint.affinity_requested && !record.initiator_hint.affinity_applied) ||
          (record.responder_hint.affinity_requested && !record.responder_hint.affinity_applied)) {
        append_unique_warning(warnings, "affinity-hints-not-applied");
      }
      if (!record.duration_quality.empty() && record.duration_quality != "within-target-window") {
        append_unique_warning(warnings, scenario.scenario_name + "-duration-" + record.duration_quality);
      }
    }

    if (scenario.completed_loops >= 3 && scenario.loop_round_trip_ns.size() >= 3) {
      const DescriptiveStatistics stats = calculate_descriptive_statistics(scenario.loop_round_trip_ns);
      if (stats.coefficient_of_variation_defined &&
          stats.coefficient_of_variation_pct > Constants::CORE_TO_CORE_CV_WARNING_PCT) {
        append_unique_warning(warnings, scenario.scenario_name + "-high-cv");
      }
    }
  }

  return warnings;
}

OrderedJson build_core_to_core_latency_json(const CoreToCoreLatencyJsonContext& context) {
  OrderedJson json_output;
  json_output["schema_version"] = Constants::CORE_TO_CORE_JSON_SCHEMA_VERSION;
  json_output["mode"] = Constants::CORE_TO_CORE_JSON_MODE_NAME;
  json_output["methodology_version"] = Constants::CORE_TO_CORE_METHODOLOGY_VERSION;
  json_output["component_identities"] = {
      {"version", Constants::CORE_TO_CORE_COMPONENT_IDENTITY_VERSION},
      {"asm_protocol_version", Constants::CORE_TO_CORE_ASM_PROTOCOL_VERSION},
      {"schedule_policy", Constants::CORE_TO_CORE_SCHEDULE_POLICY},
      {"run_policy_version", Constants::CORE_TO_CORE_RUN_POLICY_VERSION},
  };
  json_output["software"] = {
      {"version", SOFTVERSION},
      {"timestamp",
       context.metadata.timestamp.empty() ? build_utc_timestamp() : context.metadata.timestamp},
  };
  json_output["build_manifest"] = context.metadata.build_manifest.is_object()
                                      ? context.metadata.build_manifest
                                      : unavailable_build_manifest_json();
  json_output[JsonKeys::CONFIGURATION] = configuration_json(
      context.config, context.warmup_round_trips, context.headline_round_trips, context.sample_window_round_trips);

  if (context.mach_timebase.has_value() && context.mach_timebase->numer > 0 && context.mach_timebase->denom > 0) {
    json_output["timing"] = {
        {"mach_timebase",
         {{"numer", context.mach_timebase->numer}, {"denom", context.mach_timebase->denom}}},
    };
  } else {
    json_output["timing"] = {{"mach_timebase", nullptr}};
  }

  OrderedJson scenario_array = OrderedJson::array();
  for (const CoreToCoreLatencyScenarioResult& scenario_result : context.scenario_results) {
    scenario_array.push_back(build_scenario_json(scenario_result));
  }
  json_output["scenarios"] = std::move(scenario_array);

  const std::string resolved_reason_code =
      context.reason_code.empty() ? context.status : context.reason_code;
  const bool run_accepted =
      context.run_accepted && context.status == "complete" && context.results_complete && !context.checkpoint_failed;

  json_output["status"] = context.status;
  json_output["reason_code"] = resolved_reason_code;
  json_output["results_complete"] = context.results_complete;
  json_output["run_accepted"] = run_accepted;
  json_output["counters"] = {
      {"planned_scenarios", context.planned_scenarios},
      {"completed_scenarios", context.completed_scenarios},
      {"planned_loops", context.planned_loops},
      {"attempted_loops", context.attempted_loops},
      {"completed_loops", context.completed_loops},
      {"planned_measurements", context.planned_measurements},
      {"attempted_measurements", context.attempted_measurements},
      {"terminal_measurements", context.terminal_measurements},
      {"measured_measurements", context.measured_measurements},
      {"planned_round_trips", decimal_string(context.planned_round_trips)},
      {"completed_round_trips", decimal_string(context.completed_round_trips)},
  };
  json_output["interruption_requested"] = context.interruption_requested;
  json_output["scenario_order_balance_complete"] = context.scenario_order_balance_complete;
  json_output["diagnostic"] = context.diagnostic.empty() ? OrderedJson(nullptr) : OrderedJson(context.diagnostic);

  OrderedJson comparability = OrderedJson::array();
  comparability.push_back("same-methodology-version");
  comparability.push_back("same-asm-protocol-version");
  comparability.push_back("same-work-plan");
  comparability.push_back("same-software-version");
  comparability.push_back("sufficiently-similar-hardware");
  comparability.push_back("sufficiently-similar-thermal-and-power-state");

  json_output["interpretation"] = {
      {"hard_pinning_supported", Constants::CORE_TO_CORE_JSON_HARD_PINNING_SUPPORTED},
      {"affinity_tags_are_hints", Constants::CORE_TO_CORE_JSON_AFFINITY_TAGS_ARE_HINTS},
      {"affinity_hint_comparison_interpretable",
       run_accepted && affinity_hint_comparison_interpretable(context.scenario_results)},
      {"shared_state_isolation_bytes", Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES},
      {"sample_windows_run_as_separate_pass_after_headline", true},
      {"comparability_requires", std::move(comparability)},
  };
  json_output["checkpoint_lifecycle"] = build_checkpoint_lifecycle_json(CheckpointLifecycleState{
      context.checkpoint_failed,
      context.prior_file_writer_attempts,
      context.prior_successful_file_writes,
      context.snapshot_request,
      context.snapshot_interval_loops,
  });
  json_output["environment"] = environment_json(context.metadata);

  OrderedJson warnings_json = OrderedJson::array();
  for (const std::string& warning : collect_core_to_core_quality_warning_tokens(context)) {
    warnings_json.push_back(warning);
  }
  json_output["quality_warnings"] = std::move(warnings_json);
  json_output[JsonKeys::EXECUTION_TIME_SEC] = finite_or_null(context.total_execution_time_sec);

  return json_output;
}
