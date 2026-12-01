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
 * @file core_to_core_latency_internal.h
 * @brief Internal runner interfaces for standalone core-to-core latency mode
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#ifndef CORE_TO_CORE_LATENCY_INTERNAL_H
#define CORE_TO_CORE_LATENCY_INTERNAL_H

#include <cstdint>
#include <functional>
#include <mach/mach_time.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/audit/host_environment.h"
#include "core/timing/timer.h"
#include "core_to_core/core_to_core_latency.h"
#include "third_party/nlohmann/json.hpp"

class ProgressReporter;

struct ScenarioDescriptor {
  std::string name;
  bool apply_affinity = false;
  int initiator_affinity_tag = 0;
  int responder_affinity_tag = 0;
};

struct ScenarioMeasurement {
  CoreToCoreMeasurementStatus status = CoreToCoreMeasurementStatus::NotRun;
  std::string status_reason;
  double round_trip_ns = 0.0;
  double headline_elapsed_seconds = 0.0;
  std::optional<MachTimingSnapshot> headline_cpu_raw;
  std::string duration_quality;
  std::vector<double> samples_ns;
  std::vector<uint64_t> sample_window_delta_ticks;
  ThreadHintStatus initiator_hint;
  ThreadHintStatus responder_hint;
};

struct CoreToCoreFailureInjection {
  bool fail_timer_creation = false;
  bool fail_responder_startup = false;
  bool fail_initiator_startup = false;
};

/** @brief Deterministic test-hook table for core-to-core runner orchestration tests. */
struct CoreToCoreRunnerTestHooks {
  std::function<bool(const ScenarioDescriptor& scenario,
                     const CoreToCoreWorkPlan& work_plan,
                     int sample_count,
                     ScenarioMeasurement& out_measurement)>
      execute_scenario_override;
  std::function<bool()> stop_requested;
  std::function<void(size_t loop_index,
                     size_t order_position,
                     const ScenarioDescriptor& scenario)>
      before_measurement_hook;
  std::optional<bool> persists_checkpoints_override;
  std::function<std::pair<size_t, size_t>()> observe_file_writes_override;
  std::function<int(const nlohmann::ordered_json& payload, bool announce_success)>
      write_checkpoint_override;
  std::function<AuditHostEnvironmentSnapshot()> capture_environment;
  std::function<nlohmann::ordered_json()> build_manifest;
  std::function<double()> elapsed_seconds;
  std::function<std::string()> utc_timestamp;
  std::optional<mach_timebase_info_data_t> timebase_override;
  ProgressReporter* progress = nullptr;
};

std::string classify_core_to_core_duration_quality(double elapsed_seconds);

std::vector<size_t> build_core_to_core_scenario_order(size_t scenario_count, size_t loop_index);

/**
 * @brief Append one audit record and aggregate only values from a measured loop.
 *
 * The record's sample range counts exactly the samples appended to the scenario's
 * pooled sample array. Invalid and failed measurements retain their audit status
 * but claim an empty sample range even if diagnostic sample data is present.
 */
void append_core_to_core_loop_record(CoreToCoreLatencyScenarioResult& scenario_result, size_t loop_index,
                                     size_t order_position, const ScenarioMeasurement& measurement);

bool build_core_to_core_work_plan(double pilot_elapsed_seconds, CoreToCoreWorkPlan& out_plan);

bool execute_single_scenario(const ScenarioDescriptor& scenario, const CoreToCoreWorkPlan& work_plan, int sample_count,
                             ScenarioMeasurement& out_measurement,
                             const CoreToCoreFailureInjection* failure_injection = nullptr);

/**
 * @brief Run core-to-core orchestration with optional session, collection buffer, and test hooks.
 */
int run_core_to_core_latency_with_hooks(const CoreToCoreLatencyConfig& config,
                                        JsonOutputSession* output_session,
                                        nlohmann::ordered_json* collected_json,
                                        const CoreToCoreRunnerTestHooks* hooks = nullptr);

#endif  // CORE_TO_CORE_LATENCY_INTERNAL_H
