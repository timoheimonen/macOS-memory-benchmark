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
 * @file core_to_core_latency_json.h
 * @brief JSON serialization helpers for standalone core-to-core latency mode
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#ifndef CORE_TO_CORE_LATENCY_JSON_H
#define CORE_TO_CORE_LATENCY_JSON_H

#include <cstddef>
#include <cstdint>
#include <mach/mach_time.h>
#include <optional>
#include <string>
#include <vector>

#include "core/audit/build_manifest.h"
#include "core/audit/host_environment.h"
#include "core/config/constants.h"
#include "core/system/benchmark_qos.h"
#include "core_to_core/core_to_core_latency.h"
#include "third_party/nlohmann/json.hpp"

/** Cold-path host, build provenance, and thermal/power audit metadata. */
struct CoreToCoreLatencyMetadata {
  nlohmann::ordered_json build_manifest = unavailable_build_manifest_json();
  std::string timestamp;
  std::string cpu_name;
  std::string macos_version;
  int performance_core_count = 0;
  int efficiency_core_count = 0;
  int logical_core_count = 1;
  size_t page_size_bytes = 0;
  size_t l1_data_cache_bytes = 0;
  size_t l2_data_cache_bytes = 0;
  size_t available_memory_bytes = 0;
  std::string available_memory_source = "unavailable";
  MainThreadQosResult main_thread_qos;
  AuditHostEnvironmentSnapshot environment_start;
  AuditHostEnvironmentSnapshot environment_end;
};

/**
 * Borrowed inputs and terminal counters for one core-to-core schema-v3 build.
 *
 * The referenced configuration, metadata, and scenario vector must outlive the
 * context and remain immutable while it is passed to the builder. The context
 * does not own or copy those inputs.
 */
struct CoreToCoreLatencyJsonContext {
  const CoreToCoreLatencyConfig& config;
  const CoreToCoreLatencyMetadata& metadata;
  std::optional<mach_timebase_info_data_t> mach_timebase;
  size_t warmup_round_trips = Constants::CORE_TO_CORE_WARMUP_ROUND_TRIPS;
  size_t headline_round_trips = Constants::CORE_TO_CORE_HEADLINE_ROUND_TRIPS;
  size_t sample_window_round_trips = Constants::CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS;
  const std::vector<CoreToCoreLatencyScenarioResult>& scenario_results;
  double total_execution_time_sec = 0.0;
  std::string status = "complete";
  std::string reason_code = "complete";
  bool results_complete = false;
  bool run_accepted = false;
  bool interruption_requested = false;
  bool scenario_order_balance_complete = false;
  std::string diagnostic;
  size_t planned_scenarios = 0;
  size_t completed_scenarios = 0;
  size_t planned_loops = 0;
  size_t attempted_loops = 0;
  size_t completed_loops = 0;
  size_t planned_measurements = 0;
  size_t attempted_measurements = 0;
  size_t terminal_measurements = 0;
  size_t measured_measurements = 0;
  uint64_t planned_round_trips = 0;
  uint64_t completed_round_trips = 0;
  bool checkpoint_failed = false;
  size_t prior_file_writer_attempts = 0;
  size_t prior_successful_file_writes = 0;
  std::string snapshot_request = "terminal";
  size_t snapshot_interval_loops = 1;
};

/**
 * Collect deduplicated quality warning tokens for a core-to-core schema-v3 context.
 */
std::vector<std::string> collect_core_to_core_quality_warning_tokens(
    const CoreToCoreLatencyJsonContext& context);

/**
 * Build one core-to-core schema-v3 document without performing I/O.
 *
 * @param context Immutable borrowed inputs, terminal status, and counters.
 * @return An ordered document containing unified schema-v3 provenance,
 *         configuration, Mach timing, scenario evidence, acceptance state,
 *         checkpoint lifecycle, host environment, and quality warnings.
 * @throws std::exception If timestamp, string, vector, or JSON construction
 *         fails.
 * @pre Every reference held by @p context is valid and immutable for the call;
 *      its status and counters describe the supplied scenario results.
 * @note The builder retains no references. It is safe to call concurrently
 *       when each caller keeps the referenced inputs immutable.
 */
nlohmann::ordered_json build_core_to_core_latency_json(
    const CoreToCoreLatencyJsonContext& context);

#endif  // CORE_TO_CORE_LATENCY_JSON_H
