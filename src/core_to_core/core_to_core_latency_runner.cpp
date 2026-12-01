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
 * @file core_to_core_latency_runner.cpp
 * @brief Calibrated and balanced standalone core-to-core handoff benchmark
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#include "core_to_core/core_to_core_latency.h"
#include "core_to_core/core_to_core_latency_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>

#include "asm/asm_functions.h"
#include "core/audit/build_manifest.h"
#include "core/audit/checkpoint_policy.h"
#include "core/audit/host_environment.h"
#include "core/config/constants.h"
#include "core/signal/signal_handler.h"
#include "core/system/page_size.h"
#include "core/system/system_info.h"
#include "core/timing/timer.h"
#include "core_to_core/core_to_core_latency_json.h"
#include "output/console/messages/messages_api.h"
#include "output/console/output_printer.h"
#include "output/console/progress_reporter.h"
#include "output/console/statistics_renderer.h"
#include "output/json/json_output/json_output_session.h"
#include "utils/descriptive_statistics.h"
#include "utils/json_utils.h"
#include "utils/numeric_utils.h"

namespace {

struct alignas(Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES) SharedTurn {
  uint32_t value = Constants::CORE_TO_CORE_INITIATOR_TURN_VALUE;
};

struct alignas(Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES) SharedFlags {
  std::atomic<bool> start{false};
  std::atomic<bool> cancel{false};
  std::atomic<int> ready_threads{0};
};

struct SharedPingPongState {
  SharedTurn turn;
  SharedFlags flags;
};

static_assert(Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES >= 128,
              "Core-to-core shared-state isolation must cover a conservative 128-byte cache line");
static_assert((Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES &
               (Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES - 1)) == 0,
              "Core-to-core shared-state isolation must be a power of two");
static_assert(alignof(SharedTurn) == Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Turn storage must use the dedicated core-to-core alignment");
static_assert(sizeof(SharedTurn) == Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Turn storage must occupy exactly one isolated block");
static_assert(alignof(SharedFlags) == Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Control storage must use the dedicated core-to-core alignment");
static_assert(sizeof(SharedFlags) == Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Control storage must occupy exactly one isolated block");
static_assert(alignof(SharedPingPongState) == Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Shared ping-pong state must preserve the isolated-block alignment");
static_assert(offsetof(SharedPingPongState, turn) == 0, "Turn storage must begin at the first isolated block");
static_assert(offsetof(SharedPingPongState, flags) == Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Turn and control state must occupy distinct isolated blocks");
static_assert(sizeof(SharedPingPongState) == 2 * Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES,
              "Shared ping-pong state must contain exactly two isolated blocks");

bool positive_finite(double value) { return value > 0.0 && std::isfinite(value); }

struct CoreToCoreComputedCounters {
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
};

}  // namespace

std::string classify_core_to_core_duration_quality(double elapsed_seconds) {
  if (!positive_finite(elapsed_seconds)) {
    return "invalid-elapsed";
  }
  if (elapsed_seconds < Constants::CORE_TO_CORE_HEADLINE_MIN_SECONDS) {
    return "below-target-window";
  }
  if (elapsed_seconds > Constants::CORE_TO_CORE_HEADLINE_MAX_SECONDS) {
    return "above-target-window";
  }
  return "within-target-window";
}

namespace {

ThreadHintStatus apply_thread_hints(bool request_affinity, int affinity_tag) {
  ThreadHintStatus status;

  const int qos_result = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  status.qos_applied = (qos_result == KERN_SUCCESS);
  status.qos_code = qos_result;

  status.affinity_requested = request_affinity;
  status.affinity_tag = affinity_tag;
  if (!request_affinity) {
    return status;
  }

  thread_affinity_policy_data_t affinity_policy = {affinity_tag};
  const thread_port_t mach_thread = pthread_mach_thread_np(pthread_self());
  const kern_return_t affinity_result =
      thread_policy_set(mach_thread, THREAD_AFFINITY_POLICY, reinterpret_cast<thread_policy_t>(&affinity_policy),
                        THREAD_AFFINITY_POLICY_COUNT);
  status.affinity_applied = (affinity_result == KERN_SUCCESS);
  status.affinity_code = affinity_result;
  return status;
}

bool wait_for_start_signal(const SharedPingPongState& state) {
  while (!state.flags.start.load(std::memory_order_acquire)) {
    if (state.flags.cancel.load(std::memory_order_acquire)) {
      return false;
    }
  }
  return !state.flags.cancel.load(std::memory_order_acquire);
}

bool calculate_total_responder_round_trips(const CoreToCoreWorkPlan& work_plan, int sample_count,
                                           size_t& out_round_trips) {
  if (sample_count < 0 || work_plan.warmup_round_trips == 0 || work_plan.headline_round_trips == 0 ||
      (sample_count > 0 && work_plan.sample_window_round_trips == 0)) {
    return false;
  }

  size_t total = 0;
  if (!NumericUtils::checked_add(work_plan.warmup_round_trips,
                                 work_plan.headline_round_trips, total)) {
    return false;
  }
  const size_t sample_count_size = static_cast<size_t>(sample_count);
  size_t sample_round_trips = 0;
  if (!NumericUtils::checked_multiply(sample_count_size,
                                      work_plan.sample_window_round_trips,
                                      sample_round_trips) ||
      !NumericUtils::checked_add(total, sample_round_trips, total)) {
    return false;
  }
  out_round_trips = total;
  return true;
}

void run_round_trip_batch(uint32_t* turn_ptr, size_t round_trips) {
  core_to_core_initiator_round_trips_asm(turn_ptr, round_trips, Constants::CORE_TO_CORE_INITIATOR_TURN_VALUE,
                                         Constants::CORE_TO_CORE_RESPONDER_TURN_VALUE);
}

void run_responder_round_trip_batch(uint32_t* turn_ptr, size_t round_trips) {
  core_to_core_responder_round_trips_asm(turn_ptr, round_trips, Constants::CORE_TO_CORE_RESPONDER_TURN_VALUE,
                                         Constants::CORE_TO_CORE_INITIATOR_TURN_VALUE);
}

std::vector<ScenarioDescriptor> build_scenarios() {
  return {
      {Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY, Constants::CORE_TO_CORE_AFFINITY_HINT_DISABLED,
       Constants::CORE_TO_CORE_AFFINITY_TAG_NONE, Constants::CORE_TO_CORE_AFFINITY_TAG_NONE},
      {Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY, Constants::CORE_TO_CORE_AFFINITY_HINT_ENABLED,
       Constants::CORE_TO_CORE_AFFINITY_TAG_PRIMARY, Constants::CORE_TO_CORE_AFFINITY_TAG_PRIMARY},
      {Constants::CORE_TO_CORE_SCENARIO_DIFFERENT_AFFINITY, Constants::CORE_TO_CORE_AFFINITY_HINT_ENABLED,
       Constants::CORE_TO_CORE_AFFINITY_TAG_PRIMARY, Constants::CORE_TO_CORE_AFFINITY_TAG_SECONDARY},
  };
}

CoreToCoreWorkPlan build_calibration_pilot_plan() {
  CoreToCoreWorkPlan plan;
  plan.calibration_warmup_round_trips = Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS;
  plan.calibration_round_trips = Constants::CORE_TO_CORE_CALIBRATION_ROUND_TRIPS;
  plan.warmup_round_trips = Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS;
  plan.headline_round_trips = Constants::CORE_TO_CORE_CALIBRATION_ROUND_TRIPS;
  plan.sample_window_round_trips = Constants::CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS;
  return plan;
}

bool snapshot_matches_timebase(const std::optional<MachTimingSnapshot>& snapshot,
                               uint32_t expected_numer,
                               uint32_t expected_denom) noexcept {
  return snapshot.has_value() && snapshot->numer > 0 && snapshot->denom > 0 &&
         snapshot->numer == expected_numer && snapshot->denom == expected_denom;
}

CoreToCoreComputedCounters compute_counters(
    const CoreToCoreLatencyConfig& config,
    const std::vector<CoreToCoreLatencyScenarioResult>& scenario_results) {
  CoreToCoreComputedCounters counters;
  counters.planned_scenarios = scenario_results.size();
  counters.planned_loops = config.loop_count > 0 ? static_cast<size_t>(config.loop_count) : 0;
  counters.planned_measurements = counters.planned_scenarios * counters.planned_loops;

  std::vector<bool> loop_attempted(counters.planned_loops, false);
  std::vector<size_t> loop_measured_count(counters.planned_loops, 0);

  for (const CoreToCoreLatencyScenarioResult& scenario : scenario_results) {
    if (scenario.status == CoreToCoreMeasurementStatus::Measured) {
      ++counters.completed_scenarios;
    }

    if (scenario.work_plan.calibrated && counters.planned_loops > 0 && config.latency_sample_count >= 0) {
      size_t per_loop = 0;
      size_t sample_rt = 0;
      size_t scenario_planned = 0;
      if (NumericUtils::checked_multiply(static_cast<size_t>(config.latency_sample_count),
                                         scenario.work_plan.sample_window_round_trips,
                                         sample_rt) &&
          NumericUtils::checked_add(scenario.work_plan.warmup_round_trips,
                                    scenario.work_plan.headline_round_trips,
                                    per_loop) &&
          NumericUtils::checked_add(per_loop, sample_rt, per_loop) &&
          NumericUtils::checked_multiply(per_loop, counters.planned_loops, scenario_planned)) {
        if (counters.planned_round_trips <= std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(scenario_planned)) {
          counters.planned_round_trips += static_cast<uint64_t>(scenario_planned);
        }
      }
    }

    for (const CoreToCoreLoopRecord& record : scenario.loop_records) {
      if (record.attempted) {
        ++counters.attempted_measurements;
        if (record.loop_index < counters.planned_loops) {
          loop_attempted[record.loop_index] = true;
        }
      }
      if (record.status == CoreToCoreMeasurementStatus::Measured ||
          record.status == CoreToCoreMeasurementStatus::Invalid ||
          record.status == CoreToCoreMeasurementStatus::Failed) {
        ++counters.terminal_measurements;
      }
      if (record.status == CoreToCoreMeasurementStatus::Measured) {
        ++counters.measured_measurements;
        if (record.loop_index < counters.planned_loops) {
          ++loop_measured_count[record.loop_index];
        }
        size_t completed_rt = 0;
        size_t sample_rt = 0;
        if (NumericUtils::checked_multiply(record.completed_sample_windows,
                                           scenario.work_plan.sample_window_round_trips,
                                           sample_rt) &&
            NumericUtils::checked_add(scenario.work_plan.warmup_round_trips,
                                      scenario.work_plan.headline_round_trips,
                                      completed_rt) &&
            NumericUtils::checked_add(completed_rt, sample_rt, completed_rt)) {
          if (counters.completed_round_trips <= std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(completed_rt)) {
            counters.completed_round_trips += static_cast<uint64_t>(completed_rt);
          }
        }
      }
    }
  }

  for (size_t i = 0; i < counters.planned_loops; ++i) {
    if (loop_attempted[i]) {
      ++counters.attempted_loops;
    }
    if (counters.planned_scenarios > 0 && loop_measured_count[i] == counters.planned_scenarios) {
      ++counters.completed_loops;
    }
  }
  return counters;
}

void capture_static_metadata(CoreToCoreLatencyMetadata& metadata) {
  metadata.cpu_name = get_processor_name();
  metadata.macos_version = get_macos_version();
  metadata.performance_core_count = get_performance_cores();
  metadata.efficiency_core_count = get_efficiency_cores();
  metadata.logical_core_count = get_total_logical_cores();
  metadata.page_size_bytes = get_system_page_size_bytes();
  metadata.l1_data_cache_bytes = get_l1_cache_size();
  metadata.l2_data_cache_bytes = get_l2_cache_size();
  const unsigned long avail_mb = get_available_memory_mb();
  if (avail_mb > 0 && NumericUtils::checked_multiply(static_cast<size_t>(avail_mb),
                                                     Constants::BYTES_PER_MB,
                                                     metadata.available_memory_bytes)) {
    metadata.available_memory_source = "mach-free-plus-inactive-rounded-mib";
  } else {
    metadata.available_memory_bytes = 0;
    metadata.available_memory_source = "unavailable";
  }
  // Core-to-core requests QoS independently for its worker threads.
  metadata.main_thread_qos = MainThreadQosResult{false, false, 0};
}

void print_statistics(const DescriptiveStatistics& stats) {
  StatisticsSummaryRenderOptions options;
  options.precision = Constants::LATENCY_PRECISION;
  options.line_prefix = "    ";
  options.variability_prefix = "    ";
  render_statistics_summary(std::cout, stats, options);
}

void print_scenario_report(const CoreToCoreLatencyScenarioResult& scenario_result) {
  std::cout << std::endl;
  std::cout << Messages::report_core_to_core_scenario_title(scenario_result.scenario_name) << std::endl;
  std::cout << Messages::report_core_to_core_measurement_status(
                   core_to_core_measurement_status_to_string(scenario_result.status), scenario_result.status_reason,
                   scenario_result.completed_loops, scenario_result.planned_loops)
            << std::endl;

  if (scenario_result.work_plan.calibrated) {
    std::cout << Messages::report_core_to_core_work_plan(scenario_result.work_plan.calibration_round_trips,
                                                         scenario_result.work_plan.calibration_round_trip_ns,
                                                         scenario_result.work_plan.warmup_round_trips,
                                                         scenario_result.work_plan.headline_round_trips,
                                                         scenario_result.work_plan.sample_window_round_trips)
              << std::endl;
  }

  if (scenario_result.loop_round_trip_ns.empty()) {
    return;
  }

  const DescriptiveStatistics headline_stats = calculate_descriptive_statistics(scenario_result.loop_round_trip_ns);
  std::cout << Messages::report_core_to_core_round_trip(headline_stats.median) << std::endl;
  std::cout << Messages::report_core_to_core_one_way_estimate(headline_stats.median * 0.5) << std::endl;
  std::cout << Messages::report_core_to_core_headline_statistics(scenario_result.loop_round_trip_ns.size())
            << std::endl;
  print_statistics(headline_stats);

  if (scenario_result.completed_loops >= 3 && headline_stats.coefficient_of_variation_defined &&
      headline_stats.coefficient_of_variation_pct > Constants::CORE_TO_CORE_CV_WARNING_PCT) {
    std::cerr << Messages::warning_prefix()
              << Messages::warning_benchmark_high_cv(scenario_result.scenario_name,
                                                     headline_stats.coefficient_of_variation_pct,
                                                     Constants::CORE_TO_CORE_CV_WARNING_PCT)
              << std::endl;
  }

  if (!scenario_result.sample_round_trip_ns.empty()) {
    const DescriptiveStatistics sample_stats = calculate_descriptive_statistics(scenario_result.sample_round_trip_ns);
    std::cout << Messages::report_core_to_core_sample_statistics(scenario_result.sample_round_trip_ns.size())
              << std::endl;
    print_statistics(sample_stats);
  }

  std::cout << Messages::report_core_to_core_hint_status(
                   "Initiator", scenario_result.initiator_hint.qos_applied, scenario_result.initiator_hint.qos_code,
                   scenario_result.initiator_hint.affinity_requested, scenario_result.initiator_hint.affinity_applied,
                   scenario_result.initiator_hint.affinity_code, scenario_result.initiator_hint.affinity_tag)
            << std::endl;
  std::cout << Messages::report_core_to_core_hint_status(
                   "Responder", scenario_result.responder_hint.qos_applied, scenario_result.responder_hint.qos_code,
                   scenario_result.responder_hint.affinity_requested, scenario_result.responder_hint.affinity_applied,
                   scenario_result.responder_hint.affinity_code, scenario_result.responder_hint.affinity_tag)
            << std::endl;
}

}  // namespace

std::vector<size_t> build_core_to_core_scenario_order(size_t scenario_count, size_t loop_index) {
  std::vector<size_t> order;
  order.reserve(scenario_count);
  if (scenario_count == 0) {
    return order;
  }
  const size_t first = loop_index % scenario_count;
  for (size_t position = 0; position < scenario_count; ++position) {
    order.push_back((first + position) % scenario_count);
  }
  return order;
}

void append_core_to_core_loop_record(CoreToCoreLatencyScenarioResult& scenario_result, size_t loop_index,
                                     size_t order_position, const ScenarioMeasurement& measurement) {
  CoreToCoreLoopRecord record;
  record.loop_index = loop_index;
  record.order_position = order_position;
  record.status = measurement.status;
  record.status_reason = measurement.status_reason;
  record.attempted = (measurement.status != CoreToCoreMeasurementStatus::NotRun);
  record.headline_cpu_raw = record.attempted ? measurement.headline_cpu_raw : std::nullopt;
  record.sample_start_index = scenario_result.sample_round_trip_ns.size();
  record.initiator_hint = measurement.initiator_hint;
  record.responder_hint = measurement.responder_hint;

  if (measurement.status == CoreToCoreMeasurementStatus::Measured) {
    record.round_trip_ns = measurement.round_trip_ns;
    record.headline_elapsed_seconds = measurement.headline_elapsed_seconds;
    record.duration_quality = measurement.duration_quality;
    record.sample_window_delta_ticks = measurement.sample_window_delta_ticks;
    scenario_result.loop_round_trip_ns.push_back(measurement.round_trip_ns);
    scenario_result.sample_round_trip_ns.insert(scenario_result.sample_round_trip_ns.end(),
                                                measurement.samples_ns.begin(), measurement.samples_ns.end());
    record.completed_sample_windows = scenario_result.sample_round_trip_ns.size() - record.sample_start_index;
    if (scenario_result.completed_loops == 0) {
      scenario_result.initiator_hint = measurement.initiator_hint;
      scenario_result.responder_hint = measurement.responder_hint;
    }
    ++scenario_result.completed_loops;
  }

  scenario_result.loop_records.push_back(std::move(record));
}

bool build_core_to_core_work_plan(double pilot_elapsed_seconds, CoreToCoreWorkPlan& out_plan) {
  CoreToCoreWorkPlan plan;
  plan.calibration_warmup_round_trips = Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS;
  plan.calibration_round_trips = Constants::CORE_TO_CORE_CALIBRATION_ROUND_TRIPS;
  plan.calibration_elapsed_seconds = pilot_elapsed_seconds;
  if (!positive_finite(pilot_elapsed_seconds)) {
    return false;
  }
  plan.calibration_round_trip_ns = pilot_elapsed_seconds * 1e9 / static_cast<double>(plan.calibration_round_trips);
  plan.warmup_round_trips = NumericUtils::calculate_duration_scaled_count(
      pilot_elapsed_seconds, plan.calibration_round_trips, Constants::CORE_TO_CORE_WARMUP_TARGET_SECONDS,
      Constants::CORE_TO_CORE_WARMUP_ROUND_TRIPS, Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);
  plan.headline_round_trips = NumericUtils::calculate_duration_scaled_count(
      pilot_elapsed_seconds, plan.calibration_round_trips, Constants::CORE_TO_CORE_HEADLINE_TARGET_SECONDS,
      Constants::CORE_TO_CORE_HEADLINE_ROUND_TRIPS, Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);
  plan.sample_window_round_trips = NumericUtils::calculate_duration_scaled_count(
      pilot_elapsed_seconds, plan.calibration_round_trips, Constants::CORE_TO_CORE_SAMPLE_TARGET_SECONDS,
      Constants::CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS, Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);
  plan.calibrated = plan.warmup_round_trips > 0 && plan.headline_round_trips > 0 &&
                    plan.sample_window_round_trips > 0 && positive_finite(plan.calibration_round_trip_ns);
  if (!plan.calibrated) {
    return false;
  }
  out_plan = plan;
  return true;
}

bool execute_single_scenario(const ScenarioDescriptor& scenario, const CoreToCoreWorkPlan& work_plan, int sample_count,
                             ScenarioMeasurement& out_measurement,
                             const CoreToCoreFailureInjection* failure_injection) {
  out_measurement = ScenarioMeasurement{};

  if (failure_injection != nullptr && failure_injection->fail_timer_creation) {
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "timer-creation-failed";
    return false;
  }
  auto timer_optional = HighResTimer::create();
  if (!timer_optional || timer_optional->timebase_info.numer == 0 || timer_optional->timebase_info.denom == 0) {
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "timer-creation-failed";
    return false;
  }

  size_t responder_round_trips = 0;
  if (!calculate_total_responder_round_trips(work_plan, sample_count, responder_round_trips)) {
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "invalid-or-overflowing-work-plan";
    return false;
  }

  try {
    out_measurement.samples_ns.reserve(static_cast<size_t>(sample_count));
    out_measurement.sample_window_delta_ticks.reserve(static_cast<size_t>(sample_count));
  } catch (const std::exception&) {
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "sample-storage-allocation-failed";
    return false;
  }

  SharedPingPongState state;
  std::thread responder_thread;
  std::thread initiator_thread;
  bool sample_snapshot_invalid = false;

  if (failure_injection != nullptr && failure_injection->fail_responder_startup) {
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "responder-thread-startup-failed";
    return false;
  }
  try {
    responder_thread = std::thread([&state, &scenario, &out_measurement, responder_round_trips]() {
      out_measurement.responder_hint = apply_thread_hints(scenario.apply_affinity, scenario.responder_affinity_tag);
      state.flags.ready_threads.fetch_add(1, std::memory_order_release);
      if (!wait_for_start_signal(state)) {
        return;
      }
      run_responder_round_trip_batch(&state.turn.value, responder_round_trips);
    });
  } catch (const std::system_error&) {
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "responder-thread-startup-failed";
    return false;
  }

  if (failure_injection != nullptr && failure_injection->fail_initiator_startup) {
    state.flags.cancel.store(true, std::memory_order_release);
    state.flags.start.store(true, std::memory_order_release);
    responder_thread.join();
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "initiator-thread-startup-failed";
    return false;
  }
  try {
    initiator_thread = std::thread([&state, &scenario, &out_measurement, sample_count, work_plan,
                                    &timer_optional, &sample_snapshot_invalid]() {
      out_measurement.initiator_hint = apply_thread_hints(scenario.apply_affinity, scenario.initiator_affinity_tag);
      state.flags.ready_threads.fetch_add(1, std::memory_order_release);
      if (!wait_for_start_signal(state)) {
        return;
      }

      run_round_trip_batch(&state.turn.value, work_plan.warmup_round_trips);

      auto& timer = *timer_optional;
      timer.start();
      run_round_trip_batch(&state.turn.value, work_plan.headline_round_trips);
      const double headline_total_ns = timer.stop_ns();
      out_measurement.headline_cpu_raw = timer.last_snapshot;
      out_measurement.headline_elapsed_seconds = headline_total_ns / 1e9;
      out_measurement.round_trip_ns = headline_total_ns / static_cast<double>(work_plan.headline_round_trips);
      out_measurement.duration_quality =
          classify_core_to_core_duration_quality(out_measurement.headline_elapsed_seconds);

      for (int sample_index = 0; sample_index < sample_count; ++sample_index) {
        timer.start();
        run_round_trip_batch(&state.turn.value, work_plan.sample_window_round_trips);
        const double sample_total_ns = timer.stop_ns();
        out_measurement.samples_ns.push_back(sample_total_ns /
                                             static_cast<double>(work_plan.sample_window_round_trips));
        if (!snapshot_matches_timebase(timer.last_snapshot,
                                       timer.timebase_info.numer,
                                       timer.timebase_info.denom)) {
          sample_snapshot_invalid = true;
          out_measurement.sample_window_delta_ticks.push_back(0);
        } else {
          out_measurement.sample_window_delta_ticks.push_back(timer.last_snapshot->delta_ticks);
        }
      }
    });
  } catch (const std::system_error&) {
    state.flags.cancel.store(true, std::memory_order_release);
    state.flags.start.store(true, std::memory_order_release);
    responder_thread.join();
    out_measurement.status = CoreToCoreMeasurementStatus::Failed;
    out_measurement.status_reason = "initiator-thread-startup-failed";
    return false;
  }

  while (state.flags.ready_threads.load(std::memory_order_acquire) < Constants::CORE_TO_CORE_READY_THREADS_TARGET) {
  }
  state.turn.value = Constants::CORE_TO_CORE_INITIATOR_TURN_VALUE;
  state.flags.start.store(true, std::memory_order_release);

  initiator_thread.join();
  responder_thread.join();

  if (!out_measurement.headline_cpu_raw.has_value() ||
      out_measurement.headline_cpu_raw->numer == 0 ||
      out_measurement.headline_cpu_raw->denom == 0) {
    out_measurement.status = CoreToCoreMeasurementStatus::Invalid;
    out_measurement.status_reason = "invalid-headline-cpu-raw";
    return true;
  }
  if (!snapshot_matches_timebase(out_measurement.headline_cpu_raw,
                                 timer_optional->timebase_info.numer,
                                 timer_optional->timebase_info.denom) ||
      sample_snapshot_invalid) {
    out_measurement.status = CoreToCoreMeasurementStatus::Invalid;
    out_measurement.status_reason = "inconsistent-mach-timebase";
    return true;
  }
  if (!positive_finite(out_measurement.headline_elapsed_seconds) ||
      !positive_finite(out_measurement.round_trip_ns)) {
    out_measurement.status = CoreToCoreMeasurementStatus::Invalid;
    out_measurement.status_reason = "invalid-headline-elapsed";
    return true;
  }
  if (out_measurement.samples_ns.size() != static_cast<size_t>(sample_count) ||
      out_measurement.sample_window_delta_ticks.size() != static_cast<size_t>(sample_count)) {
    out_measurement.status = CoreToCoreMeasurementStatus::Invalid;
    out_measurement.status_reason = "invalid-sample-elapsed";
    return true;
  }
  for (double sample : out_measurement.samples_ns) {
    if (!positive_finite(sample)) {
      out_measurement.status = CoreToCoreMeasurementStatus::Invalid;
      out_measurement.status_reason = "invalid-sample-elapsed";
      return true;
    }
  }

  out_measurement.status = CoreToCoreMeasurementStatus::Measured;
  return true;
}

int run_core_to_core_latency_with_hooks(const CoreToCoreLatencyConfig& config,
                                        JsonOutputSession* output_session,
                                        nlohmann::ordered_json* collected_json,
                                        const CoreToCoreRunnerTestHooks* hooks) {
  if (collected_json != nullptr) {
    collected_json->clear();
  }
  ProgressReporter* progress = (hooks != nullptr) ? hooks->progress : nullptr;
  ScopedProgressClear progress_clear(progress);
  const auto analysis_start = std::chrono::steady_clock::now();

  const auto capture_env = [hooks]() {
    if (hooks != nullptr && hooks->capture_environment) {
      return hooks->capture_environment();
    }
    return capture_host_environment();
  };
  const auto get_elapsed_seconds = [hooks, analysis_start]() {
    if (hooks != nullptr && hooks->elapsed_seconds) {
      return hooks->elapsed_seconds();
    }
    const auto analysis_end = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(analysis_end - analysis_start).count();
  };
  const auto stop_requested_fn = [hooks]() {
    if (hooks != nullptr && hooks->stop_requested) {
      return hooks->stop_requested();
    }
    return signal_received();
  };
  const auto execute_scenario_fn = [hooks](const ScenarioDescriptor& scenario,
                                           const CoreToCoreWorkPlan& work_plan,
                                           int sample_count,
                                           ScenarioMeasurement& out_measurement) {
    if (hooks != nullptr && hooks->execute_scenario_override) {
      return hooks->execute_scenario_override(scenario, work_plan, sample_count, out_measurement);
    }
    return execute_single_scenario(scenario, work_plan, sample_count, out_measurement);
  };

  CoreToCoreLatencyMetadata metadata;
  const std::string binary_sha256 =
      (hooks != nullptr && hooks->build_manifest) ? std::string{} : capture_binary_sha256();
  metadata.build_manifest = (hooks != nullptr && hooks->build_manifest)
                                ? hooks->build_manifest()
                                : build_runtime_provenance_manifest_json(binary_sha256);
  metadata.timestamp = (hooks != nullptr && hooks->utc_timestamp)
                           ? hooks->utc_timestamp()
                           : build_utc_timestamp();
  capture_static_metadata(metadata);
  metadata.environment_start = capture_env();
  metadata.environment_end = metadata.environment_start;

  std::cout << Messages::msg_running_core_to_core_analysis() << std::endl;

  const std::vector<ScenarioDescriptor> scenarios = build_scenarios();
  std::vector<CoreToCoreLatencyScenarioResult> scenario_results;
  scenario_results.reserve(scenarios.size());
  for (const ScenarioDescriptor& scenario : scenarios) {
    CoreToCoreLatencyScenarioResult result;
    result.scenario_name = scenario.name;
    result.affinity_requested = scenario.apply_affinity;
    result.initiator_affinity_tag = scenario.initiator_affinity_tag;
    result.responder_affinity_tag = scenario.responder_affinity_tag;
    result.planned_loops = config.loop_count > 0 ? static_cast<size_t>(config.loop_count) : 0;
    scenario_results.push_back(std::move(result));
  }

  std::optional<mach_timebase_info_data_t> run_timebase;
  if (hooks != nullptr && hooks->timebase_override.has_value()) {
    if (hooks->timebase_override->numer > 0 && hooks->timebase_override->denom > 0) {
      run_timebase = *hooks->timebase_override;
    }
  } else if (auto timer_opt = HighResTimer::create(); timer_opt.has_value()) {
    if (timer_opt->timebase_info.numer > 0 && timer_opt->timebase_info.denom > 0) {
      run_timebase = timer_opt->timebase_info;
    }
  }

  const size_t planned_loops_for_interval =
      config.loop_count > 0 ? static_cast<size_t>(config.loop_count) : size_t{0};
  const size_t snapshot_interval_loops =
      calculate_bounded_snapshot_interval_loops(planned_loops_for_interval);
  const bool persists_checkpoints =
      (hooks != nullptr && hooks->persists_checkpoints_override.has_value())
          ? *hooks->persists_checkpoints_override
          : (output_session != nullptr && output_session->persists_checkpoints());

  bool run_failed = false;
  bool interrupted = false;
  bool checkpoint_failed = false;
  std::string failure_reason_code;
  std::string diagnostic;
  std::string snapshot_request = "terminal";
  size_t prior_file_writer_attempts = 0;
  size_t prior_successful_file_writes = 0;

  const auto observe_file_writes = [hooks, output_session]() -> std::pair<size_t, size_t> {
    if (hooks != nullptr && hooks->observe_file_writes_override) {
      return hooks->observe_file_writes_override();
    }
    if (output_session != nullptr) {
      return {output_session->file_writer_attempts(), output_session->successful_file_writes()};
    }
    return {0, 0};
  };

  const auto build_payload = [&](const std::string& status_str,
                                 const std::string& reason_str,
                                 bool results_complete,
                                 bool run_accepted,
                                 bool order_balance_complete) -> nlohmann::ordered_json {
    const CoreToCoreComputedCounters counters = compute_counters(config, scenario_results);
    const CoreToCoreLatencyJsonContext json_context = {
        config,
        metadata,
        run_timebase,
        Constants::CORE_TO_CORE_WARMUP_ROUND_TRIPS,
        Constants::CORE_TO_CORE_HEADLINE_ROUND_TRIPS,
        Constants::CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS,
        scenario_results,
        get_elapsed_seconds(),
        status_str,
        reason_str,
        results_complete,
        run_accepted,
        interrupted,
        order_balance_complete,
        diagnostic,
        counters.planned_scenarios,
        counters.completed_scenarios,
        counters.planned_loops,
        counters.attempted_loops,
        counters.completed_loops,
        counters.planned_measurements,
        counters.attempted_measurements,
        counters.terminal_measurements,
        counters.measured_measurements,
        counters.planned_round_trips,
        counters.completed_round_trips,
        checkpoint_failed,
        prior_file_writer_attempts,
        prior_successful_file_writes,
        snapshot_request,
        snapshot_interval_loops,
    };
    return build_core_to_core_latency_json(json_context);
  };

  const auto invoke_checkpoint_fn = [&](const char* request_kind,
                                        const std::string& status_str,
                                        const std::string& reason_str,
                                        bool results_complete,
                                        bool run_accepted,
                                        bool order_balance_complete) -> int {
    snapshot_request = request_kind;
    const auto observed = observe_file_writes();
    prior_file_writer_attempts = observed.first;
    prior_successful_file_writes = observed.second;

    const auto make_snapshot = [&]() {
      metadata.environment_end = capture_env();
      return build_payload(status_str, reason_str, results_complete, run_accepted, order_balance_complete);
    };

    if (hooks != nullptr && hooks->write_checkpoint_override) {
      try {
        return hooks->write_checkpoint_override(make_snapshot(), false);
      } catch (const std::exception& err) {
        diagnostic = err.what();
        return EXIT_FAILURE;
      } catch (...) {
        return EXIT_FAILURE;
      }
    }
    if (output_session != nullptr) {
      return output_session->checkpoint(make_snapshot, false);
    }
    return EXIT_SUCCESS;
  };

  if (config.loop_count <= 0) {
    run_failed = true;
    failure_reason_code = "invalid-loop-count";
    diagnostic = "loop_count must be positive";
  } else if (config.latency_sample_count < 0) {
    run_failed = true;
    failure_reason_code = "invalid-latency-samples";
    diagnostic = "latency_sample_count must be non-negative";
  } else if (!run_timebase.has_value()) {
    run_failed = true;
    failure_reason_code = "timer-creation-failed";
    diagnostic = "failed to initialize Mach timebase";
  }

  const auto validate_snapshot_timebase = [&](const std::optional<MachTimingSnapshot>& snapshot) -> bool {
    return run_timebase.has_value() &&
           snapshot_matches_timebase(snapshot, run_timebase->numer, run_timebase->denom);
  };

  if (!run_failed) {
    const CoreToCoreWorkPlan pilot_plan = build_calibration_pilot_plan();
    for (size_t scenario_index = 0; scenario_index < scenarios.size(); ++scenario_index) {
      if (stop_requested_fn()) {
        interrupted = true;
        break;
      }

      if (progress != nullptr) {
        progress->phase_step(ProgressPhase::Calibrating, scenario_index + 1,
                             scenarios.size(), scenarios[scenario_index].name);
      }

      ScenarioMeasurement pilot;
      CoreToCoreLatencyScenarioResult& scenario_result = scenario_results[scenario_index];
      const bool pilot_ok = execute_scenario_fn(scenarios[scenario_index], pilot_plan, 0, pilot);
      scenario_result.calibration_cpu_raw = pilot.headline_cpu_raw;

      if (!pilot_ok || pilot.status != CoreToCoreMeasurementStatus::Measured) {
        scenario_result.status = (pilot.status == CoreToCoreMeasurementStatus::Invalid)
                                     ? CoreToCoreMeasurementStatus::Invalid
                                     : CoreToCoreMeasurementStatus::Failed;
        scenario_result.status_reason = pilot.status_reason.empty() ? "calibration-failed" : pilot.status_reason;
        failure_reason_code = scenario_result.status_reason;
        run_failed = true;
        break;
      }
      if (!validate_snapshot_timebase(pilot.headline_cpu_raw)) {
        scenario_result.status = CoreToCoreMeasurementStatus::Invalid;
        scenario_result.status_reason = "inconsistent-mach-timebase";
        failure_reason_code = scenario_result.status_reason;
        run_failed = true;
        break;
      }
      if (!build_core_to_core_work_plan(pilot.headline_elapsed_seconds, scenario_result.work_plan)) {
        scenario_result.status = CoreToCoreMeasurementStatus::Failed;
        scenario_result.status_reason = "calibration-scaling-failed";
        failure_reason_code = scenario_result.status_reason;
        run_failed = true;
        break;
      }
    }
  }

  if (!run_failed && !interrupted) {
    const size_t total_measurements =
        static_cast<size_t>(config.loop_count) * scenarios.size();
    size_t completed_measurements = 0;
    if (progress != nullptr) {
      progress->start_determinate(total_measurements);
    }
    for (int loop_index = 0; loop_index < config.loop_count; ++loop_index) {
      const std::vector<size_t> scenario_order =
          build_core_to_core_scenario_order(scenarios.size(), static_cast<size_t>(loop_index));
      for (size_t order_position = 0; order_position < scenario_order.size(); ++order_position) {
        if (stop_requested_fn()) {
          interrupted = true;
          break;
        }

        const size_t scenario_index = scenario_order[order_position];
        const ScenarioDescriptor& scenario = scenarios[scenario_index];
        CoreToCoreLatencyScenarioResult& scenario_result = scenario_results[scenario_index];

        if (hooks != nullptr && hooks->before_measurement_hook) {
          hooks->before_measurement_hook(static_cast<size_t>(loop_index), order_position, scenario);
          if (stop_requested_fn()) {
            interrupted = true;
            break;
          }
        }

        if (progress != nullptr && progress->enabled()) {
          progress->update(
              completed_measurements, total_measurements,
              Messages::progress_loop_detail(
                  static_cast<size_t>(loop_index + 1),
                  static_cast<size_t>(config.loop_count), scenario.name));
        } else {
          std::cout << Messages::msg_core_to_core_scenario_progress(
                           static_cast<size_t>(loop_index + 1),
                           static_cast<size_t>(config.loop_count),
                           scenario.name)
                    << std::endl;
        }

        ScenarioMeasurement measurement;
        const bool execution_succeeded =
            execute_scenario_fn(scenario, scenario_result.work_plan, config.latency_sample_count, measurement);

        if (execution_succeeded && measurement.status == CoreToCoreMeasurementStatus::Measured) {
          if (!validate_snapshot_timebase(measurement.headline_cpu_raw)) {
            measurement.status = CoreToCoreMeasurementStatus::Invalid;
            measurement.status_reason = "inconsistent-mach-timebase";
          } else if (measurement.sample_window_delta_ticks.size() != measurement.samples_ns.size() ||
                     measurement.samples_ns.size() != static_cast<size_t>(config.latency_sample_count)) {
            measurement.status = CoreToCoreMeasurementStatus::Invalid;
            measurement.status_reason = "inconsistent-sample-window-count";
          }
        }

        append_core_to_core_loop_record(scenario_result, static_cast<size_t>(loop_index), order_position, measurement);

        if (!execution_succeeded || measurement.status == CoreToCoreMeasurementStatus::Failed ||
            measurement.status == CoreToCoreMeasurementStatus::Invalid) {
          if (progress != nullptr) {
            progress->clear();
          }
          scenario_result.status = (measurement.status == CoreToCoreMeasurementStatus::Invalid)
                                       ? CoreToCoreMeasurementStatus::Invalid
                                       : CoreToCoreMeasurementStatus::Failed;
          scenario_result.status_reason =
              measurement.status_reason.empty() ? "core-to-core-measurement-failed" : measurement.status_reason;
          failure_reason_code = scenario_result.status_reason;
          std::cerr << Messages::error_prefix()
                    << Messages::error_core_to_core_measurement_failed(scenario_result.status_reason) << std::endl;
          run_failed = true;
          break;
        }
        ++completed_measurements;

        const bool has_remaining_work =
            (order_position + 1 < scenario_order.size()) || (loop_index + 1 < config.loop_count);
        if (has_remaining_work && stop_requested_fn()) {
          interrupted = true;
          break;
        }
      }

      if (run_failed || interrupted) {
        break;
      }

      if (persists_checkpoints &&
          ((static_cast<size_t>(loop_index) + 1) % snapshot_interval_loops == 0) &&
          (loop_index + 1 < config.loop_count)) {
        if (invoke_checkpoint_fn("progress", "partial", "partial-results", false, false, false) != EXIT_SUCCESS) {
          checkpoint_failed = true;
          run_failed = true;
          failure_reason_code = "checkpoint-write-failed";
          if (diagnostic.empty()) {
            diagnostic = "checkpoint write failed";
          }
          break;
        }
      }
    }
  }

  for (CoreToCoreLatencyScenarioResult& scenario_result : scenario_results) {
    if (scenario_result.status == CoreToCoreMeasurementStatus::Failed ||
        scenario_result.status == CoreToCoreMeasurementStatus::Invalid) {
      continue;
    }
    if (!run_failed && !interrupted && scenario_result.completed_loops == scenario_result.planned_loops &&
        scenario_result.planned_loops > 0) {
      scenario_result.status = CoreToCoreMeasurementStatus::Measured;
      scenario_result.status_reason.clear();
    } else if (interrupted && !run_failed) {
      scenario_result.status = CoreToCoreMeasurementStatus::Interrupted;
      scenario_result.status_reason = "interruption-requested";
    } else {
      scenario_result.status = CoreToCoreMeasurementStatus::NotRun;
      scenario_result.status_reason =
          checkpoint_failed ? "checkpoint-write-failed"
                            : (failure_reason_code.empty() ? "not-run-after-runtime-failure" : failure_reason_code);
    }
  }

  if (progress != nullptr) {
    progress->clear();
  }
  if (interrupted && !run_failed) {
    std::cout << std::endl << Messages::msg_interrupted_by_user() << std::endl;
  }

  std::cout << std::endl;
  std::cout << Messages::report_core_to_core_header() << std::endl;
  std::cout << Messages::report_core_to_core_scheduler_note() << std::endl;
  std::cout << Messages::report_core_to_core_cpu(metadata.cpu_name) << std::endl;
  std::cout << Messages::report_core_to_core_cores(metadata.performance_core_count, metadata.efficiency_core_count)
            << std::endl;
  std::cout << Messages::report_core_to_core_loop_config(
                   config.loop_count, config.latency_sample_count, Constants::CORE_TO_CORE_HEADLINE_TARGET_SECONDS,
                   Constants::CORE_TO_CORE_HEADLINE_MIN_SECONDS, Constants::CORE_TO_CORE_HEADLINE_MAX_SECONDS,
                   Constants::CORE_TO_CORE_SAMPLE_TARGET_SECONDS)
            << std::endl;

  for (const CoreToCoreLatencyScenarioResult& scenario_result : scenario_results) {
    print_scenario_report(scenario_result);
  }

  const CoreToCoreComputedCounters terminal_counters = compute_counters(config, scenario_results);
  const bool results_complete =
      !run_failed && !interrupted && terminal_counters.planned_measurements > 0 &&
      terminal_counters.measured_measurements == terminal_counters.planned_measurements &&
      terminal_counters.completed_scenarios == terminal_counters.planned_scenarios;
  const bool scenario_order_balance_complete =
      results_complete && config.loop_count > 0 && !scenarios.empty() &&
      (static_cast<size_t>(config.loop_count) % scenarios.size() == 0);

  std::string status = run_failed ? "failed" : (interrupted ? "interrupted" : (results_complete ? "complete" : "partial"));
  std::string reason_code;
  if (status == "complete") {
    reason_code = "complete";
  } else if (status == "interrupted") {
    reason_code = "interruption-requested";
  } else if (status == "failed") {
    reason_code = failure_reason_code.empty() ? "core-to-core-measurement-failed" : failure_reason_code;
  } else {
    reason_code = "partial-results";
  }
  bool run_accepted = (status == "complete") && results_complete && !checkpoint_failed;

  if (persists_checkpoints && !checkpoint_failed) {
    if (invoke_checkpoint_fn("terminal", status, reason_code, results_complete, run_accepted,
                             scenario_order_balance_complete) != EXIT_SUCCESS) {
      checkpoint_failed = true;
      run_failed = true;
      status = "failed";
      reason_code = "checkpoint-write-failed";
      run_accepted = false;
      if (diagnostic.empty()) {
        diagnostic = "checkpoint write failed";
      }
    } else if (output_session != nullptr && output_session->kind() == JsonOutputKind::File &&
               !config.output_file.empty()) {
      std::cout << Messages::msg_results_saved_to(config.output_file) << std::endl;
    }
  } else {
    metadata.environment_end = capture_env();
  }

  const bool needs_final_json =
      (collected_json != nullptr) ||
      (output_session != nullptr && output_session->kind() == JsonOutputKind::Stdout);
  if (needs_final_json) {
    nlohmann::ordered_json built_json;
    try {
      built_json = build_payload(status, reason_code, results_complete, run_accepted, scenario_order_balance_complete);
    } catch (const std::exception& error) {
      if (collected_json != nullptr) {
        collected_json->clear();
      }
      std::cerr << Messages::error_prefix()
                << Messages::error_json_payload_construction_failed(error.what())
                << std::endl;
      return EXIT_FAILURE;
    } catch (...) {
      if (collected_json != nullptr) {
        collected_json->clear();
      }
      std::cerr << Messages::error_prefix()
                << Messages::error_json_payload_construction_failed("")
                << std::endl;
      return EXIT_FAILURE;
    }

    if (collected_json != nullptr) {
      *collected_json = built_json;
    }
    if (output_session != nullptr && output_session->kind() == JsonOutputKind::Stdout) {
      if (output_session->write_final(built_json) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
      }
    }
  }

  return (run_failed || checkpoint_failed) ? EXIT_FAILURE : EXIT_SUCCESS;
}

int run_core_to_core_latency_collect(
    const CoreToCoreLatencyConfig& config,
    nlohmann::ordered_json& result_json,
    ProgressReporter* progress) {
  if (progress != nullptr) {
    CoreToCoreRunnerTestHooks hooks;
    hooks.progress = progress;
    return run_core_to_core_latency_with_hooks(config, nullptr, &result_json, &hooks);
  }
  return run_core_to_core_latency_with_hooks(config, nullptr, &result_json, nullptr);
}

int run_core_to_core_latency(const CoreToCoreLatencyConfig& config,
                             JsonOutputSession& output_session) {
  print_runtime_banner();
  ProgressReporter progress;
  CoreToCoreRunnerTestHooks hooks;
  hooks.progress = &progress;
  return run_core_to_core_latency_with_hooks(config, &output_session, nullptr, &hooks);
}
