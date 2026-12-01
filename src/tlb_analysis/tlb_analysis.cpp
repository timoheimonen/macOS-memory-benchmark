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
 * @file tlb_analysis.cpp
 * @brief Standalone audited `-T` / `--analyze-tlb` CLI, coordinator, and execution
 */

#include "tlb_analysis/tlb_analysis.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/audit/build_manifest.h"
#include "core/audit/checkpoint_policy.h"
#include "core/audit/host_environment.h"
#include "core/config/cli_parser.h"
#include "core/config/constants.h"
#include "core/config/sweep_utils.h"
#include "core/signal/signal_handler.h"
#include "core/system/benchmark_qos.h"
#include "core/system/page_size.h"
#include "core/system/system_info.h"
#include "core/timing/timer.h"
#include "output/console/messages/messages_api.h"
#include "output/console/output_printer.h"
#include "output/console/progress_reporter.h"
#include "output/json/json_output/json_output_api.h"
#include "output/json/json_output/json_output_session.h"
#include "tlb_analysis/tlb_chain.h"
#include "tlb_analysis/tlb_executor.h"
#include "tlb_analysis/tlb_json.h"
#include "tlb_analysis/tlb_measurement_scheduler.h"
#include "tlb_analysis/tlb_output.h"
#include "utils/json_utils.h"
#include "tlb_analysis/tlb_runtime_policy.h"
#include "tlb_analysis/tlb_sweep_planner.h"
#include "tlb_analysis/tlb_sweep_runner.h"
#include "utils/seed_utils.h"
#include "utils/utils.h"

namespace {

struct TlbTestHookState {
  TlbTestHooks hooks;
  bool active = false;
};

TlbTestHookState& tlb_test_hook_state() {
  static TlbTestHookState state;
  return state;
}

constexpr size_t kPageWalkComparisonLocalityBytes =
    512 * Constants::BYTES_PER_MB;
constexpr size_t kPageWalkMinimumBufferMb = 512;

enum TlbOptionId {
  TLB_OPT_ANALYZE_TLB = 1,
  TLB_OPT_HELP,
  TLB_OPT_OUTPUT,
  TLB_OPT_SWEEP,
  TLB_OPT_SWEEP_MAX_RUNS,
  TLB_OPT_LATENCY_STRIDE,
  TLB_OPT_LATENCY_CHAIN_MODE,
  TLB_OPT_TLB_DENSITY,
  TLB_OPT_SEED,
};

constexpr std::array<CliOptionSpec, 9> kTlbOptionSpecs{{
    {TLB_OPT_ANALYZE_TLB, "-T", "--analyze-tlb", CliOptionValueKind::None,
     CliOptionArity::Single},
    {TLB_OPT_HELP, "-h", "--help", CliOptionValueKind::None,
     CliOptionArity::Single},
    {TLB_OPT_OUTPUT, "-o", "--output", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
    {TLB_OPT_SWEEP, "-S", "--sweep", CliOptionValueKind::RequiredValue,
     CliOptionArity::Repeatable},
    {TLB_OPT_SWEEP_MAX_RUNS, "-X", "--sweep-max-runs",
     CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {TLB_OPT_LATENCY_STRIDE, "-s", "--latency-stride-bytes",
     CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {TLB_OPT_LATENCY_CHAIN_MODE, "-m", "--latency-chain-mode",
     CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {TLB_OPT_TLB_DENSITY, "-D", "--tlb-density",
     CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {TLB_OPT_SEED, nullptr, "--seed", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
}};

long long parse_signed_decimal_or_throw(const std::string& value) {
  long long parsed = 0;
  const StrictIntegerParseStatus status =
      parse_strict_signed_decimal(value, parsed);
  if (status != StrictIntegerParseStatus::Success) {
    throw std::out_of_range(strict_signed_decimal_error_reason(status));
  }
  return parsed;
}

uint64_t parse_unsigned_decimal_or_throw(const std::string& value) {
  uint64_t parsed = 0;
  const StrictIntegerParseStatus status =
      parse_strict_unsigned_decimal(value, parsed);
  if (status != StrictIntegerParseStatus::Success) {
    throw std::out_of_range(strict_unsigned_decimal_error_reason(status));
  }
  return parsed;
}

bool parse_tlb_sweep_spec(const std::string& raw_spec,
                          TlbSweepSpec& out_spec) {
  ParsedSweepText parsed;
  try {
    parsed = parse_sweep_text(raw_spec);
  } catch (const std::invalid_argument& err) {
    std::cerr << Messages::error_prefix()
              << Messages::error_invalid_value("--sweep", raw_spec, err.what())
              << std::endl;
    return false;
  }

  out_spec = TlbSweepSpec{};
  out_spec.parameter_name = parsed.key;
  if (parsed.key == "latency-stride-bytes") {
    out_spec.parameter = TlbSweepParameter::LatencyStrideBytes;
  } else if (parsed.key == "latency-chain-mode") {
    out_spec.parameter = TlbSweepParameter::LatencyChainMode;
  } else if (parsed.key == "tlb-density") {
    out_spec.parameter = TlbSweepParameter::TlbDensity;
  } else {
    std::cerr << Messages::error_prefix()
              << Messages::error_sweep_parameter_not_allowed(parsed.key,
                                                             "--analyze-tlb")
              << std::endl;
    return false;
  }

  out_spec.values.reserve(parsed.values.size());
  for (const std::string& raw_value : parsed.values) {
    TlbSweepValue val;
    val.raw_value = raw_value;
    switch (out_spec.parameter) {
      case TlbSweepParameter::LatencyStrideBytes: {
        long long parsed_stride = 0;
        try {
          parsed_stride = parse_signed_decimal_or_throw(raw_value);
        } catch (const std::out_of_range& err) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value("--sweep", raw_value,
                                                     err.what())
                    << std::endl;
          return false;
        }
        if (parsed_stride <= 0) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           "--sweep", raw_value,
                           Messages::error_latency_stride_invalid(
                               parsed_stride, 1,
                               std::numeric_limits<long long>::max()))
                    << std::endl;
          return false;
        }
        const size_t stride_bytes = static_cast<size_t>(parsed_stride);
        if ((stride_bytes % sizeof(void*)) != 0) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_latency_stride_alignment(stride_bytes,
                                                                sizeof(void*))
                    << std::endl;
          return false;
        }
        val.integer_value = stride_bytes;
        break;
      }
      case TlbSweepParameter::LatencyChainMode: {
        LatencyChainMode mode = LatencyChainMode::Auto;
        if (!latency_chain_mode_from_string(raw_value, mode)) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           "--sweep", raw_value,
                           Messages::error_latency_chain_mode_invalid())
                    << std::endl;
          return false;
        }
        val.chain_mode = mode;
        break;
      }
      case TlbSweepParameter::TlbDensity: {
        TlbSweepDensity density = TlbSweepDensity::Medium;
        if (!tlb_sweep_density_from_string(raw_value, density)) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           "--sweep", raw_value,
                           Messages::reason_tlb_density_invalid())
                    << std::endl;
          return false;
        }
        val.tlb_density = density;
        break;
      }
    }
    out_spec.values.push_back(std::move(val));
  }
  return true;
}

uint64_t generate_tlb_base_seed() {
  const TlbTestHooks* hooks = get_tlb_test_hooks();
  if (hooks != nullptr) {
    const uint64_t s = hooks->generated_seed;
    return SeedUtils::generate_seed([s]() { return s; });
  }
  return SeedUtils::generate_seed();
}

void report_json_boundary_failure(const std::string& raw_output,
                                  const std::string& details) noexcept {
  try {
    std::cerr << Messages::error_prefix();
    if (raw_output == "-") {
      std::cerr << Messages::error_json_stdout_write_failed(details);
    } else {
      std::cerr << Messages::error_file_write_failed(raw_output, details);
    }
    std::cerr << std::endl;
  } catch (...) {
  }
}

struct LocalityMeasurement {
  size_t locality_bytes = 0;
  double p50_latency_ns = 0.0;
  std::vector<double> loop_latencies_ns;
};

size_t maximum_tlb_node_count(const std::vector<TlbSweepPoint>& points) {
  size_t maximum_node_count = 0;
  for (const TlbSweepPoint& point : points) {
    maximum_node_count = std::max(maximum_node_count, point.pointer_count);
  }
  return maximum_node_count;
}

std::string tlb_pass_completion_reason(
    const TlbScheduleExecutionResult& result) {
  if (result.status == TlbScheduleExecutionStatus::Interrupted) {
    return "interrupted";
  }
  if (result.status == TlbScheduleExecutionStatus::Error) {
    return "measurement failed";
  }
  return result.converged ? "CI target reached" : "maximum rounds reached";
}

void print_tlb_work_estimate(const std::string& pass_name,
                             const TlbWorkEstimate& estimate) {
  std::cout << Messages::report_tlb_work_estimate(
                   pass_name, estimate.point_count, estimate.min_rounds,
                   estimate.max_rounds, estimate.estimated_min_duration_sec,
                   estimate.estimated_max_duration_sec)
            << std::endl;
}

TlbPassExecutionSummary summarize_tlb_pass(
    TlbMeasurementPass pass,
    size_t point_count,
    const TlbScheduleExecutionResult& result) {
  return {pass,
          point_count,
          result.rounds_completed,
          result.converged,
          result.status == TlbScheduleExecutionStatus::Complete,
          result.status};
}

void print_tlb_pass_completion(TlbMeasurementPass pass,
                               const TlbScheduleExecutionResult& result) {
  std::cout << Messages::report_tlb_pass_completion(
                   tlb_measurement_pass_to_string(pass),
                   result.rounds_completed, tlb_pass_completion_reason(result))
            << std::endl;
}

void flatten_measurements(const std::vector<LocalityMeasurement>& measurements,
                          std::vector<size_t>& out_localities,
                          std::vector<double>& out_p50,
                          std::vector<std::vector<double>>& out_loops) {
  out_localities.clear();
  out_p50.clear();
  out_loops.clear();
  out_localities.reserve(measurements.size());
  out_p50.reserve(measurements.size());
  out_loops.reserve(measurements.size());

  for (const LocalityMeasurement& measurement : measurements) {
    out_localities.push_back(measurement.locality_bytes);
    out_p50.push_back(measurement.p50_latency_ns);
    out_loops.push_back(measurement.loop_latencies_ns);
  }
}

double median(std::vector<double> values) {
  if (values.empty()) {
    return 0.0;
  }

  std::sort(values.begin(), values.end());
  const size_t mid = values.size() / 2;
  if ((values.size() % 2) == 0) {
    return 0.5 * (values[mid - 1] + values[mid]);
  }
  return values[mid];
}

void append_validation_indices(const TlbBoundaryDetection& detection,
                               size_t point_count,
                               std::vector<size_t>& indices) {
  for (const TlbBoundaryCandidate& candidate : detection.candidates) {
    if (!candidate.discovery.passed || candidate.boundary_index == 0) {
      continue;
    }
    const size_t first = candidate.boundary_index - 1;
    const size_t last =
        std::min(candidate.boundary_index + 2, point_count - 1);
    for (size_t index = first; index <= last; ++index) {
      indices.push_back(index);
    }
  }
}

std::vector<TlbSweepPoint> build_validation_plan(
    const std::vector<size_t>& locality_bytes,
    const TlbBoundaryDetection& l1_discovery,
    const TlbBoundaryDetection& l2_discovery,
    size_t stride_bytes,
    size_t page_size_bytes,
    size_t first_point_index) {
  std::vector<size_t> indices;
  if (!locality_bytes.empty()) {
    append_validation_indices(l1_discovery, locality_bytes.size(), indices);
    append_validation_indices(l2_discovery, locality_bytes.size(), indices);
  }
  std::sort(indices.begin(), indices.end());
  indices.erase(std::unique(indices.begin(), indices.end()), indices.end());

  std::vector<TlbSweepPoint> points;
  points.reserve(indices.size());
  for (size_t index : indices) {
    TlbSweepPoint point;
    point.point_index = first_point_index + points.size();
    point.locality_bytes = locality_bytes[index];
    point.requested_pages = point.locality_bytes / page_size_bytes;
    point.effective_pages = point.requested_pages;
    point.stride_bytes = stride_bytes;
    point.pointer_count = point.effective_pages;
    point.refinement_source = "validation";
    point.bracket_lower_bytes =
        index > 0 ? locality_bytes[index - 1] : locality_bytes[index];
    point.bracket_upper_bytes = locality_bytes[index];
    points.push_back(point);
  }
  return points;
}

std::pair<size_t, size_t> validated_entry_range(
    const TlbBoundaryDetection& boundary,
    size_t page_size_bytes) {
  if (!boundary.detected || page_size_bytes == 0) {
    return {0, 0};
  }
  return {boundary.bracket_lower_bytes / page_size_bytes,
          boundary.bracket_upper_bytes / page_size_bytes};
}

bool boundary_matches_private_cache_knee(
    const TlbBoundaryDetection& boundary,
    const PrivateCacheKneeDetection& private_cache_knee) {
  return boundary.detected && private_cache_knee.detected &&
         boundary.boundary_index == private_cache_knee.boundary_index &&
         boundary.boundary_locality_bytes ==
             private_cache_knee.boundary_locality_bytes;
}

TlbBoundaryDetection detect_l1_tlb_boundary(
    const std::vector<size_t>& localities_bytes,
    const std::vector<double>& p50_latency_ns,
    size_t tlb_guard_bytes,
    const PrivateCacheKneeDetection& private_cache_knee,
    const std::vector<std::vector<double>>& sweep_loop_latencies_ns) {
  TlbBoundaryDetection direct_boundary =
      detect_tlb_boundary(localities_bytes, p50_latency_ns, 0, tlb_guard_bytes,
                          &sweep_loop_latencies_ns);
  if (!private_cache_knee.detected) {
    return direct_boundary;
  }

  if (boundary_matches_private_cache_knee(direct_boundary,
                                          private_cache_knee)) {
    direct_boundary.overlaps_private_cache_knee = true;
    return direct_boundary;
  }

  if (!localities_bytes.empty() &&
      private_cache_knee.boundary_index < localities_bytes.size() - 1) {
    const size_t offset_segment_start = private_cache_knee.boundary_index + 1;
    TlbBoundaryDetection offset_boundary = detect_tlb_boundary(
        localities_bytes, p50_latency_ns, offset_segment_start, tlb_guard_bytes,
        &sweep_loop_latencies_ns);
    if (offset_boundary.detected) {
      return offset_boundary;
    }
  }

  return direct_boundary;
}

TlbChainTraversalPolicy tlb_chain_policy_for_mode(LatencyChainMode mode) {
  switch (mode) {
    case LatencyChainMode::SameRandomInBoxIncreasingBox:
      return TlbChainTraversalPolicy::IncreasingPagesSharedOffset;
    case LatencyChainMode::DiffRandomInBoxIncreasingBox:
      return TlbChainTraversalPolicy::IncreasingPagesRandomOffsets;
    case LatencyChainMode::Auto:
    case LatencyChainMode::GlobalRandom:
    case LatencyChainMode::RandomInBoxRandomBox:
      return TlbChainTraversalPolicy::RandomPagesRandomOffsets;
  }
  return TlbChainTraversalPolicy::RandomPagesRandomOffsets;
}

void append_measurement_records(
    const std::vector<TlbMeasurementRecord>& records,
    std::vector<LocalityMeasurement>& measurements) {
  for (const TlbMeasurementRecord& record : records) {
    if (record.status != "measured") {
      continue;
    }
    auto existing = std::find_if(
        measurements.begin(), measurements.end(),
        [&record](const LocalityMeasurement& measurement) {
          return measurement.locality_bytes == record.locality_bytes;
        });
    if (existing == measurements.end()) {
      measurements.push_back(LocalityMeasurement{
          record.locality_bytes, record.latency_ns, {record.latency_ns}});
    } else {
      existing->loop_latencies_ns.push_back(record.latency_ns);
    }
  }
  for (LocalityMeasurement& measurement : measurements) {
    if (!measurement.loop_latencies_ns.empty()) {
      measurement.p50_latency_ns = median(measurement.loop_latencies_ns);
    }
  }
}

TlbScheduleExecutionResult measure_scheduled_points(
    TlbBufferContext& buffer_context,
    size_t stride_bytes,
    size_t page_size_bytes,
    const std::vector<TlbSweepPoint>& points,
    LatencyChainMode chain_mode,
    HighResTimer& timer,
    uint64_t base_seed,
    TlbMeasurementPass pass,
    const TlbRuntimeProfile& runtime_profile,
    const TlbStopRequested& stop_requested,
    const TlbExecutorTestControl* test_control,
    std::vector<LocalityMeasurement>& measurements,
    std::optional<TlbMeasurementRecord>& failed_record,
    ProgressReporter* progress) {
  ScopedProgressClear pass_clear(progress);
  TlbChainScratch chain_scratch;
  TlbConvergenceScratch convergence_scratch;
  std::vector<std::vector<double>> convergence_samples(points.size());
  const std::vector<TlbMeasurementTask> schedule =
      build_tlb_measurement_schedule(points, runtime_profile.max_rounds,
                                     base_seed, pass);
  if (progress != nullptr) {
    progress->start_determinate(schedule.size(), /*show_eta=*/false);
  }
  size_t completed_tasks = 0;
  const std::string pass_label = tlb_measurement_pass_to_string(pass);
  TlbScheduleExecutionResult result = execute_tlb_measurement_schedule(
      schedule, stop_requested,
      [&](const TlbMeasurementTask& task, TlbMeasurementSample& sample) {
        const size_t locality_kb = task.locality_bytes / Constants::BYTES_PER_KB;
        if (progress != nullptr) {
          progress->update(
              completed_tasks, schedule.size(),
              Messages::progress_tlb_task_detail(
                  pass_label, task.round_index + 1, runtime_profile.max_rounds,
                  locality_kb));
        }

        sample.paired.available = true;
        sample.paired.spread_measured_first = tlb_measure_spread_first(task);
        const TlbChainTraversalPolicy traversal_policy =
            tlb_chain_policy_for_mode(chain_mode);
        auto measure_layout = [&](TlbChainLayout layout,
                                  TlbChainMeasurement& measurement) {
          return execute_tlb_chain_measurement(
              buffer_context, stride_bytes, page_size_bytes, task, layout,
              traversal_policy, timer, runtime_profile, chain_scratch,
              measurement, test_control);
        };

        auto record_failure = [&](const std::string& reason) {
          sample.paired.available = false;
          failed_record = TlbMeasurementRecord{
              task.pass,      task.point_index,   task.locality_bytes,
              task.round_index, task.order_index, task.seed,
              0.0,            sample.paired,      "invalid",
              reason};
          return TlbTaskMeasureStatus::Error;
        };

        if (sample.paired.spread_measured_first) {
          if (measure_layout(TlbChainLayout::Spread, sample.paired.spread) !=
              TlbTaskMeasureStatus::Success) {
            return record_failure(sample.paired.spread.reason_code);
          }
          if (measure_layout(TlbChainLayout::Packed, sample.paired.packed) !=
              TlbTaskMeasureStatus::Success) {
            return record_failure(sample.paired.packed.reason_code);
          }
        } else {
          if (measure_layout(TlbChainLayout::Packed, sample.paired.packed) !=
              TlbTaskMeasureStatus::Success) {
            return record_failure(sample.paired.packed.reason_code);
          }
          if (measure_layout(TlbChainLayout::Spread, sample.paired.spread) !=
              TlbTaskMeasureStatus::Success) {
            return record_failure(sample.paired.spread.reason_code);
          }
        }

        sample.latency_ns = sample.paired.spread.latency_ns;
        sample.paired.translation_delta_ns =
            sample.paired.spread.latency_ns - sample.paired.packed.latency_ns;
        const auto point = std::find_if(
            points.begin(), points.end(),
            [&task](const TlbSweepPoint& candidate) {
              return candidate.locality_bytes == task.locality_bytes;
            });
        if (point != points.end()) {
          convergence_samples[static_cast<size_t>(
                                  std::distance(points.begin(), point))]
              .push_back(sample.paired.translation_delta_ns);
        }
        ++completed_tasks;
        return TlbTaskMeasureStatus::Success;
      },
      [&](size_t completed_rounds, const std::vector<TlbMeasurementRecord>&) {
        if (completed_rounds < runtime_profile.min_rounds) {
          return false;
        }
        const TlbConvergenceSummary convergence = evaluate_tlb_convergence(
            convergence_samples, runtime_profile,
            base_seed ^ static_cast<uint64_t>(pass), &convergence_scratch);
        return convergence.converged;
      });

  append_measurement_records(result.records, measurements);
  return result;
}

int persist_tlb_analysis_payload(const std::string& output_file,
                                 const nlohmann::ordered_json& result_json) {
  if (output_file.empty() || result_json.empty()) {
    return EXIT_SUCCESS;
  }

  std::filesystem::path file_path(output_file);
  if (file_path.is_relative()) {
    file_path = std::filesystem::current_path() / file_path;
  }
  return write_json_to_file(file_path, result_json);
}

int run_tlb_analysis_impl(const TlbAnalysisConfig& config,
                          const TlbStopRequested& stop_requested,
                          const TlbAnalysisExecutionSeam* execution_seam,
                          JsonOutputSession* output_session,
                          nlohmann::ordered_json* result_json,
                          std::string* failure_reason,
                          ProgressReporter* progress = nullptr) {
  ScopedProgressClear progress_clear(progress);
  if (result_json != nullptr) {
    result_json->clear();
  }
  if (failure_reason != nullptr) {
    failure_reason->clear();
  }

  const TlbTestHooks* test_hooks = get_tlb_test_hooks();
  TlbStopRequested effective_stop = stop_requested;
  if (!effective_stop) {
    if (test_hooks != nullptr && test_hooks->stop_requested) {
      effective_stop = test_hooks->stop_requested;
    } else {
      effective_stop = []() { return signal_received(); };
    }
  }
  const TlbExecutorTestControl* executor_test_control =
      test_hooks != nullptr ? test_hooks->executor_test_control : nullptr;

  std::optional<std::chrono::steady_clock::time_point> analysis_start;
  if (execution_seam == nullptr || !execution_seam->elapsed_seconds) {
    analysis_start = std::chrono::steady_clock::now();
  }
  std::cout << Messages::msg_running_tlb_analysis() << std::endl;

  const std::string binary_sha256 =
      execution_seam == nullptr ? capture_binary_sha256() : std::string{};
  const nlohmann::ordered_json build_manifest =
      execution_seam == nullptr ? build_runtime_provenance_manifest_json(binary_sha256)
                                : unavailable_build_manifest_json();
  const std::string run_timestamp = build_utc_timestamp();
  const AuditHostEnvironmentSnapshot environment_start =
      execution_seam == nullptr ? capture_host_environment()
                                : AuditHostEnvironmentSnapshot{};
  AuditHostEnvironmentSnapshot environment_end = environment_start;

  bool interrupted = false;
  bool interrupt_reported = false;
  auto report_interrupt_once = [&]() {
    if (!interrupt_reported) {
      std::cout << std::endl
                << Messages::msg_interrupted_by_user() << std::endl;
      interrupt_reported = true;
    }
  };

  const size_t analysis_stride_bytes = config.latency_stride_bytes;
  const TlbSweepDensity sweep_density = config.tlb_sweep_density;
  const TlbRuntimeProfile runtime_profile =
      tlb_runtime_profile_for_density(sweep_density);
  const bool refinement_enabled = tlb_density_enables_refinement(sweep_density);

  if (execution_seam != nullptr &&
      (execution_seam->l1_cache_size_bytes == 0 ||
       execution_seam->selected_buffer_mb == 0 ||
       execution_seam->available_memory_mb == 0 ||
       !execution_seam->execute_pass)) {
    if (failure_reason != nullptr) {
      *failure_reason = "invalid-execution-seam";
    }
    return EXIT_FAILURE;
  }

  const size_t page_size_bytes = execution_seam != nullptr
                                     ? execution_seam->page_size_bytes
                                     : get_tlb_page_size_bytes();
  if (page_size_bytes < sizeof(uintptr_t)) {
    if (failure_reason != nullptr) {
      *failure_reason = "invalid-page-size";
    }
    return EXIT_FAILURE;
  }
  if (validate_tlb_analysis_config(config, page_size_bytes) != EXIT_SUCCESS) {
    if (failure_reason != nullptr) {
      *failure_reason = "invalid-configuration";
    }
    return EXIT_FAILURE;
  }

  const size_t l1_cache_size_bytes =
      execution_seam != nullptr
          ? execution_seam->l1_cache_size_bytes
          : ((test_hooks != nullptr && test_hooks->use_system_info)
                 ? test_hooks->l1_cache_size
                 : get_l1_cache_size());
  const size_t l2_cache_size_bytes =
      execution_seam != nullptr
          ? execution_seam->l2_cache_size_bytes
          : ((test_hooks != nullptr && test_hooks->use_system_info)
                 ? test_hooks->l2_cache_size
                 : get_l2_cache_size());
  const std::string cpu_name =
      execution_seam != nullptr
          ? execution_seam->cpu_name
          : ((test_hooks != nullptr && test_hooks->use_system_info)
                 ? test_hooks->cpu_name
                 : get_processor_name());

  const size_t available_memory_mb =
      execution_seam != nullptr
          ? execution_seam->available_memory_mb
          : ((test_hooks != nullptr && test_hooks->use_memory_override)
                 ? test_hooks->available_memory_mb
                 : get_available_memory_mb());
  const size_t memory_budget_mb =
      calculate_tlb_memory_budget_mb(available_memory_mb);

  TlbBufferContext buffer_context;
  if (execution_seam != nullptr) {
    if (execution_seam->selected_buffer_mb >
        std::numeric_limits<size_t>::max() / Constants::BYTES_PER_MB) {
      if (failure_reason != nullptr) {
        *failure_reason = "buffer-size-overflow";
      }
      return EXIT_FAILURE;
    }
    buffer_context.selected_buffer_mb = execution_seam->selected_buffer_mb;
    buffer_context.selected_buffer_bytes =
        execution_seam->selected_buffer_mb * Constants::BYTES_PER_MB;
    buffer_context.estimated_peak_memory_bytes = estimate_tlb_peak_memory_bytes(
        buffer_context.selected_buffer_bytes,
        buffer_context.selected_buffer_bytes / page_size_bytes);
    buffer_context.buffer.requested_bytes =
        buffer_context.selected_buffer_bytes;
    buffer_context.buffer.mapped_bytes = buffer_context.selected_buffer_bytes;
    buffer_context.buffer.madvise_advice = 3;
    buffer_context.buffer.madvise_applied = true;
  } else {
    if (progress != nullptr) {
      progress->indeterminate(ProgressPhase::Preparing,
                              Messages::progress_tlb_allocating_buffer());
    }
    (void)allocate_tlb_buffer_context(page_size_bytes, memory_budget_mb,
                                      buffer_context);
  }

  if ((execution_seam == nullptr && buffer_context.buffer.ptr == nullptr) ||
      buffer_context.selected_buffer_mb == 0) {
    if (progress != nullptr) {
      progress->clear();
    }
    std::cerr << Messages::error_prefix()
              << Messages::error_tlb_analysis_insufficient_memory()
              << std::endl;
    if (failure_reason != nullptr) {
      *failure_reason = "insufficient-memory";
    }
    return EXIT_FAILURE;
  }

  const size_t selected_buffer_mb = buffer_context.selected_buffer_mb;
  const size_t selected_buffer_bytes = buffer_context.selected_buffer_bytes;
  const size_t estimated_peak_memory_bytes =
      buffer_context.estimated_peak_memory_bytes;
  const TlbMemoryBudget memory_budget = build_tlb_memory_budget(
      available_memory_mb, memory_budget_mb, selected_buffer_bytes,
      buffer_context.buffer.mapped_bytes, estimated_peak_memory_bytes);

  const size_t pointer_count = selected_buffer_bytes / analysis_stride_bytes;
  if (pointer_count < 2) {
    if (progress != nullptr) {
      progress->clear();
    }
    release_tlb_buffer_context(buffer_context, executor_test_control);
    std::cerr << Messages::error_prefix()
              << Messages::error_buffer_stride_invalid_latency_chain(
                     pointer_count, selected_buffer_bytes,
                     analysis_stride_bytes)
              << std::endl;
    if (failure_reason != nullptr) {
      *failure_reason = "invalid-buffer-stride";
    }
    return EXIT_FAILURE;
  }

  std::vector<TlbSweepPoint> sweep_points = build_tlb_base_sweep_plan(
      analysis_stride_bytes, page_size_bytes, sweep_density);
  if (sweep_points.empty()) {
    if (progress != nullptr) {
      progress->clear();
    }
    release_tlb_buffer_context(buffer_context, executor_test_control);
    std::cerr << Messages::error_prefix()
              << Messages::error_buffer_stride_invalid_latency_chain(
                     pointer_count, selected_buffer_bytes,
                     analysis_stride_bytes)
              << std::endl;
    if (failure_reason != nullptr) {
      *failure_reason = "empty-sweep-plan";
    }
    return EXIT_FAILURE;
  }
  const std::vector<size_t> localities_bytes =
      tlb_point_localities(sweep_points);

  const size_t page_walk_baseline_locality_bytes = localities_bytes.front();
  const LatencyChainMode effective_chain_mode = resolve_latency_chain_mode(
      config.latency_chain_mode, page_walk_baseline_locality_bytes);
  const bool can_measure_page_walk_penalty =
      selected_buffer_mb >= kPageWalkMinimumBufferMb;

  if (execution_seam == nullptr) {
    if (progress != nullptr) {
      progress->indeterminate(ProgressPhase::Preparing,
                              Messages::progress_tlb_locking_buffer());
    }
    lock_tlb_buffer(buffer_context, executor_test_control);
    if (progress != nullptr) {
      progress->clear();
    }
    if (!buffer_context.buffer_locked &&
        buffer_context.buffer_lock_errno != 0) {
      std::cerr << Messages::warning_prefix()
                << Messages::warning_tlb_mlock_failed(
                       buffer_context.buffer_lock_errno,
                       buffer_context.buffer_lock_error)
                << std::endl;
    }
  }

  std::optional<HighResTimer> timer_opt;
  if (execution_seam == nullptr) {
    timer_opt = HighResTimer::create();
  }
  if (execution_seam == nullptr && !timer_opt) {
    release_tlb_buffer_context(buffer_context, executor_test_control);
    std::cerr << Messages::error_prefix()
              << Messages::error_tlb_analysis_timer_creation_failed()
              << std::endl;
    if (failure_reason != nullptr) {
      *failure_reason = "timer-creation-failed";
    }
    return EXIT_FAILURE;
  }

  const TlbWorkEstimate base_work_estimate = estimate_tlb_work(
      sweep_points.size(), estimated_peak_memory_bytes,
      maximum_tlb_node_count(sweep_points), runtime_profile);

  std::cout << std::endl;
  std::cout << Messages::report_tlb_settings_header() << std::endl;
  std::cout << Messages::report_tlb_run_summary(
                   cpu_name, page_size_bytes, analysis_stride_bytes,
                   runtime_profile.name,
                   latency_chain_mode_to_string(config.latency_chain_mode),
                   latency_chain_mode_to_string(effective_chain_mode),
                   config.tlb_seed, config.user_specified_tlb_seed)
            << std::endl;
  std::cout << Messages::report_tlb_resource_summary(
                   selected_buffer_mb, buffer_context.buffer_locked,
                   config.main_thread_qos.requested,
                   config.main_thread_qos.applied, config.main_thread_qos.code,
                   memory_budget_mb, estimated_peak_memory_bytes)
            << std::endl;
  std::cout << Messages::report_tlb_sweep_plan(
                   localities_bytes.front(), localities_bytes.back(),
                   localities_bytes.size(), can_measure_page_walk_penalty,
                   kPageWalkComparisonLocalityBytes, kPageWalkMinimumBufferMb,
                   selected_buffer_mb)
            << std::endl;
  print_tlb_work_estimate("base", base_work_estimate);
  std::cout << std::endl;

  std::vector<LocalityMeasurement> measurements;
  measurements.reserve(localities_bytes.size() + 16);
  std::vector<TlbMeasurementRecord> measurement_records;
  measurement_records.reserve(localities_bytes.size() *
                              runtime_profile.max_rounds);
  std::vector<TlbPassExecutionSummary> pass_summaries;
  pass_summaries.reserve(4);
  bool measurement_error = false;
  std::string measurement_error_reason;

  bool checkpoint_failed = false;
  size_t prior_file_writer_attempts = 0;
  size_t prior_successful_file_writes = 0;
  std::string snapshot_request = "terminal";
  const bool persists_checkpoints =
      output_session != nullptr && output_session->persists_checkpoints();
  const size_t snapshot_interval_loops = 1;

  std::vector<size_t> final_localities_bytes;
  std::vector<double> p50_latency_ns;
  std::vector<std::vector<double>> sweep_loop_latencies_ns;
  PrivateCacheKneeDetection private_cache_knee;
  TlbBoundaryDetection l1_boundary;
  TlbBoundaryDetection l2_boundary;
  size_t l1_entries = 0;
  size_t l2_entries = 0;
  std::pair<size_t, size_t> l1_entry_range{0, 0};
  std::pair<size_t, size_t> l2_entry_range{0, 0};
  size_t fine_sweep_added_points = 0;
  bool private_cache_interference_elevated = false;
  size_t private_cache_to_l1_distance_bytes = 0;
  size_t private_cache_to_l1_distance_pages = 0;
  bool page_walk_comparison_completed = false;
  size_t planned_points = sweep_points.size();
  size_t validation_planned_points = 0;
  size_t validation_measured_points = 0;
  bool validation_complete = true;
  bool results_complete = false;
  bool run_accepted = false;
  bool conclusions_valid = false;
  std::string analysis_status = "partial";
  std::string reason_code = "partial-results";
  std::string diagnostic_text;
  double total_execution_time_sec = 0.0;

  auto current_elapsed_seconds = [&]() {
    if (execution_seam != nullptr && execution_seam->elapsed_seconds) {
      return execution_seam->elapsed_seconds();
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         *analysis_start)
        .count();
  };

  auto build_current_json = [&]() {
    const TlbAnalysisJsonContext json_context = {
        config,
        cpu_name,
        config.perf_cores,
        config.eff_cores,
        config.logical_cores,
        page_size_bytes,
        l1_cache_size_bytes,
        l2_cache_size_bytes,
        std::max<size_t>(2 * l1_cache_size_bytes, 64 * page_size_bytes),
        analysis_stride_bytes,
        runtime_profile.max_rounds,
        runtime_profile.maximum_accesses,
        page_walk_baseline_locality_bytes,
        kPageWalkComparisonLocalityBytes,
        selected_buffer_mb,
        buffer_context.buffer_locked,
        analysis_status,
        reason_code,
        results_complete,
        run_accepted,
        interrupted,
        diagnostic_text,
        planned_points,
        final_localities_bytes.size(),
        validation_planned_points,
        validation_measured_points,
        validation_complete,
        conclusions_valid,
        sweep_points,
        measurement_records,
        final_localities_bytes,
        l1_boundary,
        l2_boundary,
        private_cache_knee,
        l1_entries,
        l2_entries,
        l1_entry_range.first,
        l1_entry_range.second,
        l2_entry_range.first,
        l2_entry_range.second,
        fine_sweep_added_points,
        private_cache_interference_elevated,
        private_cache_to_l1_distance_bytes,
        private_cache_to_l1_distance_pages,
        can_measure_page_walk_penalty,
        page_walk_comparison_completed,
        total_execution_time_sec,
        runtime_profile,
        available_memory_mb,
        memory_budget_mb,
        estimated_peak_memory_bytes,
        buffer_context.buffer_lock_errno,
        buffer_context.buffer_lock_error,
        base_work_estimate,
        pass_summaries,
        &buffer_context.buffer,
        memory_budget,
        build_manifest,
        run_timestamp,
        environment_start,
        environment_end,
        checkpoint_failed,
        prior_file_writer_attempts,
        prior_successful_file_writes,
        snapshot_request,
        snapshot_interval_loops,
        {},
    };
    return build_tlb_analysis_json(json_context);
  };

  auto invoke_file_checkpoint = [&](const char* request_kind) {
    if (!persists_checkpoints || checkpoint_failed) {
      return true;
    }
    snapshot_request = request_kind;
    prior_file_writer_attempts = output_session->file_writer_attempts();
    prior_successful_file_writes = output_session->successful_file_writes();
    total_execution_time_sec = current_elapsed_seconds();
    if (execution_seam == nullptr) {
      environment_end = capture_host_environment();
    }
    const int ck_status = output_session->checkpoint(
        [&]() { return build_current_json(); }, /*announce_success=*/false);
    if (ck_status != EXIT_SUCCESS) {
      checkpoint_failed = true;
      analysis_status = "failed";
      reason_code = "checkpoint-write-failed";
      run_accepted = false;
      conclusions_valid = false;
      diagnostic_text = "checkpoint write failed";
      return false;
    }
    return true;
  };

  auto execute_measurement_pass = [&](const std::vector<TlbSweepPoint>& points,
                                      TlbMeasurementPass pass,
                                      std::vector<LocalityMeasurement>&
                                          pass_measurements) {
    if (execution_seam != nullptr && effective_stop && effective_stop()) {
      TlbScheduleExecutionResult result;
      result.status = TlbScheduleExecutionStatus::Interrupted;
      return result;
    }
    if (execution_seam != nullptr) {
      TlbScheduleExecutionResult result =
          execution_seam->execute_pass(pass, points);
      append_measurement_records(result.records, pass_measurements);
      measurement_records.insert(measurement_records.end(),
                                 result.records.begin(), result.records.end());
      return result;
    }
    std::optional<TlbMeasurementRecord> failed_record;
    TlbScheduleExecutionResult result = measure_scheduled_points(
        buffer_context, analysis_stride_bytes, page_size_bytes, points,
        effective_chain_mode, *timer_opt, config.tlb_seed, pass,
        runtime_profile, effective_stop, executor_test_control,
        pass_measurements, failed_record, progress);
    measurement_records.insert(measurement_records.end(),
                               result.records.begin(), result.records.end());
    if (failed_record.has_value()) {
      measurement_error_reason = failed_record->reason_code;
      measurement_records.push_back(std::move(*failed_record));
    }
    return result;
  };

  std::cout << std::fixed;
  std::cout.precision(Constants::LATENCY_PRECISION);

  const TlbScheduleExecutionResult base_result = execute_measurement_pass(
      sweep_points, TlbMeasurementPass::Base, measurements);
  if (base_result.status == TlbScheduleExecutionStatus::Error) {
    measurement_error = true;
    if (measurement_error_reason.empty()) {
      measurement_error_reason = "measurement-failed";
    }
  }
  pass_summaries.push_back(summarize_tlb_pass(
      TlbMeasurementPass::Base, sweep_points.size(), base_result));
  print_tlb_pass_completion(TlbMeasurementPass::Base, base_result);
  if (base_result.status == TlbScheduleExecutionStatus::Interrupted) {
    interrupted = true;
    report_interrupt_once();
  }

  if (measurements.empty() && !interrupted && !measurement_error) {
    release_tlb_buffer_context(buffer_context, executor_test_control);
    if (failure_reason != nullptr) {
      *failure_reason = "no-measurements-collected";
    }
    return EXIT_FAILURE;
  }

  const bool base_sweep_complete =
      base_result.status == TlbScheduleExecutionStatus::Complete;

  std::cout << Messages::report_tlb_sweep_legend() << std::endl;
  std::sort(measurements.begin(), measurements.end(),
            [](const LocalityMeasurement& a, const LocalityMeasurement& b) {
              return a.locality_bytes < b.locality_bytes;
            });
  for (size_t locality_index = 0; locality_index < measurements.size();
       ++locality_index) {
    const TlbPairedPointSummary summary = summarize_tlb_paired_point(
        measurement_records, measurements[locality_index].locality_bytes,
        {TlbMeasurementPass::Base});
    if (!summary.available) {
      continue;
    }
    std::cout << Messages::report_tlb_paired_locality_progress(
                     locality_index + 1, localities_bytes.size(),
                     measurements[locality_index].locality_bytes,
                     summary.spread_p50_ns, summary.packed_p50_ns,
                     summary.translation_delta_p50_ns,
                     summary.active_cache_line_footprint_bytes,
                     summary.short_cycle_diagnostic)
              << std::endl;
  }

  flatten_measurements(measurements, final_localities_bytes, p50_latency_ns,
                       sweep_loop_latencies_ns);

  const size_t tlb_guard_bytes =
      std::max<size_t>(2 * l1_cache_size_bytes, 64 * page_size_bytes);

  private_cache_knee = detect_private_cache_knee(
      final_localities_bytes, p50_latency_ns, &sweep_loop_latencies_ns);

  l1_boundary = detect_l1_tlb_boundary(final_localities_bytes, p50_latency_ns,
                                       tlb_guard_bytes, private_cache_knee,
                                       sweep_loop_latencies_ns);

  if (l1_boundary.detected &&
      l1_boundary.boundary_index < final_localities_bytes.size() - 1) {
    const size_t l2_segment_start = std::min(l1_boundary.boundary_index + 2,
                                             final_localities_bytes.size() - 2);
    const size_t l2_guard_bytes =
        std::max(tlb_guard_bytes, l1_boundary.boundary_locality_bytes);
    l2_boundary = detect_tlb_boundary(final_localities_bytes, p50_latency_ns,
                                      l2_segment_start, l2_guard_bytes,
                                      &sweep_loop_latencies_ns);
  }

  std::vector<TlbRefinementTarget> refinement_targets;
  if (refinement_enabled && base_sweep_complete) {
    if (private_cache_knee.detected) {
      refinement_targets.push_back(TlbRefinementTarget{
          private_cache_knee.boundary_index, "private-cache"});
    }
    if (l1_boundary.detected) {
      refinement_targets.push_back(
          TlbRefinementTarget{l1_boundary.boundary_index, "l1"});
    }
    if (l2_boundary.detected) {
      refinement_targets.push_back(
          TlbRefinementTarget{l2_boundary.boundary_index, "l2"});
    }
  }

  std::vector<TlbSweepPoint> refinement_points = build_tlb_refinement_plan(
      final_localities_bytes, refinement_targets, analysis_stride_bytes,
      page_size_bytes, localities_bytes.front(), localities_bytes.back());
  for (size_t i = 0; i < refinement_points.size(); ++i) {
    refinement_points[i].point_index = sweep_points.size() + i;
  }
  planned_points = sweep_points.size() + refinement_points.size();

  // Pass-boundary checkpoint after Base pass.
  if (persists_checkpoints && !interrupted && !measurement_error) {
    analysis_status = "partial";
    reason_code = "base-pass-complete";
    (void)invoke_file_checkpoint("progress");
  }

  if (!refinement_points.empty() && !interrupted && !measurement_error &&
      !checkpoint_failed) {
    std::cout << Messages::msg_tlb_analysis_refinement_start(
                     refinement_points.size())
              << std::endl;
    print_tlb_work_estimate(
        "refinement",
        estimate_tlb_work(refinement_points.size(), estimated_peak_memory_bytes,
                          maximum_tlb_node_count(refinement_points),
                          runtime_profile));
  }

  bool refinement_complete = refinement_points.empty();
  if (!refinement_points.empty() && !interrupted && !measurement_error &&
      !checkpoint_failed) {
    const size_t measurements_before_refinement = measurements.size();
    const TlbScheduleExecutionResult refinement_result =
        execute_measurement_pass(refinement_points,
                                 TlbMeasurementPass::Refinement, measurements);
    if (refinement_result.status == TlbScheduleExecutionStatus::Error) {
      measurement_error = true;
      if (measurement_error_reason.empty()) {
        measurement_error_reason = "measurement-failed";
      }
    }
    pass_summaries.push_back(summarize_tlb_pass(
        TlbMeasurementPass::Refinement, refinement_points.size(),
        refinement_result));
    print_tlb_pass_completion(TlbMeasurementPass::Refinement,
                              refinement_result);
    if (refinement_result.status == TlbScheduleExecutionStatus::Interrupted) {
      interrupted = true;
      report_interrupt_once();
    }
    refinement_complete =
        refinement_result.status == TlbScheduleExecutionStatus::Complete;
    fine_sweep_added_points =
        measurements.size() - measurements_before_refinement;
  }
  sweep_points.insert(sweep_points.end(), refinement_points.begin(),
                      refinement_points.end());

  std::sort(measurements.begin(), measurements.end(),
            [](const LocalityMeasurement& a, const LocalityMeasurement& b) {
              return a.locality_bytes < b.locality_bytes;
            });
  flatten_measurements(measurements, final_localities_bytes, p50_latency_ns,
                       sweep_loop_latencies_ns);

  if (!refinement_points.empty() && persists_checkpoints && !interrupted &&
      !measurement_error && !checkpoint_failed) {
    analysis_status = "partial";
    reason_code = "refinement-pass-complete";
    (void)invoke_file_checkpoint("progress");
  }

  if (!interrupted && effective_stop && effective_stop()) {
    interrupted = true;
    report_interrupt_once();
  }
  const bool main_sweep_complete =
      base_sweep_complete && refinement_complete && !interrupted &&
      !measurement_error && !checkpoint_failed &&
      final_localities_bytes.size() == planned_points;

  private_cache_knee = detect_private_cache_knee(
      final_localities_bytes, p50_latency_ns, &sweep_loop_latencies_ns);

  const TlbRoundPointMatrix discovery_matrix =
      build_tlb_translation_delta_matrix(
          final_localities_bytes, measurement_records,
          {TlbMeasurementPass::Base, TlbMeasurementPass::Refinement});
  TlbBoundaryDetection l1_discovery;
  TlbBoundaryDetection l2_discovery;
  if (main_sweep_complete) {
    l1_discovery = detect_tlb_boundary_robust(
        final_localities_bytes, discovery_matrix, nullptr, 0, tlb_guard_bytes,
        config.tlb_seed);
    if (l1_discovery.discovery.passed &&
        l1_discovery.boundary_index + 2 < final_localities_bytes.size()) {
      const size_t l2_segment_start = l1_discovery.boundary_index + 1;
      const size_t l2_guard_bytes =
          std::max(tlb_guard_bytes, l1_discovery.boundary_locality_bytes);
      l2_discovery = detect_tlb_boundary_robust(
          final_localities_bytes, discovery_matrix, nullptr, l2_segment_start,
          l2_guard_bytes, config.tlb_seed ^ 0x94d049bb133111ebULL);
    }
  }

  const std::vector<TlbSweepPoint> validation_points = build_validation_plan(
      final_localities_bytes, l1_discovery, l2_discovery, analysis_stride_bytes,
      page_size_bytes, sweep_points.size());
  validation_planned_points = validation_points.size();
  validation_complete = validation_points.empty();
  validation_measured_points = 0;
  if (!validation_points.empty() && !interrupted && !measurement_error &&
      !checkpoint_failed) {
    std::cout << Messages::msg_tlb_analysis_validation_start(
                     validation_points.size())
              << std::endl;
    print_tlb_work_estimate(
        "validation",
        estimate_tlb_work(validation_points.size(), estimated_peak_memory_bytes,
                          maximum_tlb_node_count(validation_points),
                          runtime_profile));
    std::vector<LocalityMeasurement> validation_measurements;
    const TlbScheduleExecutionResult validation_result =
        execute_measurement_pass(validation_points,
                                 TlbMeasurementPass::Validation,
                                 validation_measurements);
    validation_measured_points = validation_measurements.size();
    if (validation_result.status == TlbScheduleExecutionStatus::Error) {
      measurement_error = true;
      if (measurement_error_reason.empty()) {
        measurement_error_reason = "measurement-failed";
      }
    }
    pass_summaries.push_back(summarize_tlb_pass(
        TlbMeasurementPass::Validation, validation_points.size(),
        validation_result));
    print_tlb_pass_completion(TlbMeasurementPass::Validation,
                              validation_result);
    if (validation_result.status == TlbScheduleExecutionStatus::Interrupted) {
      interrupted = true;
      report_interrupt_once();
    }
    validation_complete =
        validation_result.status == TlbScheduleExecutionStatus::Complete &&
        validation_measured_points == validation_points.size();

    if (persists_checkpoints && !interrupted && !measurement_error &&
        !checkpoint_failed) {
      analysis_status = "partial";
      reason_code = "validation-pass-complete";
      (void)invoke_file_checkpoint("progress");
    }
  }

  const TlbRoundPointMatrix validation_matrix =
      build_tlb_translation_delta_matrix(final_localities_bytes,
                                         measurement_records,
                                         {TlbMeasurementPass::Validation});
  l1_boundary = TlbBoundaryDetection{};
  l2_boundary = TlbBoundaryDetection{};
  if (main_sweep_complete && validation_complete && !interrupted &&
      !measurement_error && !checkpoint_failed) {
    l1_boundary = detect_tlb_boundary_robust(
        final_localities_bytes, discovery_matrix, &validation_matrix, 0,
        tlb_guard_bytes, config.tlb_seed);
    if (l1_boundary.detected &&
        l1_boundary.boundary_index + 2 < final_localities_bytes.size()) {
      const size_t l2_segment_start = l1_boundary.boundary_index + 1;
      const size_t l2_guard_bytes =
          std::max(tlb_guard_bytes, l1_boundary.boundary_locality_bytes);
      l2_boundary = detect_tlb_boundary_robust(
          final_localities_bytes, discovery_matrix, &validation_matrix,
          l2_segment_start, l2_guard_bytes,
          config.tlb_seed ^ 0x94d049bb133111ebULL);
    }
  }

  if (private_cache_knee.detected) {
    if (l1_boundary.detected && l1_boundary.boundary_locality_bytes >
                                    private_cache_knee.boundary_locality_bytes) {
      private_cache_to_l1_distance_bytes =
          l1_boundary.boundary_locality_bytes -
          private_cache_knee.boundary_locality_bytes;
      private_cache_to_l1_distance_pages =
          (page_size_bytes > 0)
              ? (private_cache_to_l1_distance_bytes / page_size_bytes)
              : 0;

      bool l1_within_two_x_locality = false;
      if (private_cache_knee.boundary_locality_bytes <=
          (std::numeric_limits<size_t>::max() / 2)) {
        l1_within_two_x_locality =
            l1_boundary.boundary_locality_bytes <=
            (2 * private_cache_knee.boundary_locality_bytes);
      }

      if (private_cache_knee.strong_private_cache_candidate) {
        private_cache_interference_elevated =
            l1_within_two_x_locality ||
            (private_cache_to_l1_distance_pages < 128);
      } else {
        private_cache_interference_elevated =
            private_cache_to_l1_distance_pages < 64;
      }
    } else {
      private_cache_interference_elevated =
          private_cache_knee.strong_private_cache_candidate;
    }
  }

  TlbPairedPointSummary large_locality_summary;
  bool large_locality_pass_completed = false;
  const bool large_locality_planned =
      can_measure_page_walk_penalty && main_sweep_complete &&
      validation_complete && !interrupted && !measurement_error &&
      !checkpoint_failed;
  if (large_locality_planned) {
    TlbSweepPoint comparison_point;
    comparison_point.point_index = planned_points + validation_points.size();
    comparison_point.requested_pages =
        kPageWalkComparisonLocalityBytes / page_size_bytes;
    comparison_point.effective_pages = comparison_point.requested_pages;
    comparison_point.locality_bytes = kPageWalkComparisonLocalityBytes;
    comparison_point.stride_bytes = analysis_stride_bytes;
    comparison_point.pointer_count = comparison_point.requested_pages;
    comparison_point.refinement_source = "large-locality";
    print_tlb_work_estimate(
        "large-locality",
        estimate_tlb_work(1, estimated_peak_memory_bytes,
                          comparison_point.requested_pages, runtime_profile));
    std::vector<LocalityMeasurement> comparison_measurements;
    const TlbScheduleExecutionResult comparison_result =
        execute_measurement_pass({comparison_point},
                                 TlbMeasurementPass::LargeLocality,
                                 comparison_measurements);
    pass_summaries.push_back(summarize_tlb_pass(
        TlbMeasurementPass::LargeLocality, 1, comparison_result));
    print_tlb_pass_completion(TlbMeasurementPass::LargeLocality,
                              comparison_result);
    if (comparison_result.status == TlbScheduleExecutionStatus::Interrupted) {
      interrupted = true;
      report_interrupt_once();
    } else if (comparison_result.status == TlbScheduleExecutionStatus::Error) {
      measurement_error = true;
      if (measurement_error_reason.empty()) {
        measurement_error_reason = "measurement-failed";
      }
    }
    large_locality_pass_completed =
        comparison_result.status == TlbScheduleExecutionStatus::Complete;
    if (comparison_result.status == TlbScheduleExecutionStatus::Complete &&
        !comparison_measurements.empty()) {
      large_locality_summary = summarize_tlb_paired_point(
          measurement_records, kPageWalkComparisonLocalityBytes,
          {TlbMeasurementPass::LargeLocality});
      page_walk_comparison_completed = large_locality_summary.available;
    }
  }

  if (!interrupted && effective_stop && effective_stop()) {
    interrupted = true;
    report_interrupt_once();
  }

  results_complete =
      main_sweep_complete && validation_complete &&
      (!large_locality_planned || large_locality_pass_completed) &&
      !interrupted && !measurement_error;

  if (checkpoint_failed) {
    analysis_status = "failed";
    reason_code = "checkpoint-write-failed";
  } else if (measurement_error) {
    analysis_status = "failed";
    reason_code = measurement_error_reason.empty() ? "measurement-failed"
                                                   : measurement_error_reason;
  } else if (results_complete) {
    analysis_status = "complete";
    reason_code = "complete";
  } else if (interrupted) {
    analysis_status = "interrupted";
    reason_code = "interruption-requested";
  } else {
    analysis_status = "partial";
    reason_code = "partial-results";
  }

  run_accepted =
      (analysis_status == "complete" && results_complete && !checkpoint_failed);
  conclusions_valid = run_accepted;

  if (!conclusions_valid) {
    private_cache_knee = PrivateCacheKneeDetection{};
    l1_boundary = TlbBoundaryDetection{};
    l2_boundary = TlbBoundaryDetection{};
    private_cache_to_l1_distance_bytes = 0;
    private_cache_to_l1_distance_pages = 0;
    private_cache_interference_elevated = false;
    page_walk_comparison_completed = false;
  }

  release_tlb_buffer_context(buffer_context, executor_test_control);

  l1_entry_range = validated_entry_range(l1_boundary, page_size_bytes);
  l2_entry_range = validated_entry_range(l2_boundary, page_size_bytes);
  l1_entries = l1_boundary.detected
                   ? l1_entry_range.first +
                         ((l1_entry_range.second - l1_entry_range.first) / 2)
                   : 0;
  l2_entries = l2_boundary.detected
                   ? l2_entry_range.first +
                         ((l2_entry_range.second - l2_entry_range.first) / 2)
                   : 0;

  std::cout << std::endl;
  std::cout << Messages::report_tlb_header() << std::endl;
  std::cout << Messages::report_tlb_run_summary(
                   cpu_name, page_size_bytes, analysis_stride_bytes,
                   runtime_profile.name,
                   latency_chain_mode_to_string(config.latency_chain_mode),
                   latency_chain_mode_to_string(effective_chain_mode),
                   config.tlb_seed, config.user_specified_tlb_seed)
            << std::endl;
  if (fine_sweep_added_points > 0) {
    std::cout << Messages::report_tlb_fine_sweep(
                     fine_sweep_added_points, final_localities_bytes.size())
              << std::endl;
  }
  std::cout << Messages::report_tlb_analysis_status(
                   analysis_status, planned_points,
                   final_localities_bytes.size(), conclusions_valid)
            << std::endl;
  if (runtime_profile.name == "quick") {
    std::cout << Messages::report_tlb_quick_profile_note() << std::endl;
  }

  std::cout << std::endl;
  std::cout << Messages::report_tlb_private_cache_section() << std::endl;
  if (!conclusions_valid) {
    std::cout << Messages::report_tlb_conclusions_unavailable(analysis_status)
              << std::endl;
  } else if (private_cache_knee.detected) {
    const size_t private_cache_locality_kb =
        private_cache_knee.boundary_locality_bytes / Constants::BYTES_PER_KB;
    std::cout << Messages::report_tlb_boundary_kb(private_cache_locality_kb)
              << std::endl;
    std::cout << Messages::report_tlb_confidence(
                     private_cache_knee.confidence, private_cache_knee.step_ns,
                     private_cache_knee.step_percent)
              << std::endl;
    std::cout << Messages::report_tlb_private_cache_candidate(
                     private_cache_knee.strong_private_cache_candidate)
              << std::endl;
    std::cout << Messages::report_tlb_private_cache_interference(
                     private_cache_interference_elevated,
                     private_cache_locality_kb)
              << std::endl;
    if (private_cache_to_l1_distance_bytes > 0) {
      std::cout << Messages::report_tlb_private_cache_l1_distance(
                       private_cache_to_l1_distance_bytes /
                           Constants::BYTES_PER_KB,
                       private_cache_to_l1_distance_pages)
                << std::endl;
    }
  } else {
    std::cout << Messages::report_tlb_not_detected() << std::endl;
  }

  std::cout << std::endl;
  std::cout << Messages::report_tlb_l1_section() << std::endl;
  if (!conclusions_valid) {
    std::cout << Messages::report_tlb_conclusions_unavailable(analysis_status)
              << std::endl;
  } else if (l1_boundary.detected) {
    std::cout << Messages::report_tlb_boundary_kb(
                     l1_boundary.boundary_locality_bytes /
                     Constants::BYTES_PER_KB)
              << std::endl;
    std::cout << Messages::report_tlb_inferred_entries_range(
                     l1_entry_range.first, l1_entry_range.second)
              << std::endl;
    std::cout << Messages::report_tlb_inferred_size_entries(l1_entries)
              << std::endl;
    if (l1_boundary.overlaps_private_cache_knee) {
      std::cout << Messages::report_tlb_private_cache_overlap() << std::endl;
    }
    std::cout << Messages::report_tlb_statistical_confidence(
                     l1_boundary.confidence, l1_boundary.discovery.effect_ns,
                     l1_boundary.discovery.effect_ci.lower_ns,
                     l1_boundary.discovery.effect_ci.upper_ns,
                     l1_boundary.validation.effect_ci.lower_ns,
                     l1_boundary.validation.effect_ci.upper_ns)
              << std::endl;
  } else {
    std::cout << Messages::report_tlb_not_detected() << std::endl;
  }

  std::cout << std::endl;
  std::cout << Messages::report_tlb_l2_section() << std::endl;
  if (!conclusions_valid) {
    std::cout << Messages::report_tlb_conclusions_unavailable(analysis_status)
              << std::endl;
  } else if (l2_boundary.detected) {
    std::cout << Messages::report_tlb_boundary_kb(
                     l2_boundary.boundary_locality_bytes /
                     Constants::BYTES_PER_KB)
              << std::endl;
    std::cout << Messages::report_tlb_inferred_entries_range(
                     l2_entry_range.first, l2_entry_range.second)
              << std::endl;
    std::cout << Messages::report_tlb_inferred_reach_entries(l2_entries)
              << std::endl;
    std::cout << Messages::report_tlb_statistical_confidence(
                     l2_boundary.confidence, l2_boundary.discovery.effect_ns,
                     l2_boundary.discovery.effect_ci.lower_ns,
                     l2_boundary.discovery.effect_ci.upper_ns,
                     l2_boundary.validation.effect_ci.lower_ns,
                     l2_boundary.validation.effect_ci.upper_ns)
              << std::endl;
  } else {
    std::cout << Messages::report_tlb_not_detected() << std::endl;
  }
  std::cout << std::endl;
  if (!conclusions_valid ||
      (can_measure_page_walk_penalty && !page_walk_comparison_completed)) {
    std::cout << Messages::report_tlb_large_locality_paired_interrupted()
              << std::endl;
  } else if (page_walk_comparison_completed) {
    std::cout << Messages::report_tlb_large_locality_paired_comparison(
                     kPageWalkComparisonLocalityBytes,
                     large_locality_summary.spread_p50_ns,
                     large_locality_summary.packed_p50_ns,
                     large_locality_summary.translation_delta_p50_ns,
                     large_locality_summary.spread_actual_pages,
                     large_locality_summary.packed_actual_pages,
                     large_locality_summary.unique_cache_lines,
                     large_locality_summary.active_cache_line_footprint_bytes)
              << std::endl;
  } else {
    std::cout << Messages::report_tlb_large_locality_paired_unavailable(
                     kPageWalkMinimumBufferMb, selected_buffer_mb)
              << std::endl;
  }

  total_execution_time_sec = current_elapsed_seconds();
  if (execution_seam == nullptr) {
    environment_end = capture_host_environment();
  }

  if (execution_seam != nullptr && execution_seam->observe_summary) {
    TlbAnalysisCoordinatorSummary summary;
    if (measurement_error || checkpoint_failed) {
      summary.status = TlbAnalysisCoordinatorStatus::Failed;
    } else if (interrupted) {
      summary.status = TlbAnalysisCoordinatorStatus::Interrupted;
    } else if (conclusions_valid) {
      summary.status = TlbAnalysisCoordinatorStatus::Complete;
    } else {
      summary.status = TlbAnalysisCoordinatorStatus::Partial;
    }
    summary.status_text = analysis_status;
    summary.planned_points = planned_points;
    summary.completed_points = final_localities_bytes.size();
    summary.validation_planned_points = validation_points.size();
    summary.validation_completed_points = validation_measured_points;
    summary.planned_passes = pass_summaries.size();
    summary.completed_passes = static_cast<size_t>(std::count_if(
        pass_summaries.begin(), pass_summaries.end(),
        [](const TlbPassExecutionSummary& pass_summary) {
          return pass_summary.complete;
        }));
    summary.measurement_record_count = measurement_records.size();
    summary.elapsed_seconds = total_execution_time_sec;
    summary.conclusions_valid = conclusions_valid;
    summary.run_accepted = run_accepted;
    summary.large_locality_planned = large_locality_planned;
    summary.large_locality_completed = large_locality_pass_completed;
    summary.pass_summaries = pass_summaries;
    execution_seam->observe_summary(summary);
  }

  if (output_session != nullptr &&
      output_session->kind() == JsonOutputKind::File && !checkpoint_failed) {
    if (!invoke_file_checkpoint("terminal")) {
      if (failure_reason != nullptr) {
        *failure_reason = reason_code;
      }
      return EXIT_FAILURE;
    }
    if (!config.output_file.empty()) {
      std::cout << Messages::msg_results_saved_to(config.output_file)
                << std::endl;
    }
  }

  if (result_json != nullptr) {
    try {
      snapshot_request = "terminal";
      *result_json = build_current_json();
    } catch (const std::exception& error) {
      result_json->clear();
      std::cerr << Messages::error_prefix()
                << Messages::error_json_payload_construction_failed(
                       error.what())
                << std::endl;
      if (failure_reason != nullptr) {
        *failure_reason = "json-payload-construction-failed";
      }
      return EXIT_FAILURE;
    } catch (...) {
      result_json->clear();
      std::cerr << Messages::error_prefix()
                << Messages::error_json_payload_construction_failed("")
                << std::endl;
      if (failure_reason != nullptr) {
        *failure_reason = "json-payload-construction-failed";
      }
      return EXIT_FAILURE;
    }
  }

  if (failure_reason != nullptr && (measurement_error || checkpoint_failed)) {
    *failure_reason = reason_code;
  }
  return (measurement_error || checkpoint_failed) ? EXIT_FAILURE : EXIT_SUCCESS;
}

}  // namespace

void set_tlb_test_hooks(const TlbTestHooks* hooks) {
  TlbTestHookState& state = tlb_test_hook_state();
  if (hooks == nullptr) {
    state.hooks = TlbTestHooks{};
    state.active = false;
    return;
  }
  state.hooks = *hooks;
  state.active = true;
}

const TlbTestHooks* get_tlb_test_hooks() {
  const TlbTestHookState& state = tlb_test_hook_state();
  return state.active ? &state.hooks : nullptr;
}

size_t get_tlb_page_size_bytes() {
  const TlbTestHooks* hooks = get_tlb_test_hooks();
  if (hooks != nullptr && hooks->page_size_bytes != 0) {
    return hooks->page_size_bytes;
  }
  return get_system_page_size_bytes();
}

int parse_tlb_analysis_cli(int argc, char* argv[], TlbCliOptions& options) {
  options = TlbCliOptions{};
  if (argc > 0 && argv != nullptr) {
    options.argv.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
      if (argv[i] != nullptr) {
        options.argv.emplace_back(argv[i]);
      }
    }
  }

  const CliParseResult parsed =
      parse_cli_options(argc, argv, kTlbOptionSpecs);
  if (!parsed.ok) {
    std::cerr << Messages::error_prefix()
              << format_cli_parse_error(
                     parsed, &Messages::error_analyze_tlb_must_be_used_alone())
              << std::endl;
    return EXIT_FAILURE;
  }

  for (const CliParsedOption& opt : parsed.options) {
    switch (opt.id) {
      case TLB_OPT_ANALYZE_TLB:
        break;
      case TLB_OPT_HELP:
        options.help_requested = true;
        break;
      case TLB_OPT_OUTPUT:
        options.output_file = opt.value;
        break;
      case TLB_OPT_SWEEP: {
        TlbSweepSpec spec;
        if (!parse_tlb_sweep_spec(opt.value, spec)) {
          return EXIT_FAILURE;
        }
        for (const auto& existing : options.sweep_specs) {
          if (existing.parameter == spec.parameter) {
            std::cerr << Messages::error_prefix()
                      << Messages::error_duplicate_sweep_parameter(
                             spec.parameter_name)
                      << std::endl;
            return EXIT_FAILURE;
          }
        }
        options.sweep_specs.push_back(std::move(spec));
        options.run_sweep = true;
        break;
      }
      case TLB_OPT_SWEEP_MAX_RUNS: {
        long long val_ll = 0;
        try {
          val_ll = parse_signed_decimal_or_throw(opt.value);
        } catch (const std::out_of_range& err) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(opt.matched_name,
                                                     opt.value, err.what())
                    << std::endl;
          return EXIT_FAILURE;
        }
        if (val_ll <= 0 ||
            val_ll > static_cast<long long>(
                         Constants::LLM_JSON_MAX_SAFE_INTEGER)) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           opt.matched_name, opt.value,
                           Messages::reason_positive_int_range(
                               static_cast<long long>(
                                   Constants::LLM_JSON_MAX_SAFE_INTEGER)))
                    << std::endl;
          return EXIT_FAILURE;
        }
        options.sweep_max_runs = static_cast<size_t>(val_ll);
        break;
      }
      case TLB_OPT_LATENCY_STRIDE: {
        long long val_ll = 0;
        try {
          val_ll = parse_signed_decimal_or_throw(opt.value);
        } catch (const std::out_of_range& err) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(opt.matched_name,
                                                     opt.value, err.what())
                    << std::endl;
          return EXIT_FAILURE;
        }
        if (val_ll <= 0) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           opt.matched_name, opt.value,
                           Messages::error_latency_stride_invalid(
                               val_ll, 1,
                               std::numeric_limits<long long>::max()))
                    << std::endl;
          return EXIT_FAILURE;
        }
        const size_t stride_bytes = static_cast<size_t>(val_ll);
        if ((stride_bytes % sizeof(void*)) != 0) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_latency_stride_alignment(stride_bytes,
                                                                sizeof(void*))
                    << std::endl;
          return EXIT_FAILURE;
        }
        options.latency_stride_bytes = stride_bytes;
        options.user_specified_latency_stride = true;
        break;
      }
      case TLB_OPT_LATENCY_CHAIN_MODE: {
        LatencyChainMode parsed_mode = LatencyChainMode::Auto;
        if (!latency_chain_mode_from_string(opt.value, parsed_mode)) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           opt.matched_name, opt.value,
                           Messages::error_latency_chain_mode_invalid())
                    << std::endl;
          return EXIT_FAILURE;
        }
        if (parsed_mode == LatencyChainMode::GlobalRandom) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_analyze_tlb_global_random_unsupported()
                    << std::endl;
          return EXIT_FAILURE;
        }
        options.latency_chain_mode = parsed_mode;
        options.user_specified_latency_chain_mode = true;
        break;
      }
      case TLB_OPT_TLB_DENSITY: {
        TlbSweepDensity parsed_density = TlbSweepDensity::Medium;
        if (!tlb_sweep_density_from_string(opt.value, parsed_density)) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           opt.matched_name, opt.value,
                           Messages::reason_tlb_density_invalid())
                    << std::endl;
          return EXIT_FAILURE;
        }
        options.tlb_sweep_density = parsed_density;
        options.user_specified_tlb_density = true;
        break;
      }
      case TLB_OPT_SEED: {
        try {
          options.seed = parse_unsigned_decimal_or_throw(opt.value);
        } catch (const std::out_of_range& err) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(opt.matched_name,
                                                     opt.value, err.what())
                    << std::endl;
          return EXIT_FAILURE;
        }
        options.user_specified_seed = true;
        break;
      }
    }
  }

  // Isolated help before OS queries, seed generation, sweep validation, or file creation.
  if (options.help_requested) {
    print_tlb_analysis_help(cli_program_name(argc, argv), std::cout);
    return EXIT_SUCCESS;
  }

  if (options.run_sweep) {
    if (options.output_file.empty()) {
      std::cerr << Messages::error_prefix()
                << Messages::error_sweep_requires_output() << std::endl;
      return EXIT_FAILURE;
    }
    for (const TlbSweepSpec& spec : options.sweep_specs) {
      if (spec.parameter == TlbSweepParameter::LatencyStrideBytes &&
          options.user_specified_latency_stride) {
        std::cerr << Messages::error_prefix()
                  << Messages::error_sweep_option_conflict(
                         "--latency-stride-bytes", spec.parameter_name)
                  << std::endl;
        return EXIT_FAILURE;
      }
      if (spec.parameter == TlbSweepParameter::LatencyChainMode &&
          options.user_specified_latency_chain_mode) {
        std::cerr << Messages::error_prefix()
                  << Messages::error_sweep_option_conflict(
                         "--latency-chain-mode", spec.parameter_name)
                  << std::endl;
        return EXIT_FAILURE;
      }
      if (spec.parameter == TlbSweepParameter::TlbDensity &&
          options.user_specified_tlb_density) {
        std::cerr << Messages::error_prefix()
                  << Messages::error_sweep_option_conflict(
                         "--tlb-density", spec.parameter_name)
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
    const size_t run_count =
        calculate_sweep_run_count_from_specs(options.sweep_specs);
    if (run_count == 0) {
      std::cerr << Messages::error_prefix()
                << Messages::error_sweep_requires_parameter() << std::endl;
      return EXIT_FAILURE;
    }
    if (run_count > options.sweep_max_runs) {
      std::cerr << Messages::error_prefix()
                << Messages::error_sweep_too_many_runs(run_count,
                                                       options.sweep_max_runs)
                << std::endl;
      return EXIT_FAILURE;
    }
  }

  return EXIT_SUCCESS;
}

int validate_tlb_analysis_config(const TlbAnalysisConfig& config,
                                 size_t page_size_bytes) {
  if (config.latency_chain_mode == LatencyChainMode::GlobalRandom) {
    std::cerr << Messages::error_prefix()
              << Messages::error_analyze_tlb_global_random_unsupported()
              << std::endl;
    return EXIT_FAILURE;
  }
  if (config.latency_stride_bytes == 0) {
    std::cerr << Messages::error_prefix()
              << Messages::error_latency_stride_invalid(
                     0, 1, std::numeric_limits<long long>::max())
              << std::endl;
    return EXIT_FAILURE;
  }
  if ((config.latency_stride_bytes % sizeof(uintptr_t)) != 0) {
    std::cerr << Messages::error_prefix()
              << Messages::error_latency_stride_alignment(
                     config.latency_stride_bytes, sizeof(uintptr_t))
              << std::endl;
    return EXIT_FAILURE;
  }
  if (page_size_bytes > 0 && config.latency_stride_bytes > page_size_bytes) {
    std::cerr << Messages::error_prefix()
              << Messages::error_analyze_tlb_stride_exceeds_page(
                     config.latency_stride_bytes, page_size_bytes)
              << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

int build_tlb_analysis_config(const TlbCliOptions& options,
                              TlbAnalysisConfig& config) {
  config = TlbAnalysisConfig{};
  config.help_printed = options.help_requested;
  config.argv = options.argv;
  if (options.help_requested) {
    return EXIT_SUCCESS;
  }

  config.latency_stride_bytes = options.latency_stride_bytes;
  config.latency_chain_mode = options.latency_chain_mode;
  config.tlb_sweep_density = options.tlb_sweep_density;
  config.user_specified_latency_stride = options.user_specified_latency_stride;
  config.user_specified_latency_chain_mode =
      options.user_specified_latency_chain_mode;
  config.user_specified_tlb_density = options.user_specified_tlb_density;
  config.user_specified_tlb_seed = options.user_specified_seed;
  config.tlb_seed =
      options.user_specified_seed ? *options.seed : generate_tlb_base_seed();
  config.output_file = options.output_file;
  config.run_sweep = options.run_sweep;
  config.sweep_max_runs = options.sweep_max_runs;
  config.sweep_specs = options.sweep_specs;

  for (const TlbSweepSpec& spec : config.sweep_specs) {
    switch (spec.parameter) {
      case TlbSweepParameter::LatencyStrideBytes:
        config.swept_stride_bytes = true;
        break;
      case TlbSweepParameter::LatencyChainMode:
        config.swept_chain_mode = true;
        break;
      case TlbSweepParameter::TlbDensity:
        config.swept_tlb_density = true;
        break;
    }
  }

  const TlbTestHooks* hooks = get_tlb_test_hooks();
  if (hooks != nullptr && hooks->use_system_info) {
    config.macos_version = hooks->macos_version;
    config.perf_cores = hooks->performance_cores;
    config.eff_cores = hooks->efficiency_cores;
    config.logical_cores = hooks->total_logical_cores;
  } else {
    config.macos_version = get_macos_version();
    config.perf_cores = get_performance_cores();
    config.eff_cores = get_efficiency_cores();
    config.logical_cores = get_total_logical_cores();
  }

  const size_t page_size_bytes = get_tlb_page_size_bytes();
  if (page_size_bytes < sizeof(uintptr_t)) {
    return EXIT_FAILURE;
  }

  if (config.run_sweep) {
    if (!preflight_tlb_sweep(config, page_size_bytes)) {
      return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
  }

  return validate_tlb_analysis_config(config, page_size_bytes);
}

int execute_tlb_analysis_run(const TlbAnalysisConfig& config,
                             JsonOutputSession* output_session,
                             bool install_signal_mask,
                             bool print_banner,
                             nlohmann::ordered_json* collected_json,
                             std::string* failure_reason,
                             ProgressReporter* progress) noexcept {
  try {
    if (config.help_printed) {
      return EXIT_SUCCESS;
    }
    if (print_banner) {
      print_runtime_banner();
    }
    TlbAnalysisConfig effective_config = config;
    if (install_signal_mask) {
      effective_config.main_thread_qos =
          prepare_main_thread_benchmark_qos(MainThreadQosSetter{}, false);
    }
    std::optional<BenchmarkSignalMaskGuard> signal_guard;
    if (install_signal_mask) {
      signal_guard.emplace();
    }

    const bool need_in_memory_json =
        collected_json != nullptr ||
        (output_session != nullptr &&
         output_session->kind() == JsonOutputKind::Stdout);
    nlohmann::ordered_json built_json;
    const int run_status = run_tlb_analysis_impl(
        effective_config, {}, nullptr, output_session,
        need_in_memory_json ? &built_json : nullptr, failure_reason, progress);

    if (collected_json != nullptr && !built_json.empty()) {
      *collected_json = built_json;
    }
    if (output_session != nullptr &&
        output_session->kind() == JsonOutputKind::Stdout &&
        !built_json.empty()) {
      if (output_session->write_final(built_json) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
      }
    }
    return run_status;
  } catch (const std::exception& err) {
    if (failure_reason != nullptr) {
      *failure_reason = "runner-exception";
    }
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception("TLB analysis",
                                                             err.what())
              << std::endl;
  } catch (...) {
    if (failure_reason != nullptr) {
      *failure_reason = "runner-unknown-exception";
    }
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception("TLB analysis", "")
              << std::endl;
  }
  return EXIT_FAILURE;
}

int run_tlb_analysis_mode(int argc, char* argv[]) {
  install_signal_handlers();

  TlbCliOptions options;
  if (parse_tlb_analysis_cli(argc, argv, options) != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (options.help_requested) {
    return EXIT_SUCCESS;
  }

  TlbAnalysisConfig config;
  if (build_tlb_analysis_config(options, config) != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }

  JsonOutputTarget output_target;
  try {
    output_target = make_json_output_target(
        config.output_file, JsonFilePathPolicy::ResolveAgainstCurrentDirectory);
  } catch (const std::exception& err) {
    report_json_boundary_failure(
        config.output_file,
        Messages::error_json_output_initialization_failed(err.what()));
    return EXIT_FAILURE;
  } catch (...) {
    report_json_boundary_failure(
        config.output_file,
        Messages::error_json_output_initialization_failed(""));
    return EXIT_FAILURE;
  }

  std::optional<JsonOutputSession> output_session;
  try {
    output_session.emplace(std::move(output_target));
  } catch (const std::exception& err) {
    report_json_boundary_failure(
        config.output_file,
        Messages::error_json_output_initialization_failed(err.what()));
    return EXIT_FAILURE;
  } catch (...) {
    report_json_boundary_failure(
        config.output_file,
        Messages::error_json_output_initialization_failed(""));
    return EXIT_FAILURE;
  }

  if (config.run_sweep) {
    try {
      const SweepExecutionResult execution =
          run_tlb_sweep(config, *output_session);
      if (output_session->kind() == JsonOutputKind::Stdout &&
          !execution.output_json.empty() &&
          output_session->write_final(execution.output_json) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
      }
      return execution.exit_code;
    } catch (const std::exception& err) {
      std::cerr << Messages::error_prefix()
                << Messages::error_command_execution_exception("Sweep",
                                                               err.what())
                << std::endl;
    } catch (...) {
      std::cerr << Messages::error_prefix()
                << Messages::error_command_execution_exception("Sweep", "")
                << std::endl;
    }
    return EXIT_FAILURE;
  }

  ProgressReporter progress;
  return execute_tlb_analysis_run(config, &*output_session,
                                  /*install_signal_mask=*/true,
                                  /*print_banner=*/true,
                                  /*collected_json=*/nullptr,
                                  /*failure_reason=*/nullptr,
                                  &progress);
}

int run_tlb_analysis(const TlbAnalysisConfig& config) {
  if (config.help_printed) {
    return EXIT_SUCCESS;
  }
  nlohmann::ordered_json result_json;
  nlohmann::ordered_json* result_json_out =
      config.output_file.empty() ? nullptr : &result_json;
  ProgressReporter progress;
  const int run_status = run_tlb_analysis_impl(
      config, {}, nullptr, nullptr, result_json_out, nullptr, &progress);
  if (persist_tlb_analysis_payload(config.output_file, result_json) !=
      EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  return run_status;
}

int run_tlb_analysis_collect(const TlbAnalysisConfig& config,
                             nlohmann::ordered_json& result_json,
                             std::string* failure_reason,
                             ProgressReporter* progress) {
  return execute_tlb_analysis_run(config, /*output_session=*/nullptr,
                                  /*install_signal_mask=*/false,
                                  /*print_banner=*/false, &result_json,
                                  failure_reason, progress);
}

int run_tlb_analysis(const TlbAnalysisConfig& config,
                     const TlbStopRequested& stop_requested,
                     const TlbAnalysisExecutionSeam& execution_seam) {
  nlohmann::ordered_json result_json;
  nlohmann::ordered_json* result_json_out =
      config.output_file.empty() ? nullptr : &result_json;
  const int run_status = run_tlb_analysis_impl(
      config, stop_requested, &execution_seam, nullptr, result_json_out, nullptr);
  if (persist_tlb_analysis_payload(config.output_file, result_json) !=
      EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  return run_status;
}

int run_tlb_analysis_collect(const TlbAnalysisConfig& config,
                             const TlbStopRequested& stop_requested,
                             const TlbAnalysisExecutionSeam& execution_seam,
                             nlohmann::ordered_json& result_json) {
  return run_tlb_analysis_impl(config, stop_requested, &execution_seam, nullptr,
                               &result_json, nullptr);
}
