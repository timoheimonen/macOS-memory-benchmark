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
 * @file tlb_analysis.h
 * @brief Standalone audited `-T` / `--analyze-tlb` CLI, config, and coordinator interfaces
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#ifndef TLB_ANALYSIS_H
#define TLB_ANALYSIS_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/config/constants.h"
#include "core/memory/memory_utils.h"
#include "core/system/benchmark_qos.h"
#include "third_party/nlohmann/json.hpp"
#include "tlb_analysis/tlb_executor.h"
#include "tlb_analysis/tlb_measurement_scheduler.h"
#include "tlb_analysis/tlb_runtime_policy.h"
#include "tlb_analysis/tlb_sweep_planner.h"

class JsonOutputSession;
class ProgressReporter;

inline constexpr int kTlbJsonSchemaVersion = 5;
inline constexpr const char* kTlbJsonModeName =
    Constants::TLB_ANALYSIS_JSON_MODE_NAME;
inline constexpr const char* kTlbMethodologyVersion =
    "tlb-analysis-v5-arm64-paired-seeded-audited";
inline constexpr const char* kTlbComponentIdentityVersion =
    "tlb-analysis-components-v5";
inline constexpr const char* kTlbWorkPlanIdentityVersion =
    "tlb-analysis-work-plan-v5";
inline constexpr const char* kTlbChainIdentityVersion = "tlb-chain-v5";
inline constexpr const char* kTlbRunPolicyVersion =
    "bounded-pass-snapshots-v1";

/** Supported sweepable axes for standalone `-T` / `--analyze-tlb`. */
enum class TlbSweepParameter : uint8_t {
  LatencyStrideBytes = 0,
  LatencyChainMode,
  TlbDensity,
};

/** One parsed typed sweep point for `--analyze-tlb`. */
struct TlbSweepValue {
  std::string raw_value;
  size_t integer_value = 0;
  LatencyChainMode chain_mode = LatencyChainMode::Auto;
  TlbSweepDensity tlb_density = TlbSweepDensity::Medium;
};

/** One validated `--sweep key=v1,v2,...` dimension for `--analyze-tlb`. */
struct TlbSweepSpec {
  TlbSweepParameter parameter = TlbSweepParameter::LatencyStrideBytes;
  std::string parameter_name;
  std::vector<TlbSweepValue> values;
};

/** Raw parsed CLI options for `-T` / `--analyze-tlb`. */
struct TlbCliOptions {
  size_t latency_stride_bytes = Constants::LATENCY_STRIDE_BYTES;
  LatencyChainMode latency_chain_mode = LatencyChainMode::Auto;
  TlbSweepDensity tlb_sweep_density = TlbSweepDensity::Medium;
  std::optional<uint64_t> seed;
  std::string output_file;
  bool run_sweep = false;
  size_t sweep_max_runs = Constants::DEFAULT_ANALYZE_TLB_SWEEP_MAX_RUNS;
  std::vector<TlbSweepSpec> sweep_specs;
  bool help_requested = false;
  bool user_specified_latency_stride = false;
  bool user_specified_latency_chain_mode = false;
  bool user_specified_tlb_density = false;
  bool user_specified_seed = false;
  std::vector<std::string> argv;
};

/** Standalone resolved command configuration for `-T` / `--analyze-tlb`. */
struct TlbAnalysisConfig {
  size_t latency_stride_bytes = Constants::LATENCY_STRIDE_BYTES;
  LatencyChainMode latency_chain_mode = LatencyChainMode::Auto;
  TlbSweepDensity tlb_sweep_density = TlbSweepDensity::Medium;
  uint64_t tlb_seed = 0;
  bool user_specified_tlb_seed = false;
  bool user_specified_latency_stride = false;
  bool user_specified_latency_chain_mode = false;
  bool user_specified_tlb_density = false;
  bool swept_stride_bytes = false;
  bool swept_chain_mode = false;
  bool swept_tlb_density = false;
  bool help_printed = false;
  bool run_sweep = false;
  size_t sweep_max_runs = Constants::DEFAULT_ANALYZE_TLB_SWEEP_MAX_RUNS;
  std::vector<TlbSweepSpec> sweep_specs;
  bool collect_json_for_sweep = false;
  std::string output_file;
  std::vector<std::string> argv;
  std::string macos_version;
  int perf_cores = 0;
  int eff_cores = 0;
  int logical_cores = 0;
  MainThreadQosResult main_thread_qos;
};

/** Deterministic platform, seed, stop, and executor hooks for TLB tests. */
struct TlbTestHooks {
  bool use_system_info = false;
  std::string cpu_name;
  std::string macos_version;
  int performance_cores = 0;
  int efficiency_cores = 0;
  int total_logical_cores = 1;
  size_t l1_cache_size = 0;
  size_t l2_cache_size = 0;
  uint64_t generated_seed = 0;
  size_t page_size_bytes = 0;
  size_t available_memory_mb = 0;
  bool use_memory_override = false;
  std::function<bool()> stop_requested;
  const TlbExecutorTestControl* executor_test_control = nullptr;
};

/** Install or clear deterministic TLB test hooks (not thread-safe). */
void set_tlb_test_hooks(const TlbTestHooks* hooks);

/** Return active TLB test hooks, or nullptr if unset. */
const TlbTestHooks* get_tlb_test_hooks();

/** Return effective OS page size in bytes for TLB validation/execution. */
size_t get_tlb_page_size_bytes();

/** Deterministic percentile-bootstrap interval for a paired median effect. */
struct TlbBootstrapInterval {
  double lower_ns = 0.0;
  double upper_ns = 0.0;
  size_t paired_sample_count = 0;
  size_t bootstrap_resamples = 0;
};

/** Discovery or validation evidence for one boundary candidate. */
struct TlbBoundaryEvidence {
  bool available = false;
  bool passed = false;
  double effect_ns = 0.0;
  double minimum_effect_ns = 0.0;
  double noise_floor_ns = 0.0;
  TlbBootstrapInterval effect_ci;
  size_t persistence_points_passed = 0;
  size_t persistence_points_required = 2;
  std::string rejection_reason;
};

/** Accepted or rejected changepoint candidate retained for diagnostics. */
struct TlbBoundaryCandidate {
  size_t boundary_index = 0;
  size_t boundary_locality_bytes = 0;
  size_t bracket_lower_bytes = 0;
  size_t bracket_upper_bytes = 0;
  TlbBoundaryEvidence discovery;
  TlbBoundaryEvidence validation;
  bool accepted = false;
};

/** Round-major matrix. Rows are rounds and columns are locality points. */
using TlbRoundPointMatrix = std::vector<std::vector<double>>;

/** Deterministic aggregate of same-round spread/packed measurements for one locality. */
struct TlbPairedPointSummary {
  bool available = false;
  double spread_p50_ns = 0.0;
  double packed_p50_ns = 0.0;
  double translation_delta_p50_ns = 0.0;
  size_t spread_actual_pages = 0;
  size_t packed_actual_pages = 0;
  size_t unique_cache_lines = 0;
  size_t active_cache_line_footprint_bytes = 0;
  size_t node_count = 0;
  bool short_cycle_diagnostic = false;
};

/** Terminal coordinator state for one standalone TLB analysis run. */
enum class TlbAnalysisCoordinatorStatus {
  Complete = 0,
  Interrupted,
  Failed,
  Partial,
};

/** Exact pass and point accounting exposed by the injectable coordinator seam. */
struct TlbAnalysisCoordinatorSummary {
  TlbAnalysisCoordinatorStatus status = TlbAnalysisCoordinatorStatus::Failed;
  std::string status_text = "failed";
  size_t planned_points = 0;
  size_t completed_points = 0;
  size_t validation_planned_points = 0;
  size_t validation_completed_points = 0;
  size_t planned_passes = 0;
  size_t completed_passes = 0;
  size_t measurement_record_count = 0;
  double elapsed_seconds = 0.0;
  bool conclusions_valid = false;
  bool run_accepted = false;
  bool large_locality_planned = false;
  bool large_locality_completed = false;
  std::vector<TlbPassExecutionSummary> pass_summaries;
};

using TlbAnalysisPassExecutor = std::function<TlbScheduleExecutionResult(
    TlbMeasurementPass, const std::vector<TlbSweepPoint>&)>;
using TlbAnalysisSummaryObserver =
    std::function<void(const TlbAnalysisCoordinatorSummary&)>;

/**
 * @brief Minimal non-hardware execution seam for the real TLB coordinator.
 */
struct TlbAnalysisExecutionSeam {
  size_t page_size_bytes = 0;
  size_t l1_cache_size_bytes = 0;
  size_t l2_cache_size_bytes = 0;
  size_t selected_buffer_mb = 0;
  size_t available_memory_mb = 0;
  std::string cpu_name;
  TlbAnalysisPassExecutor execute_pass;
  TlbAnalysisSummaryObserver observe_summary;
  std::function<double()> elapsed_seconds;
};

/**
 * @struct TlbBoundaryDetection
 * @brief Boundary-detection result for TLB working-set transition analysis
 */
struct TlbBoundaryDetection {
  bool detected = false;
  size_t segment_start_index = 0;
  size_t boundary_index = 0;
  size_t boundary_locality_bytes = 0;
  double baseline_ns = 0.0;
  double boundary_latency_ns = 0.0;
  double step_ns = 0.0;
  double step_percent = 0.0;
  bool persistent_jump = false;
  bool overlaps_private_cache_knee = false;
  size_t bracket_lower_bytes = 0;
  size_t bracket_upper_bytes = 0;
  TlbBoundaryEvidence discovery;
  TlbBoundaryEvidence validation;
  std::vector<TlbBoundaryCandidate> candidates;
  std::string confidence;
};

/**
 * @struct PrivateCacheKneeDetection
 * @brief Detected private-cache knee candidate in locality sweep.
 */
struct PrivateCacheKneeDetection {
  bool detected = false;
  size_t boundary_index = 0;
  size_t boundary_locality_bytes = 0;
  double step_ns = 0.0;
  double step_percent = 0.0;
  std::string confidence;
  bool strong_private_cache_candidate = false;
  bool early_cache_candidate = false;
  bool may_interfere_with_tlb = false;
};

TlbBoundaryDetection detect_tlb_boundary(
    const std::vector<size_t>& locality_bytes,
    const std::vector<double>& p50_latency_ns,
    size_t segment_start_index,
    size_t min_locality_bytes = 0,
    const std::vector<std::vector<double>>* loop_latencies = nullptr);

TlbRoundPointMatrix build_tlb_translation_delta_matrix(
    const std::vector<size_t>& locality_bytes,
    const std::vector<TlbMeasurementRecord>& records,
    const std::vector<TlbMeasurementPass>& included_passes);

TlbPairedPointSummary summarize_tlb_paired_point(
    const std::vector<TlbMeasurementRecord>& records,
    size_t locality_bytes,
    const std::vector<TlbMeasurementPass>& included_passes);

TlbBoundaryDetection detect_tlb_boundary_robust(
    const std::vector<size_t>& locality_bytes,
    const TlbRoundPointMatrix& discovery_matrix,
    const TlbRoundPointMatrix* validation_matrix,
    size_t segment_start_index,
    size_t min_locality_bytes,
    uint64_t bootstrap_seed);

std::string classify_tlb_confidence(double step_ns,
                                    double step_percent,
                                    bool persistent_jump);

PrivateCacheKneeDetection detect_private_cache_knee(
    const std::vector<size_t>& locality_bytes,
    const std::vector<double>& p50_latency_ns,
    const std::vector<std::vector<double>>* loop_latencies = nullptr);

/** Parse and validate `-T` / `--analyze-tlb` 9-option CLI arguments. */
int parse_tlb_analysis_cli(int argc, char* argv[], TlbCliOptions& options);

/** Resolve CLI options into a `TlbAnalysisConfig` (with seed, page-size, and sweep preflight). */
int build_tlb_analysis_config(const TlbCliOptions& options,
                              TlbAnalysisConfig& config);

/** Validate a single resolved `TlbAnalysisConfig` against page size and chain rules. */
int validate_tlb_analysis_config(const TlbAnalysisConfig& config,
                                 size_t page_size_bytes);

/** Execute one concrete `TlbAnalysisConfig` directly via an optional caller session. */
int execute_tlb_analysis_run(const TlbAnalysisConfig& config,
                             JsonOutputSession* output_session,
                             bool install_signal_mask,
                             bool print_banner,
                             nlohmann::ordered_json* collected_json = nullptr,
                             std::string* failure_reason = nullptr,
                             ProgressReporter* progress = nullptr) noexcept;

/** Run standalone TLB analysis mode from main(argc, argv). */
int run_tlb_analysis_mode(int argc, char* argv[]);

/** Run standalone TLB analysis mode with a resolved config (supports optional output_file). */
int run_tlb_analysis(const TlbAnalysisConfig& config);

/** Run standalone TLB analysis and collect its schema-5 JSON payload in memory. */
int run_tlb_analysis_collect(const TlbAnalysisConfig& config,
                             nlohmann::ordered_json& result_json,
                             std::string* failure_reason = nullptr,
                             ProgressReporter* progress = nullptr);

/** Run the production coordinator with injected setup and pass execution. */
int run_tlb_analysis(const TlbAnalysisConfig& config,
                     const TlbStopRequested& stop_requested,
                     const TlbAnalysisExecutionSeam& execution_seam);

/** Run the deterministic TLB coordinator seam and collect schema-5 JSON in memory. */
int run_tlb_analysis_collect(
    const TlbAnalysisConfig& config,
    const TlbStopRequested& stop_requested,
    const TlbAnalysisExecutionSeam& execution_seam,
    nlohmann::ordered_json& result_json);

#endif  // TLB_ANALYSIS_H
