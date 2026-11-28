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
 * @file tlb_json.h
 * @brief Schema-5 JSON serialization helpers for standalone TLB analysis mode
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#ifndef TLB_JSON_H
#define TLB_JSON_H

#include <cstddef>
#include <string>
#include <vector>

#include "core/audit/host_environment.h"
#include "core/memory/memory_manager.h"
#include "third_party/nlohmann/json.hpp"
#include "tlb_analysis/tlb_analysis.h"
#include "tlb_analysis/tlb_runtime_policy.h"

/**
 * @struct TlbAnalysisJsonContext
 * @brief Input bundle for writing standalone TLB analysis Schema-5 JSON output.
 */
struct TlbAnalysisJsonContext {
  const TlbAnalysisConfig& config;
  const std::string& cpu_name;
  int perf_cores = 0;
  int eff_cores = 0;
  int logical_cores = 0;
  size_t page_size_bytes = 0;
  size_t l1_cache_size_bytes = 0;
  size_t l2_cache_size_bytes = 0;
  size_t tlb_guard_bytes = 0;
  size_t stride_bytes = 0;
  size_t maximum_rounds_per_pass = 0;
  size_t profile_access_cap = 0;
  size_t page_walk_baseline_locality_bytes = 0;
  size_t page_walk_comparison_locality_bytes = 0;
  size_t selected_buffer_mb = 0;
  bool buffer_locked = false;
  std::string analysis_status = "failed";
  std::string reason_code = "failed";
  bool results_complete = false;
  bool run_accepted = false;
  bool interruption_requested = false;
  std::string diagnostic;
  size_t planned_points = 0;
  size_t measured_points = 0;
  size_t validation_planned_points = 0;
  size_t validation_measured_points = 0;
  bool validation_complete = false;
  bool conclusions_valid = false;
  const std::vector<TlbSweepPoint>& sweep_points;
  const std::vector<TlbMeasurementRecord>& measurement_records;
  const std::vector<size_t>& localities_bytes;
  const TlbBoundaryDetection& l1_boundary;
  const TlbBoundaryDetection& l2_boundary;
  const PrivateCacheKneeDetection& private_cache_knee;
  size_t l1_entries = 0;
  size_t l2_entries = 0;
  size_t l1_entries_min = 0;
  size_t l1_entries_max = 0;
  size_t l2_entries_min = 0;
  size_t l2_entries_max = 0;
  size_t fine_sweep_added_points = 0;
  bool private_cache_interference_elevated = false;
  size_t private_cache_to_l1_distance_bytes = 0;
  size_t private_cache_to_l1_distance_pages = 0;
  bool can_measure_page_walk_penalty = false;
  bool page_walk_comparison_completed = false;
  double total_execution_time_sec = 0.0;
  TlbRuntimeProfile runtime_profile;
  size_t available_memory_mb = 0;
  size_t memory_budget_mb = 0;
  size_t estimated_peak_memory_bytes = 0;
  int buffer_lock_errno = 0;
  std::string buffer_lock_error;
  TlbWorkEstimate base_work_estimate;
  std::vector<TlbPassExecutionSummary> pass_summaries;
  const AllocatedBufferEvidence* buffer_evidence = nullptr;
  TlbMemoryBudget memory_budget;
  nlohmann::ordered_json build_manifest;
  std::string timestamp;
  AuditHostEnvironmentSnapshot environment_start;
  AuditHostEnvironmentSnapshot environment_end;
  bool checkpoint_failed = false;
  size_t prior_file_writer_attempts = 0;
  size_t prior_successful_file_writes = 0;
  std::string snapshot_request = "terminal";
  size_t snapshot_interval_loops = 1;
  std::vector<std::string> quality_warnings;
};

/** Collect deduplicated quality-warning tokens for a TLB run. */
std::vector<std::string> collect_tlb_quality_warning_tokens(
    const TlbAnalysisJsonContext& context);

/** Build the complete standalone TLB analysis Schema-5 JSON payload in memory. */
nlohmann::ordered_json build_tlb_analysis_json(
    const TlbAnalysisJsonContext& context);

/** Build and atomically replace a file with standalone TLB Schema-5 JSON. */
int save_tlb_analysis_to_json(const TlbAnalysisJsonContext& context);

#endif  // TLB_JSON_H
