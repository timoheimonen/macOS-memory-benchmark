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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/config/constants.h"
#include "core/config/version.h"
#include "core_to_core/core_to_core_latency_json.h"
#include "gpu_bandwidth/gpu_backend.h"
#include "gpu_bandwidth/gpu_json.h"
#include "gpu_bandwidth/gpu_runner.h"
#include "output/console/messages/messages_api.h"
#include "output/json/json_output/json_output_api.h"
#include "tlb_analysis/tlb_json.h"

namespace {

class TemporaryJsonFile {
 public:
  explicit TemporaryJsonFile(const std::string& stem) {
    static std::atomic<unsigned long> sequence{0};
    path_ = std::filesystem::path("/tmp") /
            ("membenchmark_schema_" + stem + "_" +
             std::to_string(::getpid()) + "_" +
             std::to_string(sequence.fetch_add(1)) + ".json");
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
    std::filesystem::remove(path_.string() + ".tmp", ignored);
  }

  ~TemporaryJsonFile() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
    std::filesystem::remove(path_.string() + ".tmp", ignored);
  }

  TemporaryJsonFile(const TemporaryJsonFile&) = delete;
  TemporaryJsonFile& operator=(const TemporaryJsonFile&) = delete;

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

nlohmann::json read_json_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  nlohmann::json parsed;
  in >> parsed;
  return parsed;
}

TlbMeasurementRecord make_paired_tlb_record(TlbMeasurementPass pass,
                                            size_t point_index,
                                            size_t locality_bytes,
                                            size_t round_index,
                                            size_t order_index,
                                            uint64_t task_seed,
                                            double spread_latency_ns) {
  TlbMeasurementRecord record{pass,
                              point_index,
                              locality_bytes,
                              round_index,
                              order_index,
                              task_seed,
                              spread_latency_ns};
  const size_t page_size = 16384;
  const size_t requested_pages = locality_bytes / page_size;
  record.status = "measured";
  record.reason_code = "measured";
  record.paired.available = true;
  record.paired.spread_measured_first = (round_index % 2) == 0;
  record.paired.spread.seed = task_seed + 1;
  record.paired.spread.latency_ns = spread_latency_ns;
  record.paired.spread.pilot_access_count = 4096;
  record.paired.spread.pilot_duration_ns = 40960.0;
  record.paired.spread.pilot_end_pointer_verified = true;
  record.paired.spread.access_count = 1000000;
  record.paired.spread.duration_ns = 1000000.0 * spread_latency_ns;
  record.paired.spread.main_end_pointer_verified = true;
  record.paired.spread.chain_protected_read_only = true;
  record.paired.spread.status = "measured";
  record.paired.spread.reason_code = "measured";
  record.paired.spread.diagnostics = {
      TlbChainLayout::Spread,
      TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      requested_pages,
      requested_pages,
      requested_pages,
      requested_pages,
      1,
      locality_bytes,
      page_size,
      64,
      64,
      task_seed + 1,
      true,
      std::string(64, 'a'),
  };
  record.paired.packed.seed = task_seed + 2;
  record.paired.packed.latency_ns = spread_latency_ns - 5.0;
  record.paired.packed.pilot_access_count = 4096;
  record.paired.packed.pilot_duration_ns = 32768.0;
  record.paired.packed.pilot_end_pointer_verified = true;
  record.paired.packed.access_count = 1250000;
  record.paired.packed.duration_ns = 1250000.0 * (spread_latency_ns - 5.0);
  record.paired.packed.main_end_pointer_verified = true;
  record.paired.packed.chain_protected_read_only = true;
  record.paired.packed.status = "measured";
  record.paired.packed.reason_code = "measured";
  record.paired.packed.diagnostics = {
      TlbChainLayout::Packed,
      TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      requested_pages,
      std::max<size_t>(1, (requested_pages + 255) / 256),
      requested_pages,
      requested_pages,
      std::min<size_t>(requested_pages, 256),
      requested_pages * 64,
      page_size,
      64,
      64,
      task_seed + 2,
      true,
      std::string(64, 'b'),
  };
  record.paired.translation_delta_ns = 5.0;
  return record;
}

struct TlbSchemaFixture {
  TlbAnalysisConfig config;
  std::string cpu_name = "test-cpu";
  std::vector<size_t> localities_bytes = {16 * Constants::BYTES_PER_KB};
  std::vector<TlbSweepPoint> sweep_points = {{0, 1, 1, 16 * Constants::BYTES_PER_KB, 64, 256, "base",
                                              16 * Constants::BYTES_PER_KB, 16 * Constants::BYTES_PER_KB}};
  std::vector<TlbMeasurementRecord> measurement_records;
  TlbBoundaryDetection l1_boundary;
  TlbBoundaryDetection l2_boundary;
  PrivateCacheKneeDetection private_cache_knee;

  TlbAnalysisJsonContext make_context(const std::string& status, bool run_accepted) const {
    TlbAnalysisJsonContext ctx{
        config,
        cpu_name,
        4,
        6,
        10,
        16384,
        131072,
        1024 * 1024,
        4 * 1024 * 1024,
        64,
        2,
        1000,
        16 * Constants::BYTES_PER_KB,
        512 * Constants::BYTES_PER_MB,
        1024,
        true,
        status,
        run_accepted ? "complete" : status,
        run_accepted,
        run_accepted,
        false,
        "",
        1,
        1,
        1,
        1,
        run_accepted,
        run_accepted,
        sweep_points,
        measurement_records,
        localities_bytes,
        l1_boundary,
        l2_boundary,
        private_cache_knee,
    };
    ctx.can_measure_page_walk_penalty = true;
    ctx.total_execution_time_sec = 3.0;
    ctx.environment_start.thermal_state = "nominal";
    ctx.environment_start.low_power_mode_available = true;
    ctx.environment_start.low_power_mode_enabled = false;
    ctx.environment_start.physical_memory_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    ctx.environment_end = ctx.environment_start;
    ctx.snapshot_request = "terminal";
    ctx.snapshot_interval_loops = 1;
    return ctx;
  }
};

CoreToCoreLatencyMetadata make_core_to_core_metadata() {
  CoreToCoreLatencyMetadata metadata;
  metadata.build_manifest = build_provenance_manifest_json(
      R"({"manifest_version":1,"status":"complete","reason_code":"complete","git_commit":"abc123","git_dirty":false,"compiler":"clang++","compile_flags":"-std=c++17","link_flags":"","target_arch":"arm64","sdk":"macosx","min_os":"26.0"})",
      std::string(64, 'a'));
  metadata.timestamp = "2026-01-01T00:00:00Z";
  metadata.cpu_name = "test-cpu";
  metadata.macos_version = "26.0";
  metadata.performance_core_count = 4;
  metadata.efficiency_core_count = 6;
  metadata.logical_core_count = 10;
  metadata.page_size_bytes = 16384;
  metadata.l1_data_cache_bytes = 131072;
  metadata.l2_data_cache_bytes = 4194304;
  metadata.available_memory_bytes = 8589934592ULL;
  metadata.available_memory_source = "sysctl-hw.memsize";
  metadata.main_thread_qos = {true, true, 0};
  metadata.environment_start = {"nominal", true, false, 16ULL * 1024ULL * 1024ULL * 1024ULL};
  metadata.environment_end = metadata.environment_start;
  return metadata;
}

}  // namespace

TEST(JsonSchemaTest, TlbAnalysisExporterIncludesModeAndCoreCounts) {
  constexpr uint64_t kConfigSeed = 18446744073709551615ULL;
  constexpr uint64_t kFirstTaskSeed = 18446744073709551613ULL;
  const TemporaryJsonFile output_file("tlb_schema");
  TlbSchemaFixture fixture;
  fixture.config.output_file = output_file.path().string();
  fixture.config.argv = {"./memory_benchmark", "-T", "-D", "high", "-o", output_file.path().string()};
  fixture.config.tlb_sweep_density = TlbSweepDensity::High;
  fixture.config.user_specified_tlb_density = true;
  fixture.config.tlb_seed = kConfigSeed;
  fixture.config.user_specified_tlb_seed = true;
  fixture.config.main_thread_qos.requested = true;
  fixture.config.main_thread_qos.applied = true;
  fixture.config.main_thread_qos.code = 0;

  fixture.measurement_records = {
      make_paired_tlb_record(TlbMeasurementPass::Base, 0, 16 * Constants::BYTES_PER_KB, 0, 0, kFirstTaskSeed, 15.0),
      make_paired_tlb_record(TlbMeasurementPass::Base, 0, 16 * Constants::BYTES_PER_KB, 1, 0, 101, 15.1),
      make_paired_tlb_record(TlbMeasurementPass::Validation, 2, 16 * Constants::BYTES_PER_KB, 0, 0, 300, 14.9),
      make_paired_tlb_record(TlbMeasurementPass::Validation, 2, 16 * Constants::BYTES_PER_KB, 1, 0, 301, 15.0),
      make_paired_tlb_record(TlbMeasurementPass::LargeLocality, 1, 512 * Constants::BYTES_PER_MB, 0, 0, 200, 95.0),
      make_paired_tlb_record(TlbMeasurementPass::LargeLocality, 1, 512 * Constants::BYTES_PER_MB, 1, 0, 201, 100.0),
      make_paired_tlb_record(TlbMeasurementPass::LargeLocality, 1, 512 * Constants::BYTES_PER_MB, 2, 0, 202, 101.0),
  };
  fixture.measurement_records[4].paired.packed.latency_ns = 94.0;
  fixture.measurement_records[4].paired.translation_delta_ns = 1.0;
  fixture.measurement_records[5].paired.packed.latency_ns = 90.0;
  fixture.measurement_records[5].paired.translation_delta_ns = 10.0;
  fixture.measurement_records[6].paired.packed.latency_ns = 100.0;
  fixture.measurement_records[6].paired.translation_delta_ns = 1.0;

  fixture.l1_boundary.detected = true;
  fixture.l1_boundary.boundary_index = 0;
  fixture.l1_boundary.boundary_locality_bytes = 16 * Constants::BYTES_PER_KB;
  fixture.l1_boundary.bracket_lower_bytes = 8 * Constants::BYTES_PER_KB;
  fixture.l1_boundary.bracket_upper_bytes = 16 * Constants::BYTES_PER_KB;
  fixture.l1_boundary.overlaps_private_cache_knee = true;
  fixture.l1_boundary.confidence = "Medium";
  fixture.l1_boundary.discovery.available = true;
  fixture.l1_boundary.discovery.passed = true;
  fixture.l1_boundary.discovery.effect_ns = 2.0;
  fixture.l1_boundary.discovery.minimum_effect_ns = 0.5;
  fixture.l1_boundary.discovery.noise_floor_ns = 0.1;
  fixture.l1_boundary.discovery.effect_ci = {1.5, 2.5, 30, 2000};
  fixture.l1_boundary.discovery.persistence_points_passed = 2;
  fixture.l1_boundary.validation = fixture.l1_boundary.discovery;

  TlbBoundaryCandidate accepted_candidate;
  accepted_candidate.accepted = true;
  accepted_candidate.boundary_index = 0;
  accepted_candidate.boundary_locality_bytes = 16 * Constants::BYTES_PER_KB;
  accepted_candidate.bracket_lower_bytes = 8 * Constants::BYTES_PER_KB;
  accepted_candidate.bracket_upper_bytes = 16 * Constants::BYTES_PER_KB;
  accepted_candidate.discovery = fixture.l1_boundary.discovery;
  accepted_candidate.validation = fixture.l1_boundary.validation;
  fixture.l1_boundary.candidates.push_back(accepted_candidate);

  TlbBoundaryCandidate rejected_candidate;
  rejected_candidate.boundary_index = 1;
  rejected_candidate.boundary_locality_bytes = 32 * Constants::BYTES_PER_KB;
  rejected_candidate.bracket_lower_bytes = 16 * Constants::BYTES_PER_KB;
  rejected_candidate.bracket_upper_bytes = 32 * Constants::BYTES_PER_KB;
  rejected_candidate.discovery.available = true;
  rejected_candidate.discovery.effect_ns = 1.0;
  rejected_candidate.discovery.minimum_effect_ns = 0.5;
  rejected_candidate.discovery.rejection_reason = "persistence-not-confirmed";
  rejected_candidate.validation.rejection_reason = "discovery-not-accepted";
  fixture.l2_boundary.candidates.push_back(rejected_candidate);

  TlbAnalysisJsonContext context = fixture.make_context("complete", true);
  context.l1_entries = 248;
  context.l2_entries = 2048;
  context.l1_entries_min = 240;
  context.l1_entries_max = 256;
  context.l2_entries_min = 2000;
  context.l2_entries_max = 2048;
  context.fine_sweep_added_points = 6;
  context.private_cache_interference_elevated = true;
  context.private_cache_to_l1_distance_bytes = 4 * Constants::BYTES_PER_MB;
  context.private_cache_to_l1_distance_pages = 256;
  context.page_walk_comparison_completed = true;
  context.runtime_profile = {"exhaustive", 2, 4, 20 * 1000 * 1000ULL, 32, 5 * 1000 * 1000, 0.15, 1000};
  context.available_memory_mb = 4096;
  context.memory_budget_mb = 1228;
  context.estimated_peak_memory_bytes = 1050 * Constants::BYTES_PER_MB;
  context.base_work_estimate = estimate_tlb_work(1, 1050 * Constants::BYTES_PER_MB, 1, context.runtime_profile);
  context.pass_summaries = {
      {TlbMeasurementPass::Base, 1, 2, true, true, TlbScheduleExecutionStatus::Complete},
      {TlbMeasurementPass::Validation, 1, 2, true, true, TlbScheduleExecutionStatus::Complete},
      {TlbMeasurementPass::LargeLocality, 1, 2, true, true, TlbScheduleExecutionStatus::Complete},
  };

  ASSERT_EQ(save_tlb_analysis_to_json(context), EXIT_SUCCESS);
  const nlohmann::json output_json = read_json_file(fixture.config.output_file);

  EXPECT_EQ(output_json["schema_version"], 5);
  EXPECT_EQ(output_json["mode"], Constants::TLB_ANALYSIS_JSON_MODE_NAME);
  EXPECT_EQ(output_json["methodology_version"], "tlb-analysis-v5-arm64-paired-seeded-audited");
  EXPECT_TRUE(output_json.contains("component_identities"));
  EXPECT_TRUE(output_json.contains("software"));
  EXPECT_TRUE(output_json.contains("build_manifest"));
  EXPECT_TRUE(output_json.contains("environment"));
  EXPECT_EQ(output_json["environment"]["processor_name"], "test-cpu");
  EXPECT_EQ(output_json["environment"]["performance_core_count"], 4);
  EXPECT_EQ(output_json["environment"]["efficiency_core_count"], 6);
  EXPECT_EQ(output_json["environment"]["main_thread_qos"]["requested"], true);
  EXPECT_EQ(output_json["environment"]["main_thread_qos"]["applied"], true);

  const nlohmann::json& cfg = output_json[JsonKeys::CONFIGURATION];
  EXPECT_EQ(cfg["boundary_signal"], "translation_delta_ns");
  EXPECT_EQ(cfg["base_seed_uint64_decimal"], "18446744073709551615");
  EXPECT_EQ(cfg["seed_encoding"], "uint64-decimal-string");
  EXPECT_EQ(cfg["seed_source"], "user");
  EXPECT_TRUE(cfg["seed_derivation"].contains("measurement_task"));
  EXPECT_TRUE(cfg["seed_derivation"].contains("chain_layout"));
  EXPECT_FALSE(cfg["non_cacheable"]);
  EXPECT_EQ(cfg["resolved_sources"]["tlb_density"], "explicit");
  EXPECT_EQ(cfg["schedule_policy"], "seeded-cyclic-latin");
  EXPECT_EQ(cfg["latency_chain_mode_requested"], "auto");
  EXPECT_EQ(cfg[JsonKeys::LATENCY_CHAIN_MODE], "random-box");
  EXPECT_EQ(cfg[JsonKeys::TLB_DENSITY], "high");
  EXPECT_TRUE(cfg.contains("fine_sweep_added_points"));
  EXPECT_EQ(cfg["runtime_profile"], "exhaustive");
  EXPECT_EQ(cfg["adaptive_rounds"]["minimum"], 2);
  EXPECT_EQ(cfg["adaptive_rounds"]["maximum"], 4);
  EXPECT_EQ(cfg["base_work_estimate"]["point_count"], 1);
  EXPECT_TRUE(cfg["base_work_estimate"].contains("maximum_pilot_accesses_per_measurement"));

  EXPECT_EQ(output_json["memory_budget"]["admitted_budget_bytes"],
            std::to_string(1228ULL * Constants::BYTES_PER_MB));
  EXPECT_EQ(output_json["memory_budget"]["allowed_memory_bytes"], "3435973836");
  EXPECT_EQ(output_json["buffer_lock"]["errno"], 0);
  EXPECT_TRUE(output_json["resolved_plan"]["valid"]);
  EXPECT_EQ(output_json["resolved_plan"]["selected_buffer_mb"], 1024);

  EXPECT_EQ(output_json["status"], "complete");
  EXPECT_EQ(output_json["reason_code"], "complete");
  EXPECT_TRUE(output_json["results_complete"]);
  EXPECT_TRUE(output_json["run_accepted"]);
  EXPECT_TRUE(output_json["conclusions_valid"]);
  EXPECT_FALSE(output_json["interruption_requested"]);
  EXPECT_TRUE(output_json["diagnostic"].is_null());

  EXPECT_TRUE(output_json.contains("private_cache_knee"));
  EXPECT_EQ(output_json["l1_tlb_detection"]["inferred_entries"], 248);
  EXPECT_EQ(output_json["l1_tlb_detection"]["inferred_entries_method"],
            "validated-bracket-range-midpoint-estimate");
  EXPECT_TRUE(output_json["l1_tlb_detection"]["discovery"]["passed"]);
  EXPECT_TRUE(output_json["l1_tlb_detection"]["validation"]["passed"]);
  EXPECT_TRUE(output_json["l1_tlb_detection"]["candidates"][0]["accepted"]);
  EXPECT_FALSE(output_json["l2_tlb_detection"]["detected"]);
  EXPECT_EQ(output_json["l2_tlb_detection"]["candidates"].size(), 1u);
  EXPECT_EQ(output_json["l2_tlb_detection"]["candidates"][0]["discovery"]["rejection_reason"],
            "persistence-not-confirmed");
  EXPECT_TRUE(output_json["l1_tlb_detection"]["overlaps_private_cache_knee"]);

  const nlohmann::json& counters = output_json["counters"];
  EXPECT_EQ(counters["planned_points"], 1);
  EXPECT_EQ(counters["measured_points"], 1);
  EXPECT_EQ(counters["validation_planned_points"], 1);
  EXPECT_EQ(counters["validation_measured_points"], 1);
  EXPECT_TRUE(counters["validation_required"]);
  EXPECT_EQ(counters["validation_status"], "complete");
  EXPECT_TRUE(counters["validation_complete"]);
  EXPECT_EQ(counters["minimum_planned_base_validation_pairs"], 4);
  EXPECT_EQ(counters["maximum_planned_base_validation_pairs"], 8);
  EXPECT_EQ(counters["planned_base_validation_pairs"], 8);
  EXPECT_EQ(counters["planned_base_validation_raw_measurements"], 16);
  EXPECT_EQ(counters["completed_base_validation_measurement_records"], 4);
  EXPECT_EQ(counters["completed_base_validation_pairs"], 4);
  EXPECT_EQ(counters["completed_base_validation_raw_measurements"], 8);
  EXPECT_EQ(counters["completed_large_locality_measurement_records"], 3);
  EXPECT_EQ(counters["completed_large_locality_pairs"], 3);
  EXPECT_EQ(counters["completed_large_locality_raw_measurements"], 6);
  EXPECT_EQ(counters["total_completed_measurement_records"], 7);
  EXPECT_EQ(counters["total_completed_measurement_pairs"], 7);
  EXPECT_EQ(counters["total_completed_raw_measurements"], 14);
  EXPECT_EQ(counters["measurement_counter_scope"]["total"], "all serialized measurement passes");

  EXPECT_EQ(output_json["measurement_records"].size(), 7u);
  EXPECT_EQ(output_json["measurement_records"][0]["pass"], "base");
  EXPECT_EQ(output_json["measurement_records"][0]["status"], "measured");
  EXPECT_EQ(output_json["measurement_records"][0]["seed"], "18446744073709551613");
  EXPECT_EQ(output_json["measurement_records"][0]["paired_control"]["spread"]["seed"], "18446744073709551614");
  EXPECT_EQ(output_json["measurement_records"][0]["paired_control"]["packed"]["seed"], "18446744073709551615");
  EXPECT_TRUE(output_json["measurement_records"][0]["paired_control"]["spread"]["pilot_end_pointer_verified"]);
  EXPECT_TRUE(output_json["measurement_records"][0]["paired_control"]["spread"]["end_pointer_verified"]);
  EXPECT_TRUE(output_json["measurement_records"][0]["paired_control"]["spread"]["chain_protected_read_only"]);
  EXPECT_EQ(output_json["measurement_records"][0]["paired_control"]["spread"]["chain_permutation_sha256"],
            std::string(64, 'a'));
  EXPECT_EQ(output_json["measurement_records"][2]["pass"], "validation");
  EXPECT_TRUE(output_json["measurement_records"][0]["paired_control"]["available"]);
  EXPECT_DOUBLE_EQ(output_json["measurement_records"][0]["paired_control"]["translation_delta_ns"], 5.0);
  EXPECT_EQ(output_json["measurement_records"][0]["paired_control"]["spread"]["access_count"], 1000000);
  ASSERT_EQ(output_json["pass_summaries"].size(), 3u);
  EXPECT_TRUE(output_json["pass_summaries"][0]["converged"]);

  const nlohmann::json& sweep0 = output_json["sweep"][0];
  EXPECT_EQ(sweep0["requested_pages"], 1);
  EXPECT_EQ(sweep0["actual_pages"], 1);
  EXPECT_EQ(sweep0["pointer_nodes"], 1);
  EXPECT_EQ(sweep0["spread_pointers_per_page_max"], 1);
  EXPECT_EQ(sweep0["packed_pointers_per_page_max"], 1);
  EXPECT_EQ(sweep0["actual_unique_cache_lines"], 1);
  EXPECT_EQ(sweep0["active_cache_line_footprint_bytes"], Constants::CACHE_LINE_SIZE_BYTES);
  EXPECT_TRUE(sweep0["short_cycle_diagnostic"]);
  EXPECT_DOUBLE_EQ(sweep0["translation_delta_p50_ns"], 5.0);
  EXPECT_EQ(sweep0["measurements"].size(), 4u);
  EXPECT_EQ(sweep0["measurements"][1]["round_index"], 1);
  EXPECT_TRUE(sweep0.contains("validation_translation_deltas_ns"));
  EXPECT_EQ(sweep0["spread_chain"]["pointer_nodes"], 1);
  EXPECT_EQ(sweep0["spread_chain"]["pointers_per_page_max"], 1);

  ASSERT_TRUE(output_json.contains("large_locality_paired_comparison"));
  const nlohmann::json& paired_large = output_json["large_locality_paired_comparison"];
  EXPECT_TRUE(paired_large["available"]);
  EXPECT_DOUBLE_EQ(paired_large["spread_p50_ns"], 100.0);
  EXPECT_DOUBLE_EQ(paired_large["packed_p50_ns"], 94.0);
  EXPECT_DOUBLE_EQ(paired_large["translation_delta_p50_ns"], 1.0);
  EXPECT_NE(paired_large["translation_delta_p50_ns"].get<double>(),
            paired_large["spread_p50_ns"].get<double>() - paired_large["packed_p50_ns"].get<double>());
  EXPECT_EQ(paired_large["spread_actual_pages"], 32768);
  EXPECT_EQ(paired_large["packed_actual_pages"], 128);
  EXPECT_EQ(paired_large["unique_cache_lines"], 32768);
  EXPECT_EQ(paired_large["active_cache_line_footprint_bytes"], 2 * Constants::BYTES_PER_MB);
  EXPECT_EQ(paired_large["pointer_nodes"], 32768);
  EXPECT_EQ(paired_large["measurements"].size(), 3u);
  EXPECT_NE(paired_large["interpretation"].get<std::string>().find("not DRAM latency"), std::string::npos);
  EXPECT_NE(output_json["interpretation"]["latency_interpretation"].get<std::string>().find("not direct DRAM latency"),
            std::string::npos);
  EXPECT_EQ(output_json["checkpoint_lifecycle"]["current_request"], "terminal");
  EXPECT_TRUE(output_json["quality_warnings"].is_array());
}

TEST(JsonSchemaTest, TlbAnalysisBuilderCoversStatusesAndExporterHandlesUnavailableComparison) {
  const TemporaryJsonFile incomplete_output("tlb_page_walk_incomplete");
  const TemporaryJsonFile fallback_output("tlb_256mb_fallback");
  TlbSchemaFixture fixture;
  fixture.config.output_file = incomplete_output.path().string();
  fixture.measurement_records = {
      make_paired_tlb_record(TlbMeasurementPass::Base, 0, 16 * Constants::BYTES_PER_KB, 0, 0, 100, 15.0),
  };

  TlbAnalysisJsonContext context = fixture.make_context("interrupted", false);
  context.planned_points = 2;
  context.measured_points = 1;
  context.validation_planned_points = 1;
  context.validation_measured_points = 0;

  struct StatusCase {
    const char* input_status;
    const char* expected_status;
    bool run_accepted;
  };
  for (const StatusCase& status_case :
       {StatusCase{"complete", "complete", true}, StatusCase{"partial", "partial", false},
        StatusCase{"interrupted", "interrupted", false}, StatusCase{"error", "failed", false},
        StatusCase{"failed", "failed", false}}) {
    SCOPED_TRACE(status_case.input_status);
    context.analysis_status = status_case.input_status;
    context.reason_code = status_case.expected_status;
    context.results_complete = status_case.run_accepted;
    context.run_accepted = status_case.run_accepted;
    context.conclusions_valid = status_case.run_accepted;
    const nlohmann::ordered_json payload = build_tlb_analysis_json(context);

    EXPECT_EQ(payload["status"], status_case.expected_status);
    EXPECT_EQ(payload["run_accepted"], status_case.run_accepted);
    EXPECT_EQ(payload["conclusions_valid"], status_case.run_accepted);
    if (!status_case.run_accepted) {
      EXPECT_FALSE(payload["l1_tlb_detection"]["detected"]);
      EXPECT_FALSE(payload["l2_tlb_detection"]["detected"]);
      EXPECT_FALSE(payload["private_cache_knee"]["detected"]);
    }
  }

  context.analysis_status = "interrupted";
  context.reason_code = "interrupted";
  context.results_complete = false;
  context.run_accepted = false;
  context.conclusions_valid = false;
  ASSERT_EQ(save_tlb_analysis_to_json(context), EXIT_SUCCESS);
  const nlohmann::json output_json = read_json_file(fixture.config.output_file);
  const nlohmann::json paired_large = output_json["large_locality_paired_comparison"];

  EXPECT_EQ(output_json["status"], "interrupted");
  EXPECT_FALSE(output_json["run_accepted"]);
  EXPECT_FALSE(output_json["conclusions_valid"]);
  EXPECT_TRUE(output_json["counters"]["validation_required"]);
  EXPECT_EQ(output_json["counters"]["validation_status"], "not-run");
  EXPECT_FALSE(output_json["counters"]["validation_complete"]);
  EXPECT_FALSE(output_json["l1_tlb_detection"]["detected"]);
  EXPECT_NE(output_json["l1_tlb_detection"]["reason"].get<std::string>().find("suppressed"),
            std::string::npos);
  EXPECT_FALSE(paired_large["available"]);
  EXPECT_FALSE(paired_large.contains("translation_delta_p50_ns"));
  EXPECT_NE(paired_large["reason"].get<std::string>().find("incomplete"), std::string::npos);

  fixture.config.output_file = fallback_output.path().string();
  context.analysis_status = "complete";
  context.reason_code = "complete";
  context.results_complete = true;
  context.run_accepted = true;
  context.conclusions_valid = true;
  context.validation_planned_points = 0;
  context.validation_measured_points = 0;
  context.validation_complete = true;
  context.selected_buffer_mb = 256;
  context.can_measure_page_walk_penalty = false;
  ASSERT_EQ(save_tlb_analysis_to_json(context), EXIT_SUCCESS);
  const nlohmann::json fallback_json = read_json_file(fixture.config.output_file);
  const nlohmann::json fallback_large = fallback_json["large_locality_paired_comparison"];
  EXPECT_FALSE(fallback_json["counters"]["validation_required"]);
  EXPECT_EQ(fallback_json["counters"]["validation_status"], "not-required");
  EXPECT_TRUE(fallback_json["counters"]["validation_complete"]);
  EXPECT_FALSE(fallback_large["available"]);
  EXPECT_NE(fallback_large["reason"].get<std::string>().find("512 MiB"), std::string::npos);
}

TEST(JsonSchemaTest, CoreToCoreSchemaV3AuditTrailAndIncompleteStates) {
  struct StatusCase {
    const char* name;
    const char* command_status;
    const char* reason_code;
    CoreToCoreMeasurementStatus scenario_status;
    bool results_complete;
    bool context_run_accepted;
    bool checkpoint_failed;
    bool interruption_requested;
  };
  const CoreToCoreLatencyMetadata metadata = make_core_to_core_metadata();

  for (const StatusCase& status_case : {
           StatusCase{"failed", "failed", "measurement-failed", CoreToCoreMeasurementStatus::Failed, false, false, false,
                      false},
           StatusCase{"interrupted", "interrupted", "interruption-requested", CoreToCoreMeasurementStatus::Interrupted,
                      false, false, false, true},
           StatusCase{"checkpoint-failed-overrides-complete", "complete", "checkpoint-write-failed",
                      CoreToCoreMeasurementStatus::Measured, true, true, true, false},
       }) {
    SCOPED_TRACE(status_case.name);
    CoreToCoreLatencyConfig config;
    config.loop_count = 2;
    config.latency_sample_count = 1;
    CoreToCoreLatencyScenarioResult scenario;
    scenario.scenario_name = Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY;
    scenario.status = status_case.scenario_status;
    scenario.status_reason = status_case.reason_code;
    scenario.planned_loops = 2;
    scenario.completed_loops = status_case.results_complete ? 2 : 1;
    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {scenario};
    const CoreToCoreLatencyJsonContext context = {
        config,
        metadata,
        mach_timebase_info_data_t{125, 3},
        20000,
        1000000,
        2000,
        scenarios,
        1.5,
        status_case.command_status,
        status_case.reason_code,
        status_case.results_complete,
        status_case.context_run_accepted,
        status_case.interruption_requested,
        false,
        status_case.checkpoint_failed ? "checkpoint write failed" : "",
        1,
        status_case.results_complete ? 1u : 0u,
        2,
        2,
        scenario.completed_loops,
        2,
        2,
        2,
        status_case.results_complete ? 2u : 1u,
        2000000,
        1000000,
        status_case.checkpoint_failed,
        1,
        status_case.checkpoint_failed ? 0u : 1u,
        "terminal",
        1,
    };

    const nlohmann::ordered_json payload = build_core_to_core_latency_json(context);
    EXPECT_EQ(payload["schema_version"], Constants::CORE_TO_CORE_JSON_SCHEMA_VERSION);
    EXPECT_EQ(payload["mode"], Constants::CORE_TO_CORE_JSON_MODE_NAME);
    EXPECT_EQ(payload["methodology_version"], Constants::CORE_TO_CORE_METHODOLOGY_VERSION);
    EXPECT_EQ(payload["status"], status_case.command_status);
    EXPECT_EQ(payload["reason_code"], status_case.reason_code);
    EXPECT_EQ(payload["results_complete"], status_case.results_complete);
    EXPECT_FALSE(payload["run_accepted"].get<bool>());
    EXPECT_EQ(payload["interruption_requested"], status_case.interruption_requested);
    EXPECT_EQ(payload["counters"]["planned_measurements"], 2u);
    EXPECT_EQ(payload["counters"]["measured_measurements"], status_case.results_complete ? 2u : 1u);
    EXPECT_EQ(payload["checkpoint_lifecycle"]["checkpoint_failed"], status_case.checkpoint_failed);
    EXPECT_FALSE(payload["interpretation"]["affinity_hint_comparison_interpretable"].get<bool>());
    ASSERT_EQ(payload["scenarios"].size(), 1u);
    EXPECT_EQ(payload["scenarios"][0]["status"], core_to_core_measurement_status_to_string(status_case.scenario_status));
    EXPECT_EQ(payload["scenarios"][0]["planned_loops"], 2u);
    EXPECT_EQ(payload["scenarios"][0]["completed_loops"], scenario.completed_loops);
  }

  {
    SCOPED_TRACE("complete-audit-trail");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 2;
    config.output_file = "core2core.json";
    config.user_specified_loop_count = true;
    config.user_specified_latency_samples = true;
    config.argv = {"./memory_benchmark", "-C", "-r", "1", "-n", "2", "-o", "core2core.json"};

    ThreadHintStatus initiator_hint;
    initiator_hint.qos_applied = true;
    initiator_hint.affinity_requested = true;
    initiator_hint.affinity_applied = true;
    initiator_hint.affinity_tag = 1;
    ThreadHintStatus responder_hint = initiator_hint;

    CoreToCoreLoopRecord loop_record;
    loop_record.loop_index = 0;
    loop_record.order_position = 1;
    loop_record.status = CoreToCoreMeasurementStatus::Measured;
    loop_record.attempted = true;
    loop_record.round_trip_ns = 70.0;
    loop_record.headline_elapsed_seconds = 0.250;
    loop_record.headline_cpu_raw = MachTimingSnapshot{1000, 7000, 6000, 125, 3};
    loop_record.duration_quality = "within-target-window";
    loop_record.sample_start_index = 0;
    loop_record.completed_sample_windows = 2;
    loop_record.sample_window_delta_ticks = {150, 160};
    loop_record.initiator_hint = initiator_hint;
    loop_record.responder_hint = responder_hint;

    CoreToCoreLatencyScenarioResult scenario;
    scenario.scenario_name = Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY;
    scenario.loop_round_trip_ns = {70.0};
    scenario.sample_round_trip_ns = {69.0, 71.0};
    scenario.affinity_requested = true;
    scenario.initiator_affinity_tag = 1;
    scenario.responder_affinity_tag = 1;
    scenario.initiator_hint = initiator_hint;
    scenario.responder_hint = responder_hint;
    scenario.work_plan = {
        true,
        Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS,
        100000,
        0.007,
        70.0,
        350000,
        3500000,
        14000,
    };
    scenario.calibration_cpu_raw = MachTimingSnapshot{100, 268, 168, 125, 3};
    scenario.loop_records = {loop_record};
    scenario.status = CoreToCoreMeasurementStatus::Measured;
    scenario.planned_loops = 1;
    scenario.completed_loops = 1;

    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {scenario};
    const CoreToCoreLatencyJsonContext context = {
        config,
        metadata,
        mach_timebase_info_data_t{125, 3},
        20000,
        1000000,
        2000,
        scenarios,
        1.5,
        "complete",
        "complete",
        true,
        true,
        false,
        true,
        "",
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        3864000,
        3864000,
        false,
        0,
        0,
        "terminal",
        1,
    };

    const nlohmann::ordered_json output = build_core_to_core_latency_json(context);
    EXPECT_EQ(output["schema_version"], 3);
    EXPECT_EQ(output["mode"], Constants::CORE_TO_CORE_JSON_MODE_NAME);
    EXPECT_EQ(output["methodology_version"], Constants::CORE_TO_CORE_METHODOLOGY_VERSION);
    EXPECT_EQ(output["component_identities"]["version"], Constants::CORE_TO_CORE_COMPONENT_IDENTITY_VERSION);
    EXPECT_EQ(output["component_identities"]["asm_protocol_version"], Constants::CORE_TO_CORE_ASM_PROTOCOL_VERSION);
    EXPECT_EQ(output["component_identities"]["schedule_policy"], Constants::CORE_TO_CORE_SCHEDULE_POLICY);
    EXPECT_EQ(output["component_identities"]["run_policy_version"], Constants::CORE_TO_CORE_RUN_POLICY_VERSION);
    EXPECT_EQ(output["software"]["version"], SOFTVERSION);
    EXPECT_EQ(output["software"]["timestamp"], "2026-01-01T00:00:00Z");
    EXPECT_EQ(output["build_manifest"]["binary_sha256"], std::string(64, 'a'));

    const nlohmann::ordered_json& cfg = output[JsonKeys::CONFIGURATION];
    EXPECT_EQ(cfg["loop_count"], 1);
    EXPECT_EQ(cfg["latency_samples"], 2);
    EXPECT_EQ(cfg["scenario_schedule"], Constants::CORE_TO_CORE_SCHEDULE_POLICY);
    EXPECT_EQ(cfg["calibration_warmup_round_trips"], Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS);
    EXPECT_EQ(cfg["maximum_round_trips_per_phase"], Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);
    EXPECT_EQ(cfg["output_file"], "core2core.json");
    EXPECT_EQ(cfg["argv"], config.argv);
    EXPECT_EQ(cfg["resolved_sources"]["count"], "explicit");
    EXPECT_EQ(cfg["resolved_sources"]["latency_samples"], "explicit");

    EXPECT_EQ(output["timing"]["mach_timebase"]["numer"], 125u);
    EXPECT_EQ(output["timing"]["mach_timebase"]["denom"], 3u);
    EXPECT_EQ(output["status"], "complete");
    EXPECT_EQ(output["reason_code"], "complete");
    EXPECT_TRUE(output["results_complete"].get<bool>());
    EXPECT_TRUE(output["run_accepted"].get<bool>());
    EXPECT_TRUE(output["scenario_order_balance_complete"].get<bool>());
    EXPECT_TRUE(output["diagnostic"].is_null());

    EXPECT_EQ(output["counters"]["planned_scenarios"], 1u);
    EXPECT_EQ(output["counters"]["completed_scenarios"], 1u);
    EXPECT_EQ(output["counters"]["planned_round_trips"], "3864000");
    EXPECT_EQ(output["counters"]["completed_round_trips"], "3864000");

    EXPECT_TRUE(output["interpretation"]["affinity_hint_comparison_interpretable"].get<bool>());
    EXPECT_FALSE(output["interpretation"]["hard_pinning_supported"].get<bool>());
    EXPECT_TRUE(output["interpretation"]["affinity_tags_are_hints"].get<bool>());
    EXPECT_EQ(output["interpretation"]["shared_state_isolation_bytes"],
              Constants::CORE_TO_CORE_SHARED_STATE_ISOLATION_BYTES);
    EXPECT_EQ(output["checkpoint_lifecycle"]["current_request"], "terminal");
    EXPECT_EQ(output["checkpoint_lifecycle"]["checkpoint_policy"], "bounded-loop-snapshots");
    EXPECT_EQ(output["environment"]["processor_name"], "test-cpu");
    EXPECT_EQ(output["environment"]["start"]["thermal_state"], "nominal");
    EXPECT_TRUE(output["quality_warnings"].empty());

    const nlohmann::ordered_json& scenario_json = output["scenarios"][0];
    EXPECT_EQ(scenario_json["headline_round_trip_ns"], 70.0);
    EXPECT_EQ(scenario_json["headline_statistic"], "median-p50");
    EXPECT_EQ(scenario_json["work_plan"]["calibration_warmup_round_trips"],
              Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS);
    EXPECT_EQ(scenario_json["work_plan"]["headline_round_trips"], 3500000u);
    EXPECT_EQ(scenario_json["calibration_cpu_raw"]["delta_ticks"], "168");
    EXPECT_EQ(scenario_json["calibration_cpu_raw"]["timebase_numer"], 125u);
    EXPECT_EQ(scenario_json["thread_hints"]["all_measured_initiator_affinity_applied"], true);
    EXPECT_EQ(scenario_json["loop_records"][0]["order_position"], 1u);
    EXPECT_EQ(scenario_json["loop_records"][0]["headline_cpu_raw"]["delta_ticks"], "6000");
    EXPECT_EQ(scenario_json["loop_records"][0]["sample_window_range"]["count"], 2u);
    EXPECT_EQ(scenario_json["loop_records"][0]["sample_window_delta_ticks"],
              nlohmann::ordered_json::array({"150", "160"}));
  }
}

TEST(JsonSchemaTest, CoreToCoreBuilderSerializesOneWayValuesStatisticsAndQualityWarnings) {
  const CoreToCoreLatencyMetadata base_metadata = make_core_to_core_metadata();
  for (size_t population : {size_t{0}, size_t{1}, size_t{2}}) {
    SCOPED_TRACE(population);
    CoreToCoreLatencyConfig config;
    config.loop_count = static_cast<int>(std::max<size_t>(1, population));
    config.latency_sample_count = static_cast<int>(population);

    ThreadHintStatus initiator_hint;
    initiator_hint.qos_applied = true;
    initiator_hint.qos_code = 0;
    initiator_hint.affinity_requested = true;
    initiator_hint.affinity_applied = false;
    initiator_hint.affinity_code = 5;
    initiator_hint.affinity_tag = 1;

    ThreadHintStatus responder_hint;
    responder_hint.qos_applied = false;
    responder_hint.qos_code = 6;
    responder_hint.affinity_requested = true;
    responder_hint.affinity_applied = true;
    responder_hint.affinity_code = 0;
    responder_hint.affinity_tag = 2;

    CoreToCoreLatencyScenarioResult scenario;
    scenario.scenario_name = Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY;
    scenario.affinity_requested = true;
    scenario.initiator_affinity_tag = 1;
    scenario.responder_affinity_tag = 2;
    scenario.initiator_hint = initiator_hint;
    scenario.responder_hint = responder_hint;
    scenario.status = CoreToCoreMeasurementStatus::Measured;
    scenario.planned_loops = static_cast<size_t>(config.loop_count);
    scenario.completed_loops = static_cast<size_t>(config.loop_count);
    if (population == 0) {
      scenario.loop_round_trip_ns = {10.0};
      scenario.sample_round_trip_ns = {};
    } else if (population == 1) {
      scenario.loop_round_trip_ns = {10.0};
      scenario.sample_round_trip_ns = {10.5};
    } else {
      scenario.loop_round_trip_ns = {12.0, 18.0};
      scenario.sample_round_trip_ns = {15.0, 17.0};
    }
    for (size_t loop = 0; loop < scenario.loop_round_trip_ns.size(); ++loop) {
      CoreToCoreLoopRecord rec;
      rec.loop_index = loop;
      rec.order_position = 0;
      rec.status = CoreToCoreMeasurementStatus::Measured;
      rec.attempted = true;
      rec.round_trip_ns = scenario.loop_round_trip_ns[loop];
      rec.headline_elapsed_seconds = 0.2;
      rec.duration_quality = "within-target-window";
      rec.initiator_hint = initiator_hint;
      rec.responder_hint = responder_hint;
      scenario.loop_records.push_back(rec);
    }

    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {scenario};
    const CoreToCoreLatencyJsonContext context = {
        config,
        base_metadata,
        mach_timebase_info_data_t{1, 1},
        100,
        200,
        20,
        scenarios,
        4.5,
        "complete",
        "complete",
        true,
        true,
        false,
        true,
        "",
        1,
        1,
        scenario.planned_loops,
        scenario.planned_loops,
        scenario.completed_loops,
        scenario.planned_loops,
        scenario.planned_loops,
        scenario.planned_loops,
        scenario.completed_loops,
        200,
        200,
        false,
        0,
        0,
        "terminal",
        1,
    };

    const nlohmann::ordered_json output_json = build_core_to_core_latency_json(context);
    EXPECT_EQ(output_json["schema_version"], Constants::CORE_TO_CORE_JSON_SCHEMA_VERSION);
    EXPECT_EQ(output_json["mode"], Constants::CORE_TO_CORE_JSON_MODE_NAME);
    ASSERT_EQ(output_json["scenarios"].size(), 1u);
    const nlohmann::ordered_json& scenario_json = output_json["scenarios"][0];
    EXPECT_EQ(scenario_json["name"], Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY);

    const nlohmann::ordered_json& samples_json = scenario_json[JsonKeys::SAMPLES_NS];
    if (population == 0) {
      EXPECT_TRUE(samples_json[JsonKeys::VALUES].empty());
      EXPECT_TRUE(samples_json[JsonKeys::STATISTICS].is_null());
      ASSERT_TRUE(scenario_json["round_trip_ns"][JsonKeys::STATISTICS].is_object());
      EXPECT_EQ(scenario_json["round_trip_ns"][JsonKeys::STATISTICS]["sample_count"], 1u);
    } else if (population == 1) {
      ASSERT_TRUE(samples_json[JsonKeys::STATISTICS].is_object());
      EXPECT_EQ(samples_json[JsonKeys::STATISTICS]["sample_count"], 1u);
      EXPECT_DOUBLE_EQ(samples_json[JsonKeys::STATISTICS]["stddev"].get<double>(), 0.0);
    } else {
      EXPECT_EQ(samples_json[JsonKeys::VALUES], nlohmann::ordered_json::array({15.0, 17.0}));
      ASSERT_TRUE(samples_json[JsonKeys::STATISTICS].is_object());
      EXPECT_EQ(samples_json[JsonKeys::STATISTICS]["sample_count"], 2u);
      EXPECT_DOUBLE_EQ(samples_json[JsonKeys::STATISTICS]["average"].get<double>(), 16.0);
      EXPECT_DOUBLE_EQ(samples_json[JsonKeys::STATISTICS]["median"].get<double>(), 16.0);
      ASSERT_EQ(scenario_json["one_way_estimate_ns"][JsonKeys::VALUES].size(), 2u);
      EXPECT_DOUBLE_EQ(scenario_json["one_way_estimate_ns"][JsonKeys::VALUES][0].get<double>(), 6.0);
      EXPECT_DOUBLE_EQ(scenario_json["one_way_estimate_ns"][JsonKeys::VALUES][1].get<double>(), 9.0);
    }

    EXPECT_TRUE(scenario_json["thread_hints"]["qos_requested"].get<bool>());
    EXPECT_TRUE(scenario_json["thread_hints"]["affinity_requested"].get<bool>());
    EXPECT_EQ(scenario_json["thread_hints"]["initiator_affinity_tag"], 1);
    EXPECT_EQ(scenario_json["thread_hints"]["responder_affinity_tag"], 2);
    EXPECT_FALSE(scenario_json["thread_hints"]["all_measured_initiator_affinity_applied"].get<bool>());
    EXPECT_FALSE(scenario_json["thread_hints"]["all_measured_responder_qos_applied"].get<bool>());
    ASSERT_FALSE(scenario_json["loop_records"].empty());
    const nlohmann::ordered_json& loop_hints = scenario_json["loop_records"][0]["thread_hints"];
    EXPECT_EQ(loop_hints["initiator"]["affinity_tag"], 1);
    EXPECT_EQ(loop_hints["responder"]["qos_code"], 6);
    EXPECT_TRUE(loop_hints["initiator"].contains("qos_applied"));
    EXPECT_TRUE(loop_hints["initiator"].contains("affinity_requested"));
    EXPECT_TRUE(loop_hints["initiator"].contains("affinity_applied"));
    EXPECT_TRUE(loop_hints["initiator"].contains("affinity_code"));
  }

  {
    SCOPED_TRACE("quality-warning-tokens");
    CoreToCoreLatencyConfig config;
    config.loop_count = 3;
    config.latency_sample_count = 0;

    CoreToCoreLatencyMetadata warn_meta = base_metadata;
    warn_meta.environment_end.thermal_state = "serious";
    warn_meta.main_thread_qos = {true, false, 1};

    CoreToCoreLoopRecord bad_loop;
    bad_loop.status = CoreToCoreMeasurementStatus::Measured;
    bad_loop.duration_quality = "below-target-window";
    bad_loop.initiator_hint = {false, 1, true, false, 5, 1};
    bad_loop.responder_hint = {false, 1, true, false, 5, 1};

    CoreToCoreLatencyScenarioResult warn_scenario;
    warn_scenario.scenario_name = Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY;
    warn_scenario.completed_loops = 3;
    warn_scenario.loop_round_trip_ns = {10.0, 20.0, 30.0};
    warn_scenario.loop_records = {bad_loop, bad_loop, bad_loop};
    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {warn_scenario};

    CoreToCoreLatencyJsonContext warn_ctx = {
        config,   warn_meta, std::nullopt, 20000, 1000000, 2000, scenarios, 1.0,
        "complete", "complete", true, true, false, false, "", 1, 1, 3, 3, 3, 3, 3, 3, 3, 1, 1, false, 0, 0, "terminal", 1};
    const std::vector<std::string> warnings = collect_core_to_core_quality_warning_tokens(warn_ctx);
    EXPECT_EQ(warnings, (std::vector<std::string>{
                            "environment-not-nominal",
                            "main-thread-qos-not-applied",
                            "scenario-order-not-balanced",
                            "worker-qos-not-applied",
                            "affinity-hints-not-applied",
                            "no_affinity_hint-duration-below-target-window",
                            "no_affinity_hint-high-cv",
                        }));
  }
}

TEST(JsonSchemaTest, GpuBandwidthSchemaV2AuditTrailAndIncompleteStates) {
  struct StatusCase {
    const char* name;
    GpuRunStatus status;
    const char* reason_code;
    bool results_complete;
    bool result_run_accepted;
    bool checkpoint_failed;
    bool interruption_requested;
    bool expected_json_run_accepted;
  };

  GpuBandwidthConfig config;
  config.buffer_size_mb = 64;
  config.buffer_size_bytes = 64ULL * Constants::BYTES_PER_MB;
  config.iterations = 1;
  config.loop_count = 1;
  config.seed = 42;
  config.user_specified_iterations = true;
  config.user_specified_seed = true;
  config.output_file = "gpu.json";

  for (const StatusCase& status_case : {
           StatusCase{"complete", GpuRunStatus::Complete, "complete", true, true, false, false, true},
           StatusCase{"interrupted", GpuRunStatus::Interrupted, "interruption-requested", false, false, false, true,
                      false},
           StatusCase{"failed", GpuRunStatus::Failed, "validation-command-failed", false, false, false, false, false},
           StatusCase{"checkpoint-failed-overrides-complete", GpuRunStatus::Complete, "checkpoint-write-failed", true,
                      true, true, false, false},
       }) {
    SCOPED_TRACE(status_case.name);
    GpuRunResult result;
    result.timestamp = "2026-01-01T00:00:00Z";
    result.status = status_case.status;
    result.reason_code = status_case.reason_code;
    result.results_complete = status_case.results_complete;
    result.run_accepted = status_case.result_run_accepted;
    result.checkpoint_failed = status_case.checkpoint_failed;
    result.interruption_requested = status_case.interruption_requested;
    result.snapshot_request = "terminal";
    result.snapshot_interval_loops = 1;
    result.prior_file_writer_attempts = 1;
    result.prior_successful_file_writes = status_case.checkpoint_failed ? 0U : 1U;
    result.build_manifest = build_runtime_provenance_manifest_json(std::string(64, 'a'));

    const nlohmann::ordered_json payload = build_gpu_bandwidth_json(config, result);
    EXPECT_EQ(payload["schema_version"], Constants::GPU_JSON_SCHEMA_VERSION);
    EXPECT_EQ(payload["mode"], Constants::GPU_JSON_MODE_NAME);
    EXPECT_EQ(payload["methodology_version"], Constants::GPU_METHODOLOGY_VERSION);
    EXPECT_EQ(payload["component_identities"]["version"], Constants::GPU_COMPONENT_IDENTITY_VERSION);
    EXPECT_EQ(payload["component_identities"]["kernel_revision"], canonical_gpu_kernel_revision());
    EXPECT_EQ(payload["component_identities"]["msl_language_version"], Constants::GPU_MSL_LANGUAGE_VERSION);
    EXPECT_EQ(payload["component_identities"]["timed_accumulator_algorithm"],
              Constants::GPU_TIMED_ACCUMULATOR_ALGORITHM);
    EXPECT_EQ(payload["component_identities"]["final_checksum_algorithm"], Constants::GPU_FINAL_CHECKSUM_ALGORITHM);
    EXPECT_EQ(payload["component_identities"]["run_policy_version"], Constants::GPU_RUN_POLICY_VERSION);
    EXPECT_EQ(payload["software"]["version"], SOFTVERSION);
    EXPECT_EQ(payload["software"]["timestamp"], "2026-01-01T00:00:00Z");
    EXPECT_EQ(payload["build_manifest"]["manifest_version"], 1);
    EXPECT_EQ(payload["build_manifest"]["binary_sha256"], std::string(64, 'a'));
    EXPECT_EQ(payload["results_complete"], status_case.results_complete);
    EXPECT_EQ(payload["run_accepted"], status_case.expected_json_run_accepted);
    EXPECT_EQ(payload["checkpoint_lifecycle"]["checkpoint_failed"], status_case.checkpoint_failed);
    EXPECT_EQ(payload["checkpoint_lifecycle"]["current_request"], "terminal");
    EXPECT_EQ(payload["checkpoint_lifecycle"]["snapshot_interval_loops"], 1U);
    EXPECT_EQ(payload["checkpoint_lifecycle"]["checkpoint_policy"], "bounded-loop-snapshots");
  }
}
