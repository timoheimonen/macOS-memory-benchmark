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

#include "benchmark/core_to_core_latency_json.h"
#include "core/config/constants.h"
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

TEST(JsonSchemaTest, CoreToCoreV2AuditTrailAndIncompleteStates) {
  struct StatusCase {
    const char* command_status;
    CoreToCoreMeasurementStatus scenario_status;
  };
  const std::string cpu_name = "test-cpu";

  for (const StatusCase& status_case : {StatusCase{"failed", CoreToCoreMeasurementStatus::Failed},
                                        StatusCase{"interrupted", CoreToCoreMeasurementStatus::Interrupted}}) {
    SCOPED_TRACE(status_case.command_status);
    CoreToCoreLatencyConfig config;
    config.loop_count = 2;
    config.latency_sample_count = 1;
    CoreToCoreLatencyScenarioResult scenario;
    scenario.scenario_name = Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY;
    scenario.status = status_case.scenario_status;
    scenario.status_reason = "command-incomplete";
    scenario.planned_loops = 2;
    scenario.completed_loops = 1;
    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {scenario};
    const CoreToCoreLatencyJsonContext context = {config, cpu_name, 4,   6,  20000, 1000000,
                                                  2000,   scenarios, 1.5, status_case.command_status, 6, 1};

    const nlohmann::ordered_json payload = build_core_to_core_latency_json(context);
    const nlohmann::ordered_json& result = payload["core_to_core_latency"];
    EXPECT_EQ(payload[JsonKeys::CONFIGURATION]["schema_version"], 2);
    EXPECT_EQ(result["status"], status_case.command_status);
    EXPECT_EQ(result["planned_measurements"], 6u);
    EXPECT_EQ(result["completed_measurements"], 1u);
    EXPECT_FALSE(result["measurements_complete"]);
    EXPECT_FALSE(result["affinity_hint_comparison_interpretable"]);
    ASSERT_EQ(result["scenarios"].size(), 1u);
    EXPECT_EQ(result["scenarios"][0]["status"], core_to_core_measurement_status_to_string(status_case.scenario_status));
    EXPECT_EQ(result["scenarios"][0]["planned_loops"], 2u);
    EXPECT_EQ(result["scenarios"][0]["completed_loops"], 1u);
  }

  {
    SCOPED_TRACE("complete-audit-trail");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 2;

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
    loop_record.round_trip_ns = 70.0;
    loop_record.headline_elapsed_seconds = 0.250;
    loop_record.duration_quality = "within-target-window";
    loop_record.sample_start_index = 0;
    loop_record.completed_sample_windows = 2;
    loop_record.initiator_hint = initiator_hint;
    loop_record.responder_hint = responder_hint;

    CoreToCoreLatencyScenarioResult scenario;
    scenario.scenario_name = Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY;
    scenario.loop_round_trip_ns = {70.0};
    scenario.sample_round_trip_ns = {69.0, 71.0};
    scenario.initiator_hint = initiator_hint;
    scenario.responder_hint = responder_hint;
    scenario.work_plan = {true, 100000, 0.007, 70.0, 350000, 3500000, 14000};
    scenario.loop_records = {loop_record};
    scenario.status = CoreToCoreMeasurementStatus::Measured;
    scenario.planned_loops = 1;
    scenario.completed_loops = 1;

    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {scenario};
    const CoreToCoreLatencyJsonContext context = {config, cpu_name, 4,   6,  20000, 1000000,
                                                  2000,   scenarios, 1.5, "complete", 1, 1};

    const nlohmann::json output = build_core_to_core_latency_json(context);
    EXPECT_EQ(output[JsonKeys::CONFIGURATION]["schema_version"], 2);
    EXPECT_EQ(output[JsonKeys::CONFIGURATION]["methodology_version"],
              "core2core-v3-calibrated-balanced-auditable-128b-isolation");
    EXPECT_EQ(output[JsonKeys::CONFIGURATION]["scenario_schedule"], "cyclic-latin-square-across-count-loops");
    EXPECT_EQ(output[JsonKeys::CONFIGURATION]["calibration_warmup_round_trips"],
              Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS);

    const nlohmann::json result = output["core_to_core_latency"];
    EXPECT_EQ(result["status"], "complete");
    EXPECT_TRUE(result["measurements_complete"]);
    EXPECT_TRUE(result["affinity_hint_comparison_interpretable"]);
    const nlohmann::json scenario_json = result["scenarios"][0];
    EXPECT_EQ(scenario_json["headline_round_trip_ns"], 70.0);
    EXPECT_EQ(scenario_json["work_plan"]["headline_round_trips"], 3500000u);
    EXPECT_EQ(scenario_json["loop_records"][0]["order_position"], 1u);
    EXPECT_EQ(scenario_json["loop_records"][0]["sample_window_range"]["count"], 2u);
  }
}

TEST(JsonSchemaTest, CoreToCoreBuilderSerializesOneWayValuesAndThreadHints) {
  for (size_t population : {size_t{1}, size_t{2}}) {
    SCOPED_TRACE(population);
    CoreToCoreLatencyConfig config;
    config.loop_count = static_cast<int>(population);
    config.latency_sample_count = static_cast<int>(population);

    const std::string cpu_name = "test-cpu";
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

    const std::vector<CoreToCoreLatencyScenarioResult> scenarios = {
        {
            Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY,
            population == 2 ? std::vector<double>{12.0, 18.0} : std::vector<double>{10.0},
            population == 2 ? std::vector<double>{15.0, 17.0} : std::vector<double>{10.5},
            initiator_hint,
            responder_hint,
        },
    };

    const CoreToCoreLatencyJsonContext context = {
        config, cpu_name, 4, 6, 100, 200, 20, scenarios, 4.5,
    };

    const nlohmann::json output_json = build_core_to_core_latency_json(context);

    EXPECT_EQ(output_json[JsonKeys::CONFIGURATION][JsonKeys::MODE], Constants::CORE_TO_CORE_JSON_MODE_NAME);
    ASSERT_TRUE(output_json["core_to_core_latency"].is_object());
    ASSERT_EQ(output_json["core_to_core_latency"]["scenarios"].size(), 1u);
    const nlohmann::json scenario_json = output_json["core_to_core_latency"]["scenarios"][0];
    EXPECT_EQ(scenario_json["name"], Constants::CORE_TO_CORE_SCENARIO_SAME_AFFINITY);
    if (population == 1) {
      for (const char* key : {"round_trip_ns", "one_way_estimate_ns", JsonKeys::SAMPLES_NS}) {
        EXPECT_FALSE(scenario_json[key].contains(JsonKeys::STATISTICS));
      }
    } else {
      const nlohmann::json samples_json = scenario_json[JsonKeys::SAMPLES_NS];
      EXPECT_EQ(samples_json[JsonKeys::VALUES], nlohmann::json::array({15.0, 17.0}));
      ASSERT_TRUE(samples_json[JsonKeys::STATISTICS].is_object());
      EXPECT_DOUBLE_EQ(samples_json[JsonKeys::STATISTICS]["average"].get<double>(), 16.0);
      EXPECT_DOUBLE_EQ(samples_json[JsonKeys::STATISTICS]["median"].get<double>(), 16.0);

      ASSERT_EQ(scenario_json["one_way_estimate_ns"][JsonKeys::VALUES].size(), 2u);
      EXPECT_DOUBLE_EQ(scenario_json["one_way_estimate_ns"][JsonKeys::VALUES][0].get<double>(), 6.0);
      EXPECT_DOUBLE_EQ(scenario_json["one_way_estimate_ns"][JsonKeys::VALUES][1].get<double>(), 9.0);
    }
    ASSERT_TRUE(scenario_json["thread_hints"].contains("initiator"));
    ASSERT_TRUE(scenario_json["thread_hints"].contains("responder"));
    EXPECT_EQ(scenario_json["thread_hints"]["initiator"]["affinity_tag"], 1);
    EXPECT_EQ(scenario_json["thread_hints"]["responder"]["qos_code"], 6);
    EXPECT_TRUE(scenario_json["thread_hints"]["initiator"].contains("qos_applied"));
    EXPECT_TRUE(scenario_json["thread_hints"]["initiator"].contains("qos_code"));
    EXPECT_TRUE(scenario_json["thread_hints"]["initiator"].contains("affinity_requested"));
    EXPECT_TRUE(scenario_json["thread_hints"]["initiator"].contains("affinity_applied"));
    EXPECT_TRUE(scenario_json["thread_hints"]["initiator"].contains("affinity_code"));
    EXPECT_TRUE(scenario_json["thread_hints"]["initiator"].contains("affinity_tag"));
  }
}
