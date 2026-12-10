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
 * @file test_core_to_core_runner.cpp
 * @brief Unit tests for standalone core-to-core measurement loop
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/audit/build_manifest.h"
#include "core/audit/checkpoint_policy.h"
#include "core/audit/host_environment.h"
#include "core/config/constants.h"
#include "core/timing/timer.h"
#include "core_to_core/core_to_core_latency_internal.h"
#include "core_to_core/core_to_core_sweep_runner.h"
#include "output/console/messages/messages_api.h"
#include "output/console/progress_reporter.h"
#include "output/json/json_output/json_output_session.h"
#include "test_temp_paths.h"
#include "test_timer_system_calls.h"

namespace {

uint64_t deterministic_timer_ticks() { return 100; }

using ScopedDeterministicTimerSystemCalls = test_timer_system_calls::ScopedTimerSystemCalls<deterministic_timer_ticks>;

class TemporaryRunnerJsonFile {
 public:
  explicit TemporaryRunnerJsonFile(const std::string& stem)
      : dir_("membenchmark_c2c_runner_" + stem), path_(dir_.path() / (stem + ".json")) {}

  const std::filesystem::path& path() const { return path_; }

 private:
  TestTempPaths::ScopedTempDir dir_;
  std::filesystem::path path_;
};

nlohmann::json read_json_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  nlohmann::json parsed;
  in >> parsed;
  return parsed;
}

CoreToCoreWorkPlan make_small_work_plan() {
  CoreToCoreWorkPlan plan;
  plan.calibrated = true;
  plan.calibration_warmup_round_trips = Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS;
  plan.warmup_round_trips = Constants::CORE_TO_CORE_WARMUP_ROUND_TRIPS;
  plan.headline_round_trips = Constants::CORE_TO_CORE_HEADLINE_ROUND_TRIPS;
  plan.sample_window_round_trips = Constants::CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS;
  return plan;
}

CoreToCoreRunnerTestHooks make_deterministic_runner_hooks(uint32_t numer = 125, uint32_t denom = 3) {
  CoreToCoreRunnerTestHooks hooks;
  hooks.timebase_override = mach_timebase_info_data_t{numer, denom};
  hooks.capture_environment = []() {
    return AuditHostEnvironmentSnapshot{"nominal", true, false, 16ULL * 1024ULL * 1024ULL * 1024ULL};
  };
  hooks.build_manifest = []() {
    return build_provenance_manifest_json(
        R"({"manifest_version":1,"status":"complete","reason_code":"complete","git_commit":"deadbeef","git_dirty":false,"compiler":"clang++","compile_flags":"-std=c++17","link_flags":"","target_arch":"arm64","sdk":"macosx","min_os":"26.0"})",
        std::string(64, 'b'));
  };
  hooks.elapsed_seconds = []() { return 1.25; };
  hooks.utc_timestamp = []() { return "2026-01-01T00:00:00Z"; };
  hooks.stop_requested = []() { return false; };
  hooks.execute_scenario_override = [numer, denom](const ScenarioDescriptor& scenario,
                                                   const CoreToCoreWorkPlan& work_plan,
                                                   int sample_count,
                                                   ScenarioMeasurement& out_measurement) {
    out_measurement = ScenarioMeasurement{};
    out_measurement.status = CoreToCoreMeasurementStatus::Measured;
    out_measurement.initiator_hint = {true, 0, scenario.apply_affinity, scenario.apply_affinity, 0,
                                      scenario.initiator_affinity_tag};
    out_measurement.responder_hint = {true, 0, scenario.apply_affinity, scenario.apply_affinity, 0,
                                      scenario.responder_affinity_tag};
    if (!work_plan.calibrated) {
      out_measurement.headline_elapsed_seconds = 0.010;
      out_measurement.round_trip_ns = 100.0;
      out_measurement.headline_cpu_raw = MachTimingSnapshot{1000, 241000, 240000, numer, denom};
      return true;
    }

    out_measurement.headline_elapsed_seconds = 0.250;
    out_measurement.round_trip_ns = 100.0;
    out_measurement.duration_quality = "within-target-window";
    out_measurement.headline_cpu_raw = MachTimingSnapshot{500000, 6500000, 6000000, numer, denom};
    for (int i = 0; i < sample_count; ++i) {
      const uint64_t ticks = 24000u + static_cast<uint64_t>(i) * 24u;
      out_measurement.sample_window_delta_ticks.push_back(ticks);
      out_measurement.samples_ns.push_back(100.0 + static_cast<double>(i) * 0.1);
    }
    return true;
  };
  return hooks;
}

}  // namespace

TEST(CoreToCoreRunnerTest, WorkPlanUsesDurationTargetsFromExcludedPilot) {
  CoreToCoreWorkPlan plan;

  ASSERT_TRUE(build_core_to_core_work_plan(0.010, plan));
  EXPECT_TRUE(plan.calibrated);
  EXPECT_EQ(plan.calibration_warmup_round_trips, Constants::CORE_TO_CORE_CALIBRATION_WARMUP_ROUND_TRIPS);
  EXPECT_EQ(plan.calibration_round_trips, Constants::CORE_TO_CORE_CALIBRATION_ROUND_TRIPS);
  EXPECT_DOUBLE_EQ(plan.calibration_round_trip_ns, 100.0);
  EXPECT_EQ(plan.warmup_round_trips, 250000u);
  EXPECT_EQ(plan.headline_round_trips, 2500000u);
  EXPECT_EQ(plan.sample_window_round_trips, 10000u);

  // Slow pilot clamps to minimum floor; ultra-fast pilot clamps to maximum cap.
  CoreToCoreWorkPlan floor_plan;
  ASSERT_TRUE(build_core_to_core_work_plan(10.0, floor_plan));
  EXPECT_EQ(floor_plan.warmup_round_trips, Constants::CORE_TO_CORE_WARMUP_ROUND_TRIPS);
  EXPECT_EQ(floor_plan.headline_round_trips, Constants::CORE_TO_CORE_HEADLINE_ROUND_TRIPS);
  EXPECT_EQ(floor_plan.sample_window_round_trips, Constants::CORE_TO_CORE_SAMPLE_WINDOW_ROUND_TRIPS);

  CoreToCoreWorkPlan ceiling_plan;
  ASSERT_TRUE(build_core_to_core_work_plan(1e-7, ceiling_plan));
  EXPECT_EQ(ceiling_plan.warmup_round_trips, Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);
  EXPECT_EQ(ceiling_plan.headline_round_trips, Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);
  EXPECT_EQ(ceiling_plan.sample_window_round_trips, Constants::CORE_TO_CORE_MAX_ROUND_TRIPS);

  for (double invalid_pilot : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()}) {
    SCOPED_TRACE(invalid_pilot);
    CoreToCoreWorkPlan invalid_plan;
    EXPECT_FALSE(build_core_to_core_work_plan(invalid_pilot, invalid_plan));
    EXPECT_FALSE(invalid_plan.calibrated);
  }
}

TEST(CoreToCoreRunnerTest, ResponderWorkAccountingRejectsOverflowBeforeThreads) {
  const ScopedDeterministicTimerSystemCalls timer_system_calls;
  const ScenarioDescriptor scenario = {
      Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY,
      Constants::CORE_TO_CORE_AFFINITY_HINT_DISABLED,
      Constants::CORE_TO_CORE_AFFINITY_TAG_NONE,
      Constants::CORE_TO_CORE_AFFINITY_TAG_NONE,
  };

  CoreToCoreWorkPlan plan = make_small_work_plan();
  plan.warmup_round_trips = std::numeric_limits<size_t>::max();
  plan.headline_round_trips = 1;
  ScenarioMeasurement add_overflow;
  EXPECT_FALSE(execute_single_scenario(scenario, plan, 0, add_overflow));
  EXPECT_EQ(add_overflow.status, CoreToCoreMeasurementStatus::Failed);
  EXPECT_EQ(add_overflow.status_reason, "invalid-or-overflowing-work-plan");

  plan = make_small_work_plan();
  plan.warmup_round_trips = 1;
  plan.headline_round_trips = 1;
  plan.sample_window_round_trips = std::numeric_limits<size_t>::max();
  ScenarioMeasurement multiply_overflow;
  EXPECT_FALSE(execute_single_scenario(scenario, plan, 2, multiply_overflow));
  EXPECT_EQ(multiply_overflow.status, CoreToCoreMeasurementStatus::Failed);
  EXPECT_EQ(multiply_overflow.status_reason, "invalid-or-overflowing-work-plan");

  ScenarioMeasurement negative_samples;
  EXPECT_FALSE(execute_single_scenario(scenario, make_small_work_plan(), -1, negative_samples));
  EXPECT_EQ(negative_samples.status, CoreToCoreMeasurementStatus::Failed);
  EXPECT_EQ(negative_samples.status_reason, "invalid-or-overflowing-work-plan");

  CoreToCoreFailureInjection timer_fail;
  timer_fail.fail_timer_creation = true;
  ScenarioMeasurement timer_failure;
  EXPECT_FALSE(execute_single_scenario(scenario, make_small_work_plan(), 0, timer_failure, &timer_fail));
  EXPECT_EQ(timer_failure.status, CoreToCoreMeasurementStatus::Failed);
  EXPECT_EQ(timer_failure.status_reason, "timer-creation-failed");
}

TEST(CoreToCoreRunnerTest, DurationQualityIncludesExactWindowBoundaries) {
  const double minimum = Constants::CORE_TO_CORE_HEADLINE_MIN_SECONDS;
  const double maximum = Constants::CORE_TO_CORE_HEADLINE_MAX_SECONDS;

  EXPECT_EQ(classify_core_to_core_duration_quality(std::nextafter(minimum, 0.0)), "below-target-window");
  EXPECT_EQ(classify_core_to_core_duration_quality(minimum), "within-target-window");
  EXPECT_EQ(classify_core_to_core_duration_quality((minimum + maximum) * 0.5), "within-target-window");
  EXPECT_EQ(classify_core_to_core_duration_quality(maximum), "within-target-window");
  EXPECT_EQ(classify_core_to_core_duration_quality(std::nextafter(maximum, std::numeric_limits<double>::infinity())),
            "above-target-window");
  EXPECT_EQ(classify_core_to_core_duration_quality(0.0), "invalid-elapsed");
  EXPECT_EQ(classify_core_to_core_duration_quality(-0.5), "invalid-elapsed");
  EXPECT_EQ(classify_core_to_core_duration_quality(std::numeric_limits<double>::quiet_NaN()), "invalid-elapsed");
}

TEST(CoreToCoreRunnerTest, ScenarioOrderRotatesAcrossLoops) {
  EXPECT_EQ(build_core_to_core_scenario_order(3, 0), (std::vector<size_t>{0, 1, 2}));
  EXPECT_EQ(build_core_to_core_scenario_order(3, 1), (std::vector<size_t>{1, 2, 0}));
  EXPECT_EQ(build_core_to_core_scenario_order(3, 2), (std::vector<size_t>{2, 0, 1}));
  EXPECT_EQ(build_core_to_core_scenario_order(3, 3), (std::vector<size_t>{0, 1, 2}));
  EXPECT_TRUE(build_core_to_core_scenario_order(0, 4).empty());
}

TEST(CoreToCoreRunnerTest, LoopRecordSampleRangesCountOnlySamplesAppendedToPool) {
  CoreToCoreLatencyScenarioResult scenario_result;
  scenario_result.sample_round_trip_ns = {5.0};

  ScenarioMeasurement invalid_measurement;
  invalid_measurement.status = CoreToCoreMeasurementStatus::Invalid;
  invalid_measurement.status_reason = "invalid-sample-elapsed";
  invalid_measurement.headline_cpu_raw = MachTimingSnapshot{10, 20, 10, 1, 1};
  invalid_measurement.samples_ns = {10.0, 11.0};
  invalid_measurement.sample_window_delta_ticks = {3, 4};
  append_core_to_core_loop_record(scenario_result, 0, 2, invalid_measurement);

  ASSERT_EQ(scenario_result.loop_records.size(), 1u);
  EXPECT_TRUE(scenario_result.loop_records[0].attempted);
  ASSERT_TRUE(scenario_result.loop_records[0].headline_cpu_raw.has_value());
  EXPECT_EQ(scenario_result.loop_records[0].headline_cpu_raw->delta_ticks, 10u);
  EXPECT_TRUE(scenario_result.loop_records[0].sample_window_delta_ticks.empty());
  EXPECT_EQ(scenario_result.sample_round_trip_ns, (std::vector<double>{5.0}));
  EXPECT_EQ(scenario_result.loop_records[0].sample_start_index, 1u);
  EXPECT_EQ(scenario_result.loop_records[0].completed_sample_windows, 0u);
  EXPECT_EQ(scenario_result.completed_loops, 0u);

  ScenarioMeasurement measured;
  measured.status = CoreToCoreMeasurementStatus::Measured;
  measured.round_trip_ns = 20.0;
  measured.headline_elapsed_seconds = 0.2;
  measured.headline_cpu_raw = MachTimingSnapshot{30, 50, 20, 1, 1};
  measured.duration_quality = "within-target-window";
  measured.samples_ns = {21.0, 22.0};
  measured.sample_window_delta_ticks = {21, 22};
  append_core_to_core_loop_record(scenario_result, 1, 0, measured);

  ASSERT_EQ(scenario_result.loop_records.size(), 2u);
  EXPECT_TRUE(scenario_result.loop_records[1].attempted);
  ASSERT_TRUE(scenario_result.loop_records[1].headline_cpu_raw.has_value());
  EXPECT_EQ(scenario_result.loop_records[1].headline_cpu_raw->delta_ticks, 20u);
  EXPECT_EQ(scenario_result.loop_records[1].sample_window_delta_ticks, (std::vector<uint64_t>{21, 22}));
  EXPECT_EQ(scenario_result.sample_round_trip_ns, (std::vector<double>{5.0, 21.0, 22.0}));
  EXPECT_EQ(scenario_result.loop_records[1].sample_start_index, 1u);
  EXPECT_EQ(scenario_result.loop_records[1].completed_sample_windows, 2u);
  EXPECT_EQ(scenario_result.completed_loops, 1u);

  ScenarioMeasurement not_run;
  not_run.status = CoreToCoreMeasurementStatus::NotRun;
  not_run.headline_cpu_raw = MachTimingSnapshot{60, 70, 10, 1, 1};
  append_core_to_core_loop_record(scenario_result, 2, 1, not_run);
  ASSERT_EQ(scenario_result.loop_records.size(), 3u);
  EXPECT_FALSE(scenario_result.loop_records[2].attempted);
  EXPECT_FALSE(scenario_result.loop_records[2].headline_cpu_raw.has_value());
  EXPECT_EQ(core_to_core_measurement_status_to_string(CoreToCoreMeasurementStatus::NotRun), std::string("not_run"));
}

TEST(CoreToCoreRunnerTest, SweepRunCountComputesCartesianProductAndHandlesEmpty) {
  CoreToCoreLatencyConfig config;
  EXPECT_EQ(calculate_core_to_core_sweep_run_count(config), 1u);

  config.run_sweep = true;
  config.sweep_specs.push_back(CoreToCoreSweepSpec{
      CoreToCoreSweepParameter::Count, "count", {CoreToCoreSweepValue{"1", 1}, CoreToCoreSweepValue{"2", 2}}});
  config.sweep_specs.push_back(CoreToCoreSweepSpec{
      CoreToCoreSweepParameter::LatencySamples,
      "latency-samples",
      {CoreToCoreSweepValue{"0", 0}, CoreToCoreSweepValue{"2", 2}, CoreToCoreSweepValue{"4", 4}},
  });
  EXPECT_EQ(calculate_core_to_core_sweep_run_count(config), 6u);

  config.sweep_specs.push_back(CoreToCoreSweepSpec{CoreToCoreSweepParameter::Count, "empty", {}});
  EXPECT_EQ(calculate_core_to_core_sweep_run_count(config), 0u);
}

TEST(CoreToCoreRunnerTest, ProgressHookContractSuppressesLoopStdoutAndEmitsProgress) {
  CoreToCoreLatencyConfig config;
  config.loop_count = 1;
  config.latency_sample_count = 1;

  {
    std::ostringstream progress_out;
    double now = 0.0;
    ProgressReporter progress(progress_out, true, [&]() {
      now += 0.25;
      return now;
    });
    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.progress = &progress;
    nlohmann::ordered_json json;
    testing::internal::CaptureStdout();
    const int rc = run_core_to_core_latency_with_hooks(config, nullptr, &json, &hooks);
    const std::string captured_stdout = testing::internal::GetCapturedStdout();
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(captured_stdout.find("[Loop 1/"), std::string::npos);
    EXPECT_NE(progress_out.str().find("Calibrating"), std::string::npos);
    EXPECT_NE(progress_out.str().find("Loop 1/1"), std::string::npos);
    EXPECT_EQ(progress_out.str().back(), '\r');
  }

  {
    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    nlohmann::ordered_json json;
    testing::internal::CaptureStdout();
    const int rc = run_core_to_core_latency_with_hooks(config, nullptr, &json, &hooks);
    const std::string captured_stdout = testing::internal::GetCapturedStdout();
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_NE(captured_stdout.find("[Loop 1/"), std::string::npos);
  }
}

TEST(CoreToCoreRunnerTest, HookedRunnerCapturesMachTimingAndZeroLatencySamples) {
  CoreToCoreLatencyConfig config;
  config.loop_count = 3;
  config.latency_sample_count = 0;
  config.user_specified_loop_count = true;
  config.user_specified_latency_samples = true;
  config.argv = {"memory_benchmark", "-C", "-r", "3", "-n", "0"};

  CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(125, 3);
  hooks.persists_checkpoints_override = false;

  nlohmann::ordered_json collected;
  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
  const std::string stderr_output = testing::internal::GetCapturedStderr();
  const std::string stdout_output = testing::internal::GetCapturedStdout();

  ASSERT_EQ(exit_code, EXIT_SUCCESS) << stderr_output;
  EXPECT_TRUE(stderr_output.empty()) << stderr_output;
  EXPECT_NE(stdout_output.find("samples/loop=0"), std::string::npos);

  EXPECT_EQ(collected["schema_version"], Constants::CORE_TO_CORE_JSON_SCHEMA_VERSION);
  EXPECT_EQ(collected["mode"], Constants::CORE_TO_CORE_JSON_MODE_NAME);
  EXPECT_EQ(collected["methodology_version"], Constants::CORE_TO_CORE_METHODOLOGY_VERSION);
  EXPECT_EQ(collected["timing"]["mach_timebase"]["numer"], 125u);
  EXPECT_EQ(collected["timing"]["mach_timebase"]["denom"], 3u);
  EXPECT_EQ(collected["status"], "complete");
  EXPECT_EQ(collected["reason_code"], "complete");
  EXPECT_TRUE(collected["results_complete"].get<bool>());
  EXPECT_TRUE(collected["run_accepted"].get<bool>());
  EXPECT_TRUE(collected["scenario_order_balance_complete"].get<bool>());
  EXPECT_EQ(collected["build_manifest"]["binary_sha256"], std::string(64, 'b'));

  ASSERT_EQ(collected["scenarios"].size(), 3u);
  for (const nlohmann::ordered_json& scenario : collected["scenarios"]) {
    EXPECT_EQ(scenario["status"], "measured");
    EXPECT_EQ(scenario["calibration_cpu_raw"]["timebase_numer"], 125u);
    EXPECT_EQ(scenario["calibration_cpu_raw"]["timebase_denom"], 3u);
    EXPECT_TRUE(scenario["samples_ns"]["values"].empty());
    EXPECT_TRUE(scenario["samples_ns"]["statistics"].is_null());
    ASSERT_EQ(scenario["loop_records"].size(), 3u);
    for (const nlohmann::ordered_json& record : scenario["loop_records"]) {
      EXPECT_EQ(record["headline_cpu_raw"]["timebase_numer"], 125u);
      EXPECT_EQ(record["headline_cpu_raw"]["timebase_denom"], 3u);
      EXPECT_EQ(record["sample_window_range"]["start_index"], 0u);
      EXPECT_EQ(record["sample_window_range"]["count"], 0u);
      EXPECT_TRUE(record["sample_window_delta_ticks"].empty());
    }
  }
}

TEST(CoreToCoreRunnerTest, HookedRunnerBoundedCheckpointsAndWriteCounts) {
  CoreToCoreLatencyConfig config;
  config.loop_count = 9;
  config.latency_sample_count = 2;

  size_t attempts = 0;
  size_t successes = 0;
  std::vector<nlohmann::ordered_json> checkpoints;

  CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(125, 3);
  hooks.persists_checkpoints_override = true;
  hooks.observe_file_writes_override = [&]() { return std::make_pair(attempts, successes); };
  hooks.write_checkpoint_override = [&](const nlohmann::ordered_json& payload, bool announce_success) {
    EXPECT_FALSE(announce_success);
    checkpoints.push_back(payload);
    ++attempts;
    ++successes;
    return EXIT_SUCCESS;
  };

  nlohmann::ordered_json collected;
  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
  const std::string stderr_output = testing::internal::GetCapturedStderr();
  testing::internal::GetCapturedStdout();

  ASSERT_EQ(exit_code, EXIT_SUCCESS) << stderr_output;
  // N = 9 -> K = 2: progress checkpoints after loops 1, 3, 5, 7 (4 writes) + terminal (1 write).
  ASSERT_EQ(checkpoints.size(), 5u);
  for (size_t idx = 0; idx < 4u; ++idx) {
    const nlohmann::ordered_json& cp = checkpoints[idx];
    EXPECT_EQ(cp["status"], "partial");
    EXPECT_FALSE(cp["results_complete"].get<bool>());
    EXPECT_FALSE(cp["run_accepted"].get<bool>());
    EXPECT_EQ(cp["checkpoint_lifecycle"]["current_request"], "progress");
    EXPECT_EQ(cp["checkpoint_lifecycle"]["snapshot_interval_loops"], 2u);
    EXPECT_EQ(cp["checkpoint_lifecycle"]["prior_file_writer_attempts"], idx);
    EXPECT_EQ(cp["checkpoint_lifecycle"]["prior_successful_file_writes"], idx);
    EXPECT_EQ(cp["counters"]["completed_loops"], (idx + 1u) * 2u);
  }

  const nlohmann::ordered_json& terminal = checkpoints.back();
  EXPECT_EQ(terminal["status"], "complete");
  EXPECT_TRUE(terminal["results_complete"].get<bool>());
  EXPECT_TRUE(terminal["run_accepted"].get<bool>());
  EXPECT_EQ(terminal["checkpoint_lifecycle"]["current_request"], "terminal");
  EXPECT_EQ(terminal["checkpoint_lifecycle"]["snapshot_interval_loops"], 2u);
  EXPECT_EQ(terminal["checkpoint_lifecycle"]["prior_file_writer_attempts"], 4u);
  EXPECT_EQ(terminal["checkpoint_lifecycle"]["prior_successful_file_writes"], 4u);

  for (const nlohmann::ordered_json& scenario : collected["scenarios"]) {
    ASSERT_EQ(scenario["loop_records"].size(), 9u);
    for (size_t loop = 0; loop < 9u; ++loop) {
      EXPECT_EQ(scenario["loop_records"][loop]["sample_window_range"]["start_index"], loop * 2u);
      EXPECT_EQ(scenario["loop_records"][loop]["sample_window_range"]["count"], 2u);
      EXPECT_EQ(scenario["loop_records"][loop]["sample_window_delta_ticks"].size(), 2u);
    }
  }
}

TEST(CoreToCoreRunnerIntegrationTest, HookedRunnerFileSessionPersistsCheckpointsIntegration) {
  const CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(125, 3);
  const TemporaryRunnerJsonFile file("file_session");
  CoreToCoreLatencyConfig config;
  config.loop_count = 3;
  config.latency_sample_count = 1;
  config.output_file = file.path().string();

  JsonOutputSession session(make_json_output_target(config.output_file, JsonFilePathPolicy::PreserveRaw));
  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int exit_code = run_core_to_core_latency_with_hooks(config, &session, nullptr, &hooks);
  const std::string stderr_output = testing::internal::GetCapturedStderr();
  const std::string stdout_output = testing::internal::GetCapturedStdout();

  ASSERT_EQ(exit_code, EXIT_SUCCESS) << stderr_output;
  EXPECT_EQ(session.file_writer_attempts(), 3u);
  EXPECT_EQ(session.successful_file_writes(), 3u);
  const std::string saved_msg = Messages::msg_results_saved_to(config.output_file);
  const size_t first_pos = stdout_output.find(saved_msg);
  ASSERT_NE(first_pos, std::string::npos);
  EXPECT_EQ(stdout_output.find(saved_msg, first_pos + 1), std::string::npos);

  const nlohmann::json disk_json = read_json_file(file.path());
  EXPECT_EQ(disk_json["schema_version"], 3);
  EXPECT_EQ(disk_json["checkpoint_lifecycle"]["current_request"], "terminal");
  EXPECT_EQ(disk_json["checkpoint_lifecycle"]["prior_file_writer_attempts"], 2u);
  EXPECT_EQ(disk_json["checkpoint_lifecycle"]["prior_successful_file_writes"], 2u);
  EXPECT_TRUE(disk_json["run_accepted"].get<bool>());
}

TEST(CoreToCoreRunnerTest, HookedRunnerStdoutSessionAndSweepCollection) {
  const CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(125, 3);

  {
    SCOPED_TRACE("stdout-session");
    CoreToCoreLatencyConfig config;
    config.loop_count = 3;
    config.latency_sample_count = 0;
    config.output_file = "-";

    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    int exit_code = EXIT_FAILURE;
    {
      JsonOutputSession session(make_json_output_target("-", JsonFilePathPolicy::PreserveRaw));
      EXPECT_FALSE(session.persists_checkpoints());
      exit_code = run_core_to_core_latency_with_hooks(config, &session, nullptr, &hooks);
    }
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    const std::string stdout_output = testing::internal::GetCapturedStdout();

    ASSERT_EQ(exit_code, EXIT_SUCCESS) << stderr_output;
    EXPECT_NE(stderr_output.find(Messages::report_core_to_core_header()), std::string::npos);
    const nlohmann::json parsed = nlohmann::json::parse(stdout_output);
    EXPECT_EQ(parsed["schema_version"], 3);
    EXPECT_EQ(parsed["configuration"]["output_file"], "-");
    EXPECT_EQ(parsed["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0u);
    EXPECT_EQ(parsed["checkpoint_lifecycle"]["prior_successful_file_writes"], 0u);
    EXPECT_TRUE(parsed["run_accepted"].get<bool>());
  }

  {
    SCOPED_TRACE("sweep-collection");
    CoreToCoreLatencyConfig config;
    config.loop_count = 2;
    config.latency_sample_count = 1;
    config.swept_loop_count = true;
    config.collect_json_for_sweep = true;

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    ASSERT_EQ(exit_code, EXIT_SUCCESS);
    EXPECT_EQ(collected["configuration"]["output_file"], "");
    EXPECT_EQ(collected["configuration"]["resolved_sources"]["count"], "sweep");
    EXPECT_EQ(collected["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0u);
    EXPECT_EQ(collected["checkpoint_lifecycle"]["prior_successful_file_writes"], 0u);
    EXPECT_TRUE(collected["run_accepted"].get<bool>());
  }
}

TEST(CoreToCoreRunnerTest, HookedRunnerRejectsTerminalAndProgressCheckpointFailures) {
  {
    SCOPED_TRACE("terminal-checkpoint-failure");
    CoreToCoreLatencyConfig config;
    config.loop_count = 3;
    config.latency_sample_count = 0;

    size_t write_calls = 0;
    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.persists_checkpoints_override = true;
    hooks.write_checkpoint_override = [&](const nlohmann::ordered_json& payload, bool) {
      ++write_calls;
      return payload["checkpoint_lifecycle"]["current_request"] == "terminal" ? EXIT_FAILURE : EXIT_SUCCESS;
    };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(write_calls, 3u);
    EXPECT_EQ(collected["status"], "failed");
    EXPECT_EQ(collected["reason_code"], "checkpoint-write-failed");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
    EXPECT_TRUE(collected["checkpoint_lifecycle"]["checkpoint_failed"].get<bool>());
    EXPECT_EQ(collected["checkpoint_lifecycle"]["current_request"], "terminal");
  }

  {
    SCOPED_TRACE("progress-checkpoint-failure-not-retried");
    CoreToCoreLatencyConfig config;
    config.loop_count = 3;
    config.latency_sample_count = 0;

    size_t write_calls = 0;
    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.persists_checkpoints_override = true;
    hooks.write_checkpoint_override = [&](const nlohmann::ordered_json&, bool) {
      ++write_calls;
      return EXIT_FAILURE;
    };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(write_calls, 1u);
    EXPECT_EQ(collected["status"], "failed");
    EXPECT_EQ(collected["reason_code"], "checkpoint-write-failed");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
    EXPECT_TRUE(collected["checkpoint_lifecycle"]["checkpoint_failed"].get<bool>());
    EXPECT_EQ(collected["checkpoint_lifecycle"]["current_request"], "progress");
    for (const nlohmann::ordered_json& scenario : collected["scenarios"]) {
      EXPECT_EQ(scenario["status"], "not_run");
      EXPECT_EQ(scenario["status_reason"], "checkpoint-write-failed");
    }
  }

  {
    SCOPED_TRACE("checkpoint-exception-diagnostic");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 0;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.persists_checkpoints_override = true;
    hooks.write_checkpoint_override = [](const nlohmann::ordered_json&, bool) -> int {
      throw std::runtime_error("disk-full-injected");
    };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(collected["status"], "failed");
    EXPECT_EQ(collected["reason_code"], "checkpoint-write-failed");
    EXPECT_EQ(collected["diagnostic"], "disk-full-injected");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
  }
}

TEST(CoreToCoreRunnerTest, HookedRunnerRejectsInvalidAndMismatchedMachTimebase) {
  {
    SCOPED_TRACE("invalid-run-timebase");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 0;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.timebase_override = mach_timebase_info_data_t{0, 1};

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(collected["status"], "failed");
    EXPECT_EQ(collected["reason_code"], "timer-creation-failed");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
  }

  {
    SCOPED_TRACE("pilot-timebase-mismatch");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 0;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(125, 3);
    hooks.timebase_override = mach_timebase_info_data_t{1, 1};

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(collected["status"], "failed");
    EXPECT_EQ(collected["reason_code"], "inconsistent-mach-timebase");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
    EXPECT_EQ(collected["scenarios"][0]["status"], "invalid");
    EXPECT_EQ(collected["scenarios"][1]["status"], "not_run");
    EXPECT_EQ(collected["scenarios"][2]["status"], "not_run");
  }

  {
    SCOPED_TRACE("measurement-timebase-mismatch");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 0;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(1, 1);
    hooks.execute_scenario_override = [](const ScenarioDescriptor&, const CoreToCoreWorkPlan& work_plan, int,
                                         ScenarioMeasurement& out_measurement) {
      out_measurement = ScenarioMeasurement{};
      out_measurement.status = CoreToCoreMeasurementStatus::Measured;
      out_measurement.headline_elapsed_seconds = work_plan.calibrated ? 0.25 : 0.01;
      out_measurement.round_trip_ns = 100.0;
      out_measurement.duration_quality = "within-target-window";
      out_measurement.headline_cpu_raw =
          work_plan.calibrated ? MachTimingSnapshot{10, 20, 10, 125, 3} : MachTimingSnapshot{1, 2, 1, 1, 1};
      return true;
    };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(collected["reason_code"], "inconsistent-mach-timebase");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
    EXPECT_EQ(collected["scenarios"][0]["status"], "invalid");
  }

  {
    SCOPED_TRACE("sample-window-count-mismatch");
    CoreToCoreLatencyConfig config;
    config.loop_count = 1;
    config.latency_sample_count = 2;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks(1, 1);
    hooks.execute_scenario_override = [](const ScenarioDescriptor&, const CoreToCoreWorkPlan& work_plan, int,
                                         ScenarioMeasurement& out_measurement) {
      out_measurement = ScenarioMeasurement{};
      out_measurement.status = CoreToCoreMeasurementStatus::Measured;
      out_measurement.headline_elapsed_seconds = work_plan.calibrated ? 0.25 : 0.01;
      out_measurement.round_trip_ns = 100.0;
      out_measurement.duration_quality = "within-target-window";
      out_measurement.headline_cpu_raw = MachTimingSnapshot{10, 20, 10, 1, 1};
      if (work_plan.calibrated) {
        out_measurement.samples_ns = {100.0, 101.0};
        out_measurement.sample_window_delta_ticks = {100};
      }
      return true;
    };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_FAILURE);
    EXPECT_EQ(collected["reason_code"], "inconsistent-sample-window-count");
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
    EXPECT_EQ(collected["scenarios"][0]["status"], "invalid");
  }
}

TEST(CoreToCoreRunnerTest, HookedRunnerHandlesInterruptionAndOrderBalance) {
  {
    SCOPED_TRACE("interrupted-mid-loop");
    CoreToCoreLatencyConfig config;
    config.loop_count = 3;
    config.latency_sample_count = 0;

    bool stop = false;
    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.stop_requested = [&]() { return stop; };
    hooks.before_measurement_hook = [&](size_t loop_index, size_t order_position, const ScenarioDescriptor&) {
      if (loop_index == 1 && order_position == 1) {
        stop = true;
      }
    };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_SUCCESS);
    EXPECT_EQ(collected["status"], "interrupted");
    EXPECT_EQ(collected["reason_code"], "interruption-requested");
    EXPECT_TRUE(collected["interruption_requested"].get<bool>());
    EXPECT_FALSE(collected["results_complete"].get<bool>());
    EXPECT_FALSE(collected["run_accepted"].get<bool>());
    EXPECT_FALSE(collected["scenario_order_balance_complete"].get<bool>());
    for (const nlohmann::ordered_json& scenario : collected["scenarios"]) {
      EXPECT_EQ(scenario["status"], "interrupted");
      EXPECT_EQ(scenario["status_reason"], "interruption-requested");
    }
  }

  {
    SCOPED_TRACE("interrupted-before-calibration");
    CoreToCoreLatencyConfig config;
    config.loop_count = 3;
    config.latency_sample_count = 0;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    hooks.stop_requested = []() { return true; };

    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    EXPECT_EQ(exit_code, EXIT_SUCCESS);
    EXPECT_EQ(collected["status"], "interrupted");
    for (const nlohmann::ordered_json& scenario : collected["scenarios"]) {
      EXPECT_EQ(scenario["status"], "interrupted");
    }
  }

  {
    SCOPED_TRACE("unbalanced-loop-count-warning");
    CoreToCoreLatencyConfig config;
    config.loop_count = 2;
    config.latency_sample_count = 0;

    CoreToCoreRunnerTestHooks hooks = make_deterministic_runner_hooks();
    nlohmann::ordered_json collected;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int exit_code = run_core_to_core_latency_with_hooks(config, nullptr, &collected, &hooks);
    testing::internal::GetCapturedStderr();
    testing::internal::GetCapturedStdout();

    ASSERT_EQ(exit_code, EXIT_SUCCESS);
    EXPECT_TRUE(collected["results_complete"].get<bool>());
    EXPECT_TRUE(collected["run_accepted"].get<bool>());
    EXPECT_FALSE(collected["scenario_order_balance_complete"].get<bool>());
    const auto& warnings = collected["quality_warnings"];
    EXPECT_NE(std::find(warnings.begin(), warnings.end(), "scenario-order-not-balanced"), warnings.end());
  }
}

TEST(CoreToCoreRunnerIntegrationTest, InitiatorStartupFailureCleansUpResponderIntegration) {
  const ScenarioDescriptor scenario = {
      Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY,
      Constants::CORE_TO_CORE_AFFINITY_HINT_DISABLED,
      Constants::CORE_TO_CORE_AFFINITY_TAG_NONE,
      Constants::CORE_TO_CORE_AFFINITY_TAG_NONE,
  };
  const CoreToCoreWorkPlan plan = make_small_work_plan();
  ScenarioMeasurement initiator_failure;
  CoreToCoreFailureInjection fail_initiator;
  fail_initiator.fail_initiator_startup = true;
  EXPECT_FALSE(execute_single_scenario(scenario, plan, 0, initiator_failure, &fail_initiator));
  EXPECT_EQ(initiator_failure.status_reason, "initiator-thread-startup-failed");
}

TEST(CoreToCoreRunnerIntegrationTest, ExecuteSingleScenarioCapturesMachTimingAndZeroSamplesIntegration) {
  const ScenarioDescriptor scenario = {
      Constants::CORE_TO_CORE_SCENARIO_NO_AFFINITY,
      Constants::CORE_TO_CORE_AFFINITY_HINT_DISABLED,
      Constants::CORE_TO_CORE_AFFINITY_TAG_NONE,
      Constants::CORE_TO_CORE_AFFINITY_TAG_NONE,
  };
  CoreToCoreWorkPlan plan;
  plan.calibrated = true;
  plan.calibration_warmup_round_trips = 100;
  plan.calibration_round_trips = 100;
  plan.warmup_round_trips = 100;
  plan.headline_round_trips = 1000;
  plan.sample_window_round_trips = 100;

  {
    SCOPED_TRACE("zero-samples");
    ScenarioMeasurement measurement;
    ASSERT_TRUE(execute_single_scenario(scenario, plan, 0, measurement));
    EXPECT_EQ(measurement.status, CoreToCoreMeasurementStatus::Measured);
    ASSERT_TRUE(measurement.headline_cpu_raw.has_value());
    EXPECT_GT(measurement.headline_cpu_raw->delta_ticks, 0u);
    EXPECT_GT(measurement.headline_cpu_raw->numer, 0u);
    EXPECT_GT(measurement.headline_cpu_raw->denom, 0u);
    EXPECT_GT(measurement.headline_elapsed_seconds, 0.0);
    EXPECT_GT(measurement.round_trip_ns, 0.0);
    EXPECT_TRUE(measurement.samples_ns.empty());
    EXPECT_TRUE(measurement.sample_window_delta_ticks.empty());
  }

  {
    SCOPED_TRACE("two-samples");
    ScenarioMeasurement measurement;
    ASSERT_TRUE(execute_single_scenario(scenario, plan, 2, measurement));
    EXPECT_EQ(measurement.status, CoreToCoreMeasurementStatus::Measured);
    ASSERT_TRUE(measurement.headline_cpu_raw.has_value());
    EXPECT_GT(measurement.headline_cpu_raw->delta_ticks, 0u);
    ASSERT_EQ(measurement.samples_ns.size(), 2u);
    ASSERT_EQ(measurement.sample_window_delta_ticks.size(), 2u);
    const double tick_to_ns = static_cast<double>(measurement.headline_cpu_raw->numer) /
                              static_cast<double>(measurement.headline_cpu_raw->denom);
    for (size_t i = 0; i < 2u; ++i) {
      EXPECT_GT(measurement.sample_window_delta_ticks[i], 0u);
      const double expected_ns =
          static_cast<double>(measurement.sample_window_delta_ticks[i]) * tick_to_ns /
          static_cast<double>(plan.sample_window_round_trips);
      EXPECT_NEAR(measurement.samples_ns[i], expected_ns, 1e-6);
    }
  }
}
