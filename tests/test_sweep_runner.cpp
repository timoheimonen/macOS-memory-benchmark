// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

#include <gtest/gtest.h>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/sweep/sweep_runner.h"
#include "core/config/constants.h"
#include "output/console/messages/messages_api.h"

namespace {

using Json = nlohmann::ordered_json;



std::vector<Json> make_parameters(size_t count) {
  std::vector<Json> parameters;
  parameters.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    parameters.push_back({{"value", index + 1}});
  }
  return parameters;
}

Json make_tlb_result(const std::string& status, bool results_complete,
                     bool run_accepted, const std::string& reason = "") {
  return {
      {"schema_version", 5},
      {"mode", Constants::TLB_ANALYSIS_JSON_MODE_NAME},
      {"status", status},
      {"reason_code", reason},
      {"results_complete", results_complete},
      {"run_accepted", run_accepted},
  };
}

Json make_cpu_mode_result(const std::string& mode, const std::string& status,
                          bool results_complete, bool run_accepted,
                          const std::string& reason = "") {
  return {
      {"schema_version", 1},
      {"mode", mode},
      {"status", status},
      {"reason_code", reason},
      {"results_complete", results_complete},
      {"run_accepted", run_accepted},
      {"measurements", Json::array({{{"measurement_id", 0}, {"status", "measured"}}})},
  };
}

Json make_pattern_result(const std::string& status, bool results_complete,
                         const std::string& reason = "",
                         bool run_accepted = false) {
  const bool accepted = run_accepted || (status == "complete" && results_complete);
  return make_cpu_mode_result(Constants::PATTERNS_JSON_MODE_NAME, status,
                              results_complete, accepted, reason);
}

Json make_core_to_core_result(const std::string& status, bool results_complete,
                               bool run_accepted, const std::string& reason = "") {
  return {
      {"schema_version", Constants::CORE_TO_CORE_JSON_SCHEMA_VERSION},
      {"mode", Constants::CORE_TO_CORE_JSON_MODE_NAME},
      {"status", status},
      {"reason_code", reason},
      {"results_complete", results_complete},
      {"run_accepted", run_accepted},
  };
}

SweepExecutionHooks make_hooks(const std::vector<SweepRunOutcome>& outcomes, std::vector<Json>& checkpoints,
                               std::vector<bool>& announce_flags, size_t& executed_runs) {
  SweepExecutionHooks hooks;
  hooks.execute_run = [&](size_t run_index) {
    ++executed_runs;
    return outcomes.at(run_index);
  };
  hooks.stop_requested = []() { return false; };
  hooks.elapsed_seconds = []() { return 1.25; };
  hooks.utc_timestamp = []() { return "2026-01-01T00:00:00Z"; };
  hooks.write_checkpoint = [&](const Json& output, bool announce_success) {
    checkpoints.push_back(output);
    announce_flags.push_back(announce_success);
    return EXIT_SUCCESS;
  };
  return hooks;
}

}  // namespace

TEST(SweepRunnerTest, NestedCompletionIsModeAware) {
  struct ModeCase {
    const char* name;
    SweepNestedMode mode;
    Json payload;
    SweepAttemptStatus expected_status;
    const char* expected_reason;
  };
  const Json failed_tlb_result = make_tlb_result("failed", false, false, "measurement-failed");
  const Json bw_bad_mode = {
      {"schema_version", 1}, {"mode", "cpu_latency"}, {"status", "complete"}, {"results_complete", true},
      {"run_accepted", true}, {"measurements", {{{"status", "measured"}}}},
  };
  const Json bw_bad_schema = {
      {"schema_version", 2}, {"mode", "cpu_bandwidth"}, {"status", "complete"}, {"results_complete", true},
      {"run_accepted", true}, {"measurements", {{{"status", "measured"}}}},
  };
  const Json bw_empty_meas = {
      {"schema_version", 1}, {"mode", "cpu_bandwidth"}, {"status", "complete"}, {"results_complete", true},
      {"run_accepted", true}, {"measurements", Json::array()},
  };
  const Json lat_bad_mode = {
      {"schema_version", 1}, {"mode", "cpu_bandwidth"}, {"status", "complete"}, {"results_complete", true},
      {"run_accepted", true}, {"measurements", {{{"status", "measured"}}}},
  };
  const Json lat_bad_schema = {
      {"schema_version", 2}, {"mode", "cpu_latency"}, {"status", "complete"}, {"results_complete", true},
      {"run_accepted", true}, {"measurements", {{{"status", "measured"}}}},
  };
  const Json lat_empty_meas = {
      {"schema_version", 1}, {"mode", "cpu_latency"}, {"status", "complete"}, {"results_complete", true},
      {"run_accepted", true}, {"measurements", Json::array()},
  };
  const ModeCase cases[] = {
      {"cpu-bandwidth-complete", SweepNestedMode::CpuBandwidth,
       make_cpu_mode_result("cpu_bandwidth", "complete", true, true, "complete"),
       SweepAttemptStatus::Complete, ""},
      {"cpu-bandwidth-interrupted", SweepNestedMode::CpuBandwidth,
       make_cpu_mode_result("cpu_bandwidth", "interrupted", false, false, "interruption-requested"),
       SweepAttemptStatus::Interrupted, "interruption-requested"},
      {"cpu-bandwidth-failed", SweepNestedMode::CpuBandwidth,
       make_cpu_mode_result("cpu_bandwidth", "failed", false, false, "checksum-mismatch"),
       SweepAttemptStatus::Failed, "checksum-mismatch"},
      {"cpu-bandwidth-bad-mode", SweepNestedMode::CpuBandwidth, bw_bad_mode,
       SweepAttemptStatus::Partial, "invalid-cpu-bandwidth-schema-contract"},
      {"cpu-bandwidth-bad-schema", SweepNestedMode::CpuBandwidth, bw_bad_schema,
       SweepAttemptStatus::Partial, "unsupported-cpu-bandwidth-schema-version"},
      {"cpu-bandwidth-empty-measurements", SweepNestedMode::CpuBandwidth, bw_empty_meas,
       SweepAttemptStatus::Partial, "invalid-cpu-bandwidth-schema-contract"},
      {"cpu-latency-complete", SweepNestedMode::CpuLatency,
       make_cpu_mode_result("cpu_latency", "complete", true, true, "complete"),
       SweepAttemptStatus::Complete, ""},
      {"cpu-latency-interrupted", SweepNestedMode::CpuLatency,
       make_cpu_mode_result("cpu_latency", "interrupted", false, false, "interruption-requested"),
       SweepAttemptStatus::Interrupted, "interruption-requested"},
      {"cpu-latency-failed", SweepNestedMode::CpuLatency,
       make_cpu_mode_result("cpu_latency", "failed", false, false, "memory-budget-exceeded"),
       SweepAttemptStatus::Failed, "memory-budget-exceeded"},
      {"cpu-latency-bad-mode", SweepNestedMode::CpuLatency, lat_bad_mode,
       SweepAttemptStatus::Partial, "invalid-cpu-latency-schema-contract"},
      {"cpu-latency-bad-schema", SweepNestedMode::CpuLatency, lat_bad_schema,
       SweepAttemptStatus::Partial, "unsupported-cpu-latency-schema-version"},
      {"cpu-latency-empty-measurements", SweepNestedMode::CpuLatency, lat_empty_meas,
       SweepAttemptStatus::Partial, "invalid-cpu-latency-schema-contract"},
      {"tlb-complete", SweepNestedMode::TlbAnalysis,
       make_tlb_result("complete", true, true, "complete"),
       SweepAttemptStatus::Complete, ""},
      {"pattern-complete", SweepNestedMode::Patterns, make_pattern_result("complete", true),
       SweepAttemptStatus::Complete, ""},
      {"c2c-complete", SweepNestedMode::CoreToCore, make_core_to_core_result("complete", true, true, "complete"),
       SweepAttemptStatus::Complete, ""},
      {"c2c-incomplete", SweepNestedMode::CoreToCore, make_core_to_core_result("complete", false, false),
       SweepAttemptStatus::Partial, "nested-core-to-core-result-incomplete"},
      {"c2c-unaccepted", SweepNestedMode::CoreToCore,
       make_core_to_core_result("complete", true, false, "checkpoint-write-failed"),
       SweepAttemptStatus::Partial, "checkpoint-write-failed"},
      {"c2c-partial", SweepNestedMode::CoreToCore, make_core_to_core_result("partial", false, false, "partial-results"),
       SweepAttemptStatus::Partial, "partial-results"},
      {"c2c-interrupted", SweepNestedMode::CoreToCore, make_core_to_core_result("interrupted", false, false),
       SweepAttemptStatus::Interrupted, "nested-core-to-core-run-interrupted"},
      {"c2c-interrupted-reason", SweepNestedMode::CoreToCore,
       make_core_to_core_result("interrupted", false, false, "interruption-requested"),
       SweepAttemptStatus::Interrupted, "interruption-requested"},
      {"c2c-unsupported", SweepNestedMode::CoreToCore,
       make_core_to_core_result("unsupported", false, false, "unsupported-host"),
       SweepAttemptStatus::Failed, "unsupported-host"},
      {"c2c-unsupported-no-reason", SweepNestedMode::CoreToCore, make_core_to_core_result("unsupported", false, false),
       SweepAttemptStatus::Failed, "nested-core-to-core-run-unsupported"},
      {"c2c-failed", SweepNestedMode::CoreToCore,
       make_core_to_core_result("failed", false, false, "calibration-failed"),
       SweepAttemptStatus::Failed, "calibration-failed"},
      {"c2c-failed-no-reason", SweepNestedMode::CoreToCore, make_core_to_core_result("failed", false, false),
       SweepAttemptStatus::Failed, "nested-core-to-core-run-failed"},
      {"c2c-legacy-schema2", SweepNestedMode::CoreToCore,
       {{"schema_version", 2}, {"mode", "analyze_core2core"}, {"status", "complete"}, {"results_complete", true},
        {"run_accepted", true}},
       SweepAttemptStatus::Partial, "unsupported-core-to-core-schema-version"},
      {"c2c-bool-schema", SweepNestedMode::CoreToCore,
       {{"schema_version", true}, {"mode", "analyze_core2core"}, {"status", "complete"}, {"results_complete", true},
        {"run_accepted", true}},
       SweepAttemptStatus::Partial, "unsupported-core-to-core-schema-version"},
      {"c2c-wrong-mode", SweepNestedMode::CoreToCore,
       {{"schema_version", 3}, {"mode", "patterns"}, {"status", "complete"}, {"results_complete", true},
        {"run_accepted", true}},
       SweepAttemptStatus::Partial, "invalid-core-to-core-schema-contract"},
      {"c2c-missing-run-accepted", SweepNestedMode::CoreToCore,
       {{"schema_version", 3}, {"mode", "analyze_core2core"}, {"status", "complete"}, {"results_complete", true}},
       SweepAttemptStatus::Partial, "invalid-core-to-core-schema-contract"},
      {"c2c-missing-schema", SweepNestedMode::CoreToCore, {{"status", "complete"}},
       SweepAttemptStatus::Partial, "missing-core-to-core-schema-version"},
      {"tlb-unaccepted", SweepNestedMode::TlbAnalysis,
       make_tlb_result("complete", true, false, "checkpoint-write-failed"),
       SweepAttemptStatus::Partial, "checkpoint-write-failed"},
      {"tlb-partial", SweepNestedMode::TlbAnalysis,
       make_tlb_result("partial", false, false),
       SweepAttemptStatus::Partial, "nested-tlb-result-incomplete"},
      {"tlb-interrupted", SweepNestedMode::TlbAnalysis,
       make_tlb_result("interrupted", false, false),
       SweepAttemptStatus::Interrupted, "nested-tlb-run-interrupted"},
      {"tlb-failed", SweepNestedMode::TlbAnalysis, failed_tlb_result,
       SweepAttemptStatus::Failed, "measurement-failed"},
      {"tlb-legacy-schema4", SweepNestedMode::TlbAnalysis,
       {{"schema_version", 4}, {"mode", "analyze_tlb"}, {"status", "complete"}, {"results_complete", true}, {"run_accepted", true}},
       SweepAttemptStatus::Partial, "unsupported-tlb-schema-version"},
      {"pattern-partial", SweepNestedMode::Patterns, make_pattern_result("partial", false, "pattern loops remain"),
       SweepAttemptStatus::Partial, "pattern loops remain"},
      {"pattern-inconsistent-complete", SweepNestedMode::Patterns, make_pattern_result("complete", false),
       SweepAttemptStatus::Partial, "nested-patterns-result-incomplete"},
      {"pattern-interrupted", SweepNestedMode::Patterns, make_pattern_result("interrupted", false, "stop requested"),
       SweepAttemptStatus::Interrupted, "stop requested"},
      {"pattern-failed", SweepNestedMode::Patterns, make_pattern_result("failed", false, "allocation failed"),
       SweepAttemptStatus::Failed, "allocation failed"},
      {"pattern-malformed", SweepNestedMode::Patterns, {{"status", "complete"}}, SweepAttemptStatus::Partial,
       "missing-patterns-schema-version"},
  };

  for (const ModeCase& entry : cases) {
    SCOPED_TRACE(entry.name);
    const SweepNestedCompletion completion = classify_sweep_nested_completion(entry.mode, entry.payload);
    EXPECT_EQ(completion.status, entry.expected_status);
    EXPECT_EQ(completion.reason, entry.expected_reason);
  }
}

TEST(SweepRunnerTest, SweepCheckpointingValidatesCompleteAndStopsOnWriteFailure) {
  {
    SCOPED_TRACE("complete-checkpoints");
    const std::vector<SweepRunOutcome> outcomes = {
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
    };
    std::vector<Json> checkpoints;
    std::vector<bool> announce_flags;
    size_t executed_runs = 0;
    const SweepExecutionResult execution =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(2), Json::object(),
                           make_hooks(outcomes, checkpoints, announce_flags, executed_runs));

    ASSERT_EQ(execution.exit_code, EXIT_SUCCESS);
    EXPECT_EQ(executed_runs, 2u);
    ASSERT_EQ(checkpoints.size(), 2u);
    EXPECT_EQ(checkpoints[0]["status"], "partial");
    EXPECT_EQ(checkpoints[0]["attempted_runs"], 1u);
    EXPECT_EQ(checkpoints[0]["completed_runs"], 1u);
    EXPECT_FALSE(checkpoints[0]["conclusions_valid"]);
    EXPECT_EQ(checkpoints[1]["status"], "complete");
    EXPECT_EQ(execution.output_json["planned_runs"], 2u);
    EXPECT_EQ(execution.output_json["attempted_runs"], 2u);
    EXPECT_EQ(execution.output_json["completed_runs"], 2u);
    EXPECT_TRUE(execution.output_json["conclusions_valid"]);
    EXPECT_EQ(execution.output_json["runs"][0]["status"], "complete");
    EXPECT_EQ(execution.output_json["runs"][1]["status"], "complete");
    EXPECT_EQ(announce_flags, (std::vector<bool>{false, true}));
  }

  {
    SCOPED_TRACE("checkpoint-write-failure");
    const std::vector<SweepRunOutcome> outcomes = {
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
    };
    std::vector<Json> attempted_checkpoints;
    size_t executed_runs = 0;
    SweepExecutionHooks hooks;
    hooks.execute_run = [&](size_t run_index) {
      ++executed_runs;
      return outcomes.at(run_index);
    };
    hooks.stop_requested = []() { return false; };
    hooks.elapsed_seconds = []() { return 2.0; };
    hooks.utc_timestamp = []() { return "2026-01-01T00:00:00Z"; };
    hooks.write_checkpoint = [&](const Json& output, bool) {
      attempted_checkpoints.push_back(output);
      return attempted_checkpoints.size() == 2 ? EXIT_FAILURE : EXIT_SUCCESS;
    };

    const SweepExecutionResult execution =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(3), Json::object(), hooks);

    ASSERT_EQ(execution.exit_code, EXIT_FAILURE);
    EXPECT_EQ(executed_runs, 2u);
    ASSERT_EQ(attempted_checkpoints.size(), 2u);
    EXPECT_EQ(attempted_checkpoints[0]["attempted_runs"], 1u);
    EXPECT_EQ(attempted_checkpoints[0]["completed_runs"], 1u);
    EXPECT_EQ(execution.output_json["status"], "failed");
    EXPECT_EQ(execution.output_json["status_reason"], "checkpoint-write-failed");
    EXPECT_EQ(execution.output_json["attempted_runs"], 2u);
    EXPECT_EQ(execution.output_json["completed_runs"], 2u);
    EXPECT_FALSE(execution.output_json["conclusions_valid"]);
    EXPECT_EQ(execution.output_json["runs"].size(), 2u);
  }
}

TEST(SweepRunnerTest, TypedAndUnknownExecutorExceptionsRetainPriorEvidenceAndCheckpointOnce) {
  for (bool typed_exception : {true, false}) {
    SCOPED_TRACE(typed_exception);
    const size_t prior_runs = typed_exception ? 1 : 0;
    std::vector<SweepRunOutcome> outcomes;
    std::vector<Json> checkpoints;
    std::vector<bool> announce_flags;
    size_t executed_runs = 0;
    SweepExecutionHooks hooks = make_hooks(outcomes, checkpoints, announce_flags, executed_runs);
    hooks.execute_run = [&](size_t run_index) -> SweepRunOutcome {
      ++executed_runs;
      if (run_index < prior_runs) return {EXIT_SUCCESS, make_pattern_result("complete", true), ""};
      if (typed_exception) throw std::runtime_error("injected nested failure");
      throw 7;
    };
    SweepExecutionResult execution;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    EXPECT_NO_THROW(execution = execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(typed_exception ? 3 : 1),
                                                   Json::object(), hooks));
    const std::string error = testing::internal::GetCapturedStderr();
    const std::string output = testing::internal::GetCapturedStdout();
    ASSERT_EQ(execution.exit_code, EXIT_FAILURE);
    EXPECT_EQ(executed_runs, prior_runs + 1);
    EXPECT_EQ(checkpoints.size(), executed_runs);
    EXPECT_EQ(announce_flags, std::vector<bool>(executed_runs, false));
    EXPECT_EQ(execution.output_json["status"], "failed");
    EXPECT_EQ(execution.output_json["status_reason"], "nested-run-execution-exception");
    EXPECT_EQ(execution.output_json["planned_runs"], typed_exception ? 3u : 1u);
    EXPECT_EQ(execution.output_json["attempted_runs"], executed_runs);
    EXPECT_EQ(execution.output_json["completed_runs"], prior_runs);
    EXPECT_FALSE(execution.output_json["conclusions_valid"].get<bool>());
    ASSERT_EQ(execution.output_json["runs"].size(), executed_runs);
    if (prior_runs != 0) EXPECT_EQ(execution.output_json["runs"][0]["status"], "complete");
    const Json& failed = execution.output_json["runs"].back();
    EXPECT_EQ(failed["status"], "failed");
    EXPECT_EQ(failed["status_reason"], "nested-run-execution-exception");
    EXPECT_TRUE(failed["result"].is_null());
    EXPECT_TRUE(output.empty());
    EXPECT_EQ(error, Messages::error_prefix() +
                         Messages::error_sweep_nested_run_exception(typed_exception ? "injected nested failure" : "") +
                         "\n");
  }
}

TEST(SweepRunnerTest, PartialAndInterruptedNestedRunsStopAndPreservePriorEvidence) {
  struct IncompleteRunCase {
    const char* name;
    SweepNestedMode mode;
    std::vector<SweepRunOutcome> outcomes;
    const char* expected_status;
    const char* expected_reason;
  };
  const IncompleteRunCase cases[] = {
      {"partial-patterns",
       SweepNestedMode::Patterns,
       {{EXIT_SUCCESS, make_pattern_result("complete", true), ""},
        {EXIT_SUCCESS, make_pattern_result("partial", false, "pattern loops remain"), ""},
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""}},
       "partial",
       "pattern loops remain"},
      {"interrupted-tlb",
       SweepNestedMode::TlbAnalysis,
       {{EXIT_SUCCESS, make_tlb_result("complete", true, true, "complete"), ""},
        {EXIT_SUCCESS, make_tlb_result("interrupted", false, false), ""}},
       "interrupted",
       "nested-tlb-run-interrupted"},
  };

  for (const IncompleteRunCase& entry : cases) {
    SCOPED_TRACE(entry.name);
    std::vector<Json> checkpoints;
    std::vector<bool> announce_flags;
    size_t executed_runs = 0;
    const SweepExecutionResult execution =
        execute_sweep_plan(entry.mode, make_parameters(entry.outcomes.size()), Json::object(),
                           make_hooks(entry.outcomes, checkpoints, announce_flags, executed_runs));

    ASSERT_EQ(execution.exit_code, EXIT_SUCCESS);
    EXPECT_EQ(executed_runs, 2u);
    EXPECT_EQ(execution.output_json["status"], entry.expected_status);
    EXPECT_EQ(execution.output_json["status_reason"], entry.expected_reason);
    EXPECT_EQ(execution.output_json["planned_runs"], entry.outcomes.size());
    EXPECT_EQ(execution.output_json["attempted_runs"], 2u);
    EXPECT_EQ(execution.output_json["completed_runs"], 1u);
    EXPECT_FALSE(execution.output_json["conclusions_valid"]);
    ASSERT_EQ(execution.output_json["runs"].size(), 2u);
    EXPECT_EQ(execution.output_json["runs"][0]["status"], "complete");
    EXPECT_EQ(execution.output_json["runs"][1]["status"], entry.expected_status);
    EXPECT_EQ(execution.output_json["runs"][1]["status_reason"], entry.expected_reason);
    EXPECT_EQ(checkpoints.size(), 2u);
  }
}

TEST(SweepRunnerTest, EdgeContractsMissingHooksEmptyPlanAndIncompleteInterruptions) {
  {
    SCOPED_TRACE("missing-execute-run-hook");
    SweepExecutionHooks hooks;
    hooks.utc_timestamp = []() { return "2026-01-01T00:00:00Z"; };
    hooks.elapsed_seconds = []() { return 0.1; };
    hooks.write_checkpoint = [](const Json&, bool) { return EXIT_SUCCESS; };
    const SweepExecutionResult res =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(1), {{"configuration", "not-an-object"}}, hooks);
    EXPECT_EQ(res.exit_code, EXIT_FAILURE);
    EXPECT_EQ(res.output_json["status"], "failed");
    EXPECT_EQ(res.output_json["status_reason"], "missing-sweep-run-executor");
    EXPECT_EQ(res.output_json["configuration"]["sweep_schema_version"], Constants::SWEEP_JSON_SCHEMA_VERSION);
  }

  {
    SCOPED_TRACE("empty-plan-succeeds-and-fails-on-checkpoint");
    std::vector<Json> checkpoints;
    std::vector<bool> announce;
    size_t executed = 0;
    auto ok_hooks = make_hooks({}, checkpoints, announce, executed);
    const SweepExecutionResult ok_res =
        execute_sweep_plan(SweepNestedMode::Patterns, {}, Json::object(), ok_hooks);
    EXPECT_EQ(ok_res.exit_code, EXIT_SUCCESS);
    EXPECT_EQ(ok_res.output_json["status"], "complete");
    EXPECT_EQ(checkpoints.size(), 1u);

    ok_hooks.write_checkpoint = [](const Json&, bool) { return EXIT_FAILURE; };
    const SweepExecutionResult fail_res =
        execute_sweep_plan(SweepNestedMode::Patterns, {}, Json::object(), ok_hooks);
    EXPECT_EQ(fail_res.exit_code, EXIT_FAILURE);
  }

  {
    SCOPED_TRACE("pre-run-stop-with-checkpoint-failure");
    std::vector<Json> checkpoints;
    std::vector<bool> announce;
    size_t executed = 0;
    const std::vector<SweepRunOutcome> outcomes = {{EXIT_SUCCESS, make_pattern_result("complete", true), ""}};
    auto hooks = make_hooks(outcomes, checkpoints, announce, executed);
    hooks.stop_requested = []() { return true; };
    hooks.write_checkpoint = [](const Json&, bool) { return EXIT_FAILURE; };
    const SweepExecutionResult res =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(1), Json::object(), hooks);
    EXPECT_EQ(res.exit_code, EXIT_FAILURE);
    EXPECT_EQ(executed, 0u);
  }

  {
    SCOPED_TRACE("interrupted-after-partial-run");
    std::vector<Json> checkpoints;
    std::vector<bool> announce;
    size_t executed = 0;
    const std::vector<SweepRunOutcome> outcomes = {{EXIT_SUCCESS, make_pattern_result("partial", false, "partial-loops"), ""}};
    auto hooks = make_hooks(outcomes, checkpoints, announce, executed);
    bool stop = false;
    hooks.stop_requested = [&]() { return stop; };
    auto orig_exec = hooks.execute_run;
    hooks.execute_run = [&](size_t idx) {
      stop = true;
      return orig_exec(idx);
    };
    const SweepExecutionResult res =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(2), Json::object(), hooks);
    EXPECT_EQ(res.exit_code, EXIT_SUCCESS);
    EXPECT_EQ(res.output_json["status"], "interrupted");
    EXPECT_EQ(res.output_json["status_reason"], "interruption-requested-after-incomplete-run");
  }

  {
    SCOPED_TRACE("zero-exit-failed-json-and-empty-failure-fallbacks");
    std::vector<Json> checkpoints;
    std::vector<bool> announce;
    size_t executed = 0;
    const std::vector<SweepRunOutcome> zero_fail_outcomes = {
        {EXIT_SUCCESS, make_pattern_result("failed", false, "nested-fail"), ""}};
    auto hooks = make_hooks(zero_fail_outcomes, checkpoints, announce, executed);
    const SweepExecutionResult res_zero_fail =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(1), Json::object(), hooks);
    EXPECT_EQ(res_zero_fail.exit_code, EXIT_FAILURE);
    EXPECT_EQ(res_zero_fail.output_json["status"], "failed");
    EXPECT_EQ(res_zero_fail.output_json["status_reason"], "nested-fail");

    const std::vector<SweepRunOutcome> empty_fail_outcomes = {{EXIT_FAILURE, Json::object(), ""}};
    hooks = make_hooks(empty_fail_outcomes, checkpoints, announce, executed);
    const SweepExecutionResult res_empty_fail =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(1), Json::object(), hooks);
    EXPECT_EQ(res_empty_fail.exit_code, EXIT_FAILURE);
    EXPECT_EQ(res_empty_fail.output_json["status_reason"], "nested-run-execution-failed");

    const std::vector<SweepRunOutcome> preinit_outcomes = {SweepRunOutcome{EXIT_SUCCESS, Json::object(), "", true}};
    hooks = make_hooks(preinit_outcomes, checkpoints, announce, executed);
    const SweepExecutionResult res_preinit_int =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(1), Json::object(), hooks);
    EXPECT_EQ(res_preinit_int.exit_code, EXIT_SUCCESS);
    EXPECT_EQ(res_preinit_int.output_json["status"], "interrupted");
    EXPECT_EQ(res_preinit_int.output_json["status_reason"], "nested-run-interrupted");
  }
}

TEST(SweepRunnerTest, FailureClassificationRetainsPayloadAndHonorsExplicitReason) {
  const Json diagnostic = {{"diagnostic", "runner failed after setup"}};
  struct FailureCase {
    const char* name;
    SweepNestedMode mode;
    Json payload;
    const char* override_reason;
    const char* expected_reason;
    bool prior_success;
  };
  for (const FailureCase& entry :
       {FailureCase{"override", SweepNestedMode::Patterns, diagnostic, "simulated-execution-failure",
                    "simulated-execution-failure", true},
        FailureCase{"classifier", SweepNestedMode::Patterns, diagnostic, "", "missing-patterns-schema-version", false},
        FailureCase{"mode reason", SweepNestedMode::Patterns,
                    make_pattern_result("failed", false, "pattern allocation failed"), "", "pattern allocation failed",
                    false},
        FailureCase{"TLB failed", SweepNestedMode::TlbAnalysis,
                    make_tlb_result("failed", false, false, "measurement-failed"), "",
                    "measurement-failed", false},
        FailureCase{"empty", SweepNestedMode::Patterns, Json::object(), "simulated-execution-failure",
                    "simulated-execution-failure", false}}) {
    SCOPED_TRACE(entry.name);
    std::vector<SweepRunOutcome> outcomes;
    if (entry.prior_success) outcomes.push_back({EXIT_SUCCESS, make_pattern_result("complete", true), ""});
    outcomes.push_back({EXIT_FAILURE, entry.payload, entry.override_reason});
    std::vector<Json> checkpoints;
    std::vector<bool> announce_flags;
    size_t executed_runs = 0;
    const SweepExecutionResult execution =
        execute_sweep_plan(entry.mode, make_parameters(outcomes.size()), Json::object(),
                           make_hooks(outcomes, checkpoints, announce_flags, executed_runs));
    ASSERT_EQ(execution.exit_code, EXIT_FAILURE);
    EXPECT_EQ(execution.output_json["status"], "failed");
    EXPECT_EQ(execution.output_json["attempted_runs"], outcomes.size());
    EXPECT_EQ(execution.output_json["completed_runs"], entry.prior_success ? 1u : 0u);
    EXPECT_FALSE(execution.output_json["conclusions_valid"]);
    ASSERT_EQ(execution.output_json["runs"].size(), outcomes.size());
    const Json& failed = execution.output_json["runs"].back();
    EXPECT_EQ(failed["status"], "failed");
    EXPECT_EQ(failed["status_reason"], entry.expected_reason);
    EXPECT_EQ(failed["result"], entry.payload.empty() ? Json(nullptr) : entry.payload);
    if (entry.prior_success) EXPECT_EQ(execution.output_json["runs"][0]["status"], "complete");
    EXPECT_EQ(checkpoints.size(), outcomes.size());
  }
}

TEST(SweepRunnerTest, InterruptionBeforeOrAfterFirstRunPreservesCompletedEvidence) {
  for (bool before_first : {true, false}) {
    SCOPED_TRACE(before_first);
    const std::vector<SweepRunOutcome> outcomes = {
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
        {EXIT_SUCCESS, make_pattern_result("complete", true), ""},
    };
    std::vector<Json> checkpoints;
    std::vector<bool> announce_flags;
    size_t executed_runs = 0;
    size_t stop_checks = 0;
    SweepExecutionHooks hooks = make_hooks(outcomes, checkpoints, announce_flags, executed_runs);
    hooks.stop_requested = [&]() { return ++stop_checks >= (before_first ? 1u : 2u); };
    const SweepExecutionResult execution =
        execute_sweep_plan(SweepNestedMode::Patterns, make_parameters(2), Json::object(), hooks);
    ASSERT_EQ(execution.exit_code, EXIT_SUCCESS);
    EXPECT_EQ(executed_runs, before_first ? 0u : 1u);
    EXPECT_EQ(execution.output_json["status"], "interrupted");
    EXPECT_EQ(execution.output_json["status_reason"],
              before_first ? "interruption-requested-before-run" : "interruption-requested-after-complete-run");
    EXPECT_EQ(execution.output_json["planned_runs"], 2u);
    EXPECT_EQ(execution.output_json["attempted_runs"], executed_runs);
    EXPECT_EQ(execution.output_json["completed_runs"], executed_runs);
    EXPECT_FALSE(execution.output_json["conclusions_valid"]);
    ASSERT_EQ(execution.output_json["runs"].size(), executed_runs);
    if (!before_first) EXPECT_EQ(execution.output_json["runs"][0]["status"], "complete");
    ASSERT_EQ(checkpoints.size(), 1u);
    ASSERT_EQ(announce_flags.size(), 1u);
    EXPECT_TRUE(announce_flags[0]);
  }
}

TEST(SweepRunnerTest, LlmMemoryNestedCompletionAndPreInitOutcomesPreserveSchemaAndReason) {
  auto make_llm_result = [](const std::string& status, bool results_complete, bool run_accepted,
                            const std::string& reason = "") {
    return Json{
        {"schema_version", Constants::LLM_JSON_SCHEMA_VERSION},
        {"mode", Constants::LLM_JSON_MODE_NAME},
        {"status", status},
        {"reason_code", reason},
        {"results_complete", results_complete},
        {"run_accepted", run_accepted},
        {"measurements", Json::array({{{"measurement_id", 0}, {"status", "measured"}}})},
    };
  };

  Json complete = make_llm_result("complete", true, true, "complete");
  Json interrupted = make_llm_result("interrupted", false, false, "interruption-requested");
  Json interrupted_no_reason = make_llm_result("interrupted", false, false);
  Json unsupported = make_llm_result("unsupported", false, false, "metal-device-unavailable");
  Json unsupported_no_reason = make_llm_result("unsupported", false, false);
  Json failed = make_llm_result("failed", false, false, "checksum-mismatch");
  Json failed_no_reason = make_llm_result("failed", false, false);
  Json partial = make_llm_result("partial", false, false, "partial-results");
  Json accepted_false = make_llm_result("complete", true, false, "checkpoint-write-failed");
  Json empty_measurements = complete;
  empty_measurements["measurements"] = Json::array();
  Json unmeasured_row = complete;
  unmeasured_row["measurements"][0]["status"] = "invalid";
  Json wrong_schema = complete;
  wrong_schema["schema_version"] = 1;
  Json bool_schema = complete;
  bool_schema["schema_version"] = true;
  Json wrong_mode = complete;
  wrong_mode["mode"] = "patterns";
  Json missing_schema = complete;
  missing_schema.erase("schema_version");

  struct Case {
    const char* name;
    Json payload;
    SweepAttemptStatus expected_status;
    const char* expected_reason;
  };
  const std::vector<Case> cases = {
      {"complete schema 2", complete, SweepAttemptStatus::Complete, ""},
      {"interrupted with reason", interrupted, SweepAttemptStatus::Interrupted, "interruption-requested"},
      {"interrupted without reason", interrupted_no_reason, SweepAttemptStatus::Interrupted,
       "nested-llm-run-interrupted"},
      {"unsupported with reason", unsupported, SweepAttemptStatus::Failed, "metal-device-unavailable"},
      {"unsupported without reason", unsupported_no_reason, SweepAttemptStatus::Failed, "nested-llm-run-unsupported"},
      {"failed with reason", failed, SweepAttemptStatus::Failed, "checksum-mismatch"},
      {"failed without reason", failed_no_reason, SweepAttemptStatus::Failed, "nested-llm-run-failed"},
      {"partial with reason", partial, SweepAttemptStatus::Partial, "partial-results"},
      {"run_accepted false", accepted_false, SweepAttemptStatus::Partial, "checkpoint-write-failed"},
      {"empty measurements", empty_measurements, SweepAttemptStatus::Partial, "invalid-llm-schema-contract"},
      {"unmeasured row", unmeasured_row, SweepAttemptStatus::Partial, "invalid-llm-schema-contract"},
      {"wrong schema", wrong_schema, SweepAttemptStatus::Partial, "unsupported-llm-schema-version"},
      {"bool schema", bool_schema, SweepAttemptStatus::Partial, "unsupported-llm-schema-version"},
      {"wrong mode", wrong_mode, SweepAttemptStatus::Partial, "invalid-llm-schema-contract"},
      {"missing schema", missing_schema, SweepAttemptStatus::Partial, "missing-llm-schema-version"},
  };

  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    const SweepNestedCompletion completion =
        classify_sweep_nested_completion(SweepNestedMode::LlmMemory, test_case.payload);
    EXPECT_EQ(completion.status, test_case.expected_status);
    EXPECT_EQ(completion.reason, test_case.expected_reason);
  }

  struct LlmSecondRunCase {
    const char* name;
    SweepRunOutcome second_outcome;
    int expected_exit_code;
    const char* expected_status;
    const char* expected_reason;
    bool expect_null_result;
  };
  const LlmSecondRunCase sweep_cases[] = {
      {"unsupported-nested", {EXIT_FAILURE, unsupported, ""}, EXIT_FAILURE, "failed", "metal-device-unavailable",
       false},
      {"preinit-budget-exceeded", {EXIT_FAILURE, Json::object(), "memory-budget-exceeded", false}, EXIT_FAILURE,
       "failed", "memory-budget-exceeded", true},
      {"preinit-interrupted-success", {EXIT_SUCCESS, Json::object(), "preparation-interrupted", true}, EXIT_SUCCESS,
       "interrupted", "preparation-interrupted", true},
      {"preinit-interrupted-failure", {EXIT_FAILURE, Json::object(), "preparation-interrupted", true}, EXIT_FAILURE,
       "failed", "preparation-interrupted", true},
  };

  for (const LlmSecondRunCase& entry : sweep_cases) {
    SCOPED_TRACE(entry.name);
    std::vector<Json> checkpoints;
    std::vector<bool> announce_flags;
    size_t executed_runs = 0;
    const std::vector<SweepRunOutcome> outcomes = {{EXIT_SUCCESS, complete, "", false}, entry.second_outcome};
    const SweepExecutionResult execution =
        execute_sweep_plan(SweepNestedMode::LlmMemory, make_parameters(2), Json::object(),
                           make_hooks(outcomes, checkpoints, announce_flags, executed_runs));
    EXPECT_EQ(execution.exit_code, entry.expected_exit_code);
    EXPECT_EQ(execution.output_json["status"], entry.expected_status);
    EXPECT_EQ(execution.output_json["status_reason"], entry.expected_reason);
    EXPECT_EQ(execution.output_json["attempted_runs"], 2u);
    EXPECT_EQ(execution.output_json["completed_runs"], 1u);
    EXPECT_FALSE(execution.output_json["conclusions_valid"].get<bool>());
    EXPECT_EQ(execution.output_json["runs"][0]["status"], "complete");
    EXPECT_EQ(execution.output_json["runs"][1]["status"], entry.expected_status);
    EXPECT_EQ(execution.output_json["runs"][1]["status_reason"], entry.expected_reason);
    EXPECT_EQ(execution.output_json["runs"][1]["result"].is_null(), entry.expect_null_result);
  }
}
