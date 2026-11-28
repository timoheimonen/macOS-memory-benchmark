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
 * @file sweep_runner.cpp
 * @brief Multi-configuration benchmark sweep runner implementation.
 */

#include "core/sweep/sweep_runner.h"

#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "core/config/constants.h"
#include "core/config/version.h"
#include "output/console/messages/messages_api.h"
#include "output/json/json_output/json_output_api.h"
#include "third_party/nlohmann/json.hpp"
#include "utils/json_utils.h"

namespace {

constexpr const char* SWEEP_NESTED_RUN_EXCEPTION_REASON =
    "nested-run-execution-exception";

void report_sweep_nested_run_exception(const std::string& details) noexcept {
  try {
    std::cerr << Messages::error_prefix()
              << Messages::error_sweep_nested_run_exception(details) << '\n';
  } catch (...) {
    // A secondary diagnostic failure must not escape the coordinator.
  }
}

std::string optional_string(const nlohmann::ordered_json& object, const char* key) {
  if (!object.is_object() || !object.contains(key) || !object[key].is_string()) {
    return "";
  }
  return object[key].get<std::string>();
}

size_t completed_run_count(const nlohmann::ordered_json& runs_json) {
  size_t completed_runs = 0;
  if (!runs_json.is_array()) {
    return completed_runs;
  }
  for (const nlohmann::ordered_json& run_json : runs_json) {
    if (optional_string(run_json, "status") == "complete") {
      ++completed_runs;
    }
  }
  return completed_runs;
}

void update_sweep_output(nlohmann::ordered_json& output_json, const nlohmann::ordered_json& runs_json,
                         const std::string& status, const std::string& status_reason, size_t planned_runs,
                         double elapsed_sec, const std::string& timestamp) {
  const size_t completed_runs = completed_run_count(runs_json);
  output_json["status"] = status;
  output_json["status_reason"] =
      status_reason.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(status_reason);
  output_json["planned_runs"] = planned_runs;
  output_json["attempted_runs"] = runs_json.is_array() ? runs_json.size() : 0;
  output_json["completed_runs"] = completed_runs;
  output_json["conclusions_valid"] = status == "complete" && completed_runs == planned_runs;
  output_json["runs"] = runs_json;
  output_json[JsonKeys::EXECUTION_TIME_SEC] = elapsed_sec;
  output_json[JsonKeys::TIMESTAMP] = timestamp;
  output_json[JsonKeys::VERSION] = SOFTVERSION;
}

SweepNestedCompletion classify_tlb_completion(const nlohmann::ordered_json& result_json) {
  if (!result_json.is_object() || !result_json.contains("schema_version") ||
      !result_json.contains("mode")) {
    return {SweepAttemptStatus::Partial, "missing-tlb-schema-version"};
  }
  const nlohmann::ordered_json& schema_version = result_json["schema_version"];
  if (!schema_version.is_number_integer() || schema_version.is_boolean() ||
      schema_version != 5) {
    return {SweepAttemptStatus::Partial, "unsupported-tlb-schema-version"};
  }
  const bool has_mode = result_json["mode"].is_string() &&
                        result_json["mode"] == Constants::TLB_ANALYSIS_JSON_MODE_NAME;
  const bool has_status =
      result_json.contains("status") && result_json["status"].is_string();
  const bool has_results_complete =
      result_json.contains("results_complete") &&
      result_json["results_complete"].is_boolean();
  const bool has_run_accepted = result_json.contains("run_accepted") &&
                                result_json["run_accepted"].is_boolean();
  if (!has_mode || !has_status || !has_results_complete || !has_run_accepted) {
    return {SweepAttemptStatus::Partial, "invalid-tlb-schema-contract"};
  }

  const std::string status = optional_string(result_json, "status");
  const std::string reason = optional_string(result_json, "reason_code");
  if (status == "complete" &&
      result_json["results_complete"].get<bool>() &&
      result_json["run_accepted"].get<bool>()) {
    return {SweepAttemptStatus::Complete, ""};
  }
  if (status == "interrupted") {
    return {SweepAttemptStatus::Interrupted,
            reason.empty() ? "nested-tlb-run-interrupted" : reason};
  }
  if (status == "unsupported") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-tlb-run-unsupported" : reason};
  }
  if (status == "failed") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-tlb-run-failed" : reason};
  }
  return {SweepAttemptStatus::Partial,
          reason.empty() ? "nested-tlb-result-incomplete" : reason};
}

SweepNestedCompletion classify_core_to_core_completion(const nlohmann::ordered_json& result_json) {
  if (!result_json.is_object() || !result_json.contains("schema_version") ||
      !result_json.contains("mode")) {
    return {SweepAttemptStatus::Partial, "missing-core-to-core-schema-version"};
  }
  const nlohmann::ordered_json& schema_version = result_json["schema_version"];
  if (!schema_version.is_number_integer() || schema_version.is_boolean() ||
      schema_version != Constants::CORE_TO_CORE_JSON_SCHEMA_VERSION) {
    return {SweepAttemptStatus::Partial, "unsupported-core-to-core-schema-version"};
  }
  const bool has_mode = result_json["mode"].is_string() &&
                        result_json["mode"] == Constants::CORE_TO_CORE_JSON_MODE_NAME;
  const bool has_status =
      result_json.contains("status") && result_json["status"].is_string();
  const bool has_results_complete =
      result_json.contains("results_complete") &&
      result_json["results_complete"].is_boolean();
  const bool has_run_accepted = result_json.contains("run_accepted") &&
                                result_json["run_accepted"].is_boolean();
  if (!has_mode || !has_status || !has_results_complete || !has_run_accepted) {
    return {SweepAttemptStatus::Partial, "invalid-core-to-core-schema-contract"};
  }

  const std::string status = optional_string(result_json, "status");
  const std::string reason = optional_string(result_json, "reason_code");
  if (status == "complete" &&
      result_json["results_complete"].get<bool>() &&
      result_json["run_accepted"].get<bool>()) {
    return {SweepAttemptStatus::Complete, ""};
  }
  if (status == "interrupted") {
    return {SweepAttemptStatus::Interrupted,
            reason.empty() ? "nested-core-to-core-run-interrupted" : reason};
  }
  if (status == "unsupported") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-core-to-core-run-unsupported" : reason};
  }
  if (status == "failed") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-core-to-core-run-failed" : reason};
  }
  return {SweepAttemptStatus::Partial,
          reason.empty() ? "nested-core-to-core-result-incomplete" : reason};
}

SweepNestedCompletion classify_pattern_completion(const nlohmann::ordered_json& result_json) {
  if (!result_json.is_object() || !result_json.contains("schema_version") ||
      !result_json.contains("mode")) {
    return {SweepAttemptStatus::Partial, "missing-patterns-schema-version"};
  }
  const nlohmann::ordered_json& schema_version = result_json["schema_version"];
  if (!schema_version.is_number_integer() || schema_version.is_boolean() ||
      schema_version != 1) {
    return {SweepAttemptStatus::Partial, "unsupported-patterns-schema-version"};
  }
  const bool has_mode = result_json["mode"].is_string() &&
                        result_json["mode"] == Constants::PATTERNS_JSON_MODE_NAME;
  const bool has_status =
      result_json.contains("status") && result_json["status"].is_string();
  const bool has_results_complete =
      result_json.contains("results_complete") &&
      result_json["results_complete"].is_boolean();
  const bool has_run_accepted = result_json.contains("run_accepted") &&
                                result_json["run_accepted"].is_boolean();
  if (!has_mode || !has_status || !has_results_complete || !has_run_accepted) {
    return {SweepAttemptStatus::Partial, "invalid-patterns-schema-contract"};
  }

  const std::string status = optional_string(result_json, "status");
  const std::string reason = optional_string(result_json, "reason_code");
  if (status == "complete" &&
      result_json["results_complete"].get<bool>() &&
      result_json["run_accepted"].get<bool>()) {
    if (!result_json.contains("measurements") ||
        !result_json["measurements"].is_array() ||
        result_json["measurements"].empty()) {
      return {SweepAttemptStatus::Partial, "invalid-patterns-schema-contract"};
    }
    for (const auto& measurement : result_json["measurements"]) {
      if (!measurement.is_object() || !measurement.contains("status") ||
          !measurement["status"].is_string() ||
          measurement["status"] != "measured") {
        return {SweepAttemptStatus::Partial, "invalid-patterns-schema-contract"};
      }
    }
    return {SweepAttemptStatus::Complete, ""};
  }
  if (status == "interrupted") {
    return {SweepAttemptStatus::Interrupted,
            reason.empty() ? "nested-patterns-run-interrupted" : reason};
  }
  if (status == "unsupported") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-patterns-run-unsupported" : reason};
  }
  if (status == "failed") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-patterns-run-failed" : reason};
  }
  return {SweepAttemptStatus::Partial,
          reason.empty() ? "nested-patterns-result-incomplete" : reason};
}

/**
 * Classify nested LLM schema-2 completion from the authoritative API contract.
 *
 * Requires `mode == "llm_memory"`, integer `schema_version == 2`, typed
 * completion/acceptance booleans, and all planned measurements in `"measured"`
 * state before returning `SweepAttemptStatus::Complete`. Unsupported, failed,
 * interrupted, and partial runs retain their stable `reason_code`.
 */
SweepNestedCompletion classify_llm_memory_completion(const nlohmann::ordered_json& result_json) {
  if (!result_json.is_object() || !result_json.contains("schema_version") ||
      !result_json.contains("mode")) {
    return {SweepAttemptStatus::Partial, "missing-llm-schema-version"};
  }
  const nlohmann::ordered_json& schema_version = result_json["schema_version"];
  if (!schema_version.is_number_integer() || schema_version.is_boolean() ||
      schema_version != Constants::LLM_JSON_SCHEMA_VERSION) {
    return {SweepAttemptStatus::Partial, "unsupported-llm-schema-version"};
  }
  const bool has_mode = result_json["mode"].is_string() &&
                        result_json["mode"] == Constants::LLM_JSON_MODE_NAME;
  const bool has_status =
      result_json.contains("status") && result_json["status"].is_string();
  const bool has_results_complete =
      result_json.contains("results_complete") &&
      result_json["results_complete"].is_boolean();
  const bool has_run_accepted = result_json.contains("run_accepted") &&
                                result_json["run_accepted"].is_boolean();
  if (!has_mode || !has_status || !has_results_complete || !has_run_accepted) {
    return {SweepAttemptStatus::Partial, "invalid-llm-schema-contract"};
  }

  const std::string status = optional_string(result_json, "status");
  const std::string reason = optional_string(result_json, "reason_code");
  if (status == "complete" &&
      result_json["results_complete"].get<bool>() &&
      result_json["run_accepted"].get<bool>()) {
    if (!result_json.contains("measurements") ||
        !result_json["measurements"].is_array() ||
        result_json["measurements"].empty()) {
      return {SweepAttemptStatus::Partial, "invalid-llm-schema-contract"};
    }
    for (const auto& measurement : result_json["measurements"]) {
      if (!measurement.is_object() || !measurement.contains("status") ||
          !measurement["status"].is_string() ||
          measurement["status"] != "measured") {
        return {SweepAttemptStatus::Partial, "invalid-llm-schema-contract"};
      }
    }
    return {SweepAttemptStatus::Complete, ""};
  }
  if (status == "interrupted") {
    return {SweepAttemptStatus::Interrupted,
            reason.empty() ? "nested-llm-run-interrupted" : reason};
  }
  if (status == "unsupported") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-llm-run-unsupported" : reason};
  }
  if (status == "failed") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-llm-run-failed" : reason};
  }
  return {SweepAttemptStatus::Partial,
          reason.empty() ? "nested-llm-result-incomplete" : reason};
}

SweepNestedCompletion classify_cpu_bandwidth_completion(const nlohmann::ordered_json& result_json) {
  if (!result_json.is_object() || !result_json.contains("schema_version") ||
      !result_json.contains("mode")) {
    return {SweepAttemptStatus::Partial, "missing-cpu-bandwidth-schema-version"};
  }
  const nlohmann::ordered_json& schema_version = result_json["schema_version"];
  if (!schema_version.is_number_integer() || schema_version.is_boolean() ||
      schema_version != 1) {
    return {SweepAttemptStatus::Partial, "unsupported-cpu-bandwidth-schema-version"};
  }
  const bool has_mode = result_json["mode"].is_string() &&
                        result_json["mode"] == "cpu_bandwidth";
  const bool has_status =
      result_json.contains("status") && result_json["status"].is_string();
  const bool has_results_complete =
      result_json.contains("results_complete") &&
      result_json["results_complete"].is_boolean();
  const bool has_run_accepted = result_json.contains("run_accepted") &&
                                result_json["run_accepted"].is_boolean();
  if (!has_mode || !has_status || !has_results_complete || !has_run_accepted) {
    return {SweepAttemptStatus::Partial, "invalid-cpu-bandwidth-schema-contract"};
  }

  const std::string status = optional_string(result_json, "status");
  const std::string reason = optional_string(result_json, "reason_code");
  if (status == "complete" &&
      result_json["results_complete"].get<bool>() &&
      result_json["run_accepted"].get<bool>()) {
    if (!result_json.contains("measurements") ||
        !result_json["measurements"].is_array() ||
        result_json["measurements"].empty()) {
      return {SweepAttemptStatus::Partial, "invalid-cpu-bandwidth-schema-contract"};
    }
    for (const auto& measurement : result_json["measurements"]) {
      if (!measurement.is_object() || !measurement.contains("status") ||
          !measurement["status"].is_string() ||
          measurement["status"] != "measured") {
        return {SweepAttemptStatus::Partial, "invalid-cpu-bandwidth-schema-contract"};
      }
    }
    return {SweepAttemptStatus::Complete, ""};
  }
  if (status == "interrupted") {
    return {SweepAttemptStatus::Interrupted,
            reason.empty() ? "nested-cpu-bandwidth-run-interrupted" : reason};
  }
  if (status == "unsupported") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-cpu-bandwidth-run-unsupported" : reason};
  }
  if (status == "failed") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-cpu-bandwidth-run-failed" : reason};
  }
  return {SweepAttemptStatus::Partial,
          reason.empty() ? "nested-cpu-bandwidth-result-incomplete" : reason};
}

SweepNestedCompletion classify_cpu_latency_completion(const nlohmann::ordered_json& result_json) {
  if (!result_json.is_object() || !result_json.contains("schema_version") ||
      !result_json.contains("mode")) {
    return {SweepAttemptStatus::Partial, "missing-cpu-latency-schema-version"};
  }
  const nlohmann::ordered_json& schema_version = result_json["schema_version"];
  if (!schema_version.is_number_integer() || schema_version.is_boolean() ||
      schema_version != 1) {
    return {SweepAttemptStatus::Partial, "unsupported-cpu-latency-schema-version"};
  }
  const bool has_mode = result_json["mode"].is_string() &&
                        result_json["mode"] == "cpu_latency";
  const bool has_status =
      result_json.contains("status") && result_json["status"].is_string();
  const bool has_results_complete =
      result_json.contains("results_complete") &&
      result_json["results_complete"].is_boolean();
  const bool has_run_accepted = result_json.contains("run_accepted") &&
                                result_json["run_accepted"].is_boolean();
  if (!has_mode || !has_status || !has_results_complete || !has_run_accepted) {
    return {SweepAttemptStatus::Partial, "invalid-cpu-latency-schema-contract"};
  }

  const std::string status = optional_string(result_json, "status");
  const std::string reason = optional_string(result_json, "reason_code");
  if (status == "complete" &&
      result_json["results_complete"].get<bool>() &&
      result_json["run_accepted"].get<bool>()) {
    if (!result_json.contains("measurements") ||
        !result_json["measurements"].is_array() ||
        result_json["measurements"].empty()) {
      return {SweepAttemptStatus::Partial, "invalid-cpu-latency-schema-contract"};
    }
    for (const auto& measurement : result_json["measurements"]) {
      if (!measurement.is_object() || !measurement.contains("status") ||
          !measurement["status"].is_string() ||
          measurement["status"] != "measured") {
        return {SweepAttemptStatus::Partial, "invalid-cpu-latency-schema-contract"};
      }
    }
    return {SweepAttemptStatus::Complete, ""};
  }
  if (status == "interrupted") {
    return {SweepAttemptStatus::Interrupted,
            reason.empty() ? "nested-cpu-latency-run-interrupted" : reason};
  }
  if (status == "unsupported") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-cpu-latency-run-unsupported" : reason};
  }
  if (status == "failed") {
    return {SweepAttemptStatus::Failed,
            reason.empty() ? "nested-cpu-latency-run-failed" : reason};
  }
  return {SweepAttemptStatus::Partial,
          reason.empty() ? "nested-cpu-latency-result-incomplete" : reason};
}

const char* sweep_attempt_status_to_string(SweepAttemptStatus status) {
  switch (status) {
    case SweepAttemptStatus::Complete:
      return "complete";
    case SweepAttemptStatus::Partial:
      return "partial";
    case SweepAttemptStatus::Interrupted:
      return "interrupted";
    case SweepAttemptStatus::Failed:
      return "failed";
  }
  return "failed";
}

}  // namespace

SweepNestedCompletion classify_sweep_nested_completion(SweepNestedMode mode,
                                                       const nlohmann::ordered_json& result_json) {
  switch (mode) {
    case SweepNestedMode::Patterns:
      return classify_pattern_completion(result_json);
    case SweepNestedMode::TlbAnalysis:
      return classify_tlb_completion(result_json);
    case SweepNestedMode::CoreToCore:
      return classify_core_to_core_completion(result_json);
    case SweepNestedMode::LlmMemory:
      return classify_llm_memory_completion(result_json);
    case SweepNestedMode::CpuBandwidth:
      return classify_cpu_bandwidth_completion(result_json);
    case SweepNestedMode::CpuLatency:
      return classify_cpu_latency_completion(result_json);
  }
  return {SweepAttemptStatus::Failed, "unknown-sweep-nested-mode"};
}

SweepExecutionResult execute_sweep_plan(SweepNestedMode mode, const std::vector<nlohmann::ordered_json>& run_parameters,
                                        nlohmann::ordered_json initial_output, const SweepExecutionHooks& hooks) {
  SweepExecutionResult execution;
  execution.output_json = std::move(initial_output);
  // General, core-to-core, and LLM sweep producers converge here before the
  // first checkpoint, so every persisted envelope has the same schema authority.
  nlohmann::ordered_json& configuration = execution.output_json[JsonKeys::CONFIGURATION];
  if (!configuration.is_object()) {
    configuration = nlohmann::ordered_json::object();
  }
  configuration["sweep_schema_version"] = Constants::SWEEP_JSON_SCHEMA_VERSION;
  nlohmann::ordered_json runs_json = nlohmann::ordered_json::array();

  const auto elapsed_seconds = [&hooks]() { return hooks.elapsed_seconds ? hooks.elapsed_seconds() : 0.0; };
  const auto utc_timestamp = [&hooks]() {
    return hooks.utc_timestamp ? hooks.utc_timestamp() : build_utc_timestamp();
  };
  const auto stop_requested = [&hooks]() { return hooks.stop_requested && hooks.stop_requested(); };
  const auto write_checkpoint = [&hooks](const nlohmann::ordered_json& output, bool announce_success) {
    if (!hooks.write_checkpoint) {
      return EXIT_FAILURE;
    }
    return hooks.write_checkpoint(output, announce_success);
  };
  const auto checkpoint = [&](const std::string& status, const std::string& reason, bool announce_success) {
    update_sweep_output(execution.output_json, runs_json, status, reason, run_parameters.size(), elapsed_seconds(),
                        utc_timestamp());
    return write_checkpoint(execution.output_json, announce_success);
  };

  if (!hooks.execute_run) {
    update_sweep_output(execution.output_json, runs_json, "failed", "missing-sweep-run-executor", run_parameters.size(),
                        elapsed_seconds(), utc_timestamp());
    execution.exit_code = EXIT_FAILURE;
    return execution;
  }

  if (run_parameters.empty()) {
    if (checkpoint("complete", "", true) != EXIT_SUCCESS) {
      update_sweep_output(execution.output_json, runs_json, "failed", "checkpoint-write-failed", 0, elapsed_seconds(),
                          utc_timestamp());
      execution.exit_code = EXIT_FAILURE;
      return execution;
    }
    execution.exit_code = EXIT_SUCCESS;
    return execution;
  }

  for (size_t run_index = 0; run_index < run_parameters.size(); ++run_index) {
    if (stop_requested()) {
      if (checkpoint("interrupted", "interruption-requested-before-run", true) != EXIT_SUCCESS) {
        update_sweep_output(execution.output_json, runs_json, "failed", "checkpoint-write-failed",
                            run_parameters.size(), elapsed_seconds(), utc_timestamp());
        execution.exit_code = EXIT_FAILURE;
        return execution;
      }
      execution.exit_code = EXIT_SUCCESS;
      return execution;
    }

    SweepRunOutcome outcome;
    try {
      outcome = hooks.execute_run(run_index);
    } catch (const std::exception& error) {
      report_sweep_nested_run_exception(error.what());
      outcome.failure_reason = SWEEP_NESTED_RUN_EXCEPTION_REASON;
    } catch (...) {
      report_sweep_nested_run_exception("");
      outcome.failure_reason = SWEEP_NESTED_RUN_EXCEPTION_REASON;
    }
    SweepNestedCompletion completion;
    if (outcome.interrupted && outcome.exit_code == EXIT_SUCCESS && outcome.result_json.empty()) {
      completion.status = SweepAttemptStatus::Interrupted;
      completion.reason = outcome.failure_reason.empty() ? "nested-run-interrupted" : outcome.failure_reason;
    } else if (!outcome.result_json.empty() || outcome.exit_code == EXIT_SUCCESS) {
      completion = classify_sweep_nested_completion(mode, outcome.result_json);
    } else {
      completion.status = SweepAttemptStatus::Failed;
      completion.reason = outcome.failure_reason.empty() ? "nested-run-execution-failed" : outcome.failure_reason;
    }
    if (outcome.exit_code != EXIT_SUCCESS) {
      completion.status = SweepAttemptStatus::Failed;
      if (!outcome.failure_reason.empty()) {
        completion.reason = outcome.failure_reason;
      }
    }

    nlohmann::ordered_json run_json;
    run_json["index"] = run_index;
    run_json["parameters"] = run_parameters[run_index];
    run_json["status"] = sweep_attempt_status_to_string(completion.status);
    run_json["status_reason"] =
        completion.reason.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(completion.reason);
    run_json["result"] = outcome.result_json.empty() ? nlohmann::ordered_json(nullptr) : outcome.result_json;
    runs_json.push_back(std::move(run_json));

    const bool interrupted_after_run = stop_requested();
    std::string sweep_status;
    std::string sweep_reason;
    bool terminal = false;
    int terminal_exit_code = EXIT_SUCCESS;
    if (outcome.exit_code != EXIT_SUCCESS || completion.status == SweepAttemptStatus::Failed) {
      sweep_status = "failed";
      sweep_reason = completion.reason;
      terminal = true;
      terminal_exit_code = EXIT_FAILURE;
    } else if (completion.status == SweepAttemptStatus::Interrupted) {
      sweep_status = "interrupted";
      sweep_reason = completion.reason;
      terminal = true;
    } else if (interrupted_after_run) {
      sweep_status = "interrupted";
      sweep_reason = completion.status == SweepAttemptStatus::Complete ? "interruption-requested-after-complete-run"
                                                                       : "interruption-requested-after-incomplete-run";
      terminal = true;
    } else if (completion.status == SweepAttemptStatus::Partial) {
      sweep_status = "partial";
      sweep_reason = completion.reason;
      terminal = true;
    } else if (run_index + 1 == run_parameters.size()) {
      sweep_status = "complete";
      terminal = true;
    } else {
      sweep_status = "partial";
      sweep_reason = "sweep-runs-remain";
    }

    const bool announce_success = terminal && terminal_exit_code == EXIT_SUCCESS;
    if (checkpoint(sweep_status, sweep_reason, announce_success) != EXIT_SUCCESS) {
      update_sweep_output(execution.output_json, runs_json, "failed", "checkpoint-write-failed", run_parameters.size(),
                          elapsed_seconds(), utc_timestamp());
      execution.exit_code = EXIT_FAILURE;
      return execution;
    }
    if (terminal) {
      execution.exit_code = terminal_exit_code;
      return execution;
    }
  }

  update_sweep_output(execution.output_json, runs_json, "failed", "sweep-coordinator-ended-without-terminal-status",
                      run_parameters.size(), elapsed_seconds(), utc_timestamp());
  execution.exit_code = EXIT_FAILURE;
  return execution;
}
