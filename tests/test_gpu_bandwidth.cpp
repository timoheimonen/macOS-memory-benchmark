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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/audit/build_manifest.h"
#include "core/audit/checkpoint_policy.h"
#include "core/config/constants.h"
#include "core/config/version.h"
#include "gpu_bandwidth/gpu_backend.h"
#include "gpu_bandwidth/gpu_bandwidth.h"
#include "gpu_bandwidth/gpu_json.h"
#include "gpu_bandwidth/gpu_runner.h"
#include "output/console/messages/messages_api.h"
#include "output/console/progress_reporter.h"
#include "output/json/json_output/json_output_session.h"
#include "test_temp_paths.h"

namespace {

using Json = nlohmann::ordered_json;

class TemporaryGpuJsonFile {
 public:
  explicit TemporaryGpuJsonFile(const std::string& stem)
      : dir_("membenchmark_gpu_" + stem), path_(dir_.path() / (stem + ".json")) {}

  const std::filesystem::path& path() const { return path_; }

 private:
  TestTempPaths::ScopedTempDir dir_;
  std::filesystem::path path_;
};

GpuRunnerTestHooks make_unit_gpu_hooks() {
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = []() { return false; };
  hooks.build_manifest = []() {
    return build_provenance_manifest_json(
        R"({"manifest_version":1,"status":"complete","reason_code":"complete","git_commit":"deadbeef","git_dirty":false,"compiler":"clang++","compile_flags":"-std=c++17","link_flags":"","target_arch":"arm64","sdk":"macosx","min_os":"26.0"})",
        std::string(64, 'a'));
  };
  return hooks;
}

size_t operation_index(GpuOperation operation) { return static_cast<size_t>(operation); }

struct PhaseCall {
  std::string phase;
  size_t occurrence = 0;
  GpuBackendAttemptRequest request;
};

class FakeGpuBackend final : public GpuBackend {
 public:
  FakeGpuBackend() {
    initialization.status = GpuBackendStatus::Success;
    initialization.reason_code = "initialized";
    initialization.device.macos_product_version = "15.5";
    initialization.device.macos_build = "24F74";
    initialization.device.hardware_model = "Mac16,10";
    initialization.device.physical_memory_bytes = 16ULL * 1024ULL * Constants::BYTES_PER_MB;
    initialization.device.device_name = "Fake Apple GPU";
    initialization.device.registry_id = 18446744073709551615ULL;
    initialization.device.has_unified_memory = true;
    initialization.device.required_apple7_family_supported = true;
    initialization.device.supported_families = {"apple7", "apple9"};
    initialization.device.max_buffer_length = 4ULL * 1024ULL * Constants::BYTES_PER_MB;
    initialization.device.recommended_max_working_set_size = 8ULL * 1024ULL * Constants::BYTES_PER_MB;
    initialization.device.available_memory_bytes = 4ULL * 1024ULL * Constants::BYTES_PER_MB;
    initialization.device.available_memory_source = "fake-provider";
    for (GpuPipelineMetadata* pipeline :
         {&initialization.device.read_pipeline, &initialization.device.write_pipeline,
          &initialization.device.copy_pipeline, &initialization.device.initialization_pipeline,
          &initialization.device.validation_pipeline}) {
      pipeline->thread_execution_width = 32;
      pipeline->max_total_threads_per_threadgroup = 1024;
    }
    initialization.device.read_pipeline.label = "gpu.read";
    initialization.device.write_pipeline.label = "gpu.write";
    initialization.device.copy_pipeline.label = "gpu.copy";
    initialization.device.initialization_pipeline.label = "gpu.init";
    initialization.device.validation_pipeline.label = "gpu.validation";
    initialization.compilation.kernel_revision = "fake-kernel-v1";
    initialization.compilation.kernel_source_sha256 =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    initialization.compilation.compiler_identifier = "fake-clang";
    initialization.compilation.build_sdk = "macosx26.0";
    initialization.compilation.deployment_target = "26.0";

    allocation.status = GpuBackendStatus::Success;
    allocation.reason_code = "allocated";
    allocation.buffer_a = make_resource("gpu.buffer.a");
    allocation.buffer_b = make_resource("gpu.buffer.b");
    allocation.status_buffer = make_resource("gpu.status");

    release.status = GpuBackendStatus::Success;
    release.reason_code = "released";
    environment.thermal_state = "nominal";
    environment.low_power_mode_available = true;
  }

  GpuBackendInitialization initialize() noexcept override {
    lifecycle_log.push_back("initialize");
    return initialization;
  }

  GpuAllocationResult allocate_resources(const GpuAllocationRequest& request) noexcept override {
    lifecycle_log.push_back("allocate");
    last_allocation_request = request;
    GpuAllocationResult output = allocation;
    output.requested_buffer_size_bytes = request.buffer_size_bytes;
    output.auxiliary_bytes = request.auxiliary_bytes;
    output.memory_budget_bytes = request.memory_budget_bytes;
    output.required_total_bytes = request.buffer_size_bytes * 2U + request.auxiliary_bytes;
    output.recommended_working_set_available = true;
    output.recommended_working_set_headroom_bytes =
        static_cast<int64_t>(initialization.device.recommended_max_working_set_size) -
        static_cast<int64_t>(output.required_total_bytes);
    output.recommended_working_set_headroom_fraction =
        static_cast<double>(output.recommended_working_set_headroom_bytes) /
        static_cast<double>(initialization.device.recommended_max_working_set_size);
    output.buffer_a.length_bytes = request.buffer_size_bytes;
    output.buffer_b.length_bytes = request.buffer_size_bytes;
    output.status_buffer.length_bytes = request.auxiliary_bytes;
    if (output.status == GpuBackendStatus::Success) {
      resources_allocated = true;
      environment.current_allocated_size = output.required_total_bytes;
      output.current_allocated_size_peak = output.required_total_bytes;
    }
    return output;
  }

  GpuEnvironmentSnapshot snapshot_environment() noexcept override {
    const size_t occurrence = ++environment_snapshot_calls;
    return environment_provider ? environment_provider(occurrence) : environment;
  }

  GpuBackendPhaseResult run_warmup(const GpuBackendAttemptRequest& request) noexcept override {
    const size_t occurrence = ++warmup_calls;
    GpuBackendPhaseResult output = successful_phase("warmup-complete");
    output.data_initialization_dispatch_count = request.operation == GpuOperation::Copy ? 2 : 1;
    output.benchmark_operation_dispatch_count = 1;
    output.status_reset_count = 1;
    output.dispatch_count = output.data_initialization_dispatch_count + 1;
    record_phase("warmup", occurrence, request);
    invoke_phase_hook("warmup", occurrence, request);
    return output;
  }

  GpuBackendPhaseResult run_precondition(const GpuBackendAttemptRequest& request) noexcept override {
    const size_t occurrence = ++precondition_calls;
    GpuBackendPhaseResult output = successful_phase("precondition-complete");
    output.data_initialization_dispatch_count = request.operation == GpuOperation::Copy ? 2 : 1;
    output.status_reset_count = 1;
    output.dispatch_count = output.data_initialization_dispatch_count;
    record_phase("precondition", occurrence, request);
    invoke_phase_hook("precondition", occurrence, request);
    return output;
  }

  GpuTimedResult run_timed(const GpuBackendAttemptRequest& request) noexcept override {
    const size_t occurrence = ++timed_calls;
    const size_t operation_occurrence = ++timed_calls_by_operation[operation_index(request.operation)];
    GpuTimedResult output;
    static_cast<GpuBackendPhaseResult&>(output) = successful_phase("timed-complete");
    output.dispatch_count = request.passes;
    output.benchmark_operation_dispatch_count = request.passes;
    const double elapsed = duration_provider ? duration_provider(request, operation_occurrence) : 0.150;
    output.gpu_start_seconds = 1.0 + static_cast<double>(occurrence);
    output.gpu_elapsed_seconds = elapsed;
    output.gpu_end_seconds = output.gpu_start_seconds + elapsed;
    output.host_submit_seconds = output.gpu_start_seconds - 0.001;
    output.host_wait_end_seconds = output.gpu_end_seconds + 0.001;
    output.host_wall_seconds = elapsed + 0.002;
    output.queue_delay_available = true;
    output.queue_delay_seconds = 0.001;
    output.expected_accumulator = {0x12345678U, 0x9abcdef0U};
    output.actual_accumulator = output.expected_accumulator;
    if (timed_mutator) {
      timed_mutator(request, occurrence, output);
    }
    record_phase("timed", occurrence, request);
    invoke_phase_hook("timed", occurrence, request);
    return output;
  }

  GpuValidationResult run_validation(const GpuBackendAttemptRequest& request, const GpuTimedResult&) noexcept override {
    const size_t occurrence = ++validation_calls;
    GpuValidationResult output;
    output.status = GpuBackendStatus::Success;
    output.reason_code = "validation-passed";
    output.validation_status = GpuValidationStatus::Passed;
    output.expected_final_checksum = {0x11111111U, 0x22222222U};
    output.actual_final_checksum = output.expected_final_checksum;
    if (request.operation == GpuOperation::Read) {
      output.command_status = GpuCommandStatus::NotRun;
    } else {
      output.final_checksum_algorithm = "gpu-dual-mod32-v1";
      output.command_status = GpuCommandStatus::Completed;
      output.command_buffer_count = 1;
      output.compute_encoder_count = 1;
      output.dispatch_count = 1;
      output.validation_dispatch_count = 1;
      output.status_reset_count = 1;
    }
    if (validation_mutator) {
      validation_mutator(request, occurrence, output);
    }
    record_phase("validation", occurrence, request);
    invoke_phase_hook("validation", occurrence, request);
    return output;
  }

  GpuBackendPhaseResult readback_last_output(std::vector<uint8_t>& output) noexcept override {
    output.clear();
    return successful_phase("readback-complete");
  }

  GpuAllocationResult release_resources() noexcept override {
    lifecycle_log.push_back("release");
    resources_allocated = false;
    environment.current_allocated_size = 0;
    release.current_allocated_size_after_release = 0;
    return release;
  }

  GpuBackendInitialization initialization;
  GpuAllocationResult allocation;
  GpuAllocationResult release;
  GpuEnvironmentSnapshot environment;
  std::function<GpuEnvironmentSnapshot(size_t)> environment_provider;
  GpuAllocationRequest last_allocation_request;
  std::vector<std::string> lifecycle_log;
  std::vector<PhaseCall> phase_calls;
  std::function<double(const GpuBackendAttemptRequest&, size_t)> duration_provider;
  std::function<void(const GpuBackendAttemptRequest&, size_t, GpuTimedResult&)> timed_mutator;
  std::function<void(const GpuBackendAttemptRequest&, size_t, GpuValidationResult&)> validation_mutator;
  std::function<void(const std::string&, size_t, const GpuBackendAttemptRequest&)> phase_hook;
  std::array<size_t, kGpuOperationCount> timed_calls_by_operation{};
  size_t environment_snapshot_calls = 0;
  size_t warmup_calls = 0;
  size_t precondition_calls = 0;
  size_t timed_calls = 0;
  size_t validation_calls = 0;
  bool resources_allocated = false;

 private:
  static GpuResourceMetadata make_resource(const std::string& label) {
    GpuResourceMetadata resource;
    resource.label = label;
    resource.storage_mode = label == "gpu.status" ? "shared" : "private";
    resource.cpu_cache_mode = "default-cache";
    resource.hazard_tracking_mode = "tracked";
    resource.resource_options = 18446744073709551615ULL;
    return resource;
  }

  static GpuBackendPhaseResult successful_phase(const std::string& reason_code) {
    GpuBackendPhaseResult output;
    output.status = GpuBackendStatus::Success;
    output.reason_code = reason_code;
    output.command_status = GpuCommandStatus::Completed;
    output.command_buffer_count = 1;
    output.compute_encoder_count = 1;
    return output;
  }

  void record_phase(const std::string& phase, size_t occurrence, const GpuBackendAttemptRequest& request) {
    phase_calls.push_back({phase, occurrence, request});
  }

  void invoke_phase_hook(const std::string& phase, size_t occurrence, const GpuBackendAttemptRequest& request) {
    if (phase_hook) {
      phase_hook(phase, occurrence, request);
    }
  }
};

GpuBandwidthConfig explicit_config(size_t loop_count = 3, size_t passes = 2) {
  GpuBandwidthConfig config;
  config.buffer_size_mb = 64;
  config.buffer_size_bytes = 64 * Constants::BYTES_PER_MB;
  config.iterations = passes;
  config.loop_count = loop_count;
  config.seed = 18446744073709551615ULL;
  config.user_specified_iterations = true;
  config.user_specified_seed = true;
  config.argv = {"memory_benchmark", "--gpu-bandwidth",      "--buffer-size", "64",
                 "--iterations",     std::to_string(passes), "--count",       std::to_string(loop_count),
                 "--seed",           "18446744073709551615"};
  return config;
}

GpuBandwidthConfig automatic_config(size_t loop_count = 3) {
  GpuBandwidthConfig config = explicit_config(loop_count, 0);
  config.iterations = 0;
  config.user_specified_iterations = false;
  return config;
}

int parse_gpu_arguments(std::vector<std::string> arguments, GpuBandwidthConfig& config) {
  std::vector<char*> argv;
  argv.reserve(arguments.size());
  for (std::string& argument : arguments) {
    argv.push_back(argument.data());
  }
  return parse_gpu_bandwidth_arguments(static_cast<int>(argv.size()), argv.data(), config);
}

struct CapturedGpuParse {
  int result = EXIT_FAILURE;
  std::string stderr_output;
};

CapturedGpuParse parse_gpu_arguments_capturing_stderr(
    std::vector<std::string> arguments, GpuBandwidthConfig& config) {
  testing::internal::CaptureStderr();
  const int status = parse_gpu_arguments(std::move(arguments), config);
  return {status, testing::internal::GetCapturedStderr()};
}

int parse_gpu_arguments_silently(std::vector<std::string> arguments, GpuBandwidthConfig& config) {
  testing::internal::CaptureStderr();
  const int status = parse_gpu_arguments(std::move(arguments), config);
  static_cast<void>(testing::internal::GetCapturedStderr());
  return status;
}

std::string first_output_line(const std::string& output) {
  return output.substr(0, output.find('\n'));
}

void expect_interrupted_tail(const GpuRunResult& result, size_t measured_prefix) {
  ASSERT_EQ(result.measurements.size(), result.counters.planned_measurements);
  for (size_t index = 0; index < result.measurements.size(); ++index) {
    const GpuMeasurement& measurement = result.measurements[index];
    if (index < measured_prefix) {
      EXPECT_EQ(measurement.status, GpuMeasurementStatus::Measured) << index;
      EXPECT_TRUE(measurement.value_gb_s.has_value()) << index;
    } else {
      EXPECT_EQ(measurement.status, GpuMeasurementStatus::Interrupted) << index;
      EXPECT_EQ(measurement.reason_code, "interruption-before-task") << index;
      EXPECT_FALSE(measurement.value_gb_s.has_value()) << index;
      EXPECT_FALSE(measurement.attempted) << index;
    }
  }
}

void expect_unstarted_failed_tail(const GpuRunResult& result, size_t first_unstarted) {
  ASSERT_LE(first_unstarted, result.measurements.size());
  for (size_t index = first_unstarted; index < result.measurements.size(); ++index) {
    const GpuMeasurement& measurement = result.measurements[index];
    EXPECT_EQ(measurement.status, GpuMeasurementStatus::Failed) << index;
    EXPECT_EQ(measurement.reason_code, "not-run-after-runtime-failure") << index;
    EXPECT_FALSE(measurement.value_gb_s.has_value()) << index;
    EXPECT_FALSE(measurement.attempted) << index;
  }
}

void expect_unstarted_interrupted_tail(const GpuRunResult& result, size_t first_unstarted) {
  ASSERT_LE(first_unstarted, result.measurements.size());
  for (size_t index = first_unstarted; index < result.measurements.size(); ++index) {
    const GpuMeasurement& measurement = result.measurements[index];
    EXPECT_EQ(measurement.status, GpuMeasurementStatus::Interrupted) << index;
    EXPECT_EQ(measurement.reason_code, "interruption-before-task") << index;
    EXPECT_FALSE(measurement.value_gb_s.has_value()) << index;
    EXPECT_FALSE(measurement.attempted) << index;
  }
}

void expect_same_gpu_terminal_state(const GpuRunResult& actual, const GpuRunResult& expected) {
  EXPECT_EQ(actual.status, expected.status);
  EXPECT_EQ(actual.reason_code, expected.reason_code);
  EXPECT_EQ(actual.interruption_requested, expected.interruption_requested);
  EXPECT_EQ(actual.results_complete, expected.results_complete);
  EXPECT_EQ(actual.run_accepted, expected.run_accepted);
  EXPECT_EQ(actual.checkpoint_failed, expected.checkpoint_failed);
  EXPECT_EQ(actual.prior_file_writer_attempts, expected.prior_file_writer_attempts);
  EXPECT_EQ(actual.prior_successful_file_writes, expected.prior_successful_file_writes);
  EXPECT_EQ(actual.snapshot_request, expected.snapshot_request);
  EXPECT_EQ(actual.snapshot_interval_loops, expected.snapshot_interval_loops);
  EXPECT_EQ(actual.operation_order_balance_complete, expected.operation_order_balance_complete);
  EXPECT_EQ(actual.counters.planned_loops, expected.counters.planned_loops);
  EXPECT_EQ(actual.counters.attempted_loops, expected.counters.attempted_loops);
  EXPECT_EQ(actual.counters.completed_loops, expected.counters.completed_loops);
  EXPECT_EQ(actual.counters.planned_measurements, expected.counters.planned_measurements);
  EXPECT_EQ(actual.counters.attempted_measurements, expected.counters.attempted_measurements);
  EXPECT_EQ(actual.counters.terminal_measurements, expected.counters.terminal_measurements);
  EXPECT_EQ(actual.counters.completed_measurements, expected.counters.completed_measurements);
  EXPECT_EQ(actual.counters.validated_measurements, expected.counters.validated_measurements);
  ASSERT_EQ(actual.measurements.size(), expected.measurements.size());
  for (size_t index = 0; index < actual.measurements.size(); ++index) {
    const GpuMeasurement& a = actual.measurements[index];
    const GpuMeasurement& e = expected.measurements[index];
    EXPECT_EQ(a.status, e.status) << index;
    EXPECT_EQ(a.reason_code, e.reason_code) << index;
    EXPECT_EQ(a.attempted, e.attempted) << index;
    EXPECT_EQ(a.timed_command_completed, e.timed_command_completed) << index;
    EXPECT_EQ(a.validation_terminal, e.validation_terminal) << index;
    EXPECT_EQ(a.value_gb_s.has_value(), e.value_gb_s.has_value()) << index;
  }
}

void expect_unresolved_json_operation_identity(const Json& output) {
  const std::array<std::string, kGpuOperationCount> operations = {"read", "write", "copy"};
  ASSERT_EQ(output["work_plans"].size(), operations.size());
  for (size_t index = 0; index < operations.size(); ++index) {
    EXPECT_FALSE(output["work_plans"][index]["valid"].get<bool>());
    EXPECT_EQ(output["work_plans"][index]["operation"], operations[index]);
  }
}

// A run that ends before a successful resource allocation publishes no schedule: no loop records, no measurement
// rows, and three unavailable aggregates, while the requested loop count stays visible.
void expect_json_without_schedule(const Json& output, size_t loop_count, const std::string& allocation_reason) {
  EXPECT_EQ(output["measurements"], Json::array());
  EXPECT_EQ(output["loop_records"], Json::array());
  EXPECT_EQ(output["configuration"]["loop_count"], loop_count);
  EXPECT_EQ(output["counters"]["planned_loops"], loop_count);
  EXPECT_EQ(output["counters"]["planned_measurements"], 0U);
  EXPECT_EQ(output["counters"]["attempted_loops"], 0U);
  EXPECT_EQ(output["counters"]["terminal_measurements"], 0U);
  EXPECT_EQ(output["backend"]["allocation"]["status"], "failed");
  EXPECT_EQ(output["backend"]["allocation"]["reason_code"], allocation_reason);
  EXPECT_FALSE(output["operation_order_balance_complete"].get<bool>());
  for (const char* operation : {"read", "write", "copy"}) {
    const Json& aggregate = output["aggregates"][operation];
    EXPECT_EQ(aggregate["status"], "unavailable") << operation;
    EXPECT_EQ(aggregate["sample_count"], 0U) << operation;
    EXPECT_EQ(aggregate["values_gb_s"], Json::array()) << operation;
    EXPECT_TRUE(aggregate["headline_gb_s"].is_null()) << operation;
  }
}

class GpuBandwidthParserTest : public ::testing::Test {
 protected:
  void TearDown() override { set_gpu_bandwidth_parser_test_hooks(nullptr); }
};

TEST_F(GpuBandwidthParserTest, DefaultsUserValuesAndExplicitCapBoundary) {
  {
    SCOPED_TRACE("defaults-generated-seed");
    GpuBandwidthParserTestHooks parser_hooks;
    parser_hooks.generated_seed = 0x123456789abcdef0ULL;
    set_gpu_bandwidth_parser_test_hooks(&parser_hooks);
    GpuBandwidthConfig config;

    ASSERT_EQ(parse_gpu_arguments({"memory_benchmark", "--gpu-bandwidth"}, config), EXIT_SUCCESS);
    EXPECT_EQ(config.buffer_size_mb, 512U);
    EXPECT_EQ(config.buffer_size_bytes, 512U * Constants::BYTES_PER_MB);
    EXPECT_EQ(config.loop_count, 3U);
    EXPECT_EQ(config.iterations, 0U);
    EXPECT_FALSE(config.user_specified_iterations);
    EXPECT_EQ(config.seed, 0x123456789abcdef0ULL);
    EXPECT_FALSE(config.user_specified_seed);
    EXPECT_EQ(config.argv, (std::vector<std::string>{"memory_benchmark", "--gpu-bandwidth"}));
    set_gpu_bandwidth_parser_test_hooks(nullptr);
  }

  {
    SCOPED_TRACE("explicit-short-options-and-max-seed");
    GpuBandwidthConfig config;
    ASSERT_EQ(parse_gpu_arguments({"memory_benchmark", "-G", "-b", "64", "-i", "7", "-r", "4", "-o", "/tmp/gpu.json",
                                   "--seed", "18446744073709551615"},
                                  config),
              EXIT_SUCCESS);
    EXPECT_EQ(config.buffer_size_bytes, 64U * Constants::BYTES_PER_MB);
    EXPECT_EQ(config.iterations, 7U);
    EXPECT_EQ(config.loop_count, 4U);
    EXPECT_EQ(config.output_file, "/tmp/gpu.json");
    EXPECT_EQ(config.seed, std::numeric_limits<uint64_t>::max());
    EXPECT_TRUE(config.user_specified_iterations);
    EXPECT_TRUE(config.user_specified_seed);
  }

  {
    SCOPED_TRACE("explicit-copy-payload-cap-boundary");
    GpuBandwidthConfig config;
    EXPECT_EQ(parse_gpu_arguments({"memory_benchmark", "-G", "-b", "64", "-i", "512", "--seed", "1"}, config),
              EXIT_SUCCESS);
    EXPECT_EQ(config.iterations, 512U);
  }

  {
    SCOPED_TRACE("loop-count-measurement-guardrail-boundary");
    GpuBandwidthConfig config;
    // The largest accepted loop count is the last one whose three measurements
    // per loop fit the 100000-measurement guardrail.
    ASSERT_EQ(Constants::GPU_MAX_LOOP_COUNT, 33333U);
    ASSERT_EQ(parse_gpu_arguments({"memory_benchmark", "-G", "--count", "33333", "--seed", "1"}, config),
              EXIT_SUCCESS);
    EXPECT_EQ(config.loop_count, 33333U);
  }

  {
    SCOPED_TRACE("inline-equals-option-syntax");
    GpuBandwidthConfig config;
    const CapturedGpuParse parsed = parse_gpu_arguments_capturing_stderr(
        {"memory_benchmark", "--gpu-bandwidth", "--buffer-size=64", "--iterations=7", "--count=4", "--output=-",
         "--seed=42"},
        config);
    ASSERT_EQ(parsed.result, EXIT_SUCCESS) << parsed.stderr_output;
    EXPECT_TRUE(parsed.stderr_output.empty());
    EXPECT_EQ(config.buffer_size_mb, 64U);
    EXPECT_EQ(config.buffer_size_bytes, 64U * Constants::BYTES_PER_MB);
    EXPECT_EQ(config.iterations, 7U);
    EXPECT_EQ(config.loop_count, 4U);
    EXPECT_EQ(config.output_file, "-");
    EXPECT_EQ(config.seed, 42U);
    EXPECT_TRUE(config.user_specified_iterations);
    EXPECT_TRUE(config.user_specified_seed);
  }

  {
    SCOPED_TRACE("inline-empty-output-disables-json");
    GpuBandwidthConfig config;
    config.output_file = "stale.json";
    const CapturedGpuParse parsed =
        parse_gpu_arguments_capturing_stderr({"memory_benchmark", "--gpu-bandwidth", "--output="}, config);
    ASSERT_EQ(parsed.result, EXIT_SUCCESS) << parsed.stderr_output;
    EXPECT_TRUE(parsed.stderr_output.empty());
    EXPECT_TRUE(config.output_file.empty());
  }
}

TEST_F(GpuBandwidthParserTest, RejectsInvalidOutputDuplicateMalformedAndCapOptions) {
  struct OutputErrorCase {
    std::vector<std::string> arguments;
    std::string diagnostic;
  };
  const std::string over_limit_count = "33334";
  const std::string count_range_reason = Messages::reason_positive_int_range(33333);
  const std::vector<OutputErrorCase> output_cases = {
      {{"memory_benchmark", "--gpu-bandwidth", "--output"}, Messages::error_missing_value("--output")},
      {{"memory_benchmark", "--gpu-bandwidth", "--output", "first", "--output", "second"},
       Messages::error_duplicate_option("--output")},
      {{"memory_benchmark", "--gpu-bandwidth", "-o", "first", "--output", "second"},
       Messages::error_duplicate_option("--output")},
      {{"memory_benchmark", "--gpu-bandwidth", "--output", "first", "-o", "second"},
       Messages::error_duplicate_option("--output")},
      {{"memory_benchmark", "--gpu-bandwidth=1"}, Messages::error_option_does_not_take_value("--gpu-bandwidth")},
      {{"memory_benchmark", "--gpu-bandwidth", "--help=1"}, Messages::error_option_does_not_take_value("--help")},
      {{"memory_benchmark", "-G", "--unknown"},
       Messages::error_option_not_allowed_in_mode("--unknown", Messages::error_gpu_bandwidth_must_be_used_alone())},
      {{"memory_benchmark", "-G", "--threads", "4"},
       Messages::error_option_not_allowed_in_mode("--threads", Messages::error_gpu_bandwidth_must_be_used_alone())},
      {{"memory_benchmark", "--help"}, Messages::error_gpu_bandwidth_must_be_used_alone()},
      {{"memory_benchmark", "-G", "--buffer-size", "-1"},
       Messages::error_invalid_value("--buffer-size", "-1", Messages::gpu_reason_nonnegative_unsigned_long())},
      {{"memory_benchmark", "-G", "--buffer-size", "64x"},
       Messages::error_invalid_value("--buffer-size", "64x", Messages::reason_signed_integer_invalid())},
      {{"memory_benchmark", "-G", "--buffer-size", "9223372036854775808"},
       Messages::error_buffer_size_calculation(9223372036854775808UL)},
      {{"memory_benchmark", "-G", "--buffer-size", "18446744073709551615"},
       Messages::error_buffer_size_calculation(std::numeric_limits<unsigned long>::max())},
      {{"memory_benchmark", "-G", "--buffer-size", "18446744073709551616"},
       Messages::error_invalid_value("--buffer-size", "18446744073709551616",
                                     Messages::reason_unsigned_integer_out_of_range())},
      {{"memory_benchmark", "-G", "--count", over_limit_count},
       Messages::error_invalid_value("--count", over_limit_count, count_range_reason)},
      {{"memory_benchmark", "-G", "-r", over_limit_count},
       Messages::error_invalid_value("-r", over_limit_count, count_range_reason)},
  };
  for (const OutputErrorCase& test_case : output_cases) {
    SCOPED_TRACE(::testing::PrintToString(test_case.arguments));
    GpuBandwidthConfig config;
    const CapturedGpuParse parsed = parse_gpu_arguments_capturing_stderr(test_case.arguments, config);
    EXPECT_EQ(parsed.result, EXIT_FAILURE);
    EXPECT_EQ(first_output_line(parsed.stderr_output), Messages::error_prefix() + test_case.diagnostic);
  }

  {
    SCOPED_TRACE("argc-zero-and-null-argv-safe");
    GpuBandwidthConfig config;
    testing::internal::CaptureStderr();
    const int status = parse_gpu_bandwidth_arguments(0, nullptr, config);
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    EXPECT_EQ(status, EXIT_FAILURE);
    EXPECT_TRUE(config.argv.empty());
    EXPECT_EQ(first_output_line(stderr_output),
              Messages::error_prefix() + Messages::error_gpu_bandwidth_must_be_used_alone());
  }

  {
    SCOPED_TRACE("below-minimum-buffer-size");
    GpuBandwidthConfig config;
    EXPECT_EQ(parse_gpu_arguments_silently({"memory_benchmark", "-G", "-b", "63"}, config), EXIT_FAILURE);
    EXPECT_EQ(config.seed, 0U);
  }

  const std::vector<std::vector<std::string>> invalid_arguments = {
      {"memory_benchmark", "-G", "--buffer-size", "64x"},
      {"memory_benchmark", "-G", "--count", "3x"},
      {"memory_benchmark", "-G", "-b", "64", "--buffer-size", "64"},
      {"memory_benchmark", "-G", "--seed", "1", "--seed", "2"},
      {"memory_benchmark", "-G", "--unknown"},
      {"memory_benchmark", "-G", "--iterations"},
      {"memory_benchmark", "-G", "-G"},
      {"memory_benchmark", "-G", "--help", "--help"},
      {"memory_benchmark", "-G", "-b", "64", "-i", "513"},
  };
  for (const std::vector<std::string>& arguments : invalid_arguments) {
    SCOPED_TRACE(::testing::PrintToString(arguments));
    GpuBandwidthConfig config;
    EXPECT_EQ(parse_gpu_arguments_silently(arguments, config), EXIT_FAILURE);
  }
}

TEST(GpuRunnerTest, PlannedMeasurementCountOverflowFailsBeforeBackend) {
  GpuBandwidthConfig config = explicit_config(std::numeric_limits<size_t>::max() / kGpuOperationCount + 1U, 1);
  FakeGpuBackend backend;
  GpuRunResult result;

  EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result), EXIT_FAILURE);
  EXPECT_EQ(result.status, GpuRunStatus::Failed);
  EXPECT_EQ(result.reason_code, "planned-measurement-count-overflow");
  EXPECT_FALSE(result.results_complete);
  EXPECT_FALSE(result.run_accepted);
  EXPECT_FALSE(result.checkpoint_failed);
  EXPECT_EQ(result.snapshot_interval_loops, calculate_bounded_snapshot_interval_loops(config.loop_count));
  EXPECT_TRUE(result.build_manifest.is_object());
  EXPECT_EQ(result.counters.planned_loops, config.loop_count);
  EXPECT_EQ(result.counters.planned_measurements, 0U);
  EXPECT_TRUE(result.loops.empty());
  EXPECT_TRUE(result.measurements.empty());
  EXPECT_TRUE(backend.lifecycle_log.empty());
  EXPECT_EQ(result.work_plans[0].operation, GpuOperation::Read);
  EXPECT_EQ(result.work_plans[1].operation, GpuOperation::Write);
  EXPECT_EQ(result.work_plans[2].operation, GpuOperation::Copy);
  const Json overflow_json = build_gpu_bandwidth_json(config, result);
  EXPECT_EQ(overflow_json["schema_version"], Constants::GPU_JSON_SCHEMA_VERSION);
  EXPECT_EQ(overflow_json["component_identities"]["kernel_revision"], canonical_gpu_kernel_revision());
  EXPECT_FALSE(overflow_json["run_accepted"].get<bool>());
  EXPECT_TRUE(overflow_json["build_manifest"].is_object());
  expect_json_without_schedule(overflow_json, config.loop_count, "allocation-not-attempted");
}

TEST(GpuMemoryBudgetTest, ValidatesOverflowExceededAndFallbackBudgets) {
  struct InvalidBudgetCase {
    const char* name;
    size_t buffer_bytes;
    size_t available_bytes;
    size_t auxiliary_bytes;
    const char* reason_code;
    size_t expected_budget;
  };
  for (const InvalidBudgetCase& entry : {
           InvalidBudgetCase{"multiply-overflow", std::numeric_limits<size_t>::max() / 2U + 1U,
                             std::numeric_limits<size_t>::max(), 0, "memory-requirement-overflow", 0},
           InvalidBudgetCase{"add-overflow", std::numeric_limits<size_t>::max() / 2U,
                             std::numeric_limits<size_t>::max(), 2, "memory-requirement-overflow", 0},
           InvalidBudgetCase{"budget-exceeded", 512U * Constants::BYTES_PER_MB, 1024U * Constants::BYTES_PER_MB,
                             Constants::GPU_AUXILIARY_BUFFER_BYTES, "memory-budget-exceeded",
                             static_cast<size_t>(1024U * Constants::BYTES_PER_MB * Constants::MEMORY_LIMIT_FACTOR)},
       }) {
    SCOPED_TRACE(entry.name);
    const GpuMemoryBudget budget =
        calculate_gpu_memory_budget(entry.buffer_bytes, entry.available_bytes, entry.auxiliary_bytes);
    EXPECT_FALSE(budget.valid);
    EXPECT_EQ(budget.reason_code, entry.reason_code);
    if (entry.expected_budget != 0) {
      EXPECT_EQ(budget.memory_budget_bytes, entry.expected_budget);
    }
  }

  {
    SCOPED_TRACE("zero-available-fallback");
    const GpuMemoryBudget budget =
        calculate_gpu_memory_budget(64U * Constants::BYTES_PER_MB, 0, Constants::GPU_AUXILIARY_BUFFER_BYTES);
    ASSERT_TRUE(budget.valid) << budget.reason_code;
    EXPECT_TRUE(budget.used_fallback);
    EXPECT_EQ(budget.available_memory_bytes, 0U);
    EXPECT_EQ(budget.required_total_bytes, 128U * Constants::BYTES_PER_MB + Constants::GPU_AUXILIARY_BUFFER_BYTES);
    EXPECT_EQ(budget.memory_budget_bytes, Constants::FALLBACK_TOTAL_LIMIT_MB * Constants::BYTES_PER_MB);
  }
}

TEST(GpuRunnerTest, PreRunFailuresCheckpointUnresolvedOperationIdentity) {
  struct PreRunFailureCase {
    const char* name;
    std::function<void(FakeGpuBackend&)> configure;
    GpuRunStatus expected_status;
    const char* expected_reason;
    const char* expected_json_status;
    const char* expected_allocation_reason;
    std::vector<std::string> expected_lifecycle;
  };
  const std::array<PreRunFailureCase, 5> cases = {{
      {"unsupported",
       [](FakeGpuBackend& backend) {
         backend.initialization.status = GpuBackendStatus::Unsupported;
         backend.initialization.reason_code = "required-gpu-family-unsupported";
       },
       GpuRunStatus::Unsupported,
       "required-gpu-family-unsupported",
       "unsupported",
       "allocation-not-attempted",
       {"initialize"}},
      {"backend-failed",
       [](FakeGpuBackend& backend) {
         backend.initialization.status = GpuBackendStatus::Failed;
         backend.initialization.reason_code = "library-compilation-failed";
       },
       GpuRunStatus::Failed,
       "library-compilation-failed",
       "failed",
       "allocation-not-attempted",
       {"initialize"}},
      {"maximum-buffer",
       [](FakeGpuBackend& backend) { backend.initialization.device.max_buffer_length = 32U * Constants::BYTES_PER_MB; },
       GpuRunStatus::Failed,
       "max-buffer-length-exceeded",
       "failed",
       "allocation-not-attempted",
       {"initialize"}},
      {"memory-budget",
       [](FakeGpuBackend& backend) {
         // Two 64 MB buffers plus the auxiliary buffer exceed the budget derived from 128 MB.
         backend.initialization.device.available_memory_bytes = 128ULL * Constants::BYTES_PER_MB;
       },
       GpuRunStatus::Failed,
       "memory-budget-exceeded",
       "failed",
       "allocation-not-attempted",
       {"initialize"}},
      {"allocation",
       [](FakeGpuBackend& backend) {
         backend.allocation.status = GpuBackendStatus::Failed;
         backend.allocation.reason_code = "private-buffer-allocation-failed";
       },
       GpuRunStatus::Failed,
       "private-buffer-allocation-failed",
       "failed",
       "private-buffer-allocation-failed",
       {"initialize", "allocate"}},
  }};

  for (const PreRunFailureCase& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    FakeGpuBackend backend;
    test_case.configure(backend);
    const GpuBandwidthConfig config = explicit_config();
    GpuRunResult result;
    Json checkpoint;
    size_t checkpoint_count = 0;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      ++checkpoint_count;
      checkpoint = build_gpu_bandwidth_json(config, snapshot);
      return EXIT_SUCCESS;
    };

    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, test_case.expected_status);
    EXPECT_EQ(result.reason_code, test_case.expected_reason);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_FALSE(result.checkpoint_failed);
    EXPECT_TRUE(result.loops.empty());
    EXPECT_TRUE(result.measurements.empty());
    EXPECT_EQ(result.counters.planned_loops, config.loop_count);
    EXPECT_EQ(result.counters.planned_measurements, 0U);
    EXPECT_EQ(result.counters.terminal_measurements, 0U);
    EXPECT_TRUE(backend.phase_calls.empty());
    EXPECT_FALSE(backend.resources_allocated);
    ASSERT_EQ(checkpoint_count, 1U);
    EXPECT_EQ(checkpoint["schema_version"], Constants::GPU_JSON_SCHEMA_VERSION);
    EXPECT_EQ(checkpoint["mode"], Constants::GPU_JSON_MODE_NAME);
    EXPECT_EQ(checkpoint["methodology_version"], Constants::GPU_METHODOLOGY_VERSION);
    EXPECT_EQ(checkpoint["component_identities"]["version"], Constants::GPU_COMPONENT_IDENTITY_VERSION);
    EXPECT_FALSE(checkpoint["component_identities"]["kernel_revision"].get<std::string>().empty());
    EXPECT_EQ(checkpoint["component_identities"]["msl_language_version"], Constants::GPU_MSL_LANGUAGE_VERSION);
    EXPECT_EQ(checkpoint["component_identities"]["timed_accumulator_algorithm"],
              Constants::GPU_TIMED_ACCUMULATOR_ALGORITHM);
    EXPECT_EQ(checkpoint["component_identities"]["final_checksum_algorithm"], Constants::GPU_FINAL_CHECKSUM_ALGORITHM);
    EXPECT_EQ(checkpoint["component_identities"]["run_policy_version"], Constants::GPU_RUN_POLICY_VERSION);
    EXPECT_EQ(checkpoint["software"]["version"], SOFTVERSION);
    EXPECT_FALSE(checkpoint["software"]["timestamp"].get<std::string>().empty());
    EXPECT_EQ(checkpoint["build_manifest"]["manifest_version"], 1);
    EXPECT_EQ(checkpoint["build_manifest"].size(), 12U);
    EXPECT_EQ(checkpoint["checkpoint_lifecycle"]["checkpoint_failed"], false);
    EXPECT_EQ(checkpoint["checkpoint_lifecycle"]["current_request"], "terminal");
    EXPECT_EQ(checkpoint["checkpoint_lifecycle"]["snapshot_interval_loops"], 1U);
    EXPECT_EQ(checkpoint["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0U);
    EXPECT_EQ(checkpoint["checkpoint_lifecycle"]["prior_successful_file_writes"], 0U);
    EXPECT_EQ(checkpoint["environment"]["start"]["thermal_state"], "nominal");
    EXPECT_EQ(checkpoint["environment"]["end"]["thermal_state"], "nominal");
    EXPECT_EQ(checkpoint["status"], test_case.expected_json_status);
    EXPECT_FALSE(checkpoint["run_accepted"].get<bool>());
    expect_unresolved_json_operation_identity(checkpoint);
    expect_json_without_schedule(checkpoint, config.loop_count, test_case.expected_allocation_reason);
    EXPECT_EQ(backend.lifecycle_log, test_case.expected_lifecycle);
  }
}

// The document of a run that ends before resource allocation must not depend on --count beyond the fields that
// restate it. This is what keeps a rejected run at the loop-count bound as small as a rejected one-loop run.
TEST(GpuRunnerTest, PreAllocationFailureDocumentIsIndependentOfLoopCount) {
  const auto run_rejected = [](size_t loop_count) {
    FakeGpuBackend backend;
    backend.initialization.device.max_buffer_length = 32U * Constants::BYTES_PER_MB;
    const GpuBandwidthConfig config = explicit_config(loop_count, 1);
    GpuRunResult result;
    Json document;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    hooks.build_manifest = []() { return Json{{"manifest_version", 1}, {"status", "complete"}}; };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      // Check the snapshot first: serializing a materialized schedule at the --count bound would build a document
      // that scales with the loop count inside the unit-test process.
      if (!snapshot.loops.empty() || !snapshot.measurements.empty()) {
        ADD_FAILURE() << "schedule materialized before allocation: " << snapshot.loops.size() << " loops, "
                      << snapshot.measurements.size() << " measurements";
        return EXIT_SUCCESS;
      }
      document = build_gpu_bandwidth_json(config, snapshot);
      return EXIT_SUCCESS;
    };
    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.reason_code, "max-buffer-length-exceeded");
    EXPECT_TRUE(result.loops.empty());
    EXPECT_TRUE(result.measurements.empty());
    return document;
  };

  Json one_loop = run_rejected(1);
  Json capped = run_rejected(Constants::GPU_MAX_LOOP_COUNT);
  ASSERT_TRUE(one_loop.is_object());
  ASSERT_TRUE(capped.is_object());
  expect_json_without_schedule(one_loop, 1, "allocation-not-attempted");
  expect_json_without_schedule(capped, Constants::GPU_MAX_LOOP_COUNT, "allocation-not-attempted");
  EXPECT_EQ(one_loop["checkpoint_lifecycle"]["snapshot_interval_loops"], calculate_bounded_snapshot_interval_loops(1));
  EXPECT_EQ(capped["checkpoint_lifecycle"]["snapshot_interval_loops"],
            calculate_bounded_snapshot_interval_loops(Constants::GPU_MAX_LOOP_COUNT));

  // Remove the wall-clock fields, then require that every remaining difference is a restatement of --count.
  for (Json* document : {&one_loop, &capped}) {
    (*document)["software"].erase("timestamp");
    document->erase("execution_time_sec");
  }
  std::set<std::string> differing_paths;
  for (const Json& operation : Json::diff(one_loop, capped)) {
    differing_paths.insert(operation["path"].get<std::string>());
  }
  EXPECT_EQ(differing_paths, (std::set<std::string>{"/configuration/loop_count", "/configuration/argv/7",
                                                    "/counters/planned_loops",
                                                    "/checkpoint_lifecycle/snapshot_interval_loops"}));
}

TEST(GpuRunnerTest, ExplicitThreeLoopRunHasExactOrderWorkAndCounters) {
  FakeGpuBackend backend;
  const GpuBandwidthConfig config = explicit_config();
  GpuRunResult result;
  std::vector<GpuRunResult> checkpoints;
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = []() { return false; };
  hooks.checkpoint = [&](const GpuRunResult& snapshot) {
    checkpoints.push_back(snapshot);
    return EXIT_SUCCESS;
  };

  ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
  EXPECT_EQ(result.status, GpuRunStatus::Complete);
  EXPECT_EQ(result.reason_code, "complete");
  EXPECT_TRUE(result.results_complete);
  EXPECT_TRUE(result.run_accepted);
  EXPECT_TRUE(result.operation_order_balance_complete);
  EXPECT_EQ(result.counters.planned_loops, 3U);
  EXPECT_EQ(result.counters.attempted_loops, 3U);
  EXPECT_EQ(result.counters.completed_loops, 3U);
  EXPECT_EQ(result.counters.planned_measurements, 9U);
  EXPECT_EQ(result.counters.attempted_measurements, 9U);
  EXPECT_EQ(result.counters.terminal_measurements, 9U);
  EXPECT_EQ(result.counters.completed_measurements, 9U);
  EXPECT_EQ(result.counters.validated_measurements, 9U);

  ASSERT_EQ(result.loops.size(), 3U);
  EXPECT_EQ(result.loops[0].planned_order,
            (std::vector<GpuOperation>{GpuOperation::Read, GpuOperation::Write, GpuOperation::Copy}));
  EXPECT_EQ(result.loops[1].planned_order,
            (std::vector<GpuOperation>{GpuOperation::Write, GpuOperation::Copy, GpuOperation::Read}));
  EXPECT_EQ(result.loops[2].planned_order,
            (std::vector<GpuOperation>{GpuOperation::Copy, GpuOperation::Read, GpuOperation::Write}));
  for (const GpuLoopRecord& loop : result.loops) {
    EXPECT_EQ(loop.realized_order, loop.planned_order);
  }

  ASSERT_EQ(result.measurements.size(), 9U);
  for (const GpuMeasurement& measurement : result.measurements) {
    ASSERT_EQ(measurement.status, GpuMeasurementStatus::Measured);
    ASSERT_TRUE(measurement.value_gb_s.has_value());
    EXPECT_EQ(measurement.work_plan.passes, 2U);
    EXPECT_EQ(measurement.work_plan.dispatch_count, 2U);
    EXPECT_EQ(measurement.work_plan.measured_command_buffer_count, 1U);
    EXPECT_EQ(measurement.work_plan.measured_compute_encoder_count, 1U);
    EXPECT_EQ(measurement.timed.command_buffer_count, 1U);
    EXPECT_EQ(measurement.timed.compute_encoder_count, 1U);
    EXPECT_EQ(measurement.timed.dispatch_count, 2U);
    const size_t multiplier = measurement.operation == GpuOperation::Copy ? 2U : 1U;
    EXPECT_EQ(measurement.work_plan.exact_payload_bytes, config.buffer_size_bytes * 2U * multiplier);
  }

  for (const GpuOperationAggregate& aggregate : result.aggregates) {
    EXPECT_EQ(aggregate.values_gb_s.size(), 3U);
    EXPECT_EQ(aggregate.status, "complete");
    EXPECT_EQ(aggregate.stability_quality, "stable");
  }
  ASSERT_TRUE(result.aggregates[0].headline_gb_s.has_value());
  ASSERT_TRUE(result.aggregates[2].headline_gb_s.has_value());
  EXPECT_DOUBLE_EQ(*result.aggregates[2].headline_gb_s, *result.aggregates[0].headline_gb_s * 2.0);

  EXPECT_EQ(backend.phase_calls.size(), 9U * 4U);
  ASSERT_EQ(checkpoints.size(), 3U);
  EXPECT_EQ(checkpoints[0].status, GpuRunStatus::Partial);
  EXPECT_FALSE(checkpoints[0].results_complete);
  EXPECT_FALSE(checkpoints[0].run_accepted);
  EXPECT_EQ(checkpoints[0].snapshot_request, "progress");
  EXPECT_EQ(checkpoints[0].prior_file_writer_attempts, 0U);
  EXPECT_EQ(checkpoints[0].prior_successful_file_writes, 0U);
  EXPECT_EQ(checkpoints[1].status, GpuRunStatus::Partial);
  EXPECT_FALSE(checkpoints[1].results_complete);
  EXPECT_FALSE(checkpoints[1].run_accepted);
  EXPECT_EQ(checkpoints[1].snapshot_request, "progress");
  EXPECT_EQ(checkpoints[1].prior_file_writer_attempts, 1U);
  EXPECT_EQ(checkpoints[1].prior_successful_file_writes, 1U);
  EXPECT_EQ(checkpoints[2].status, GpuRunStatus::Complete);
  EXPECT_TRUE(checkpoints[2].results_complete);
  EXPECT_TRUE(checkpoints[2].run_accepted);
  EXPECT_EQ(checkpoints[2].snapshot_request, "terminal");
  EXPECT_EQ(checkpoints[2].prior_file_writer_attempts, 2U);
  EXPECT_EQ(checkpoints[2].prior_successful_file_writes, 2U);
  EXPECT_EQ(backend.lifecycle_log, (std::vector<std::string>{"initialize", "allocate", "release"}));
}

TEST(GpuRunnerTest, EnvironmentWarningScansEveryMeasurementSnapshot) {
  struct WarningCase {
    size_t snapshot_occurrence;
    bool low_power;
  };
  for (const WarningCase& warning_case : {WarningCase{18, false}, WarningCase{19, true}}) {
    FakeGpuBackend backend;
    const GpuEnvironmentSnapshot nominal = backend.environment;
    backend.environment_provider = [nominal, warning_case](size_t occurrence) {
      GpuEnvironmentSnapshot snapshot = nominal;
      if (occurrence == warning_case.snapshot_occurrence) {
        if (warning_case.low_power) {
          snapshot.low_power_mode_enabled = true;
        } else {
          snapshot.thermal_state = "serious";
        }
      }
      return snapshot;
    };
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };

    ASSERT_EQ(run_gpu_bandwidth_suite(explicit_config(), backend, result, hooks), EXIT_SUCCESS);
    EXPECT_EQ(result.environment_start.thermal_state, "nominal");
    EXPECT_FALSE(result.environment_start.low_power_mode_enabled);
    EXPECT_EQ(result.environment_end.thermal_state, "nominal");
    EXPECT_FALSE(result.environment_end.low_power_mode_enabled);
    ASSERT_EQ(result.measurements.size(), 9U);
    if (warning_case.low_power) {
      EXPECT_TRUE(result.measurements.back().environment_after.low_power_mode_enabled);
    } else {
      EXPECT_EQ(result.measurements.back().environment_before.thermal_state, "serious");
    }
    EXPECT_EQ(std::count(result.quality_warnings.begin(), result.quality_warnings.end(), "environment-not-nominal"), 1);
  }
}

TEST(GpuRunnerTest, StreamingCvThresholdIsInclusiveOnlyAtFivePercent) {
  struct CvCase {
    double symmetric_delta;
    bool noisy;
  };
  for (const CvCase& cv_case : {CvCase{5.0, false}, CvCase{5.1, true}}) {
    FakeGpuBackend backend;
    backend.duration_provider = [cv_case](const GpuBackendAttemptRequest& request, size_t operation_occurrence) {
      double desired_gb_s = 100.0;
      if (operation_occurrence == 1) {
        desired_gb_s -= cv_case.symmetric_delta;
      } else if (operation_occurrence == 3) {
        desired_gb_s += cv_case.symmetric_delta;
      }
      const size_t payload_multiplier = request.operation == GpuOperation::Copy ? 2U : 1U;
      const long double payload_bytes = static_cast<long double>(request.buffer_size_bytes) *
                                        static_cast<long double>(request.passes) *
                                        static_cast<long double>(payload_multiplier);
      return static_cast<double>(payload_bytes / (static_cast<long double>(desired_gb_s) * 1.0e9L));
    };
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };

    ASSERT_EQ(run_gpu_bandwidth_suite(explicit_config(), backend, result, hooks), EXIT_SUCCESS);
    for (const GpuOperationAggregate& aggregate : result.aggregates) {
      EXPECT_NEAR(aggregate.statistics.coefficient_of_variation_pct, cv_case.symmetric_delta, 1e-10);
      EXPECT_EQ(aggregate.stability_quality, cv_case.noisy ? "noisy" : "stable");
    }
    EXPECT_EQ(result.quality_warnings.size(), cv_case.noisy ? kGpuOperationCount : 0U);
  }
}

TEST(GpuRunnerTest, AutomaticCalibrationFreezesPlanAndPreservesPayloadCapQuality) {
  struct CalibrationCase {
    const char* name;
    double pilot_seconds;
    double trial_seconds;
    bool use_payload_cap;
    size_t expected_passes;
    const char* expected_quality;
  };
  for (const CalibrationCase& entry : {
           CalibrationCase{"pilot-and-trial-frozen", 0.010, 0.150, false, 15U, "within-target-window"},
           CalibrationCase{"payload-cap-quality-survives", 0.0001, 0.050, true, 0U, "payload-cap-below-target"},
       }) {
    SCOPED_TRACE(entry.name);
    FakeGpuBackend backend;
    backend.duration_provider = [entry](const GpuBackendAttemptRequest&, size_t operation_occurrence) {
      return operation_occurrence == 1 ? entry.pilot_seconds : entry.trial_seconds;
    };
    const GpuBandwidthConfig config = automatic_config();
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };

    ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    ASSERT_EQ(result.status, GpuRunStatus::Complete);
    for (GpuOperation operation : {GpuOperation::Read, GpuOperation::Write, GpuOperation::Copy}) {
      const size_t index = operation_index(operation);
      const GpuPassLimits limits = calculate_gpu_pass_limits(config.buffer_size_bytes, operation);
      const size_t passes = entry.use_payload_cap ? limits.effective_maximum_passes : entry.expected_passes;
      if (entry.use_payload_cap) ASSERT_TRUE(limits.payload_cap_is_limiting);
      ASSERT_EQ(result.calibration_attempts[index].size(), 2U);
      EXPECT_EQ(result.calibration_attempts[index][0].purpose, "pilot");
      EXPECT_EQ(result.calibration_attempts[index][0].passes, 1U);
      EXPECT_EQ(result.calibration_attempts[index][1].purpose, "duration-trial");
      EXPECT_EQ(result.calibration_attempts[index][1].passes, passes);
      EXPECT_EQ(result.calibration_attempts[index].back().duration_quality, entry.expected_quality);
      ASSERT_TRUE(result.work_plans[index].valid);
      EXPECT_EQ(result.work_plans[index].passes, passes);
      EXPECT_EQ(backend.timed_calls_by_operation[index], 5U);
    }
    for (const GpuMeasurement& measurement : result.measurements) {
      const size_t plan_index = operation_index(measurement.operation);
      EXPECT_EQ(measurement.work_plan.passes, result.work_plans[plan_index].passes);
      EXPECT_EQ(measurement.work_plan.plan_identity, result.work_plans[plan_index].plan_identity);
      EXPECT_EQ(measurement.duration_quality, entry.expected_quality);
    }
  }
}

TEST(GpuRunnerTest, AutomaticCalibrationUsesBothCorrectionTrialsAtMost) {
  FakeGpuBackend backend;
  backend.duration_provider = [](const GpuBackendAttemptRequest&, size_t operation_occurrence) {
    switch (operation_occurrence) {
      case 1:
        return 0.010;
      case 2:
        return 0.050;
      case 3:
      case 4:
        return 0.300;
      default:
        return 0.150;
    }
  };
  const GpuBandwidthConfig config = automatic_config();
  GpuRunResult result;
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = []() { return false; };

  ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
  ASSERT_EQ(result.status, GpuRunStatus::Complete);
  for (GpuOperation operation : {GpuOperation::Read, GpuOperation::Write, GpuOperation::Copy}) {
    const size_t index = operation_index(operation);
    const GpuPassLimits limits = calculate_gpu_pass_limits(config.buffer_size_bytes, operation);
    const size_t pilot = calculate_gpu_pilot_passes(limits);
    const size_t duration_trial = calculate_gpu_calibrated_passes(0.010, pilot, limits);
    const size_t correction_one = calculate_gpu_calibrated_passes(0.050, duration_trial, limits);
    const size_t correction_two = calculate_gpu_calibrated_passes(0.300, correction_one, limits);
    const std::array<size_t, 4> expected_passes = {pilot, duration_trial, correction_one, correction_two};
    const std::array<std::string, 4> expected_purposes = {"pilot", "duration-trial", "correction-trial-1",
                                                          "correction-trial-2"};

    ASSERT_EQ(result.calibration_attempts[index].size(), expected_passes.size());
    for (size_t attempt_index = 0; attempt_index < expected_passes.size(); ++attempt_index) {
      EXPECT_EQ(result.calibration_attempts[index][attempt_index].purpose, expected_purposes[attempt_index]);
      EXPECT_EQ(result.calibration_attempts[index][attempt_index].passes, expected_passes[attempt_index]);
    }
    EXPECT_EQ(result.calibration_attempts[index].back().duration_quality, "above-target-window");
    EXPECT_EQ(result.work_plans[index].passes, correction_two);
    EXPECT_EQ(backend.timed_calls_by_operation[index], 7U);
  }
}

TEST(GpuRunnerTest, CalibrationFailureFinalizesTailByPendingStopState) {
  for (bool pending_stop : {false, true}) {
    SCOPED_TRACE(pending_stop ? "pending-stop" : "no-stop");
    FakeGpuBackend backend;
    bool stop = false;
    backend.timed_mutator = [](const GpuBackendAttemptRequest&, size_t, GpuTimedResult& timed) {
      timed.status = GpuBackendStatus::Failed;
      timed.command_status = GpuCommandStatus::Error;
      timed.reason_code = "calibration-timed-command-failed";
    };
    backend.phase_hook = [&](const std::string& phase, size_t occurrence, const GpuBackendAttemptRequest&) {
      if (pending_stop && phase == "timed" && occurrence == 1) {
        stop = true;
      }
    };
    const GpuBandwidthConfig config = automatic_config(pending_stop ? 2 : 3);
    GpuRunResult result;
    Json checkpoint;
    size_t checkpoint_calls = 0;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = [&]() { return stop; };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      ++checkpoint_calls;
      checkpoint = build_gpu_bandwidth_json(config, snapshot);
      return EXIT_SUCCESS;
    };

    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "calibration-timed-command-failed");
    EXPECT_EQ(result.interruption_requested, pending_stop);
    EXPECT_EQ(result.counters.attempted_measurements, 0U);
    EXPECT_EQ(result.counters.completed_measurements, 0U);
    // The allocation succeeded, so this failed run keeps its complete schedule.
    const size_t expected_rows = config.loop_count * kGpuOperationCount;
    EXPECT_EQ(result.counters.planned_loops, config.loop_count);
    EXPECT_EQ(result.counters.planned_measurements, expected_rows);
    EXPECT_EQ(result.counters.terminal_measurements, expected_rows);
    ASSERT_EQ(result.loops.size(), config.loop_count);
    ASSERT_EQ(result.measurements.size(), expected_rows);
    ASSERT_EQ(result.calibration_attempts[0].size(), 1U);
    EXPECT_FALSE(result.calibration_attempts[0][0].valid);
    ASSERT_EQ(checkpoint_calls, 1U);
    ASSERT_EQ(checkpoint["measurements"].size(), expected_rows);
    ASSERT_EQ(checkpoint["loop_records"].size(), config.loop_count);
    EXPECT_EQ(checkpoint["counters"]["planned_measurements"], expected_rows);
    EXPECT_EQ(checkpoint["backend"]["allocation"]["status"], "success");
    for (const Json& measurement : checkpoint["measurements"]) {
      EXPECT_EQ(measurement["status"], pending_stop ? "interrupted" : "failed");
      EXPECT_TRUE(measurement["value_gb_s"].is_null());
    }
    if (pending_stop) {
      expect_unstarted_interrupted_tail(result, 0);
    } else {
      expect_unstarted_failed_tail(result, 0);
    }
  }
}

TEST(GpuRunnerTest, ProductionFinalSaveFailureWinsCalibrationFailureOrException) {
  for (bool throw_from_hook : {false, true}) {
    SCOPED_TRACE(throw_from_hook);
    FakeGpuBackend backend;
    GpuBandwidthConfig config = throw_from_hook ? explicit_config(1) : automatic_config();
    config.output_file = "/tmp/" + std::string(5000, 'x') + "/gpu.json";
    GpuRunnerTestHooks hooks;
    if (throw_from_hook) {
      hooks.stop_requested = []() -> bool { throw std::runtime_error("injected-stop-failure"); };
    } else {
      backend.timed_mutator = [](const GpuBackendAttemptRequest&, size_t, GpuTimedResult& timed) {
        timed.status = GpuBackendStatus::Failed;
        timed.command_status = GpuCommandStatus::Error;
        timed.reason_code = "calibration-timed-command-failed";
      };
    }
    GpuRunResult result;
    testing::internal::CaptureStderr();
    const int status = run_gpu_bandwidth_suite(config, backend, result, hooks);
    const std::string error = testing::internal::GetCapturedStderr();
    EXPECT_EQ(status, EXIT_FAILURE);
    EXPECT_NE(error.find("Failed to write file"), std::string::npos);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "checkpoint-write-failed");
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_TRUE(result.checkpoint_failed);
  }
}

TEST(GpuRunnerTest, RunnerExceptionCarriesScheduleOnlyAfterAllocation) {
  {
    SCOPED_TRACE("before-allocation");
    // Provenance capture is the only step before allocation that can throw. This arm pins the header of that
    // document: the requested loop count, the three operation identities, an unavailable manifest, and no schedule.
    FakeGpuBackend backend;
    const GpuBandwidthConfig config = explicit_config(3);
    GpuRunResult result;
    Json checkpoint;
    size_t checkpoint_calls = 0;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    hooks.build_manifest = []() -> Json { throw std::runtime_error("injected-manifest-failure"); };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      ++checkpoint_calls;
      checkpoint = build_gpu_bandwidth_json(config, snapshot);
      return EXIT_SUCCESS;
    };

    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "runner-exception");
    EXPECT_FALSE(result.run_accepted);
    EXPECT_TRUE(backend.lifecycle_log.empty());
    EXPECT_TRUE(result.loops.empty());
    EXPECT_TRUE(result.measurements.empty());
    ASSERT_EQ(checkpoint_calls, 1U);
    EXPECT_EQ(checkpoint["build_manifest"]["status"], "unavailable");
    expect_unresolved_json_operation_identity(checkpoint);
    expect_json_without_schedule(checkpoint, config.loop_count, "allocation-not-attempted");
  }
  {
    SCOPED_TRACE("after-allocation");
    FakeGpuBackend backend;
    // Automatic calibration checks the stop hook before its first pilot attempt, so the injected exception is the
    // first event after a successful allocation and no work plan is frozen yet.
    const GpuBandwidthConfig config = automatic_config(2);
    GpuRunResult result;
    Json checkpoint;
    size_t checkpoint_calls = 0;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() -> bool { throw std::runtime_error("injected-stop-failure"); };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      ++checkpoint_calls;
      checkpoint = build_gpu_bandwidth_json(config, snapshot);
      return EXIT_SUCCESS;
    };

    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "runner-exception");
    EXPECT_FALSE(result.run_accepted);
    ASSERT_EQ(result.loops.size(), 2U);
    ASSERT_EQ(result.measurements.size(), 6U);
    EXPECT_EQ(result.counters.planned_measurements, 6U);
    EXPECT_EQ(result.counters.terminal_measurements, 6U);
    EXPECT_EQ(result.counters.attempted_measurements, 0U);
    expect_unstarted_failed_tail(result, 0);
    for (const auto& attempts : result.calibration_attempts) {
      EXPECT_TRUE(attempts.empty());
    }
    ASSERT_EQ(checkpoint_calls, 1U);
    EXPECT_EQ(checkpoint["measurements"].size(), 6U);
    EXPECT_EQ(checkpoint["loop_records"].size(), 2U);
    EXPECT_EQ(checkpoint["counters"]["planned_measurements"], 6U);
    EXPECT_EQ(checkpoint["backend"]["allocation"]["status"], "success");
    EXPECT_EQ(backend.lifecycle_log, (std::vector<std::string>{"initialize", "allocate", "release"}));
  }
}

TEST(GpuRunnerTest, InvalidTimerAndAccumulatorMismatchRejectMeasurement) {
  for (double elapsed : {0.0, std::numeric_limits<double>::quiet_NaN()}) {
    SCOPED_TRACE(elapsed);
    FakeGpuBackend backend;
    backend.timed_mutator = [elapsed](const GpuBackendAttemptRequest&, size_t, GpuTimedResult& timed) {
      timed.gpu_elapsed_seconds = elapsed;
      timed.gpu_end_seconds = timed.gpu_start_seconds;
    };
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };

    EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(1), backend, result, hooks), EXIT_FAILURE);
    ASSERT_EQ(result.status, GpuRunStatus::Failed);
    ASSERT_EQ(result.measurements[0].status, GpuMeasurementStatus::Invalid);
    EXPECT_EQ(result.measurements[0].reason_code, "invalid-gpu-timestamp");
    EXPECT_FALSE(result.measurements[0].value_gb_s.has_value());
    EXPECT_EQ(result.measurements[0].validation.validation_status, GpuValidationStatus::NotRunTimerInvalid);
    EXPECT_EQ(backend.validation_calls, 0U);
    EXPECT_EQ(result.counters.completed_measurements, 1U);
    EXPECT_EQ(result.counters.validated_measurements, 0U);
    EXPECT_EQ(result.counters.attempted_measurements, 1U);
    EXPECT_EQ(result.counters.terminal_measurements, result.counters.planned_measurements);
    expect_unstarted_failed_tail(result, 1);
    const Json output = build_gpu_bandwidth_json(explicit_config(1), result);
    EXPECT_EQ(output["measurements"][0]["status"], "invalid");
    EXPECT_TRUE(output["measurements"][0]["value_gb_s"].is_null());
    if (std::isfinite(elapsed)) {
      EXPECT_DOUBLE_EQ(output["measurements"][0]["timed"]["gpu_elapsed_seconds"].get<double>(), elapsed);
    } else {
      EXPECT_TRUE(output["measurements"][0]["timed"]["gpu_elapsed_seconds"].is_null());
    }
    for (size_t index = 1; index < output["measurements"].size(); ++index) {
      EXPECT_EQ(output["measurements"][index]["status"], "failed");
      EXPECT_EQ(output["measurements"][index]["reason_code"], "not-run-after-runtime-failure");
      EXPECT_TRUE(output["measurements"][index]["value_gb_s"].is_null());
      EXPECT_EQ(output["measurements"][index]["warmup"]["status"], "not-run");
      EXPECT_EQ(output["measurements"][index]["warmup"]["command_buffer_status"], "not-run");
    }
    EXPECT_TRUE(output["aggregates"]["read"]["headline_gb_s"].is_null());
    EXPECT_TRUE(output["aggregates"]["read"]["statistics"].is_null());
  }

  {
    SCOPED_TRACE("timed-accumulator-mismatch");
    FakeGpuBackend backend;
    backend.timed_mutator = [](const GpuBackendAttemptRequest&, size_t, GpuTimedResult& timed) {
      ++timed.actual_accumulator.first;
    };
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };

    EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(1), backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.measurements[0].status, GpuMeasurementStatus::Invalid);
    EXPECT_EQ(result.measurements[0].reason_code, "timed-accumulator-mismatch");
    EXPECT_EQ(backend.validation_calls, 1U);
    EXPECT_FALSE(result.measurements[0].value_gb_s.has_value());
  }
}

TEST(GpuRunnerTest, StopLifecycleInterruptsBeforeWarmupLastTaskAndCheckpoint) {
  enum class StopTrigger { BeforeTask, DuringWarmup, InLastTask, InFirstCheckpoint };
  struct StopCase {
    const char* name;
    StopTrigger trigger;
    size_t loops;
    GpuRunStatus expected_status;
    bool expected_interruption;
    bool expected_results_complete;
    bool expected_run_accepted;
    size_t expected_phases;
    size_t expected_validations;
    size_t expected_timed;
    size_t expected_attempted;
    size_t expected_completed;
    size_t expected_loops;
    size_t expected_checkpoints;
    bool expected_order_balance;
  };
  for (const StopCase& entry : {
           StopCase{"before-task", StopTrigger::BeforeTask, 2, GpuRunStatus::Interrupted, true, false, false, 0, 0, 0,
                    0, 0, 0, 1, false},
           StopCase{"during-warmup", StopTrigger::DuringWarmup, 2, GpuRunStatus::Interrupted, true, false, false, 4, 1,
                    1, 1, 1, 0, 1, false},
           StopCase{"in-last-task", StopTrigger::InLastTask, 3, GpuRunStatus::Complete, false, true, true, 36, 9, 9, 9,
                    9, 3, 3, true},
           StopCase{"in-checkpoint", StopTrigger::InFirstCheckpoint, 2, GpuRunStatus::Interrupted, true, false, false, 12,
                    3, 3, 3, 3, 1, 2, false},
       }) {
    SCOPED_TRACE(entry.name);
    FakeGpuBackend backend;
    bool stop = entry.trigger == StopTrigger::BeforeTask;
    if (entry.trigger == StopTrigger::DuringWarmup) {
      backend.phase_hook = [&](const std::string& phase, size_t occurrence, const GpuBackendAttemptRequest&) {
        EXPECT_TRUE(backend.resources_allocated) << phase;
        if (phase == "warmup" && occurrence == 1) stop = true;
      };
    } else if (entry.trigger == StopTrigger::InLastTask) {
      backend.phase_hook = [&](const std::string& phase, size_t occurrence, const GpuBackendAttemptRequest&) {
        if (phase == "validation" && occurrence == 9) stop = true;
      };
    }
    GpuRunResult result;
    std::vector<GpuRunResult> checkpoints;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = [&]() { return stop; };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      checkpoints.push_back(snapshot);
      if (entry.trigger == StopTrigger::InFirstCheckpoint && checkpoints.size() == 1) stop = true;
      return EXIT_SUCCESS;
    };

    EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(entry.loops), backend, result, hooks), EXIT_SUCCESS);
    EXPECT_EQ(result.status, entry.expected_status);
    EXPECT_EQ(result.interruption_requested, entry.expected_interruption);
    EXPECT_EQ(result.results_complete, entry.expected_results_complete);
    EXPECT_EQ(result.run_accepted, entry.expected_run_accepted);
    EXPECT_EQ(result.operation_order_balance_complete, entry.expected_order_balance);
    EXPECT_FALSE(backend.resources_allocated);
    EXPECT_EQ(backend.phase_calls.size(), entry.expected_phases);
    EXPECT_EQ(backend.validation_calls, entry.expected_validations);
    EXPECT_EQ(backend.timed_calls, entry.expected_timed);
    EXPECT_EQ(result.counters.attempted_measurements, entry.expected_attempted);
    EXPECT_EQ(result.counters.completed_measurements, entry.expected_completed);
    EXPECT_EQ(result.counters.validated_measurements, entry.expected_completed);
    EXPECT_EQ(result.counters.completed_loops, entry.expected_loops);
    EXPECT_EQ(result.counters.terminal_measurements, entry.loops * kGpuOperationCount);
    expect_interrupted_tail(result, entry.expected_completed);
    ASSERT_EQ(checkpoints.size(), entry.expected_checkpoints);
    EXPECT_EQ(checkpoints.back().status, entry.expected_status);
    if (entry.trigger == StopTrigger::DuringWarmup) {
      EXPECT_EQ(checkpoints[0].snapshot_request, "terminal");
      EXPECT_EQ(checkpoints[0].measurements[0].status, GpuMeasurementStatus::Measured);
    } else if (entry.trigger == StopTrigger::InLastTask) {
      EXPECT_EQ(checkpoints[0].snapshot_request, "progress");
      EXPECT_EQ(checkpoints[1].snapshot_request, "progress");
      EXPECT_EQ(checkpoints[2].snapshot_request, "terminal");
      EXPECT_TRUE(checkpoints[2].run_accepted);
    } else if (entry.trigger == StopTrigger::InFirstCheckpoint) {
      EXPECT_EQ(checkpoints[0].status, GpuRunStatus::Partial);
      EXPECT_EQ(checkpoints[0].snapshot_request, "progress");
      EXPECT_EQ(checkpoints[0].measurements[0].status, GpuMeasurementStatus::Measured);
      EXPECT_EQ(checkpoints[0].measurements[2].status, GpuMeasurementStatus::Measured);
      EXPECT_EQ(checkpoints[0].measurements[3].status, GpuMeasurementStatus::NotRun);
      EXPECT_EQ(checkpoints[1].snapshot_request, "terminal");
      EXPECT_EQ(checkpoints[1].prior_file_writer_attempts, 1U);
      EXPECT_EQ(checkpoints[1].prior_successful_file_writes, 1U);
      expect_interrupted_tail(checkpoints[1], 3);
    }
  }
}

TEST(GpuRunnerTest, RuntimeFailuresAndCheckpointFailuresHonorPrecedenceOverStop) {
  for (bool validation_failure : {false, true}) {
    SCOPED_TRACE(validation_failure ? "validation-mismatch" : "timed-failure");
    FakeGpuBackend backend;
    bool stop = false;
    const char* phase = validation_failure ? "validation" : "timed";
    const char* reason = validation_failure ? "final-checksum-mismatch" : "timed-command-failed";
    if (validation_failure) {
      backend.validation_mutator = [](const GpuBackendAttemptRequest&, size_t, GpuValidationResult& validation) {
        validation.validation_status = GpuValidationStatus::Mismatch;
        validation.reason_code = "final-checksum-mismatch";
        ++validation.actual_final_checksum.first;
      };
    } else {
      backend.timed_mutator = [](const GpuBackendAttemptRequest&, size_t, GpuTimedResult& timed) {
        timed.status = GpuBackendStatus::Failed;
        timed.command_status = GpuCommandStatus::Error;
        timed.reason_code = "timed-command-failed";
      };
    }
    backend.phase_hook = [&](const std::string& current, size_t occurrence, const GpuBackendAttemptRequest&) {
      if (current == phase && occurrence == 1) stop = true;
    };
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = [&]() { return stop; };
    EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(2), backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, reason);
    EXPECT_TRUE(result.interruption_requested);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_FALSE(result.checkpoint_failed);
    ASSERT_FALSE(result.measurements.empty());
    EXPECT_EQ(result.measurements[0].status,
              validation_failure ? GpuMeasurementStatus::Invalid : GpuMeasurementStatus::Failed);
    EXPECT_EQ(result.measurements[0].reason_code, reason);
    EXPECT_FALSE(result.measurements[0].value_gb_s.has_value());
    EXPECT_EQ(backend.timed_calls, 1U);
    EXPECT_EQ(backend.validation_calls, validation_failure ? 1U : 0U);
    EXPECT_EQ(result.counters.attempted_measurements, 1U);
    EXPECT_EQ(result.counters.completed_measurements, validation_failure ? 1U : 0U);
    expect_unstarted_interrupted_tail(result, 1);
  }

  for (bool pending_stop : {false, true}) {
    SCOPED_TRACE(pending_stop ? "checkpoint-failure-pending-stop" : "checkpoint-failure-no-stop");
    FakeGpuBackend backend;
    bool stop = false;
    GpuRunResult result;
    size_t checkpoint_calls = 0;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = [&]() { return stop; };
    hooks.checkpoint = [&](const GpuRunResult&) {
      ++checkpoint_calls;
      stop = pending_stop;
      return EXIT_FAILURE;
    };

    EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(2), backend, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(checkpoint_calls, 1U);
    EXPECT_EQ(backend.timed_calls, 3U);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "checkpoint-write-failed");
    EXPECT_EQ(result.interruption_requested, pending_stop);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_TRUE(result.checkpoint_failed);
    EXPECT_EQ(result.counters.attempted_measurements, 3U);
    EXPECT_EQ(result.counters.completed_measurements, 3U);
    EXPECT_EQ(result.counters.terminal_measurements, result.counters.planned_measurements);
    if (pending_stop) {
      expect_unstarted_interrupted_tail(result, 3);
    } else {
      expect_unstarted_failed_tail(result, 3);
    }
  }
}

TEST(GpuRunnerTest, FileAndStdoutSessionsPreserveCheckpointStopRaceAndFailureCadence) {
  {
    SCOPED_TRACE("file-and-stdout-stop-race");
    TemporaryGpuJsonFile file_target("checkpoint_stop_race");

    FakeGpuBackend file_backend;
    GpuBandwidthConfig file_config = explicit_config(2);
    file_config.output_file = file_target.path().string();
    GpuRunResult file_result;
    size_t file_stop_reads = 0;
    GpuRunnerTestHooks file_hooks;
    file_hooks.stop_requested = [&]() { return ++file_stop_reads >= 3; };
    int file_status = EXIT_FAILURE;
    {
      JsonOutputSession file_session(
          make_json_output_target(file_config.output_file, JsonFilePathPolicy::PreserveRaw));
      file_status = run_gpu_bandwidth_suite(file_config, file_backend, file_result, file_session, file_hooks);
    }

    FakeGpuBackend stdout_backend;
    GpuBandwidthConfig stdout_config = explicit_config(2);
    stdout_config.output_file = "-";
    GpuRunResult stdout_result;
    size_t stdout_stop_reads = 0;
    GpuRunnerTestHooks stdout_hooks;
    stdout_hooks.stop_requested = [&]() { return ++stdout_stop_reads >= 3; };
    int stdout_status = EXIT_FAILURE;
    testing::internal::CaptureStdout();
    {
      JsonOutputSession stdout_session(
          make_json_output_target(stdout_config.output_file, JsonFilePathPolicy::PreserveRaw));
      stdout_status = run_gpu_bandwidth_suite(stdout_config, stdout_backend, stdout_result, stdout_session,
                                              stdout_hooks);
    }
    const std::string stdout_text = testing::internal::GetCapturedStdout();

    EXPECT_EQ(file_status, EXIT_SUCCESS);
    EXPECT_EQ(stdout_status, EXIT_SUCCESS);
    EXPECT_EQ(file_stop_reads, 3U);
    EXPECT_EQ(stdout_stop_reads, 3U);
    EXPECT_TRUE(stdout_text.empty());
    expect_same_gpu_terminal_state(stdout_result, file_result);
    EXPECT_EQ(file_result.status, GpuRunStatus::Interrupted);
    EXPECT_EQ(file_result.counters.attempted_measurements, 1U);
    expect_interrupted_tail(file_result, 1);

    std::ifstream input(file_target.path());
    ASSERT_TRUE(input.is_open());
    Json persisted;
    input >> persisted;
    ASSERT_TRUE(input.good() || input.eof());
    EXPECT_EQ(persisted["schema_version"], Constants::GPU_JSON_SCHEMA_VERSION);
    EXPECT_EQ(persisted["status"], "interrupted");
    EXPECT_FALSE(persisted["results_complete"].get<bool>());
    EXPECT_FALSE(persisted["run_accepted"].get<bool>());
    EXPECT_EQ(persisted["checkpoint_lifecycle"]["current_request"], "terminal");
    EXPECT_EQ(persisted["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0U);
    EXPECT_FALSE(persisted["checkpoint_lifecycle"]["checkpoint_failed"].get<bool>());
    EXPECT_FALSE(std::filesystem::exists(file_target.path().string() + ".tmp"));
  }

  {
    SCOPED_TRACE("file-session-checkpoint-failure-cadence");
    TemporaryGpuJsonFile blocking_parent("checkpoint_failure_parent");
    {
      std::ofstream blocker(blocking_parent.path());
      ASSERT_TRUE(blocker.is_open());
      blocker << "not a directory";
      ASSERT_TRUE(blocker.good());
    }

    FakeGpuBackend backend;
    GpuBandwidthConfig config = explicit_config(2);
    config.output_file = (blocking_parent.path() / "result.json").string();
    GpuRunResult result;
    size_t stop_reads = 0;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = [&]() {
      ++stop_reads;
      return false;
    };

    int status = EXIT_SUCCESS;
    testing::internal::CaptureStderr();
    {
      JsonOutputSession session(make_json_output_target(config.output_file, JsonFilePathPolicy::PreserveRaw));
      status = run_gpu_bandwidth_suite(config, backend, result, session, hooks);
    }
    const std::string errors = testing::internal::GetCapturedStderr();

    size_t diagnostic_count = 0;
    size_t offset = 0;
    const std::string write_failure_prefix =
        Messages::error_prefix() + Messages::error_file_write_failed(config.output_file + ".tmp", "");
    while ((offset = errors.find(write_failure_prefix, offset)) != std::string::npos) {
      ++diagnostic_count;
      offset += write_failure_prefix.size();
    }

    EXPECT_EQ(status, EXIT_FAILURE);
    EXPECT_EQ(result.status, GpuRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "checkpoint-write-failed");
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_TRUE(result.checkpoint_failed);
    EXPECT_EQ(result.counters.attempted_measurements, 3U);
    EXPECT_EQ(backend.timed_calls, 3U);
    EXPECT_EQ(stop_reads, 7U);
    EXPECT_EQ(diagnostic_count, 1U);
  }
}

TEST(GpuRunnerTest, BoundedLoopCheckpointsFollowCeilNDiv8AcrossN1N3N9) {
  struct CadenceCase {
    size_t loops;
    size_t expected_interval;
    size_t expected_progress_count;
  };
  for (const CadenceCase& entry : {
           CadenceCase{1U, 1U, 0U},
           CadenceCase{3U, 1U, 2U},
           CadenceCase{9U, 2U, 4U},
       }) {
    SCOPED_TRACE(::testing::Message() << "loops=" << entry.loops);
    FakeGpuBackend backend;
    const GpuBandwidthConfig config = explicit_config(entry.loops);
    GpuRunResult result;
    std::vector<Json> snapshots;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    hooks.checkpoint = [&](const GpuRunResult& snapshot) {
      snapshots.push_back(build_gpu_bandwidth_json(config, snapshot));
      return EXIT_SUCCESS;
    };

    ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    EXPECT_EQ(result.status, GpuRunStatus::Complete);
    EXPECT_TRUE(result.results_complete);
    EXPECT_TRUE(result.run_accepted);
    EXPECT_EQ(result.snapshot_interval_loops, entry.expected_interval);
    ASSERT_EQ(snapshots.size(), entry.expected_progress_count + 1U);

    for (size_t index = 0; index < entry.expected_progress_count; ++index) {
      const Json& progress = snapshots[index];
      EXPECT_EQ(progress["status"], "partial");
      EXPECT_FALSE(progress["results_complete"].get<bool>());
      EXPECT_FALSE(progress["run_accepted"].get<bool>());
      EXPECT_EQ(progress["checkpoint_lifecycle"]["current_request"], "progress");
      EXPECT_EQ(progress["checkpoint_lifecycle"]["snapshot_interval_loops"], entry.expected_interval);
      EXPECT_EQ(progress["checkpoint_lifecycle"]["prior_file_writer_attempts"], index);
      EXPECT_EQ(progress["checkpoint_lifecycle"]["prior_successful_file_writes"], index);
    }

    const Json& terminal = snapshots.back();
    EXPECT_EQ(terminal["status"], "complete");
    EXPECT_TRUE(terminal["results_complete"].get<bool>());
    EXPECT_TRUE(terminal["run_accepted"].get<bool>());
    EXPECT_EQ(terminal["checkpoint_lifecycle"]["current_request"], "terminal");
    EXPECT_EQ(terminal["checkpoint_lifecycle"]["snapshot_interval_loops"], entry.expected_interval);
    EXPECT_EQ(terminal["checkpoint_lifecycle"]["prior_file_writer_attempts"], entry.expected_progress_count);
    EXPECT_EQ(terminal["checkpoint_lifecycle"]["prior_successful_file_writes"], entry.expected_progress_count);
    EXPECT_FALSE(terminal["checkpoint_lifecycle"]["checkpoint_failed"].get<bool>());
  }
}

TEST(GpuRunnerTest, StdoutSessionSkipsIntermediateCheckpointsLazilyEvenForNineLoops) {
  FakeGpuBackend backend;
  GpuBandwidthConfig config = explicit_config(9);
  config.output_file = "-";
  GpuRunResult result;
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = []() { return false; };

  size_t attempts = 99U;
  size_t successes = 99U;
  int status = EXIT_FAILURE;
  testing::internal::CaptureStdout();
  {
    JsonOutputSession session(make_json_output_target(config.output_file, JsonFilePathPolicy::PreserveRaw));
    status = run_gpu_bandwidth_suite(config, backend, result, session, hooks);
    attempts = session.file_writer_attempts();
    successes = session.successful_file_writes();
  }
  const std::string stdout_text = testing::internal::GetCapturedStdout();

  EXPECT_EQ(status, EXIT_SUCCESS);
  EXPECT_TRUE(stdout_text.empty());
  EXPECT_EQ(attempts, 0U);
  EXPECT_EQ(successes, 0U);
  EXPECT_EQ(result.snapshot_interval_loops, 2U);
  EXPECT_EQ(result.snapshot_request, "terminal");
  EXPECT_EQ(result.prior_file_writer_attempts, 0U);
  EXPECT_EQ(result.prior_successful_file_writes, 0U);
  EXPECT_TRUE(result.results_complete);
  EXPECT_TRUE(result.run_accepted);

  const Json serialized = build_gpu_bandwidth_json(config, result);
  EXPECT_EQ(serialized["checkpoint_lifecycle"]["current_request"], "terminal");
  EXPECT_EQ(serialized["checkpoint_lifecycle"]["snapshot_interval_loops"], 2U);
  EXPECT_EQ(serialized["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0U);
  EXPECT_EQ(serialized["checkpoint_lifecycle"]["prior_successful_file_writes"], 0U);
  EXPECT_TRUE(serialized["checkpoint_lifecycle"]["stdout_intermediate_checkpoints_are_lazy"].get<bool>());
  EXPECT_TRUE(serialized["run_accepted"].get<bool>());
}

TEST(GpuRunnerTest, TerminalCheckpointFailureOverridesCompleteMeasurementsAndIsNotRetried) {
  FakeGpuBackend backend;
  const GpuBandwidthConfig config = explicit_config(1);
  GpuRunResult result;
  size_t checkpoint_calls = 0;
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = []() { return false; };
  hooks.checkpoint = [&](const GpuRunResult& snapshot) {
    ++checkpoint_calls;
    EXPECT_EQ(snapshot.snapshot_request, "terminal");
    EXPECT_TRUE(snapshot.results_complete);
    return EXIT_FAILURE;
  };

  EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_FAILURE);
  EXPECT_EQ(checkpoint_calls, 1U);
  EXPECT_EQ(backend.lifecycle_log, (std::vector<std::string>{"initialize", "allocate", "release"}));
  EXPECT_EQ(result.counters.validated_measurements, 3U);
  EXPECT_EQ(result.counters.planned_measurements, 3U);
  EXPECT_TRUE(result.checkpoint_failed);
  EXPECT_EQ(result.status, GpuRunStatus::Failed);
  EXPECT_EQ(result.reason_code, "checkpoint-write-failed");
  EXPECT_TRUE(result.results_complete);
  EXPECT_FALSE(result.run_accepted);

  const Json serialized = build_gpu_bandwidth_json(config, result);
  EXPECT_EQ(serialized["status"], "failed");
  EXPECT_EQ(serialized["reason_code"], "checkpoint-write-failed");
  EXPECT_TRUE(serialized["results_complete"].get<bool>());
  EXPECT_FALSE(serialized["run_accepted"].get<bool>());
  EXPECT_TRUE(serialized["checkpoint_lifecycle"]["checkpoint_failed"].get<bool>());
}

TEST(GpuRunnerTest, BuildManifestHookOverridesRuntimeProvenanceDeterministically) {
  const std::string fake_sha(64, 'c');
  {
    SCOPED_TRACE("injected-build-manifest");
    FakeGpuBackend backend;
    const GpuBandwidthConfig config = explicit_config(1);
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    hooks.build_manifest = [&fake_sha]() {
      return Json{{"manifest_version", 1},
                  {"status", "complete"},
                  {"reason_code", "ok"},
                  {"binary_sha256", fake_sha},
                  {"git_commit", "deadbeef"},
                  {"git_dirty", false},
                  {"compiler", "clang++"},
                  {"compile_flags", "-std=c++17"},
                  {"link_flags", "-framework Metal"},
                  {"target_arch", "arm64"},
                  {"sdk", "macosx"},
                  {"min_os", "14.0"}};
    };

    ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    ASSERT_EQ(result.build_manifest.size(), 12U);
    EXPECT_EQ(result.build_manifest["binary_sha256"], fake_sha);
    EXPECT_EQ(result.build_manifest["git_commit"], "deadbeef");
    const Json serialized = build_gpu_bandwidth_json(config, result);
    EXPECT_EQ(serialized["build_manifest"], result.build_manifest);
  }

  {
    SCOPED_TRACE("default-runtime-build-manifest");
    FakeGpuBackend backend;
    const GpuBandwidthConfig config = explicit_config(1);
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };

    ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    ASSERT_EQ(result.build_manifest.size(), 12U);
    EXPECT_EQ(result.build_manifest["manifest_version"], 1);
    EXPECT_TRUE(result.build_manifest.contains("binary_sha256"));
  }
}

TEST(GpuRunnerTest, MidRunInterruptionStopsBeforeFinalTask) {
  FakeGpuBackend backend;
  bool stop = false;
  backend.phase_hook = [&](const std::string& phase, size_t occurrence, const GpuBackendAttemptRequest&) {
    if (phase == "validation" && occurrence == 4) {
      stop = true;
    }
  };
  GpuRunResult result;
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = [&]() { return stop; };

  EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(3), backend, result, hooks), EXIT_SUCCESS);
  EXPECT_EQ(result.status, GpuRunStatus::Interrupted);
  EXPECT_EQ(result.reason_code, "interruption-requested");
  EXPECT_TRUE(result.interruption_requested);
  EXPECT_FALSE(result.results_complete);
  EXPECT_FALSE(result.run_accepted);
  EXPECT_EQ(result.counters.validated_measurements, 4U);
  expect_interrupted_tail(result, 4);
}

TEST(GpuJsonTest, SchemaV2SerializesExactFieldsAndSeparatesRawNSError) {
  {
    SCOPED_TRACE("complete-schema-v2");
    FakeGpuBackend backend;
    GpuBandwidthConfig config = explicit_config();
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    ASSERT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    const Json output = build_gpu_bandwidth_json(config, result);

    EXPECT_EQ(output["schema_version"], 2);
    EXPECT_EQ(output["mode"], "gpu_bandwidth");
    EXPECT_EQ(output["methodology_version"], Constants::GPU_METHODOLOGY_VERSION);
    ASSERT_TRUE(output["component_identities"].is_object());
    EXPECT_EQ(output["component_identities"]["version"], Constants::GPU_COMPONENT_IDENTITY_VERSION);
    EXPECT_EQ(output["component_identities"]["kernel_revision"], "fake-kernel-v1");
    EXPECT_EQ(output["component_identities"]["msl_language_version"], Constants::GPU_MSL_LANGUAGE_VERSION);
    EXPECT_EQ(output["component_identities"]["timed_accumulator_algorithm"],
              Constants::GPU_TIMED_ACCUMULATOR_ALGORITHM);
    EXPECT_EQ(output["component_identities"]["final_checksum_algorithm"], Constants::GPU_FINAL_CHECKSUM_ALGORITHM);
    EXPECT_EQ(output["component_identities"]["run_policy_version"], Constants::GPU_RUN_POLICY_VERSION);
    ASSERT_TRUE(output["software"].is_object());
    EXPECT_EQ(output["software"]["version"], SOFTVERSION);
    EXPECT_FALSE(output["software"]["timestamp"].get<std::string>().empty());
    ASSERT_TRUE(output["build_manifest"].is_object());
    EXPECT_EQ(output["build_manifest"].size(), 12U);
    EXPECT_EQ(output["build_manifest"]["manifest_version"], 1);
    ASSERT_TRUE(output["checkpoint_lifecycle"].is_object());
    EXPECT_EQ(output["checkpoint_lifecycle"].size(), 10U);
    EXPECT_EQ(output["checkpoint_lifecycle"]["checkpoint_policy"], "bounded-loop-snapshots");
    EXPECT_TRUE(output["checkpoint_lifecycle"]["file_checkpoint_failure_is_terminal_and_not_retried"].get<bool>());
    EXPECT_TRUE(output["checkpoint_lifecycle"]["stdout_intermediate_checkpoints_are_lazy"].get<bool>());
    EXPECT_EQ(output["methodology"]["timed_observable_reduction"], "dual-mod32-threadgroup-reduction-v2");
    EXPECT_EQ(output["status"], "complete");
    EXPECT_TRUE(output["results_complete"].get<bool>());
    EXPECT_TRUE(output["run_accepted"].get<bool>());
    EXPECT_EQ(output["configuration"]["base_seed_uint64_decimal"], "18446744073709551615");
    EXPECT_EQ(output["backend"]["device"]["registry_id_uint64_decimal"], "18446744073709551615");
    EXPECT_TRUE(output["backend"]["allocation"]["recommended_working_set_available"].get<bool>());
    EXPECT_TRUE(output["backend"]["allocation"]["recommended_working_set_headroom_bytes"].is_string());
    EXPECT_TRUE(output["backend"]["allocation"]["recommended_working_set_headroom_fraction"].is_number());
    ASSERT_EQ(output["work_plans"].size(), 3U);
    const std::array<std::string, kGpuOperationCount> operations = {"read", "write", "copy"};
    for (size_t index = 0; index < operations.size(); ++index) {
      const Json& plan = output["work_plans"][index];
      EXPECT_EQ(plan["operation"], operations[index]);
      EXPECT_TRUE(plan["exact_payload_bytes"].is_string());
      EXPECT_TRUE(plan["operation_seed_uint64_decimal"].is_string());
      EXPECT_EQ(plan["resource_options"]["data_uint64_decimal"], "18446744073709551615");
      EXPECT_EQ(plan["resource_options"]["status_uint64_decimal"], "18446744073709551615");
      EXPECT_EQ(plan["resource_options"]["data_storage_mode"], "private");
      EXPECT_EQ(plan["resource_options"]["data_hazard_tracking_mode"], "tracked");
      EXPECT_EQ(plan["resource_options"]["status_storage_mode"], "shared");
      EXPECT_EQ(plan["resource_options"]["status_hazard_tracking_mode"], "tracked");
      EXPECT_EQ(plan["kernel_revision"], "fake-kernel-v1");
      EXPECT_EQ(plan["kernel_source_sha256"], "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
      EXPECT_EQ(plan["msl_language_version"], "2.3");
      EXPECT_FALSE(plan["plan_identity"].get<std::string>().empty());
    }
    for (size_t index = 0; index < output["measurements"].size(); ++index) {
      const Json& measurement = output["measurements"][index];
      const size_t plan_index = operation_index(result.measurements[index].operation);
      EXPECT_EQ(measurement["work_plan"]["operation"], measurement["operation"]);
      EXPECT_EQ(measurement["work_plan"]["plan_identity"], output["work_plans"][plan_index]["plan_identity"]);
      EXPECT_EQ(measurement["validation"]["timed_accumulator_algorithm"], "gpu-dual-mod32-v2");
      EXPECT_EQ(measurement["validation"]["final_checksum_algorithm"],
                measurement["operation"] == "read" ? "not-applicable" : "gpu-dual-mod32-v1");
      EXPECT_EQ(measurement["validation"]["status_reset_count"], measurement["operation"] == "read" ? 0U : 1U);
    }
    EXPECT_TRUE(output["measurements"][0]["value_gb_s"].is_number());
    EXPECT_EQ(output["measurements"][0]["timed"]["command_buffer_count"], 1U);
    EXPECT_EQ(output["measurements"][0]["timed"]["compute_encoder_count"], 1U);
    EXPECT_EQ(output["measurements"][0]["warmup"]["data_initialization_dispatch_count"], 1U);
    EXPECT_EQ(output["measurements"][0]["warmup"]["benchmark_operation_dispatch_count"], 1U);
    EXPECT_EQ(output["measurements"][0]["precondition"]["status_reset_count"], 1U);
    EXPECT_TRUE(output["measurements"][0]["timed"]["expected_timed_accumulator"]["first_uint32_decimal"].is_string());
    EXPECT_EQ(output["aggregates"]["copy"]["sample_count"], 3U);
    EXPECT_EQ(output["copy_payload_semantics"], "aggregate-read-plus-write");
    EXPECT_EQ(output["dram_residency"], "unverified");
  }

  {
    SCOPED_TRACE("stable-reason-and-raw-ns-error");
    FakeGpuBackend backend;
    backend.validation_mutator = [](const GpuBackendAttemptRequest&, size_t, GpuValidationResult& validation) {
      validation.status = GpuBackendStatus::Failed;
      validation.command_status = GpuCommandStatus::Error;
      validation.validation_status = GpuValidationStatus::Error;
      validation.reason_code = "validation-command-failed";
      validation.error = {"MTLCommandBufferErrorDomain", 9, "localized and unstable description"};
    };
    GpuRunResult result;
    GpuRunnerTestHooks hooks;
    hooks.stop_requested = []() { return false; };
    EXPECT_EQ(run_gpu_bandwidth_suite(explicit_config(1), backend, result, hooks), EXIT_FAILURE);
    ASSERT_FALSE(result.measurements.empty());
    EXPECT_EQ(result.measurements[0].status, GpuMeasurementStatus::Failed);
    EXPECT_EQ(result.measurements[0].reason_code, "validation-command-failed");
    EXPECT_EQ(result.measurements[0].validation.error.description, "localized and unstable description");
    const Json output = build_gpu_bandwidth_json(explicit_config(1), result);
    const Json& measurement = output["measurements"][0];
    EXPECT_FALSE(output["results_complete"].get<bool>());
    EXPECT_FALSE(output["run_accepted"].get<bool>());
    EXPECT_EQ(output["reason_code"], "validation-command-failed");
    EXPECT_EQ(measurement["reason_code"], "validation-command-failed");
    EXPECT_EQ(measurement["validation"]["error"]["domain"], "MTLCommandBufferErrorDomain");
    EXPECT_EQ(measurement["validation"]["error"]["code"], 9);
    EXPECT_EQ(measurement["validation"]["error"]["description"], "localized and unstable description");
  }

  {
    SCOPED_TRACE("checkpoint-failed-overrides-complete-run-accepted");
    GpuBandwidthConfig cfg = explicit_config(1);
    cfg.output_file = "gpu.json";
    GpuRunResult res;
    res.timestamp = "2026-01-01T00:00:00Z";
    res.status = GpuRunStatus::Complete;
    res.reason_code = "checkpoint-write-failed";
    res.results_complete = true;
    res.run_accepted = true;
    res.checkpoint_failed = true;
    res.snapshot_request = "terminal";
    res.snapshot_interval_loops = 1;
    res.prior_file_writer_attempts = 1;
    res.prior_successful_file_writes = 0;
    res.build_manifest = build_runtime_provenance_manifest_json(std::string(64, 'a'));

    const Json payload = build_gpu_bandwidth_json(cfg, res);
    EXPECT_TRUE(payload["results_complete"].get<bool>());
    EXPECT_FALSE(payload["run_accepted"].get<bool>());
    EXPECT_TRUE(payload["checkpoint_lifecycle"]["checkpoint_failed"].get<bool>());
    EXPECT_EQ(payload["checkpoint_lifecycle"]["current_request"], "terminal");
  }
}

TEST(GpuBandwidthTest, RunnerProgressHookContractCoversExplicitAndCalibratingPhases) {
  {
    SCOPED_TRACE("explicit-iterations");
    GpuBandwidthConfig config = explicit_config(1);
    FakeGpuBackend backend;
    GpuRunResult result;
    std::ostringstream progress_out;
    double now = 0.0;
    ProgressReporter progress(progress_out, true, [&]() {
      now += 0.25;
      return now;
    });
    GpuRunnerTestHooks hooks = make_unit_gpu_hooks();
    hooks.progress = &progress;

    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    const std::string text = progress_out.str();
    EXPECT_NE(text.find("Initializing Metal GPU"), std::string::npos);
    EXPECT_NE(text.find("Allocating GPU buffers"), std::string::npos);
    EXPECT_NE(text.find("Loop 1/1 | GPU Read"), std::string::npos);
    EXPECT_EQ(text.back(), '\r');
  }

  {
    SCOPED_TRACE("automatic-calibration-emits-calibrating");
    GpuBandwidthConfig config = explicit_config(1);
    config.user_specified_iterations = false;
    config.iterations = 0;
    FakeGpuBackend backend;
    GpuRunResult result;
    std::ostringstream progress_out;
    double now = 0.0;
    ProgressReporter progress(progress_out, true, [&]() {
      now += 0.25;
      return now;
    });
    GpuRunnerTestHooks hooks = make_unit_gpu_hooks();
    hooks.progress = &progress;

    EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks), EXIT_SUCCESS);
    const std::string text = progress_out.str();
    EXPECT_NE(text.find("Calibrating"), std::string::npos);
    EXPECT_NE(text.find("Loop 1/1 | GPU Read"), std::string::npos);
  }
}

}  // namespace
