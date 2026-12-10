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

/**
 * @file test_progress_reporter.cpp
 * @brief Deterministic unit tests for ProgressReporter and runner progress hooks
 */

#include <gtest/gtest.h>

#include <iostream>
#include <sstream>
#include <string>

#include "core/audit/build_manifest.h"
#include "core/audit/host_environment.h"
#include "core/config/constants.h"
#include "core_to_core/core_to_core_latency.h"
#include "core_to_core/core_to_core_latency_internal.h"
#include "gpu_bandwidth/gpu_backend.h"
#include "gpu_bandwidth/gpu_bandwidth.h"
#include "gpu_bandwidth/gpu_runner.h"
#include "output/console/progress_reporter.h"

namespace {

size_t count_utf8_codepoints(std::string_view text) {
  size_t count = 0;
  for (unsigned char ch : text) {
    if ((ch & 0xC0u) != 0x80u) {
      ++count;
    }
  }
  return count;
}

class ScopedCoutCapture {
 public:
  explicit ScopedCoutCapture(std::ostream& target)
      : previous_(std::cout.rdbuf(target.rdbuf())) {}
  ~ScopedCoutCapture() { std::cout.rdbuf(previous_); }

  ScopedCoutCapture(const ScopedCoutCapture&) = delete;
  ScopedCoutCapture& operator=(const ScopedCoutCapture&) = delete;

 private:
  std::streambuf* previous_ = nullptr;
};

class MinimalFakeGpuBackend final : public GpuBackend {
 public:
  MinimalFakeGpuBackend() {
    init_.status = GpuBackendStatus::Success;
    init_.reason_code = "initialized";
    init_.device.device_name = "Fake Apple GPU";
    init_.device.has_unified_memory = true;
    init_.device.required_apple7_family_supported = true;
    init_.device.max_buffer_length = 4ULL * 1024ULL * Constants::BYTES_PER_MB;
    init_.device.available_memory_bytes = 4ULL * 1024ULL * Constants::BYTES_PER_MB;
    for (GpuPipelineMetadata* pipeline :
         {&init_.device.read_pipeline, &init_.device.write_pipeline,
          &init_.device.copy_pipeline, &init_.device.initialization_pipeline,
          &init_.device.validation_pipeline}) {
      pipeline->thread_execution_width = 32;
      pipeline->max_total_threads_per_threadgroup = 1024;
    }
    alloc_.status = GpuBackendStatus::Success;
    alloc_.reason_code = "allocated";
    release_.status = GpuBackendStatus::Success;
    release_.reason_code = "released";
  }

  GpuBackendInitialization initialize() noexcept override { return init_; }
  GpuAllocationResult allocate_resources(const GpuAllocationRequest&) noexcept override { return alloc_; }
  GpuEnvironmentSnapshot snapshot_environment() noexcept override {
    GpuEnvironmentSnapshot snap;
    snap.thermal_state = "nominal";
    return snap;
  }
  GpuBackendPhaseResult run_warmup(const GpuBackendAttemptRequest&) noexcept override {
    return {GpuBackendStatus::Success, "warmup-complete", GpuCommandStatus::Completed, {}};
  }
  GpuBackendPhaseResult run_precondition(const GpuBackendAttemptRequest&) noexcept override {
    return {GpuBackendStatus::Success, "precondition-complete", GpuCommandStatus::Completed, {}};
  }
  GpuTimedResult run_timed(const GpuBackendAttemptRequest& request) noexcept override {
    const GpuDualChecksum checksum = calculate_expected_gpu_timed_accumulator(request);
    GpuTimedResult result;
    result.status = GpuBackendStatus::Success;
    result.reason_code = "timed-complete";
    result.command_status = GpuCommandStatus::Completed;
    result.gpu_start_seconds = 1.0;
    result.gpu_end_seconds = 1.2;
    result.gpu_elapsed_seconds = 0.2;
    result.host_wall_seconds = 0.21;
    result.expected_accumulator = checksum;
    result.actual_accumulator = checksum;
    return result;
  }
  GpuValidationResult run_validation(const GpuBackendAttemptRequest&,
                                     const GpuTimedResult& timed) noexcept override {
    GpuValidationResult result;
    result.status = GpuBackendStatus::Success;
    result.reason_code = "validation-passed";
    result.command_status = GpuCommandStatus::Completed;
    result.validation_status = GpuValidationStatus::Passed;
    result.expected_final_checksum = timed.expected_accumulator;
    result.actual_final_checksum = timed.expected_accumulator;
    return result;
  }
  GpuBackendPhaseResult readback_last_output(std::vector<uint8_t>&) noexcept override {
    return {GpuBackendStatus::Success, "ok", GpuCommandStatus::Completed, {}};
  }
  GpuAllocationResult release_resources() noexcept override { return release_; }

 private:
  GpuBackendInitialization init_;
  GpuAllocationResult alloc_;
  GpuAllocationResult release_;
};

CoreToCoreRunnerTestHooks make_fake_c2c_hooks() {
  CoreToCoreRunnerTestHooks hooks;
  hooks.timebase_override = mach_timebase_info_data_t{125, 3};
  hooks.capture_environment = []() {
    return AuditHostEnvironmentSnapshot{"nominal", true, false, 16ULL * 1024ULL * 1024ULL * 1024ULL};
  };
  hooks.build_manifest = []() {
    return build_provenance_manifest_json(
        R"({"manifest_version":1,"status":"complete","reason_code":"complete","git_commit":"deadbeef","git_dirty":false,"compiler":"clang++","compile_flags":"-std=c++17","link_flags":"","target_arch":"arm64","sdk":"macosx","min_os":"26.0"})",
        std::string(64, 'b'));
  };
  hooks.elapsed_seconds = []() { return 1.0; };
  hooks.utc_timestamp = []() { return "2026-01-01T00:00:00Z"; };
  hooks.stop_requested = []() { return false; };
  hooks.execute_scenario_override = [](const ScenarioDescriptor& scenario,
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
      out_measurement.headline_cpu_raw = MachTimingSnapshot{1000, 241000, 240000, 125, 3};
      return true;
    }
    out_measurement.headline_elapsed_seconds = 0.250;
    out_measurement.round_trip_ns = 100.0;
    out_measurement.duration_quality = "within-target-window";
    out_measurement.headline_cpu_raw = MachTimingSnapshot{500000, 6500000, 6000000, 125, 3};
    for (int i = 0; i < sample_count; ++i) {
      out_measurement.sample_window_delta_ticks.push_back(24000u);
      out_measurement.samples_ns.push_back(100.0);
    }
    return true;
  };
  return hooks;
}

}  // namespace

TEST(ProgressReporterTest, DisabledModeProducesNoOutput) {
  std::ostringstream output;
  double now = 10.0;
  {
    ProgressReporter reporter(output, false, [&]() { return now; });
    EXPECT_FALSE(reporter.enabled());
    reporter.set_prefix("Sweep 1/2");
    reporter.indeterminate(ProgressPhase::Preparing, "Allocating");
    reporter.phase_step(ProgressPhase::Calibrating, 1, 3, "Main Memory Read");
    reporter.start_determinate(10, true, ProgressPhase::Measuring);
    now += 2.0;
    reporter.update(5, 10, "Loop 1/1 | Main Memory Read");
    reporter.clear();
  }
  EXPECT_TRUE(output.str().empty());
}

TEST(ProgressReporterTest, IndeterminateCyclesFramesAndFormatsElapsed) {
  std::ostringstream output;
  double now = 100.0;
  {
    ProgressReporter reporter(output, true, [&]() { return now; });
    EXPECT_TRUE(reporter.enabled());
    reporter.indeterminate(ProgressPhase::Preparing, "work");
    now = 105.0;
    reporter.indeterminate(ProgressPhase::Preparing, "work");
    now = 165.0;
    reporter.indeterminate(ProgressPhase::Preparing, "work");
    now = 3765.0;
    reporter.indeterminate(ProgressPhase::Preparing, "work");
  }

  const std::string expected_last = "\r\\ Preparing: work | 1:01:05";
  const std::string clear_seq = "\r" + std::string(expected_last.size() - 1, ' ') + "\r";
  EXPECT_EQ(output.str(),
            "\r| Preparing: work | 00:00"
            "\r/ Preparing: work | 00:05"
            "\r- Preparing: work | 01:05" +
                expected_last + clear_seq);
}

TEST(ProgressReporterTest, PhaseStepIncludesCountAndPrefix) {
  std::ostringstream output;
  double now = 10.0;
  ProgressReporter reporter(output, true, [&]() { return now; });

  reporter.set_prefix("Sweep 2/5");
  now = 12.0;
  reporter.phase_step(ProgressPhase::Calibrating, 3, 9, "Main Memory Copy");
  reporter.clear_prefix();
  reporter.phase_step(ProgressPhase::WarmingUp, 1, 0, "Main Memory Read");

  const std::string text = output.str();
  EXPECT_NE(text.find("Sweep 2/5 | | Calibrating (3/9): Main Memory Copy | 00:02"),
            std::string::npos);
  EXPECT_NE(text.find("/ Warming up: Main Memory Read | 00:02"),
            std::string::npos);
}

TEST(ProgressReporterTest, DeterminateBarPercentageAndClamping) {
  std::ostringstream output;
  double now = 0.0;
  ProgressReporter reporter(output, true, [&]() { return now; });
  reporter.start_determinate(10, false, ProgressPhase::Measuring);

  reporter.update(0, 10, "step0");
  reporter.update(5, 10, "step5");
  reporter.update(10, 10, "step10");
  reporter.update(15, 10, "clamped");
  reporter.update(0, 0, "fallback");

  const std::string text = output.str();
  EXPECT_NE(text.find("[\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91"
                      "\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91"
                      "\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91"
                      "\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91]   0% (0/10) | step0"),
            std::string::npos);
  EXPECT_NE(text.find("[\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88"
                      "\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88"
                      "\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91"
                      "\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91\xE2\x96\x91]  50% (5/10) | step5"),
            std::string::npos);
  EXPECT_NE(text.find("100% (10/10) | step10"), std::string::npos);
  EXPECT_NE(text.find("100% (10/10) | clamped"), std::string::npos);
  EXPECT_NE(text.find("| Measuring: fallback | 00:00"), std::string::npos);
}

TEST(ProgressReporterTest, EtaGatingAndCalculation) {
  std::ostringstream output;
  double now = 10.0;
  ProgressReporter reporter(output, true, [&]() { return now; });
  reporter.start_determinate(8, true, ProgressPhase::Measuring);

  now = 12.0;
  reporter.update(0, 8, "zero");
  EXPECT_EQ(output.str().find("ETA"), std::string::npos);

  output.str("");
  now = 10.2;
  reporter.start_determinate(8, true, ProgressPhase::Measuring);
  now = 10.6;  // 0.4s < 0.5s gate
  reporter.update(2, 8, "too-soon");
  EXPECT_EQ(output.str().find("ETA"), std::string::npos);

  output.str("");
  now = 12.2;  // 2.0s elapsed since phase start, 2/8 done -> 6s remaining
  reporter.update(2, 8, "active");
  EXPECT_NE(output.str().find("ETA ~00:06"), std::string::npos);

  output.str("");
  reporter.update(8, 8, "done");
  EXPECT_EQ(output.str().find("ETA"), std::string::npos);

  output.str("");
  reporter.start_determinate(8, false, ProgressPhase::Measuring);
  now = 15.0;
  reporter.update(2, 8, "no-eta");
  EXPECT_EQ(output.str().find("ETA"), std::string::npos);
}

TEST(ProgressReporterTest,
     ThrottlingSkipsRapidSamePhaseUpdatesButAllowsPhaseTransitionAndPostClear) {
  std::ostringstream output;
  double now = 0.0;
  ProgressReporter reporter(output, true, [&]() { return now; }, 0, 0.15);

  reporter.indeterminate(ProgressPhase::Preparing, "p0");
  now = 0.05;
  reporter.indeterminate(ProgressPhase::Preparing, "skipped1");
  now = 0.14;
  reporter.indeterminate(ProgressPhase::Preparing, "skipped2");
  now = 0.15;
  reporter.indeterminate(ProgressPhase::Preparing, "p15");
  now = 0.16;
  reporter.phase_step(ProgressPhase::Calibrating, 1, 2, "phase-switch");
  reporter.clear();
  now = 0.17;
  reporter.phase_step(ProgressPhase::Calibrating, 2, 2, "post-clear");

  const std::string text = output.str();
  EXPECT_NE(text.find("p0"), std::string::npos);
  EXPECT_EQ(text.find("skipped1"), std::string::npos);
  EXPECT_EQ(text.find("skipped2"), std::string::npos);
  EXPECT_NE(text.find("p15"), std::string::npos);
  EXPECT_NE(text.find("phase-switch"), std::string::npos);
  EXPECT_NE(text.find("post-clear"), std::string::npos);
}

TEST(ProgressReporterTest, WidthTruncationIsUtf8SafeAndClearErasesFullWidth) {
  std::ostringstream output;
  double now = 0.0;
  ProgressReporter reporter(output, true, [&]() { return now; }, 30, 0.0);
  reporter.start_determinate(10, false, ProgressPhase::Measuring);

  reporter.update(5, 10, "very-long-detail-that-exceeds-30-columns");
  const std::string first = output.str();
  ASSERT_FALSE(first.empty());
  EXPECT_EQ(first.front(), '\r');
  EXPECT_LE(count_utf8_codepoints(first.substr(1)), 30U);
  EXPECT_NE(first.find("..."), std::string::npos);

  output.str("");
  reporter.indeterminate(ProgressPhase::Preparing, "x");
  const std::string second = output.str();
  EXPECT_EQ(count_utf8_codepoints(second.substr(1)), 30U);
  const std::string second_body = second.substr(1);
  const size_t trimmed_end = second_body.find_last_not_of(' ');
  ASSERT_NE(trimmed_end, std::string::npos);
  const size_t visible_second_width = count_utf8_codepoints(second_body.substr(0, trimmed_end + 1));
  EXPECT_LT(visible_second_width, 30U);

  output.str("");
  reporter.clear();
  reporter.clear();
  const std::string cleared = output.str();
  EXPECT_EQ(cleared, "\r" + std::string(visible_second_width, ' ') + "\r");
}

TEST(ProgressReporterTest, HandlesDurationClampsTinyWidthUtf8EmptyDetailAndStreamErrors) {
  {
    SCOPED_TRACE("duration-clamps-and-empty-detail");
    std::ostringstream output;
    double now = -5.0;
    ProgressReporter reporter(output, true, [&]() { return now; }, 80, 0.0);
    reporter.indeterminate(ProgressPhase::Preparing, "");
    now = 400000.0;
    reporter.indeterminate(ProgressPhase::Preparing, "");
    reporter.phase_step(ProgressPhase::Calibrating, 1, 2, "");
    reporter.start_determinate(2, false, ProgressPhase::Measuring);
    reporter.update(1, 2, "");
    const std::string text = output.str();
    EXPECT_NE(text.find("00:00"), std::string::npos);
    EXPECT_NE(text.find("99:59:59"), std::string::npos);
  }

  {
    SCOPED_TRACE("tiny-width-and-multibyte-utf8-truncation");
    std::ostringstream output;
    double now = 0.0;
    ProgressReporter tiny(output, true, [&]() { return now; }, 3, 0.0);
    tiny.indeterminate(ProgressPhase::Preparing, "abcdef");
    EXPECT_LE(count_utf8_codepoints(output.str().substr(1)), 3U);

    output.str("");
    ProgressReporter narrow(output, true, [&]() { return now; }, 22, 0.0);
    narrow.indeterminate(ProgressPhase::Preparing, "ääääääääääääääääääää");
    const std::string line = output.str().substr(1);
    EXPECT_LE(count_utf8_codepoints(line), 22U);
    EXPECT_NE(line.find("..."), std::string::npos);
  }

  {
    SCOPED_TRACE("throwing-stream-contained");
    struct ThrowingBuf : std::streambuf {
      int_type overflow(int_type) override { throw std::runtime_error("broken stderr"); }
    } bad_buf;
    std::ostream bad_out(&bad_buf);
    bad_out.exceptions(std::ios::badbit | std::ios::failbit);
    double now = 0.0;
    ProgressReporter reporter(bad_out, true, [&]() { return now; }, 80, 0.0);
    EXPECT_NO_THROW(reporter.indeterminate(ProgressPhase::Preparing, "work"));
    EXPECT_NO_THROW(reporter.clear());
  }
}

TEST(ProgressReporterTest, CoreToCoreRunnerProgressHookContract) {
  CoreToCoreLatencyConfig config;
  config.loop_count = 1;
  config.latency_sample_count = 1;

  {
    std::ostringstream captured_stdout;
    ScopedCoutCapture cout_guard(captured_stdout);
    std::ostringstream progress_out;
    double now = 0.0;
    ProgressReporter progress(progress_out, true, [&]() {
      now += 0.25;
      return now;
    });
    CoreToCoreRunnerTestHooks hooks = make_fake_c2c_hooks();
    hooks.progress = &progress;
    nlohmann::ordered_json json;
    EXPECT_EQ(run_core_to_core_latency_with_hooks(config, nullptr, &json, &hooks),
              EXIT_SUCCESS);
    EXPECT_EQ(captured_stdout.str().find("[Loop 1/"), std::string::npos);
    EXPECT_NE(progress_out.str().find("Calibrating"), std::string::npos);
    EXPECT_NE(progress_out.str().find("Loop 1/1"), std::string::npos);
    EXPECT_EQ(progress_out.str().back(), '\r');
  }

  {
    std::ostringstream captured_stdout;
    ScopedCoutCapture cout_guard(captured_stdout);
    CoreToCoreRunnerTestHooks hooks = make_fake_c2c_hooks();
    nlohmann::ordered_json json;
    EXPECT_EQ(run_core_to_core_latency_with_hooks(config, nullptr, &json, &hooks),
              EXIT_SUCCESS);
    EXPECT_NE(captured_stdout.str().find("[Loop 1/"), std::string::npos);
  }
}

TEST(ProgressReporterTest, GpuRunnerProgressHookContract) {
  GpuBandwidthConfig config;
  config.buffer_size_bytes = 64ULL * Constants::BYTES_PER_MB;
  config.loop_count = 1;
  config.iterations = 1;
  config.user_specified_iterations = true;

  MinimalFakeGpuBackend backend;
  GpuRunResult result;
  std::ostringstream progress_out;
  double now = 0.0;
  ProgressReporter progress(progress_out, true, [&]() {
    now += 0.25;
    return now;
  });
  GpuRunnerTestHooks hooks;
  hooks.stop_requested = []() { return false; };
  hooks.build_manifest = []() {
    return build_provenance_manifest_json(
        R"({"manifest_version":1,"status":"complete","reason_code":"complete","git_commit":"deadbeef","git_dirty":false,"compiler":"clang++","compile_flags":"-std=c++17","link_flags":"","target_arch":"arm64","sdk":"macosx","min_os":"26.0"})",
        std::string(64, 'b'));
  };
  hooks.progress = &progress;

  EXPECT_EQ(run_gpu_bandwidth_suite(config, backend, result, hooks),
            EXIT_SUCCESS);
  const std::string text = progress_out.str();
  EXPECT_NE(text.find("Initializing Metal GPU"), std::string::npos);
  EXPECT_NE(text.find("Allocating GPU buffers"), std::string::npos);
  EXPECT_NE(text.find("Loop 1/1 | GPU Read"), std::string::npos);
  EXPECT_EQ(text.back(), '\r');
}
