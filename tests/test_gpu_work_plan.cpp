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

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "core/config/constants.h"
#include "gpu_bandwidth/gpu_backend.h"
#include "gpu_bandwidth/gpu_work_plan.h"
#include "utils/cyclic_order.h"

namespace {

GpuWorkPlanRequest make_request(GpuOperation operation, size_t buffer_bytes,
                                size_t passes) {
  GpuWorkPlanRequest request;
  request.operation = operation;
  request.requested_buffer_bytes = buffer_bytes;
  request.passes = passes;
  request.base_seed = 42;
  request.thread_execution_width = 32;
  request.max_total_threads_per_threadgroup = 1024;
  request.data_resource_options = 33;
  request.status_resource_options = 17;
  request.kernel_revision = "test-kernel-v1";
  request.kernel_source_sha256 = "test-source-sha256";
  return request;
}

}  // namespace

TEST(GpuWorkPlanTest, OperationOrderAndSeedsAreDeterministicAndDomainSeparated) {
  EXPECT_EQ(build_gpu_operation_order(0),
            (std::array<GpuOperation, 3>{GpuOperation::Read, GpuOperation::Write, GpuOperation::Copy}));
  EXPECT_EQ(build_gpu_operation_order(1),
            (std::array<GpuOperation, 3>{GpuOperation::Write, GpuOperation::Copy, GpuOperation::Read}));
  EXPECT_EQ(build_gpu_operation_order(2),
            (std::array<GpuOperation, 3>{GpuOperation::Copy, GpuOperation::Read, GpuOperation::Write}));
  EXPECT_EQ(build_gpu_operation_order(3), build_gpu_operation_order(0));
  EXPECT_EQ(build_cyclic_order(4, 0), (std::vector<size_t>{0, 1, 2, 3}));
  EXPECT_EQ(build_cyclic_order(4, 1), (std::vector<size_t>{1, 2, 3, 0}));
  EXPECT_EQ(build_cyclic_order(4, std::numeric_limits<size_t>::max()), (std::vector<size_t>{3, 0, 1, 2}));
  EXPECT_TRUE(build_cyclic_order(0, 7).empty());

  EXPECT_EQ(gpu_operation_seed_domain(GpuOperation::Read), 0x4750555f52454144ULL);
  EXPECT_EQ(gpu_operation_seed_domain(GpuOperation::Copy), 0x4750555f434f5059ULL);
  EXPECT_EQ(derive_gpu_operation_seed(42, GpuOperation::Read), 0x2d62513ce5b9b955ULL);
  EXPECT_EQ(derive_gpu_operation_seed(42, GpuOperation::Write), 0x11dbcad689d7ff1bULL);
  EXPECT_EQ(derive_gpu_operation_seed(42, GpuOperation::Copy), 0x283298849b447452ULL);
  EXPECT_NE(derive_gpu_operation_seed(42, GpuOperation::Read), derive_gpu_operation_seed(43, GpuOperation::Read));
  EXPECT_EQ(derive_gpu_operation_seed(42, static_cast<GpuOperation>(99)), 0u);
}

TEST(GpuWorkPlanTest, PassLimitsComputeCapsAndRejectInvalidInputs) {
  const size_t buffer_bytes = 64 * Constants::BYTES_PER_MB;
  struct ValidLimitCase {
    const char* name;
    size_t bytes;
    GpuOperation operation;
    size_t bytes_per_pass;
    size_t max_by_payload;
    size_t effective_max;
    bool payload_limiting;
    bool dispatch_limiting;
  };
  for (const ValidLimitCase& entry : {
           ValidLimitCase{"read-64m", buffer_bytes, GpuOperation::Read, buffer_bytes, 1024u, 1024u, true, false},
           ValidLimitCase{"write-64m", buffer_bytes, GpuOperation::Write, buffer_bytes, 1024u, 1024u, true, false},
           ValidLimitCase{"copy-64m", buffer_bytes, GpuOperation::Copy, 2 * buffer_bytes, 512u, 512u, true, false},
           ValidLimitCase{"read-1b", 1u, GpuOperation::Read, 1u, Constants::GPU_MAX_EXACT_PAYLOAD_BYTES, 16384u, false,
                          true},
       }) {
    SCOPED_TRACE(entry.name);
    const GpuPassLimits limits = calculate_gpu_pass_limits(entry.bytes, entry.operation);
    ASSERT_TRUE(limits.valid);
    EXPECT_EQ(limits.bytes_per_pass, entry.bytes_per_pass);
    EXPECT_EQ(limits.maximum_passes_by_payload, entry.max_by_payload);
    EXPECT_EQ(limits.effective_maximum_passes, entry.effective_max);
    EXPECT_EQ(limits.payload_cap_is_limiting, entry.payload_limiting);
    EXPECT_EQ(limits.dispatch_cap_is_limiting, entry.dispatch_limiting);
  }

  struct InvalidLimitCase {
    const char* name;
    size_t bytes;
    GpuOperation operation;
    const char* reason_code;
  };
  for (const InvalidLimitCase& entry : {
           InvalidLimitCase{"zero", 0u, GpuOperation::Read, GpuWorkPlanReason::BUFFER_SIZE_ZERO},
           InvalidLimitCase{"invalid-op", 4096u, static_cast<GpuOperation>(99), GpuWorkPlanReason::INVALID_OPERATION},
           InvalidLimitCase{"copy-overflow", std::numeric_limits<size_t>::max(), GpuOperation::Copy,
                            GpuWorkPlanReason::PAYLOAD_PER_PASS_OVERFLOW},
           InvalidLimitCase{"over-cap", Constants::GPU_MAX_EXACT_PAYLOAD_BYTES + 1, GpuOperation::Read,
                            GpuWorkPlanReason::PAYLOAD_CAP_BELOW_ONE_PASS},
       }) {
    SCOPED_TRACE(entry.name);
    const GpuPassLimits limits = calculate_gpu_pass_limits(entry.bytes, entry.operation);
    EXPECT_FALSE(limits.valid);
    EXPECT_EQ(limits.reason_code, entry.reason_code);
  }
}

TEST(GpuWorkPlanTest, PlannerGeometryGridCapsAndValidation) {
  GpuWorkPlanRequest request = make_request(GpuOperation::Read, 31, 2);
  request.max_total_threads_per_threadgroup = 200;
  const GpuWorkPlan plan = build_gpu_work_plan(request);

  ASSERT_TRUE(plan.valid) << plan.reason_code;
  EXPECT_EQ(plan.vector_width_bytes, 16u);
  EXPECT_EQ(plan.vector_count, 1u);
  EXPECT_EQ(plan.tail_bytes, 15u);
  EXPECT_EQ(plan.threads_per_threadgroup, 192u);
  EXPECT_EQ(plan.required_threadgroups_per_grid, 1u);
  EXPECT_EQ(plan.threadgroups_per_grid, 1u);
  EXPECT_EQ(plan.grid_threads, 192u);
  EXPECT_EQ(plan.dispatch_count, 2u);
  EXPECT_EQ(plan.measured_command_buffer_count, 1u);
  EXPECT_EQ(plan.measured_compute_encoder_count, 1u);
  EXPECT_EQ(plan.data_resource_options, 33u);
  EXPECT_EQ(plan.status_resource_options, 17u);
  EXPECT_EQ(plan.data_storage_mode, "private");
  EXPECT_EQ(plan.data_hazard_tracking_mode, "tracked");
  EXPECT_EQ(plan.status_storage_mode, "shared");
  EXPECT_EQ(plan.status_hazard_tracking_mode, "tracked");
  EXPECT_EQ(plan.kernel_revision, "test-kernel-v1");
  EXPECT_EQ(plan.kernel_source_sha256, "test-source-sha256");
  EXPECT_EQ(plan.msl_language_version, "2.3");
  EXPECT_EQ(plan.methodology_version, Constants::GPU_METHODOLOGY_VERSION);
  EXPECT_EQ(plan.timing_policy, "one-command-buffer-one-serial-encoder");
  EXPECT_EQ(plan.pass_mapping, "one-full-buffer-pass-per-dispatch");
  EXPECT_EQ(plan.warmup_policy, "excluded-full-buffer-warmup-before-each-attempt");
  EXPECT_EQ(plan.calibration_policy, "automatic-150ms-100-250ms-max-two-corrections");
  EXPECT_EQ(plan.duration_quality_policy, "report-without-performance-retry-after-freeze");
  EXPECT_EQ(plan.timed_accumulator_algorithm, "gpu-dual-mod32-v2");
  EXPECT_EQ(plan.final_checksum_algorithm, "not-applicable");

  struct TailCase {
    size_t buffer_bytes;
    size_t vector_count;
    size_t tail_bytes;
  };
  for (const TailCase& tail_case :
       {TailCase{1, 0, 1}, TailCase{15, 0, 15}, TailCase{17, 1, 1}, TailCase{31, 1, 15}}) {
    SCOPED_TRACE(tail_case.buffer_bytes);
    const GpuWorkPlan tail_plan = build_gpu_work_plan(make_request(GpuOperation::Write, tail_case.buffer_bytes, 1));
    ASSERT_TRUE(tail_plan.valid) << tail_case.buffer_bytes;
    EXPECT_EQ(tail_plan.vector_count, tail_case.vector_count);
    EXPECT_EQ(tail_plan.tail_bytes, tail_case.tail_bytes);
    EXPECT_EQ(tail_plan.threadgroups_per_grid, 1u);
  }

  const size_t capped_vectors =
      Constants::GPU_MAX_THREADGROUPS_PER_GRID * Constants::GPU_THREADS_PER_THREADGROUP_CAP + 1;
  GpuWorkPlanRequest capped_request =
      make_request(GpuOperation::Read, capped_vectors * Constants::GPU_VECTOR_WIDTH_BYTES, 1);
  const GpuWorkPlan production = build_gpu_work_plan(capped_request);
  ASSERT_TRUE(production.valid) << production.reason_code;
  EXPECT_EQ(production.threads_per_threadgroup, 256u);
  EXPECT_EQ(production.required_threadgroups_per_grid, 8193u);
  EXPECT_EQ(production.threadgroups_per_grid, 8192u);
  EXPECT_EQ(production.grid_threads, 8192u * 256u);

  capped_request.maximum_threadgroups_per_grid = 2048;
  const GpuWorkPlan validation_override = build_gpu_work_plan(capped_request);
  ASSERT_TRUE(validation_override.valid);
  EXPECT_EQ(validation_override.required_threadgroups_per_grid, 8193u);
  EXPECT_EQ(validation_override.threadgroups_per_grid, 2048u);
  EXPECT_NE(validation_override.plan_identity, production.plan_identity);

  struct InvalidGeometryCase {
    const char* name;
    size_t thread_execution_width;
    size_t max_threads_per_tg;
    size_t max_tgs_per_grid;
    const char* reason_code;
  };
  for (const InvalidGeometryCase& entry : {
           InvalidGeometryCase{"width-zero", 0, 1024, Constants::GPU_MAX_THREADGROUPS_PER_GRID,
                               GpuWorkPlanReason::THREAD_EXECUTION_WIDTH_ZERO},
           InvalidGeometryCase{"max-threads-zero", 32, 0, Constants::GPU_MAX_THREADGROUPS_PER_GRID,
                               GpuWorkPlanReason::MAX_THREADS_PER_THREADGROUP_ZERO},
           InvalidGeometryCase{"width-exceeds-cap", 257, 1024, Constants::GPU_MAX_THREADGROUPS_PER_GRID,
                               GpuWorkPlanReason::THREAD_EXECUTION_WIDTH_EXCEEDS_CAP},
           InvalidGeometryCase{"tg-limit-zero", 32, 1024, 0, GpuWorkPlanReason::THREADGROUP_LIMIT_ZERO},
       }) {
    SCOPED_TRACE(entry.name);
    GpuWorkPlanRequest invalid_request = make_request(GpuOperation::Read, 4096, 1);
    invalid_request.thread_execution_width = entry.thread_execution_width;
    invalid_request.max_total_threads_per_threadgroup = entry.max_threads_per_tg;
    invalid_request.maximum_threadgroups_per_grid = entry.max_tgs_per_grid;
    EXPECT_EQ(build_gpu_work_plan(invalid_request).reason_code, entry.reason_code);
  }
}

TEST(GpuWorkPlanTest, PlannerCalculatesExactPayloadAndRejectsExplicitCaps) {
  const GpuWorkPlan read =
      build_gpu_work_plan(make_request(GpuOperation::Read, 4096, 5));
  const GpuWorkPlan copy =
      build_gpu_work_plan(make_request(GpuOperation::Copy, 4096, 5));
  ASSERT_TRUE(read.valid);
  ASSERT_TRUE(copy.valid);
  EXPECT_EQ(read.bytes_per_pass, 4096u);
  EXPECT_EQ(read.exact_payload_bytes, 20480u);
  EXPECT_EQ(copy.bytes_per_pass, 8192u);
  EXPECT_EQ(copy.exact_payload_bytes, 40960u);

  struct InvalidCase {
    GpuOperation operation;
    size_t bytes;
    size_t passes;
    const char* automatic_reason;
    const char* explicit_reason;
  };
  for (const InvalidCase& entry :
       {InvalidCase{GpuOperation::Read, 4096, 0, GpuWorkPlanReason::PASS_COUNT_ZERO,
                    GpuWorkPlanReason::PASS_COUNT_ZERO},
        InvalidCase{GpuOperation::Read, 1, Constants::GPU_MAX_DISPATCHES_PER_MEASUREMENT + 1,
                    GpuWorkPlanReason::DISPATCH_CAP_EXCEEDED, GpuWorkPlanReason::EXPLICIT_DISPATCH_CAP_EXCEEDED},
        InvalidCase{GpuOperation::Copy, 64 * Constants::BYTES_PER_MB, 513, GpuWorkPlanReason::PAYLOAD_CAP_EXCEEDED,
                    GpuWorkPlanReason::EXPLICIT_PAYLOAD_CAP_EXCEEDED}}) {
    for (bool explicit_iterations : {false, true}) {
      SCOPED_TRACE(::testing::Message() << entry.bytes << "/" << entry.passes << "/" << explicit_iterations);
      GpuWorkPlanRequest request = make_request(entry.operation, entry.bytes, entry.passes);
      request.explicit_iterations = explicit_iterations;
      const GpuWorkPlan invalid = build_gpu_work_plan(request);
      EXPECT_FALSE(invalid.valid);
      EXPECT_EQ(invalid.reason_code, explicit_iterations ? entry.explicit_reason : entry.automatic_reason);
      EXPECT_TRUE(invalid.plan_identity.empty());
      EXPECT_EQ(invalid.exact_payload_bytes, 0u);
    }
  }
  GpuWorkPlanRequest at_cap_request = make_request(GpuOperation::Copy, 64 * Constants::BYTES_PER_MB, 512);
  at_cap_request.explicit_iterations = true;
  const GpuWorkPlan at_cap = build_gpu_work_plan(at_cap_request);
  ASSERT_TRUE(at_cap.valid) << at_cap.reason_code;
  EXPECT_EQ(at_cap.exact_payload_bytes, Constants::GPU_MAX_EXACT_PAYLOAD_BYTES);
}

TEST(GpuWorkPlanTest, CalibrationHelpersScaleClampAndClassifyGuardrails) {
  const GpuPassLimits small =
      calculate_gpu_pass_limits(1, GpuOperation::Read);
  const GpuPassLimits payload_limited = calculate_gpu_pass_limits(
      64 * Constants::BYTES_PER_MB, GpuOperation::Read);
  ASSERT_TRUE(small.valid);
  ASSERT_TRUE(payload_limited.valid);

  EXPECT_EQ(calculate_gpu_pilot_passes(small),
            Constants::GPU_MAX_DISPATCHES_PER_MEASUREMENT);
  EXPECT_EQ(calculate_gpu_pilot_passes(payload_limited), 1u);
  EXPECT_EQ(calculate_gpu_pilot_passes(GpuPassLimits{}), 0u);
  EXPECT_EQ(calculate_gpu_calibrated_passes(0.010, 100, small), 1500u);
  EXPECT_EQ(calculate_gpu_calibrated_passes(1e-9, 100, small), small.effective_maximum_passes);
  EXPECT_EQ(calculate_gpu_calibrated_passes(10.0, 1, small), 1u);
  EXPECT_EQ(calculate_gpu_calibrated_passes(0.0, 100, small), 0u);
  EXPECT_EQ(calculate_gpu_calibrated_passes(-1.0, 100, small), 0u);
  EXPECT_EQ(calculate_gpu_calibrated_passes(std::numeric_limits<double>::quiet_NaN(), 100, small), 0u);

  // Exact cap tie: buffer_bytes * 16384 == GPU_MAX_EXACT_PAYLOAD_BYTES -> both caps limiting.
  const size_t tie_bytes = Constants::GPU_MAX_EXACT_PAYLOAD_BYTES / Constants::GPU_MAX_DISPATCHES_PER_MEASUREMENT;
  const GpuPassLimits tie_limits = calculate_gpu_pass_limits(tie_bytes, GpuOperation::Read);
  ASSERT_TRUE(tie_limits.valid);
  EXPECT_TRUE(tie_limits.payload_cap_is_limiting);
  EXPECT_TRUE(tie_limits.dispatch_cap_is_limiting);
  EXPECT_EQ(tie_limits.effective_maximum_passes, Constants::GPU_MAX_DISPATCHES_PER_MEASUREMENT);

  EXPECT_FALSE(gpu_duration_in_target_window(
      std::nextafter(Constants::GPU_CALIBRATION_MIN_SECONDS, 0.0)));
  EXPECT_TRUE(gpu_duration_in_target_window(
      Constants::GPU_CALIBRATION_MIN_SECONDS));
  EXPECT_TRUE(gpu_duration_in_target_window(
      Constants::GPU_CALIBRATION_MAX_SECONDS));
  EXPECT_FALSE(gpu_duration_in_target_window(
      std::nextafter(Constants::GPU_CALIBRATION_MAX_SECONDS,
                     std::numeric_limits<double>::infinity())));

  EXPECT_EQ(classify_gpu_duration_quality(0.150, 10, small),
            "within-target-window");
  EXPECT_EQ(classify_gpu_duration_quality(0.050, 10, small),
            "below-target-window");
  EXPECT_EQ(classify_gpu_duration_quality(
                0.050, small.effective_maximum_passes, small),
            "dispatch-cap-below-target");
  EXPECT_EQ(classify_gpu_duration_quality(
                0.050, payload_limited.effective_maximum_passes,
                payload_limited),
            "payload-cap-below-target");
  EXPECT_EQ(classify_gpu_duration_quality(0.300, 1, small),
            "single-pass-exceeds-window");
  EXPECT_EQ(classify_gpu_duration_quality(0.300, 2, small),
            "above-target-window");
  EXPECT_EQ(classify_gpu_duration_quality(0.0, 1, small),
            "invalid-duration");
  EXPECT_EQ(classify_gpu_duration_quality(
                std::numeric_limits<double>::quiet_NaN(), 1, small),
            "invalid-duration");
  EXPECT_STREQ(gpu_operation_to_string(GpuOperation::Read), "read");
  EXPECT_STREQ(gpu_operation_to_string(GpuOperation::Write), "write");
  EXPECT_STREQ(gpu_operation_to_string(GpuOperation::Copy), "copy");
}

TEST(GpuWorkPlanTest, CanonicalGpuSourceBytesMatchLockedRevisionHash) {
  EXPECT_EQ(canonical_gpu_kernel_source_sha256(),
            "21def2d75d3545dba31aa4897ea57ec2f"
            "d0e4481cd86ce21725338ab0f322ac5");
}

TEST(GpuWorkPlanTest, FrozenPlanIdentityIsCanonicalAndSensitiveToWork) {
  GpuWorkPlanRequest request = make_request(GpuOperation::Read, 31, 2);
  request.max_total_threads_per_threadgroup = 200;
  const GpuWorkPlan first = build_gpu_work_plan(request);
  const GpuWorkPlan repeated = build_gpu_work_plan(request);
  ASSERT_TRUE(first.valid);
  ASSERT_TRUE(repeated.valid);
  EXPECT_EQ(first.plan_identity, repeated.plan_identity);

  EXPECT_EQ(first.plan_identity.rfind("gpu-work-plan-v1|", 0), 0u);
  const std::string methodology_token =
      "|methodology_version=" + std::string(Constants::GPU_METHODOLOGY_VERSION) + "|";
  EXPECT_NE(first.plan_identity.find(methodology_token), std::string::npos);
  for (const char* token : {"|operation=read|", "|requested_buffer_bytes=31|", "|passes=2|", "|exact_payload_bytes=62|",
                            "|base_seed=42|", "|operation_seed=3270265601418443093|", "|threads_per_threadgroup=192|",
                            "|grid_threads=192|", "|data_resource_options=33|", "|status_resource_options=17|",
                            "|kernel_revision=test-kernel-v1|", "|kernel_source_sha256=test-source-sha256|",
                            "|timed_accumulator_algorithm=gpu-dual-mod32-v2|",
                            "|final_checksum_algorithm=not-applicable"}) {
    SCOPED_TRACE(token);
    EXPECT_NE(first.plan_identity.find(token), std::string::npos);
  }

  request.passes = 3;
  EXPECT_NE(build_gpu_work_plan(request).plan_identity, first.plan_identity);
  request.passes = 2;
  request.base_seed = 43;
  EXPECT_NE(build_gpu_work_plan(request).plan_identity, first.plan_identity);
  request.base_seed = 42;
  request.kernel_source_sha256 = "different-source-sha256";
  EXPECT_NE(build_gpu_work_plan(request).plan_identity, first.plan_identity);
}

TEST(GpuTimedAccumulatorOracleTest,
     PowerOfTwoReleaseWorkIsNonzeroAndPassSensitive) {
  constexpr size_t kBufferSizeBytes =
      512U * Constants::BYTES_PER_MB;
  constexpr uint64_t kBaseSeed = 6102026ULL;
  constexpr std::array<GpuOperation, 3> kOperations = {
      GpuOperation::Read, GpuOperation::Write, GpuOperation::Copy};
  constexpr std::array<GpuDualChecksum, 3> kExpectedPass24 = {
      GpuDualChecksum{1292850922U, 1629732278U},
      GpuDualChecksum{1684113256U, 3742197060U},
      GpuDualChecksum{1151773566U, 3961788034U}};
  constexpr std::array<GpuDualChecksum, 3> kExpectedPass64 = {
      GpuDualChecksum{2454305124U, 2861025294U},
      GpuDualChecksum{1933397850U, 2368268164U},
      GpuDualChecksum{1074271602U, 2541544478U}};

  for (size_t operation_index = 0; operation_index < kOperations.size();
       ++operation_index) {
    const GpuOperation operation = kOperations[operation_index];
    GpuBackendAttemptRequest request;
    request.operation = operation;
    request.buffer_size_bytes = kBufferSizeBytes;
    request.operation_seed =
        derive_gpu_operation_seed(kBaseSeed, operation);
    request.vector_count =
        kBufferSizeBytes / Constants::GPU_VECTOR_WIDTH_BYTES;

    request.passes = 23;
    const GpuDualChecksum pass_23 =
        calculate_expected_gpu_timed_accumulator(request);
    request.passes = 24;
    const GpuDualChecksum pass_24 =
        calculate_expected_gpu_timed_accumulator(request);
    request.passes = 63;
    const GpuDualChecksum pass_63 =
        calculate_expected_gpu_timed_accumulator(request);
    request.passes = 64;
    const GpuDualChecksum pass_64 =
        calculate_expected_gpu_timed_accumulator(request);

    SCOPED_TRACE(::testing::Message()
                 << "operation=" << gpu_operation_to_string(operation));
    EXPECT_EQ(pass_24, kExpectedPass24[operation_index]);
    EXPECT_EQ(pass_64, kExpectedPass64[operation_index]);
    EXPECT_NE(pass_23, pass_24);
    EXPECT_NE(pass_24, pass_64);
    EXPECT_NE(pass_63, pass_64);
  }
}
