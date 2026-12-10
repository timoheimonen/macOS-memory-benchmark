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
 * @file test_tlb_executor.cpp
 * @brief Unit tests for TLB executor buffer management, mlock, prefault, mprotect, timing, and end-pointer checks
 * @date 2026
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <vector>

#include "core/config/constants.h"
#include "core/timing/timer.h"
#include "tlb_analysis/tlb_analysis.h"
#include "tlb_analysis/tlb_executor.h"
#include "tlb_analysis/tlb_json.h"

namespace {

uint64_t g_fake_ticks = 1000ULL;

uint64_t fake_mach_absolute_time() {
  const uint64_t current = g_fake_ticks;
  g_fake_ticks += 50000ULL;
  return current;
}

kern_return_t fake_mach_timebase_info(mach_timebase_info_t info) {
  if (info == nullptr) {
    return KERN_INVALID_ARGUMENT;
  }
  info->numer = 1;
  info->denom = 1;
  return KERN_SUCCESS;
}

struct ScopedFakeTimer {
  ScopedFakeTimer() {
    g_fake_ticks = 1000ULL;
    TimerSystemCalls calls;
    calls.absolute_time = &fake_mach_absolute_time;
    calls.timebase_info = &fake_mach_timebase_info;
    set_timer_system_calls_for_testing(calls);
  }
  ~ScopedFakeTimer() { reset_timer_system_calls_for_testing(); }
};

TlbBufferContext make_small_buffer_context(size_t size_bytes) {
  TlbBufferContext ctx;
  ctx.buffer = allocate_buffer_with_evidence(size_bytes, false, "tlb_executor_unit_test");
  ctx.selected_buffer_mb = size_bytes / (1024ULL * 1024ULL);
  ctx.selected_buffer_bytes = size_bytes;
  ctx.estimated_peak_memory_bytes = size_bytes;
  return ctx;
}

TlbRuntimeProfile make_fast_runtime_profile() {
  TlbRuntimeProfile profile;
  profile.name = "unit-test";
  profile.min_rounds = 1;
  profile.max_rounds = 1;
  profile.maximum_accesses = 10000;
  profile.minimum_chain_cycles = 2;
  profile.target_measurement_ns = 100000.0;
  return profile;
}

uintptr_t* follow_chain_steps(uintptr_t* head, size_t count) {
  uintptr_t* cur = head;
  for (size_t i = 0; i < count; ++i) {
    cur = reinterpret_cast<uintptr_t*>(*cur);
  }
  return cur;
}

TEST(TlbExecutorTest, RejectsInvalidBufferBudgetAndRecordsMlockOutcome) {
  TlbBufferContext ctx;
  EXPECT_FALSE(allocate_tlb_buffer_context(0, 4096, ctx));
  EXPECT_FALSE(allocate_tlb_buffer_context(16384, 128, ctx));
  release_tlb_buffer_context(ctx);

  constexpr size_t kBufBytes = 2ULL * 1024ULL * 1024ULL;
  TlbBufferContext small = make_small_buffer_context(kBufBytes);
  ASSERT_NE(small.buffer.ptr, nullptr);

  TlbExecutorTestControl control;
  control.force_mlock_fail = true;
  lock_tlb_buffer(small, &control);
  EXPECT_FALSE(small.buffer_locked);
  EXPECT_NE(small.buffer_lock_errno, 0);
  EXPECT_FALSE(small.buffer_lock_error.empty());

  control.force_mlock_fail = false;
  control.mlock_override = [](void*, size_t) { return true; };
  lock_tlb_buffer(small, &control);
  EXPECT_TRUE(small.buffer_locked);
  EXPECT_TRUE(small.buffer_currently_locked);
  EXPECT_EQ(small.buffer_lock_errno, 0);
  EXPECT_TRUE(small.buffer_lock_error.empty());

  small.buffer_currently_locked = false;  // Prevent real munlock on mock-locked region.
  release_tlb_buffer_context(small, &control);
  EXPECT_TRUE(small.buffer_locked);
  EXPECT_FALSE(small.buffer_currently_locked);
  EXPECT_EQ(small.buffer_lock_errno, 0);
  EXPECT_TRUE(small.buffer_lock_error.empty());
}

TEST(TlbExecutorTest, PreservesBufferLockOutcomeAcrossReleaseInAuditJson) {
  constexpr size_t kBufBytes = 2ULL * 1024ULL * 1024ULL;
  TlbAnalysisConfig config;
  config.tlb_sweep_density = TlbSweepDensity::Low;
  config.tlb_seed = 42ULL;
  const std::vector<TlbSweepPoint> sweep_points;
  const std::vector<TlbMeasurementRecord> records;
  const std::vector<size_t> localities;
  const TlbBoundaryDetection empty_boundary;
  const PrivateCacheKneeDetection empty_knee;
  const std::string cpu_name = "Apple M4";

  auto build_json_for_context = [&](const TlbBufferContext& ctx) {
    TlbAnalysisJsonContext json_ctx{
        config,
        cpu_name,
        4,
        6,
        10,
        16384,
        131072,
        4ULL * 1024ULL * 1024ULL,
        1048576,
        256,
        2,
        10000,
        16384,
        512ULL * Constants::BYTES_PER_MB,
        ctx.selected_buffer_mb,
        ctx.buffer_locked,
        "complete",
        "complete",
        true,
        true,
        false,
        "",
        0,
        0,
        0,
        0,
        true,
        true,
        sweep_points,
        records,
        localities,
        empty_boundary,
        empty_boundary,
        empty_knee,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        false,
        0,
        0,
        false,
        false,
        0.5,
        make_fast_runtime_profile(),
        4096,
        3276,
        ctx.estimated_peak_memory_bytes,
        ctx.buffer_lock_errno,
        ctx.buffer_lock_error,
        {},
        {},
        &ctx.buffer,
        {},
        {},
        "2026-01-01T00:00:00Z",
        {},
        {},
        false,
        0,
        0,
        "terminal",
        1,
        {},
    };
    return build_tlb_analysis_json(json_ctx);
  };

  {
    TlbBufferContext locked_ctx = make_small_buffer_context(kBufBytes);
    ASSERT_NE(locked_ctx.buffer.ptr, nullptr);
    TlbExecutorTestControl control;
    control.mlock_override = [](void*, size_t) { return true; };
    lock_tlb_buffer(locked_ctx, &control);
    ASSERT_TRUE(locked_ctx.buffer_locked);
    ASSERT_TRUE(locked_ctx.buffer_currently_locked);

    locked_ctx.buffer_currently_locked = false;  // Prevent real munlock on mock-locked region.
    release_tlb_buffer_context(locked_ctx, &control);
    EXPECT_EQ(locked_ctx.buffer.ptr, nullptr);
    EXPECT_FALSE(locked_ctx.buffer_currently_locked);
    EXPECT_TRUE(locked_ctx.buffer_locked);

    const nlohmann::ordered_json json_out = build_json_for_context(locked_ctx);
    EXPECT_TRUE(json_out["buffer_lock"]["locked"]);
    EXPECT_EQ(json_out["buffer_lock"]["errno"], 0);
    EXPECT_EQ(json_out["buffer_lock"]["error"], "");
    EXPECT_TRUE(json_out["quality_warnings"].empty());
  }

  {
    TlbBufferContext failed_ctx = make_small_buffer_context(kBufBytes);
    ASSERT_NE(failed_ctx.buffer.ptr, nullptr);
    TlbExecutorTestControl control;
    control.force_mlock_fail = true;
    lock_tlb_buffer(failed_ctx, &control);
    ASSERT_FALSE(failed_ctx.buffer_locked);
    ASSERT_NE(failed_ctx.buffer_lock_errno, 0);
    ASSERT_FALSE(failed_ctx.buffer_lock_error.empty());

    release_tlb_buffer_context(failed_ctx, &control);
    EXPECT_FALSE(failed_ctx.buffer_locked);
    EXPECT_NE(failed_ctx.buffer_lock_errno, 0);

    const nlohmann::ordered_json json_out = build_json_for_context(failed_ctx);
    EXPECT_FALSE(json_out["buffer_lock"]["locked"]);
    EXPECT_EQ(json_out["buffer_lock"]["errno"], failed_ctx.buffer_lock_errno);
    EXPECT_EQ(json_out["buffer_lock"]["error"], failed_ctx.buffer_lock_error);
    ASSERT_EQ(json_out["quality_warnings"].size(), 1u);
    EXPECT_EQ(json_out["quality_warnings"][0], "mlock-failed");
  }
}

TEST(TlbExecutorTest, ExecutesChainMeasurementWithReadOnlyProtectionMachTimingAndSha256) {
  ScopedFakeTimer fake_timer;
  auto timer_opt = HighResTimer::create();
  ASSERT_TRUE(timer_opt.has_value());

  constexpr size_t kPageSize = 16384;
  constexpr size_t kBufBytes = 2ULL * 1024ULL * 1024ULL;
  TlbBufferContext ctx = make_small_buffer_context(kBufBytes);
  ASSERT_NE(ctx.buffer.ptr, nullptr);

  std::vector<int> prot_transitions;
  TlbExecutorTestControl control;
  control.mprotect_override = [&](void*, size_t, int prot) {
    prot_transitions.push_back(prot);
    return true;
  };
  control.chase_override = [](uintptr_t* head, size_t count) { return follow_chain_steps(head, count); };

  TlbMeasurementTask task;
  task.pass = TlbMeasurementPass::Base;
  task.point_index = 0;
  task.locality_bytes = 64ULL * 1024ULL;
  task.round_index = 0;
  task.order_index = 0;
  task.seed = 99999ULL;

  TlbChainScratch scratch;
  TlbChainMeasurement measurement;
  const TlbTaskMeasureStatus status = execute_tlb_chain_measurement(
      ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      *timer_opt, make_fast_runtime_profile(), scratch, measurement, &control);

  EXPECT_EQ(status, TlbTaskMeasureStatus::Success);
  EXPECT_EQ(measurement.status, "measured");
  EXPECT_EQ(measurement.reason_code, "measured");
  EXPECT_TRUE(measurement.pilot_end_pointer_verified);
  EXPECT_TRUE(measurement.main_end_pointer_verified);
  EXPECT_TRUE(measurement.chain_protected_read_only);
  ASSERT_TRUE(measurement.pilot_cpu_raw.has_value());
  ASSERT_TRUE(measurement.main_cpu_raw.has_value());
  EXPECT_GT(measurement.pilot_cpu_raw->delta_ticks, 0ULL);
  EXPECT_GT(measurement.main_cpu_raw->delta_ticks, 0ULL);
  EXPECT_EQ(measurement.diagnostics.chain_permutation_sha256.size(), 64u);
  EXPECT_GT(measurement.latency_ns, 0.0);
  ASSERT_FALSE(prot_transitions.empty());
  EXPECT_EQ(prot_transitions.back(), PROT_READ);

  // Second run triggers RW restore before rebuilding and PROT_READ again before chasing.
  prot_transitions.clear();
  TlbChainMeasurement second;
  const TlbTaskMeasureStatus status2 = execute_tlb_chain_measurement(
      ctx, 64, kPageSize, task, TlbChainLayout::Packed, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      *timer_opt, make_fast_runtime_profile(), scratch, second, &control);
  EXPECT_EQ(status2, TlbTaskMeasureStatus::Success);
  ASSERT_EQ(prot_transitions.size(), 2u);
  EXPECT_EQ(prot_transitions[0], PROT_READ | PROT_WRITE);
  EXPECT_EQ(prot_transitions[1], PROT_READ);
  EXPECT_NE(second.diagnostics.chain_permutation_sha256, measurement.diagnostics.chain_permutation_sha256);

  release_tlb_buffer_context(ctx, &control);
}

TEST(TlbExecutorTest, RejectsEndPointerMismatchKernelFailureZeroElapsedAndMprotectFailure) {
  ScopedFakeTimer fake_timer;
  auto timer_opt = HighResTimer::create();
  ASSERT_TRUE(timer_opt.has_value());

  constexpr size_t kPageSize = 16384;
  constexpr size_t kBufBytes = 2ULL * 1024ULL * 1024ULL;
  TlbBufferContext ctx = make_small_buffer_context(kBufBytes);
  ASSERT_NE(ctx.buffer.ptr, nullptr);

  TlbMeasurementTask task;
  task.pass = TlbMeasurementPass::Base;
  task.point_index = 0;
  task.locality_bytes = 64ULL * 1024ULL;
  task.round_index = 0;
  task.order_index = 0;
  task.seed = 123456ULL;
  TlbChainScratch scratch;
  const TlbRuntimeProfile profile = make_fast_runtime_profile();

  // 1. Pilot end-pointer mismatch
  {
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int) { return true; };
    control.chase_override = [](uintptr_t* head, size_t) { return head + 1; };
    TlbChainMeasurement m;
    testing::internal::CaptureStderr();
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
    EXPECT_EQ(m.reason_code, "pilot-end-pointer-mismatch");
    EXPECT_FALSE(m.pilot_end_pointer_verified);
  }

  // 2. Main end-pointer mismatch (pilot ok, main wrong)
  {
    size_t call_count = 0;
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int) { return true; };
    control.chase_override = [&](uintptr_t* head, size_t count) -> uintptr_t* {
      ++call_count;
      if (call_count == 1) {
        return follow_chain_steps(head, count);
      }
      return head + 1;
    };
    TlbChainMeasurement m;
    testing::internal::CaptureStderr();
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
    EXPECT_EQ(m.reason_code, "main-end-pointer-mismatch");
    EXPECT_TRUE(m.pilot_end_pointer_verified);
    EXPECT_FALSE(m.main_end_pointer_verified);
  }

  // 3. Forced kernel failure
  {
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int) { return true; };
    control.force_kernel_fail = true;
    TlbChainMeasurement m;
    testing::internal::CaptureStderr();
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
  }

  // 4. Forced zero elapsed time
  {
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int) { return true; };
    control.chase_override = [](uintptr_t* head, size_t count) { return follow_chain_steps(head, count); };
    control.force_zero_elapsed = true;
    TlbChainMeasurement m;
    testing::internal::CaptureStderr();
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
  }

  // 5. mprotect(PROT_READ) failure
  {
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int prot) { return prot != PROT_READ; };
    TlbChainMeasurement m;
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
    EXPECT_EQ(m.reason_code, "chain-readonly-protection-failed");
    EXPECT_FALSE(m.chain_protected_read_only);
  }

  // 6. mprotect(PROT_READ | PROT_WRITE) restore failure when buffer is marked read-only
  {
    ctx.buffer.read_only_protected = true;
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int prot) { return prot != (PROT_READ | PROT_WRITE); };
    TlbChainMeasurement m;
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
    EXPECT_EQ(m.reason_code, "chain-rw-restore-failed");
    ctx.buffer.read_only_protected = false;
  }

  // 7. Invalid measurement arguments (page_size == 0)
  {
    TlbChainMeasurement m;
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, 0, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, nullptr);
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
    EXPECT_EQ(m.reason_code, "invalid-measurement-arguments");
  }

  // 8. Chain setup failure (locality exceeds buffer)
  {
    TlbMeasurementTask huge_task = task;
    huge_task.locality_bytes = kBufBytes * 2;
    TlbExecutorTestControl control;
    control.mprotect_override = [](void*, size_t, int) { return true; };
    TlbChainMeasurement m;
    testing::internal::CaptureStderr();
    const TlbTaskMeasureStatus st = execute_tlb_chain_measurement(
        ctx, 64, kPageSize, huge_task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
        *timer_opt, profile, scratch, m, &control);
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(st, TlbTaskMeasureStatus::Error);
    EXPECT_EQ(m.status, "invalid");
    EXPECT_EQ(m.reason_code, "chain-setup-failed");
  }

  release_tlb_buffer_context(ctx);
}

TEST(TlbExecutorIntegrationTest, RealArm64PointerChaseAndReadOnlyProtectionIntegration) {
  auto timer_opt = HighResTimer::create();
  ASSERT_TRUE(timer_opt.has_value());

  constexpr size_t kPageSize = 16384;
  constexpr size_t kBufBytes = 2ULL * 1024ULL * 1024ULL;
  TlbBufferContext ctx = make_small_buffer_context(kBufBytes);
  ASSERT_NE(ctx.buffer.ptr, nullptr);

  TlbMeasurementTask task;
  task.pass = TlbMeasurementPass::Base;
  task.point_index = 0;
  task.locality_bytes = 64ULL * 1024ULL;
  task.round_index = 0;
  task.order_index = 0;
  task.seed = 424242ULL;

  TlbChainScratch scratch;
  TlbChainMeasurement spread_m;
  const TlbRuntimeProfile profile = make_fast_runtime_profile();
  const TlbTaskMeasureStatus spread_st = execute_tlb_chain_measurement(
      ctx, 64, kPageSize, task, TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      *timer_opt, profile, scratch, spread_m, nullptr);

  EXPECT_EQ(spread_st, TlbTaskMeasureStatus::Success);
  EXPECT_EQ(spread_m.status, "measured");
  EXPECT_EQ(spread_m.reason_code, "measured");
  EXPECT_TRUE(spread_m.pilot_end_pointer_verified);
  EXPECT_TRUE(spread_m.main_end_pointer_verified);
  EXPECT_TRUE(spread_m.chain_protected_read_only);
  EXPECT_GT(spread_m.latency_ns, 0.0);
  ASSERT_TRUE(spread_m.pilot_cpu_raw.has_value());
  ASSERT_TRUE(spread_m.main_cpu_raw.has_value());
  EXPECT_GT(spread_m.main_cpu_raw->delta_ticks, 0ULL);
  EXPECT_EQ(spread_m.diagnostics.chain_permutation_sha256.size(), 64u);

  // Follow-up packed run exercises real mprotect RW restore -> rebuild -> PROT_READ -> real ASM chase.
  TlbChainMeasurement packed_m;
  const TlbTaskMeasureStatus packed_st = execute_tlb_chain_measurement(
      ctx, 64, kPageSize, task, TlbChainLayout::Packed, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      *timer_opt, profile, scratch, packed_m, nullptr);
  EXPECT_EQ(packed_st, TlbTaskMeasureStatus::Success);
  EXPECT_TRUE(packed_m.pilot_end_pointer_verified);
  EXPECT_TRUE(packed_m.main_end_pointer_verified);
  EXPECT_TRUE(packed_m.chain_protected_read_only);
  EXPECT_GT(packed_m.latency_ns, 0.0);
  EXPECT_NE(packed_m.diagnostics.chain_permutation_sha256, spread_m.diagnostics.chain_permutation_sha256);

  release_tlb_buffer_context(ctx);
}

}  // namespace
