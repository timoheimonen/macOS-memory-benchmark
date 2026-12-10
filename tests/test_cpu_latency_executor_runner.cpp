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

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "core/memory/memory_manager.h"
#include "core/timing/timer.h"
#include "cpu_latency/cpu_latency_executor.h"
#include "cpu_latency/cpu_latency_runner.h"

namespace {

uintptr_t* chase_chain_cpp(uintptr_t* ptr, size_t steps) {
  uintptr_t* cur = ptr;
  for (size_t i = 0; i < steps; ++i) {
    cur = reinterpret_cast<uintptr_t*>(*cur);
  }
  return cur;
}

CpuLatencyConfig make_small_config(std::optional<size_t> iterations = 2,
                                   size_t loops = 3,
                                   size_t samples = 4,
                                   bool compare_locality = false) {
  CpuLatencyConfig cfg;
  cfg.buffer_size_mb = 1;
  cfg.custom_cache_size_kb = 16;
  cfg.iterations = iterations;
  cfg.user_specified_iterations = iterations.has_value();
  cfg.loop_count = loops;
  cfg.latency_samples = samples;
  cfg.latency_stride_bytes = 256;
  cfg.latency_chain_mode = LatencyChainMode::Auto;
  cfg.latency_tlb_locality_kb = 16;
  cfg.compare_locality = compare_locality;
  cfg.seed = 424242ULL;
  cfg.user_specified_seed = true;
  return cfg;
}

CpuLatencySystemInfo make_sys_info() {
  CpuLatencySystemInfo info;
  info.l1_cache_bytes = 128ULL * 1024ULL;
  info.l2_cache_bytes = 16ULL * 1024ULL * 1024ULL;
  info.page_size_bytes = 16384ULL;
  info.available_memory_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  return info;
}

int fail_madvise_einval(void*, size_t, int) {
  errno = EINVAL;
  return -1;
}

int fail_mprotect_eacces(void*, size_t, int) {
  errno = EACCES;
  return -1;
}

std::atomic<uint64_t> g_mock_ticks{1000000ULL};
std::atomic<uint64_t> g_mock_step_ticks{1000000ULL};
std::atomic<bool> g_mock_is_stop{false};
std::vector<uint64_t> g_mock_scripted_steps;
std::atomic<size_t> g_mock_script_index{0};
std::atomic<uint32_t> g_mock_timebase_numer{125};
std::atomic<uint32_t> g_mock_timebase_denom{3};

uint64_t mock_absolute_time() {
  const bool stop_call = g_mock_is_stop.exchange(!g_mock_is_stop.load(std::memory_order_relaxed),
                                                 std::memory_order_relaxed);
  if (!stop_call) {
    return g_mock_ticks.load(std::memory_order_relaxed);
  }
  uint64_t step = g_mock_step_ticks.load(std::memory_order_relaxed);
  const size_t idx = g_mock_script_index.fetch_add(1, std::memory_order_relaxed);
  if (idx < g_mock_scripted_steps.size()) {
    step = g_mock_scripted_steps[idx];
  }
  return g_mock_ticks.fetch_add(step, std::memory_order_relaxed) + step;
}

kern_return_t mock_timebase_info(mach_timebase_info_t info) {
  info->numer = g_mock_timebase_numer.load(std::memory_order_relaxed);
  info->denom = g_mock_timebase_denom.load(std::memory_order_relaxed);
  return KERN_SUCCESS;
}

kern_return_t fail_timebase_info(mach_timebase_info_t) {
  return KERN_FAILURE;
}

void install_lat_mock_clock(uint64_t step_ticks, std::vector<uint64_t> scripted = {}) {
  g_mock_ticks.store(1000000ULL, std::memory_order_relaxed);
  g_mock_step_ticks.store(step_ticks, std::memory_order_relaxed);
  g_mock_is_stop.store(false, std::memory_order_relaxed);
  g_mock_scripted_steps = std::move(scripted);
  g_mock_script_index.store(0, std::memory_order_relaxed);
  g_mock_timebase_numer.store(125, std::memory_order_relaxed);
  g_mock_timebase_denom.store(3, std::memory_order_relaxed);
  TimerSystemCalls timer_calls;
  timer_calls.absolute_time = mock_absolute_time;
  timer_calls.timebase_info = mock_timebase_info;
  set_timer_system_calls_for_testing(timer_calls);
}

class CpuLatencyExecutorRunnerTest : public ::testing::Test {
 protected:
  void TearDown() override {
    reset_memory_system_calls_for_testing();
    reset_timer_system_calls_for_testing();
    g_mock_is_stop.store(false, std::memory_order_relaxed);
    g_mock_scripted_steps.clear();
    g_mock_script_index.store(0, std::memory_order_relaxed);
  }
};

class CpuLatencyExecutorRunnerIntegrationTest : public CpuLatencyExecutorRunnerTest {};

TEST_F(CpuLatencyExecutorRunnerIntegrationTest, MadviseNonFatalAndMprotectFailureIntegration) {
  const auto cfg = make_small_config(2, 1, 4, false);
  const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
  ASSERT_TRUE(plan.valid);

  // Non-fatal madvise failure is recorded in AllocatedBufferEvidence.
  MemorySystemCalls madvise_fail;
  madvise_fail.advise = fail_madvise_einval;
  set_memory_system_calls_for_testing(madvise_fail);

  CpuLatencyResourceSet res;
  ASSERT_TRUE(prepare_cpu_latency_resources(plan, true, res));
  const auto& custom_buf =
      res.targets[cpu_latency_target_index(CpuLatencyTarget::Custom)];
  EXPECT_FALSE(custom_buf.buffer.madvise_applied);
  EXPECT_EQ(custom_buf.buffer.madvise_errno, EINVAL);
  EXPECT_TRUE(custom_buf.buffer.read_only_protected);
  EXPECT_TRUE(custom_buf.hamiltonian_prevalidated);
  release_cpu_latency_resources(res);

  // mprotect failure fails resource preparation cleanly.
  MemorySystemCalls mprotect_fail;
  mprotect_fail.protect = fail_mprotect_eacces;
  set_memory_system_calls_for_testing(mprotect_fail);
  EXPECT_FALSE(prepare_cpu_latency_resources(plan, false, res));
  EXPECT_EQ(res.reason_code, CpuLatencyExecutorReason::CHAIN_READONLY_FAILED);
  release_cpu_latency_resources(res);
}

TEST_F(CpuLatencyExecutorRunnerTest, ExecutorFaultAndPointerCorruptionInjection) {
  const auto cfg = make_small_config(2, 1, 4, false);
  const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
  ASSERT_TRUE(plan.valid);

  CpuLatencyResourceSet res;
  ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));
  const auto& custom_tplan = *plan.find_target(CpuLatencyTarget::Custom);
  const auto& custom_buf =
      res.targets[cpu_latency_target_index(CpuLatencyTarget::Custom)];
  const auto exec_plan =
      build_cpu_latency_target_execution_plan(custom_tplan, 2, true);
  ASSERT_TRUE(exec_plan.valid);

  install_lat_mock_clock(1000ULL);
  auto timer_opt = HighResTimer::create();
  ASSERT_TRUE(timer_opt.has_value());

  // 1. Hamiltonian prevalidation failure injection.
  {
    CpuLatencyExecutorTestControl ctrl;
    ctrl.force_hamiltonian_fail = true;
    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *timer_opt, 4, &ctrl);
    EXPECT_FALSE(ex.valid);
    EXPECT_EQ(ex.reason_code,
              CpuLatencyExecutorReason::CHAIN_HAMILTONIAN_FAILED);
    EXPECT_EQ(ex.validation_checks[1].valid, std::optional<bool>(false));
  }

  // 2. Kernel failure injection.
  {
    CpuLatencyExecutorTestControl ctrl;
    ctrl.force_kernel_fail = true;
    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *timer_opt, 4, &ctrl);
    EXPECT_FALSE(ex.valid);
    EXPECT_EQ(ex.reason_code, CpuLatencyExecutorReason::KERNEL_FAILED);
  }

  // 3. Zero elapsed time injection.
  {
    CpuLatencyExecutorTestControl ctrl;
    ctrl.force_zero_elapsed = true;
    ctrl.chase_override = chase_chain_cpp;
    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *timer_opt, 4, &ctrl);
    EXPECT_FALSE(ex.valid);
    EXPECT_EQ(ex.reason_code, CpuLatencyExecutorReason::INVALID_ELAPSED_TIME);
  }

  // 4. Main final-pointer corruption detected cleanly.
  {
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t) -> uintptr_t* {
      return chain_node_to_pointer(ptr, custom_tplan.stride_bytes, 1);
    };
    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *timer_opt, 4, &ctrl);
    EXPECT_FALSE(ex.valid);
    EXPECT_EQ(ex.reason_code,
              CpuLatencyExecutorReason::MAIN_FINAL_POINTER_FAILED);
    EXPECT_EQ(ex.final_pointer.actual_node, std::optional<size_t>(1u));
    EXPECT_EQ(ex.final_pointer.valid, std::optional<bool>(false));
    EXPECT_EQ(ex.validation_checks[3].valid, std::optional<bool>(false));
  }

  // 5. Sample-window end-pointer corruption detected cleanly while main passes.
  {
    int call_num = 0;
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      ++call_num;
      if (call_num == 1) {
        return ptr;  // Main pass returns node 0 as expected.
      }
      // First sample window returns corrupted node 0 when steps != full cycle.
      if (call_num == 2) {
        return static_cast<uintptr_t*>(custom_buf.buffer.ptr.get());
      }
      (void)steps;
      return ptr;
    };
    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *timer_opt, 3, &ctrl);
    EXPECT_FALSE(ex.valid);
    EXPECT_EQ(ex.reason_code,
              CpuLatencyExecutorReason::SAMPLE_WINDOW_END_POINTER_FAILED);
    ASSERT_TRUE(ex.sample_windows.has_value());
    EXPECT_FALSE(ex.sample_windows->validation_valid);
    EXPECT_FALSE(ex.sample_windows->all_end_pointers_valid);
    EXPECT_EQ(ex.validation_checks[4].valid, std::optional<bool>(false));
  }

  // 6. Valid execution with -n 0 marks sample-window check not-applicable (pure C++ chase).
  {
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = chase_chain_cpp;
    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *timer_opt, 0, &ctrl);
    EXPECT_TRUE(ex.valid);
    EXPECT_FALSE(ex.sample_windows.has_value());
    EXPECT_FALSE(ex.validation_checks[4].applicable);
    EXPECT_FALSE(ex.validation_checks[4].evaluated.has_value());
  }

  release_cpu_latency_resources(res);
}

TEST_F(CpuLatencyExecutorRunnerTest,
       SampleWindowsClampAndContinueFromPriorTerminalPointer) {
  const auto cfg = make_small_config(1, 1, 0, false);
  const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
  ASSERT_TRUE(plan.valid);

  CpuLatencyResourceSet res;
  ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));
  const auto& custom_tplan = *plan.find_target(CpuLatencyTarget::Custom);
  const auto& custom_buf =
      res.targets[cpu_latency_target_index(CpuLatencyTarget::Custom)];
  const auto exec_plan =
      build_cpu_latency_target_execution_plan(custom_tplan, 1, true);
  ASSERT_TRUE(exec_plan.valid);
  ASSERT_EQ(custom_tplan.node_count, 64u);
  ASSERT_EQ(exec_plan.access_count, 64u);

  uintptr_t* const base_ptr = static_cast<uintptr_t*>(custom_buf.buffer.ptr.get());

  auto run_sampling_case = [&](size_t requested_samples,
                               const std::vector<size_t>& expected_window_steps) {
    install_lat_mock_clock(1000ULL);
    auto mock_timer_opt = HighResTimer::create();
    ASSERT_TRUE(mock_timer_opt.has_value());

    std::vector<uintptr_t*> observed_starts;
    std::vector<uintptr_t*> observed_ends;
    std::vector<size_t> observed_steps;
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      observed_starts.push_back(ptr);
      observed_steps.push_back(steps);
      uintptr_t* cur = ptr;
      for (size_t step = 0; step < steps; ++step) {
        cur = reinterpret_cast<uintptr_t*>(*cur);
      }
      observed_ends.push_back(cur);
      return cur;
    };

    const auto ex = execute_cpu_latency_attempt(
        custom_tplan, exec_plan, custom_buf, *mock_timer_opt,
        requested_samples, &ctrl);
    reset_timer_system_calls_for_testing();

    EXPECT_TRUE(ex.valid);
    EXPECT_EQ(ex.reason_code, CpuLatencyExecutorReason::VALID);
    EXPECT_EQ(ex.validation_checks[3].valid, std::optional<bool>(true));
    EXPECT_EQ(ex.validation_checks[4].valid, std::optional<bool>(true));
    ASSERT_TRUE(ex.sample_windows.has_value());
    EXPECT_EQ(ex.sample_windows->sample_count, expected_window_steps.size());
    EXPECT_TRUE(ex.sample_windows->validation_valid);
    EXPECT_TRUE(ex.sample_windows->all_end_pointers_valid);
    ASSERT_EQ(observed_steps.size(), 1u + expected_window_steps.size());
    EXPECT_EQ(observed_steps[0], exec_plan.access_count);
    EXPECT_EQ(observed_starts[0], base_ptr);
    EXPECT_EQ(observed_ends[0], base_ptr);
    EXPECT_EQ(observed_starts[1], base_ptr);

    size_t cum_steps = 0;
    for (size_t i = 0; i < expected_window_steps.size(); ++i) {
      EXPECT_EQ(observed_steps[1u + i], expected_window_steps[i]);
      if (i > 0) {
        EXPECT_EQ(observed_starts[1u + i], observed_ends[i]);
        EXPECT_NE(observed_starts[1u + i], base_ptr);
      }
      cum_steps += expected_window_steps[i];
      EXPECT_EQ(ex.sample_windows->end_node_indices[i],
                std::optional<size_t>(
                    static_cast<size_t>(custom_buf.indices[cum_steps % custom_tplan.node_count])));
    }
    EXPECT_EQ(observed_ends.back(), base_ptr);
  };

  // Single sample window (requested_samples = 1): 1 window spanning all 64 accesses.
  run_sampling_case(1, {64});

  // Remainder distribution across early sample windows: 64 / 6 = 10 rem 4.
  run_sampling_case(6, {11, 11, 11, 11, 10, 10});

  // Requested samples > access_count clamps to access_count (64 windows of 1 access each).
  run_sampling_case(100, std::vector<size_t>(64, 1u));

  release_cpu_latency_resources(res);
}

TEST_F(CpuLatencyExecutorRunnerTest, ContinuousHeadlineIsIndependentOfSampleWindowTimings) {
  auto cfg = make_small_config(1, 1, 4, false);
  cfg.buffer_size_mb = 0;
  cfg.custom_cache_size_kb = 16;
  const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
  ASSERT_TRUE(plan.valid);
  CpuLatencyResourceSet res;
  ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

  // Main continuous pass gets 240 ticks (= 10000 ns across 64 accesses -> 156.25 ns/access).
  // Sample windows get 24000 ticks each (= 1,000,000 ns across 16 accesses -> 62,500 ns/access).
  // Warmup consumes 1 timer pair (240 ticks), then measured loop 0 consumes 1 main + 4 sample pairs.
  install_lat_mock_clock(240ULL, {240ULL, 240ULL, 24000ULL, 24000ULL, 24000ULL, 24000ULL});
  CpuLatencyExecutorTestControl ctrl;
  ctrl.chase_override = chase_chain_cpp;
  CpuLatencyRunnerHooks hooks;
  hooks.executor_test_control = &ctrl;

  CpuLatencyResult result;
  ASSERT_EQ(run_cpu_latency_suite(cfg, plan, res, result, hooks), EXIT_SUCCESS);
  ASSERT_EQ(result.measurements.size(), 1u);
  ASSERT_TRUE(result.measurements[0].latency_ns.has_value());
  EXPECT_NEAR(*result.measurements[0].latency_ns, 156.25, 1e-6);
  const auto& agg = result.aggregates[cpu_latency_target_index(CpuLatencyTarget::Custom)];
  ASSERT_TRUE(agg.value.has_value());
  EXPECT_NEAR(*agg.value, 156.25, 1e-6);
  ASSERT_EQ(agg.pooled_samples_ns.size(), 4u);
  EXPECT_NEAR(agg.pooled_statistics.median, 62500.0, 1e-3);
  release_cpu_latency_resources(res);
}

TEST_F(CpuLatencyExecutorRunnerTest, AutoCalibrationScalesUpDownInterruptAndFailsCleanly) {
  const auto cfg = make_small_config(std::nullopt, 2, 4, false);
  const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
  ASSERT_TRUE(plan.valid);
  CpuLatencyResourceSet res;
  ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

  CpuLatencyExecutorTestControl ctrl;
  ctrl.chase_override = chase_chain_cpp;

  // 1. Scale up: pilot = 0.025s (600,000 ticks) -> correction = 0.150s (3,600,000 ticks, in [0.100s, 0.300s]).
  {
    install_lat_mock_clock(3600000ULL, {
        3600000ULL, 600000ULL, 3600000ULL,  // Custom: shape_warmup, pilot, correction
        3600000ULL, 600000ULL, 3600000ULL,  // MainMemory: shape_warmup, pilot, correction
    });
    CpuLatencyResult result;
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Complete);
    EXPECT_TRUE(result.run_accepted);
    EXPECT_TRUE(result.results_complete);
    EXPECT_TRUE(result.target_order_balance_complete);

    for (CpuLatencyTarget t : plan.active_targets) {
      const size_t t_idx = cpu_latency_target_index(t);
      ASSERT_TRUE(result.frozen_plan_refs[t_idx].has_value());
      const auto& attempts = result.calibration_attempts[t_idx];
      ASSERT_GE(attempts.size(), 4u);
      EXPECT_EQ(attempts[0].purpose, "calibration_shape_warmup");
      EXPECT_EQ(attempts[1].purpose, "pilot");
      EXPECT_EQ(attempts[2].purpose, "correction");
      EXPECT_EQ(attempts.back().purpose, "frozen_measurement_warmup");
    }

    ASSERT_EQ(result.loops.size(), 2u);
    EXPECT_EQ(result.loops[0].planned_order,
              (std::vector<CpuLatencyTarget>{CpuLatencyTarget::Custom,
                                             CpuLatencyTarget::MainMemory}));
    EXPECT_EQ(result.loops[1].planned_order,
              (std::vector<CpuLatencyTarget>{CpuLatencyTarget::MainMemory,
                                             CpuLatencyTarget::Custom}));
  }

  // 2. Scale down to 1 cycle on MainMemory (4096 nodes >= min accesses floor, so min cycles == 1).
  {
    auto single_cfg = make_small_config(std::nullopt, 1, 0, false);
    single_cfg.buffer_size_mb = 1;
    single_cfg.custom_cache_size_kb = 0;
    const auto single_plan = build_cpu_latency_work_plan(single_cfg, make_sys_info());
    ASSERT_TRUE(single_plan.valid);
    CpuLatencyResourceSet single_res;
    ASSERT_TRUE(prepare_cpu_latency_resources(single_plan, false, single_res));

    install_lat_mock_clock(3600000ULL, {
        3600000ULL, 2400000000ULL, 8400000ULL, 8400000ULL,
    });
    CpuLatencyResult result;
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    EXPECT_EQ(run_cpu_latency_suite(single_cfg, single_plan, single_res, result, hooks), EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Complete);
    const size_t m_idx = cpu_latency_target_index(CpuLatencyTarget::MainMemory);
    const auto& atts = result.calibration_attempts[m_idx];
    ASSERT_GE(atts.size(), 5u);
    EXPECT_EQ(atts[2].purpose, "single_unit_confirmation_warmup");
    EXPECT_EQ(atts[3].purpose, "single_unit_confirmation");
    EXPECT_EQ(result.target_plans[*result.frozen_plan_refs[m_idx]].complete_chain_cycles, 16u);
    release_cpu_latency_resources(single_res);
  }

  // 3. Interruption during calibration & calibration kernel failure.
  {
    install_lat_mock_clock(600000ULL);
    size_t stop_calls = 0;
    CpuLatencyResult int_res;
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return ++stop_calls >= 2; };
    EXPECT_EQ(run_cpu_latency_suite(cfg, plan, res, int_res, hooks), EXIT_SUCCESS);
    EXPECT_EQ(int_res.status, CpuLatencyRunStatus::Interrupted);
    EXPECT_TRUE(int_res.interruption_requested);

    CpuLatencyExecutorTestControl fail_ctrl = ctrl;
    fail_ctrl.force_kernel_fail = true;
    CpuLatencyResult fail_res;
    CpuLatencyRunnerHooks fail_hooks;
    fail_hooks.executor_test_control = &fail_ctrl;
    EXPECT_EQ(run_cpu_latency_suite(cfg, plan, res, fail_res, fail_hooks), EXIT_FAILURE);
    EXPECT_EQ(fail_res.status, CpuLatencyRunStatus::Failed);
    EXPECT_EQ(fail_res.reason_code, CpuLatencyExecutorReason::KERNEL_FAILED);
  }

  release_cpu_latency_resources(res);
}

TEST_F(CpuLatencyExecutorRunnerTest, InterruptionCheckpointFailureDurationQualityAndCvWarning) {
  EXPECT_EQ(classify_cpu_latency_duration_quality(0.15, false), "unavailable");
  EXPECT_EQ(classify_cpu_latency_duration_quality(0.05, true), "below-target-window");
  EXPECT_EQ(classify_cpu_latency_duration_quality(0.10, true), "within-target-window");
  EXPECT_EQ(classify_cpu_latency_duration_quality(0.30, true), "within-target-window");
  EXPECT_EQ(classify_cpu_latency_duration_quality(0.35, true), "above-target-window");

  CpuLatencyExecutorTestControl ctrl;
  ctrl.chase_override = chase_chain_cpp;
  install_lat_mock_clock(1000ULL);

  // 0. Invalid work plan and timer-creation-failed guards.
  {
    const auto cfg = make_small_config(1, 1, 0, false);
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyWorkPlan invalid_plan;
    invalid_plan.valid = false;
    invalid_plan.reason_code = "work-cap-exceeded";
    CpuLatencyResult bad_plan_res;
    EXPECT_EQ(run_cpu_latency_suite(cfg, invalid_plan, res, bad_plan_res, {}), EXIT_FAILURE);
    EXPECT_EQ(bad_plan_res.reason_code, "work-cap-exceeded");

    TimerSystemCalls bad_timer;
    bad_timer.timebase_info = fail_timebase_info;
    set_timer_system_calls_for_testing(bad_timer);
    CpuLatencyResult timer_fail;
    EXPECT_EQ(run_cpu_latency_suite(cfg, plan, res, timer_fail, {}), EXIT_FAILURE);
    EXPECT_EQ(timer_fail.reason_code, "timer-creation-failed");
    install_lat_mock_clock(1000ULL);
    release_cpu_latency_resources(res);
  }

  // 1. Mid-run interruption cleanly stops prefix and marks remaining rows interrupted.
  {
    const auto cfg = make_small_config(2, 4, 2, false);
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);

    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyResult result;
    std::atomic<bool> stop{false};
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return stop.load(); };
    hooks.before_measurement_hook = [&](size_t loop_idx, size_t pos) {
      if (loop_idx == 1 && pos == 1) {
        stop.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Interrupted);
    EXPECT_TRUE(result.interruption_requested);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.measured_measurements, 3u);
    EXPECT_EQ(result.measurements[3].status,
              CpuLatencyMeasurementStatus::Interrupted);
    EXPECT_FALSE(result.measurements[3].attempted);
    release_cpu_latency_resources(res);
  }

  // 2. Bounded checkpoints (count = 10 -> interval = 2), terminal failure, progress failure, and exception.
  {
    const auto cfg = make_small_config(1, 10, 0, false);
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);

    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyResult result;
    int progress_calls = 0;
    int terminal_calls = 0;
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.progress_snapshots = true;
    hooks.checkpoint = [&](const CpuLatencyResult&,
                           CpuLatencyCheckpointKind kind) {
      if (kind == CpuLatencyCheckpointKind::Progress) {
        ++progress_calls;
        return EXIT_SUCCESS;
      }
      ++terminal_calls;
      return EXIT_FAILURE;  // Terminal failure must NOT be retried.
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(result.counters.measured_measurements, 20u);
    EXPECT_EQ(progress_calls, 4);
    EXPECT_EQ(terminal_calls, 1);
    EXPECT_TRUE(result.checkpoint_failed);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Failed);
    EXPECT_EQ(result.reason_code, "checkpoint-write-failed");
    EXPECT_FALSE(result.run_accepted);

    // Progress checkpoint throwing std::runtime_error stops immediately.
    CpuLatencyResult exc_result;
    size_t exc_calls = 0;
    CpuLatencyRunnerHooks exc_hooks;
    exc_hooks.executor_test_control = &ctrl;
    exc_hooks.progress_snapshots = true;
    exc_hooks.checkpoint = [&](const CpuLatencyResult&, CpuLatencyCheckpointKind) -> int {
      ++exc_calls;
      throw std::runtime_error("lat-disk-io");
    };
    EXPECT_EQ(run_cpu_latency_suite(cfg, plan, res, exc_result, exc_hooks), EXIT_FAILURE);
    EXPECT_EQ(exc_calls, 1u);
    EXPECT_TRUE(exc_result.checkpoint_failed);
    EXPECT_EQ(exc_result.reason_code, "checkpoint-write-failed");
    EXPECT_EQ(exc_result.diagnostic, "lat-disk-io");
    release_cpu_latency_resources(res);
  }

  // 3. 3-loop high-variance scripted clock triggers cv_warning.
  {
    auto cfg3 = make_small_config(1, 3, 0, false);
    cfg3.buffer_size_mb = 0;
    const auto plan3 = build_cpu_latency_work_plan(cfg3, make_sys_info());
    ASSERT_TRUE(plan3.valid);
    CpuLatencyResourceSet res3;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan3, false, res3));
    install_lat_mock_clock(1000ULL, {1000ULL, 1000ULL, 3000ULL, 15000ULL});
    CpuLatencyResult cv_res;
    CpuLatencyRunnerHooks cv_hooks;
    cv_hooks.executor_test_control = &ctrl;
    ASSERT_EQ(run_cpu_latency_suite(cfg3, plan3, res3, cv_res, cv_hooks), EXIT_SUCCESS);
    EXPECT_TRUE(cv_res.aggregates[cpu_latency_target_index(CpuLatencyTarget::Custom)].cv_warning);
    release_cpu_latency_resources(res3);
  }
}

TEST_F(CpuLatencyExecutorRunnerTest, CompareLocalityRunsThreePairedRoundsPerLoop) {
  install_lat_mock_clock(1000ULL);
  const auto cfg = make_small_config(2, 2, 4, true);
  const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
  ASSERT_TRUE(plan.valid);

  CpuLatencyResourceSet res;
  ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

  CpuLatencyExecutorTestControl ctrl;
  ctrl.chase_override = chase_chain_cpp;
  CpuLatencyResult result;
  CpuLatencyRunnerHooks hooks;
  hooks.executor_test_control = &ctrl;
  const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
  EXPECT_EQ(rc, EXIT_SUCCESS);
  EXPECT_EQ(result.status, CpuLatencyRunStatus::Complete);
  EXPECT_TRUE(result.run_accepted);
  EXPECT_EQ(result.locality_rounds.size(), 6u);
  EXPECT_TRUE(result.locality_aggregate.locality_16k_latency_ns.has_value());
  EXPECT_TRUE(result.locality_aggregate.global_random_latency_ns.has_value());
  EXPECT_TRUE(result.locality_aggregate.locality_latency_delta_ns.has_value());
  release_cpu_latency_resources(res);
}

TEST_F(CpuLatencyExecutorRunnerTest,
       CompareLocalityLoopZeroInterruptionLeavesAllMeasurementsInterrupted) {
  install_lat_mock_clock(1000ULL);
  auto cfg = make_small_config(2, 2, 2, true);
  cfg.custom_cache_size_kb = 0;

  // 1. Interrupt at before_locality_round_hook(0, 1) after round 0 completes.
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = chase_chain_cpp;
    CpuLatencyResult result;
    std::atomic<bool> stop{false};
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return stop.load(); };
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 0 && r_idx == 1) {
        stop.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Interrupted);
    EXPECT_TRUE(result.interruption_requested);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.measured_measurements, 0u);
    EXPECT_EQ(result.counters.attempted_loops, 0u);
    EXPECT_EQ(result.locality_rounds.size(), 1u);
    ASSERT_EQ(result.loops.size(), 2u);
    EXPECT_TRUE(result.loops[0].realized_order.empty());
    EXPECT_TRUE(result.loops[1].realized_order.empty());
    ASSERT_EQ(result.measurements.size(), 2u);
    for (const auto& row : result.measurements) {
      EXPECT_EQ(row.status, CpuLatencyMeasurementStatus::Interrupted);
      EXPECT_FALSE(row.attempted);
    }
    release_cpu_latency_resources(res);
  }

  // 2. Mid-round interruption between locality_16k and locality_global in loop 0 round 0.
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyResult result;
    std::atomic<bool> armed{false};
    std::atomic<bool> stop{false};
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      if (armed.exchange(false)) {
        stop.store(true);
      }
      return chase_chain_cpp(ptr, steps);
    };

    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return stop.load(); };
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 0 && r_idx == 0) {
        armed.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Interrupted);
    EXPECT_TRUE(result.interruption_requested);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.measured_measurements, 0u);
    EXPECT_EQ(result.counters.attempted_loops, 0u);
    ASSERT_EQ(result.locality_rounds.size(), 1u);
    EXPECT_EQ(result.locality_rounds[0].locality_16k.status, "measured");
    EXPECT_EQ(result.locality_rounds[0].locality_global.status, "interrupted");
    EXPECT_FALSE(result.locality_rounds[0].locality_global.attempted);
    EXPECT_FALSE(
        result.locality_aggregate.locality_16k_latency_ns.has_value());
    EXPECT_FALSE(
        result.locality_aggregate.global_random_latency_ns.has_value());
    EXPECT_FALSE(
        result.locality_aggregate.locality_latency_delta_ns.has_value());
    EXPECT_TRUE(result.loops[0].realized_order.empty());
    for (const auto& row : result.measurements) {
      EXPECT_EQ(row.status, CpuLatencyMeasurementStatus::Interrupted);
      EXPECT_FALSE(row.attempted);
    }
    release_cpu_latency_resources(res);
  }
}

TEST_F(CpuLatencyExecutorRunnerTest,
       CompareLocalityFinalLoopInterruptionStopsBeforeMainMeasurements) {
  install_lat_mock_clock(1000ULL);
  auto cfg = make_small_config(2, 2, 2, true);
  cfg.custom_cache_size_kb = 0;

  // 1. Challenger stop_mid_locality: stop at before_locality_round_hook(1, 1).
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = chase_chain_cpp;
    CpuLatencyResult result;
    std::atomic<bool> stop{false};
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return stop.load(); };
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 1 && r_idx == 1) {
        stop.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Interrupted);
    EXPECT_TRUE(result.interruption_requested);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.planned_measurements, 2u);
    EXPECT_EQ(result.counters.measured_measurements, 1u);
    EXPECT_EQ(result.counters.attempted_loops, 1u);
    EXPECT_EQ(result.locality_rounds.size(), 4u);
    ASSERT_EQ(result.loops.size(), 2u);
    EXPECT_EQ(result.loops[0].realized_order.size(), 1u);
    EXPECT_TRUE(result.loops[1].realized_order.empty());
    ASSERT_EQ(result.measurements.size(), 2u);
    EXPECT_EQ(result.measurements[0].status,
              CpuLatencyMeasurementStatus::Measured);
    EXPECT_EQ(result.measurements[1].status,
              CpuLatencyMeasurementStatus::Interrupted);
    EXPECT_FALSE(result.measurements[1].attempted);
    release_cpu_latency_resources(res);
  }

  // 2. Mid-round interruption between locality_16k and locality_global in loop 1 round 1.
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyResult result;
    std::atomic<bool> armed{false};
    std::atomic<bool> stop{false};
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      if (armed.exchange(false)) {
        stop.store(true);
      }
      return chase_chain_cpp(ptr, steps);
    };

    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return stop.load(); };
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 1 && r_idx == 1) {
        armed.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Interrupted);
    EXPECT_TRUE(result.interruption_requested);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.measured_measurements, 1u);
    EXPECT_EQ(result.counters.attempted_loops, 1u);
    ASSERT_EQ(result.locality_rounds.size(), 5u);
    EXPECT_EQ(result.locality_rounds[4].locality_16k.status, "measured");
    EXPECT_EQ(result.locality_rounds[4].locality_global.status, "interrupted");
    EXPECT_FALSE(result.locality_rounds[4].locality_global.attempted);
    EXPECT_TRUE(result.loops[1].realized_order.empty());
    EXPECT_EQ(result.measurements[1].status,
              CpuLatencyMeasurementStatus::Interrupted);
    EXPECT_FALSE(result.measurements[1].attempted);
    release_cpu_latency_resources(res);
  }
}

TEST_F(CpuLatencyExecutorRunnerTest,
       CompareLocalityFinalLoopFailureLeavesFinalMeasurementFailed) {
  install_lat_mock_clock(1000ULL);
  auto cfg = make_small_config(2, 2, 2, true);
  cfg.custom_cache_size_kb = 0;

  // 1. Hamiltonian prevalidation failure triggered at before_locality_round_hook(1, 1).
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyResult result;
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = chase_chain_cpp;
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 1 && r_idx == 1) {
        ctrl.force_hamiltonian_fail = true;
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Failed);
    EXPECT_EQ(result.reason_code,
              CpuLatencyExecutorReason::CHAIN_HAMILTONIAN_FAILED);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.measured_measurements, 1u);
    ASSERT_EQ(result.locality_rounds.size(), 5u);
    EXPECT_EQ(result.locality_rounds[4].locality_16k.status, "failed");
    EXPECT_EQ(result.measurements[0].status,
              CpuLatencyMeasurementStatus::Measured);
    EXPECT_EQ(result.measurements[1].status,
              CpuLatencyMeasurementStatus::Failed);
    EXPECT_FALSE(result.measurements[1].attempted);
    release_cpu_latency_resources(res);
  }

  // 2. Pointer corruption triggered at before_locality_round_hook(1, 1).
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    install_lat_mock_clock(1000ULL);
    CpuLatencyResult result;
    std::atomic<bool> corrupt{false};
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      if (corrupt.load()) {
        return chain_node_to_pointer(ptr, plan.locality_16k_plan->stride_bytes,
                                     1);
      }
      return chase_chain_cpp(ptr, steps);
    };

    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 1 && r_idx == 1) {
        corrupt.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    reset_timer_system_calls_for_testing();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Failed);
    EXPECT_EQ(result.reason_code,
              CpuLatencyExecutorReason::MAIN_FINAL_POINTER_FAILED);
    EXPECT_FALSE(result.results_complete);
    EXPECT_FALSE(result.run_accepted);
    EXPECT_EQ(result.counters.measured_measurements, 1u);
    ASSERT_EQ(result.locality_rounds.size(), 5u);
    EXPECT_EQ(result.locality_rounds[4].locality_16k.status, "invalid");
    EXPECT_EQ(result.measurements[1].status,
              CpuLatencyMeasurementStatus::Failed);
    EXPECT_FALSE(result.measurements[1].attempted);
    release_cpu_latency_resources(res);
  }

  // 3. Pointer corruption on locality_global (second subrun of round 0 in loop 0).
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    install_lat_mock_clock(1000ULL);
    int round_chases = 0;
    std::atomic<bool> in_round0{false};
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      if (in_round0.load()) {
        ++round_chases;
        if (round_chases == 2) {
          return chain_node_to_pointer(ptr, plan.locality_global_plan->stride_bytes, 1);
        }
      }
      return chase_chain_cpp(ptr, steps);
    };
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.before_locality_round_hook = [&](size_t loop_idx, size_t r_idx) {
      if (loop_idx == 0 && r_idx == 0) {
        in_round0.store(true);
      }
    };
    CpuLatencyResult result;
    EXPECT_EQ(run_cpu_latency_suite(cfg, plan, res, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Failed);
    EXPECT_EQ(result.reason_code, CpuLatencyExecutorReason::MAIN_FINAL_POINTER_FAILED);
    ASSERT_EQ(result.locality_rounds.size(), 1u);
    EXPECT_EQ(result.locality_rounds[0].locality_16k.status, "measured");
    EXPECT_EQ(result.locality_rounds[0].locality_global.status, "invalid");
    release_cpu_latency_resources(res);
  }

  // 4. mprotect_override returning false during locality subrun triggers CHAIN_READONLY_FAILED.
  {
    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    install_lat_mock_clock(1000ULL);
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = chase_chain_cpp;
    ctrl.mprotect_override = [](void*, size_t, int) { return false; };
    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    CpuLatencyResult result;
    EXPECT_EQ(run_cpu_latency_suite(cfg, plan, res, result, hooks), EXIT_FAILURE);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Failed);
    EXPECT_EQ(result.reason_code, CpuLatencyExecutorReason::CHAIN_READONLY_FAILED);
    release_cpu_latency_resources(res);
  }
}

TEST_F(CpuLatencyExecutorRunnerTest,
       InterruptionDuringFinalMeasurementCompletesCleanly) {
  install_lat_mock_clock(1000ULL);
  for (const bool compare_locality : {false, true}) {
    auto cfg = make_small_config(2, 2, 2, compare_locality);
    cfg.custom_cache_size_kb = 0;

    const auto plan = build_cpu_latency_work_plan(cfg, make_sys_info());
    ASSERT_TRUE(plan.valid);
    CpuLatencyResourceSet res;
    ASSERT_TRUE(prepare_cpu_latency_resources(plan, false, res));

    CpuLatencyResult result;
    std::atomic<bool> in_final_measurement{false};
    std::atomic<bool> stop{false};
    CpuLatencyExecutorTestControl ctrl;
    ctrl.chase_override = [&](uintptr_t* ptr, size_t steps) -> uintptr_t* {
      if (in_final_measurement.load()) {
        stop.store(true);
      }
      return chase_chain_cpp(ptr, steps);
    };

    CpuLatencyRunnerHooks hooks;
    hooks.executor_test_control = &ctrl;
    hooks.stop_requested = [&]() { return stop.load(); };
    hooks.before_measurement_hook = [&](size_t loop_idx, size_t pos) {
      if (loop_idx + 1 == cfg.loop_count &&
          pos + 1 == plan.active_targets.size()) {
        in_final_measurement.store(true);
      }
    };

    const int rc = run_cpu_latency_suite(cfg, plan, res, result, hooks);
    EXPECT_EQ(rc, EXIT_SUCCESS);
    EXPECT_EQ(result.status, CpuLatencyRunStatus::Complete);
    EXPECT_EQ(result.reason_code, "complete");
    EXPECT_TRUE(result.results_complete);
    EXPECT_TRUE(result.run_accepted);
    EXPECT_FALSE(result.interruption_requested);
    EXPECT_EQ(result.counters.measured_measurements,
              result.counters.planned_measurements);
    if (compare_locality) {
      EXPECT_EQ(result.locality_rounds.size(), cfg.loop_count * 3);
    }
    release_cpu_latency_resources(res);
  }
}

}  // namespace
