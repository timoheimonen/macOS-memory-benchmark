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
 * @file main.cpp
 * @brief Main entry point for the memory benchmark application
 *
 * This file contains the main program logic that selects and dispatches memory
 * benchmark modes. Each of the seven primary modes owns its standalone CLI
 * parsing, buffer/resource preparation, benchmark execution, sweep handling,
 * and console/JSON output behind its command boundary, while bare or
 * primary-mode-less invocations are handled by the mode selector fallback.
 *
 * The program supports seven primary benchmark modes:
 * - CPU bandwidth: Standalone audited CPU read/write/copy measurements (-B/--cpu-bandwidth)
 * - CPU latency: Standalone audited CPU pointer-chasing latency measurements (-L/--cpu-latency)
 * - Pattern benchmarks: Access pattern-specific tests (forward, reverse, strided, random)
 * - TLB analysis: Page-native paired locality measurements and boundary analysis
 * - Core-to-core analysis: Best-effort inter-core round-trip latency measurements
 * - GPU bandwidth: Standalone Metal GPU memory read/write/copy measurements
 * - LLM memory profile: Standalone CPU/Metal synthetic decode/prefill memory workloads with contiguous or paged KV
 *
 * CPU bandwidth, CPU latency, pattern, TLB, core-to-core, and LLM-memory modes also support validated parameter sweeps.
 * GPU bandwidth is intentionally standalone and does not participate in sweeps.
 *
 * @author Timo Heimonen
 */

#include <cstdlib>  // Exit codes
#include <exception>
#include <iostream>

#include "core/config/mode_selector.h"
#include "core/signal/signal_handler.h"
#include "core_to_core/core_to_core_latency.h"
#include "cpu_bandwidth/cpu_bandwidth.h"
#include "cpu_latency/cpu_latency.h"
#include "gpu_bandwidth/gpu_bandwidth.h"
#include "llm_memory/llm_memory.h"
#include "output/console/messages/messages_api.h"
#include "pattern_benchmark/patterns.h"
#include "tlb_analysis/tlb_analysis.h"

/**
 * @brief Main entry point for the memory benchmark application
 *
 * This function selects one of the seven mutually exclusive primary modes and
 * dispatches directly to its standalone command runner, or delegates bare,
 * help-only, and modifier-only invocations to `handle_no_primary_mode_invocation()`.
 *
 * The program supports seven mutually exclusive primary modes:
 * - CPU bandwidth measurements (-B / --cpu-bandwidth)
 * - CPU latency measurements (-L / --cpu-latency)
 * - Pattern-specific benchmarks (-P / --patterns)
 * - Standalone TLB analysis (-T / --analyze-tlb)
 * - Standalone core-to-core analysis (-C / --analyze-core2core)
 * - Standalone GPU memory bandwidth (-G / --gpu-bandwidth)
 * - Standalone LLM decode/prefill memory profile (-M / --llm-memory)
 *
 * @param argc Number of command-line arguments
 * @param argv Array of command-line argument strings
 *
 * @return `EXIT_SUCCESS` for help, complete execution, and the established
 *         graceful-interruption paths. Success alone does not prove that a
 *         JSON result is complete; callers must apply the mode-specific
 *         predicate documented in `documents/API.md`.
 * @return `EXIT_FAILURE` on configuration, allocation, benchmark, or output
 *         failure. An initialized mode may still emit inspectable terminal
 *         evidence before returning failure.
 *
 * @note CPU bandwidth, CPU latency, pattern, TLB, sweep, GPU, and LLM-memory
 *       entry paths make a best-effort QOS_CLASS_USER_INTERACTIVE request for
 *       the command thread. Core-to-core mode instead requests QoS independently
 *       for its workers.
 * @note All allocated buffers are automatically freed when going out of scope
 * @note Standalone modes manage their own configuration, buffers, and JSON output.
 *
 * @see select_primary_benchmark_mode() and handle_no_primary_mode_invocation()
 * @see run_tlb_analysis_mode() for standalone TLB analysis execution
 * @see run_patterns_mode() for standalone pattern benchmark execution
 */
int main(int argc, char *argv[]) {
  // Install signal handlers early (before any benchmark logic)
  install_signal_handlers();

  // Bare invocation with no arguments prints help without starting timers or mode scanners.
  if (argc <= 1) {
    return handle_no_primary_mode_invocation(argc, argv);
  }

  PrimaryModeSelection mode_selection;
  try {
    mode_selection = select_primary_benchmark_mode(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception("Argument parsing", error.what())
              << std::endl;
    return EXIT_FAILURE;
  } catch (...) {
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception("Argument parsing", "")
              << std::endl;
    return EXIT_FAILURE;
  }

  if (mode_selection.mode == PrimaryBenchmarkMode::Conflict) {
    std::cerr << Messages::error_prefix()
              << Messages::error_mutually_exclusive_modes(
                     mode_selection.selected_options[0],
                     mode_selection.selected_options[1])
              << std::endl;
    return EXIT_FAILURE;
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::CpuBandwidth) {
    return run_cpu_bandwidth_mode(argc, argv);
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::CpuLatency) {
    return run_cpu_latency_mode(argc, argv);
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::Patterns) {
    return run_patterns_mode(argc, argv);
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::LlmMemory) {
    return run_llm_memory_mode(argc, argv);
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::GpuBandwidth) {
    return run_gpu_bandwidth_mode(argc, argv);
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::AnalyzeTlb) {
    return run_tlb_analysis_mode(argc, argv);
  }
  if (mode_selection.mode == PrimaryBenchmarkMode::AnalyzeCoreToCore) {
    return run_core_to_core_latency_mode(argc, argv);
  }
  return handle_no_primary_mode_invocation(argc, argv);
}
