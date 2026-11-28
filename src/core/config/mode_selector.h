// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

/**
 * @file mode_selector.h
 * @brief Side-effect-free primary benchmark mode pre-scan
 */

#ifndef MODE_SELECTOR_H
#define MODE_SELECTOR_H

#include <string>
#include <vector>

/** Primary command modes recognized before mode-specific parsing begins. */
enum class PrimaryBenchmarkMode {
  None = 0,
  CpuBandwidth,
  CpuLatency,
  Patterns,
  AnalyzeTlb,
  AnalyzeCoreToCore,
  GpuBandwidth,
  LlmMemory,
  Conflict,
};

/** Result of scanning argv for distinct primary mode selectors. */
struct PrimaryModeSelection {
  PrimaryBenchmarkMode mode = PrimaryBenchmarkMode::None;
  std::vector<std::string> selected_options;
};

/**
 * @brief Discover all distinct primary mode selectors in one argv scan.
 *
 * Repeated occurrences of one selector remain one selected mode so that the
 * owning parser can report its normal duplicate-option error. Two or more
 * distinct selectors produce `Conflict`, independent of argv order.
 */
PrimaryModeSelection select_primary_benchmark_mode(int argc, char* argv[]);

/**
 * @brief Handle CLI invocations that do not select a primary benchmark mode.
 *
 * Prints general usage help to stdout and returns `EXIT_SUCCESS` for bare
 * invocations (`argc <= 1`) and valid general options paired with `-h`/`--help`
 * (including `--output - --help` without creating or opening output files).
 * Rejects unknown or removed legacy flags, invalid modifier values (even when
 * paired with `--help`), and modifier-only invocations without `--help`,
 * writing centralized diagnostics to stderr and returning `EXIT_FAILURE`.
 */
int handle_no_primary_mode_invocation(int argc, char* argv[]);

#endif  // MODE_SELECTOR_H
