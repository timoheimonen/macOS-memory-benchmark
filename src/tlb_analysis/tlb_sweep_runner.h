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
 * @file tlb_sweep_runner.h
 * @brief Cartesian sweep planner, preflight, and schema-1 envelope runner for `-T`
 */

#ifndef TLB_SWEEP_RUNNER_H
#define TLB_SWEEP_RUNNER_H

#include <cstddef>
#include <vector>

#include "core/sweep/sweep_runner.h"
#include "output/json/json_output/json_output_session.h"
#include "tlb_analysis/tlb_analysis.h"

/** Compute total Cartesian run count for `-T` `--sweep` specs. */
size_t calculate_tlb_sweep_run_count(
    const TlbAnalysisConfig& config) noexcept;

/** Build isolated per-run `TlbAnalysisConfig` objects in Cartesian order. */
std::vector<TlbAnalysisConfig> build_tlb_sweep_run_configs(
    const TlbAnalysisConfig& base_config);

/**
 * Preflight ALL Cartesian sweep combinations before run 0 starts.
 *
 * Rejects invalid/unaligned/exceeds-page strides and `global-random`.
 */
bool preflight_tlb_sweep(const TlbAnalysisConfig& base_config,
                         size_t page_size_bytes);

/** Execute a validated `-T` `--sweep` through the command's JSON session. */
SweepExecutionResult run_tlb_sweep(const TlbAnalysisConfig& base_config,
                                   JsonOutputSession& output_session);

#endif  // TLB_SWEEP_RUNNER_H
