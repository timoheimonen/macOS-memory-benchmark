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
 * @file tlb_runtime_policy.cpp
 * @brief Deterministic workload, convergence, and memory policy for TLB analysis
 */

#include "tlb_analysis/tlb_runtime_policy.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "core/audit/deterministic_rng.h"
#include "core/config/constants.h"
#include "utils/numeric_utils.h"

namespace {

constexpr size_t kPilotAccessFloor = 4096;
constexpr size_t kPilotMinimumCycles = 2;
constexpr double kBootstrapConfidenceLevel = 0.95;
constexpr double kTlbMemoryBudgetFraction = 0.30;
constexpr size_t kTlbMemoryReserveMb = 1024;
constexpr size_t kFallbackMemoryBudgetMb = 384;
constexpr size_t kScratchFixedOverheadBytes = Constants::BYTES_PER_MB;
constexpr size_t kScratchBytesPerNode = 256;
constexpr double kDurationOverheadFactor = 1.25;

double median_in_place(std::vector<double>& values) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const size_t midpoint = values.size() / 2;
  if ((values.size() % 2) == 0) {
    return 0.5 * (values[midpoint - 1] + values[midpoint]);
  }
  return values[midpoint];
}

double percentile(const std::vector<double>& sorted_values,
                  double probability) {
  if (sorted_values.empty()) {
    return 0.0;
  }
  const double bounded_probability = std::clamp(probability, 0.0, 1.0);
  const size_t index = static_cast<size_t>(
      bounded_probability * static_cast<double>(sorted_values.size() - 1));
  return sorted_values[index];
}

double bootstrap_median_ci_width(const std::vector<double>& samples,
                                 size_t resamples,
                                 uint64_t seed,
                                 TlbConvergenceScratch& scratch) {
  if (samples.empty() || resamples == 0) {
    return std::numeric_limits<double>::infinity();
  }

  uint64_t rng_state = seed;
  const uint64_t sample_count = static_cast<uint64_t>(samples.size());
  scratch.resample.resize(samples.size());
  scratch.medians.clear();
  if (scratch.medians.capacity() < resamples) {
    scratch.medians.reserve(resamples);
  }
  for (size_t iteration = 0; iteration < resamples; ++iteration) {
    for (double& value : scratch.resample) {
      const size_t idx =
          static_cast<size_t>(splitmix64_bounded_draw(rng_state, sample_count));
      value = samples[idx];
    }
    scratch.medians.push_back(median_in_place(scratch.resample));
  }
  std::sort(scratch.medians.begin(), scratch.medians.end());
  const double tail = (1.0 - kBootstrapConfidenceLevel) / 2.0;
  return percentile(scratch.medians, 1.0 - tail) -
         percentile(scratch.medians, tail);
}

/** Estimate retained chain-builder and validator scratch storage. */
size_t estimate_tlb_scratch_bytes(size_t maximum_node_count) {
  const size_t variable_bytes = NumericUtils::saturating_multiply(
      maximum_node_count, kScratchBytesPerNode);
  if (variable_bytes > std::numeric_limits<size_t>::max() -
                           kScratchFixedOverheadBytes) {
    return std::numeric_limits<size_t>::max();
  }
  return variable_bytes + kScratchFixedOverheadBytes;
}

}  // namespace

TlbRuntimeProfile tlb_runtime_profile_for_density(TlbSweepDensity density) {
  switch (density) {
    case TlbSweepDensity::Low:
      return {"quick", 7, 12, 5 * 1000 * 1000ULL, 8, 1 * 1000 * 1000,
              0.50, 400};
    case TlbSweepDensity::Medium:
      return {"standard", 10, 20, 10 * 1000 * 1000ULL, 16,
              2 * 1000 * 1000, 0.30, 600};
    case TlbSweepDensity::High:
      return {"exhaustive", 15, 30, 20 * 1000 * 1000ULL, 32,
              5 * 1000 * 1000, 0.15, 1000};
  }
  return {"standard", 10, 20, 10 * 1000 * 1000ULL, 16,
          2 * 1000 * 1000, 0.30, 600};
}

size_t calculate_tlb_pilot_accesses(size_t node_count) {
  if (node_count == 0 ||
      node_count > std::numeric_limits<size_t>::max() /
                       kPilotMinimumCycles) {
    return 0;
  }
  const size_t minimum_cycle_accesses =
      NumericUtils::saturating_multiply(node_count, kPilotMinimumCycles);
  return NumericUtils::saturating_round_up(
      std::max(kPilotAccessFloor, minimum_cycle_accesses), node_count);
}

size_t calculate_tlb_calibrated_accesses(
    size_t node_count,
    size_t pilot_accesses,
    double pilot_duration_ns,
    const TlbRuntimeProfile& profile) {
  if (node_count == 0 || pilot_accesses == 0 ||
      !std::isfinite(pilot_duration_ns) || pilot_duration_ns <= 0.0 ||
      profile.target_measurement_ns == 0 ||
      profile.minimum_chain_cycles == 0) {
    return 0;
  }
  if (node_count > std::numeric_limits<size_t>::max() /
                       profile.minimum_chain_cycles) {
    return 0;
  }

  const size_t minimum_accesses = NumericUtils::saturating_multiply(
      node_count, profile.minimum_chain_cycles);
  const double ns_per_access =
      pilot_duration_ns / static_cast<double>(pilot_accesses);
  const double desired_double =
      static_cast<double>(profile.target_measurement_ns) / ns_per_access;
  size_t desired_accesses = desired_double >=
                                    static_cast<double>(
                                        std::numeric_limits<size_t>::max())
                                ? std::numeric_limits<size_t>::max()
                                : static_cast<size_t>(std::ceil(desired_double));
  const size_t effective_maximum =
      std::max(profile.maximum_accesses, minimum_accesses);
  desired_accesses =
      std::clamp(desired_accesses, minimum_accesses, effective_maximum);
  const size_t rounded =
      NumericUtils::saturating_round_up(desired_accesses, node_count);
  return std::min(rounded, effective_maximum - (effective_maximum % node_count));
}

TlbConvergenceSummary evaluate_tlb_convergence(
    const std::vector<std::vector<double>>& samples_by_point,
    const TlbRuntimeProfile& profile,
    uint64_t bootstrap_seed,
    TlbConvergenceScratch* scratch) {
  TlbConvergenceSummary summary;
  if (samples_by_point.empty() || profile.min_rounds == 0 ||
      profile.ci_width_target_ns <= 0.0 ||
      profile.convergence_bootstrap_resamples == 0) {
    return summary;
  }

  TlbConvergenceScratch local_scratch;
  TlbConvergenceScratch& reusable_scratch =
      scratch == nullptr ? local_scratch : *scratch;
  summary.converged = true;
  for (size_t point_index = 0; point_index < samples_by_point.size();
       ++point_index) {
    const std::vector<double>& samples = samples_by_point[point_index];
    if (samples.size() < profile.min_rounds) {
      summary.converged = false;
      continue;
    }
    const double width = bootstrap_median_ci_width(
        samples,
        profile.convergence_bootstrap_resamples,
        bootstrap_seed ^ static_cast<uint64_t>(point_index),
        reusable_scratch);
    summary.maximum_ci_width_ns =
        std::max(summary.maximum_ci_width_ns, width);
    ++summary.evaluated_points;
    if (!std::isfinite(width) || width > profile.ci_width_target_ns) {
      summary.converged = false;
    }
  }
  if (summary.evaluated_points != samples_by_point.size()) {
    summary.converged = false;
  }
  return summary;
}

size_t calculate_tlb_memory_budget_mb(size_t available_memory_mb) {
  if (available_memory_mb == 0) {
    return kFallbackMemoryBudgetMb;
  }
  const size_t fractional_budget = static_cast<size_t>(
      static_cast<double>(available_memory_mb) * kTlbMemoryBudgetFraction);
  const size_t reserve_budget = available_memory_mb > kTlbMemoryReserveMb
                                    ? available_memory_mb - kTlbMemoryReserveMb
                                    : available_memory_mb / 2;
  return std::min(fractional_budget, reserve_budget);
}

size_t estimate_tlb_peak_memory_bytes(size_t buffer_size_bytes,
                                      size_t maximum_node_count) {
  const size_t scratch_bytes = estimate_tlb_scratch_bytes(maximum_node_count);
  if (buffer_size_bytes >
      std::numeric_limits<size_t>::max() - scratch_bytes) {
    return std::numeric_limits<size_t>::max();
  }
  return buffer_size_bytes + scratch_bytes;
}

bool tlb_buffer_fits_memory_budget(size_t candidate_buffer_mb,
                                   size_t page_size_bytes,
                                   size_t memory_budget_mb,
                                   size_t& estimated_peak_memory_bytes) {
  estimated_peak_memory_bytes = 0;
  if (candidate_buffer_mb == 0 || page_size_bytes == 0 ||
      candidate_buffer_mb >
          std::numeric_limits<size_t>::max() / Constants::BYTES_PER_MB) {
    return false;
  }
  const size_t candidate_bytes =
      candidate_buffer_mb * Constants::BYTES_PER_MB;
  const size_t maximum_node_count = candidate_bytes / page_size_bytes;
  estimated_peak_memory_bytes =
      estimate_tlb_peak_memory_bytes(candidate_bytes, maximum_node_count);
  const size_t budget_bytes =
      memory_budget_mb >
              std::numeric_limits<size_t>::max() / Constants::BYTES_PER_MB
          ? std::numeric_limits<size_t>::max()
          : memory_budget_mb * Constants::BYTES_PER_MB;
  return estimated_peak_memory_bytes <= budget_bytes;
}

TlbMemoryBudget build_tlb_memory_budget(size_t available_memory_mb,
                                        size_t memory_budget_mb,
                                        size_t requested_data_bytes,
                                        size_t committed_data_bytes,
                                        size_t estimated_peak_memory_bytes) {
  TlbMemoryBudget budget;
  budget.used_fallback = (available_memory_mb == 0);
  budget.available_memory_bytes = NumericUtils::saturating_multiply(
      available_memory_mb, Constants::BYTES_PER_MB);
  budget.admitted_budget_bytes = NumericUtils::saturating_multiply(
      memory_budget_mb, Constants::BYTES_PER_MB);
  if (budget.used_fallback) {
    budget.allowed_memory_bytes = budget.admitted_budget_bytes;
  } else {
    const size_t eighty_pct_bytes = static_cast<size_t>(
        static_cast<double>(budget.available_memory_bytes) *
        Constants::MEMORY_LIMIT_FACTOR);
    budget.allowed_memory_bytes =
        std::max(budget.admitted_budget_bytes, eighty_pct_bytes);
  }
  budget.requested_data_bytes = requested_data_bytes;
  budget.committed_data_bytes = committed_data_bytes;
  budget.resource_rounding_bytes =
      committed_data_bytes > requested_data_bytes
          ? committed_data_bytes - requested_data_bytes
          : 0;
  const size_t effective_peak = std::max(
      estimated_peak_memory_bytes,
      committed_data_bytes);
  budget.known_owned_peak_bytes = effective_peak;
  budget.runtime_peak_bytes = effective_peak;
  budget.setup_peak_bytes = 0;
  budget.transient_peak_bytes =
      effective_peak > committed_data_bytes
          ? effective_peak - committed_data_bytes
          : 0;
  if (committed_data_bytes == 0 ||
      budget.known_owned_peak_bytes > budget.admitted_budget_bytes) {
    budget.valid = false;
    budget.reason_code = "memory-budget-exceeded";
  } else {
    budget.valid = true;
    budget.reason_code = "valid";
  }
  return budget;
}

TlbWorkEstimate estimate_tlb_work(size_t point_count,
                                  size_t estimated_peak_memory_bytes,
                                  size_t maximum_node_count,
                                  const TlbRuntimeProfile& profile) {
  TlbWorkEstimate estimate;
  estimate.point_count = point_count;
  estimate.min_rounds = profile.min_rounds;
  estimate.max_rounds = profile.max_rounds;
  estimate.estimated_peak_memory_bytes = estimated_peak_memory_bytes;
  estimate.maximum_pilot_accesses_per_measurement =
      calculate_tlb_pilot_accesses(maximum_node_count);
  estimate.maximum_accesses_per_measurement =
      std::max(profile.maximum_accesses,
               NumericUtils::saturating_multiply(
                   maximum_node_count, profile.minimum_chain_cycles));
  const size_t maximum_combined_accesses = NumericUtils::saturating_add(
      estimate.maximum_pilot_accesses_per_measurement,
      estimate.maximum_accesses_per_measurement);
  estimate.maximum_pointer_accesses = NumericUtils::saturating_multiply(
      NumericUtils::saturating_multiply(
          NumericUtils::saturating_multiply(point_count, profile.max_rounds),
          2),
      maximum_combined_accesses);
  const double measurement_sec =
      static_cast<double>(profile.target_measurement_ns) / 1.0e9;
  estimate.estimated_min_duration_sec =
      static_cast<double>(point_count) *
      static_cast<double>(profile.min_rounds) * 2.0 *
      measurement_sec * kDurationOverheadFactor;
  estimate.estimated_max_duration_sec =
      static_cast<double>(point_count) *
      static_cast<double>(profile.max_rounds) * 2.0 *
      measurement_sec * kDurationOverheadFactor;
  return estimate;
}
