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
 * @file memory_utils.cpp
 * @brief LatencyChainMode conversion, parsing, and resolution helpers
 */

#include "core/memory/memory_utils.h"

#include <cctype>
#include <string>

namespace {

std::string normalize_mode_token(const std::string& value) {
  std::string normalized;
  normalized.reserve(value.size());
  for (char c : value) {
    if (c == '-' || c == ' ') {
      normalized.push_back('_');
      continue;
    }
    normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return normalized;
}

}  // namespace

const char* latency_chain_mode_to_string(LatencyChainMode mode) {
  switch (mode) {
    case LatencyChainMode::Auto:
      return "auto";
    case LatencyChainMode::GlobalRandom:
      return "global-random";
    case LatencyChainMode::RandomInBoxRandomBox:
      return "random-box";
    case LatencyChainMode::SameRandomInBoxIncreasingBox:
      return "same-random-in-box";
    case LatencyChainMode::DiffRandomInBoxIncreasingBox:
      return "diff-random-in-box";
  }

  return "auto";
}

bool latency_chain_mode_from_string(const std::string& mode_value, LatencyChainMode& out_mode) {
  const std::string normalized = normalize_mode_token(mode_value);

  if (normalized == "auto") {
    out_mode = LatencyChainMode::Auto;
    return true;
  }
  if (normalized == "global" || normalized == "global_random") {
    out_mode = LatencyChainMode::GlobalRandom;
    return true;
  }
  if (normalized == "random_box" || normalized == "random_in_box_random_box") {
    out_mode = LatencyChainMode::RandomInBoxRandomBox;
    return true;
  }
  if (normalized == "same_random_in_box" ||
      normalized == "same_random_in_box_increasing_box") {
    out_mode = LatencyChainMode::SameRandomInBoxIncreasingBox;
    return true;
  }
  if (normalized == "diff_random_in_box" ||
      normalized == "diff_random_in_box_increasing_box") {
    out_mode = LatencyChainMode::DiffRandomInBoxIncreasingBox;
    return true;
  }

  return false;
}

LatencyChainMode resolve_latency_chain_mode(LatencyChainMode mode, size_t tlb_locality_bytes) {
  if (mode != LatencyChainMode::Auto) {
    return mode;
  }

  return (tlb_locality_bytes == 0) ? LatencyChainMode::GlobalRandom
                                   : LatencyChainMode::RandomInBoxRandomBox;
}

bool latency_chain_mode_uses_locality(LatencyChainMode mode) {
  switch (mode) {
    case LatencyChainMode::GlobalRandom:
      return false;
    case LatencyChainMode::Auto:
    case LatencyChainMode::RandomInBoxRandomBox:
    case LatencyChainMode::SameRandomInBoxIncreasingBox:
    case LatencyChainMode::DiffRandomInBoxIncreasingBox:
      return true;
  }

  return true;
}
