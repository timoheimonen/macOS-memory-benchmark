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
 * @file progress_messages.cpp
 * @brief Centralized terminal progress indicator labels and phase strings
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#include "output/console/messages/messages_api.h"

#include <sstream>
#include <string>

namespace Messages {

const std::string& progress_phase_preparing() {
  static const std::string msg = "Preparing";
  return msg;
}

const std::string& progress_phase_calibrating() {
  static const std::string msg = "Calibrating";
  return msg;
}

const std::string& progress_phase_warming_up() {
  static const std::string msg = "Warming up";
  return msg;
}

const std::string& progress_phase_measuring() {
  static const std::string msg = "Measuring";
  return msg;
}

std::string progress_eta_suffix(const std::string& formatted_remaining) {
  return "ETA ~" + formatted_remaining;
}

std::string progress_sweep_prefix(size_t current_run, size_t total_runs) {
  std::ostringstream oss;
  oss << "Sweep " << current_run << "/" << total_runs;
  return oss.str();
}

std::string progress_loop_detail(size_t current_loop,
                                 size_t total_loops,
                                 const std::string& item_label) {
  std::ostringstream oss;
  oss << "Loop " << current_loop << "/" << total_loops << " | " << item_label;
  return oss.str();
}

std::string progress_target_name(const std::string& target_token) {
  if (target_token == "main_memory") {
    return "Main Memory";
  }
  if (target_token == "l1") {
    return "L1 Cache";
  }
  if (target_token == "l2") {
    return "L2 Cache";
  }
  if (target_token == "custom") {
    return "Custom Cache";
  }
  return "Unknown";
}

std::string progress_operation_name(const std::string& operation_token) {
  if (operation_token == "read") {
    return "Read";
  }
  if (operation_token == "write") {
    return "Write";
  }
  if (operation_token == "copy") {
    return "Copy";
  }
  return "Unknown";
}

std::string progress_target_operation_label(
    const std::string& target_token,
    const std::string& operation_token) {
  return progress_target_name(target_token) + " " +
         progress_operation_name(operation_token);
}

std::string progress_pattern_name(const std::string& pattern_token) {
  if (pattern_token == "sequential_forward") {
    return "Sequential Forward";
  }
  if (pattern_token == "sequential_reverse") {
    return "Sequential Reverse";
  }
  if (pattern_token == "strided_64") {
    return "Strided 64B";
  }
  if (pattern_token == "strided_4096") {
    return "Strided 4096B";
  }
  if (pattern_token == "strided_16384") {
    return "Strided 16384B";
  }
  if (pattern_token == "strided_2mb") {
    return "Strided 2MiB";
  }
  if (pattern_token == "random") {
    return "Random";
  }
  return "Unknown";
}

std::string progress_pattern_operation_label(
    const std::string& pattern_token,
    const std::string& operation_token) {
  return progress_pattern_name(pattern_token) + " " +
         progress_operation_name(operation_token);
}

std::string progress_gpu_operation_label(const std::string& operation_token) {
  return "GPU " + progress_operation_name(operation_token);
}

const std::string& progress_cpu_latency_preparing_locality() {
  static const std::string msg = "Locality comparison";
  return msg;
}

std::string progress_cpu_latency_locality_round(size_t current_round,
                                                size_t total_rounds) {
  std::ostringstream oss;
  oss << "Locality " << current_round << "/" << total_rounds;
  return oss.str();
}

const std::string& progress_patterns_allocating_buffers() {
  static const std::string msg = "Allocating buffers";
  return msg;
}

const std::string& progress_patterns_initializing_source() {
  static const std::string msg = "Initializing source buffer";
  return msg;
}

const std::string& progress_patterns_generating_random_indices() {
  static const std::string msg = "Generating random indices";
  return msg;
}

const std::string& progress_gpu_initializing_metal() {
  static const std::string msg = "Initializing Metal GPU";
  return msg;
}

const std::string& progress_gpu_allocating_buffers() {
  static const std::string msg = "Allocating GPU buffers";
  return msg;
}

const std::string& progress_llm_planning_layout() {
  static const std::string msg = "Planning LLM memory layout";
  return msg;
}

const std::string& progress_llm_initializing_backend() {
  static const std::string msg = "Initializing LLM backend";
  return msg;
}

const std::string& progress_llm_preparing_buffers() {
  static const std::string msg = "Preparing LLM buffers";
  return msg;
}

const std::string& progress_tlb_allocating_buffer() {
  static const std::string msg = "Allocating TLB buffer";
  return msg;
}

const std::string& progress_tlb_locking_buffer() {
  static const std::string msg = "Locking TLB buffer";
  return msg;
}

std::string progress_tlb_task_detail(const std::string& pass_name,
                                     size_t current_round,
                                     size_t max_rounds,
                                     size_t locality_kb) {
  std::ostringstream oss;
  oss << pass_name << " | round " << current_round << "/" << max_rounds << " | "
      << locality_kb << " KB";
  return oss.str();
}

}  // namespace Messages
