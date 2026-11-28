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
 * @file tlb_executor.cpp
 * @brief Audited buffer allocation, page prefaulting, mprotect, and ASM chase execution for TLB analysis
 */

#include "tlb_analysis/tlb_executor.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sys/mman.h>

#include "asm/asm_functions.h"
#include "core/config/constants.h"
#include "output/console/messages/messages_api.h"

namespace {

const std::array<size_t, 3> kBufferCandidateMb = {1024, 512, 256};

void emit_invalid_measurement_error(const TlbMeasurementTask& task) {
  std::cerr << Messages::error_prefix()
            << Messages::error_tlb_analysis_invalid_measurement(
                   task.locality_bytes / Constants::BYTES_PER_KB,
                   static_cast<int>(task.round_index + 1))
            << std::endl;
}

}  // namespace

bool allocate_tlb_buffer_context(size_t page_size_bytes,
                                 size_t memory_budget_mb,
                                 TlbBufferContext& context) {
  release_tlb_buffer_context(context);
  context = TlbBufferContext{};
  if (page_size_bytes == 0) {
    return false;
  }

  for (size_t candidate_mb : kBufferCandidateMb) {
    size_t candidate_peak_memory_bytes = 0;
    if (!tlb_buffer_fits_memory_budget(candidate_mb, page_size_bytes,
                                       memory_budget_mb,
                                       candidate_peak_memory_bytes)) {
      continue;
    }
    const size_t candidate_bytes = candidate_mb * Constants::BYTES_PER_MB;
    AllocatedBufferEvidence ev = allocate_buffer_with_evidence(
        candidate_bytes, /*non_cacheable=*/false, "tlb_analysis");
    if (ev.ptr != nullptr) {
      context.buffer = std::move(ev);
      context.selected_buffer_mb = candidate_mb;
      context.selected_buffer_bytes = candidate_bytes;
      context.estimated_peak_memory_bytes = candidate_peak_memory_bytes;
      return true;
    }
  }
  return false;
}

void lock_tlb_buffer(TlbBufferContext& context,
                     const TlbExecutorTestControl* test_control) {
  context.buffer_locked = false;
  context.buffer_currently_locked = false;
  context.buffer_lock_errno = 0;
  context.buffer_lock_error.clear();
  if (context.buffer.ptr == nullptr || context.selected_buffer_bytes == 0) {
    return;
  }

  bool ok = false;
  if (test_control != nullptr && test_control->force_mlock_fail) {
    errno = ENOMEM;
    ok = false;
  } else if (test_control != nullptr && test_control->mlock_override) {
    ok = test_control->mlock_override(context.buffer.ptr.get(),
                                      context.selected_buffer_bytes);
    if (!ok && errno == 0) {
      errno = ENOMEM;
    }
  } else {
    ok = (::mlock(context.buffer.ptr.get(), context.selected_buffer_bytes) == 0);
  }

  if (ok) {
    context.buffer_locked = true;
    context.buffer_currently_locked = true;
  } else {
    context.buffer_lock_errno = errno != 0 ? errno : ENOMEM;
    context.buffer_lock_error = std::strerror(context.buffer_lock_errno);
  }
}

void release_tlb_buffer_context(
    TlbBufferContext& context,
    const TlbExecutorTestControl* test_control) noexcept {
  if (context.buffer.ptr != nullptr) {
    const size_t protect_size = context.buffer.mapped_bytes > 0
                                    ? context.buffer.mapped_bytes
                                    : context.selected_buffer_bytes;
    if (context.buffer.read_only_protected && protect_size > 0) {
      (void)restore_tlb_buffer_rw(context.buffer, protect_size, test_control);
    }
    if (context.buffer_currently_locked && context.selected_buffer_bytes > 0) {
      (void)::munlock(context.buffer.ptr.get(), context.selected_buffer_bytes);
    }
  }
  context.buffer.ptr.reset();
  context.buffer_currently_locked = false;
}

bool restore_tlb_buffer_rw(AllocatedBufferEvidence& buffer,
                           size_t size_bytes,
                           const TlbExecutorTestControl* test_control) {
  if (!buffer.read_only_protected) {
    return true;
  }
  if (buffer.ptr == nullptr || size_bytes == 0) {
    return false;
  }
  bool ok = false;
  if (test_control != nullptr && test_control->mprotect_override) {
    ok = test_control->mprotect_override(buffer.ptr.get(), size_bytes,
                                         PROT_READ | PROT_WRITE);
    if (!ok) {
      buffer.mprotect_errno = EACCES;
    }
  } else {
    if (::mprotect(buffer.ptr.get(), size_bytes, PROT_READ | PROT_WRITE) == 0) {
      ok = true;
    } else {
      buffer.mprotect_errno = errno != 0 ? errno : EACCES;
    }
  }
  if (ok) {
    buffer.read_only_protected = false;
    buffer.mprotect_errno = 0;
  }
  return ok;
}

bool protect_tlb_buffer_read_only(
    AllocatedBufferEvidence& buffer,
    size_t size_bytes,
    const TlbExecutorTestControl* test_control) {
  if (buffer.ptr == nullptr || size_bytes == 0) {
    buffer.read_only_protected = false;
    buffer.mprotect_errno = EINVAL;
    return false;
  }
  if (test_control != nullptr && test_control->mprotect_override) {
    const bool ok =
        test_control->mprotect_override(buffer.ptr.get(), size_bytes, PROT_READ);
    buffer.read_only_protected = ok;
    buffer.mprotect_errno = ok ? 0 : EACCES;
    return ok;
  }
  return protect_buffer_read_only_with_evidence(buffer, size_bytes);
}

void prefault_tlb_pages(void* buffer,
                        size_t prefault_bytes,
                        size_t page_size_bytes) {
  if (buffer == nullptr || prefault_bytes == 0 || page_size_bytes == 0) {
    return;
  }
  volatile char* bytes = static_cast<volatile char*>(buffer);
  for (size_t offset = 0; offset < prefault_bytes; offset += page_size_bytes) {
    bytes[offset] = bytes[offset];
  }
}

TlbTaskMeasureStatus execute_tlb_chain_measurement(
    TlbBufferContext& buffer_context,
    size_t stride_bytes,
    size_t page_size_bytes,
    const TlbMeasurementTask& task,
    TlbChainLayout layout,
    TlbChainTraversalPolicy traversal_policy,
    HighResTimer& timer,
    const TlbRuntimeProfile& runtime_profile,
    TlbChainScratch& scratch,
    TlbChainMeasurement& measurement,
    const TlbExecutorTestControl* test_control) {
  measurement = TlbChainMeasurement{};
  measurement.seed = derive_tlb_chain_layout_seed(task.seed, layout);

  void* const latency_buffer = buffer_context.buffer.ptr.get();
  const size_t buffer_size_bytes = buffer_context.selected_buffer_bytes;
  const size_t protect_size = buffer_context.buffer.mapped_bytes > 0
                                  ? buffer_context.buffer.mapped_bytes
                                  : buffer_size_bytes;

  if (latency_buffer == nullptr || buffer_size_bytes == 0 ||
      page_size_bytes == 0 || task.locality_bytes == 0 ||
      (task.locality_bytes % page_size_bytes) != 0) {
    measurement.status = "invalid";
    measurement.reason_code = "invalid-measurement-arguments";
    return TlbTaskMeasureStatus::Error;
  }

  if (!restore_tlb_buffer_rw(buffer_context.buffer, protect_size,
                             test_control)) {
    measurement.status = "invalid";
    measurement.reason_code = "chain-rw-restore-failed";
    return TlbTaskMeasureStatus::Error;
  }

  const size_t requested_pages = task.locality_bytes / page_size_bytes;
  const TlbChainBuildResult chain = build_tlb_chain(
      latency_buffer, buffer_size_bytes, requested_pages, page_size_bytes,
      stride_bytes, layout, traversal_policy, measurement.seed, scratch);
  if (chain.status != TlbChainBuildStatus::Success) {
    measurement.status = "invalid";
    measurement.reason_code = "chain-setup-failed";
    std::cerr << Messages::error_prefix()
              << Messages::error_tlb_chain_setup_failed(
                     task.locality_bytes / Constants::BYTES_PER_KB,
                     tlb_chain_layout_to_string(layout),
                     tlb_chain_build_status_to_string(chain.status),
                     tlb_chain_validation_status_to_string(
                         chain.validation_status))
              << std::endl;
    return TlbTaskMeasureStatus::Error;
  }

  measurement.diagnostics = chain.diagnostics;
  const size_t warmup_bytes =
      layout == TlbChainLayout::Spread
          ? task.locality_bytes
          : chain.diagnostics.actual_pages * page_size_bytes;
  prefault_tlb_pages(latency_buffer, std::min(warmup_bytes, buffer_size_bytes),
                     page_size_bytes);

  const bool ro_ok = protect_tlb_buffer_read_only(
      buffer_context.buffer, protect_size, test_control);
  measurement.chain_protected_read_only =
      ro_ok && buffer_context.buffer.read_only_protected &&
      buffer_context.buffer.mprotect_errno == 0;
  if (!measurement.chain_protected_read_only) {
    measurement.status = "invalid";
    measurement.reason_code = "chain-readonly-protection-failed";
    return TlbTaskMeasureStatus::Error;
  }

  uintptr_t* const chain_head_ptr = static_cast<uintptr_t*>(chain.chain_head);

  measurement.pilot_access_count =
      calculate_tlb_pilot_accesses(chain.diagnostics.node_count);
  if (measurement.pilot_access_count == 0) {
    measurement.status = "invalid";
    measurement.reason_code = "invalid-pilot-access-count";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }

  uintptr_t* pilot_end = nullptr;
  bool pilot_kernel_ok = true;
  timer.start();
  if (test_control != nullptr && test_control->force_kernel_fail) {
    pilot_kernel_ok = false;
  } else if (test_control != nullptr && test_control->chase_override) {
    pilot_end = test_control->chase_override(chain_head_ptr,
                                             measurement.pilot_access_count);
  } else {
    pilot_end = memory_latency_chase_asm(chain_head_ptr,
                                         measurement.pilot_access_count);
  }
  double pilot_duration_ns = timer.stop_ns();
  if (test_control != nullptr && test_control->force_zero_elapsed) {
    pilot_duration_ns = 0.0;
    measurement.pilot_cpu_raw = std::nullopt;
  } else {
    measurement.pilot_cpu_raw = timer.last_snapshot;
  }
  measurement.pilot_duration_ns = pilot_duration_ns;
  measurement.pilot_end_pointer_verified = (pilot_end == chain_head_ptr);

  const bool pilot_timing_valid =
      pilot_kernel_ok && std::isfinite(pilot_duration_ns) &&
      pilot_duration_ns > 0.0 && measurement.pilot_cpu_raw.has_value() &&
      measurement.pilot_cpu_raw->numer > 0 &&
      measurement.pilot_cpu_raw->denom > 0;
  if (!pilot_kernel_ok) {
    measurement.status = "invalid";
    measurement.reason_code = "pilot-kernel-failed";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }
  if (!pilot_timing_valid) {
    measurement.status = "invalid";
    measurement.reason_code = "pilot-invalid-elapsed-time";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }
  if (!measurement.pilot_end_pointer_verified) {
    measurement.status = "invalid";
    measurement.reason_code = "pilot-end-pointer-mismatch";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }

  measurement.access_count = calculate_tlb_calibrated_accesses(
      chain.diagnostics.node_count, measurement.pilot_access_count,
      measurement.pilot_duration_ns, runtime_profile);
  if (measurement.access_count == 0) {
    measurement.status = "invalid";
    measurement.reason_code = "invalid-calibrated-access-count";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }

  uintptr_t* main_end = nullptr;
  bool main_kernel_ok = true;
  timer.start();
  if (test_control != nullptr && test_control->force_kernel_fail) {
    main_kernel_ok = false;
  } else if (test_control != nullptr && test_control->chase_override) {
    main_end =
        test_control->chase_override(chain_head_ptr, measurement.access_count);
  } else {
    main_end =
        memory_latency_chase_asm(chain_head_ptr, measurement.access_count);
  }
  double total_latency_ns = timer.stop_ns();
  if (test_control != nullptr && test_control->force_zero_elapsed) {
    total_latency_ns = 0.0;
    measurement.main_cpu_raw = std::nullopt;
  } else {
    measurement.main_cpu_raw = timer.last_snapshot;
  }
  measurement.duration_ns = total_latency_ns;
  measurement.main_end_pointer_verified = (main_end == chain_head_ptr);

  const bool main_timing_valid =
      main_kernel_ok && std::isfinite(total_latency_ns) &&
      total_latency_ns > 0.0 && measurement.main_cpu_raw.has_value() &&
      measurement.main_cpu_raw->numer > 0 &&
      measurement.main_cpu_raw->denom > 0;
  if (!main_kernel_ok) {
    measurement.status = "invalid";
    measurement.reason_code = "main-kernel-failed";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }
  if (!main_timing_valid) {
    measurement.status = "invalid";
    measurement.reason_code = "main-invalid-elapsed-time";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }
  if (!measurement.main_end_pointer_verified) {
    measurement.status = "invalid";
    measurement.reason_code = "main-end-pointer-mismatch";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }

  measurement.latency_ns =
      total_latency_ns / static_cast<double>(measurement.access_count);
  if (!std::isfinite(measurement.latency_ns) || measurement.latency_ns <= 0.0) {
    measurement.status = "invalid";
    measurement.reason_code = "invalid-derived-latency";
    emit_invalid_measurement_error(task);
    return TlbTaskMeasureStatus::Error;
  }

  measurement.status = "measured";
  measurement.reason_code = "measured";
  return TlbTaskMeasureStatus::Success;
}
