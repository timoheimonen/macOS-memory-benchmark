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
 * @file tlb_executor.h
 * @brief Audited buffer allocation, page prefaulting, mprotect, and ASM chase execution for TLB analysis
 */

#ifndef TLB_EXECUTOR_H
#define TLB_EXECUTOR_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "core/memory/memory_manager.h"
#include "core/timing/timer.h"
#include "tlb_analysis/tlb_chain.h"
#include "tlb_analysis/tlb_measurement_scheduler.h"
#include "tlb_analysis/tlb_runtime_policy.h"

/** Deterministic test seams for TLB executor fault/corruption injection. */
struct TlbExecutorTestControl {
  bool force_kernel_fail = false;
  bool force_zero_elapsed = false;
  bool force_mlock_fail = false;
  std::function<uintptr_t*(uintptr_t*, size_t)> chase_override;
  std::function<bool(void*, size_t, int)> mprotect_override;
  std::function<bool(void*, size_t)> mlock_override;
};

/** Persistent analysis buffer, mmap evidence, and best-effort mlock state. */
struct TlbBufferContext {
  AllocatedBufferEvidence buffer;
  // Runtime acquisition outcome preserved across teardown for audit JSON serialization.
  bool buffer_locked = false;
  // Active OS mlock state cleared when release_tlb_buffer_context() calls munlock().
  bool buffer_currently_locked = false;
  int buffer_lock_errno = 0;
  std::string buffer_lock_error;
  size_t selected_buffer_mb = 0;
  size_t selected_buffer_bytes = 0;
  size_t estimated_peak_memory_bytes = 0;
};

/** Select and allocate the largest 1024/512/256 MiB buffer fitting the memory budget. */
bool allocate_tlb_buffer_context(size_t page_size_bytes,
                                 size_t memory_budget_mb,
                                 TlbBufferContext& context);

/** Best-effort mlock() for the allocated buffer, recording status/errno/error. */
void lock_tlb_buffer(TlbBufferContext& context,
                     const TlbExecutorTestControl* test_control = nullptr);

/** Restore RW protection if needed, munlock if locked, and release buffer cleanly. */
void release_tlb_buffer_context(
    TlbBufferContext& context,
    const TlbExecutorTestControl* test_control = nullptr) noexcept;

/** Restore PROT_READ | PROT_WRITE on the buffer before writing a new chain. */
bool restore_tlb_buffer_rw(AllocatedBufferEvidence& buffer,
                           size_t size_bytes,
                           const TlbExecutorTestControl* test_control = nullptr);

/** Protect the buffer PROT_READ before pointer-chasing measurements. */
bool protect_tlb_buffer_read_only(
    AllocatedBufferEvidence& buffer,
    size_t size_bytes,
    const TlbExecutorTestControl* test_control = nullptr);

/** Single-thread page prefaulting while the buffer is PROT_READ | PROT_WRITE. */
void prefault_tlb_pages(void* buffer,
                        size_t prefault_bytes,
                        size_t page_size_bytes);

/**
 * Build, prefault, mprotect(PROT_READ), and execute pilot + calibrated main
 * ARM64 pointer-chasing passes with raw Mach timing and end-pointer verification.
 */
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
    const TlbExecutorTestControl* test_control = nullptr);

#endif  // TLB_EXECUTOR_H
