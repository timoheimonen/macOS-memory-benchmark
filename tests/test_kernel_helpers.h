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
 * @file test_kernel_helpers.h
 * @brief Shared guard-page mapping helper and AAPCS64 probe declaration for ASM kernel tests
 * @date 2026
 */

#ifndef TEST_KERNEL_HELPERS_H
#define TEST_KERNEL_HELPERS_H

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Implemented once in tests/test_pattern_write_kernels.cpp.
extern "C" uint64_t verify_pattern_callee_saved_registers_asm(
    uintptr_t function_address, uintptr_t arg0, uintptr_t arg1, uintptr_t arg2,
    uintptr_t arg3, uintptr_t arg4, uintptr_t arg5);

namespace TestKernelHelpers {

// Allocates payload aligned at the end of the accessible region, bordered on both
// sides by PROT_NONE guard pages so any out-of-bounds read/write faults immediately.
class GuardedMapping {
 public:
  explicit GuardedMapping(size_t payload_size)
      : page_size_(static_cast<size_t>(getpagesize())),
        accessible_pages_(std::max<size_t>(
            1, (payload_size + page_size_ - 1) / page_size_)),
        mapping_size_(page_size_ * (accessible_pages_ + 2)) {
    mapping_ = mmap(nullptr, mapping_size_, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mapping_ == MAP_FAILED) {
      mapping_ = nullptr;
      return;
    }
    if (mprotect(mapping_, page_size_, PROT_NONE) != 0 ||
        mprotect(static_cast<unsigned char*>(mapping_) +
                     (accessible_pages_ + 1) * page_size_,
                 page_size_, PROT_NONE) != 0) {
      munmap(mapping_, mapping_size_);
      mapping_ = nullptr;
      return;
    }
    payload_ = static_cast<unsigned char*>(mapping_) +
               (accessible_pages_ + 1) * page_size_ - payload_size;
  }

  ~GuardedMapping() {
    if (mapping_ != nullptr) {
      munmap(mapping_, mapping_size_);
    }
  }

  GuardedMapping(const GuardedMapping&) = delete;
  GuardedMapping& operator=(const GuardedMapping&) = delete;

  unsigned char* payload() const { return payload_; }
  unsigned char* accessible_begin() const {
    return static_cast<unsigned char*>(mapping_) + page_size_;
  }
  size_t prefix_size() const {
    return static_cast<size_t>(payload_ - accessible_begin());
  }
  bool valid() const { return mapping_ != nullptr; }

 private:
  void* mapping_ = nullptr;
  unsigned char* payload_ = nullptr;
  size_t page_size_ = 0;
  size_t accessible_pages_ = 0;
  size_t mapping_size_ = 0;
};

}  // namespace TestKernelHelpers

#endif  // TEST_KERNEL_HELPERS_H
