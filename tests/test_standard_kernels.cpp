// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "asm/asm_functions.h"
#include "core/config/constants.h"
#include "test_kernel_helpers.h"

namespace {

using TestKernelHelpers::GuardedMapping;

constexpr std::array<size_t, 7> kTailSizes = {0, 1, 31, 32, 511, 512, 513};

uint64_t expected_streaming_checksum(const unsigned char* data, size_t size) {
  const size_t vector_bytes = size - size % 32;
  uint64_t checksum = 0;
  for (size_t index = 0; index < vector_bytes; ++index) {
    checksum ^= static_cast<uint64_t>(data[index]) << ((index % 8) * 8);
  }
  uint64_t byte_tail_checksum = 0;
  for (size_t index = vector_bytes; index < size; ++index) {
    byte_tail_checksum ^= data[index];
  }
  return checksum ^ byte_tail_checksum;
}

uint64_t expected_reverse_checksum(const unsigned char* data, size_t size) {
  const size_t byte_prefix = size % 32;
  uint64_t checksum = 0;
  for (size_t index = byte_prefix; index < size; ++index) {
    checksum ^= static_cast<uint64_t>(data[index])
                << (((index - byte_prefix) % 8) * 8);
  }
  uint64_t byte_prefix_checksum = 0;
  for (size_t index = 0; index < byte_prefix; ++index) {
    byte_prefix_checksum ^= data[index];
  }
  return checksum ^ byte_prefix_checksum;
}

uint64_t expected_random_checksum(const unsigned char* data,
                                  const std::vector<size_t>& indices) {
  uint64_t checksum = 0;
  for (size_t offset : indices) {
    for (size_t lane = 0; lane < 4; ++lane) {
      uint64_t value = 0;
      std::memcpy(&value, data + offset + lane * sizeof(value), sizeof(value));
      checksum ^= value;
    }
  }
  return checksum;
}

using ReadKernel = uint64_t (*)(const void*, size_t);
using CopyKernel = void (*)(void*, const void*, size_t);

void verify_read_kernel_boundaries(ReadKernel kernel) {
  for (size_t size : kTailSizes) {
    GuardedMapping source(size);
    ASSERT_TRUE(source.valid());
    for (size_t index = 0; index < size; ++index) {
      source.payload()[index] =
          static_cast<unsigned char>((index * 37 + 11) & 0xff);
    }
    const std::vector<unsigned char> before(source.payload(),
                                            source.payload() + size);
    EXPECT_EQ(kernel(source.payload(), size),
              expected_streaming_checksum(source.payload(), size))
        << "size=" << size;
    EXPECT_TRUE(std::equal(before.begin(), before.end(), source.payload()))
        << "size=" << size;
  }
}

void verify_copy_kernel_boundaries(CopyKernel kernel) {
  for (size_t size : kTailSizes) {
    GuardedMapping source(size);
    GuardedMapping destination(size);
    ASSERT_TRUE(source.valid());
    ASSERT_TRUE(destination.valid());
    for (size_t index = 0; index < size; ++index) {
      source.payload()[index] =
          static_cast<unsigned char>((index * 19 + 7) & 0xff);
    }
    std::memset(destination.payload(), 0xa5, size);
    const std::vector<unsigned char> source_before(source.payload(),
                                                   source.payload() + size);
    kernel(destination.payload(), source.payload(), size);
    EXPECT_TRUE(std::equal(source_before.begin(), source_before.end(),
                           source.payload()))
        << "size=" << size;
    EXPECT_TRUE(std::equal(source_before.begin(), source_before.end(),
                           destination.payload()))
        << "size=" << size;
  }
}

void verify_reverse_read_kernel_boundaries(ReadKernel kernel) {
  for (size_t size : kTailSizes) {
    GuardedMapping source(size);
    ASSERT_TRUE(source.valid());
    std::memset(source.accessible_begin(), 0xd3, source.prefix_size());
    for (size_t index = 0; index < size; ++index) {
      source.payload()[index] =
          static_cast<unsigned char>((index * 41 + 13) & 0xff);
    }
    const std::vector<unsigned char> prefix_before(
        source.accessible_begin(), source.payload());
    const std::vector<unsigned char> payload_before(source.payload(),
                                                    source.payload() + size);

    EXPECT_EQ(kernel(source.payload(), size),
              expected_reverse_checksum(source.payload(), size))
        << "size=" << size;
    EXPECT_TRUE(std::equal(prefix_before.begin(), prefix_before.end(),
                           source.accessible_begin()))
        << "size=" << size;
    EXPECT_TRUE(std::equal(payload_before.begin(), payload_before.end(),
                           source.payload()))
        << "size=" << size;
  }
}

void verify_reverse_copy_kernel_boundaries(CopyKernel kernel) {
  for (size_t size : kTailSizes) {
    GuardedMapping source(size);
    GuardedMapping destination(size);
    ASSERT_TRUE(source.valid());
    ASSERT_TRUE(destination.valid());
    std::memset(source.accessible_begin(), 0xc7, source.prefix_size());
    std::memset(destination.accessible_begin(), 0xd3,
                destination.prefix_size());
    for (size_t index = 0; index < size; ++index) {
      source.payload()[index] =
          static_cast<unsigned char>((index * 23 + 5) & 0xff);
    }
    std::memset(destination.payload(), 0xa5, size);
    const std::vector<unsigned char> source_prefix_before(
        source.accessible_begin(), source.payload());
    const std::vector<unsigned char> destination_prefix_before(
        destination.accessible_begin(), destination.payload());
    const std::vector<unsigned char> source_before(source.payload(),
                                                   source.payload() + size);

    kernel(destination.payload(), source.payload(), size);

    EXPECT_TRUE(std::equal(source_prefix_before.begin(),
                           source_prefix_before.end(),
                           source.accessible_begin()))
        << "size=" << size;
    EXPECT_TRUE(std::equal(destination_prefix_before.begin(),
                           destination_prefix_before.end(),
                           destination.accessible_begin()))
        << "size=" << size;
    EXPECT_TRUE(std::equal(source_before.begin(), source_before.end(),
                           source.payload()))
        << "size=" << size;
    EXPECT_TRUE(std::equal(source_before.begin(), source_before.end(),
                           destination.payload()))
        << "size=" << size;
  }
}

}  // namespace

TEST(StandardKernelIntegrationTest, MainAndCacheReadsHonorTailsAndChecksum) {
  for (ReadKernel kernel : {memory_read_loop_asm, memory_read_cache_loop_asm}) {
    SCOPED_TRACE(kernel == memory_read_loop_asm ? "main" : "cache");
    verify_read_kernel_boundaries(kernel);
  }
}

TEST(PatternKernelIntegrationTest, ReverseReadHonorsTailsGuardsAndChecksum) {
  verify_reverse_read_kernel_boundaries(memory_read_reverse_loop_asm);
}

TEST(PatternKernelIntegrationTest, ReverseCopyHonorsExactGuardedBoundaries) {
  verify_reverse_copy_kernel_boundaries(memory_copy_reverse_loop_asm);
}

TEST(PatternKernelIntegrationTest, RandomReadHonorsIndicesLastAccessAndChecksum) {
  constexpr size_t kPayloadSize = 160;
  const std::vector<size_t> indices = {0, 64, 128};
  GuardedMapping source(kPayloadSize);
  ASSERT_TRUE(source.valid());
  std::memset(source.accessible_begin(), 0xd3, source.prefix_size());
  for (size_t index = 0; index < kPayloadSize; ++index) {
    source.payload()[index] =
        static_cast<unsigned char>((index * 29 + 17) & 0xff);
  }
  const std::vector<unsigned char> prefix_before(source.accessible_begin(),
                                                 source.payload());
  const std::vector<unsigned char> payload_before(
      source.payload(), source.payload() + kPayloadSize);

  EXPECT_EQ(memory_read_random_loop_asm(source.payload(), indices.data(),
                                        indices.size()),
            expected_random_checksum(source.payload(), indices));
  EXPECT_TRUE(std::equal(prefix_before.begin(), prefix_before.end(),
                         source.accessible_begin()));
  EXPECT_TRUE(std::equal(payload_before.begin(), payload_before.end(),
                         source.payload()));
  EXPECT_EQ(memory_read_random_loop_asm(source.payload(), indices.data(), 0),
            0u);
}

TEST(PatternKernelIntegrationTest, RandomCopyTouchesOnlySelectedAccesses) {
  constexpr size_t kPayloadSize = 160;
  const std::vector<size_t> indices = {0, 64, 128};
  GuardedMapping source(kPayloadSize);
  GuardedMapping destination(kPayloadSize);
  ASSERT_TRUE(source.valid());
  ASSERT_TRUE(destination.valid());
  std::memset(source.accessible_begin(), 0xc7, source.prefix_size());
  std::memset(destination.accessible_begin(), 0xd3,
              destination.prefix_size());
  for (size_t index = 0; index < kPayloadSize; ++index) {
    source.payload()[index] =
        static_cast<unsigned char>((index * 31 + 7) & 0xff);
  }
  std::memset(destination.payload(), 0xa5, kPayloadSize);
  const std::vector<unsigned char> source_prefix_before(
      source.accessible_begin(), source.payload());
  const std::vector<unsigned char> destination_prefix_before(
      destination.accessible_begin(), destination.payload());
  const std::vector<unsigned char> source_before(
      source.payload(), source.payload() + kPayloadSize);

  memory_copy_random_loop_asm(destination.payload(), source.payload(),
                              indices.data(), indices.size());

  EXPECT_TRUE(std::equal(source_prefix_before.begin(),
                         source_prefix_before.end(),
                         source.accessible_begin()));
  EXPECT_TRUE(std::equal(destination_prefix_before.begin(),
                         destination_prefix_before.end(),
                         destination.accessible_begin()));
  EXPECT_TRUE(std::equal(source_before.begin(), source_before.end(),
                         source.payload()));
  for (size_t index = 0; index < kPayloadSize; ++index) {
    const bool selected = index < 32 || (index >= 64 && index < 96) ||
                          (index >= 128 && index < 160);
    EXPECT_EQ(destination.payload()[index],
              selected ? source.payload()[index] : 0xa5u)
        << "index=" << index;
  }

  // Zero accesses and null index pointer must be safe no-ops.
  std::memset(destination.payload(), 0x5a, kPayloadSize);
  memory_copy_random_loop_asm(destination.payload(), source.payload(), nullptr, 0);
  for (size_t index = 0; index < kPayloadSize; ++index) {
    EXPECT_EQ(destination.payload()[index], 0x5au);
  }
}

TEST(PatternKernelIntegrationTest, StridedPhasedReadAndCopyHonorGuardsEdgeInputsAndIsolation) {
  auto expected_phased_checksum = [](const unsigned char* data, size_t span, size_t stride, size_t passes,
                                     size_t initial_phase) -> uint64_t {
    uint64_t checksum = 0;
    size_t phase = initial_phase;
    for (size_t pass = 0; pass < passes; ++pass) {
      for (size_t off = phase; off + 32 <= span; off += stride) {
        for (size_t lane = 0; lane < 4; ++lane) {
          uint64_t word = 0;
          std::memcpy(&word, data + off + lane * 8, sizeof(word));
          checksum ^= word;
        }
      }
      phase += 32;
      if (phase >= stride) {
        phase -= stride;
      }
    }
    return checksum;
  };

  constexpr size_t kSpan = 288;
  constexpr size_t kStride = 128;
  GuardedMapping source(kSpan);
  GuardedMapping destination(kSpan);
  ASSERT_TRUE(source.valid());
  ASSERT_TRUE(destination.valid());
  std::memset(source.accessible_begin(), 0xc7, source.prefix_size());
  std::memset(destination.accessible_begin(), 0xd3, destination.prefix_size());
  for (size_t i = 0; i < kSpan; ++i) {
    source.payload()[i] = static_cast<unsigned char>((i * 43 + 9) & 0xff);
  }
  std::memset(destination.payload(), 0xa5, kSpan);
  const std::vector<unsigned char> source_prefix_before(source.accessible_begin(), source.payload());
  const std::vector<unsigned char> destination_prefix_before(destination.accessible_begin(), destination.payload());
  const std::vector<unsigned char> source_before(source.payload(), source.payload() + kSpan);

  // Zero passes with valid contract inputs must be a safe no-op.
  EXPECT_EQ(memory_read_strided_phased_loop_asm(source.payload(), kSpan, kStride, 0, 0), 0u);
  memory_copy_strided_phased_loop_asm(destination.payload(), source.payload(), kSpan, kStride, 0, 0);
  for (size_t i = 0; i < kSpan; ++i) {
    EXPECT_EQ(destination.payload()[i], 0xa5u);
  }

  // Single pass at phase 0: touches [0..31], [128..159], [256..287].
  EXPECT_EQ(memory_read_strided_phased_loop_asm(source.payload(), kSpan, kStride, 1, 0),
            expected_phased_checksum(source.payload(), kSpan, kStride, 1, 0));
  memory_copy_strided_phased_loop_asm(destination.payload(), source.payload(), kSpan, kStride, 1, 0);
  EXPECT_TRUE(std::equal(source_prefix_before.begin(), source_prefix_before.end(), source.accessible_begin()));
  EXPECT_TRUE(
      std::equal(destination_prefix_before.begin(), destination_prefix_before.end(), destination.accessible_begin()));
  EXPECT_TRUE(std::equal(source_before.begin(), source_before.end(), source.payload()));
  for (size_t i = 0; i < kSpan; ++i) {
    const bool touched = (i % kStride) < 32;
    EXPECT_EQ(destination.payload()[i], touched ? source.payload()[i] : 0xa5u) << "i=" << i;
  }

  // Multi-pass phase rotation and wraparound: initial_phase=96, passes=2 visits phase 96 then wraps to phase 0.
  std::memset(destination.payload(), 0xa5, kSpan);
  EXPECT_EQ(memory_read_strided_phased_loop_asm(source.payload(), kSpan, kStride, 2, 96),
            expected_phased_checksum(source.payload(), kSpan, kStride, 2, 96));
  memory_copy_strided_phased_loop_asm(destination.payload(), source.payload(), kSpan, kStride, 2, 96);
  for (size_t i = 0; i < kSpan; ++i) {
    const size_t mod = i % kStride;
    const bool touched = (mod < 32) || (mod >= 96);
    EXPECT_EQ(destination.payload()[i], touched ? source.payload()[i] : 0xa5u) << "i=" << i;
  }

  // Minimum contract span boundary: byteCount == stride + 32 right against the guard page.
  constexpr size_t kMinStride = 64;
  constexpr size_t kMinSpan = kMinStride + 32;
  GuardedMapping min_src(kMinSpan);
  GuardedMapping min_dst(kMinSpan);
  ASSERT_TRUE(min_src.valid());
  ASSERT_TRUE(min_dst.valid());
  for (size_t i = 0; i < kMinSpan; ++i) {
    min_src.payload()[i] = static_cast<unsigned char>((i * 19 + 5) & 0xff);
  }
  std::memset(min_dst.payload(), 0x5a, kMinSpan);
  EXPECT_EQ(memory_read_strided_phased_loop_asm(min_src.payload(), kMinSpan, kMinStride, 2, 32),
            expected_phased_checksum(min_src.payload(), kMinSpan, kMinStride, 2, 32));
  memory_copy_strided_phased_loop_asm(min_dst.payload(), min_src.payload(), kMinSpan, kMinStride, 2, 32);
  EXPECT_TRUE(std::equal(min_src.payload(), min_src.payload() + kMinSpan, min_dst.payload()));
}

TEST(StandardKernelIntegrationTest, LatencyChaseHonorsZeroRemainderAndUnrolledCounts) {
  constexpr size_t kNodes = 16;
  std::array<uintptr_t, kNodes> ring{};
  for (size_t i = 0; i < kNodes; ++i) {
    ring[i] = reinterpret_cast<uintptr_t>(&ring[(i + 1) % kNodes]);
  }
  for (size_t count : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{8}, size_t{9}, size_t{15}, size_t{16}}) {
    SCOPED_TRACE(count);
    uintptr_t* end_ptr = memory_latency_chase_asm(&ring[0], count);
    EXPECT_EQ(end_ptr, &ring[count % kNodes]);
  }
}

TEST(StandardKernelIntegrationTest, CoreToCoreAsmRoundTripsAndZeroCountHonorContractAndAbi) {
  alignas(64) uint32_t turn = 1;
  core_to_core_initiator_round_trips_asm(&turn, 0, 1, 2);
  EXPECT_EQ(turn, 1u);
  core_to_core_responder_round_trips_asm(&turn, 0, 2, 1);
  EXPECT_EQ(turn, 1u);

  for (size_t rounds : {size_t{1}, size_t{100}}) {
    SCOPED_TRACE(rounds);
    alignas(64) uint32_t ping_pong_turn = 1;
    std::thread responder([&]() {
      core_to_core_responder_round_trips_asm(&ping_pong_turn, rounds, 2, 1);
    });
    core_to_core_initiator_round_trips_asm(&ping_pong_turn, rounds, 1, 2);
    responder.join();
    EXPECT_EQ(ping_pong_turn, 1u);
  }

  // Callee-saved register preservation for both core-to-core assembly entrypoints.
  alignas(64) uint32_t abi_turn = 1;
  uint64_t responder_abi = 0;
  std::thread responder([&]() {
    responder_abi = verify_pattern_callee_saved_registers_asm(
        reinterpret_cast<uintptr_t>(core_to_core_responder_round_trips_asm),
        reinterpret_cast<uintptr_t>(&abi_turn), 8, 2, 1, 0, 0);
  });
  const uint64_t initiator_abi = verify_pattern_callee_saved_registers_asm(
      reinterpret_cast<uintptr_t>(core_to_core_initiator_round_trips_asm),
      reinterpret_cast<uintptr_t>(&abi_turn), 8, 1, 2, 0, 0);
  responder.join();
  EXPECT_EQ(initiator_abi, 1u);
  EXPECT_EQ(responder_abi, 1u);
  EXPECT_EQ(abi_turn, 1u);
}

TEST(StandardKernelIntegrationTest, MainAndCacheCopiesHonorExactBoundaries) {
  verify_copy_kernel_boundaries(memory_copy_loop_asm);
  verify_copy_kernel_boundaries(memory_copy_cache_loop_asm);
}

TEST(StandardKernelIntegrationTest, StandardAndPatternKernelsPreserveCalleeSavedRegisters) {
  std::vector<unsigned char> source(Constants::PATTERN_STRIDE_SUPERPAGE_2MB + Constants::PATTERN_ACCESS_SIZE_BYTES);
  std::vector<unsigned char> destination(source.size());
  for (size_t index = 0; index < source.size(); ++index) {
    source[index] = static_cast<unsigned char>(index & 0xff);
  }
  constexpr size_t kSize = 513;

  const std::array<size_t, 3> indices = {0, 64, 128};
  const uintptr_t src = reinterpret_cast<uintptr_t>(source.data());
  const uintptr_t dst = reinterpret_cast<uintptr_t>(destination.data());
  const uintptr_t index_data = reinterpret_cast<uintptr_t>(indices.data());
  struct KernelCase {
    const char* name;
    uintptr_t function;
    std::array<uintptr_t, 6> arguments;
  };
  std::vector<KernelCase> cases = {
      {"read", reinterpret_cast<uintptr_t>(memory_read_loop_asm), {src, kSize, 0, 0, 0, 0}},
      {"copy", reinterpret_cast<uintptr_t>(memory_copy_loop_asm), {dst, src, kSize, 0, 0, 0}},
      {"read_cache", reinterpret_cast<uintptr_t>(memory_read_cache_loop_asm), {src, kSize, 0, 0, 0, 0}},
      {"copy_cache", reinterpret_cast<uintptr_t>(memory_copy_cache_loop_asm), {dst, src, kSize, 0, 0, 0}},
      {"read_reverse", reinterpret_cast<uintptr_t>(memory_read_reverse_loop_asm), {src, kSize, 0, 0, 0, 0}},
      {"copy_reverse", reinterpret_cast<uintptr_t>(memory_copy_reverse_loop_asm), {dst, src, kSize, 0, 0, 0}},
      {"read_random",
       reinterpret_cast<uintptr_t>(memory_read_random_loop_asm),
       {src, index_data, indices.size(), 0, 0, 0}},
      {"copy_random",
       reinterpret_cast<uintptr_t>(memory_copy_random_loop_asm),
       {dst, src, index_data, indices.size(), 0, 0}},
  };
  for (size_t stride : {Constants::PATTERN_STRIDE_CACHE_LINE, Constants::PATTERN_STRIDE_PAGE,
                        Constants::PATTERN_STRIDE_PAGE_16K, Constants::PATTERN_STRIDE_SUPERPAGE_2MB}) {
    const size_t span = stride + Constants::PATTERN_ACCESS_SIZE_BYTES;
    cases.push_back({"read_strided",
                     reinterpret_cast<uintptr_t>(memory_read_strided_phased_loop_asm),
                     {src, span, stride, 2, 0, 0}});
    cases.push_back({"copy_strided",
                     reinterpret_cast<uintptr_t>(memory_copy_strided_phased_loop_asm),
                     {dst, src, span, stride, 2, 0}});
  }
  for (const KernelCase& entry : cases) {
    SCOPED_TRACE(entry.name);
    SCOPED_TRACE(::testing::PrintToString(entry.arguments));
    const auto& args = entry.arguments;
    EXPECT_EQ(
        verify_pattern_callee_saved_registers_asm(entry.function, args[0], args[1], args[2], args[3], args[4], args[5]),
        1u);
  }
  constexpr size_t kChainStride = 256;
  constexpr size_t kChainNodeCount = 4;
  for (size_t i = 0; i < kChainNodeCount; ++i) {
    const size_t next_index = (i + 1) % kChainNodeCount;
    const uintptr_t next_addr = src + next_index * kChainStride;
    std::memcpy(source.data() + i * kChainStride, &next_addr, sizeof(next_addr));
  }
  EXPECT_EQ(verify_pattern_callee_saved_registers_asm(reinterpret_cast<uintptr_t>(memory_latency_chase_asm), src, 16, 0,
                                                      0, 0, 0),
            1u);
}
