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

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "tlb_analysis/tlb_chain.h"
#include "utils/hash_utils.h"

namespace {

constexpr size_t kTestPageSizeBytes = 16 * 1024;

class PageBuffer {
 public:
  explicit PageBuffer(size_t size_bytes) : size_bytes_(size_bytes) {
    pointer_ = mmap(nullptr, size_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pointer_ == MAP_FAILED) {
      pointer_ = nullptr;
    }
  }

  ~PageBuffer() {
    if (pointer_ != nullptr) {
      (void)munmap(pointer_, size_bytes_);
    }
  }

  void* get() const { return pointer_; }
  size_t size() const { return size_bytes_; }

 private:
  void* pointer_ = nullptr;
  size_t size_bytes_ = 0;
};

std::vector<size_t> traversal_offsets(void* buffer, void* head, size_t node_count) {
  std::vector<size_t> offsets;
  offsets.reserve(node_count);
  uintptr_t current = reinterpret_cast<uintptr_t>(head);
  const uintptr_t base = reinterpret_cast<uintptr_t>(buffer);
  for (size_t i = 0; i < node_count; ++i) {
    offsets.push_back(static_cast<size_t>(current - base));
    uintptr_t next = 0;
    std::memcpy(&next, reinterpret_cast<void*>(current), sizeof(next));
    current = next;
  }
  return offsets;
}

uintptr_t address_at(void* buffer, size_t offset) { return reinterpret_cast<uintptr_t>(buffer) + offset; }

void write_link(void* buffer, size_t current_offset, uintptr_t next_address) {
  auto* bytes = static_cast<unsigned char*>(buffer);
  std::memcpy(bytes + current_offset, &next_address, sizeof(next_address));
}

TlbChainDiagnostics expected_chain(size_t page_size, size_t node_count, size_t requested_pages,
                                   TlbChainLayout layout = TlbChainLayout::Spread) {
  TlbChainDiagnostics expected;
  expected.layout = layout;
  expected.traversal_policy = TlbChainTraversalPolicy::RandomPagesRandomOffsets;
  expected.requested_pages = requested_pages;
  expected.node_count = node_count;
  expected.page_size_bytes = page_size;
  return expected;
}

}  // namespace

TEST(TlbChainTest, LayoutSeedDerivationAndTraversalDeterminism) {
  {
    SCOPED_TRACE("layout seed goldens");
    EXPECT_EQ(derive_tlb_chain_layout_seed(42, TlbChainLayout::Spread), 0xea98f6ee088b8b6cULL);
    EXPECT_EQ(derive_tlb_chain_layout_seed(42, TlbChainLayout::Packed), 0x79f604e46045df73ULL);
    EXPECT_EQ(derive_tlb_chain_layout_seed(42, TlbChainLayout::Spread),
              derive_tlb_chain_layout_seed(42, TlbChainLayout::Spread));
    EXPECT_NE(derive_tlb_chain_layout_seed(42, TlbChainLayout::Spread),
              derive_tlb_chain_layout_seed(42, TlbChainLayout::Packed));
    EXPECT_NE(derive_tlb_chain_layout_seed(42, TlbChainLayout::Spread),
              derive_tlb_chain_layout_seed(43, TlbChainLayout::Spread));
  }

  SCOPED_TRACE("same seed reproduces traversal and different seed changes it");
  constexpr size_t page_size = kTestPageSizeBytes;
  constexpr size_t kRequestedPages = 32;
  PageBuffer buffer(kRequestedPages * page_size);
  ASSERT_NE(buffer.get(), nullptr);

  auto build_offsets = [&](uint64_t seed) {
    const TlbChainBuildResult result =
        build_tlb_chain(buffer.get(), buffer.size(), kRequestedPages, page_size, 128, TlbChainLayout::Spread,
                        TlbChainTraversalPolicy::RandomPagesRandomOffsets, seed);
    EXPECT_EQ(result.status, TlbChainBuildStatus::Success);
    return traversal_offsets(buffer.get(), result.chain_head, kRequestedPages);
  };

  const std::vector<size_t> first = build_offsets(9001);
  const std::vector<size_t> repeated = build_offsets(9001);
  const std::vector<size_t> different = build_offsets(9002);
  EXPECT_EQ(first, repeated);
  EXPECT_NE(first, different);

  SCOPED_TRACE("chain_permutation_sha256 matches little-endian offset sequence");
  const TlbChainBuildResult built = build_tlb_chain(
      buffer.get(), buffer.size(), kRequestedPages, page_size, 128,
      TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      9001);
  ASSERT_EQ(built.status, TlbChainBuildStatus::Success);
  EXPECT_EQ(built.diagnostics.chain_permutation_sha256.size(), 64u);
  HashUtils::Sha256Hasher hasher;
  for (size_t off : first) {
    uint64_t val = static_cast<uint64_t>(off);
    uint8_t le[8];
    for (int b = 0; b < 8; ++b) {
      le[b] = static_cast<uint8_t>((val >> (b * 8)) & 0xFFU);
    }
    hasher.update(le, sizeof(le));
  }
  EXPECT_EQ(built.diagnostics.chain_permutation_sha256, hasher.finalize_hex());

  const TlbChainBuildResult built_diff = build_tlb_chain(
      buffer.get(), buffer.size(), kRequestedPages, page_size, 128,
      TlbChainLayout::Spread, TlbChainTraversalPolicy::RandomPagesRandomOffsets,
      9002);
  ASSERT_EQ(built_diff.status, TlbChainBuildStatus::Success);
  EXPECT_NE(built.diagnostics.chain_permutation_sha256,
            built_diff.diagnostics.chain_permutation_sha256);
}

TEST(TlbChainTest, SpreadAndPackedLayoutsPreservePagesNodesAndCacheLines) {
  constexpr size_t page_size = kTestPageSizeBytes;
  {
    SCOPED_TRACE("spread visits every requested page");
    constexpr size_t kRequestedPages = 17;
    PageBuffer buffer(kRequestedPages * page_size);
    ASSERT_NE(buffer.get(), nullptr);

    const TlbChainBuildResult result =
        build_tlb_chain(buffer.get(), buffer.size(), kRequestedPages, page_size, 256, TlbChainLayout::Spread,
                        TlbChainTraversalPolicy::RandomPagesRandomOffsets, 1234);

    ASSERT_EQ(result.status, TlbChainBuildStatus::Success);
    EXPECT_NE(result.chain_head, nullptr);
    EXPECT_TRUE(result.diagnostics.integrity_verified);
    EXPECT_EQ(result.diagnostics.requested_pages, kRequestedPages);
    EXPECT_EQ(result.diagnostics.actual_pages, kRequestedPages);
    EXPECT_EQ(result.diagnostics.node_count, kRequestedPages);
    EXPECT_EQ(result.diagnostics.unique_cache_lines, kRequestedPages);
    EXPECT_EQ(result.diagnostics.max_nodes_per_page, 1U);
    EXPECT_EQ(validate_tlb_chain(buffer.get(), buffer.size(), result.chain_head, result.diagnostics),
              TlbChainValidationStatus::Valid);
  }

  SCOPED_TRACE("packed control preserves node and cache line counts");
  constexpr size_t kRequestedPages = 65;
  PageBuffer buffer(kRequestedPages * page_size);
  ASSERT_NE(buffer.get(), nullptr);

  const TlbChainBuildResult spread =
      build_tlb_chain(buffer.get(), buffer.size(), kRequestedPages, page_size, 256, TlbChainLayout::Spread,
                      TlbChainTraversalPolicy::RandomPagesRandomOffsets, 111);
  ASSERT_EQ(spread.status, TlbChainBuildStatus::Success);

  const TlbChainBuildResult packed =
      build_tlb_chain(buffer.get(), buffer.size(), kRequestedPages, page_size, 256, TlbChainLayout::Packed,
                      TlbChainTraversalPolicy::RandomPagesRandomOffsets, 222);
  ASSERT_EQ(packed.status, TlbChainBuildStatus::Success);

  EXPECT_EQ(packed.diagnostics.node_count, spread.diagnostics.node_count);
  EXPECT_EQ(packed.diagnostics.unique_cache_lines, spread.diagnostics.unique_cache_lines);
  EXPECT_LT(packed.diagnostics.actual_pages, spread.diagnostics.actual_pages);
  EXPECT_GT(packed.diagnostics.max_nodes_per_page, 1U);
  EXPECT_EQ(packed.diagnostics.effective_node_spacing_bytes, 64U);
  EXPECT_TRUE(packed.diagnostics.integrity_verified);

  constexpr size_t kPageStrideRequestedPages = 32;
  PageBuffer page_stride_buffer(kPageStrideRequestedPages * page_size);
  ASSERT_NE(page_stride_buffer.get(), nullptr);
  const TlbChainBuildResult page_stride_packed =
      build_tlb_chain(page_stride_buffer.get(), page_stride_buffer.size(), kPageStrideRequestedPages, page_size,
                      page_size, TlbChainLayout::Packed, TlbChainTraversalPolicy::RandomPagesRandomOffsets, 321);

  ASSERT_EQ(page_stride_packed.status, TlbChainBuildStatus::Success);
  EXPECT_EQ(page_stride_packed.diagnostics.node_count, kPageStrideRequestedPages);
  EXPECT_EQ(page_stride_packed.diagnostics.unique_cache_lines, kPageStrideRequestedPages);
  EXPECT_EQ(page_stride_packed.diagnostics.actual_pages, 1U);
  EXPECT_EQ(page_stride_packed.diagnostics.effective_node_spacing_bytes, 64U);
}

TEST(TlbChainTest, ValidationRejectsInvalidArgumentsOutOfBoundsAndCorruptedChains) {
  {
    SCOPED_TRACE("invalid arguments before traversal");
    PageBuffer buffer(kTestPageSizeBytes);
    ASSERT_NE(buffer.get(), nullptr);
    const TlbChainDiagnostics expected = expected_chain(kTestPageSizeBytes, 1, 1);

    EXPECT_EQ(validate_tlb_chain(nullptr, buffer.size(), buffer.get(), expected),
              TlbChainValidationStatus::InvalidArgument);
    EXPECT_EQ(validate_tlb_chain(buffer.get(), buffer.size(), nullptr, expected),
              TlbChainValidationStatus::InvalidArgument);
    TlbChainDiagnostics zero_nodes = expected;
    zero_nodes.node_count = 0;
    EXPECT_EQ(validate_tlb_chain(buffer.get(), buffer.size(), buffer.get(), zero_nodes),
              TlbChainValidationStatus::InvalidArgument);
    TlbChainDiagnostics zero_page = expected;
    zero_page.page_size_bytes = 0;
    EXPECT_EQ(validate_tlb_chain(buffer.get(), buffer.size(), buffer.get(), zero_page),
              TlbChainValidationStatus::InvalidArgument);
    EXPECT_EQ(validate_tlb_chain(buffer.get(), sizeof(uintptr_t) - 1, buffer.get(), expected),
              TlbChainValidationStatus::InvalidArgument);
    EXPECT_STREQ(tlb_chain_layout_to_string(TlbChainLayout::Spread), "spread");
    EXPECT_STREQ(tlb_chain_layout_to_string(TlbChainLayout::Packed), "packed");
  }

  {
    SCOPED_TRACE("pointer outside buffer");
    constexpr size_t kRequestedPages = 8;
    PageBuffer buffer(kRequestedPages * kTestPageSizeBytes);
    ASSERT_NE(buffer.get(), nullptr);

    const TlbChainBuildResult result =
        build_tlb_chain(buffer.get(), buffer.size(), kRequestedPages, kTestPageSizeBytes, 64, TlbChainLayout::Spread,
                        TlbChainTraversalPolicy::RandomPagesRandomOffsets, 55);
    ASSERT_EQ(result.status, TlbChainBuildStatus::Success);

    const uintptr_t outside = reinterpret_cast<uintptr_t>(buffer.get()) + buffer.size();
    std::memcpy(result.chain_head, &outside, sizeof(outside));
    EXPECT_EQ(validate_tlb_chain(buffer.get(), buffer.size(), result.chain_head, result.diagnostics),
              TlbChainValidationStatus::NodeOutOfBounds);
  }

  struct CorruptionCase {
    const char* name;
    size_t allocation_pages;
    size_t head_offset;
    size_t nodes;
    size_t pages;
    TlbChainLayout layout;
    std::vector<std::pair<size_t, size_t>> links;
    TlbChainValidationStatus status;
  };
  for (const CorruptionCase& entry :
       {CorruptionCase{"misaligned", 1, 1, 1, 1, TlbChainLayout::Spread, {}, TlbChainValidationStatus::NodeMisaligned},
        CorruptionCase{
            "early cycle", 1, 0, 3, 1, TlbChainLayout::Spread, {{0, 0}}, TlbChainValidationStatus::EarlyCycle},
        CorruptionCase{"duplicate",
                       1,
                       0,
                       4,
                       1,
                       TlbChainLayout::Spread,
                       {{0, 64}, {64, 128}, {128, 64}},
                       TlbChainValidationStatus::DuplicateNode},
        CorruptionCase{"open chain",
                       1,
                       0,
                       3,
                       1,
                       TlbChainLayout::Spread,
                       {{0, 64}, {64, 128}, {128, 192}},
                       TlbChainValidationStatus::DoesNotReturnToHead},
        CorruptionCase{"cache line reuse",
                       1,
                       0,
                       2,
                       2,
                       TlbChainLayout::Packed,
                       {{0, sizeof(uintptr_t)}, {sizeof(uintptr_t), 0}},
                       TlbChainValidationStatus::CacheLineReuse},
        CorruptionCase{"page count",
                       2,
                       0,
                       2,
                       2,
                       TlbChainLayout::Spread,
                       {{0, 64}, {64, 0}},
                       TlbChainValidationStatus::PageCountMismatch}}) {
    SCOPED_TRACE(entry.name);
    PageBuffer buffer(entry.allocation_pages * kTestPageSizeBytes);
    ASSERT_NE(buffer.get(), nullptr);
    for (const auto& link : entry.links) {
      write_link(buffer.get(), link.first, address_at(buffer.get(), link.second));
    }
    EXPECT_EQ(
        validate_tlb_chain(buffer.get(), buffer.size(), static_cast<unsigned char*>(buffer.get()) + entry.head_offset,
                           expected_chain(kTestPageSizeBytes, entry.nodes, entry.pages, entry.layout)),
        entry.status);
  }
}

TEST(TlbChainTest, StrideValidationAcceptsAlignedNonDivisorAndRejectsInvalidInputs) {
  constexpr size_t page_size = kTestPageSizeBytes;
  {
    PageBuffer buffer(4 * page_size);
    ASSERT_NE(buffer.get(), nullptr);
    const struct { const char* name; size_t pages; size_t stride; TlbChainLayout layout; TlbChainBuildStatus status; }
    invalid_cases[] = {
        {"unaligned stride", 4, 10, TlbChainLayout::Spread, TlbChainBuildStatus::InvalidArgument},
        {"unknown layout", 4, 64, static_cast<TlbChainLayout>(99), TlbChainBuildStatus::InvalidArgument},
        {"insufficient spread buffer", 5, 64, TlbChainLayout::Spread, TlbChainBuildStatus::InsufficientBuffer},
    };
    for (const auto& entry : invalid_cases) {
      SCOPED_TRACE(entry.name);
      EXPECT_EQ(build_tlb_chain(buffer.get(), buffer.size(), entry.pages, page_size, entry.stride, entry.layout,
                                TlbChainTraversalPolicy::RandomPagesRandomOffsets, 1)
                    .status,
                entry.status);
    }
  }

  SCOPED_TRACE("aligned stride not dividing page");
  PageBuffer buffer(8 * page_size);
  ASSERT_NE(buffer.get(), nullptr);
  ASSERT_EQ(136U % alignof(uintptr_t), 0U);
  ASSERT_NE(page_size % 136U, 0U);

  const TlbChainBuildResult result =
      build_tlb_chain(buffer.get(), buffer.size(), 8, page_size, 136, TlbChainLayout::Spread,
                      TlbChainTraversalPolicy::RandomPagesRandomOffsets, 123);
  ASSERT_EQ(result.status, TlbChainBuildStatus::Success);
  EXPECT_EQ(result.diagnostics.actual_pages, 8U);
  EXPECT_EQ(result.diagnostics.effective_node_spacing_bytes, 192U);
}

TEST(TlbChainTest, EveryTraversalPolicyBuildsAValidSpreadChain) {
  constexpr size_t page_size = kTestPageSizeBytes;
  constexpr size_t kRequestedPages = 12;
  PageBuffer buffer(kRequestedPages * page_size);
  ASSERT_NE(buffer.get(), nullptr);

  for (TlbChainTraversalPolicy policy : {
           TlbChainTraversalPolicy::RandomPagesRandomOffsets,
           TlbChainTraversalPolicy::IncreasingPagesSharedOffset,
           TlbChainTraversalPolicy::IncreasingPagesRandomOffsets,
       }) {
    SCOPED_TRACE(tlb_chain_traversal_policy_to_string(policy));
    const TlbChainBuildResult result = build_tlb_chain(buffer.get(), buffer.size(), kRequestedPages, page_size, 256,
                                                       TlbChainLayout::Spread, policy, 1234);

    ASSERT_EQ(result.status, TlbChainBuildStatus::Success);
    EXPECT_EQ(result.validation_status, TlbChainValidationStatus::Valid);
    EXPECT_EQ(result.diagnostics.traversal_policy, policy);
    EXPECT_EQ(validate_tlb_chain(buffer.get(), buffer.size(), result.chain_head, result.diagnostics),
              TlbChainValidationStatus::Valid);
  }
}

TEST(TlbChainTest, ScratchReusePreservesSemanticsWithoutGrowingCapacity) {
  constexpr size_t page_size = kTestPageSizeBytes;
  PageBuffer reused_buffer(64 * page_size);
  PageBuffer fresh_buffer(64 * page_size);
  ASSERT_NE(reused_buffer.get(), nullptr);
  ASSERT_NE(fresh_buffer.get(), nullptr);
  TlbChainScratch scratch;

  const TlbChainBuildResult first =
      build_tlb_chain(reused_buffer.get(), reused_buffer.size(), 64, page_size, 256, TlbChainLayout::Spread,
                      TlbChainTraversalPolicy::RandomPagesRandomOffsets, 1234, scratch);
  ASSERT_EQ(first.status, TlbChainBuildStatus::Success);
  const size_t offsets_capacity = scratch.physical_offsets.capacity();
  const size_t traversal_capacity = scratch.traversal.capacity();
  const size_t writes_capacity = scratch.physical_writes.capacity();
  const size_t node_buckets = scratch.visited_nodes.bucket_count();
  const size_t page_buckets = scratch.visited_pages.bucket_count();
  const size_t cache_line_buckets = scratch.visited_cache_lines.bucket_count();
  const size_t per_page_buckets = scratch.nodes_per_page.bucket_count();

  const TlbChainBuildResult reused =
      build_tlb_chain(reused_buffer.get(), reused_buffer.size(), 16, page_size, 256, TlbChainLayout::Spread,
                      TlbChainTraversalPolicy::IncreasingPagesRandomOffsets, 5678, scratch);
  ASSERT_EQ(reused.status, TlbChainBuildStatus::Success);
  const std::vector<size_t> reused_offsets =
      traversal_offsets(reused_buffer.get(), reused.chain_head, reused.diagnostics.node_count);

  TlbChainScratch fresh_scratch;
  const TlbChainBuildResult fresh =
      build_tlb_chain(fresh_buffer.get(), fresh_buffer.size(), 16, page_size, 256, TlbChainLayout::Spread,
                      TlbChainTraversalPolicy::IncreasingPagesRandomOffsets, 5678, fresh_scratch);
  ASSERT_EQ(fresh.status, TlbChainBuildStatus::Success);
  const std::vector<size_t> fresh_offsets =
      traversal_offsets(fresh_buffer.get(), fresh.chain_head, fresh.diagnostics.node_count);

  EXPECT_EQ(reused_offsets, fresh_offsets);
  EXPECT_EQ(reused.validation_status, fresh.validation_status);
  EXPECT_EQ(reused.diagnostics.actual_pages, fresh.diagnostics.actual_pages);
  EXPECT_EQ(reused.diagnostics.node_count, fresh.diagnostics.node_count);
  EXPECT_EQ(reused.diagnostics.unique_cache_lines, fresh.diagnostics.unique_cache_lines);
  EXPECT_EQ(reused.diagnostics.max_nodes_per_page, fresh.diagnostics.max_nodes_per_page);
  EXPECT_EQ(reused.diagnostics.byte_span, fresh.diagnostics.byte_span);
  EXPECT_EQ(reused.diagnostics.effective_node_spacing_bytes, fresh.diagnostics.effective_node_spacing_bytes);
  EXPECT_EQ(scratch.physical_offsets.capacity(), offsets_capacity);
  EXPECT_EQ(scratch.traversal.capacity(), traversal_capacity);
  EXPECT_EQ(scratch.physical_writes.capacity(), writes_capacity);
  EXPECT_EQ(scratch.visited_nodes.bucket_count(), node_buckets);
  EXPECT_EQ(scratch.visited_pages.bucket_count(), page_buckets);
  EXPECT_EQ(scratch.visited_cache_lines.bucket_count(), cache_line_buckets);
  EXPECT_EQ(scratch.nodes_per_page.bucket_count(), per_page_buckets);
}
