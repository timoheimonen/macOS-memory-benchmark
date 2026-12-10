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

#include <cstdint>
#include <cstring>
#include <vector>

#include "asm/asm_functions.h"
#include "core/audit/deterministic_rng.h"
#include "core/memory/memory_manager.h"
#include "cpu_bandwidth/cpu_bandwidth_executor.h"
#include "cpu_bandwidth/cpu_bandwidth_oracle.h"
#include "cpu_bandwidth/cpu_bandwidth_work_plan.h"

namespace {

uint64_t brute_force_pass_xor(uint64_t seed, size_t offset, size_t span) {
  if (span == 0) {
    return 0;
  }
  const CpuBandwidthPatternTable table = build_cpu_bandwidth_pattern_table(seed);
  const size_t total_end = offset + span;
  const size_t total_words = (total_end + 7u) / 8u;
  std::vector<uint8_t> buf(total_words * 8u, 0);
  for (size_t wi = 0; wi < total_words; ++wi) {
    const uint64_t w = cpu_bandwidth_buffer_word(table, wi);
    std::memcpy(buf.data() + wi * 8u, &w, sizeof(w));
  }
  const size_t vec_bytes = span - (span % 32u);
  uint64_t vec_xor = 0;
  for (size_t pos = offset; pos < offset + vec_bytes; pos += 8u) {
    uint64_t w = 0;
    std::memcpy(&w, buf.data() + pos, sizeof(w));
    vec_xor ^= w;
  }
  uint64_t tail_xor = 0;
  for (size_t pos = offset + vec_bytes; pos < offset + span; ++pos) {
    tail_xor ^= static_cast<uint64_t>(buf[pos]);
  }
  return vec_xor ^ tail_xor;
}

TEST(CpuBandwidthOracleTest, O1PassXorMatchesBruteForceAcrossOffsetsAndTails) {
  const uint64_t seed =
      derive_cpu_bandwidth_target_seed(424242ULL, CpuBandwidthTarget::MainMemory);
  const CpuBandwidthPatternTable table = build_cpu_bandwidth_pattern_table(seed);
  const std::vector<size_t> offsets = {0, 64, 128, 256};
  const std::vector<size_t> spans = {0,   1,   7,   8,   9,   15,  16,  31,
                                     32,  33,  63,  64,  65,  255, 256, 257,
                                     511, 512, 513, 1023, 2065, 4096, 4129, 8224};
  for (size_t off : offsets) {
    for (size_t sp : spans) {
      EXPECT_EQ(compute_cpu_bandwidth_pass_xor(table, off, sp),
                brute_force_pass_xor(seed, off, sp))
          << "off=" << off << " span=" << sp;
    }
  }
}

TEST(CpuBandwidthOracleTest, ClosedFormReadChecksumMatchesIterativePasses) {
  const uint64_t target_seed =
      derive_cpu_bandwidth_target_seed(99ULL, CpuBandwidthTarget::Custom);
  const uint64_t op_seed = 0x123456789ABCDEF0ULL;
  const std::vector<CpuBandwidthWorkerSpan> spans = {{0, 4096}, {4096, 4115}};
  const CpuBandwidthPatternTable table =
      build_cpu_bandwidth_pattern_table(target_seed);

  for (uint64_t passes : {1ULL, 2ULL, 3ULL, 10ULL, 100ULL, 10000ULL}) {
    const auto exp = compute_cpu_bandwidth_expected_read_checksum(
        target_seed, op_seed, passes, spans);
    ASSERT_TRUE(exp.available);
    std::vector<CpuBandwidthExpectedWorkerChecksum> iter_workers;
    for (size_t w = 0; w < spans.size(); ++w) {
      const uint64_t px = compute_cpu_bandwidth_pass_xor(
          table, spans[w].offset_bytes, spans[w].span_bytes);
      uint64_t sa = 0;
      uint64_t sb = 0;
      initial_cpu_bandwidth_worker_checksum_state(op_seed, w, sa, sb);
      for (uint64_t p = 1; p <= passes; ++p) {
        sa += px + kCpuBandwidthChecksumA * p;
        sb += (px ^ kCpuBandwidthChecksumB) * p + kCpuBandwidthChecksumC;
      }
      EXPECT_EQ(exp.workers[w].state_a, sa);
      EXPECT_EQ(exp.workers[w].state_b, sb);
      iter_workers.push_back(
          {w, sa, sb, passes * spans[w].span_bytes, passes});
    }
    const auto folded = fold_cpu_bandwidth_worker_checksums(iter_workers);
    EXPECT_EQ(exp.run_checksum.state_a, folded.state_a);
    EXPECT_EQ(exp.run_checksum.state_b, folded.state_b);
  }

  // Exact __uint128_t closed-form verification for large/odd/over-32-bit pass counts.
  for (uint64_t large_passes : {999999999ULL, 1000000000ULL, 0x100000001ULL}) {
    SCOPED_TRACE(large_passes);
    const auto large_exp = compute_cpu_bandwidth_expected_read_checksum(
        target_seed, op_seed, large_passes, spans);
    ASSERT_TRUE(large_exp.available);
    const unsigned __int128 n = large_passes;
    const unsigned __int128 tri = (n * (n + 1)) / 2;
    std::vector<CpuBandwidthExpectedWorkerChecksum> ref_workers;
    for (size_t w = 0; w < spans.size(); ++w) {
      const uint64_t px = compute_cpu_bandwidth_pass_xor(
          table, spans[w].offset_bytes, spans[w].span_bytes);
      uint64_t sa0 = 0;
      uint64_t sb0 = 0;
      initial_cpu_bandwidth_worker_checksum_state(op_seed, w, sa0, sb0);
      const uint64_t sa = static_cast<uint64_t>(
          static_cast<unsigned __int128>(sa0) +
          n * static_cast<unsigned __int128>(px) +
          tri * static_cast<unsigned __int128>(kCpuBandwidthChecksumA));
      const uint64_t sb = static_cast<uint64_t>(
          static_cast<unsigned __int128>(sb0) +
          tri * static_cast<unsigned __int128>(px ^ kCpuBandwidthChecksumB) +
          n * static_cast<unsigned __int128>(kCpuBandwidthChecksumC));
      EXPECT_EQ(large_exp.workers[w].state_a, sa);
      EXPECT_EQ(large_exp.workers[w].state_b, sb);
      EXPECT_EQ(large_exp.workers[w].pass_count, large_passes);
      ref_workers.push_back({w, sa, sb, large_passes * spans[w].span_bytes, large_passes});
    }
    const auto ref_folded = fold_cpu_bandwidth_worker_checksums(ref_workers);
    EXPECT_EQ(large_exp.run_checksum.state_a, ref_folded.state_a);
    EXPECT_EQ(large_exp.run_checksum.state_b, ref_folded.state_b);
  }
}

TEST(CpuBandwidthOracleTest, UnalignedParallelColdRangesNullGuardsAndSeedDerivation) {
  // Null / zero / empty guards must be safe.
  initialize_cpu_bandwidth_src_buffer(nullptr, 64, 1ULL, {{0, 64}});
  initialize_cpu_bandwidth_dst_sentinel(nullptr, 64, 1ULL, false, {{0, 64}});
  EXPECT_FALSE(validate_cpu_bandwidth_write_buffer(nullptr, 64, 1ULL, {{0, 64}}));
  EXPECT_FALSE(validate_cpu_bandwidth_copy_buffer(nullptr, nullptr, 64, {{0, 64}}));
  uint8_t dummy = 0;
  initialize_cpu_bandwidth_src_buffer(&dummy, 0, 1ULL, {});
  EXPECT_FALSE(validate_cpu_bandwidth_write_buffer(&dummy, 0, 1ULL, {}));
  EXPECT_FALSE(validate_cpu_bandwidth_copy_buffer(&dummy, &dummy, 0, {}));

  // Seed derivation helpers produce distinct non-zero odd patterns.
  const uint64_t s1 = derive_cpu_bandwidth_write_attempt_seed(0xABCDULL, 0);
  const uint64_t s2 = derive_cpu_bandwidth_write_attempt_seed(0xABCDULL, 1);
  EXPECT_NE(s1, s2);
  const uint64_t p1 = derive_cpu_bandwidth_pre_copy_sentinel_pattern(0x1234ULL, 0);
  const uint64_t p2 = derive_cpu_bandwidth_pre_copy_sentinel_pattern(0x1234ULL, 1);
  EXPECT_NE(p1, p2);
  EXPECT_EQ(p1 & 1ULL, 1ULL);
  EXPECT_EQ(p2 & 1ULL, 1ULL);

  // Unaligned tail sizes + >= 64 KiB multi-threaded parallel cold ranges.
  for (size_t total_bytes : {size_t{65}, size_t{515}, size_t{131072}}) {
    SCOPED_TRACE(total_bytes);
    const size_t workers = (total_bytes >= 65536) ? 4u : 2u;
    const auto spans = partition_cpu_bandwidth_64b(total_bytes, workers);
    std::vector<uint8_t> src(total_bytes, 0);
    std::vector<uint8_t> dst(total_bytes, 0);
    const uint64_t seed = 0x55AA33CC11223344ULL;
    initialize_cpu_bandwidth_src_buffer(src.data(), total_bytes, seed, spans);

    const uint64_t pat = derive_cpu_bandwidth_write_pattern(s1);
    initialize_cpu_bandwidth_dst_sentinel(dst.data(), total_bytes, pat, false, spans);
    EXPECT_TRUE(validate_cpu_bandwidth_write_buffer(dst.data(), total_bytes, pat, spans));
    dst[total_bytes - 1] ^= 0x01U;
    EXPECT_FALSE(validate_cpu_bandwidth_write_buffer(dst.data(), total_bytes, pat, spans));

    std::memcpy(dst.data(), src.data(), total_bytes);
    EXPECT_TRUE(validate_cpu_bandwidth_copy_buffer(dst.data(), src.data(), total_bytes, spans));
    dst[total_bytes / 2] ^= 0x10U;
    EXPECT_FALSE(validate_cpu_bandwidth_copy_buffer(dst.data(), src.data(), total_bytes, spans));
  }
}

TEST(CpuBandwidthOracleIntegrationTest, Arm64ReadKernelsMatchO1PassXorBitForBit) {
  const size_t total_bytes = 4096;
  const uint64_t seed = 0xCAFEBABE12345678ULL;
  const CpuBandwidthPatternTable table = build_cpu_bandwidth_pattern_table(seed);
  MmapPtr buf = allocate_buffer(total_bytes, "oracle_read_test");
  ASSERT_NE(buf, nullptr);
  initialize_cpu_bandwidth_src_buffer(buf.get(), total_bytes, seed, {{0, total_bytes}});

  const auto* bytes = static_cast<const uint8_t*>(buf.get());
  const std::vector<size_t> spans = {0, 1, 7, 15, 31, 32, 63, 64, 511, 512, 513, 2065};
  for (size_t off : {size_t{0}, size_t{64}, size_t{256}}) {
    for (size_t sp : spans) {
      if (off + sp > total_bytes) {
        continue;
      }
      const uint64_t expected =
          compute_cpu_bandwidth_pass_xor(table, off, sp);
      EXPECT_EQ(memory_read_loop_asm(bytes + off, sp), expected)
          << "main read off=" << off << " sp=" << sp;
      EXPECT_EQ(memory_read_cache_loop_asm(bytes + off, sp), expected)
          << "cache read off=" << off << " sp=" << sp;
    }
  }
}

TEST(CpuBandwidthOracleIntegrationTest, WriteAndCopyPostValidationCatchSingleBitFlips) {
  const size_t total_bytes = 16384;
  const std::vector<CpuBandwidthWorkerSpan> spans =
      partition_cpu_bandwidth_64b(total_bytes, 2);

  MmapPtr src = allocate_buffer(total_bytes, "oracle_src");
  MmapPtr dst = allocate_buffer(total_bytes, "oracle_dst");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);

  const uint64_t src_seed = 0x1122334455667788ULL;
  initialize_cpu_bandwidth_src_buffer(src.get(), total_bytes, src_seed, spans);

  const uint64_t write_pat = derive_cpu_bandwidth_write_pattern(777ULL);
  EXPECT_NE(write_pat, 0ULL);
  EXPECT_EQ(write_pat & 1ULL, 1ULL);

  for (const auto& sp : spans) {
    memory_write_pattern_loop_asm(
        static_cast<uint8_t*>(dst.get()) + sp.offset_bytes, sp.span_bytes,
        write_pat);
  }
  EXPECT_TRUE(
      validate_cpu_bandwidth_write_buffer(dst.get(), total_bytes, write_pat, spans));

  // Flip 1 bit in last byte -> must detect corruption.
  auto* dst_u8 = static_cast<uint8_t*>(dst.get());
  dst_u8[total_bytes - 1] ^= 0x01U;
  EXPECT_FALSE(
      validate_cpu_bandwidth_write_buffer(dst.get(), total_bytes, write_pat, spans));

  // Sentinel before copy, then copy, verify, and flip 1 bit in first byte.
  initialize_cpu_bandwidth_dst_sentinel(dst.get(), total_bytes, 0xA5A5A5A5A5A5A5A5ULL,
                                        false, spans);
  EXPECT_FALSE(validate_cpu_bandwidth_copy_buffer(dst.get(), src.get(),
                                                  total_bytes, spans));
  for (const auto& sp : spans) {
    memory_copy_loop_asm(static_cast<uint8_t*>(dst.get()) + sp.offset_bytes,
                         static_cast<const uint8_t*>(src.get()) + sp.offset_bytes,
                         sp.span_bytes);
  }
  EXPECT_TRUE(validate_cpu_bandwidth_copy_buffer(dst.get(), src.get(),
                                                 total_bytes, spans));
  dst_u8[0] ^= 0x80U;
  EXPECT_FALSE(validate_cpu_bandwidth_copy_buffer(dst.get(), src.get(),
                                                  total_bytes, spans));
}

}  // namespace
