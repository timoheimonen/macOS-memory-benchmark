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
 * @file test_utils.cpp
 * @brief Unit tests for shared seed and cyclic-order utilities
 */

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "utils/cyclic_order.h"
#include "utils/seed_utils.h"

TEST(SeedUtilsTest, ZeroProviderResultFallsBackToNonZeroGeneration) {
  size_t provider_calls = 0;

  const uint64_t seed = SeedUtils::generate_seed([&provider_calls]() {
    ++provider_calls;
    return 0;
  });

  EXPECT_NE(seed, 0U);
  EXPECT_EQ(provider_calls, 1U);
}

TEST(SeedUtilsTest, NonZeroProviderPassesThroughAndExceptionsPropagate) {
  size_t provider_calls = 0;
  const uint64_t seed = SeedUtils::generate_seed([&provider_calls]() {
    ++provider_calls;
    return 0x123456789ABCDEF0ULL;
  });
  EXPECT_EQ(seed, 0x123456789ABCDEF0ULL);
  EXPECT_EQ(provider_calls, 1U);

  EXPECT_THROW(
      SeedUtils::generate_seed([]() -> uint64_t {
        throw std::runtime_error("entropy source unavailable");
      }),
      std::runtime_error);

  EXPECT_NE(SeedUtils::generate_seed(), 0U);
}

TEST(CyclicOrderTest, RotatesDeterministicallyAcrossEmptySingleAndWrappedIndices) {
  EXPECT_TRUE(build_cyclic_order(0, 0).empty());
  EXPECT_TRUE(build_cyclic_order(0, 7).empty());

  EXPECT_EQ(build_cyclic_order(1, 0), (std::vector<size_t>{0}));
  EXPECT_EQ(build_cyclic_order(1, 5), (std::vector<size_t>{0}));

  EXPECT_EQ(build_cyclic_order(3, 0), (std::vector<size_t>{0, 1, 2}));
  EXPECT_EQ(build_cyclic_order(3, 1), (std::vector<size_t>{1, 2, 0}));
  EXPECT_EQ(build_cyclic_order(3, 2), (std::vector<size_t>{2, 0, 1}));
  EXPECT_EQ(build_cyclic_order(3, 3), (std::vector<size_t>{0, 1, 2}));
  EXPECT_EQ(build_cyclic_order(3, 8), (std::vector<size_t>{2, 0, 1}));
}
