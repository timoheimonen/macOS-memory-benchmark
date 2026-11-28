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

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "core/memory/memory_utils.h"

TEST(MemoryUtilsTest, LatencyChainModeToStringCoversAllModesAndFallback) {
  EXPECT_STREQ(latency_chain_mode_to_string(LatencyChainMode::Auto), "auto");
  EXPECT_STREQ(latency_chain_mode_to_string(LatencyChainMode::GlobalRandom), "global-random");
  EXPECT_STREQ(latency_chain_mode_to_string(LatencyChainMode::RandomInBoxRandomBox), "random-box");
  EXPECT_STREQ(latency_chain_mode_to_string(LatencyChainMode::SameRandomInBoxIncreasingBox),
               "same-random-in-box");
  EXPECT_STREQ(latency_chain_mode_to_string(LatencyChainMode::DiffRandomInBoxIncreasingBox),
               "diff-random-in-box");
  EXPECT_STREQ(latency_chain_mode_to_string(static_cast<LatencyChainMode>(99)), "auto");
}

TEST(MemoryUtilsTest, LatencyChainModeFromStringParsesCanonicalTokensAliasesAndRejectsInvalid) {
  const std::vector<std::pair<std::string, LatencyChainMode>> valid_cases = {
      {"auto", LatencyChainMode::Auto},
      {"AUTO", LatencyChainMode::Auto},
      {"global-random", LatencyChainMode::GlobalRandom},
      {"global", LatencyChainMode::GlobalRandom},
      {"global_random", LatencyChainMode::GlobalRandom},
      {"Global Random", LatencyChainMode::GlobalRandom},
      {"random-box", LatencyChainMode::RandomInBoxRandomBox},
      {"random-in-box-random-box", LatencyChainMode::RandomInBoxRandomBox},
      {"RANDOM_BOX", LatencyChainMode::RandomInBoxRandomBox},
      {"same-random-in-box", LatencyChainMode::SameRandomInBoxIncreasingBox},
      {"same-random-in-box-increasing-box", LatencyChainMode::SameRandomInBoxIncreasingBox},
      {"SAME_RANDOM_IN_BOX", LatencyChainMode::SameRandomInBoxIncreasingBox},
      {"diff-random-in-box", LatencyChainMode::DiffRandomInBoxIncreasingBox},
      {"diff-random-in-box-increasing-box", LatencyChainMode::DiffRandomInBoxIncreasingBox},
      {"Diff Random In Box", LatencyChainMode::DiffRandomInBoxIncreasingBox},
  };

  for (const auto& [token, expected] : valid_cases) {
    SCOPED_TRACE(token);
    LatencyChainMode parsed = LatencyChainMode::Auto;
    EXPECT_TRUE(latency_chain_mode_from_string(token, parsed));
    EXPECT_EQ(parsed, expected);
  }

  for (const LatencyChainMode mode : {
           LatencyChainMode::Auto,
           LatencyChainMode::GlobalRandom,
           LatencyChainMode::RandomInBoxRandomBox,
           LatencyChainMode::SameRandomInBoxIncreasingBox,
           LatencyChainMode::DiffRandomInBoxIncreasingBox,
       }) {
    LatencyChainMode round_tripped = LatencyChainMode::Auto;
    ASSERT_TRUE(latency_chain_mode_from_string(latency_chain_mode_to_string(mode), round_tripped));
    EXPECT_EQ(round_tripped, mode);
  }

  for (const std::string& invalid : {"", "unknown", " random-box", "random-box ", "auto-extra"}) {
    SCOPED_TRACE(invalid);
    LatencyChainMode out_mode = LatencyChainMode::DiffRandomInBoxIncreasingBox;
    EXPECT_FALSE(latency_chain_mode_from_string(invalid, out_mode));
    EXPECT_EQ(out_mode, LatencyChainMode::DiffRandomInBoxIncreasingBox);
  }
}

TEST(MemoryUtilsTest, ResolveLatencyChainModeResolvesAutoAndPreservesExplicitModes) {
  EXPECT_EQ(resolve_latency_chain_mode(LatencyChainMode::Auto, 0), LatencyChainMode::GlobalRandom);
  EXPECT_EQ(resolve_latency_chain_mode(LatencyChainMode::Auto, 4096),
            LatencyChainMode::RandomInBoxRandomBox);
  EXPECT_EQ(resolve_latency_chain_mode(LatencyChainMode::Auto, 16384),
            LatencyChainMode::RandomInBoxRandomBox);

  for (const LatencyChainMode explicit_mode : {
           LatencyChainMode::GlobalRandom,
           LatencyChainMode::RandomInBoxRandomBox,
           LatencyChainMode::SameRandomInBoxIncreasingBox,
           LatencyChainMode::DiffRandomInBoxIncreasingBox,
       }) {
    EXPECT_EQ(resolve_latency_chain_mode(explicit_mode, 0), explicit_mode);
    EXPECT_EQ(resolve_latency_chain_mode(explicit_mode, 16384), explicit_mode);
  }
}

TEST(MemoryUtilsTest, LatencyChainModeUsesLocalityReflectsModeSemantics) {
  EXPECT_FALSE(latency_chain_mode_uses_locality(LatencyChainMode::GlobalRandom));
  EXPECT_TRUE(latency_chain_mode_uses_locality(LatencyChainMode::Auto));
  EXPECT_TRUE(latency_chain_mode_uses_locality(LatencyChainMode::RandomInBoxRandomBox));
  EXPECT_TRUE(latency_chain_mode_uses_locality(LatencyChainMode::SameRandomInBoxIncreasingBox));
  EXPECT_TRUE(latency_chain_mode_uses_locality(LatencyChainMode::DiffRandomInBoxIncreasingBox));
  EXPECT_TRUE(latency_chain_mode_uses_locality(static_cast<LatencyChainMode>(99)));
}
