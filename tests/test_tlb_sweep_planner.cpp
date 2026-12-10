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

#include <algorithm>

#include "tlb_analysis/tlb_sweep_planner.h"
#include "core/config/constants.h"

TEST(TlbSweepPlannerTest, HighDensityBasePlanIsPageConsistent) {
  const size_t page_size = 16 * Constants::BYTES_PER_KB;
  const size_t stride = 256;

  const std::vector<TlbSweepPoint> points = build_tlb_base_sweep_plan(stride, page_size, TlbSweepDensity::High);

  ASSERT_EQ(points.size(), 29u);
  for (size_t i = 0; i < points.size(); ++i) {
    EXPECT_EQ(points[i].point_index, i);
    EXPECT_EQ(points[i].locality_bytes % page_size, 0u);
    EXPECT_EQ(points[i].requested_pages, points[i].locality_bytes / page_size);
    EXPECT_EQ(points[i].effective_pages, points[i].requested_pages);
    EXPECT_EQ(points[i].pointer_count, points[i].effective_pages);
    EXPECT_EQ(points[i].refinement_source, "base");
  }
}

TEST(TlbSweepPlannerTest, BasePlanAcceptsAlignedStrideThatDoesNotDividePage) {
  const size_t page_size = 16 * Constants::BYTES_PER_KB;
  const size_t stride = 136;
  ASSERT_EQ(stride % sizeof(uintptr_t), 0u);
  ASSERT_NE(page_size % stride, 0u);

  const std::vector<TlbSweepPoint> points = build_tlb_base_sweep_plan(stride, page_size, TlbSweepDensity::Low);

  ASSERT_EQ(points.size(), 15u);
  for (const TlbSweepPoint& point : points) {
    EXPECT_EQ(point.stride_bytes, stride);
    EXPECT_EQ(point.locality_bytes % page_size, 0u);
    EXPECT_EQ(point.pointer_count, point.locality_bytes / page_size);
  }
}

TEST(TlbSweepPlannerTest, RefinementPlanIsAlignedDeduplicatedAndTracksSources) {
  const size_t page_size = 16 * Constants::BYTES_PER_KB;
  const std::vector<size_t> localities = {
      page_size,
      2 * page_size,
      4 * page_size,
  };
  const std::vector<TlbRefinementTarget> targets = {
      {1, "private-cache"},
      {1, "l1"},
  };

  const std::vector<size_t> raw_points =
      build_tlb_refinement_points(localities, 1, page_size, 4 * page_size, page_size);
  EXPECT_EQ(raw_points, (std::vector<size_t>{3 * page_size}));

  const std::vector<TlbSweepPoint> points =
      build_tlb_refinement_plan(localities, targets, 256, page_size, page_size, 4 * page_size);

  ASSERT_FALSE(points.empty());
  for (size_t i = 0; i < points.size(); ++i) {
    EXPECT_EQ(points[i].point_index, i);
    EXPECT_EQ(points[i].locality_bytes % page_size, 0u);
    EXPECT_GT(points[i].locality_bytes, page_size);
    EXPECT_LT(points[i].locality_bytes, 4 * page_size);
    EXPECT_NE(points[i].refinement_source.find("private-cache"), std::string::npos);
    EXPECT_NE(points[i].refinement_source.find("l1"), std::string::npos);
  }
  const std::vector<size_t> point_localities = tlb_point_localities(points);
  EXPECT_TRUE(std::is_sorted(point_localities.begin(), point_localities.end()));
  EXPECT_EQ(std::adjacent_find(point_localities.begin(), point_localities.end()), point_localities.end());
  EXPECT_EQ(std::find(point_localities.begin(), point_localities.end(), 2 * page_size), point_localities.end());

  const size_t stride = 256;
  const std::vector<TlbSweepPoint> base_points = build_tlb_base_sweep_plan(stride, page_size, TlbSweepDensity::Low);
  const std::vector<size_t> base_localities = tlb_point_localities(base_points);
  ASSERT_EQ(base_localities.size(), 15u);

  const std::vector<TlbRefinementTarget> hardware_targets = {
      {8, "l1"},
      {12, "l2"},
  };
  const std::vector<TlbSweepPoint> refinement_points = build_tlb_refinement_plan(
      base_localities, hardware_targets, stride, page_size, base_localities.front(), base_localities.back());

  ASSERT_EQ(refinement_points.size(), 13u);
  for (const TlbSweepPoint& point : refinement_points) {
    EXPECT_EQ(std::find(base_localities.begin(), base_localities.end(), point.locality_bytes), base_localities.end());
  }
  EXPECT_EQ(
      std::find_if(refinement_points.begin(), refinement_points.end(),
                   [](const TlbSweepPoint& point) { return point.locality_bytes == 8 * Constants::BYTES_PER_MB; }),
      refinement_points.end());

  TlbSweepDensity parsed_density = TlbSweepDensity::Medium;
  EXPECT_TRUE(tlb_sweep_density_from_string("low", parsed_density));
  EXPECT_EQ(parsed_density, TlbSweepDensity::Low);
  EXPECT_TRUE(tlb_sweep_density_from_string("medium", parsed_density));
  EXPECT_EQ(parsed_density, TlbSweepDensity::Medium);
  EXPECT_TRUE(tlb_sweep_density_from_string("high", parsed_density));
  EXPECT_EQ(parsed_density, TlbSweepDensity::High);
  EXPECT_FALSE(tlb_sweep_density_from_string("ultra", parsed_density));

  // Medium density uses the 15-point base grid (High expands to 29 base points).
  const std::vector<TlbSweepPoint> medium_points =
      build_tlb_base_sweep_plan(stride, page_size, TlbSweepDensity::Medium);
  EXPECT_EQ(medium_points.size(), 15u);
  // Out-of-range boundary index or empty localities produce empty refinement points.
  EXPECT_TRUE(build_tlb_refinement_points({}, 0, page_size, 4 * page_size, page_size).empty());
  EXPECT_TRUE(build_tlb_refinement_points(localities, 99, page_size, 4 * page_size, page_size).empty());
}
