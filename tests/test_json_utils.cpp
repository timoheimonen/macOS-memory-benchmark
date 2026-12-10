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
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "output/console/messages/messages_api.h"
#include "output/json/json_output/json_output_api.h"
#include "test_temp_paths.h"
#include "utils/json_utils.h"

namespace {

using TestTempPaths::ScopedTempDir;

struct ScopedDirectoryMode {
  std::filesystem::path path;
  explicit ScopedDirectoryMode(const std::filesystem::path& p, mode_t mode) : path(p) {
    ::chmod(path.c_str(), mode);
  }
  ~ScopedDirectoryMode() { ::chmod(path.c_str(), 0755); }
};

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream output(path, std::ios::out | std::ios::trunc);
  ASSERT_TRUE(output.is_open());
  output << text;
  ASSERT_TRUE(output.good());
}

nlohmann::json read_json(const std::filesystem::path& path) {
  std::ifstream input(path);
  nlohmann::json parsed;
  input >> parsed;
  return parsed;
}

}  // namespace

TEST(JsonFileWriterTest, CreatesParentsAtomicallyReplacesAndAnnouncesOnlyWhenRequested) {
  ScopedTempDir temporary("writer_replace");
  const std::filesystem::path target = temporary.path() / "nested" / "result.json";

  testing::internal::CaptureStdout();
  const int first_result = write_json_to_file(target, {{"generation", 1}}, false);
  const std::string first_output = testing::internal::GetCapturedStdout();
  ASSERT_EQ(first_result, EXIT_SUCCESS);
  EXPECT_TRUE(first_output.empty());
  EXPECT_EQ(read_json(target)["generation"], 1);
  EXPECT_FALSE(std::filesystem::exists(target.string() + ".tmp"));

  testing::internal::CaptureStdout();
  const int second_result = write_json_to_file(target, {{"generation", 2}}, true);
  const std::string second_output = testing::internal::GetCapturedStdout();
  ASSERT_EQ(second_result, EXIT_SUCCESS);
  EXPECT_EQ(second_output, Messages::msg_results_saved_to(target.string()) + "\n");
  EXPECT_EQ(read_json(target)["generation"], 2);
  EXPECT_FALSE(std::filesystem::exists(target.string() + ".tmp"));
}

TEST(JsonFileWriterTest, WriteFailuresCleanTemporaryFilesPreserveDestinationAndStayContained) {
  {
    SCOPED_TRACE("failed temporary open cleans stale temp path");
    ScopedTempDir temporary("writer_open_failure");
    const std::filesystem::path target = temporary.path() / "result.json";
    const std::filesystem::path stale_temp = target.string() + ".tmp";
    ASSERT_TRUE(std::filesystem::create_directory(stale_temp));

    testing::internal::CaptureStderr();
    EXPECT_EQ(write_json_to_file(target, {{"ok", true}}, false), EXIT_FAILURE);
    const std::string error = testing::internal::GetCapturedStderr();

    const std::string expected_reason = "Failed to open temporary file: " + std::string(std::strerror(EISDIR));
    EXPECT_EQ(error, Messages::error_prefix() +
                         Messages::error_file_write_failed(stale_temp.string(), expected_reason) + "\n");
    EXPECT_FALSE(std::filesystem::exists(stale_temp));
    EXPECT_FALSE(std::filesystem::exists(target));
  }

  {
    SCOPED_TRACE("rename failure preserves destination and cleans temporary file");
    ScopedTempDir temporary("writer_rename_failure");
    const std::filesystem::path target = temporary.path() / "result.json";
    ASSERT_TRUE(std::filesystem::create_directory(target));
    write_text(target / "keep", "sentinel");

    testing::internal::CaptureStderr();
    EXPECT_EQ(write_json_to_file(target, {{"ok", true}}, false), EXIT_FAILURE);
    const std::string error = testing::internal::GetCapturedStderr();

    EXPECT_NE(error.find(Messages::error_prefix() + "Failed to write file \"" + target.string() +
                         "\": Failed to rename temporary file: "),
              std::string::npos);
    EXPECT_TRUE(std::filesystem::is_directory(target));
    EXPECT_TRUE(std::filesystem::exists(target / "keep"));
    EXPECT_FALSE(std::filesystem::exists(target.string() + ".tmp"));
  }

  {
    SCOPED_TRACE("serialization exception cleans temporary file and stays contained");
    ScopedTempDir temporary("writer_invalid_utf8");
    const std::filesystem::path target = temporary.path() / "invalid.json";
    nlohmann::ordered_json bad_payload;
    bad_payload["bad"] = std::string(1, static_cast<char>(0xff));
    testing::internal::CaptureStderr();
    int bad_result = EXIT_SUCCESS;
    EXPECT_NO_THROW(bad_result = write_json_to_file(target, bad_payload, false));
    const std::string bad_error = testing::internal::GetCapturedStderr();
    EXPECT_EQ(bad_result, EXIT_FAILURE);
    EXPECT_FALSE(std::filesystem::exists(target));
    EXPECT_FALSE(std::filesystem::exists(target.string() + ".tmp"));
    EXPECT_NE(bad_error.find(Messages::error_prefix()), std::string::npos);
  }

  if (::geteuid() != 0) {
    SCOPED_TRACE("permission denied on read-only directory");
    ScopedTempDir temporary("writer_readonly");
    const std::filesystem::path readonly_dir = temporary.path() / "ro";
    ASSERT_TRUE(std::filesystem::create_directory(readonly_dir));
    ScopedDirectoryMode ro_guard(readonly_dir, 0555);

    testing::internal::CaptureStderr();
    EXPECT_EQ(write_json_to_file(readonly_dir / "nested" / "out.json", {{"ok", true}}, false), EXIT_FAILURE);
    const std::string dir_err = testing::internal::GetCapturedStderr();
    EXPECT_NE(dir_err.find("Permission denied"), std::string::npos);

    testing::internal::CaptureStderr();
    EXPECT_EQ(write_json_to_file(readonly_dir / "direct.json", {{"ok", true}}, false), EXIT_FAILURE);
    const std::string open_err = testing::internal::GetCapturedStderr();
    EXPECT_NE(open_err.find(Messages::error_file_permission_denied((readonly_dir / "direct.json").string())),
              std::string::npos);
  }

  SCOPED_TRACE("parent path filesystem error cannot escape boundary");
  const std::filesystem::path target = std::filesystem::path("/tmp") / std::string(5000, 'x') / "result.json";

  testing::internal::CaptureStderr();
  int result = EXIT_SUCCESS;
  EXPECT_NO_THROW(result = write_json_to_file(target, {{"ok", true}}, false));
  const std::string error = testing::internal::GetCapturedStderr();

  EXPECT_EQ(result, EXIT_FAILURE);
  EXPECT_NE(error.find(Messages::error_prefix()), std::string::npos);
  EXPECT_NE(error.find("Failed to write file"), std::string::npos);
}

TEST(JsonUtilsTest, UtcTimestampFormatsFixedTimeIndependentOfLocalTimezone) {
  const auto fixed_time = std::chrono::system_clock::from_time_t(1577934245);

  EXPECT_EQ(build_utc_timestamp(fixed_time), "2020-01-02T03:04:05Z");
}

TEST(JsonUtilsTest, StatisticsSerializeFieldsNullCvAndEmptyPopulation) {
  EXPECT_TRUE(calculate_json_statistics({}).is_null());

  const nlohmann::json multi = calculate_json_statistics({10.0, 20.0, 30.0, 40.0});
  EXPECT_DOUBLE_EQ(multi["average"], 25.0);
  EXPECT_DOUBLE_EQ(multi["min"], 10.0);
  EXPECT_DOUBLE_EQ(multi["max"], 40.0);
  EXPECT_DOUBLE_EQ(multi["median"], 25.0);
  EXPECT_DOUBLE_EQ(multi["p90"], 37.0);
  EXPECT_DOUBLE_EQ(multi["p95"], 38.5);
  EXPECT_NEAR(multi["p99"].get<double>(), 39.7, 1e-12);
  EXPECT_NEAR(multi["stddev"].get<double>(), 12.909944487358056, 1e-12);
  EXPECT_NEAR(multi["coefficient_of_variation_pct"].get<double>(), 51.63977794943222, 1e-12);
  EXPECT_DOUBLE_EQ(multi["median_absolute_deviation"], 10.0);

  const nlohmann::json zero_single = calculate_json_statistics({0.0});
  EXPECT_DOUBLE_EQ(zero_single["median"], 0.0);
  EXPECT_TRUE(zero_single["coefficient_of_variation_pct"].is_null());
}
