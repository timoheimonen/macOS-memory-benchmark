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
 * @file test_temp_paths.h
 * @brief Shared RAII temporary path helpers under unique /tmp locations
 * @date 2026
 */

#ifndef TEST_TEMP_PATHS_H
#define TEST_TEMP_PATHS_H

#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <string>

namespace TestTempPaths {

inline unsigned long next_sequence() noexcept {
  static std::atomic<unsigned long> sequence{0};
  return sequence.fetch_add(1, std::memory_order_relaxed);
}

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& stem) {
    path_ = std::filesystem::path("/tmp") /
            ("membenchmark_" + stem + "_" + std::to_string(::getpid()) + "_" +
             std::to_string(next_sequence()));
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
    std::filesystem::create_directories(path_);
  }

  ~ScopedTempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

class ScopedTempJsonFile {
 public:
  explicit ScopedTempJsonFile(const std::string& stem) {
    path_ = std::filesystem::path("/tmp") /
            ("membenchmark_" + stem + "_" + std::to_string(::getpid()) + "_" +
             std::to_string(next_sequence()) + ".json");
    cleanup();
  }

  ~ScopedTempJsonFile() { cleanup(); }

  ScopedTempJsonFile(const ScopedTempJsonFile&) = delete;
  ScopedTempJsonFile& operator=(const ScopedTempJsonFile&) = delete;

  const std::filesystem::path& path() const noexcept { return path_; }
  std::string string() const { return path_.string(); }

 private:
  void cleanup() const noexcept {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
    std::filesystem::remove(path_.string() + ".tmp", ignored);
  }

  std::filesystem::path path_;
};

}  // namespace TestTempPaths

#endif  // TEST_TEMP_PATHS_H
