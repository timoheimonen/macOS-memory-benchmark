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
/**
 * @file test_system_info.cpp
 * @brief Deterministic system/QoS tests plus Apple Silicon integration contracts
 */

#include <gtest/gtest.h>

#include <cerrno>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/config/constants.h"
#include "core/system/benchmark_qos.h"
#include "core/system/page_size.h"
#include "core/system/system_info.h"
#include "output/console/messages/messages_api.h"

namespace {

class FakeSystemInfoProvider final : public SystemInfoProvider {
 public:
  template <typename T>
  void set_sysctl_value(const std::string& key, const T& value) {
    const auto* begin = reinterpret_cast<const unsigned char*>(&value);
    sysctl_values_[key] = std::vector<unsigned char>(begin, begin + sizeof(value));
  }

  void set_sysctl_string(const std::string& key, const std::string& value) {
    std::vector<unsigned char> bytes(value.begin(), value.end());
    bytes.push_back('\0');
    sysctl_values_[key] = std::move(bytes);
  }

  void set_sysctl_raw_bytes(const std::string& key, std::vector<unsigned char> bytes) {
    sysctl_values_[key] = std::move(bytes);
  }

  void fail_size_query(const std::string& key) { size_query_failures_.insert(key); }

  void fail_data_query(const std::string& key) { data_query_failures_.insert(key); }

  int query_sysctl(const char* name, void* old_value, size_t* old_length) const override {
    const std::string key = name;
    if (old_length == nullptr || size_query_failures_.count(key) != 0) {
      last_error_number_ = ENOENT;
      return -1;
    }

    const auto value = sysctl_values_.find(key);
    if (value == sysctl_values_.end()) {
      last_error_number_ = ENOENT;
      return -1;
    }

    if (old_value == nullptr) {
      *old_length = value->second.size();
      return 0;
    }
    if (data_query_failures_.count(key) != 0) {
      last_error_number_ = EIO;
      return -1;
    }
    if (*old_length < value->second.size()) {
      last_error_number_ = ENOMEM;
      return -1;
    }

    std::memcpy(old_value, value->second.data(), value->second.size());
    *old_length = value->second.size();
    return 0;
  }

  unsigned int hardware_concurrency() const override { return hardware_concurrency_value; }

  SystemMemoryQueryResult query_available_memory() const override { return memory_result; }

  int last_error_number() const override { return last_error_number_; }

  unsigned int hardware_concurrency_value = 0;
  SystemMemoryQueryResult memory_result;

 private:
  std::map<std::string, std::vector<unsigned char>> sysctl_values_;
  std::set<std::string> size_query_failures_;
  std::set<std::string> data_query_failures_;
  mutable int last_error_number_ = ENOENT;
};

std::string expected_warning(const std::string& message) { return Messages::warning_prefix() + message; }

std::string expected_sysctl_error(const std::string& operation, const std::string& key, int error_number) {
  return Messages::error_prefix() + Messages::error_sysctlbyname_failed(operation, key) + ": " +
         std::strerror(error_number);
}

}  // namespace

TEST(BenchmarkQosTest, RequestPreservesResultAndHonorsWarningPolicy) {
  struct QosCase {
    int code;
    bool warn;
  };
  for (const QosCase& entry : {QosCase{0, true}, QosCase{17, true}, QosCase{23, false}}) {
    SCOPED_TRACE(entry.code);
    size_t setter_calls = 0;
    testing::internal::CaptureStderr();
    const MainThreadQosResult result = prepare_main_thread_benchmark_qos(
        [&]() {
          ++setter_calls;
          return entry.code;
        },
        entry.warn);
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(result.requested);
    EXPECT_EQ(result.applied, entry.code == 0);
    EXPECT_EQ(result.code, entry.code);
    EXPECT_EQ(setter_calls, 1U);
    EXPECT_EQ(output, entry.code != 0 && entry.warn
                          ? Messages::warning_prefix() + Messages::warning_qos_failed(entry.code) + "\n"
                          : "");
  }
}

TEST(SystemInfoTest, CoreQueriesUseTopologyValuesAndOrderedFallbacks) {
  {
    SCOPED_TRACE("valid-and-invalid-topology");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_value<int>("hw.perflevel0.logicalcpu_max", 6);
    provider.set_sysctl_value<int>("hw.perflevel1.logicalcpu_max", 4);
    EXPECT_EQ(get_performance_cores(provider), 6);
    EXPECT_EQ(get_efficiency_cores(provider), 4);
    EXPECT_EQ(get_total_logical_cores(provider), 10);

    FakeSystemInfoProvider invalid;
    invalid.set_sysctl_value<int>("hw.perflevel0.logicalcpu_max", 0);
    invalid.set_sysctl_value<int>("hw.perflevel1.logicalcpu_max", -1);
    EXPECT_EQ(get_performance_cores(invalid), 0);
    EXPECT_EQ(get_efficiency_cores(invalid), 0);
  }
  struct FallbackCase {
    const char* name;
    int logical_sysctl;
    unsigned int concurrency;
    int expected_total;
    bool expect_warning;
  };
  for (const FallbackCase& entry : {FallbackCase{"generic-sysctl", 12, 99, 12, false},
                                    FallbackCase{"hardware-concurrency", 0, 8, 8, false},
                                    FallbackCase{"exhausted", 0, 0, 1, true}}) {
    SCOPED_TRACE(entry.name);
    FakeSystemInfoProvider provider;
    if (entry.logical_sysctl > 0) provider.set_sysctl_value<int>("hw.logicalcpu_max", entry.logical_sysctl);
    provider.hardware_concurrency_value = entry.concurrency;
    testing::internal::CaptureStderr();
    EXPECT_EQ(get_total_logical_cores(provider), entry.expected_total);
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    if (entry.expect_warning) {
      EXPECT_NE(stderr_output.find(expected_warning(Messages::warning_core_count_detection_failed())),
                std::string::npos);
    } else {
      EXPECT_TRUE(stderr_output.empty()) << stderr_output;
    }
  }
  {
    SCOPED_TRACE("p-cores-only-with-zero-e-cores");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_value<int>("hw.perflevel0.logicalcpu_max", 8);
    provider.set_sysctl_value<int>("hw.perflevel1.logicalcpu_max", 0);
    EXPECT_EQ(get_total_logical_cores(provider), 8);
  }
  {
    SCOPED_TRACE("p-cores-ok-e-cores-missing-falls-back-to-logicalcpu");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_value<int>("hw.perflevel0.logicalcpu_max", 6);
    provider.set_sysctl_value<int>("hw.logicalcpu_max", 10);
    EXPECT_EQ(get_total_logical_cores(provider), 10);
  }
}

TEST(SystemInfoTest, StringQueriesReturnValuesAndReportFailures) {
  {
    SCOPED_TRACE("complete-values");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_string("machdep.cpu.brand_string", "Apple M4 Pro");
    provider.set_sysctl_string("kern.osproductversion", "15.5.1");
    EXPECT_EQ(get_processor_name(provider), "Apple M4 Pro");
    EXPECT_EQ(get_macos_version(provider), "15.5.1");
  }
  {
    SCOPED_TRACE("empty-and-non-nul-terminated-strings");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_raw_bytes("machdep.cpu.brand_string", {});
    const std::string raw_ver = "26.0";
    provider.set_sysctl_raw_bytes(
        "kern.osproductversion",
        std::vector<unsigned char>(raw_ver.begin(), raw_ver.end()));
    EXPECT_TRUE(get_processor_name(provider).empty());
    EXPECT_EQ(get_macos_version(provider), "26.0");
  }

  struct FailureCase {
    const char* key;
    bool processor_name;
    bool data_failure;
  };
  const FailureCase cases[] = {
      {"machdep.cpu.brand_string", true, false},
      {"machdep.cpu.brand_string", true, true},
      {"kern.osproductversion", false, false},
      {"kern.osproductversion", false, true},
  };

  for (const FailureCase& test_case : cases) {
    SCOPED_TRACE(test_case.key);
    SCOPED_TRACE(test_case.data_failure ? "data" : "size");
    FakeSystemInfoProvider provider;
    if (test_case.data_failure) {
      provider.set_sysctl_string(test_case.key, "unused");
      provider.fail_data_query(test_case.key);
    } else {
      provider.fail_size_query(test_case.key);
    }

    testing::internal::CaptureStderr();
    const std::string value = test_case.processor_name ? get_processor_name(provider) : get_macos_version(provider);
    const std::string stderr_output = testing::internal::GetCapturedStderr();

    EXPECT_TRUE(value.empty());
    const int error_number = test_case.data_failure ? EIO : ENOENT;
    EXPECT_NE(stderr_output.find(
                  expected_sysctl_error(test_case.data_failure ? "get data" : "get size", test_case.key, error_number)),
              std::string::npos);
  }
}

TEST(SystemInfoTest, CacheQueriesUseDetectedValuesAndCentralizedFallbacks) {
  {
    SCOPED_TRACE("detected-values");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_value<size_t>("hw.perflevel0.l1dcachesize", 192 * 1024);
    provider.set_sysctl_value<size_t>("hw.perflevel0.l2cachesize", 24 * 1024 * 1024);
    EXPECT_EQ(get_l1_cache_size(provider), static_cast<size_t>(192 * 1024));
    EXPECT_EQ(get_l2_cache_size(provider), static_cast<size_t>(24 * 1024 * 1024));
  }
  {
    SCOPED_TRACE("l1-zero-value-falls-back");
    FakeSystemInfoProvider provider;
    provider.set_sysctl_value<size_t>("hw.perflevel0.l1dcachesize", 0);
    provider.set_sysctl_value<size_t>("hw.perflevel0.l2cachesize", 0);
    provider.set_sysctl_string("machdep.cpu.brand_string", "Apple M4");
    testing::internal::CaptureStderr();
    EXPECT_EQ(get_l1_cache_size(provider), Constants::L1_CACHE_FALLBACK_SIZE_BYTES);
    EXPECT_EQ(get_l2_cache_size(provider), Constants::L2_CACHE_M2_M3_M4_M5_FALLBACK_SIZE_BYTES);
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    EXPECT_NE(stderr_output.find(expected_warning(Messages::warning_l1_cache_size_detection_failed())),
              std::string::npos);
    EXPECT_NE(stderr_output.find(expected_warning(Messages::warning_l2_cache_size_detection_failed_m2_m3_m4_m5())),
              std::string::npos);
  }
  {
    SCOPED_TRACE("l1-fallback");
    FakeSystemInfoProvider provider;
    testing::internal::CaptureStderr();
    EXPECT_EQ(get_l1_cache_size(provider), Constants::L1_CACHE_FALLBACK_SIZE_BYTES);
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    EXPECT_NE(stderr_output.find(expected_warning(Messages::warning_l1_cache_size_detection_failed())),
              std::string::npos);
  }

  struct FallbackCase {
    const char* processor_name;
    size_t expected_size;
    std::string expected_message;
  };
  const FallbackCase cases[] = {
      {"Apple M1 Max", Constants::L2_CACHE_M1_FALLBACK_SIZE_BYTES,
       Messages::warning_l2_cache_size_detection_failed_m1()},
      {"Apple M2 Pro", Constants::L2_CACHE_M2_M3_M4_M5_FALLBACK_SIZE_BYTES,
       Messages::warning_l2_cache_size_detection_failed_m2_m3_m4_m5()},
      {"Apple M3 Max", Constants::L2_CACHE_M2_M3_M4_M5_FALLBACK_SIZE_BYTES,
       Messages::warning_l2_cache_size_detection_failed_m2_m3_m4_m5()},
      {"Apple M4", Constants::L2_CACHE_M2_M3_M4_M5_FALLBACK_SIZE_BYTES,
       Messages::warning_l2_cache_size_detection_failed_m2_m3_m4_m5()},
      {"Apple M5", Constants::L2_CACHE_M2_M3_M4_M5_FALLBACK_SIZE_BYTES,
       Messages::warning_l2_cache_size_detection_failed_m2_m3_m4_m5()},
      {"Apple Future", Constants::L2_CACHE_GENERIC_FALLBACK_SIZE_BYTES,
       Messages::warning_l2_cache_size_detection_failed_generic()},
  };

  for (const FallbackCase& test_case : cases) {
    SCOPED_TRACE(test_case.processor_name);
    FakeSystemInfoProvider provider;
    provider.set_sysctl_string("machdep.cpu.brand_string", test_case.processor_name);

    testing::internal::CaptureStderr();
    EXPECT_EQ(get_l2_cache_size(provider), test_case.expected_size);
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    EXPECT_NE(stderr_output.find(expected_warning(test_case.expected_message)), std::string::npos);
  }
}

TEST(SystemInfoTest, AvailableMemoryUsesProviderBytesAndReportsFailures) {
  {
    SCOPED_TRACE("success");
    FakeSystemInfoProvider provider;
    provider.memory_result = {
        SystemMemoryQueryStatus::Success,
        17 * static_cast<uint64_t>(Constants::BYTES_PER_MB) + 123,
        {},
    };
    EXPECT_EQ(get_available_memory_mb(provider), 17UL);
  }

  struct FailureCase {
    SystemMemoryQueryStatus status;
    const char* details;
    std::string expected_message;
  };
  const FailureCase cases[] = {
      {SystemMemoryQueryStatus::HostPortUnavailable, "", Messages::warning_mach_host_self_failed()},
      {SystemMemoryQueryStatus::PageSizeFailed, "page failure",
       Messages::warning_host_page_size_failed("page failure")},
      {SystemMemoryQueryStatus::StatisticsFailed, "statistics failure",
       Messages::warning_host_statistics64_failed("statistics failure")},
  };

  for (const FailureCase& test_case : cases) {
    SCOPED_TRACE(static_cast<int>(test_case.status));
    FakeSystemInfoProvider provider;
    provider.memory_result = {test_case.status, 0, test_case.details};

    testing::internal::CaptureStderr();
    EXPECT_EQ(get_available_memory_mb(provider), 0UL);
    const std::string stderr_output = testing::internal::GetCapturedStderr();
    EXPECT_NE(stderr_output.find(expected_warning(test_case.expected_message)), std::string::npos);
  }
}

TEST(SystemInfoIntegrationTest, DefaultProviderSmokeIntegration) {
  const int performance_cores = get_performance_cores();
  const int efficiency_cores = get_efficiency_cores();
  const int total_cores = get_total_logical_cores();

  EXPECT_GT(performance_cores, 0);
  EXPECT_GE(efficiency_cores, 0);
  EXPECT_GT(total_cores, 0);
  EXPECT_GE(total_cores, performance_cores);
  EXPECT_LE(performance_cores + efficiency_cores, total_cores * 2)
      << "performance=" << performance_cores << " efficiency=" << efficiency_cores << " total=" << total_cores;

  const std::string processor_name = get_processor_name();
  EXPECT_FALSE(processor_name.empty());
  EXPECT_NE(processor_name.find("Apple"), std::string::npos) << "Processor name was: " << processor_name;

  const std::string version = get_macos_version();
  EXPECT_FALSE(version.empty());
  EXPECT_NE(version.find('.'), std::string::npos) << "macOS version was: " << version;

  EXPECT_GT(get_l1_cache_size(), 0u);
  EXPECT_GT(get_l2_cache_size(), 0u);
  EXPECT_GT(get_available_memory_mb(), 0UL);
  const size_t page_size = get_system_page_size_bytes();
  EXPECT_GE(page_size, 4096u);
  EXPECT_EQ(page_size & (page_size - 1), 0u);
  const MainThreadQosResult qos = prepare_main_thread_benchmark_qos();
  EXPECT_TRUE(qos.requested);
}
