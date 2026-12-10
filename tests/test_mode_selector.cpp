// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

#include <gtest/gtest.h>

#include <unistd.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "core/config/constants.h"
#include "core/config/mode_selector.h"
#include "core/config/version.h"
#include "output/console/messages/messages_api.h"

namespace {

struct ModeCase {
  PrimaryBenchmarkMode mode;
  const char* short_option;
  const char* long_option;
};

constexpr std::array<ModeCase, 7> kModeCases{{
    {PrimaryBenchmarkMode::CpuBandwidth, "-B", "--cpu-bandwidth"},
    {PrimaryBenchmarkMode::CpuLatency, "-L", "--cpu-latency"},
    {PrimaryBenchmarkMode::Patterns, "-P", "--patterns"},
    {PrimaryBenchmarkMode::AnalyzeTlb, "-T", "--analyze-tlb"},
    {PrimaryBenchmarkMode::AnalyzeCoreToCore, "-C", "--analyze-core2core"},
    {PrimaryBenchmarkMode::GpuBandwidth, "-G", "--gpu-bandwidth"},
    {PrimaryBenchmarkMode::LlmMemory, "-M", "--llm-memory"},
}};

PrimaryModeSelection select(const std::vector<std::string>& arguments) {
  std::vector<std::string> storage = arguments;
  std::vector<char*> argv;
  argv.reserve(storage.size());
  for (std::string& argument : storage) {
    argv.push_back(argument.data());
  }
  return select_primary_benchmark_mode(static_cast<int>(argv.size()),
                                       argv.data());
}

struct CapturedNoModeInvocation {
  int exit_code = -1;
  std::string stdout_output;
  std::string stderr_output;
};

CapturedNoModeInvocation invoke_no_primary_mode(const std::vector<std::string>& arguments) {
  std::vector<std::string> storage = arguments;
  std::vector<char*> argv;
  argv.reserve(storage.size());
  for (std::string& argument : storage) {
    argv.push_back(argument.data());
  }

  CapturedNoModeInvocation result;
  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  result.exit_code = handle_no_primary_mode_invocation(static_cast<int>(argv.size()), argv.data());
  result.stdout_output = testing::internal::GetCapturedStdout();
  result.stderr_output = testing::internal::GetCapturedStderr();
  return result;
}

}  // namespace

TEST(ModeSelectorTest, EveryPrimaryModeSpellingIsOpaqueAfterEitherOutputOption) {
  for (const ModeCase& mode_case : kModeCases) {
    for (const char* mode_option : {mode_case.short_option, mode_case.long_option}) {
      for (const char* output_option : {"-o", "--output"}) {
        SCOPED_TRACE(std::string(output_option) + " " + mode_option);
        const PrimaryModeSelection selection = select({"program", output_option, mode_option});
        EXPECT_EQ(selection.mode, PrimaryBenchmarkMode::None);
        EXPECT_TRUE(selection.selected_options.empty());
      }
    }
  }
}

TEST(ModeSelectorTest, OutputMayAppearBeforeOrAfterTheActualSelectedMode) {
  for (size_t mode_index = 0; mode_index < kModeCases.size(); ++mode_index) {
    const ModeCase& actual_mode = kModeCases[mode_index];
    const ModeCase& output_value =
        kModeCases[(mode_index + 1) % kModeCases.size()];
    SCOPED_TRACE(actual_mode.long_option);

    const PrimaryModeSelection output_first =
        select({"program", "--output", output_value.short_option,
                actual_mode.long_option});
    const PrimaryModeSelection mode_first =
        select({"program", actual_mode.long_option, "-o",
                output_value.short_option});

    EXPECT_EQ(output_first.mode, actual_mode.mode);
    EXPECT_EQ(mode_first.mode, actual_mode.mode);
    ASSERT_EQ(output_first.selected_options.size(), 1u);
    ASSERT_EQ(mode_first.selected_options.size(), 1u);
    EXPECT_EQ(output_first.selected_options.front(), actual_mode.long_option);
    EXPECT_EQ(mode_first.selected_options.front(), actual_mode.long_option);
  }
}

TEST(ModeSelectorTest, DistinctModesConflictIndependentOfArgvOrder) {
  for (size_t first_index = 0; first_index < kModeCases.size();
       ++first_index) {
    for (size_t second_index = first_index + 1;
         second_index < kModeCases.size(); ++second_index) {
      const ModeCase& first = kModeCases[first_index];
      const ModeCase& second = kModeCases[second_index];
      for (bool reverse : {false, true}) {
        const ModeCase& argv_first = reverse ? second : first;
        const ModeCase& argv_second = reverse ? first : second;
        SCOPED_TRACE(std::string(argv_first.long_option) + " " +
                     argv_second.long_option);
        const PrimaryModeSelection selection =
            select({"program", argv_first.short_option,
                    argv_second.long_option});

        EXPECT_EQ(selection.mode, PrimaryBenchmarkMode::Conflict);
        ASSERT_EQ(selection.selected_options.size(), 2u);
        EXPECT_EQ(selection.selected_options[0], argv_first.long_option);
        EXPECT_EQ(selection.selected_options[1], argv_second.long_option);
      }
    }
  }
}

TEST(ModeSelectorTest, RepeatedOneModeRemainsOwnedByItsParser) {
  for (const ModeCase& mode_case : kModeCases) {
    SCOPED_TRACE(mode_case.long_option);
    const PrimaryModeSelection selection =
        select({"program", mode_case.short_option, mode_case.long_option});

    EXPECT_EQ(selection.mode, mode_case.mode);
    ASSERT_EQ(selection.selected_options.size(), 1u);
    EXPECT_EQ(selection.selected_options.front(), mode_case.long_option);
  }
}

TEST(ModeSelectorTest, MissingOutputValueRemainsOwnedByTheParser) {
  for (const char* output_option : {"-o", "--output"}) {
    SCOPED_TRACE(output_option);
    const PrimaryModeSelection no_selected_mode =
        select({"program", output_option});
    const PrimaryModeSelection selected_mode =
        select({"program", "--cpu-bandwidth", output_option});

    EXPECT_EQ(no_selected_mode.mode, PrimaryBenchmarkMode::None);
    EXPECT_TRUE(no_selected_mode.selected_options.empty());
    EXPECT_EQ(selected_mode.mode, PrimaryBenchmarkMode::CpuBandwidth);
    ASSERT_EQ(selected_mode.selected_options.size(), 1u);
    EXPECT_EQ(selected_mode.selected_options.front(), "--cpu-bandwidth");
  }
}

TEST(ModeSelectorTest, KnownValueOptionsSkipFlagShapedValuesWithoutModeConflict) {
  const PrimaryModeSelection buffer_size_value =
      select({"program", "--cpu-bandwidth", "--buffer-size", "-G"});
  EXPECT_EQ(buffer_size_value.mode, PrimaryBenchmarkMode::CpuBandwidth);
  ASSERT_EQ(buffer_size_value.selected_options.size(), 1u);
  EXPECT_EQ(buffer_size_value.selected_options.front(), "--cpu-bandwidth");

  const PrimaryModeSelection sweep_value =
      select({"program", "--cpu-latency", "--sweep", "-T"});
  EXPECT_EQ(sweep_value.mode, PrimaryBenchmarkMode::CpuLatency);
  ASSERT_EQ(sweep_value.selected_options.size(), 1u);
  EXPECT_EQ(sweep_value.selected_options.front(), "--cpu-latency");

  const PrimaryModeSelection llm_value =
      select({"program", "--llm-memory", "--layers", "-B", "--output", "-C"});
  EXPECT_EQ(llm_value.mode, PrimaryBenchmarkMode::LlmMemory);
  ASSERT_EQ(llm_value.selected_options.size(), 1u);
  EXPECT_EQ(llm_value.selected_options.front(), "--llm-memory");

  const PrimaryModeSelection inline_output =
      select({"program", "--output=-G", "--cpu-bandwidth"});
  EXPECT_EQ(inline_output.mode, PrimaryBenchmarkMode::CpuBandwidth);
  ASSERT_EQ(inline_output.selected_options.size(), 1u);
  EXPECT_EQ(inline_output.selected_options.front(), "--cpu-bandwidth");

  const PrimaryModeSelection inline_output_only =
      select({"program", "--output=-G"});
  EXPECT_EQ(inline_output_only.mode, PrimaryBenchmarkMode::None);
  EXPECT_TRUE(inline_output_only.selected_options.empty());
}

TEST(ModeSelectorTest, LongModeWithInlineValueRoutesToOwningMode) {
  for (const ModeCase& mode_case : kModeCases) {
    SCOPED_TRACE(mode_case.long_option);
    const PrimaryModeSelection selection =
        select({"program", std::string(mode_case.long_option) + "=1"});
    EXPECT_EQ(selection.mode, mode_case.mode);
    ASSERT_EQ(selection.selected_options.size(), 1u);
    EXPECT_EQ(selection.selected_options.front(), mode_case.long_option);
  }

  const PrimaryModeSelection short_inline = select({"program", "-G=1"});
  EXPECT_EQ(short_inline.mode, PrimaryBenchmarkMode::None);
  EXPECT_TRUE(short_inline.selected_options.empty());
}

TEST(ModeSelectorTest, HandlesEmptyAndNullArgvSafely) {
  const PrimaryModeSelection zero_argc = select_primary_benchmark_mode(0, nullptr);
  EXPECT_EQ(zero_argc.mode, PrimaryBenchmarkMode::None);
  EXPECT_TRUE(zero_argc.selected_options.empty());

  const PrimaryModeSelection negative_argc = select_primary_benchmark_mode(-2, nullptr);
  EXPECT_EQ(negative_argc.mode, PrimaryBenchmarkMode::None);
  EXPECT_TRUE(negative_argc.selected_options.empty());

  const PrimaryModeSelection null_argv = select_primary_benchmark_mode(3, nullptr);
  EXPECT_EQ(null_argv.mode, PrimaryBenchmarkMode::None);
  EXPECT_TRUE(null_argv.selected_options.empty());

  std::string prog = "program";
  std::string mode = "--gpu-bandwidth";
  char* argv_with_null[] = {prog.data(), nullptr, mode.data()};
  const PrimaryModeSelection with_null_slot = select_primary_benchmark_mode(3, argv_with_null);
  EXPECT_EQ(with_null_slot.mode, PrimaryBenchmarkMode::GpuBandwidth);
  ASSERT_EQ(with_null_slot.selected_options.size(), 1u);
  EXPECT_EQ(with_null_slot.selected_options.front(), "--gpu-bandwidth");
}

TEST(ModeSelectorTest, NoPrimaryModeBareInvocationPrintsHelpToStdout) {
  const CapturedNoModeInvocation bare = invoke_no_primary_mode({"./memory_benchmark"});
  EXPECT_EQ(bare.exit_code, EXIT_SUCCESS);
  EXPECT_NE(bare.stdout_output.find(Messages::usage_header(SOFTVERSION)), std::string::npos);
  EXPECT_NE(bare.stdout_output.find(Messages::usage_options("./memory_benchmark")), std::string::npos);
  EXPECT_TRUE(bare.stderr_output.empty());

  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int zero_exit = handle_no_primary_mode_invocation(0, nullptr);
  const std::string zero_stdout = testing::internal::GetCapturedStdout();
  const std::string zero_stderr = testing::internal::GetCapturedStderr();
  EXPECT_EQ(zero_exit, EXIT_SUCCESS);
  EXPECT_NE(zero_stdout.find(Messages::usage_options("memory_benchmark")), std::string::npos);
  EXPECT_TRUE(zero_stderr.empty());

  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int one_null_exit = handle_no_primary_mode_invocation(1, nullptr);
  const std::string one_null_stdout = testing::internal::GetCapturedStdout();
  const std::string one_null_stderr = testing::internal::GetCapturedStderr();
  EXPECT_EQ(one_null_exit, EXIT_SUCCESS);
  EXPECT_NE(one_null_stdout.find(Messages::usage_options("memory_benchmark")), std::string::npos);
  EXPECT_TRUE(one_null_stderr.empty());
}

TEST(ModeSelectorTest, NoPrimaryModeValidModifiersWithHelpPrintHelpWithoutCreatingFiles) {
  const std::filesystem::path unique_tmp_path =
      std::filesystem::path("/tmp") /
      ("membenchmark_mode_selector_help_" + std::to_string(static_cast<long>(getpid())) + ".json");
  std::error_code ec;
  std::filesystem::remove(unique_tmp_path, ec);

  const unsigned long llong_max_plus_one =
      static_cast<unsigned long>(std::numeric_limits<long long>::max()) + 1UL;
  const unsigned long ulong_max = std::numeric_limits<unsigned long>::max();
  const std::string llong_max_plus_one_str = std::to_string(llong_max_plus_one);
  const std::string ulong_max_str = std::to_string(ulong_max);

  const std::vector<std::vector<std::string>> help_cases = {
      {"./memory_benchmark", "--help"},
      {"./memory_benchmark", "-h"},
      {"./memory_benchmark", "--output", "-", "--help"},
      {"./memory_benchmark", "--output=-", "--help"},
      {"./memory_benchmark", "--buffer-size", "512", "--help"},
      {"./memory_benchmark", "--buffer-size", "0", "--help"},
      {"./memory_benchmark", "--buffer-size", llong_max_plus_one_str, "--help"},
      {"./memory_benchmark", "--buffer-size=" + ulong_max_str, "--help"},
      {"./memory_benchmark", "--cache-size", "0", "--help"},
      {"./memory_benchmark", "--latency-tlb-locality-kb", "0", "--help"},
      {"./memory_benchmark", "--seed", "42", "--help"},
      {"./memory_benchmark", "--buffer-size=512", "--seed=99", "--output=", "--help"},
      {"./memory_benchmark", "-b", "1024", "-i", "500", "-r", "3", "-t", "1", "-k", "0", "-n", "10", "-s", "64", "-m",
       "same-random-in-box", "-l", "16", "-u", "-X", "4", "--help"},
      {"./memory_benchmark", "--sweep", "buffer-size=128,256", "--help"},
      {"./memory_benchmark", "--sweep", "buffer-size=" + llong_max_plus_one_str + "," + ulong_max_str, "--help"},
      {"./memory_benchmark", "--sweep", "latency-chain-mode=auto,random-box", "--help"},
      {"./memory_benchmark", "--sweep", "tlb-density=low,high", "--help"},
      {"./memory_benchmark", "--output", unique_tmp_path.string(), "--help"},
  };

  for (const std::vector<std::string>& args : help_cases) {
    SCOPED_TRACE(testing::PrintToString(args));
    const CapturedNoModeInvocation result = invoke_no_primary_mode(args);
    EXPECT_EQ(result.exit_code, EXIT_SUCCESS);
    EXPECT_NE(result.stdout_output.find(Messages::usage_header(SOFTVERSION)), std::string::npos);
    EXPECT_NE(result.stdout_output.find(Messages::usage_options("./memory_benchmark")), std::string::npos);
    EXPECT_TRUE(result.stderr_output.empty());
  }

  EXPECT_FALSE(std::filesystem::exists(unique_tmp_path, ec));
  std::filesystem::remove(unique_tmp_path, ec);
}

TEST(ModeSelectorTest, NoPrimaryModeInvalidModifierWithHelpFailsBeforeHelp) {
  struct InvalidHelpCase {
    std::vector<std::string> args;
    std::string expected_error;
  };
  const long long max_locality_kb =
      static_cast<long long>(std::numeric_limits<size_t>::max() / Constants::BYTES_PER_KB);
  const unsigned long ulong_max = std::numeric_limits<unsigned long>::max();
  const std::vector<InvalidHelpCase> cases = {
      {{"./memory_benchmark", "--buffer-size", "bad", "--help"},
       Messages::error_invalid_value("--buffer-size", "bad", Messages::reason_signed_integer_invalid())},
      {{"./memory_benchmark", "--buffer-size", "18446744073709551616", "--help"},
       Messages::error_invalid_value("--buffer-size", "18446744073709551616",
                                     Messages::reason_unsigned_integer_out_of_range())},
      {{"./memory_benchmark", "--buffer-size", "-1", "--help"},
       Messages::error_invalid_value("--buffer-size", "-1", Messages::error_buffersize_invalid(-1, ulong_max))},
      {{"./memory_benchmark", "--help", "--cache-size", "bad"},
       Messages::error_invalid_value("--cache-size", "bad", Messages::reason_signed_integer_invalid())},
      {{"./memory_benchmark", "--help", "--iterations", "bad"},
       Messages::error_invalid_value("--iterations", "bad", Messages::reason_signed_integer_invalid())},
      {{"./memory_benchmark", "--cache-size", "8", "--help"},
       Messages::error_invalid_value(
           "--cache-size", "8",
           Messages::error_cache_size_invalid(Constants::MIN_CACHE_SIZE_KB, Constants::MAX_CACHE_SIZE_KB,
                                              Constants::MAX_CACHE_SIZE_KB / 1024))},
      {{"./memory_benchmark", "--cache-size", "1100000", "--help"},
       Messages::error_invalid_value(
           "--cache-size", "1100000",
           Messages::error_cache_size_invalid(Constants::MIN_CACHE_SIZE_KB, Constants::MAX_CACHE_SIZE_KB,
                                              Constants::MAX_CACHE_SIZE_KB / 1024))},
      {{"./memory_benchmark", "--iterations", "0", "--help"},
       Messages::error_invalid_value("--iterations", "0",
                                     Messages::error_iterations_invalid(0, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--iterations", "2147483648", "--help"},
       Messages::error_invalid_value("--iterations", "2147483648",
                                     Messages::error_iterations_invalid(2147483648LL, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "-r", "0", "--help"},
       Messages::error_invalid_value("-r", "0",
                                     Messages::error_count_invalid(0, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--count", "-1", "--help"},
       Messages::error_invalid_value("--count", "-1",
                                     Messages::error_count_invalid(-1, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--count", "2147483648", "--help"},
       Messages::error_invalid_value("--count", "2147483648",
                                     Messages::error_count_invalid(2147483648LL, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--count", "abc", "--help"},
       Messages::error_invalid_value("--count", "abc", Messages::reason_signed_integer_invalid())},
      {{"./memory_benchmark", "--cache-size", "-1", "--help"},
       Messages::error_invalid_value(
           "--cache-size", "-1",
           Messages::error_cache_size_invalid(Constants::MIN_CACHE_SIZE_KB, Constants::MAX_CACHE_SIZE_KB,
                                              Constants::MAX_CACHE_SIZE_KB / 1024))},
      {{"./memory_benchmark", "--latency-stride-bytes", "0", "--help"},
       Messages::error_invalid_value("--latency-stride-bytes", "0",
                                     Messages::error_latency_stride_invalid(0, 1, std::numeric_limits<long long>::max()))},
      {{"./memory_benchmark", "--latency-chain-mode", "unknown-mode", "--help"},
       Messages::error_invalid_value("--latency-chain-mode", "unknown-mode",
                                     Messages::error_latency_chain_mode_invalid())},
      {{"./memory_benchmark", "--latency-tlb-locality-kb", "-1", "--help"},
       Messages::error_invalid_value("--latency-tlb-locality-kb", "-1",
                                     Messages::error_latency_tlb_locality_invalid(-1, max_locality_kb))},
      {{"./memory_benchmark", "--latency-tlb-locality-kb", "9223372036854775808", "--help"},
       Messages::error_invalid_value("--latency-tlb-locality-kb", "9223372036854775808",
                                     Messages::reason_signed_integer_out_of_range())},
      {{"./memory_benchmark", "--threads", "0", "--help"},
       Messages::error_invalid_value("--threads", "0",
                                     Messages::error_threads_invalid(0, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--threads", "2147483648", "--help"},
       Messages::error_invalid_value("--threads", "2147483648",
                                     Messages::error_threads_invalid(2147483648LL, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--latency-samples", "0", "--help"},
       Messages::error_invalid_value("--latency-samples", "0",
                                     Messages::error_latency_samples_invalid(0, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--latency-samples", "2147483648", "--help"},
       Messages::error_invalid_value("--latency-samples", "2147483648",
                                     Messages::error_latency_samples_invalid(2147483648LL, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--sweep-max-runs", "0", "--help"},
       Messages::error_invalid_value("--sweep-max-runs", "0", Messages::reason_positive_integer())},
      {{"./memory_benchmark", "--seed", "-1", "--help"},
       Messages::error_invalid_value("--seed", "-1", Messages::reason_unsigned_integer_invalid())},
      {{"./memory_benchmark", "--seed", "18446744073709551616", "--help"},
       Messages::error_invalid_value("--seed", "18446744073709551616",
                                     Messages::reason_unsigned_integer_out_of_range())},
      {{"./memory_benchmark", "--sweep", "threads", "--help"},
       Messages::error_invalid_value("--sweep", "threads", Messages::reason_sweep_syntax())},
      {{"./memory_benchmark", "--sweep", "buffer-size=1,,2", "--help"},
       Messages::error_invalid_value("--sweep", "buffer-size=1,,2", Messages::reason_sweep_empty_value())},
      {{"./memory_benchmark", "--sweep", "buffer-size=1x", "--help"},
       Messages::error_invalid_value("--sweep", "buffer-size=1x", Messages::reason_signed_integer_invalid())},
      {{"./memory_benchmark", "--sweep", "buffer-size=-1", "--help"},
       Messages::error_invalid_value("--sweep", "buffer-size=-1", Messages::error_buffersize_invalid(-1, ulong_max))},
      {{"./memory_benchmark", "--sweep", "buffer-size=18446744073709551616", "--help"},
       Messages::error_invalid_value("--sweep", "buffer-size=18446744073709551616",
                                     Messages::reason_unsigned_integer_out_of_range())},
      {{"./memory_benchmark", "--sweep", "cache-size=8", "--help"},
       Messages::error_invalid_value(
           "--sweep", "cache-size=8",
           Messages::error_cache_size_invalid(Constants::MIN_CACHE_SIZE_KB, Constants::MAX_CACHE_SIZE_KB,
                                              Constants::MAX_CACHE_SIZE_KB / 1024))},
      {{"./memory_benchmark", "--sweep", "threads=0", "--help"},
       Messages::error_invalid_value("--sweep", "threads=0",
                                     Messages::error_threads_invalid(0, 1, std::numeric_limits<int>::max()))},
      {{"./memory_benchmark", "--sweep", "latency-tlb-locality-kb=-1", "--help"},
       Messages::error_invalid_value("--sweep", "latency-tlb-locality-kb=-1",
                                     Messages::error_latency_tlb_locality_invalid(-1, max_locality_kb))},
      {{"./memory_benchmark", "--sweep", "latency-stride-bytes=0", "--help"},
       Messages::error_invalid_value("--sweep", "latency-stride-bytes=0",
                                     Messages::error_latency_stride_invalid(0, 1, std::numeric_limits<long long>::max()))},
      {{"./memory_benchmark", "--sweep", "latency-chain-mode=invalid", "--help"},
       Messages::error_invalid_value("--sweep", "latency-chain-mode=invalid",
                                     Messages::error_latency_chain_mode_invalid())},
      {{"./memory_benchmark", "--sweep", "tlb-density=invalid", "--help"},
       Messages::error_invalid_value("--sweep", "tlb-density=invalid", Messages::reason_tlb_density_invalid())},
      {{"./memory_benchmark", "--sweep", "unknown-param=1", "--help"},
       Messages::error_invalid_value("--sweep", "unknown-param=1",
                                     Messages::reason_unsupported_sweep_parameter("unknown-param"))},
  };

  for (const InvalidHelpCase& test_case : cases) {
    SCOPED_TRACE(testing::PrintToString(test_case.args));
    const CapturedNoModeInvocation result = invoke_no_primary_mode(test_case.args);
    EXPECT_EQ(result.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(result.stdout_output.empty());
    EXPECT_EQ(result.stderr_output, Messages::error_prefix() + test_case.expected_error + "\n");
  }
}

TEST(ModeSelectorTest, NoPrimaryModeRejectsUnknownAndUnsupportedOptions) {
  const std::vector<std::string> unknown_tokens = {
      "--unknown",
      "--tlb-density",
  };

  for (const std::string& token : unknown_tokens) {
    SCOPED_TRACE(token);
    const CapturedNoModeInvocation direct = invoke_no_primary_mode({"./memory_benchmark", token});
    EXPECT_EQ(direct.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(direct.stdout_output.empty());
    EXPECT_EQ(direct.stderr_output,
              Messages::error_prefix() + Messages::error_unknown_option(token) + "\n");

    const CapturedNoModeInvocation with_help = invoke_no_primary_mode({"./memory_benchmark", token, "--help"});
    EXPECT_EQ(with_help.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(with_help.stdout_output.empty());
    EXPECT_EQ(with_help.stderr_output,
              Messages::error_prefix() + Messages::error_unknown_option(token) + "\n");
  }
}

TEST(ModeSelectorTest, NoPrimaryModeRejectsSyntaxErrors) {
  const CapturedNoModeInvocation missing = invoke_no_primary_mode({"./memory_benchmark", "--output"});
  EXPECT_EQ(missing.exit_code, EXIT_FAILURE);
  EXPECT_TRUE(missing.stdout_output.empty());
  EXPECT_EQ(missing.stderr_output,
            Messages::error_prefix() + Messages::error_missing_value("--output") + "\n");

  const CapturedNoModeInvocation duplicate = invoke_no_primary_mode({"./memory_benchmark", "-h", "--help"});
  EXPECT_EQ(duplicate.exit_code, EXIT_FAILURE);
  EXPECT_TRUE(duplicate.stdout_output.empty());
  EXPECT_EQ(duplicate.stderr_output,
            Messages::error_prefix() + Messages::error_duplicate_option("--help") + "\n");

  const CapturedNoModeInvocation duplicate_non_cacheable =
      invoke_no_primary_mode({"./memory_benchmark", "-u", "-u"});
  EXPECT_EQ(duplicate_non_cacheable.exit_code, EXIT_FAILURE);
  EXPECT_TRUE(duplicate_non_cacheable.stdout_output.empty());
  EXPECT_EQ(duplicate_non_cacheable.stderr_output,
            Messages::error_prefix() + Messages::error_duplicate_option("--non-cacheable") + "\n");

  const CapturedNoModeInvocation unexpected = invoke_no_primary_mode({"./memory_benchmark", "--help=1"});
  EXPECT_EQ(unexpected.exit_code, EXIT_FAILURE);
  EXPECT_TRUE(unexpected.stdout_output.empty());
  EXPECT_EQ(unexpected.stderr_output,
            Messages::error_prefix() + Messages::error_option_does_not_take_value("--help") + "\n");

  const CapturedNoModeInvocation unexpected_non_cacheable =
      invoke_no_primary_mode({"./memory_benchmark", "--non-cacheable=1"});
  EXPECT_EQ(unexpected_non_cacheable.exit_code, EXIT_FAILURE);
  EXPECT_TRUE(unexpected_non_cacheable.stdout_output.empty());
  EXPECT_EQ(unexpected_non_cacheable.stderr_output,
            Messages::error_prefix() + Messages::error_option_does_not_take_value("--non-cacheable") + "\n");
}

TEST(ModeSelectorTest, NoPrimaryModeRejectsModifierOnlyWithoutHelp) {
  for (const std::vector<std::string>& seed_args :
       std::vector<std::vector<std::string>>{{"./memory_benchmark", "--seed", "42"},
                                             {"./memory_benchmark", "--threads", "1", "--seed", "42"}}) {
    SCOPED_TRACE(testing::PrintToString(seed_args));
    const CapturedNoModeInvocation result = invoke_no_primary_mode(seed_args);
    EXPECT_EQ(result.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(result.stdout_output.empty());
    EXPECT_EQ(result.stderr_output,
              Messages::error_prefix() + Messages::error_seed_requires_supported_mode() + "\n");
  }

  const std::vector<std::vector<std::string>> modifier_cases = {
      {"./memory_benchmark", "--threads", "1"},
      {"./memory_benchmark", "--buffer-size", "64"},
      {"./memory_benchmark", "--non-cacheable"},
      {"./memory_benchmark", "--output", "-"},
      {"./memory_benchmark", "--sweep", "buffer-size=1,2", "--output", "sweep.json"},
  };
  for (const std::vector<std::string>& args : modifier_cases) {
    SCOPED_TRACE(testing::PrintToString(args));
    const CapturedNoModeInvocation result = invoke_no_primary_mode(args);
    EXPECT_EQ(result.exit_code, EXIT_FAILURE);
    EXPECT_TRUE(result.stdout_output.empty());
    EXPECT_EQ(result.stderr_output,
              Messages::error_prefix() + Messages::error_missing_primary_mode() + "\n");
  }
}
