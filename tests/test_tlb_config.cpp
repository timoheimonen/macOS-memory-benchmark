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
 * @file test_tlb_config.cpp
 * @brief Unit tests for standalone `-T` / `--analyze-tlb` CLI parsing, validation, and sweep preflight
 * @date 2026
 */

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "core/config/constants.h"
#include "output/console/messages/messages_api.h"
#include "test_temp_paths.h"
#include "tlb_analysis/tlb_analysis.h"
#include "tlb_analysis/tlb_output.h"
#include "tlb_analysis/tlb_sweep_runner.h"

namespace {

struct TlbHookScope {
  explicit TlbHookScope(const TlbTestHooks& hooks) { set_tlb_test_hooks(&hooks); }
  ~TlbHookScope() { set_tlb_test_hooks(nullptr); }
};

class ArgvBuilder {
 public:
  explicit ArgvBuilder(std::initializer_list<const char*> args) {
    for (const char* arg : args) {
      storage_.emplace_back(arg);
    }
    rebuild();
  }

  explicit ArgvBuilder(std::vector<std::string> args) : storage_(std::move(args)) { rebuild(); }

  int argc() const { return static_cast<int>(ptrs_.size()); }
  char** argv() { return ptrs_.data(); }

 private:
  void rebuild() {
    ptrs_.clear();
    for (std::string& s : storage_) {
      ptrs_.push_back(s.data());
    }
  }

  std::vector<std::string> storage_;
  std::vector<char*> ptrs_;
};

TlbTestHooks make_default_hooks(uint64_t generated_seed = 424242ULL) {
  TlbTestHooks hooks;
  hooks.use_system_info = true;
  hooks.cpu_name = "Apple M4 Max";
  hooks.macos_version = "15.4";
  hooks.performance_cores = 12;
  hooks.efficiency_cores = 4;
  hooks.total_logical_cores = 16;
  hooks.l1_cache_size = 131072;
  hooks.l2_cache_size = 4 * 1024 * 1024;
  hooks.generated_seed = generated_seed;
  hooks.page_size_bytes = 16384;
  hooks.available_memory_mb = 16384;
  hooks.use_memory_override = true;
  return hooks;
}

TEST(TlbConfigTest, ParsesNineOptionWhitelistAndDefaults) {
  TlbHookScope scope(make_default_hooks(987654321ULL));
  ArgvBuilder cmd{"memory_benchmark", "-T", "-D", "high", "-s", "128", "-m", "random-box", "--seed", "12345", "-o",
                  "/tmp/tlb_out.json"};

  TlbCliOptions options;
  testing::internal::CaptureStderr();
  const int parse_rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
  const std::string err = testing::internal::GetCapturedStderr();
  EXPECT_EQ(parse_rc, EXIT_SUCCESS) << err;
  EXPECT_FALSE(options.help_requested);
  EXPECT_EQ(options.tlb_sweep_density, TlbSweepDensity::High);
  EXPECT_EQ(options.latency_stride_bytes, 128u);
  EXPECT_EQ(options.latency_chain_mode, LatencyChainMode::RandomInBoxRandomBox);
  ASSERT_TRUE(options.seed.has_value());
  EXPECT_EQ(*options.seed, 12345ULL);
  EXPECT_EQ(options.output_file, "/tmp/tlb_out.json");
  EXPECT_TRUE(options.user_specified_tlb_density);
  EXPECT_TRUE(options.user_specified_latency_stride);
  EXPECT_TRUE(options.user_specified_latency_chain_mode);
  EXPECT_TRUE(options.user_specified_seed);

  TlbAnalysisConfig config;
  EXPECT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
  EXPECT_EQ(config.tlb_seed, 12345ULL);
  EXPECT_TRUE(config.user_specified_tlb_seed);
  EXPECT_EQ(config.perf_cores, 12);
  EXPECT_EQ(config.eff_cores, 4);
  EXPECT_EQ(validate_tlb_analysis_config(config, 16384), EXIT_SUCCESS);

  struct ValidDirectCase {
    std::vector<std::string> args;
    std::function<void(const TlbCliOptions&, const TlbAnalysisConfig&)> verify;
  };
  const std::vector<ValidDirectCase> valid_cases = {
      {{"memory_benchmark", "-T", "--sweep-max-runs", "24"},
       [](const TlbCliOptions& opts, const TlbAnalysisConfig& cfg) {
         EXPECT_EQ(opts.sweep_max_runs, 24u);
         EXPECT_EQ(cfg.sweep_max_runs, 24u);
       }},
      {{"memory_benchmark", "--analyze-tlb", "--seed", "18446744073709551615"},
       [](const TlbCliOptions& opts, const TlbAnalysisConfig& cfg) {
         ASSERT_TRUE(opts.seed.has_value());
         EXPECT_EQ(*opts.seed, std::numeric_limits<uint64_t>::max());
         EXPECT_EQ(cfg.tlb_seed, std::numeric_limits<uint64_t>::max());
         EXPECT_TRUE(cfg.user_specified_tlb_seed);
       }},
      {{"memory_benchmark", "--analyze-tlb", "--tlb-density", "low"},
       [](const TlbCliOptions& opts, const TlbAnalysisConfig& cfg) {
         EXPECT_EQ(opts.tlb_sweep_density, TlbSweepDensity::Low);
         EXPECT_EQ(cfg.tlb_sweep_density, TlbSweepDensity::Low);
         EXPECT_TRUE(cfg.user_specified_tlb_density);
       }},
      {{"memory_benchmark", "--analyze-tlb", "--tlb-density", "medium"},
       [](const TlbCliOptions& opts, const TlbAnalysisConfig& cfg) {
         EXPECT_EQ(opts.tlb_sweep_density, TlbSweepDensity::Medium);
         EXPECT_EQ(cfg.tlb_sweep_density, TlbSweepDensity::Medium);
         EXPECT_TRUE(cfg.user_specified_tlb_density);
       }},
      {{"memory_benchmark", "--analyze-tlb", "--latency-chain-mode", "same-random-in-box"},
       [](const TlbCliOptions& opts, const TlbAnalysisConfig& cfg) {
         EXPECT_EQ(opts.latency_chain_mode, LatencyChainMode::SameRandomInBoxIncreasingBox);
         EXPECT_EQ(cfg.latency_chain_mode, LatencyChainMode::SameRandomInBoxIncreasingBox);
         EXPECT_TRUE(cfg.user_specified_latency_chain_mode);
       }},
  };
  for (const ValidDirectCase& test_case : valid_cases) {
    SCOPED_TRACE(testing::PrintToString(test_case.args));
    ArgvBuilder case_cmd(test_case.args);
    TlbCliOptions case_opts;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(case_cmd.argc(), case_cmd.argv(), case_opts);
    const std::string case_err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_SUCCESS) << case_err;
    EXPECT_TRUE(case_err.empty());
    TlbAnalysisConfig case_cfg;
    ASSERT_EQ(build_tlb_analysis_config(case_opts, case_cfg), EXIT_SUCCESS);
    test_case.verify(case_opts, case_cfg);
  }
}

TEST(TlbConfigTest, GeneratesDeterministicHookSeedWhenSeedOmitted) {
  TlbHookScope scope(make_default_hooks(777888999ULL));
  for (const char* flag : {"-T", "--analyze-tlb"}) {
    SCOPED_TRACE(flag);
    ArgvBuilder cmd{"memory_benchmark", flag};

    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int parse_rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(parse_rc, EXIT_SUCCESS) << err;
    EXPECT_TRUE(err.empty());
    EXPECT_FALSE(options.seed.has_value());
    EXPECT_EQ(options.tlb_sweep_density, TlbSweepDensity::Medium);
    EXPECT_EQ(options.sweep_max_runs, Constants::DEFAULT_ANALYZE_TLB_SWEEP_MAX_RUNS);
    EXPECT_EQ(options.latency_chain_mode, LatencyChainMode::Auto);
    EXPECT_EQ(options.latency_stride_bytes, Constants::LATENCY_STRIDE_BYTES);

    TlbAnalysisConfig config;
    EXPECT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_EQ(config.tlb_seed, 777888999ULL);
    EXPECT_FALSE(config.user_specified_tlb_seed);
    EXPECT_EQ(config.sweep_max_runs, Constants::DEFAULT_ANALYZE_TLB_SWEEP_MAX_RUNS);
    EXPECT_EQ(config.macos_version, "15.4");
    EXPECT_EQ(config.perf_cores, 12);
    EXPECT_EQ(config.eff_cores, 4);
    EXPECT_EQ(config.logical_cores, 16);
  }
}

TEST(TlbConfigTest, HelpFlagPrintsHelpWithoutTouchingOutputFileOrHostQueries) {
  TlbHookScope scope(make_default_hooks(111ULL));
  const TestTempPaths::ScopedTempDir tmp("tlb_help_never_created");
  const std::filesystem::path nonexistent_out = tmp.path() / "never_created.json";

  ArgvBuilder cmd(std::vector<std::string>{"memory_benchmark", "-T", "-o", nonexistent_out.string(), "--help"});
  TlbCliOptions options;
  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int parse_rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
  const std::string out = testing::internal::GetCapturedStdout();
  const std::string err = testing::internal::GetCapturedStderr();
  EXPECT_EQ(parse_rc, EXIT_SUCCESS) << err;
  EXPECT_TRUE(options.help_requested);

  TlbAnalysisConfig config;
  EXPECT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
  EXPECT_TRUE(config.help_printed);
  EXPECT_EQ(config.tlb_seed, 0u);
  EXPECT_TRUE(config.macos_version.empty());
  EXPECT_EQ(config.perf_cores, 0);
  EXPECT_EQ(config.eff_cores, 0);
  EXPECT_EQ(config.logical_cores, 0);
  EXPECT_NE(out.find("--analyze-tlb"), std::string::npos);
  EXPECT_EQ(run_tlb_analysis(config), EXIT_SUCCESS);
  EXPECT_FALSE(std::filesystem::exists(nonexistent_out));

  {
    ArgvBuilder bad_help{"memory_benchmark", "--analyze-tlb", "--help", "--unknown"};
    TlbCliOptions bad_opts;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(bad_help.argc(), bad_help.argv(), bad_opts);
    const std::string bad_out = testing::internal::GetCapturedStdout();
    const std::string bad_err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_FALSE(bad_opts.help_requested);
    EXPECT_TRUE(bad_out.empty());
    EXPECT_EQ(bad_err, Messages::error_prefix() +
                           Messages::error_option_not_allowed_in_mode(
                               "--unknown", Messages::error_analyze_tlb_must_be_used_alone()) +
                           "\n");
  }
}

TEST(TlbConfigTest, ParsesFlagShapedOutputTargetsAndInlineEqualsSyntax) {
  TlbHookScope scope(make_default_hooks(424242ULL));

  const char* output_options[] = {"-o", "--output"};
  const char* output_targets[] = {"-", "./-", "-T", "--analyze-tlb", "-k", "--cache-size"};
  for (const char* output_option : output_options) {
    for (const char* output_target : output_targets) {
      for (bool output_first : {true, false}) {
        std::vector<std::string> args = {"memory_benchmark"};
        if (output_first) {
          args.insert(args.end(), {output_option, output_target, "--analyze-tlb"});
        } else {
          args.insert(args.end(), {"-T", output_option, output_target});
        }
        SCOPED_TRACE(testing::PrintToString(args));
        ArgvBuilder cmd(args);
        TlbCliOptions options;
        testing::internal::CaptureStderr();
        const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
        const std::string err = testing::internal::GetCapturedStderr();
        ASSERT_EQ(rc, EXIT_SUCCESS) << err;
        EXPECT_TRUE(err.empty());
        EXPECT_EQ(options.output_file, output_target);

        TlbAnalysisConfig config;
        ASSERT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
        EXPECT_EQ(config.output_file, output_target);
      }
    }
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "--output", "-T", "--analyze-tlb"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_EQ(options.output_file, "-T");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "--output", "--analyze-tlb"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_EQ(options.output_file, "--analyze-tlb");
  }

  {
    ArgvBuilder cmd{"memory_benchmark",
                    "--analyze-tlb",
                    "--output=-",
                    "--latency-stride-bytes=128",
                    "--latency-chain-mode=same-random-in-box",
                    "--tlb-density=high",
                    "--seed=77",
                    "--sweep=tlb-density=low,high",
                    "--sweep-max-runs=12"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_FAILURE);
    // Direct --tlb-density=high conflicts with --sweep=tlb-density=low,high.
    EXPECT_EQ(err, Messages::error_prefix() +
                       Messages::error_sweep_option_conflict("--tlb-density", "tlb-density") + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark",
                    "--analyze-tlb",
                    "--output=-",
                    "--latency-stride-bytes=128",
                    "--latency-chain-mode=same-random-in-box",
                    "--tlb-density=high",
                    "--seed=77",
                    "--sweep-max-runs=12"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_TRUE(err.empty());
    TlbAnalysisConfig config;
    ASSERT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_EQ(config.output_file, "-");
    EXPECT_EQ(config.latency_stride_bytes, 128u);
    EXPECT_TRUE(config.user_specified_latency_stride);
    EXPECT_EQ(config.latency_chain_mode, LatencyChainMode::SameRandomInBoxIncreasingBox);
    EXPECT_TRUE(config.user_specified_latency_chain_mode);
    EXPECT_EQ(config.tlb_sweep_density, TlbSweepDensity::High);
    EXPECT_TRUE(config.user_specified_tlb_density);
    EXPECT_EQ(config.tlb_seed, 77u);
    EXPECT_TRUE(config.user_specified_tlb_seed);
    EXPECT_EQ(config.sweep_max_runs, 12u);
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "--analyze-tlb", "--output=-", "--sweep=tlb-density=low,high",
                    "--sweep-max-runs=12"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_TRUE(err.empty());
    TlbAnalysisConfig config;
    ASSERT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_EQ(config.output_file, "-");
    EXPECT_TRUE(config.run_sweep);
    ASSERT_EQ(config.sweep_specs.size(), 1u);
    EXPECT_EQ(config.sweep_specs[0].parameter, TlbSweepParameter::TlbDensity);
    EXPECT_EQ(config.sweep_max_runs, 12u);
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "--analyze-tlb", "--output="};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_TRUE(err.empty());
    EXPECT_TRUE(options.output_file.empty());
  }
}

TEST(TlbConfigTest, RejectsNonWhitelistOptionsAndInvalidDirectValues) {
  TlbHookScope scope(make_default_hooks());

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-b", "1024"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_NE(err.find("no other options allowed"), std::string::npos);
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-m", "global-random"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + Messages::error_analyze_tlb_global_random_unsupported() + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-s", "100"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + Messages::error_latency_stride_alignment(100, sizeof(void*)) + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-s", "32768"};
    TlbCliOptions options;
    EXPECT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    TlbAnalysisConfig config;
    testing::internal::CaptureStderr();
    const int rc = build_tlb_analysis_config(options, config);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + Messages::error_analyze_tlb_stride_exceeds_page(32768, 16384) + "\n");
  }

  {
    ASSERT_EQ(136u % sizeof(uintptr_t), 0u);
    ASSERT_NE(16384u % 136u, 0u);
    ArgvBuilder cmd{"memory_benchmark", "-T", "-s", "136"};
    TlbCliOptions options;
    ASSERT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    TlbAnalysisConfig config;
    testing::internal::CaptureStderr();
    const int rc = build_tlb_analysis_config(options, config);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_TRUE(err.empty());
    EXPECT_EQ(validate_tlb_analysis_config(config, 16384), EXIT_SUCCESS);
  }

  struct ExactErrorCase {
    std::vector<std::string> args;
    std::string diagnostic;
  };
  const std::vector<ExactErrorCase> exact_error_cases = {
      {{"memory_benchmark", "--analyze-tlb=1"}, Messages::error_option_does_not_take_value("--analyze-tlb")},
      {{"memory_benchmark", "--analyze-tlb", "--help=1"}, Messages::error_option_does_not_take_value("--help")},
      {{"memory_benchmark", "-T", "-T"}, Messages::error_duplicate_option("--analyze-tlb")},
      {{"memory_benchmark", "-T", "--analyze-tlb"}, Messages::error_duplicate_option("--analyze-tlb")},
      {{"memory_benchmark", "--analyze-tlb", "--help", "-h"}, Messages::error_duplicate_option("--help")},
      {{"memory_benchmark", "--analyze-tlb", "--seed", "42", "--seed", "43"},
       Messages::error_duplicate_option("--seed")},
      {{"memory_benchmark", "--analyze-tlb", "--output", "-T", "--output", "second.json"},
       Messages::error_duplicate_option("--output")},
      {{"memory_benchmark", "--analyze-tlb", "--latency-chain-mode", "-k"},
       Messages::error_invalid_value("--latency-chain-mode", "-k", Messages::error_latency_chain_mode_invalid())},
      {{"memory_benchmark", "--analyze-tlb", "--latency-stride-bytes", "64x"},
       Messages::error_invalid_value("--latency-stride-bytes", "64x", Messages::reason_signed_integer_invalid())},
      {{"memory_benchmark", "--analyze-tlb", "--sweep-max-runs", "4x"},
       Messages::error_invalid_value("--sweep-max-runs", "4x", Messages::reason_signed_integer_invalid())},
      {{"memory_benchmark", "--analyze-tlb", "--seed", "+5"},
       Messages::error_invalid_value("--seed", "+5", Messages::reason_unsigned_integer_invalid())},
      {{"memory_benchmark", "--analyze-tlb", "--seed", "-1"},
       Messages::error_invalid_value("--seed", "-1", Messages::reason_unsigned_integer_invalid())},
      {{"memory_benchmark", "--analyze-tlb", "--seed", "18446744073709551616"},
       Messages::error_invalid_value("--seed", "18446744073709551616",
                                     Messages::reason_unsigned_integer_out_of_range())},
      {{"memory_benchmark", "--analyze-tlb", "--output"}, Messages::error_missing_value("--output")},
      {{"memory_benchmark", "--analyze-tlb", "--tlb-density", "ultra"},
       Messages::error_invalid_value("--tlb-density", "ultra", Messages::reason_tlb_density_invalid())},
      {{"memory_benchmark", "--analyze-tlb", "--latency-stride-bytes", "0"},
       Messages::error_invalid_value(
           "--latency-stride-bytes", "0",
           Messages::error_latency_stride_invalid(0, 1, std::numeric_limits<long long>::max()))},
      {{"memory_benchmark", "--analyze-tlb", "--latency-stride-bytes", "65"},
       Messages::error_latency_stride_alignment(65, sizeof(void*))},
  };
  for (const ExactErrorCase& test_case : exact_error_cases) {
    SCOPED_TRACE(testing::PrintToString(test_case.args));
    ArgvBuilder cmd(test_case.args);
    TlbCliOptions options;
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string out = testing::internal::GetCapturedStdout();
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(err, Messages::error_prefix() + test_case.diagnostic + "\n");
  }
}

TEST(TlbConfigTest, ValidatesSweepSpecsConflictsMaxRunsAndPreflight) {
  TlbHookScope scope(make_default_hooks());

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-D", "low", "-S", "tlb-density=low,high", "-o", "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() +
                       Messages::error_sweep_option_conflict("--tlb-density", "tlb-density") + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-s", "64", "-S", "latency-stride-bytes=64,128", "-o", "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() +
                       Messages::error_sweep_option_conflict("--latency-stride-bytes", "latency-stride-bytes") + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-m", "auto", "-S", "latency-chain-mode=auto,random-box", "-o",
                    "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() +
                       Messages::error_sweep_option_conflict("--latency-chain-mode", "latency-chain-mode") + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "latency-chain-mode=auto,global-random", "-o", "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    EXPECT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    TlbAnalysisConfig config;
    testing::internal::CaptureStderr();
    const int rc = build_tlb_analysis_config(options, config);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + Messages::error_analyze_tlb_global_random_unsupported() + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "latency-stride-bytes=64,32768", "-o", "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    EXPECT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    TlbAnalysisConfig config;
    testing::internal::CaptureStderr();
    const int rc = build_tlb_analysis_config(options, config);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + Messages::error_analyze_tlb_stride_exceeds_page(32768, 16384) + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "latency-stride-bytes=136", "-o", "/tmp/tlb_sw_136.json"};
    TlbCliOptions options;
    ASSERT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    TlbAnalysisConfig config;
    testing::internal::CaptureStderr();
    const int rc = build_tlb_analysis_config(options, config);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_TRUE(err.empty());
    EXPECT_TRUE(preflight_tlb_sweep(config, 16384));
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "tlb-density=low,high", "-S", "latency-stride-bytes=64,128", "-X",
                    "3", "-o", "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + Messages::error_sweep_too_many_runs(4, 3) + "\n");
  }

  struct SweepCliFailureCase {
    std::vector<std::string> args;
    std::string diagnostic;
  };
  const std::vector<SweepCliFailureCase> sweep_failures = {
      {{"memory_benchmark", "-T", "-S", "latency-stride-bytes=64x", "-o", "/tmp/tlb_sw.json"},
       Messages::error_invalid_value("--sweep", "64x", Messages::reason_signed_integer_invalid())},
      {{"memory_benchmark", "-T", "-S", "latency-stride-bytes=0", "-o", "/tmp/tlb_sw.json"},
       Messages::error_invalid_value(
           "--sweep", "0", Messages::error_latency_stride_invalid(0, 1, std::numeric_limits<long long>::max()))},
      {{"memory_benchmark", "-T", "-S", "tlb-density=invalid", "-o", "/tmp/tlb_sw.json"},
       Messages::error_invalid_value("--sweep", "invalid", Messages::reason_tlb_density_invalid())},
      {{"memory_benchmark", "-T", "-S", "latency-chain-mode=invalid", "-o", "/tmp/tlb_sw.json"},
       Messages::error_invalid_value("--sweep", "invalid", Messages::error_latency_chain_mode_invalid())},
      {{"memory_benchmark", "-T", "-S", "cache-size=1024", "-o", "/tmp/tlb_sw.json"},
       Messages::error_sweep_parameter_not_allowed("cache-size", "--analyze-tlb")},
      {{"memory_benchmark", "-T", "-S", "tlb-density=low"}, Messages::error_sweep_requires_output()},
      {{"memory_benchmark", "-T", "-S", "latency-stride-bytes=64", "-S", "latency-stride-bytes=128", "-o",
        "/tmp/tlb_sw.json"},
       Messages::error_duplicate_sweep_parameter("latency-stride-bytes")},
  };
  for (const SweepCliFailureCase& test_case : sweep_failures) {
    SCOPED_TRACE(testing::PrintToString(test_case.args));
    ArgvBuilder cmd(test_case.args);
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_EQ(err, Messages::error_prefix() + test_case.diagnostic + "\n");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "tlb-density=low,high", "-S",
                    "latency-chain-mode=auto,random-box", "-X", "4", "--seed", "77", "-o", "/tmp/tlb_sw.json"};
    TlbCliOptions options;
    EXPECT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    TlbAnalysisConfig config;
    EXPECT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_EQ(calculate_tlb_sweep_run_count(config), 4u);
    EXPECT_TRUE(preflight_tlb_sweep(config, 16384));

    const std::vector<TlbAnalysisConfig> runs = build_tlb_sweep_run_configs(config);
    ASSERT_EQ(runs.size(), 4u);
    EXPECT_EQ(runs[0].tlb_sweep_density, TlbSweepDensity::Low);
    EXPECT_EQ(runs[0].latency_chain_mode, LatencyChainMode::Auto);
    EXPECT_EQ(runs[3].tlb_sweep_density, TlbSweepDensity::High);
    EXPECT_EQ(runs[3].latency_chain_mode, LatencyChainMode::RandomInBoxRandomBox);
    EXPECT_TRUE(runs[0].swept_tlb_density);
    EXPECT_TRUE(runs[0].swept_chain_mode);
    EXPECT_TRUE(runs[0].collect_json_for_sweep);
    EXPECT_TRUE(runs[0].output_file.empty());
    EXPECT_EQ(runs[0].tlb_seed, 77ULL);
  }
}

TEST(TlbConfigTest, ResetsCliOptionsAndConfigOnReuse) {
  TlbHookScope scope(make_default_hooks(555666ULL));
  TlbCliOptions options;
  TlbAnalysisConfig config;

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "tlb-density=low,high", "-S", "latency-stride-bytes=64,128", "-S",
                    "latency-chain-mode=auto,random-box", "-X", "12", "--seed", "77", "-o", "/tmp/first.json"};
    ASSERT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    ASSERT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_TRUE(config.run_sweep);
    EXPECT_EQ(config.sweep_specs.size(), 3u);
    EXPECT_TRUE(config.swept_tlb_density);
    EXPECT_TRUE(config.swept_stride_bytes);
    EXPECT_TRUE(config.swept_chain_mode);
    EXPECT_TRUE(config.user_specified_tlb_seed);
    EXPECT_EQ(config.output_file, "/tmp/first.json");
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-s", "128", "-m", "random-box", "-D", "high"};
    ASSERT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    EXPECT_FALSE(options.run_sweep);
    EXPECT_TRUE(options.sweep_specs.empty());
    EXPECT_TRUE(options.output_file.empty());
    EXPECT_FALSE(options.user_specified_seed);
    EXPECT_FALSE(options.help_requested);

    ASSERT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_FALSE(config.run_sweep);
    EXPECT_TRUE(config.sweep_specs.empty());
    EXPECT_FALSE(config.swept_tlb_density);
    EXPECT_FALSE(config.swept_stride_bytes);
    EXPECT_FALSE(config.swept_chain_mode);
    EXPECT_TRUE(config.output_file.empty());
    EXPECT_FALSE(config.user_specified_tlb_seed);
    EXPECT_EQ(config.tlb_seed, 555666ULL);
    EXPECT_FALSE(config.help_printed);
    EXPECT_EQ(config.sweep_max_runs, Constants::DEFAULT_ANALYZE_TLB_SWEEP_MAX_RUNS);
  }

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "--help"};
    testing::internal::CaptureStdout();
    ASSERT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options), EXIT_SUCCESS);
    (void)testing::internal::GetCapturedStdout();
    EXPECT_TRUE(options.help_requested);
    EXPECT_FALSE(options.user_specified_latency_stride);
    EXPECT_FALSE(options.user_specified_latency_chain_mode);
    EXPECT_FALSE(options.user_specified_tlb_density);

    ASSERT_EQ(build_tlb_analysis_config(options, config), EXIT_SUCCESS);
    EXPECT_TRUE(config.help_printed);
    EXPECT_FALSE(config.user_specified_latency_stride);
    EXPECT_FALSE(config.user_specified_latency_chain_mode);
    EXPECT_FALSE(config.user_specified_tlb_density);
    EXPECT_EQ(config.tlb_seed, 0u);
    EXPECT_TRUE(config.macos_version.empty());
    EXPECT_EQ(config.perf_cores, 0);
    EXPECT_EQ(config.eff_cores, 0);
    EXPECT_EQ(config.logical_cores, 0);
  }
}

TEST(TlbConfigTest, EnforcesSweepMaxRunsSafeIntegerBounds) {
  TlbHookScope scope(make_default_hooks());

  {
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "tlb-density=low", "-X",
                    "9007199254740991", "-o", "/tmp/tlb_sw_ok.json"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_SUCCESS) << err;
    EXPECT_EQ(options.sweep_max_runs, Constants::LLM_JSON_MAX_SAFE_INTEGER);
  }

  for (const char* bad_max : {"0", "-1", "9007199254740992"}) {
    SCOPED_TRACE(bad_max);
    ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "tlb-density=low", "-X",
                    bad_max, "-o", "/tmp/tlb_sw_bad.json"};
    TlbCliOptions options;
    testing::internal::CaptureStderr();
    const int rc = parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), options);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, EXIT_FAILURE);
    EXPECT_NE(err.find("9007199254740991"), std::string::npos) << err;
  }
}

TEST(TlbConfigTest, HelpRendererAndSweepRunnerPreflightCoverAllAxesAndRejections) {
  std::ostringstream help_stream;
  print_tlb_analysis_help("memory_benchmark", help_stream);
  const std::string help_text = help_stream.str();
  EXPECT_NE(help_text.find("TLB Analysis Mode Options:"), std::string::npos);
  EXPECT_NE(help_text.find("--analyze-tlb"), std::string::npos);
  EXPECT_NE(help_text.find("--tlb-density"), std::string::npos);
  EXPECT_NE(help_text.find("--latency-stride-bytes"), std::string::npos);
  EXPECT_NE(help_text.find("--latency-chain-mode"), std::string::npos);
  EXPECT_NE(help_text.find("schema 5"), std::string::npos);

  TlbHookScope scope(make_default_hooks(314159ULL));
  ArgvBuilder cmd{"memory_benchmark", "-T", "-S", "tlb-density=low,medium", "-S", "latency-stride-bytes=64,128", "-S",
                  "latency-chain-mode=auto,random-box", "-X", "8", "-o", "/tmp/tlb_3axis.json"};
  TlbCliOptions opts;
  ASSERT_EQ(parse_tlb_analysis_cli(cmd.argc(), cmd.argv(), opts), EXIT_SUCCESS);
  TlbAnalysisConfig cfg;
  ASSERT_EQ(build_tlb_analysis_config(opts, cfg), EXIT_SUCCESS);
  EXPECT_EQ(calculate_tlb_sweep_run_count(cfg), 8u);
  EXPECT_TRUE(preflight_tlb_sweep(cfg, 16384));

  const std::vector<TlbAnalysisConfig> runs = build_tlb_sweep_run_configs(cfg);
  ASSERT_EQ(runs.size(), 8u);
  EXPECT_EQ(runs[0].tlb_sweep_density, TlbSweepDensity::Low);
  EXPECT_EQ(runs[0].latency_stride_bytes, 64u);
  EXPECT_EQ(runs[0].latency_chain_mode, LatencyChainMode::Auto);
  EXPECT_EQ(runs[7].tlb_sweep_density, TlbSweepDensity::Medium);
  EXPECT_EQ(runs[7].latency_stride_bytes, 128u);
  EXPECT_EQ(runs[7].latency_chain_mode, LatencyChainMode::RandomInBoxRandomBox);
  for (const TlbAnalysisConfig& run : runs) {
    EXPECT_EQ(run.tlb_seed, 314159ULL);
    EXPECT_TRUE(run.collect_json_for_sweep);
    EXPECT_TRUE(run.output_file.empty());
  }

  // Preflight rejects page_size_bytes smaller than swept stride or unaligned stride.
  testing::internal::CaptureStderr();
  EXPECT_FALSE(preflight_tlb_sweep(cfg, 64));
  const std::string preflight_err = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(preflight_err.empty());
}

}  // namespace
