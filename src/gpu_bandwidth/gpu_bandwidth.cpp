// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

/**
 * @file gpu_bandwidth.cpp
 * @brief Standalone GPU memory-bandwidth CLI parsing and entry point
 */

#include "gpu_bandwidth/gpu_bandwidth.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

#include "core/config/cli_parser.h"
#include "core/config/version.h"
#include "core/signal/signal_handler.h"
#include "core/system/benchmark_qos.h"
#include "gpu_bandwidth/gpu_backend.h"
#include "gpu_bandwidth/gpu_json.h"
#include "gpu_bandwidth/gpu_runner.h"
#include "output/console/messages/messages_api.h"
#include "output/console/output_printer.h"
#include "output/console/progress_reporter.h"
#include "output/json/json_output/json_output_session.h"
#include "utils/numeric_utils.h"
#include "utils/seed_utils.h"

namespace {

GpuBandwidthParserTestHooks active_gpu_parser_hooks;
bool gpu_parser_hooks_active = false;

enum GpuOptionId {
  OPT_ID_GPU_BANDWIDTH = 1,
  OPT_ID_HELP,
  OPT_ID_BUFFER_SIZE,
  OPT_ID_ITERATIONS,
  OPT_ID_COUNT,
  OPT_ID_OUTPUT,
  OPT_ID_SEED,
};

constexpr std::array<CliOptionSpec, 7> kGpuOptionSpecs{{
    {OPT_ID_GPU_BANDWIDTH, "-G", "--gpu-bandwidth", CliOptionValueKind::None,
     CliOptionArity::Single},
    {OPT_ID_HELP, "-h", "--help", CliOptionValueKind::None,
     CliOptionArity::Single},
    {OPT_ID_BUFFER_SIZE, "-b", "--buffer-size",
     CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {OPT_ID_ITERATIONS, "-i", "--iterations", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
    {OPT_ID_COUNT, "-r", "--count", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
    {OPT_ID_OUTPUT, "-o", "--output", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
    {OPT_ID_SEED, nullptr, "--seed", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
}};

bool parse_positive_size(const std::string& option, const std::string& token,
                         size_t& value) {
  long long parsed = 0;
  const StrictIntegerParseStatus status =
      parse_strict_signed_decimal(token, parsed);
  if (status != StrictIntegerParseStatus::Success || parsed <= 0) {
    const std::string reason = status == StrictIntegerParseStatus::Success
                                   ? Messages::gpu_reason_positive_integer()
                                   : strict_signed_decimal_error_reason(status);
    std::cerr << Messages::error_prefix()
              << Messages::error_invalid_value(option, token, reason)
              << std::endl;
    return false;
  }
  value = static_cast<size_t>(parsed);
  return true;
}

size_t maximum_explicit_gpu_passes(size_t buffer_size_bytes) {
  const GpuPassLimits copy_limits =
      calculate_gpu_pass_limits(buffer_size_bytes, GpuOperation::Copy);
  return copy_limits.valid ? copy_limits.effective_maximum_passes : 0;
}

void print_gpu_help(const char* program_name) {
  std::cout << Messages::usage_header(SOFTVERSION)
            << Messages::gpu_usage_options(program_name);
}

void report_json_output_boundary_failure(const std::string& raw_output,
                                         const std::string& details) noexcept {
  try {
    std::cerr << Messages::error_prefix();
    if (raw_output == "-") {
      std::cerr << Messages::error_json_stdout_write_failed(details);
    } else {
      std::cerr << Messages::error_file_write_failed(raw_output, details);
    }
    std::cerr << std::endl;
  } catch (...) {
    // A secondary diagnostic failure must not escape the command boundary.
  }
}

void report_gpu_command_exception(const std::string& details) noexcept {
  try {
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception(
                     "GPU bandwidth", details)
              << std::endl;
  } catch (...) {
    // A secondary diagnostic failure must not escape the command boundary.
  }
}

int write_gpu_stdout_final(JsonOutputSession& output_session,
                           const GpuBandwidthConfig& config,
                           const GpuRunResult& result) noexcept {
  try {
    const nlohmann::ordered_json payload =
        build_gpu_bandwidth_json(config, result);
    return output_session.write_final(payload);
  } catch (const std::exception& error) {
    report_json_output_boundary_failure(
        config.output_file,
        Messages::error_json_payload_construction_failed(error.what()));
  } catch (...) {
    report_json_output_boundary_failure(
        config.output_file,
        Messages::error_json_payload_construction_failed(""));
  }
  return EXIT_FAILURE;
}

}  // namespace

void set_gpu_bandwidth_parser_test_hooks(
    const GpuBandwidthParserTestHooks* hooks) {
  if (hooks == nullptr) {
    active_gpu_parser_hooks = GpuBandwidthParserTestHooks{};
    gpu_parser_hooks_active = false;
    return;
  }
  active_gpu_parser_hooks = *hooks;
  gpu_parser_hooks_active = true;
}

int parse_gpu_bandwidth_arguments(int argc, char* argv[],
                                  GpuBandwidthConfig& config) {
  config = GpuBandwidthConfig{};
  if (argc > 0 && argv != nullptr) {
    config.argv.reserve(static_cast<size_t>(argc));
    for (int index = 0; index < argc; ++index) {
      if (argv[index] != nullptr) {
        config.argv.emplace_back(argv[index]);
      }
    }
  }

  const CliParseResult parsed = parse_cli_options(argc, argv, kGpuOptionSpecs);
  if (!parsed.ok) {
    std::cerr << Messages::error_prefix()
              << format_cli_parse_error(
                     parsed,
                     &Messages::error_gpu_bandwidth_must_be_used_alone())
              << std::endl;
    return EXIT_FAILURE;
  }

  bool mode_seen = false;
  for (const CliParsedOption& option : parsed.options) {
    switch (option.id) {
      case OPT_ID_GPU_BANDWIDTH:
        mode_seen = true;
        break;
      case OPT_ID_HELP:
        config.help_printed = true;
        break;
      case OPT_ID_BUFFER_SIZE: {
        unsigned long parsed_ulong = 0;
        long long parsed_negative = 0;
        const StrictNonNegativeUlongStatus status =
            parse_strict_nonnegative_ulong(option.value, parsed_ulong,
                                           parsed_negative);
        if (status != StrictNonNegativeUlongStatus::Success) {
          std::string reason;
          switch (status) {
            case StrictNonNegativeUlongStatus::Negative:
              reason = Messages::gpu_reason_nonnegative_unsigned_long();
              break;
            case StrictNonNegativeUlongStatus::OutOfRange:
              reason = Messages::reason_unsigned_integer_out_of_range();
              break;
            case StrictNonNegativeUlongStatus::Invalid:
            case StrictNonNegativeUlongStatus::Success:
              reason = Messages::reason_signed_integer_invalid();
              break;
          }
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(option.matched_name,
                                                     option.value, reason)
                    << std::endl;
          return EXIT_FAILURE;
        }
        config.buffer_size_mb = parsed_ulong;
        break;
      }
      case OPT_ID_ITERATIONS:
        if (!parse_positive_size(option.matched_name, option.value,
                                 config.iterations)) {
          return EXIT_FAILURE;
        }
        config.user_specified_iterations = true;
        break;
      case OPT_ID_COUNT:
        if (!parse_positive_size(option.matched_name, option.value,
                                 config.loop_count)) {
          return EXIT_FAILURE;
        }
        // An admitted run materializes one measurement slot per operation for
        // every loop in memory before any GPU resource is allocated, so the
        // loop count is bounded by the measurement guardrail at parse time.
        if (config.loop_count > Constants::GPU_MAX_LOOP_COUNT) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           option.matched_name, option.value,
                           Messages::reason_positive_int_range(
                               static_cast<long long>(Constants::GPU_MAX_LOOP_COUNT)))
                    << std::endl;
          return EXIT_FAILURE;
        }
        break;
      case OPT_ID_OUTPUT:
        config.output_file = option.value;
        break;
      case OPT_ID_SEED: {
        const StrictIntegerParseStatus status =
            parse_strict_unsigned_decimal(option.value, config.seed);
        if (status != StrictIntegerParseStatus::Success) {
          std::cerr << Messages::error_prefix()
                    << Messages::error_invalid_value(
                           option.matched_name, option.value,
                           strict_unsigned_decimal_error_reason(status))
                    << std::endl;
          return EXIT_FAILURE;
        }
        config.user_specified_seed = true;
        break;
      }
    }
  }

  if (!mode_seen) {
    std::cerr << Messages::error_prefix()
              << Messages::error_gpu_bandwidth_must_be_used_alone()
              << std::endl;
    return EXIT_FAILURE;
  }
  if (config.help_printed) {
    print_gpu_help(cli_program_name(argc, argv));
    return EXIT_SUCCESS;
  }
  if (config.buffer_size_mb < Constants::GPU_MIN_BUFFER_SIZE_MB) {
    std::cerr << Messages::error_prefix()
              << Messages::error_gpu_buffer_size_below_minimum(
                     config.buffer_size_mb,
                     Constants::GPU_MIN_BUFFER_SIZE_MB)
              << std::endl;
    return EXIT_FAILURE;
  }
  if (!NumericUtils::checked_multiply(
          static_cast<size_t>(config.buffer_size_mb),
          Constants::BYTES_PER_MB, config.buffer_size_bytes)) {
    std::cerr << Messages::error_prefix()
              << Messages::error_buffer_size_calculation(config.buffer_size_mb)
              << std::endl;
    return EXIT_FAILURE;
  }
  if (config.user_specified_iterations) {
    const size_t maximum_passes =
        maximum_explicit_gpu_passes(config.buffer_size_bytes);
    if (config.iterations > maximum_passes) {
      std::cerr << Messages::error_prefix()
                << Messages::error_gpu_iterations_exceed_limit(
                       config.iterations, maximum_passes)
                << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (!config.user_specified_seed) {
    if (gpu_parser_hooks_active &&
        active_gpu_parser_hooks.generated_seed != 0) {
      const uint64_t injected_seed = active_gpu_parser_hooks.generated_seed;
      config.seed = SeedUtils::generate_seed(
          [injected_seed]() { return injected_seed; });
    } else {
      config.seed = SeedUtils::generate_seed();
    }
  }

  return EXIT_SUCCESS;
}

int run_gpu_bandwidth_mode(int argc, char* argv[]) {
  GpuBandwidthConfig config;
  int parse_status = EXIT_FAILURE;
  try {
    parse_status = parse_gpu_bandwidth_arguments(argc, argv, config);
  } catch (const std::exception& error) {
    report_gpu_command_exception(error.what());
    return EXIT_FAILURE;
  } catch (...) {
    report_gpu_command_exception("");
    return EXIT_FAILURE;
  }
  if (parse_status != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (config.help_printed) {
    return EXIT_SUCCESS;
  }

  std::optional<JsonOutputSession> output_session;
  try {
    output_session.emplace(make_json_output_target(
        config.output_file, JsonFilePathPolicy::PreserveRaw));
  } catch (const std::exception& error) {
    report_json_output_boundary_failure(
        config.output_file,
        Messages::error_json_output_initialization_failed(error.what()));
    return EXIT_FAILURE;
  } catch (...) {
    report_json_output_boundary_failure(
        config.output_file,
        Messages::error_json_output_initialization_failed(""));
    return EXIT_FAILURE;
  }

  int run_status = EXIT_FAILURE;
  GpuRunResult result;
  try {
    print_runtime_banner();

    result.main_thread_qos = prepare_main_thread_benchmark_qos();
    BenchmarkSignalMaskGuard signal_guard;
    std::unique_ptr<GpuBackend> backend = create_metal_gpu_backend();
    if (!backend) {
      std::cerr << Messages::error_prefix()
                << Messages::error_gpu_run_failed("backend-factory-failed")
                << std::endl;
      return EXIT_FAILURE;
    }

    std::cout << Messages::msg_running_gpu_bandwidth() << std::endl;
    ProgressReporter progress;
    GpuRunnerTestHooks hooks;
    hooks.progress = &progress;
    run_status = run_gpu_bandwidth_suite(
        config, *backend, result, *output_session, hooks);
    progress.clear();

    bool any_result = false;
    for (const GpuOperationAggregate& aggregate : result.aggregates) {
      any_result = any_result || aggregate.headline_gb_s.has_value();
    }
    if (any_result) {
      const std::string device_name =
          result.backend_initialization.device.device_name.empty()
              ? Messages::gpu_unknown_device_name()
              : result.backend_initialization.device.device_name;
      std::cout << Messages::report_gpu_bandwidth_header(
                       device_name, config.loop_count,
                       config.loop_count > 1)
                << std::endl;
      for (const GpuOperationAggregate& aggregate : result.aggregates) {
        if (!aggregate.headline_gb_s.has_value()) {
          continue;
        }
        const bool is_copy = aggregate.operation == GpuOperation::Copy;
        std::string operation =
            gpu_operation_to_string(aggregate.operation);
        operation[0] = static_cast<char>(std::toupper(operation[0]));
        std::cout << Messages::report_gpu_bandwidth_value(
                         operation, *aggregate.headline_gb_s, is_copy)
                  << std::endl;
      }
      const bool repeatability_available =
          result.aggregates[0].values_gb_s.size() >= 3 &&
          result.aggregates[1].values_gb_s.size() >= 3 &&
          result.aggregates[2].values_gb_s.size() >= 3;
      std::cout << Messages::report_gpu_bandwidth_repeatability(
                       result.aggregates[0]
                           .statistics.coefficient_of_variation_pct,
                       result.aggregates[1]
                           .statistics.coefficient_of_variation_pct,
                       result.aggregates[2]
                           .statistics.coefficient_of_variation_pct,
                       repeatability_available)
                << std::endl;
      std::cout << Messages::report_gpu_bandwidth_interpretation_note()
                << std::endl;
      std::cout.flush();

      for (const GpuOperationAggregate& aggregate : result.aggregates) {
        if (aggregate.stability_quality == "noisy") {
          std::cerr << Messages::warning_prefix()
                    << Messages::warning_gpu_high_cv(
                           gpu_operation_to_string(aggregate.operation),
                           aggregate.statistics.coefficient_of_variation_pct,
                           Constants::GPU_STREAMING_CV_WARNING_PCT)
                    << std::endl;
        }
        const GpuWorkPlan& plan =
            result.work_plans[static_cast<size_t>(aggregate.operation)];
        if (plan.valid) {
          std::string warning_quality;
          for (const GpuMeasurement& measurement : result.measurements) {
            if (measurement.operation != aggregate.operation ||
                measurement.status != GpuMeasurementStatus::Measured ||
                measurement.duration_quality == "within-target-window") {
              continue;
            }
            warning_quality = measurement.duration_quality;
            break;
          }
          if (!warning_quality.empty()) {
            std::cerr << Messages::warning_prefix()
                      << Messages::warning_gpu_duration_quality(
                             gpu_operation_to_string(aggregate.operation),
                             warning_quality)
                      << std::endl;
          }
        }
      }
      if (!result.operation_order_balance_complete) {
        std::cerr << Messages::warning_prefix()
                  << Messages::warning_gpu_order_not_balanced()
                  << std::endl;
      }
      const bool environment_warning =
          std::find(result.quality_warnings.begin(),
                    result.quality_warnings.end(),
                    "environment-not-nominal") !=
          result.quality_warnings.end();
      if (environment_warning) {
        std::cerr << Messages::warning_prefix()
                  << Messages::warning_gpu_environment_not_nominal()
                  << std::endl;
      }
      if (result.allocation.exceeds_recommended_working_set) {
        std::cerr << Messages::warning_prefix()
                  << Messages::warning_gpu_recommended_working_set_exceeded()
                  << std::endl;
      }
    }

    if (output_session->kind() == JsonOutputKind::File &&
        result.reason_code != "checkpoint-write-failed") {
      std::cout << Messages::msg_results_saved_to(config.output_file)
                << std::endl;
    }
    if (result.status == GpuRunStatus::Interrupted) {
      std::cout << Messages::msg_interrupted_by_user() << std::endl;
    } else if (run_status != EXIT_SUCCESS) {
      std::cerr << Messages::error_prefix()
                << Messages::error_gpu_run_failed(result.reason_code)
                << std::endl;
    }
  } catch (const std::exception& error) {
    report_gpu_command_exception(error.what());
    run_status = EXIT_FAILURE;
  } catch (...) {
    report_gpu_command_exception("");
    run_status = EXIT_FAILURE;
  }

  if (output_session->kind() == JsonOutputKind::Stdout &&
      !result.timestamp.empty() &&
      write_gpu_stdout_final(*output_session, config, result) !=
          EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  return run_status;
}
