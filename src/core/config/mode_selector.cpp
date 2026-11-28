// Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

/**
 * @file mode_selector.cpp
 * @brief Primary benchmark mode pre-scan implementation
 */

#include "core/config/mode_selector.h"

#include "core/config/cli_parser.h"
#include "core/config/constants.h"
#include "core/config/sweep_utils.h"
#include "core/memory/memory_utils.h"
#include "output/console/messages/messages_api.h"
#include "output/console/output_printer.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

struct ModeOption {
  PrimaryBenchmarkMode mode;
  const char* short_option;
  const char* long_option;
};

constexpr std::array<ModeOption, 7> kModeOptions{{
    {PrimaryBenchmarkMode::CpuBandwidth, "-B", "--cpu-bandwidth"},
    {PrimaryBenchmarkMode::CpuLatency, "-L", "--cpu-latency"},
    {PrimaryBenchmarkMode::Patterns, "-P", "--patterns"},
    {PrimaryBenchmarkMode::AnalyzeTlb, "-T", "--analyze-tlb"},
    {PrimaryBenchmarkMode::AnalyzeCoreToCore, "-C", "--analyze-core2core"},
    {PrimaryBenchmarkMode::GpuBandwidth, "-G", "--gpu-bandwidth"},
    {PrimaryBenchmarkMode::LlmMemory, "-M", "--llm-memory"},
}};

enum GeneralOptionId {
  GEN_OPT_NON_CACHEABLE = 1,
  GEN_OPT_HELP,
  GEN_OPT_ITERATIONS,
  GEN_OPT_BUFFER_SIZE,
  GEN_OPT_COUNT,
  GEN_OPT_LATENCY_SAMPLES,
  GEN_OPT_LATENCY_STRIDE,
  GEN_OPT_LATENCY_CHAIN_MODE,
  GEN_OPT_LATENCY_TLB_LOCALITY,
  GEN_OPT_CACHE_SIZE,
  GEN_OPT_THREADS,
  GEN_OPT_OUTPUT,
  GEN_OPT_SEED,
  GEN_OPT_SWEEP,
  GEN_OPT_SWEEP_MAX_RUNS,
};

constexpr std::array<CliOptionSpec, 15> kGeneralOptionSpecs{{
    {GEN_OPT_NON_CACHEABLE, "-u", "--non-cacheable", CliOptionValueKind::None, CliOptionArity::Single},
    {GEN_OPT_HELP, "-h", "--help", CliOptionValueKind::None, CliOptionArity::Single},
    {GEN_OPT_ITERATIONS, "-i", "--iterations", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_BUFFER_SIZE, "-b", "--buffer-size", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_COUNT, "-r", "--count", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_LATENCY_SAMPLES, "-n", "--latency-samples", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_LATENCY_STRIDE, "-s", "--latency-stride-bytes", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_LATENCY_CHAIN_MODE, "-m", "--latency-chain-mode", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
    {GEN_OPT_LATENCY_TLB_LOCALITY, "-l", "--latency-tlb-locality-kb", CliOptionValueKind::RequiredValue,
     CliOptionArity::Single},
    {GEN_OPT_CACHE_SIZE, "-k", "--cache-size", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_THREADS, "-t", "--threads", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_OUTPUT, "-o", "--output", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_SEED, nullptr, "--seed", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
    {GEN_OPT_SWEEP, "-S", "--sweep", CliOptionValueKind::RequiredValue, CliOptionArity::Repeatable},
    {GEN_OPT_SWEEP_MAX_RUNS, "-X", "--sweep-max-runs", CliOptionValueKind::RequiredValue, CliOptionArity::Single},
}};

long long parse_signed_decimal_or_throw(const std::string& value) {
  long long parsed = 0;
  const StrictIntegerParseStatus status = parse_strict_signed_decimal(value, parsed);
  if (status != StrictIntegerParseStatus::Success) {
    throw std::out_of_range(strict_signed_decimal_error_reason(status));
  }
  return parsed;
}

uint64_t parse_unsigned_decimal_or_throw(const std::string& value) {
  uint64_t parsed = 0;
  const StrictIntegerParseStatus status = parse_strict_unsigned_decimal(value, parsed);
  if (status != StrictIntegerParseStatus::Success) {
    throw std::out_of_range(strict_unsigned_decimal_error_reason(status));
  }
  return parsed;
}

void validate_buffer_size_mb_or_throw(const std::string& value) {
  unsigned long parsed = 0;
  long long negative_value = 0;
  const StrictNonNegativeUlongStatus status =
      parse_strict_nonnegative_ulong(value, parsed, negative_value);
  switch (status) {
    case StrictNonNegativeUlongStatus::Success:
      return;
    case StrictNonNegativeUlongStatus::Negative:
      throw std::out_of_range(Messages::error_buffersize_invalid(
          negative_value, std::numeric_limits<unsigned long>::max()));
    case StrictNonNegativeUlongStatus::OutOfRange:
      throw std::out_of_range(Messages::reason_unsigned_integer_out_of_range());
    case StrictNonNegativeUlongStatus::Invalid:
      throw std::out_of_range(Messages::reason_signed_integer_invalid());
  }
  throw std::out_of_range(Messages::reason_signed_integer_invalid());
}

bool is_valid_tlb_density_token(const std::string& value) {
  return value == "low" || value == "medium" || value == "high";
}

void validate_general_sweep_spec(const std::string& spec_text) {
  const ParsedSweepText parsed_text = parse_sweep_text(spec_text);
  const std::string& key = parsed_text.key;

  const bool known_key =
      key == "buffer-size" || key == "cache-size" || key == "threads" ||
      key == "latency-tlb-locality-kb" || key == "latency-stride-bytes" ||
      key == "latency-chain-mode" || key == "tlb-density";
  if (!known_key) {
    throw std::invalid_argument(Messages::reason_unsupported_sweep_parameter(key));
  }

  for (const std::string& raw_value : parsed_text.values) {
    if (key == "latency-chain-mode") {
      LatencyChainMode mode = LatencyChainMode::Auto;
      if (!latency_chain_mode_from_string(raw_value, mode)) {
        throw std::out_of_range(Messages::error_latency_chain_mode_invalid());
      }
    } else if (key == "tlb-density") {
      if (!is_valid_tlb_density_token(raw_value)) {
        throw std::out_of_range(Messages::reason_tlb_density_invalid());
      }
    } else if (key == "buffer-size") {
      validate_buffer_size_mb_or_throw(raw_value);
    } else {
      const long long parsed = parse_signed_decimal_or_throw(raw_value);
      if (key == "cache-size") {
        if (parsed < 0 || parsed > Constants::MAX_CACHE_SIZE_KB ||
            (parsed > 0 && parsed < Constants::MIN_CACHE_SIZE_KB)) {
          throw std::out_of_range(Messages::error_cache_size_invalid(
              Constants::MIN_CACHE_SIZE_KB,
              Constants::MAX_CACHE_SIZE_KB,
              Constants::MAX_CACHE_SIZE_KB / 1024));
        }
      } else if (key == "threads") {
        if (parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
          throw std::out_of_range(Messages::error_threads_invalid(
              parsed, 1, std::numeric_limits<int>::max()));
        }
      } else if (key == "latency-tlb-locality-kb") {
        const long long max_locality_kb =
            static_cast<long long>(std::numeric_limits<size_t>::max() / Constants::BYTES_PER_KB);
        if (parsed < 0 || parsed > max_locality_kb) {
          throw std::out_of_range(Messages::error_latency_tlb_locality_invalid(parsed, max_locality_kb));
        }
      } else if (key == "latency-stride-bytes" && parsed <= 0) {
        throw std::out_of_range(Messages::error_latency_stride_invalid(
            parsed, 1, std::numeric_limits<long long>::max()));
      }
    }
  }
}

int handle_no_primary_mode_invocation_impl(int argc, char* argv[]) {
  if (argc <= 1 || argv == nullptr) {
    print_help(cli_program_name(argc, argv));
    return EXIT_SUCCESS;
  }

  const CliParseResult parsed = parse_cli_options(argc, argv, kGeneralOptionSpecs);
  if (!parsed.ok) {
    std::cerr << Messages::error_prefix() << format_cli_parse_error(parsed) << std::endl;
    return EXIT_FAILURE;
  }

  bool help_requested = false;
  bool seed_seen = false;

  for (const CliParsedOption& opt : parsed.options) {
    try {
      switch (opt.id) {
        case GEN_OPT_NON_CACHEABLE:
          break;
        case GEN_OPT_HELP:
          help_requested = true;
          break;
        case GEN_OPT_ITERATIONS: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll <= 0 || val_ll > std::numeric_limits<int>::max()) {
            throw std::out_of_range(
                Messages::error_iterations_invalid(val_ll, 1, std::numeric_limits<int>::max()));
          }
          break;
        }
        case GEN_OPT_BUFFER_SIZE:
          validate_buffer_size_mb_or_throw(opt.value);
          break;
        case GEN_OPT_COUNT: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll <= 0 || val_ll > std::numeric_limits<int>::max()) {
            throw std::out_of_range(
                Messages::error_count_invalid(val_ll, 1, std::numeric_limits<int>::max()));
          }
          break;
        }
        case GEN_OPT_LATENCY_SAMPLES: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll <= 0 || val_ll > std::numeric_limits<int>::max()) {
            throw std::out_of_range(
                Messages::error_latency_samples_invalid(val_ll, 1, std::numeric_limits<int>::max()));
          }
          break;
        }
        case GEN_OPT_LATENCY_STRIDE: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll <= 0) {
            throw std::out_of_range(
                Messages::error_latency_stride_invalid(val_ll, 1, std::numeric_limits<long long>::max()));
          }
          break;
        }
        case GEN_OPT_LATENCY_CHAIN_MODE: {
          LatencyChainMode parsed_mode = LatencyChainMode::Auto;
          if (!latency_chain_mode_from_string(opt.value, parsed_mode)) {
            throw std::out_of_range(Messages::error_latency_chain_mode_invalid());
          }
          break;
        }
        case GEN_OPT_LATENCY_TLB_LOCALITY: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          const long long max_locality_kb =
              static_cast<long long>(std::numeric_limits<size_t>::max() / Constants::BYTES_PER_KB);
          if (val_ll < 0 || val_ll > max_locality_kb) {
            throw std::out_of_range(
                Messages::error_latency_tlb_locality_invalid(val_ll, max_locality_kb));
          }
          break;
        }
        case GEN_OPT_CACHE_SIZE: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll < 0 || val_ll > Constants::MAX_CACHE_SIZE_KB ||
              (val_ll > 0 && val_ll < Constants::MIN_CACHE_SIZE_KB)) {
            throw std::out_of_range(Messages::error_cache_size_invalid(
                Constants::MIN_CACHE_SIZE_KB,
                Constants::MAX_CACHE_SIZE_KB,
                Constants::MAX_CACHE_SIZE_KB / 1024));
          }
          break;
        }
        case GEN_OPT_THREADS: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll <= 0 || val_ll > std::numeric_limits<int>::max()) {
            throw std::out_of_range(
                Messages::error_threads_invalid(val_ll, 1, std::numeric_limits<int>::max()));
          }
          break;
        }
        case GEN_OPT_OUTPUT:
          break;
        case GEN_OPT_SEED:
          (void)parse_unsigned_decimal_or_throw(opt.value);
          seed_seen = true;
          break;
        case GEN_OPT_SWEEP:
          validate_general_sweep_spec(opt.value);
          break;
        case GEN_OPT_SWEEP_MAX_RUNS: {
          const long long val_ll = parse_signed_decimal_or_throw(opt.value);
          if (val_ll <= 0) {
            throw std::out_of_range(Messages::reason_positive_integer());
          }
          break;
        }
        default:
          break;
      }
    } catch (const std::invalid_argument& e) {
      std::cerr << Messages::error_prefix()
                << Messages::error_invalid_value(opt.matched_name, opt.value, e.what())
                << std::endl;
      return EXIT_FAILURE;
    } catch (const std::out_of_range& e) {
      std::cerr << Messages::error_prefix()
                << Messages::error_invalid_value(opt.matched_name, opt.value, e.what())
                << std::endl;
      return EXIT_FAILURE;
    }
  }

  if (help_requested) {
    print_help(cli_program_name(argc, argv));
    return EXIT_SUCCESS;
  }

  if (seed_seen) {
    std::cerr << Messages::error_prefix() << Messages::error_seed_requires_supported_mode() << std::endl;
    return EXIT_FAILURE;
  }

  std::cerr << Messages::error_prefix() << Messages::error_missing_primary_mode() << std::endl;
  return EXIT_FAILURE;
}

}  // namespace

PrimaryModeSelection select_primary_benchmark_mode(int argc, char* argv[]) {
  PrimaryModeSelection selection;
  if (argc <= 1 || argv == nullptr) {
    return selection;
  }

  std::array<bool, kModeOptions.size()> seen{};

  for (int argument_index = 1; argument_index < argc; ++argument_index) {
    if (argv[argument_index] == nullptr) {
      continue;
    }

    const std::string_view token(argv[argument_index]);
    // Space-separated value-taking options consume one raw token that may
    // look like a primary-mode flag (e.g. `-o -G`, `--buffer-size -G`,
    // `--sweep -T`). Skip that value; the owning parser validates it.
    if (token.find('=') == std::string_view::npos && is_known_cli_value_option(token)) {
      if (argument_index + 1 < argc) {
        ++argument_index;
      }
      continue;
    }

    const std::string_view long_option_name = extract_long_option_name(token);
    for (size_t mode_index = 0; mode_index < kModeOptions.size(); ++mode_index) {
      const ModeOption& option = kModeOptions[mode_index];
      if (token != option.short_option && long_option_name != option.long_option) {
        continue;
      }
      if (!seen[mode_index]) {
        seen[mode_index] = true;
        selection.selected_options.emplace_back(option.long_option);
        if (selection.selected_options.size() == 1) {
          selection.mode = option.mode;
        } else {
          selection.mode = PrimaryBenchmarkMode::Conflict;
        }
      }
      break;
    }
  }

  return selection;
}

int handle_no_primary_mode_invocation(int argc, char* argv[]) {
  try {
    return handle_no_primary_mode_invocation_impl(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception("Argument parsing", error.what())
              << std::endl;
  } catch (...) {
    std::cerr << Messages::error_prefix()
              << Messages::error_command_execution_exception("Argument parsing", "")
              << std::endl;
  }
  return EXIT_FAILURE;
}
