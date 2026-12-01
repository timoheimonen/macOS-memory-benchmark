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
 * @file messages_api.h
 * @brief Centralized message namespace for all application output strings
 *
 * This file declares the Messages namespace containing all user-facing text messages
 * used throughout the application. It provides a centralized location for managing:
 * - Error messages with consistent formatting and prefixes
 * - Warning messages for non-critical issues
 * - Informational messages for user guidance
 * - Configuration and result output formatting
 * - Statistical analysis output strings
 * - Pattern benchmark descriptive labels
 *
 * Centralizing messages improves maintainability, enables consistent error reporting,
 * and facilitates future internationalization efforts.
 *
 * @note All messages support dynamic content through function parameters
 * @note Constant messages are returned by reference for efficiency
 */

#ifndef MESSAGES_MESSAGES_API_H
#define MESSAGES_MESSAGES_API_H

#include <optional>
#include <cstddef>
#include <cstdint>
#include <string>

/**
 * @brief Centralized namespace for all text messages, error messages, and output strings
 *
 * The Messages namespace provides functions that return formatted strings for every
 * user-facing message in the application. This design ensures consistency in output
 * formatting and makes it easy to modify messages across the entire codebase.
 */
namespace Messages {

// --- Error Messages ---
const std::string& error_prefix();
std::string error_missing_value(const std::string& option);
std::string error_invalid_value(const std::string& option, const std::string& value, const std::string& reason);
std::string error_unknown_option(const std::string& option);
std::string error_duplicate_option(const std::string& option);
std::string error_option_does_not_take_value(const std::string& option);
std::string error_option_not_allowed_in_mode(const std::string& option,
                                             const std::string& allowed_options);
const std::string& error_missing_primary_mode();
const std::string& reason_signed_integer_invalid();
const std::string& reason_signed_integer_out_of_range();
const std::string& reason_unsigned_integer_invalid();
const std::string& reason_unsigned_integer_out_of_range();
const std::string& reason_positive_integer();
std::string reason_positive_int_range(long long max_val);
std::string reason_nonnegative_int_range(long long max_val);
const std::string& reason_tlb_density_invalid();
const std::string& reason_sweep_syntax();
const std::string& reason_sweep_empty_value();
std::string reason_unsupported_sweep_parameter(const std::string& parameter);
std::string reason_unsupported_core_to_core_sweep_parameter(const std::string& parameter);
std::string error_buffer_size_calculation(unsigned long size_mb);
std::string error_cache_size_invalid(long long min_kb, long long max_kb, long long max_mb);
std::string error_iterations_invalid(long long value, long long min_val, long long max_val);
std::string error_buffersize_invalid(long long value, unsigned long max_val);
std::string error_count_invalid(long long value, long long min_val, long long max_val);
std::string error_latency_samples_invalid(long long value, long long min_val, long long max_val);
std::string error_latency_stride_invalid(long long value, long long min_val, long long max_val);
std::string error_latency_stride_alignment(size_t value_bytes, size_t alignment_bytes);
std::string error_analyze_tlb_stride_exceeds_page(size_t stride_bytes, size_t page_size_bytes);
std::string error_latency_tlb_locality_invalid(long long value, long long max_val);
std::string error_latency_chain_mode_invalid();
std::string error_latency_chain_mode_requires_locality(const std::string& mode_name);
const std::string& error_analyze_tlb_global_random_unsupported();
std::string error_latency_tlb_locality_page_multiple(size_t value_kb, size_t page_size_kb);
std::string error_latency_tlb_locality_too_small_for_stride(size_t locality_bytes, size_t stride_bytes);
std::string error_threads_invalid(long long value, long long min_val, long long max_val);
const std::string& error_analyze_tlb_must_be_used_alone();
const std::string& error_seed_requires_supported_mode();
std::string error_duplicate_sweep_parameter(const std::string& parameter_name);
const std::string& error_analyze_core_to_core_must_be_used_alone();
std::string error_core_to_core_measurement_failed(const std::string& reason);
const std::string& error_tlb_analysis_insufficient_memory();
const std::string& error_tlb_analysis_timer_creation_failed();
const std::string& error_timer_creation_failed();
std::string error_tlb_analysis_invalid_measurement(size_t locality_kb, int loop_number);
std::string error_tlb_chain_setup_failed(size_t locality_kb,
                                         const std::string& layout,
                                         const std::string& build_status,
                                         const std::string& validation_status);
std::string error_mmap_failed(const std::string& buffer_name);
std::string error_madvise_failed(const std::string& buffer_name);
std::string error_munmap_failed();
std::string error_sysctlbyname_failed(const std::string& operation, const std::string& key);
std::string error_mach_timebase_info_failed(const std::string& error_details);
std::string error_file_write_failed(const std::string& file_path, const std::string& error_details);
std::string error_json_stdout_write_failed(const std::string& error_details);
const std::string& json_stdout_reason_stream_unavailable();
const std::string& json_stdout_reason_size_limit_exceeded();
const std::string& json_stdout_reason_write_failed();
const std::string& json_stdout_reason_flush_failed();
std::string error_json_output_initialization_failed(const std::string& error_details);
std::string error_json_payload_construction_failed(const std::string& error_details);
std::string error_command_execution_exception(const std::string& command_name,
                                              const std::string& error_details);
std::string error_file_permission_denied(const std::string& file_path);
std::string error_file_directory_creation_failed(const std::string& dir_path, const std::string& error_details);
std::string error_buffer_size_zero(const std::string& buffer_name);
std::string error_buffer_stride_invalid_latency_chain(size_t num_pointers, size_t buffer_size, size_t stride);
std::string error_mutually_exclusive_modes(const std::string& mode1, const std::string& mode2);
const std::string& error_gpu_bandwidth_must_be_used_alone();
std::string error_gpu_buffer_size_below_minimum(unsigned long requested_mb,
                                                unsigned long minimum_mb);
std::string error_gpu_iterations_exceed_limit(size_t requested,
                                              size_t maximum);
std::string error_gpu_run_failed(const std::string& reason_code);
const std::string& gpu_reason_positive_integer();
const std::string& gpu_reason_nonnegative_unsigned_long();
const std::string& error_llm_memory_must_be_used_alone();
std::string error_llm_memory_missing_required_option(
    const std::string& option);
std::string error_llm_memory_config_invalid(
    const std::string& reason_code);
std::string error_llm_memory_sweep_combination_invalid(
    size_t combination_index, size_t total_combinations,
    const std::string& combination_description);
std::string error_llm_memory_iterations_exceed_limit(size_t requested,
                                                     size_t maximum);
std::string error_llm_memory_run_failed(const std::string& reason_code);
const std::string& error_llm_paged_table_protection_failed();
const std::string& llm_memory_reason_positive_integer();
const std::string& llm_memory_reason_backend();
const std::string& llm_memory_reason_kv_element_bytes();
const std::string& llm_memory_reason_phase();
const std::string& llm_memory_reason_kv_layout();
const std::string& llm_memory_reason_platform_size_range();
const std::string& error_sweep_requires_parameter();
std::string error_sweep_too_many_runs(size_t run_count, size_t max_runs);
std::string error_sweep_parameter_not_allowed(const std::string& parameter_name, const std::string& mode_name);
std::string error_sweep_option_conflict(const std::string& option, const std::string& parameter_name);
const std::string& error_sweep_requires_output();
std::string error_sweep_nested_run_exception(const std::string& error_details);

// --- Warning Messages ---
const std::string& warning_prefix();
std::string warning_qos_failed(int code);
std::string warning_madvise_random_failed(const std::string& buffer_name, const std::string& error_msg);
std::string warning_tlb_mlock_failed(int error_code,
                                     const std::string& error_message);
const std::string& warning_core_count_detection_failed();
const std::string& warning_mach_host_self_failed();
std::string warning_host_page_size_failed(const std::string& error_details);
std::string warning_host_statistics64_failed(const std::string& error_details);
const std::string& warning_l1_cache_size_detection_failed();
const std::string& warning_l2_cache_size_detection_failed_m1();
const std::string& warning_l2_cache_size_detection_failed_m2_m3_m4_m5();
const std::string& warning_l2_cache_size_detection_failed_generic();
std::string warning_benchmark_high_cv(const std::string& metric_name,
                                      double cv_pct,
                                      double threshold_pct);

// --- Main Program Messages ---
std::string msg_done_total_time(double total_time_sec);
std::string msg_results_saved_to(const std::string& file_path);
const std::string& msg_running_tlb_analysis();
const std::string& msg_running_core_to_core_analysis();
const std::string& msg_running_gpu_bandwidth();
const std::string& gpu_unknown_device_name();
const std::string& msg_interrupted_by_user();
std::string msg_running_sweep(size_t run_count);
std::string msg_sweep_run_progress(size_t current_run, size_t total_runs);
std::string msg_core_to_core_scenario_progress(size_t current_loop,
                                               size_t total_loops,
                                               const std::string& scenario_name);
std::string msg_tlb_analysis_refinement_start(size_t point_count);
std::string msg_tlb_analysis_validation_start(size_t point_count);

// --- GPU and LLM memory-profile usage and report messages ---
std::string gpu_usage_options(const std::string& prog_name);
const std::string& llm_memory_command_name();
std::string llm_memory_usage_options(const std::string& prog_name);
std::string report_gpu_bandwidth_header(const std::string& device_name,
                                        size_t loop_count,
                                        bool median_headline);
std::string report_gpu_bandwidth_value(const std::string& operation,
                                       double value_gb_s,
                                       bool aggregate_copy_payload);
std::string report_gpu_bandwidth_repeatability(double read_cv_pct,
                                               double write_cv_pct,
                                               double copy_cv_pct,
                                               bool available);
const std::string& report_gpu_bandwidth_interpretation_note();
std::string warning_gpu_high_cv(const std::string& operation,
                                double cv_pct,
                                double threshold_pct);
const std::string& warning_gpu_order_not_balanced();
std::string warning_gpu_duration_quality(const std::string& operation,
                                         const std::string& quality);
const std::string& warning_gpu_environment_not_nominal();
const std::string& warning_gpu_recommended_working_set_exceeded();
std::string report_llm_memory_header(const std::string& backend,
                                     const std::string& phase,
                                     const std::string& work_unit_kind,
                                     const std::string& kv_layout);
std::string report_llm_memory_metal_backend(
    const std::string& device_name, uint64_t registry_id, bool apple7,
    bool unified, bool tier2, size_t max_buffer_length,
    uint64_t recommended_working_set);
std::string report_llm_memory_metal_resources(
    size_t weight_segments, size_t k_segments, size_t v_segments,
    size_t segment_capacity, size_t argument_encoded_length,
    size_t committed_bytes, size_t known_peak, size_t admitted_budget);
std::string report_llm_memory_metal_task(
    const std::string& scenario, const std::string& pipeline,
    size_t threadgroups, size_t threads_per_threadgroup,
    bool timing_evaluated, bool timing_valid, double gpu_elapsed_seconds,
    bool checksum_evaluated, bool checksum_valid, bool kv_write_applicable,
    bool kv_write_evaluated, bool kv_write_valid, bool canary_applicable,
    bool canary_evaluated, bool canary_valid);
std::string report_llm_memory_metal_grid(
    size_t owner_count, size_t owner_ordinals_per_threadgroup,
    size_t minimum_threadgroup_accounted_bytes,
    size_t maximum_threadgroup_accounted_bytes,
    size_t threadgroup_accounted_imbalance_bytes);
std::string report_llm_memory_work_unit_name(
    const std::string& work_unit_kind, bool plural);
std::string report_llm_memory_payload(
    const std::string& work_unit_name,
    size_t active_weight_bytes_per_work_unit,
    size_t kv_read_bytes_per_work_unit,
    size_t kv_write_bytes_per_work_unit);
std::string report_llm_memory_decode_geometry(
    size_t visible_context_tokens, double traffic_crossover_context_tokens);
std::string report_llm_memory_prefill_geometry(size_t prompt_tokens, size_t attention_query_tile_tokens,
                                               size_t tile_count, size_t attention_prefix_token_visits_per_sequence,
                                               std::optional<size_t> causal_token_pairs_per_sequence, std::optional<size_t> logical_attention_pairs,
                                               std::optional<size_t> logical_attention_fma_terms);
struct LlmPagedLayoutReportValues {
  size_t block_tokens = 0;
  size_t blocks_per_sequence = 0;
  size_t physical_blocks_per_layer = 0;
  size_t total_physical_blocks = 0;
  size_t block_bytes = 0;
  size_t terminal_block_tokens = 0;
  size_t terminal_valid_bytes = 0;
  size_t k_logical_bytes = 0;
  size_t k_physical_bytes = 0;
  size_t k_padding_bytes = 0;
  size_t v_logical_bytes = 0;
  size_t v_physical_bytes = 0;
  size_t v_padding_bytes = 0;
  size_t block_table_entries = 0;
  size_t block_table_bytes = 0;
  size_t block_table_page_rounded_bytes = 0;
  std::string permutation_version;
  uint64_t permutation_seed = 0;
  std::string permutation_sha256;
  std::string permutation_identity;
  size_t metadata_lookups_per_work_unit = 0;
  size_t metadata_bytes_per_work_unit = 0;
  size_t accounted_bytes_per_work_unit = 0;
  std::string work_unit_name;
};
std::string report_llm_memory_paged_layout(
    const LlmPagedLayoutReportValues& values);
std::string report_llm_memory_scenario_headline(
    const std::string& scenario_name, const std::string& work_unit_name,
    const std::string& plural_work_unit_name, double work_unit_latency_ms,
    double synthetic_memory_work_units_per_second,
    double effective_model_payload_gb_s,
    bool include_work_units_per_second);
/** Shared accepted-population payload distribution, with descriptive CV/MAD. */
std::string report_llm_memory_distribution(size_t count, double median, double minimum, double maximum,
                                           double cv_pct, double mad);
std::string report_llm_memory_scenario_name(
    const std::string& scenario_token);
std::string report_llm_memory_interpretation_note(
    const std::string& phase, const std::string& kv_layout,
    const std::string& work_unit_name);
std::string warning_llm_memory_high_cv(const std::string& scenario_token,
                                       double cv_pct,
                                       double threshold_pct);
const std::string& warning_llm_memory_order_not_balanced();
std::string warning_llm_memory_duration_quality(
    const std::string& scenario_token, const std::string& quality);
const std::string& warning_llm_memory_environment_not_nominal();
std::string warning_llm_memory_main_thread_qos_not_applied(int code);
const std::string& warning_llm_memory_worker_qos_not_applied();
std::string warning_llm_memory_weight_cache_dominant(
    size_t working_set_bytes, size_t l2_cache_bytes);
std::string warning_llm_memory_kv_cache_dominant(
    size_t working_set_bytes, size_t l2_cache_bytes);

// --- Core-to-Core Report Messages ---
const std::string& report_core_to_core_header();
const std::string& report_core_to_core_scheduler_note();
std::string report_core_to_core_cpu(const std::string& cpu_name);
std::string report_core_to_core_cores(int perf_cores, int eff_cores);
std::string report_core_to_core_loop_config(int loop_count,
                                            int sample_count,
                                            double headline_target_seconds,
                                            double headline_min_seconds,
                                            double headline_max_seconds,
                                            double sample_target_seconds);
std::string report_core_to_core_scenario_title(const std::string& scenario_name);
std::string report_core_to_core_measurement_status(const std::string& status,
                                                   const std::string& reason,
                                                   size_t completed_loops,
                                                   size_t planned_loops);
std::string report_core_to_core_work_plan(size_t calibration_round_trips,
                                         double calibration_round_trip_ns,
                                         size_t warmup_round_trips,
                                         size_t headline_round_trips,
                                         size_t sample_window_round_trips);
std::string report_core_to_core_round_trip(double round_trip_ns);
std::string report_core_to_core_one_way_estimate(double one_way_ns);
std::string report_core_to_core_headline_statistics(size_t loop_count);
std::string report_core_to_core_sample_statistics(size_t sample_count);
std::string report_core_to_core_hint_status(const std::string& thread_role,
                                            bool qos_applied,
                                            int qos_code,
                                            bool affinity_requested,
                                            bool affinity_applied,
                                            int affinity_code,
                                            int affinity_tag);

// --- TLB Analysis Report Messages ---
const std::string& report_tlb_header();
const std::string& report_tlb_settings_header();
std::string report_tlb_run_summary(const std::string& cpu_name,
                                   size_t page_size_bytes,
                                   size_t stride_bytes,
                                   const std::string& profile_name,
                                   const std::string& requested_chain_mode,
                                   const std::string& effective_chain_mode,
                                   uint64_t seed,
                                   bool user_specified_seed);
std::string report_tlb_resource_summary(size_t buffer_mb,
                                        bool buffer_locked,
                                        bool qos_requested,
                                        bool qos_applied,
                                        int qos_code,
                                        size_t memory_budget_mb,
                                        size_t estimated_peak_memory_bytes);
std::string report_tlb_sweep_plan(size_t start_locality_bytes,
                                  size_t end_locality_bytes,
                                  size_t point_count,
                                  bool large_comparison_enabled,
                                  size_t comparison_locality_bytes,
                                  size_t required_buffer_mb,
                                  size_t selected_buffer_mb);
const std::string& report_tlb_sweep_legend();
const std::string& report_tlb_quick_profile_note();
std::string report_tlb_paired_locality_progress(size_t current_index,
                                                size_t total_count,
                                                size_t locality_bytes,
                                                double spread_p50_ns,
                                                double packed_p50_ns,
                                                double translation_delta_p50_ns,
                                                size_t active_cache_line_footprint_bytes,
                                                bool short_cycle_diagnostic);
std::string report_tlb_work_estimate(const std::string& pass_name,
                                     size_t point_count,
                                     size_t min_rounds,
                                     size_t max_rounds,
                                     double estimated_min_duration_sec,
                                     double estimated_max_duration_sec);
std::string report_tlb_pass_completion(const std::string& pass_name,
                                       size_t rounds_completed,
                                       const std::string& completion_reason);
std::string report_tlb_fine_sweep(size_t added_points, size_t total_points);
std::string report_tlb_analysis_status(const std::string& status,
                                       size_t planned_points,
                                       size_t measured_points,
                                       bool conclusions_valid);
const std::string& report_tlb_l1_section();
const std::string& report_tlb_l2_section();
const std::string& report_tlb_private_cache_section();
std::string report_tlb_boundary_kb(size_t boundary_kb);
std::string report_tlb_inferred_size_entries(size_t entries);
std::string report_tlb_inferred_reach_entries(size_t entries);
std::string report_tlb_inferred_entries_range(size_t min_entries, size_t max_entries);
const std::string& report_tlb_private_cache_overlap();
std::string report_tlb_confidence(const std::string& confidence, double step_ns, double step_percent);
std::string report_tlb_statistical_confidence(const std::string& confidence,
                                              double effect_ns,
                                              double discovery_ci_lower_ns,
                                              double discovery_ci_upper_ns,
                                              double validation_ci_lower_ns,
                                              double validation_ci_upper_ns);
std::string report_tlb_private_cache_candidate(bool strong_private_cache_candidate);
std::string report_tlb_private_cache_interference(bool elevated_risk, size_t locality_kb);
std::string report_tlb_private_cache_l1_distance(size_t distance_kb, size_t distance_pages);
std::string report_tlb_large_locality_paired_comparison(
    size_t locality_bytes,
    double spread_p50_ns,
    double packed_p50_ns,
    double translation_delta_p50_ns,
    size_t spread_actual_pages,
    size_t packed_actual_pages,
    size_t unique_cache_lines,
    size_t active_cache_line_footprint_bytes);
std::string report_tlb_large_locality_paired_unavailable(size_t required_buffer_mb,
                                                         size_t selected_buffer_mb);
const std::string& report_tlb_large_locality_paired_interrupted();
std::string report_tlb_conclusions_unavailable(const std::string& status);
const std::string& report_tlb_not_detected();

// --- Usage/Help Messages ---
std::string usage_header(const std::string& version);
std::string usage_options(const std::string& prog_name);
std::string usage_example(const std::string& prog_name);

// --- Configuration Output Messages ---
std::string config_header(const std::string& version);
std::string config_copyright();
std::string config_license();

// --- Statistics Messages ---
std::string statistics_average(double value, int precision = 3);
std::string statistics_median_p50(double value, int precision = 3);
std::string statistics_p90(double value, int precision = 3);
std::string statistics_p95(double value, int precision = 3);
std::string statistics_p99(double value, int precision = 3);
std::string statistics_stddev(double value, int precision = 3);
std::string statistics_min(double value, int precision = 3);
std::string statistics_max(double value, int precision = 3);
std::string statistics_coefficient_of_variation(double value, int precision = 1);
std::string statistics_median_absolute_deviation(double value, int precision = 3);
std::string statistics_median_p50_from_samples(double value, size_t sample_count, int precision = 2);

// --- Progress Reporter Messages ---
const std::string& progress_phase_preparing();
const std::string& progress_phase_calibrating();
const std::string& progress_phase_warming_up();
const std::string& progress_phase_measuring();
std::string progress_eta_suffix(const std::string& formatted_remaining);
std::string progress_sweep_prefix(size_t current_run, size_t total_runs);
std::string progress_loop_detail(size_t current_loop,
                                 size_t total_loops,
                                 const std::string& item_label);
std::string progress_target_name(const std::string& target_token);
std::string progress_operation_name(const std::string& operation_token);
std::string progress_target_operation_label(
    const std::string& target_token,
    const std::string& operation_token);
std::string progress_pattern_name(const std::string& pattern_token);
std::string progress_pattern_operation_label(
    const std::string& pattern_token,
    const std::string& operation_token);
std::string progress_gpu_operation_label(const std::string& operation_token);
const std::string& progress_cpu_latency_preparing_locality();
std::string progress_cpu_latency_locality_round(size_t current_round,
                                                size_t total_rounds);
const std::string& progress_patterns_allocating_buffers();
const std::string& progress_patterns_initializing_source();
const std::string& progress_patterns_generating_random_indices();
const std::string& progress_gpu_initializing_metal();
const std::string& progress_gpu_allocating_buffers();
const std::string& progress_llm_planning_layout();
const std::string& progress_llm_initializing_backend();
const std::string& progress_llm_preparing_buffers();
const std::string& progress_tlb_allocating_buffer();
const std::string& progress_tlb_locking_buffer();
std::string progress_tlb_task_detail(const std::string& pass_name,
                                     size_t current_round,
                                     size_t max_rounds,
                                     size_t locality_kb);

} // namespace Messages

#endif // MESSAGES_MESSAGES_API_H
