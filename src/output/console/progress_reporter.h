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
 * @file progress_reporter.h
 * @brief Synchronous single-line terminal progress reporter for benchmark modes
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 *
 * Provides a zero-background-thread, TTY-aware single-line progress bar and
 * phase indicator written to stderr between timed benchmark windows.
 */

#ifndef PROGRESS_REPORTER_H
#define PROGRESS_REPORTER_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>

/** High-level execution phase shown on the progress line. */
enum class ProgressPhase : uint8_t {
  Preparing = 0,
  Calibrating,
  WarmingUp,
  Measuring,
};

/**
 * @brief Synchronous single-line TTY progress bar and phase indicator.
 *
 * The default constructor binds `std::cerr` and enables rendering only when
 * `stderr` is an interactive TTY (`isatty(STDERR_FILENO) == 1` and `TERM` is
 * not `"dumb"`). The injectable constructor accepts any `std::ostream` and
 * deterministic clock for unit testing. Calls must be serialized by the caller
 * and invoked strictly outside timed measurement windows.
 */
class ProgressReporter {
 public:
  using ClockFn = std::function<double()>;

  static constexpr size_t kDefaultBarWidth = 16;
  static constexpr double kDefaultMinUpdateIntervalSeconds = 0.15;
  static constexpr double kDefaultEtaMinElapsedSeconds = 0.5;

  ProgressReporter();
  ProgressReporter(std::ostream& output,
                   bool enabled,
                   ClockFn clock = {},
                   size_t max_width = 0,
                   double min_update_interval_sec = 0.0);
  ~ProgressReporter();

  ProgressReporter(const ProgressReporter&) = delete;
  ProgressReporter& operator=(const ProgressReporter&) = delete;

  /** @return `true` when progress output is active. */
  bool enabled() const noexcept { return enabled_; }

  /** Set a persistent prefix (e.g. `"Sweep 2/6"`) prepended to all lines. */
  void set_prefix(std::string prefix);

  /** Clear any persistent prefix. */
  void clear_prefix() noexcept;

  /**
   * @brief Begin a determinate phase (resets phase timer and throttle state).
   * @param total Total planned work units for ETA and percentage calculation.
   * @param show_eta Whether to display estimated remaining time when available.
   * @param phase Phase label associated with subsequent `update()` calls.
   */
  void start_determinate(size_t total,
                         bool show_eta = true,
                         ProgressPhase phase = ProgressPhase::Measuring);

  /**
   * @brief Render an indeterminate spinner line for the given phase.
   * @param phase Current execution phase.
   * @param detail Optional short context label.
   */
  void indeterminate(ProgressPhase phase, std::string_view detail = {});

  /**
   * @brief Render a spinner line with a step counter `(current/total)`.
   * @param phase Current execution phase.
   * @param current 1-based step index (or current count).
   * @param total Total steps in this phase (omitted when 0).
   * @param detail Optional short context label.
   */
  void phase_step(ProgressPhase phase,
                  size_t current,
                  size_t total,
                  std::string_view detail = {});

  /**
   * @brief Render a determinate progress bar for `completed` of `total` units.
   * @param completed Completed units (clamped to `total`).
   * @param total Total units; if 0, falls back to `indeterminate()`.
   * @param detail Optional short context label.
   */
  void update(size_t completed, size_t total, std::string_view detail = {});

  /** @brief Erase any rendered line and reset throttle state. Safe repeatedly. */
  void clear() noexcept;

 private:
  double now_seconds() const;
  size_t effective_max_width() const noexcept;
  bool should_render(ProgressPhase phase, double now) const noexcept;
  void render_line(const std::string& line,
                   ProgressPhase phase,
                   double now) noexcept;
  std::string prepend_prefix(std::string_view body) const;

  std::ostream& output_;
  bool enabled_ = false;
  bool auto_width_ = false;
  ClockFn clock_;
  size_t max_width_ = 0;
  double min_update_interval_sec_ = 0.0;

  double start_time_sec_ = 0.0;
  double phase_start_time_sec_ = 0.0;
  std::optional<double> last_render_time_sec_;
  ProgressPhase last_rendered_phase_ = ProgressPhase::Preparing;
  ProgressPhase determinate_phase_ = ProgressPhase::Measuring;
  bool show_eta_ = true;

  std::string prefix_;
  size_t frame_index_ = 0;
  size_t rendered_width_ = 0;
};

/**
 * @brief RAII guard ensuring `ProgressReporter::clear()` runs on scope exit.
 */
class ScopedProgressClear {
 public:
  explicit ScopedProgressClear(ProgressReporter* reporter) noexcept
      : reporter_(reporter) {}
  ~ScopedProgressClear() {
    if (reporter_ != nullptr) {
      reporter_->clear();
    }
  }

  ScopedProgressClear(const ScopedProgressClear&) = delete;
  ScopedProgressClear& operator=(const ScopedProgressClear&) = delete;

 private:
  ProgressReporter* reporter_ = nullptr;
};

#endif  // PROGRESS_REPORTER_H
