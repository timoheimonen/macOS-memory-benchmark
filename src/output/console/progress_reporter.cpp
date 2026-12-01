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
 * @file progress_reporter.cpp
 * @brief Synchronous single-line terminal progress reporter implementation
 * @author Timo Heimonen <timo.heimonen@proton.me>
 * @date 2026
 */

#include "output/console/progress_reporter.h"
#include "output/console/messages/messages_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <utility>

namespace {

bool stderr_is_interactive_tty() noexcept {
  if (isatty(STDERR_FILENO) != 1) {
    return false;
  }
  const char* term = std::getenv("TERM");
  if (term != nullptr && std::string_view(term) == "dumb") {
    return false;
  }
  return true;
}

double default_steady_clock_seconds() noexcept {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double>(now).count();
}

const std::string& phase_label(ProgressPhase phase) {
  switch (phase) {
    case ProgressPhase::Preparing:
      return Messages::progress_phase_preparing();
    case ProgressPhase::Calibrating:
      return Messages::progress_phase_calibrating();
    case ProgressPhase::WarmingUp:
      return Messages::progress_phase_warming_up();
    case ProgressPhase::Measuring:
      return Messages::progress_phase_measuring();
  }
  return Messages::progress_phase_measuring();
}

std::string format_duration(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0.0) {
    return "00:00";
  }
  const double clamped_seconds = std::min(seconds, 359999.0);
  const unsigned long long total_sec =
      static_cast<unsigned long long>(clamped_seconds);
  const unsigned long long hours = total_sec / 3600ULL;
  const unsigned long long minutes = (total_sec % 3600ULL) / 60ULL;
  const unsigned long long secs = total_sec % 60ULL;

  std::ostringstream oss;
  if (hours > 0) {
    oss << hours << ':' << std::setw(2) << std::setfill('0') << minutes << ':'
        << std::setw(2) << std::setfill('0') << secs;
  } else {
    oss << std::setw(2) << std::setfill('0') << minutes << ':' << std::setw(2)
        << std::setfill('0') << secs;
  }
  return oss.str();
}

size_t utf8_visible_width(std::string_view text) noexcept {
  size_t count = 0;
  for (unsigned char ch : text) {
    if ((ch & 0xC0u) != 0x80u) {
      ++count;
    }
  }
  return count;
}

std::string slice_utf8_codepoints(std::string_view text, size_t max_codepoints) {
  if (max_codepoints == 0) {
    return {};
  }
  size_t codepoints = 0;
  size_t byte_end = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(text[i]);
    if ((ch & 0xC0u) != 0x80u) {
      if (codepoints == max_codepoints) {
        break;
      }
      ++codepoints;
    }
    byte_end = i + 1;
  }
  return std::string(text.substr(0, byte_end));
}

std::string truncate_utf8(std::string_view text, size_t max_cols) {
  if (max_cols == 0 || utf8_visible_width(text) <= max_cols) {
    return std::string(text);
  }
  if (max_cols <= 3) {
    return slice_utf8_codepoints(text, max_cols);
  }
  std::string out = slice_utf8_codepoints(text, max_cols - 3);
  out.append("...");
  return out;
}

}  // namespace

ProgressReporter::ProgressReporter()
    : output_(std::cerr),
      enabled_(stderr_is_interactive_tty()),
      auto_width_(true),
      min_update_interval_sec_(kDefaultMinUpdateIntervalSeconds) {
  start_time_sec_ = now_seconds();
  phase_start_time_sec_ = start_time_sec_;
}

ProgressReporter::ProgressReporter(std::ostream& output,
                                   bool enabled,
                                   ClockFn clock,
                                   size_t max_width,
                                   double min_update_interval_sec)
    : output_(output),
      enabled_(enabled),
      auto_width_(false),
      clock_(std::move(clock)),
      max_width_(max_width),
      min_update_interval_sec_(min_update_interval_sec) {
  start_time_sec_ = now_seconds();
  phase_start_time_sec_ = start_time_sec_;
}

ProgressReporter::~ProgressReporter() {
  clear();
}

void ProgressReporter::set_prefix(std::string prefix) {
  prefix_ = std::move(prefix);
}

void ProgressReporter::clear_prefix() noexcept {
  prefix_.clear();
}

void ProgressReporter::start_determinate(size_t total,
                                         bool show_eta,
                                         ProgressPhase phase) {
  (void)total;
  determinate_phase_ = phase;
  show_eta_ = show_eta;
  phase_start_time_sec_ = now_seconds();
  last_render_time_sec_.reset();
}

void ProgressReporter::indeterminate(ProgressPhase phase,
                                     std::string_view detail) {
  if (!enabled_) {
    return;
  }
  const double now = now_seconds();
  if (!should_render(phase, now)) {
    return;
  }

  static constexpr char kFrames[] = {'|', '/', '-', '\\'};
  const char frame = kFrames[frame_index_ % (sizeof(kFrames) / sizeof(kFrames[0]))];
  ++frame_index_;

  std::string body;
  body.push_back(frame);
  body.push_back(' ');
  body.append(phase_label(phase));
  if (!detail.empty()) {
    body.append(": ");
    body.append(detail);
  }
  body.append(" | ");
  body.append(format_duration(now - start_time_sec_));

  render_line(prepend_prefix(body), phase, now);
}

void ProgressReporter::phase_step(ProgressPhase phase,
                                  size_t current,
                                  size_t total,
                                  std::string_view detail) {
  if (!enabled_) {
    return;
  }
  const double now = now_seconds();
  if (!should_render(phase, now)) {
    return;
  }

  static constexpr char kFrames[] = {'|', '/', '-', '\\'};
  const char frame = kFrames[frame_index_ % (sizeof(kFrames) / sizeof(kFrames[0]))];
  ++frame_index_;

  std::ostringstream oss;
  oss << frame << ' ' << phase_label(phase);
  if (total > 0) {
    oss << " (" << current << '/' << total << ')';
  }
  if (!detail.empty()) {
    oss << ": " << detail;
  }
  oss << " | " << format_duration(now - start_time_sec_);

  render_line(prepend_prefix(oss.str()), phase, now);
}

void ProgressReporter::update(size_t completed,
                              size_t total,
                              std::string_view detail) {
  if (!enabled_) {
    return;
  }
  if (total == 0) {
    indeterminate(determinate_phase_, detail);
    return;
  }

  const double now = now_seconds();
  if (!should_render(determinate_phase_, now)) {
    return;
  }

  const size_t clamped = std::min(completed, total);
  const size_t pct = (clamped * 100U) / total;
  const size_t filled = (clamped * kDefaultBarWidth) / total;
  const size_t empty = kDefaultBarWidth - filled;

  std::ostringstream oss;
  oss << '[';
  for (size_t i = 0; i < filled; ++i) {
    oss << "\xE2\x96\x88";
  }
  for (size_t i = 0; i < empty; ++i) {
    oss << "\xE2\x96\x91";
  }
  oss << "] " << std::setw(3) << pct << "% (" << clamped << '/' << total << ')';
  if (!detail.empty()) {
    oss << " | " << detail;
  }
  oss << " | " << format_duration(now - start_time_sec_);

  const double phase_elapsed = now - phase_start_time_sec_;
  if (show_eta_ && clamped > 0 && clamped < total &&
      phase_elapsed >= kDefaultEtaMinElapsedSeconds) {
    const double rate = static_cast<double>(clamped) / phase_elapsed;
    if (std::isfinite(rate) && rate > 0.0) {
      const double remaining = static_cast<double>(total - clamped) / rate;
      if (std::isfinite(remaining) && remaining >= 0.0) {
        oss << " | " << Messages::progress_eta_suffix(format_duration(remaining));
      }
    }
  }

  render_line(prepend_prefix(oss.str()), determinate_phase_, now);
}

void ProgressReporter::clear() noexcept {
  last_render_time_sec_.reset();
  if (!enabled_ || rendered_width_ == 0) {
    return;
  }
  try {
    output_ << '\r' << std::string(rendered_width_, ' ') << '\r' << std::flush;
  } catch (...) {
  }
  rendered_width_ = 0;
}

double ProgressReporter::now_seconds() const {
  if (clock_) {
    return clock_();
  }
  return default_steady_clock_seconds();
}

size_t ProgressReporter::effective_max_width() const noexcept {
  if (!auto_width_) {
    return max_width_;
  }
  struct winsize ws {};
  if (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 1) {
    return static_cast<size_t>(ws.ws_col) - 1;
  }
  return 79;
}

bool ProgressReporter::should_render(ProgressPhase phase,
                                     double now) const noexcept {
  if (!last_render_time_sec_.has_value()) {
    return true;
  }
  if (phase != last_rendered_phase_) {
    return true;
  }
  if (min_update_interval_sec_ <= 0.0) {
    return true;
  }
  return (now - *last_render_time_sec_) >= min_update_interval_sec_;
}

void ProgressReporter::render_line(const std::string& line,
                                   ProgressPhase phase,
                                   double now) noexcept {
  try {
    if (&output_ == &std::cerr && rendered_width_ == 0) {
      std::cout.flush();
    }
    const size_t width_limit = effective_max_width();
    const std::string truncated =
        width_limit > 0 ? truncate_utf8(line, width_limit) : line;
    const size_t vis_width = utf8_visible_width(truncated);
    const size_t pad =
        (rendered_width_ > vis_width) ? (rendered_width_ - vis_width) : 0;
    output_ << '\r' << truncated << std::string(pad, ' ') << std::flush;
    rendered_width_ = vis_width;
    last_render_time_sec_ = now;
    last_rendered_phase_ = phase;
  } catch (...) {
  }
}

std::string ProgressReporter::prepend_prefix(std::string_view body) const {
  if (prefix_.empty()) {
    return std::string(body);
  }
  std::string out;
  out.reserve(prefix_.size() + 3 + body.size());
  out.append(prefix_);
  out.append(" | ");
  out.append(body);
  return out;
}
