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
 * @file tlb_output.h
 * @brief Console help output for standalone `-T` / `--analyze-tlb` mode
 */

#ifndef TLB_OUTPUT_H
#define TLB_OUTPUT_H

#include <ostream>

/** Print standalone `-T` / `--analyze-tlb` help text to `os`. */
void print_tlb_analysis_help(const char* prog_name, std::ostream& os);

#endif  // TLB_OUTPUT_H
