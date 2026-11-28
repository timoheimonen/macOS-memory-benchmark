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
 * @file tlb_output.cpp
 * @brief Console help output for standalone `-T` / `--analyze-tlb` mode
 */

#include "tlb_analysis/tlb_output.h"

#include "core/config/constants.h"
#include "core/config/version.h"

void print_tlb_analysis_help(const char* prog_name, std::ostream& os) {
  const char* program =
      (prog_name != nullptr && prog_name[0] != '\0') ? prog_name : "memory_benchmark";
  os << "macOS Memory Benchmark v" << SOFTVERSION << "\n\n"
     << "Usage: " << program << " -T [options]\n"
     << "       " << program << " --analyze-tlb [options]\n\n"
     << "TLB Analysis Mode Options:\n"
     << "  -T, --analyze-tlb                 Run standalone audited TLB analysis (schema 5)\n"
     << "  -D, --tlb-density <level>         Runtime profile: low, medium (default), high\n"
     << "  -s, --latency-stride-bytes <B>    Pointer stride in bytes, 8-byte aligned <= page size (default: "
     << Constants::LATENCY_STRIDE_BYTES << ")\n"
     << "  -m, --latency-chain-mode <mode>   Chain mode: auto (default), random-box, same-random-in-box, diff-random-in-box\n"
     << "                                    (global-random is rejected)\n"
     << "      --seed <uint64>               Explicit 64-bit base seed (0 allowed)\n"
     << "  -o, --output <target>             Write schema-5 JSON to file, or '-' for stdout JSON\n"
     << "  -S, --sweep <key=v1,v2,...>       Parameter sweep (keys: tlb-density, latency-stride-bytes, latency-chain-mode)\n"
     << "  -X, --sweep-max-runs <n>          Maximum generated sweep runs (default: "
     << Constants::DEFAULT_ANALYZE_TLB_SWEEP_MAX_RUNS << ")\n"
     << "  -h, --help                        Display this help message and exit\n";
}
