#!/usr/bin/env python3
# Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end Tier 1-4 acceptance test suite for standalone --analyze-core2core (-C).

Usage:
  python3 tests/test_core_to_core_e2e_acceptance.py [--binary ./memory_benchmark] [--list] [-v]
  MEMORY_BENCHMARK_BIN=./memory_benchmark python3 -m unittest -v tests/test_core_to_core_e2e_acceptance.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "script-examples"
CORE_TO_CORE_VERIFIER = SCRIPT_DIR / "verify_core_to_core_result.py"

CORE_TO_CORE_METHODOLOGY = "core2core-v4-arm64-calibrated-balanced-128b-audited"

EXPECTED_TOP_LEVEL_KEYS = (
    "schema_version",
    "mode",
    "methodology_version",
    "component_identities",
    "software",
    "build_manifest",
    "configuration",
    "timing",
    "scenarios",
    "status",
    "reason_code",
    "results_complete",
    "run_accepted",
    "counters",
    "interruption_requested",
    "scenario_order_balance_complete",
    "diagnostic",
    "interpretation",
    "checkpoint_lifecycle",
    "environment",
    "quality_warnings",
    "execution_time_sec",
)

EXPECTED_COMPONENT_IDENTITIES = {
    "version": "core2core-components-v1",
    "asm_protocol_version": "core2core-arm64-ldar-stlr-128b-v1",
    "schedule_policy": "cyclic-latin-square-across-count-loops",
    "run_policy_version": "bounded-loop-snapshots-v1",
}

EXPECTED_SCENARIO_NAMES = ("no_affinity_hint", "same_affinity_tag", "different_affinity_tags")

DEFAULT_RUN_TIMEOUT_SEC = 180
INTERRUPT_TIMEOUT_SEC = 30
U64_MASK = (1 << 64) - 1


def resolve_binary_path(raw_path: str | None = None) -> Path:
    """Resolve the target binary path without touching or building anything."""
    candidate = (
        raw_path
        if raw_path is not None
        else (
            os.environ.get("MEMORY_BENCHMARK_BIN")
            or os.environ.get("MEMBENCH_BINARY")
            or "./memory_benchmark"
        )
    )
    path = Path(candidate)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (REPO_ROOT / path).resolve()


def validate_executable_binary(binary_path: Path) -> str | None:
    """Return an error string if binary_path is missing or not executable, else None."""
    if not binary_path.exists():
        return f"Target binary does not exist: {binary_path}"
    if not binary_path.is_file():
        return f"Target binary path is not a regular file: {binary_path}"
    if not os.access(binary_path, os.X_OK):
        return f"Target binary is not executable: {binary_path}"
    return None


class E2EAcceptanceTestCase(unittest.TestCase):
    """Base TestCase providing binary validation, subprocess execution, and verifier oracles."""

    binary_path: Path

    def setUp(self) -> None:
        self.binary_path = resolve_binary_path()
        err = validate_executable_binary(self.binary_path)
        if err is not None:
            self.fail(err)

    def run_binary(
        self,
        args: list[str],
        *,
        cwd: Path,
        timeout: int = DEFAULT_RUN_TIMEOUT_SEC,
    ) -> subprocess.CompletedProcess[str]:
        err = validate_executable_binary(self.binary_path)
        if err is not None:
            self.fail(err)
        return subprocess.run(
            [str(self.binary_path), *args],
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    def run_binary_and_interrupt(
        self,
        args: list[str],
        *,
        cwd: Path,
        sig: int,
        wait_for_marker: str | None = None,
        wait_for_output_timeout: float = 15.0,
        post_signal_delay: float = 0.25,
    ) -> subprocess.CompletedProcess[str]:
        """Launch binary, wait until marker or runtime output appears, deliver sig, and capture shutdown."""
        err = validate_executable_binary(self.binary_path)
        if err is not None:
            self.fail(err)

        proc = subprocess.Popen(
            [str(self.binary_path), *args],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        sel = selectors.DefaultSelector()
        assert proc.stdout is not None and proc.stderr is not None
        sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        saw_ready = False
        deadline = time.monotonic() + wait_for_output_timeout
        try:
            while time.monotonic() < deadline and proc.poll() is None:
                events = sel.select(timeout=0.05)
                for key, _ in events:
                    chunk = os.read(key.fd, 4096).decode("utf-8", errors="replace")
                    if not chunk:
                        try:
                            sel.unregister(key.fileobj)
                        except KeyError:
                            pass
                        continue
                    if key.data == "stdout":
                        stdout_chunks.append(chunk)
                    else:
                        stderr_chunks.append(chunk)
                    if wait_for_marker is None:
                        saw_ready = True
                    else:
                        combined = "".join(stdout_chunks) + "".join(stderr_chunks)
                        if wait_for_marker in combined:
                            saw_ready = True
                if saw_ready:
                    time.sleep(post_signal_delay)
                    break

            if not saw_ready:
                proc.kill()
                rem_out, rem_err = proc.communicate(timeout=5)
                stdout_chunks.append(rem_out or "")
                stderr_chunks.append(rem_err or "")
                self.fail(
                    f"Did not observe marker {wait_for_marker!r} within {wait_for_output_timeout}s\n"
                    f"stdout:\n{''.join(stdout_chunks)}\nstderr:\n{''.join(stderr_chunks)}"
                )

            if proc.poll() is None:
                proc.send_signal(sig)
            else:
                self.fail(
                    "Process exited before interruption signal could be delivered "
                    f"(rc={proc.returncode}, args={args})\n"
                    f"stdout:\n{''.join(stdout_chunks)}\nstderr:\n{''.join(stderr_chunks)}"
                )

            try:
                rem_out, rem_err = proc.communicate(timeout=INTERRUPT_TIMEOUT_SEC)
                if rem_out:
                    stdout_chunks.append(rem_out)
                if rem_err:
                    stderr_chunks.append(rem_err)
            except subprocess.TimeoutExpired:
                proc.kill()
                rem_out, rem_err = proc.communicate(timeout=5)
                if rem_out:
                    stdout_chunks.append(rem_out)
                if rem_err:
                    stderr_chunks.append(rem_err)
                self.fail(f"Process hung after receiving signal {sig}: {args}")
        finally:
            sel.close()

        return subprocess.CompletedProcess(
            args=[str(self.binary_path), *args],
            returncode=proc.returncode,
            stdout="".join(stdout_chunks),
            stderr="".join(stderr_chunks),
        )

    def assert_run_succeeded(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        if proc.returncode != 0:
            self.fail(
                f"Expected exit 0 ({context}), got {proc.returncode}\n"
                f"cmd: {proc.args}\n"
                f"stdout tail:\n{proc.stdout[-3000:]}\n"
                f"stderr tail:\n{proc.stderr[-3000:]}"
            )

    def assert_run_rejected(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        self.assertGreater(
            proc.returncode,
            0,
            f"Expected clean non-zero exit without signal crash ({context}), got {proc.returncode}\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}",
        )
        self.assertTrue(
            bool(proc.stderr.strip()),
            f"Expected diagnostic error on stderr ({context}), got empty stderr\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-2000:]}",
        )

    def assert_graceful_interruption(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        self.assertGreaterEqual(
            proc.returncode,
            0,
            f"Expected clean graceful-interruption exit without uncaught signal ({context}), got {proc.returncode}\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}",
        )

    def assert_atomic_json_file(self, json_path: Path) -> dict:
        self.assertTrue(json_path.is_file(), f"Expected JSON output file: {json_path}")
        tmp_path = Path(f"{json_path}.tmp")
        self.assertFalse(tmp_path.exists(), f"Leftover atomic temp file exists: {tmp_path}")
        return json.loads(json_path.read_text(encoding="utf-8"))

    def assert_stdout_json_transport(self, proc: subprocess.CompletedProcess[str], cwd: Path) -> dict:
        self.assertFalse((cwd / "-").exists(), "Unexpected literal '-' file created in cwd")
        self.assertFalse((cwd / "-.tmp").exists(), "Unexpected '-.tmp' file created in cwd")
        stdout_text = proc.stdout.strip()
        self.assertTrue(stdout_text, "Expected JSON on stdout for -o -, got empty stdout")
        try:
            doc = json.loads(stdout_text)
        except json.JSONDecodeError as exc:
            self.fail(
                f"Expected pure single JSON document on stdout for -o -, got decode error: {exc}\n"
                f"stdout:\n{proc.stdout[:2000]}\nstderr:\n{proc.stderr[:2000]}"
            )
        self.assertIsInstance(doc, dict)
        self.assertTrue(proc.stderr.strip(), "Expected human log output on stderr for -o -")
        return doc

    def invoke_verifier(
        self,
        verifier_script: Path,
        json_path: Path,
        *,
        expected_exit: int = 0,
        binary_path: Path | None = None,
        include_binary: bool = True,
        require_raw_timing: bool = True,
        extra_args: list[str] | None = None,
    ) -> dict:
        self.assertTrue(verifier_script.is_file(), f"Missing verifier script: {verifier_script}")
        cmd = [sys.executable, str(verifier_script), str(json_path)]
        if include_binary:
            target_bin = binary_path if binary_path is not None else self.binary_path
            cmd.extend(["--binary", str(target_bin)])
        if require_raw_timing:
            cmd.append("--require-raw-timing")
        if extra_args:
            cmd.extend(extra_args)

        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            timeout=DEFAULT_RUN_TIMEOUT_SEC,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            expected_exit,
            f"Verifier exit mismatch for {verifier_script.name} on {json_path}\n"
            f"cmd: {cmd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        try:
            verdict = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f"Expected JSON verdict from {verifier_script.name}, got: {proc.stdout}\n{exc}")
        self.assertIsInstance(verdict, dict)
        return verdict

    def verify_c2c_json(
        self,
        json_path: Path,
        *,
        expected_exit: int = 0,
        expected_consistent: bool | None = True,
        expected_accepted: bool = True,
        require_raw_timing: bool = True,
        include_binary: bool = True,
        binary_path: Path | None = None,
        extra_args: list[str] | None = None,
    ) -> dict:
        verdict = self.invoke_verifier(
            CORE_TO_CORE_VERIFIER,
            json_path,
            expected_exit=expected_exit,
            binary_path=binary_path,
            include_binary=include_binary,
            require_raw_timing=require_raw_timing,
            extra_args=extra_args,
        )
        self.assertIs(verdict["artifact_consistent"], expected_consistent)
        self.assertIs(verdict["run_accepted"], expected_accepted)
        if expected_exit == 0:
            self.assertEqual(verdict["checks"]["checksum"], "unavailable")
            if require_raw_timing:
                self.assertEqual(verdict["checks"]["timing"], "cpu-raw-ticks")
            if include_binary:
                self.assertEqual(verdict["checks"]["build"], "binary-bound")
        return verdict


class Tier1CoreToCoreFeatureTests(E2EAcceptanceTestCase):
    """Tier 1: Help isolation, Schema-3 defaults, count/samples variants, and transports."""

    def test_t1_help_variants_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-help-") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-C", "-h"],
                ["--analyze-core2core", "--help"],
                ["-C", "-h", "-o", "-"],
                ["--analyze-core2core", "--output=should_not_exist.json", "--help"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_succeeded(proc, f"help {args}")
                    self.assertEqual(proc.stderr.strip(), "")
                    self.assertIn("Usage:", proc.stdout)
                    self.assertIn(CORE_TO_CORE_METHODOLOGY, proc.stdout)
                    self.assertNotIn("Running standalone core-to-core", proc.stdout)
                    self.assertEqual(list(cwd.iterdir()), [])

    def test_t1_direct_default_file_schema3_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-default-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "default_c2c.json"
            proc = self.run_binary(["-C", "-o", str(out)], cwd=cwd)
            self.assert_run_succeeded(proc, "default -C")
            doc = self.assert_atomic_json_file(out)

            self.assertEqual(set(doc.keys()), set(EXPECTED_TOP_LEVEL_KEYS))
            self.assertEqual(doc["schema_version"], 3)
            self.assertEqual(doc["mode"], "analyze_core2core")
            self.assertEqual(doc["methodology_version"], CORE_TO_CORE_METHODOLOGY)
            self.assertEqual(doc["component_identities"], EXPECTED_COMPONENT_IDENTITIES)
            self.assertEqual(doc["configuration"]["loop_count"], 3)
            self.assertEqual(doc["configuration"]["latency_samples"], 1000)
            self.assertEqual(
                doc["configuration"]["resolved_sources"],
                {"count": "default", "latency_samples": "default"},
            )
            self.assertEqual(doc["status"], "complete")
            self.assertTrue(doc["results_complete"])
            self.assertTrue(doc["run_accepted"])
            self.assertTrue(doc["scenario_order_balance_complete"])
            self.assertEqual(tuple(s["name"] for s in doc["scenarios"]), EXPECTED_SCENARIO_NAMES)
            for loop_idx in range(3):
                order = [None, None, None]
                for s_idx, scen in enumerate(doc["scenarios"]):
                    rec = scen["loop_records"][loop_idx]
                    order[rec["order_position"]] = s_idx
                self.assertEqual(order, [(loop_idx + p) % 3 for p in range(3)])

            life = doc["checkpoint_lifecycle"]
            self.assertEqual(life["snapshot_interval_loops"], 1)
            self.assertEqual(life["prior_file_writer_attempts"], 2)
            self.assertEqual(life["prior_successful_file_writes"], 2)
            self.assertFalse(life["checkpoint_failed"])
            self.assertEqual(life["current_request"], "terminal")
            self.assertIs(doc["interpretation"]["hard_pinning_supported"], False)
            self.assertIs(doc["interpretation"]["affinity_tags_are_hints"], True)
            self.assertEqual(doc["interpretation"]["shared_state_isolation_bytes"], 128)

            self.verify_c2c_json(out)

    def test_t1_count_one_two_three_and_zero_samples(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-counts-") as tmpdir:
            cwd = Path(tmpdir)
            cases = (
                (1, 0, False),
                (2, 3, False),
                (3, 5, True),
            )
            for count, samples, expected_balanced in cases:
                with self.subTest(count=count, samples=samples):
                    out = cwd / f"c2c_r{count}_n{samples}.json"
                    proc = self.run_binary(["-C", "-r", str(count), "-n", str(samples), "-o", str(out)], cwd=cwd)
                    self.assert_run_succeeded(proc, f"-r {count} -n {samples}")
                    doc = self.assert_atomic_json_file(out)
                    self.assertIs(doc["scenario_order_balance_complete"], expected_balanced)
                    if expected_balanced:
                        self.assertNotIn("scenario-order-not-balanced", doc["quality_warnings"])
                    else:
                        self.assertIn("scenario-order-not-balanced", doc["quality_warnings"])
                    for scen in doc["scenarios"]:
                        self.assertEqual(scen["completed_loops"], count)
                        self.assertEqual(len(scen["samples_ns"]["values"]), count * samples)
                        if samples == 0:
                            self.assertIsNone(scen["samples_ns"]["statistics"])
                            for rec in scen["loop_records"]:
                                self.assertEqual(rec["sample_window_delta_ticks"], [])
                    self.verify_c2c_json(out)

    def test_t1_transports_stdout_console_only_inline_equals_and_flag_shaped(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-transports-") as tmpdir:
            cwd = Path(tmpdir)

            # 1. Exact -o - stdout JSON + stderr human log
            proc_stdout = self.run_binary(["-C", "-r", "1", "-n", "2", "-o", "-"], cwd=cwd)
            self.assert_run_succeeded(proc_stdout, "stdout transport")
            doc_stdout = self.assert_stdout_json_transport(proc_stdout, cwd)
            self.assertEqual(doc_stdout["configuration"]["output_file"], "-")
            self.assertEqual(doc_stdout["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0)
            stdout_file = cwd / "captured_stdout.json"
            stdout_file.write_text(proc_stdout.stdout, encoding="utf-8")
            self.verify_c2c_json(stdout_file)

            # 2. Console-only (no -o)
            console_cwd = cwd / "console_only"
            console_cwd.mkdir()
            proc_console = self.run_binary(["-C", "-r", "1", "-n", "1"], cwd=console_cwd)
            self.assert_run_succeeded(proc_console, "console only")
            self.assertIn("--- Core-to-Core Token-Handoff Protocol Report ---", proc_console.stdout)
            self.assertEqual(list(console_cwd.iterdir()), [])

            # 3. Long inline equals syntax
            inline_out = cwd / "inline_c2c.json"
            proc_inline = self.run_binary(
                ["--analyze-core2core", "--count=2", "--latency-samples=2", f"--output={inline_out}"],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_inline, "inline equals")
            doc_inline = self.assert_atomic_json_file(inline_out)
            self.assertEqual(doc_inline["configuration"]["loop_count"], 2)
            self.assertEqual(doc_inline["configuration"]["latency_samples"], 2)
            self.verify_c2c_json(inline_out)

            # 4. Flag-shaped file targets: -o -B and -o ./-
            for target_name in ("-B", "./-"):
                with self.subTest(target_name=target_name):
                    target_cwd = cwd / f"target_{'dash' if target_name == './-' else 'B'}"
                    target_cwd.mkdir()
                    proc_flag = self.run_binary(["-C", "-r", "1", "-n", "1", "-o", target_name], cwd=target_cwd)
                    self.assert_run_succeeded(proc_flag, f"flag-shaped {target_name}")
                    expected_file = target_cwd / ("-" if target_name == "./-" else target_name)
                    doc_flag = self.assert_atomic_json_file(expected_file)
                    self.assertEqual(doc_flag["configuration"]["output_file"], target_name)
                    self.verify_c2c_json(expected_file)


class Tier2CoreToCoreBoundaryAndSweepTests(E2EAcceptanceTestCase):
    """Tier 2: Parameter sweeps, stdout sweep, boundary max-runs, Mach ticks, and --max-work."""

    def test_t2_sweep_single_and_cartesian_and_stdout_and_max_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-sweep-") as tmpdir:
            cwd = Path(tmpdir)

            # 1. Single-axis count sweep
            out_count = cwd / "sweep_count.json"
            proc_count = self.run_binary(["-C", "-S", "count=1,2", "-n", "1", "-o", str(out_count)], cwd=cwd)
            self.assert_run_succeeded(proc_count, "sweep count")
            self.verify_c2c_json(out_count)

            # 2. Single-axis latency-samples sweep
            out_samples = cwd / "sweep_samples.json"
            proc_samples = self.run_binary(
                ["-C", "-S", "latency-samples=0,2", "-r", "1", "-o", str(out_samples)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_samples, "sweep latency-samples")
            self.verify_c2c_json(out_samples)

            # 3. Cartesian 2x2 sweep
            out_cart = cwd / "sweep_cartesian.json"
            proc_cart = self.run_binary(
                ["-C", "-S", "count=1,2", "-S", "latency-samples=0,2", "-X", "4", "-o", str(out_cart)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_cart, "sweep cartesian")
            doc_cart = self.assert_atomic_json_file(out_cart)
            self.assertEqual(doc_cart["completed_runs"], 4)
            self.assertTrue(doc_cart["conclusions_valid"])
            for run in doc_cart["runs"]:
                nested = run["result"]
                self.assertEqual(nested["configuration"]["output_file"], "")
                self.assertEqual(nested["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0)
                self.assertEqual(
                    nested["configuration"]["resolved_sources"],
                    {"count": "sweep", "latency_samples": "sweep"},
                )
            self.verify_c2c_json(out_cart)

            # 4. Stdout sweep (-o -)
            proc_stdout_sw = self.run_binary(
                ["-C", "-S", "latency-samples=0,1", "-r", "1", "-X", "2", "-o", "-"],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_stdout_sw, "stdout sweep")
            doc_stdout_sw = self.assert_stdout_json_transport(proc_stdout_sw, cwd)
            self.assertEqual(doc_stdout_sw["configuration"]["mode"], "sweep")
            self.assertEqual(doc_stdout_sw["configuration"]["base_mode"], "analyze_core2core")
            sw_stdout_file = cwd / "sweep_stdout.json"
            sw_stdout_file.write_text(proc_stdout_sw.stdout, encoding="utf-8")
            self.verify_c2c_json(sw_stdout_file)

            # 5. Boundary --sweep-max-runs INT_MAX
            out_max = cwd / "sweep_intmax.json"
            proc_max = self.run_binary(
                ["-C", "-S", "latency-samples=0", "-r", "1", "-X", "2147483647", "-o", str(out_max)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_max, "sweep INT_MAX")
            doc_max = self.assert_atomic_json_file(out_max)
            self.assertEqual(doc_max["configuration"]["sweep_max_runs"], 2147483647)
            self.verify_c2c_json(out_max)

    def test_t2_raw_mach_timing_and_work_limit_exit_2(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-raw-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "raw_check.json"
            proc = self.run_binary(["-C", "-r", "2", "-n", "3", "-o", str(out)], cwd=cwd)
            self.assert_run_succeeded(proc, "raw Mach timing check")
            doc = self.assert_atomic_json_file(out)

            tb = doc["timing"]["mach_timebase"]
            numer = tb["numer"]
            denom = tb["denom"]
            self.assertGreater(numer, 0)
            self.assertGreater(denom, 0)

            for scen in doc["scenarios"]:
                cal_raw = scen["calibration_cpu_raw"]
                self.assertIsNotNone(cal_raw)
                cal_delta = (int(cal_raw["stop_ticks"]) - int(cal_raw["start_ticks"])) & U64_MASK
                self.assertEqual(int(cal_raw["delta_ticks"]), cal_delta)
                cal_ns = float(cal_delta) * float(numer) / float(denom)
                self.assertTrue(
                    math.isclose(scen["work_plan"]["calibration_elapsed_seconds"], cal_ns / 1e9, rel_tol=1e-12)
                )

                sw_rt = scen["work_plan"]["sample_window_round_trips"]
                h_rt = scen["work_plan"]["headline_round_trips"]
                for rec in scen["loop_records"]:
                    h_raw = rec["headline_cpu_raw"]
                    h_delta = (int(h_raw["stop_ticks"]) - int(h_raw["start_ticks"])) & U64_MASK
                    self.assertEqual(int(h_raw["delta_ticks"]), h_delta)
                    h_ns = float(h_delta) * float(numer) / float(denom)
                    self.assertTrue(math.isclose(rec["round_trip_ns"], h_ns / float(h_rt), rel_tol=1e-12))
                    self.assertTrue(math.isclose(rec["one_way_estimate_ns"], 0.5 * rec["round_trip_ns"], rel_tol=1e-12))

                    start_idx = rec["sample_window_range"]["start_index"]
                    for s_i, dt_str in enumerate(rec["sample_window_delta_ticks"]):
                        s_ns = float(int(dt_str)) * float(numer) / float(denom) / float(sw_rt)
                        self.assertTrue(
                            math.isclose(scen["samples_ns"]["values"][start_idx + s_i], s_ns, rel_tol=1e-12)
                        )

            self.verify_c2c_json(out)
            v_limit = self.verify_c2c_json(
                out,
                expected_exit=2,
                expected_consistent=None,
                expected_accepted=False,
                extra_args=["--max-work", "1"],
            )
            self.assertEqual(v_limit["reason_code"], "unsupported-work-limit")


class Tier3CoreToCoreNegativeAndPreflightTests(E2EAcceptanceTestCase):
    """Tier 3: Mutual exclusions, option whitelist, syntax/range errors, sweep preflight, and unwritable I/O."""

    def test_t3_mutual_exclusion_and_whitelist_enforcement(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-neg-wl-") as tmpdir:
            cwd = Path(tmpdir)
            bad_invocations = (
                ["-C", "-B"],
                ["-C", "-L"],
                ["-C", "-P"],
                ["-C", "-T"],
                ["-C", "-G"],
                ["-C", "-M"],
                ["--analyze-core2core", "--cpu-latency"],
                ["-C", "-b", "16"],
                ["-C", "-k", "64"],
                ["-C", "-t", "2"],
                ["-C", "-i", "2"],
                ["-C", "-s", "64"],
                ["-C", "-m", "auto"],
                ["-C", "-l", "16"],
                ["-C", "-D", "low"],
                ["-C", "--seed", "42"],
                ["-C", "-u"],
                ["-C", "--compare-locality"],
                ["-C", "--unknown-option"],
                ["-C", "--help", "--unknown"],
                ["--count", "2"],
                ["--latency-samples", "2"],
            )
            for args in bad_invocations:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"whitelist {args}")
                    self.assertEqual(proc.stdout, "")

    def test_t3_invalid_syntax_values_sweep_preflight_and_unwritable_io(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-neg-val-") as tmpdir:
            cwd = Path(tmpdir)
            out_unused = cwd / "should_not_exist.json"

            bad_direct = (
                ["-C", "-r", "0"],
                ["-C", "-r", "-1"],
                ["-C", "-r", "5x"],
                ["-C", "-r", "2147483648"],
                ["-C", "-n", "-1"],
                ["-C", "-n", "2x"],
                ["-C", "-n", "2147483648"],
                ["-C", "-X", "0"],
                ["-C", "-X", "-1"],
                ["--analyze-core2core=1"],
                ["-C", "--help=1"],
                ["-C", "-C"],
                ["-C", "--analyze-core2core"],
                ["-C", "-o"],
                ["-C", "-r", "1", "-r", "2"],
                ["-C", "-n", "1", "-n", "2"],
                ["-C", "-o", "a.json", "-o", "b.json"],
            )
            for args in bad_direct:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"direct invalid {args}")
                    self.assertEqual(proc.stdout, "")

            bad_sweeps = (
                ["-C", "-S", "count=1,2"],
                ["-C", "-S", "count=1,2", "-o", ""],
                ["-C", "-S", "count=1,2", "--output="],
                ["-C", "-r", "2", "-S", "count=1,2", "-o", str(out_unused)],
                ["-C", "-n", "2", "-S", "latency-samples=0,1", "-o", str(out_unused)],
                ["-C", "-S", "count=1", "-S", "count=2", "-o", str(out_unused)],
                ["-C", "-S", "count=", "-o", str(out_unused)],
                ["-C", "-S", "count=1,,2", "-o", str(out_unused)],
                ["-C", "-S", "count=0,1", "-o", str(out_unused)],
                ["-C", "-S", "latency-samples=-1,1", "-o", str(out_unused)],
                ["-C", "-S", "threads=1,2", "-o", str(out_unused)],
                ["-C", "-S", "count=1,2", "-S", "latency-samples=0,1", "-X", "3", "-o", str(out_unused)],
            )
            for args in bad_sweeps:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"sweep invalid {args}")
                    self.assertEqual(proc.stdout, "")
                    self.assertFalse(out_unused.exists())

            blocker = cwd / "not_a_dir"
            blocker.write_text("file", encoding="utf-8")
            proc_unwritable = self.run_binary(["-C", "-r", "1", "-n", "1", "-o", str(blocker / "out.json")], cwd=cwd)
            self.assert_run_rejected(proc_unwritable, "unwritable output")


class Tier4CoreToCoreFaultToleranceDeterminismAndTamperTests(E2EAcceptanceTestCase):
    """Tier 4: Graceful SIGINT/SIGTERM interruption, live tamper gates, strict JSON, and sibling help."""

    def test_t4_sigint_and_sigterm_mid_direct_run_graceful_interruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-sig-") as tmpdir:
            cwd = Path(tmpdir)
            for sig in (signal.SIGINT, signal.SIGTERM):
                with self.subTest(sig=sig.name):
                    out = cwd / f"interrupted_{sig.name}.json"
                    proc = self.run_binary_and_interrupt(
                        ["-C", "-r", "10", "-n", "5", "-o", str(out)],
                        cwd=cwd,
                        sig=sig,
                        wait_for_marker="[Loop 1/",
                        wait_for_output_timeout=15.0,
                        post_signal_delay=0.25,
                    )
                    self.assert_graceful_interruption(proc, f"direct {sig.name}")
                    doc = self.assert_atomic_json_file(out)
                    self.assertEqual(doc["status"], "interrupted")
                    self.assertEqual(doc["reason_code"], "interruption-requested")
                    self.assertIs(doc["interruption_requested"], True)
                    self.assertIs(doc["results_complete"], False)
                    self.assertIs(doc["run_accepted"], False)
                    self.assertIs(doc["scenario_order_balance_complete"], False)
                    self.verify_c2c_json(
                        out,
                        expected_exit=1,
                        expected_consistent=True,
                        expected_accepted=False,
                        require_raw_timing=False,
                    )

    def test_t4_sigint_mid_sweep_graceful_interruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-sweep-sig-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "sweep_interrupted.json"
            proc = self.run_binary_and_interrupt(
                ["-C", "-S", "count=2,3", "-S", "latency-samples=0,1", "-X", "4", "-o", str(out)],
                cwd=cwd,
                sig=signal.SIGINT,
                wait_for_marker="Sweep run 1/4",
                wait_for_output_timeout=15.0,
                post_signal_delay=0.5,
            )
            self.assert_graceful_interruption(proc, "sweep SIGINT")
            doc = self.assert_atomic_json_file(out)
            self.assertEqual(doc["configuration"]["mode"], "sweep")
            self.assertEqual(doc["configuration"]["base_mode"], "analyze_core2core")
            self.assertEqual(doc["status"], "interrupted")
            self.assertIs(doc["conclusions_valid"], False)
            self.verify_c2c_json(
                out,
                expected_exit=1,
                expected_consistent=True,
                expected_accepted=False,
                require_raw_timing=False,
            )

    @staticmethod
    def _strip_raw_timing(doc: dict) -> None:
        for scen in doc["scenarios"]:
            scen["calibration_cpu_raw"] = None
            for rec in scen["loop_records"]:
                rec["headline_cpu_raw"] = None

    def test_t4_live_direct_and_sweep_tamper_and_strict_json_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-tamper-") as tmpdir:
            cwd = Path(tmpdir)
            good = cwd / "good.json"
            proc = self.run_binary(["-C", "-r", "3", "-n", "3", "-o", str(good)], cwd=cwd)
            self.assert_run_succeeded(proc, "live tamper baseline")
            base_doc = self.assert_atomic_json_file(good)
            self.verify_c2c_json(good)

            # Wrong binary mismatch
            fake_bin = cwd / "other_binary"
            fake_bin.write_bytes(b"not-the-real-binary")
            fake_bin.chmod(0o755)
            v_bin = self.verify_c2c_json(
                good,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                binary_path=fake_bin,
            )
            self.assertEqual(v_bin["reason_code"], "binary-hash-mismatch")

            # Stripped raw timing
            no_raw = copy.deepcopy(base_doc)
            self._strip_raw_timing(no_raw)
            no_raw_path = cwd / "no_raw.json"
            no_raw_path.write_text(json.dumps(no_raw), encoding="utf-8")
            v_elapsed = self.verify_c2c_json(
                no_raw_path, expected_exit=0, expected_consistent=True, expected_accepted=True, require_raw_timing=False
            )
            self.assertEqual(v_elapsed["checks"]["timing"], "elapsed-only")
            v_req_raw = self.verify_c2c_json(
                no_raw_path, expected_exit=2, expected_consistent=None, expected_accepted=False, require_raw_timing=True
            )
            self.assertEqual(v_req_raw["reason_code"], "unsupported-missing-raw-timing")

            # Live direct tampers
            direct_tampers = (
                ("bad_head_ticks", lambda d: d["scenarios"][0]["loop_records"][0]["headline_cpu_raw"].update(delta_ticks="1"), "tick-delta-mismatch"),
                ("bad_cal_ticks", lambda d: d["scenarios"][0]["calibration_cpu_raw"].update(delta_ticks="1"), "tick-delta-mismatch"),
                ("bad_sample_ticks", lambda d: d["scenarios"][0]["loop_records"][0]["sample_window_delta_ticks"].__setitem__(0, "1"), "sample-timing-mismatch"),
                ("bad_rt", lambda d: d["scenarios"][0]["loop_records"][0].update(round_trip_ns=999.0), "latency-mismatch"),
                ("bad_ow", lambda d: d["scenarios"][0]["loop_records"][0].update(one_way_estimate_ns=999.0), "latency-mismatch"),
                ("bad_balance", lambda d: d.update(scenario_order_balance_complete=False), "order-balance-mismatch"),
                ("bad_ckpt_attempts", lambda d: d["checkpoint_lifecycle"].update(prior_file_writer_attempts=0, prior_successful_file_writes=0), "checkpoint-counts"),
                ("bad_accepted", lambda d: d.update(run_accepted=False), "run-acceptance-mismatch"),
            )
            for name, mut_fn, exp_reason in direct_tampers:
                with self.subTest(direct_tamper=name):
                    mut = copy.deepcopy(base_doc)
                    mut_fn(mut)
                    p = cwd / f"{name}.json"
                    p.write_text(json.dumps(mut), encoding="utf-8")
                    v = self.verify_c2c_json(p, expected_exit=1, expected_consistent=False, expected_accepted=False)
                    self.assertEqual(v["reason_code"], exp_reason)

            # Live sweep tampers
            sweep_good = cwd / "sweep_good.json"
            proc_sw = self.run_binary(["-C", "-S", "latency-samples=0,2", "-r", "1", "-o", str(sweep_good)], cwd=cwd)
            self.assert_run_succeeded(proc_sw, "live sweep tamper baseline")
            base_sweep = self.assert_atomic_json_file(sweep_good)
            self.verify_c2c_json(sweep_good)

            sweep_tampers = (
                ("bad_sw_conclusions", lambda s: s.update(conclusions_valid=False), "sweep-status-mismatch"),
                ("bad_sw_completed", lambda s: s.update(completed_runs=1), "sweep-completed-runs-mismatch"),
                ("bad_sw_rs", lambda s: s["runs"][0]["result"]["configuration"]["resolved_sources"].update(latency_samples="explicit"), "resolved-sources-invalid"),
            )
            for name, mut_fn, exp_reason in sweep_tampers:
                with self.subTest(sweep_tamper=name):
                    mut = copy.deepcopy(base_sweep)
                    mut_fn(mut)
                    p = cwd / f"{name}.json"
                    p.write_text(json.dumps(mut), encoding="utf-8")
                    v = self.verify_c2c_json(p, expected_exit=1, expected_consistent=False, expected_accepted=False)
                    self.assertEqual(v["reason_code"], exp_reason)

            # Strict JSON gates: duplicate key, NaN, depth > 64
            dup_path = cwd / "dup.json"
            dup_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            v_dup = self.verify_c2c_json(
                dup_path, expected_exit=1, expected_consistent=False, expected_accepted=False, include_binary=False, require_raw_timing=False
            )
            self.assertEqual(v_dup["reason_code"], "duplicate-json-key")

            nan_path = cwd / "nan.json"
            nan_path.write_text('{"schema_version": 3, "x": NaN}', encoding="utf-8")
            v_nan = self.verify_c2c_json(
                nan_path, expected_exit=1, expected_consistent=False, expected_accepted=False, include_binary=False, require_raw_timing=False
            )
            self.assertEqual(v_nan["reason_code"], "nonfinite-json-number")

            deep = {"tail": 1}
            for _ in range(70):
                deep = {"nest": deep}
            deep_path = cwd / "deep.json"
            deep_path.write_text(json.dumps(deep), encoding="utf-8")
            v_deep = self.verify_c2c_json(
                deep_path, expected_exit=2, expected_consistent=None, expected_accepted=False, include_binary=False, require_raw_timing=False
            )
            self.assertEqual(v_deep["reason_code"], "unsupported-structure-limit")

    def test_t4_sibling_modes_help_non_regression(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c2c-e2e-siblings-") as tmpdir:
            cwd = Path(tmpdir)
            for flag in ("-B", "-L", "-P", "-T", "-G", "-M"):
                with self.subTest(flag=flag):
                    proc = self.run_binary([flag, "-h"], cwd=cwd)
                    self.assert_run_succeeded(proc, f"sibling {flag} -h")
                    self.assertEqual(proc.stderr.strip(), "")
                    self.assertIn("Usage:", proc.stdout)


def iter_test_ids(suite: unittest.TestSuite) -> list[str]:
    ids: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(iter_test_ids(item))
        else:
            ids.append(item.id())
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier 1-4 core-to-core E2E acceptance suite.")
    parser.add_argument("--binary", help="Path to memory_benchmark binary (default: MEMORY_BENCHMARK_BIN or ./memory_benchmark)")
    parser.add_argument("--list", action="store_true", help="List discovered test cases without executing them")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose unittest output")
    args, remaining = parser.parse_known_args()

    if args.binary:
        os.environ["MEMORY_BENCHMARK_BIN"] = args.binary

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    if args.list:
        for test_id in iter_test_ids(suite):
            print(test_id)
        return 0

    verbosity = 2 if args.verbose else 1
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
