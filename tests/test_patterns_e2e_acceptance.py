#!/usr/bin/env python3
# Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end Tier 1-4 acceptance test suite for --patterns (-P).

Usage:
  python3 tests/test_patterns_e2e_acceptance.py [--binary ./memory_benchmark] [--list] [-v]
  MEMORY_BENCHMARK_BIN=./memory_benchmark python3 -m unittest -v tests/test_patterns_e2e_acceptance.py
"""

from __future__ import annotations

import argparse
import copy
import json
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
PATTERNS_VERIFIER = SCRIPT_DIR / "verify_patterns_result.py"
PATTERNS_METHODOLOGY = "patterns-v1-arm64-phase-calibrated-seeded-balanced"

DEFAULT_RUN_TIMEOUT_SEC = 180
INTERRUPT_TIMEOUT_SEC = 30


def resolve_binary_path(raw_path: str | None = None) -> Path:
    candidate = raw_path if raw_path is not None else os.environ.get("MEMORY_BENCHMARK_BIN", "./memory_benchmark")
    path = Path(candidate)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (REPO_ROOT / path).resolve()


def validate_executable_binary(binary_path: Path) -> str | None:
    if not binary_path.exists():
        return f"Target binary does not exist: {binary_path}"
    if not binary_path.is_file():
        return f"Target binary path is not a regular file: {binary_path}"
    if not os.access(binary_path, os.X_OK):
        return f"Target binary is not executable: {binary_path}"
    return None


class PatternsE2ETestCase(unittest.TestCase):
    binary_path: Path

    def setUp(self) -> None:
        self.binary_path = resolve_binary_path()
        err = validate_executable_binary(self.binary_path)
        if err is not None:
            self.fail(err)

    def make_tempdir(self, prefix: str) -> tempfile.TemporaryDirectory[str]:
        return tempfile.TemporaryDirectory(prefix=prefix, dir="/tmp")

    def run_binary(
        self,
        args: list[str],
        *,
        cwd: Path,
        timeout: int = DEFAULT_RUN_TIMEOUT_SEC,
    ) -> subprocess.CompletedProcess[str]:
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
        wait_for_output_timeout: float = 10.0,
        post_signal_delay: float = 0.75,
    ) -> subprocess.CompletedProcess[str]:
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

        saw_output = False
        deadline = time.monotonic() + wait_for_output_timeout
        try:
            while time.monotonic() < deadline and proc.poll() is None:
                for key, _ in sel.select(timeout=0.05):
                    chunk = os.read(key.fd, 4096).decode("utf-8", errors="replace")
                    if not chunk:
                        try:
                            sel.unregister(key.fileobj)
                        except KeyError:
                            pass
                        continue
                    (stdout_chunks if key.data == "stdout" else stderr_chunks).append(chunk)
                    saw_output = True
                if saw_output:
                    time.sleep(post_signal_delay)
                    break

            if proc.poll() is None:
                proc.send_signal(sig)
            else:
                self.fail(
                    f"Process exited before signal {sig} (rc={proc.returncode}, args={args})\n"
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
                proc.communicate(timeout=5)
                self.fail(f"Process hung after signal {sig}: {args}")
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
                f"cmd: {proc.args}\nstdout tail:\n{proc.stdout[-2000:]}\nstderr tail:\n{proc.stderr[-2000:]}"
            )

    def assert_run_rejected(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        self.assertGreater(
            proc.returncode,
            0,
            f"Expected clean non-zero exit ({context}), got {proc.returncode}\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-1500:]}\nstderr:\n{proc.stderr[-1500:]}",
        )
        self.assertTrue(proc.stderr.strip(), f"Expected stderr diagnostic ({context})")

    def assert_graceful_interruption(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        self.assertEqual(
            proc.returncode,
            0,
            f"Expected graceful interruption exit 0 ({context}), got {proc.returncode}\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-1500:]}\nstderr:\n{proc.stderr[-1500:]}",
        )

    def assert_atomic_json_file(self, json_path: Path) -> dict:
        self.assertTrue(json_path.is_file(), f"Missing JSON output: {json_path}")
        self.assertFalse(Path(f"{json_path}.tmp").exists(), f"Leftover temp file: {json_path}.tmp")
        return json.loads(json_path.read_text(encoding="utf-8"))

    def assert_stdout_json_transport(self, proc: subprocess.CompletedProcess[str], cwd: Path) -> dict:
        self.assertFalse((cwd / "-").exists())
        self.assertFalse((cwd / "-.tmp").exists())
        doc = json.loads(proc.stdout.strip())
        self.assertIsInstance(doc, dict)
        self.assertTrue(proc.stderr.strip())
        return doc

    def verify_patterns_json(
        self,
        json_path: Path,
        *,
        expected_exit: int = 0,
        expected_consistent: bool | None = True,
        expected_accepted: bool = True,
        binary_path: Path | None = None,
        require_raw_timing: bool = True,
    ) -> dict:
        cmd = [
            sys.executable,
            str(PATTERNS_VERIFIER),
            str(json_path),
            "--binary",
            str(binary_path if binary_path is not None else self.binary_path),
        ]
        if require_raw_timing:
            cmd.append("--require-raw-timing")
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
            f"Verifier exited {proc.returncode} (expected {expected_exit})\nstdout: {proc.stdout}\nstderr: {proc.stderr}",
        )
        verdict = json.loads(proc.stdout.strip())
        self.assertEqual(verdict["artifact_consistent"], expected_consistent, verdict)
        self.assertEqual(verdict["run_accepted"], expected_accepted, verdict)
        return verdict


# =============================================================================
# Tier 1: Core Feature Coverage
# =============================================================================


class Tier1PatternsFeatureTests(PatternsE2ETestCase):
    def test_t1_help_variants_exit_zero_without_runtime_banner(self) -> None:
        with self.make_tempdir("e2e_pat_help_") as tmp:
            cwd = Path(tmp)
            for args in (
                ["-P", "-h"],
                ["--patterns", "--help"],
                ["-P", "-h", "-o", "-"],
                ["--patterns", "--output=-", "--help"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_succeeded(proc, f"help {args}")
                    self.assertEqual(proc.stderr.strip(), "")
                    self.assertIn("Usage:", proc.stdout)
                    self.assertIn("--patterns", proc.stdout)
                    self.assertFalse((cwd / "-").exists())

    def test_t1_b1_skips_strided_2mb_and_b3_activates_all_seven_patterns(self) -> None:
        with self.make_tempdir("e2e_pat_b1_b3_") as tmp:
            cwd = Path(tmp)

            out_1 = cwd / "pat_b1.json"
            proc_1 = self.run_binary(
                ["-P", "-b", "1", "-t", "2", "-i", "2", "-r", "2", "--seed", "424242", "-o", str(out_1)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_1, "-P -b 1")
            doc_1 = self.assert_atomic_json_file(out_1)
            self.assertEqual(doc_1["schema_version"], 1)
            self.assertEqual(doc_1["mode"], "patterns")
            self.assertEqual(doc_1["methodology_version"], PATTERNS_METHODOLOGY)
            self.assertEqual(doc_1["resolved_plan"]["patterns"]["strided_2mb"]["status"], "skipped")
            self.assertEqual(len(doc_1["measurements"]), 2 * 6 * 3)
            self.verify_patterns_json(out_1)

            out_3 = cwd / "pat_b3.json"
            proc_3 = self.run_binary(
                ["-P", "-b", "3", "-t", "2", "-i", "2", "-r", "3", "--seed", "424242", "-o", str(out_3)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_3, "-P -b 3")
            doc_3 = self.assert_atomic_json_file(out_3)
            self.assertEqual(doc_3["resolved_plan"]["patterns"]["strided_2mb"]["status"], "active")
            self.assertTrue(doc_3["operation_order_balance_complete"])
            self.assertEqual(len(doc_3["measurements"]), 3 * 7 * 3)
            self.verify_patterns_json(out_3)

    def test_t1_auto_calibrated_default_workflow(self) -> None:
        with self.make_tempdir("e2e_pat_autocal_") as tmp:
            cwd = Path(tmp)
            out_path = cwd / "pat_autocal.json"
            proc = self.run_binary(["-P", "-b", "1", "-t", "2", "-r", "1", "-o", str(out_path)], cwd=cwd)
            self.assert_run_succeeded(proc, "-P auto-calibrated")
            doc = self.assert_atomic_json_file(out_path)
            self.assertEqual(doc["configuration"]["work_policy"], "automatic_calibration")
            self.assertTrue(doc["calibration"]["excluded_from_results"])
            self.assertTrue(doc["calibration"]["attempts"])
            self.assertTrue(doc["run_accepted"])
            self.verify_patterns_json(out_path)

    def test_t1_flags_threads_non_cacheable_and_seed_zero(self) -> None:
        with self.make_tempdir("e2e_pat_flags_") as tmp:
            cwd = Path(tmp)
            out_path = cwd / "pat_flags.json"
            proc = self.run_binary(
                ["-P", "-b", "1", "-t", "2", "-i", "2", "-r", "1", "-u", "--seed", "0", "-o", str(out_path)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc, "-P -u --seed 0")
            doc = self.assert_atomic_json_file(out_path)
            self.assertEqual(doc["configuration"]["requested_workers"], 2)
            self.assertTrue(doc["configuration"]["non_cacheable"])
            self.assertEqual(doc["configuration"]["base_seed_uint64_decimal"], "0")
            self.assertEqual(doc["seeds"]["source"], "user")
            self.verify_patterns_json(out_path)

    def test_t1_transports_stdout_console_only_and_inline_equals(self) -> None:
        with self.make_tempdir("e2e_pat_transport_") as tmp:
            cwd = Path(tmp)

            # 1. -o - pure JSON stdout + human stderr
            proc_stdout = self.run_binary(
                ["-P", "-b", "1", "-t", "1", "-i", "1", "-r", "1", "-o", "-"], cwd=cwd
            )
            self.assert_run_succeeded(proc_stdout, "-P -o -")
            doc_stdout = self.assert_stdout_json_transport(proc_stdout, cwd)
            self.assertEqual(doc_stdout["configuration"]["output_file"], "-")
            captured = cwd / "stdout_pat.json"
            captured.write_text(proc_stdout.stdout, encoding="utf-8")
            self.verify_patterns_json(captured)

            # 2. Console-only (omitted -o)
            proc_console = self.run_binary(["-P", "-b", "1", "-t", "1", "-i", "1", "-r", "1"], cwd=cwd)
            self.assert_run_succeeded(proc_console, "-P console-only")
            self.assertIn("Sequential Forward", proc_console.stdout)

            # 3. --option=value inline syntax
            inline_out = cwd / "pat_inline.json"
            proc_inline = self.run_binary(
                [
                    "--patterns",
                    "--buffer-size=1",
                    "--threads=2",
                    "--iterations=1",
                    "--count=1",
                    "--seed=424242",
                    f"--output={inline_out}",
                ],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_inline, "-P inline equals")
            doc_inline = self.assert_atomic_json_file(inline_out)
            self.assertEqual(doc_inline["configuration"]["base_seed_uint64_decimal"], "424242")
            self.verify_patterns_json(inline_out)


# =============================================================================
# Tier 2: Sweeps & Boundary Values
# =============================================================================


class Tier2PatternsSweepAndBoundaryTests(PatternsE2ETestCase):
    def test_t2_single_axis_sweeps_buffer_size_and_threads(self) -> None:
        with self.make_tempdir("e2e_pat_sweep_single_") as tmp:
            cwd = Path(tmp)
            for name, args in (
                ("buffer_size", ["-P", "-t", "1", "-i", "1", "-r", "1", "-S", "buffer-size=1,3"]),
                ("threads", ["-P", "-b", "1", "-i", "1", "-r", "1", "-S", "threads=1,2"]),
            ):
                with self.subTest(axis=name):
                    out_path = cwd / f"sweep_{name}.json"
                    proc = self.run_binary([*args, "-o", str(out_path)], cwd=cwd)
                    self.assert_run_succeeded(proc, f"sweep {name}")
                    doc = self.assert_atomic_json_file(out_path)
                    self.assertEqual(doc["configuration"]["mode"], "sweep")
                    self.assertEqual(doc["configuration"]["base_mode"], "patterns")
                    self.assertEqual(doc["completed_runs"], 2)
                    self.assertTrue(doc["conclusions_valid"])
                    self.verify_patterns_json(out_path)

    def test_t2_cartesian_sweep_file_and_stdout_transport(self) -> None:
        with self.make_tempdir("e2e_pat_sweep_cart_") as tmp:
            cwd = Path(tmp)

            file_out = cwd / "pat_cartesian.json"
            proc_file = self.run_binary(
                [
                    "-P",
                    "-i",
                    "1",
                    "-r",
                    "1",
                    "-S",
                    "buffer-size=1,3",
                    "-S",
                    "threads=1,2",
                    "-X",
                    "4",
                    "-o",
                    str(file_out),
                ],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_file, "cartesian file")
            doc = self.assert_atomic_json_file(file_out)
            self.assertEqual(doc["completed_runs"], 4)
            self.verify_patterns_json(file_out)

            proc_stdout = self.run_binary(
                ["-P", "-t", "1", "-i", "1", "-r", "1", "-S", "buffer-size=1,3", "-X", "2", "-o", "-"],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_stdout, "sweep -o -")
            doc_stdout = self.assert_stdout_json_transport(proc_stdout, cwd)
            self.assertEqual(doc_stdout["completed_runs"], 2)
            captured = cwd / "pat_sweep_stdout.json"
            captured.write_text(proc_stdout.stdout, encoding="utf-8")
            self.verify_patterns_json(captured)

    def test_t2_boundary_thread_clamping_preserves_requested_workers(self) -> None:
        with self.make_tempdir("e2e_pat_bounds_") as tmp:
            cwd = Path(tmp)
            out_path = cwd / "pat_clamp.json"
            proc = self.run_binary(
                ["-P", "-b", "1", "-i", "1", "-r", "1", "-t", "9999", "-o", str(out_path)], cwd=cwd
            )
            self.assert_run_succeeded(proc, "-P -t 9999")
            doc = self.assert_atomic_json_file(out_path)
            self.assertEqual(doc["configuration"]["requested_workers"], 9999)
            eff = doc["resolved_plan"]["patterns"]["sequential_forward"]["effective_workers"]
            self.assertGreater(eff, 0)
            self.assertNotEqual(eff, 9999)
            self.verify_patterns_json(out_path)


# =============================================================================
# Tier 3: Negative / Invalid-Input & Budget Rejections
# =============================================================================


class Tier3PatternsNegativeAndBudgetTests(PatternsE2ETestCase):
    def test_t3_representative_cli_cross_mode_sweep_and_unwritable_output_rejections(self) -> None:
        with self.make_tempdir("e2e_pat_neg_") as tmp:
            cwd = Path(tmp)
            cases = [
                ["-P", "-B"],
                ["-P", "-L"],
                ["-P", "-k", "64"],
                ["-P", "-n", "10"],
                ["-P", "-b", "0"],
                ["-P", "-r", "100001"],
                ["-P", "--unknown-option"],
                ["-P", "-S", "buffer-size=1,3"],
                ["-P", "-b", "1", "-S", "buffer-size=1,3", "-o", str(cwd / "nope.json")],
                ["-P", "-S", "cache-size=32,64", "-o", str(cwd / "nope.json")],
                # Unwritable -o (existing directory -> EISDIR)
                ["-P", "-b", "1", "-t", "1", "-i", "1", "-r", "1", "-o", str(cwd)],
            ]
            for args in cases:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"cli rejection {args}")

    def test_t3_memory_budget_overflow_and_measurement_limit_rejections(self) -> None:
        with self.make_tempdir("e2e_pat_budget_") as tmp:
            cwd = Path(tmp)

            budget_out = cwd / "pat_budget_fail.json"
            proc_b = self.run_binary(
                ["-P", "-b", "999999999", "-i", "1", "-r", "1", "-o", str(budget_out)], cwd=cwd
            )
            self.assert_run_rejected(proc_b, "budget overflow")
            doc_b = self.assert_atomic_json_file(budget_out)
            self.assertEqual(doc_b["status"], "failed")
            self.assertEqual(doc_b["reason_code"], "memory-budget-exceeded")
            self.assertFalse(doc_b["memory_budget"]["valid"])
            self.verify_patterns_json(
                budget_out,
                expected_exit=1,
                expected_consistent=True,
                expected_accepted=False,
                require_raw_timing=False,
            )

            # 6 active patterns * 3 ops * 5556 loops = 100,008 > 100,000 measurement limit.
            limit_out = cwd / "pat_limit_fail.json"
            proc_l = self.run_binary(
                ["-P", "-b", "1", "-t", "1", "-i", "1", "-r", "5556", "-o", str(limit_out)], cwd=cwd
            )
            self.assert_run_rejected(proc_l, "measurement limit")
            doc_l = self.assert_atomic_json_file(limit_out)
            self.assertEqual(doc_l["status"], "failed")
            self.assertEqual(doc_l["reason_code"], "measurement-limit-exceeded")
            self.assertEqual(doc_l["measurements"], [])
            self.verify_patterns_json(
                limit_out,
                expected_exit=1,
                expected_consistent=True,
                expected_accepted=False,
                require_raw_timing=False,
            )


# =============================================================================
# Tier 4: Signals, Live Binary-Bound Tamper Checks, and Determinism
# =============================================================================


class Tier4PatternsFaultToleranceAndDeterminismTests(PatternsE2ETestCase):
    def test_t4_sigint_and_sigterm_graceful_interruption_direct_and_sweep(self) -> None:
        with self.make_tempdir("e2e_pat_sig_") as tmp:
            cwd = Path(tmp)
            cases = (
                ("direct_sigint", ["-P", "-b", "4", "-t", "2", "-r", "40"], signal.SIGINT),
                ("direct_sigterm", ["-P", "-b", "4", "-t", "2", "-r", "40"], signal.SIGTERM),
                ("sweep_sigint", ["-P", "-t", "2", "-r", "15", "-S", "buffer-size=4,8,16", "-X", "3"], signal.SIGINT),
            )
            for name, base_args, sig in cases:
                with self.subTest(case=name):
                    out_path = cwd / f"{name}.json"
                    proc = self.run_binary_and_interrupt(
                        [*base_args, "-o", str(out_path)], cwd=cwd, sig=sig
                    )
                    self.assert_graceful_interruption(proc, name)
                    doc = self.assert_atomic_json_file(out_path)
                    self.assertEqual(doc["status"], "interrupted")
                    self.verify_patterns_json(
                        out_path,
                        expected_exit=1,
                        expected_consistent=True,
                        expected_accepted=False,
                        require_raw_timing=False,
                    )

    def test_t4_live_artifact_tamper_and_verifier_gates(self) -> None:
        with self.make_tempdir("e2e_pat_tamper_") as tmp:
            cwd = Path(tmp)
            live_out = cwd / "live_pat.json"
            proc = self.run_binary(
                ["-P", "-b", "3", "-t", "2", "-i", "2", "-r", "2", "--seed", "424242", "-o", str(live_out)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc, "live -P for tamper")
            base_doc = self.assert_atomic_json_file(live_out)
            self.verify_patterns_json(live_out)

            # 1. --binary mismatch -> exit 1
            v_bin = self.verify_patterns_json(
                live_out,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                binary_path=Path(sys.executable),
            )
            self.assertEqual(v_bin["reason_code"], "binary-hash-mismatch")

            # 2. --require-raw-timing on stripped cpu_raw -> exit 2
            stripped = copy.deepcopy(base_doc)
            self._strip_cpu_raw(stripped)
            stripped_path = cwd / "stripped_raw.json"
            stripped_path.write_text(json.dumps(stripped), encoding="utf-8")
            self.verify_patterns_json(stripped_path, require_raw_timing=False)
            v_raw = self.verify_patterns_json(
                stripped_path,
                expected_exit=2,
                expected_consistent=None,
                expected_accepted=False,
                require_raw_timing=True,
            )
            self.assertEqual(v_raw["reason_code"], "unsupported-missing-raw-timing")

            # 3. Read checksum tamper
            tamper_ck = copy.deepcopy(base_doc)
            read_row = next(r for r in tamper_ck["measurements"] if r["operation"] == "read")
            rc = read_row["checksum"]["actual_run_checksum"]
            rc["state_a_uint64_decimal"] = "0" if rc["state_a_uint64_decimal"] != "0" else "1"
            self._assert_tamper_rejected(cwd, "tamper_ck.json", tamper_ck, "actual-run-fold-mismatch")

            # 4. Write pattern tamper
            tamper_wp = copy.deepcopy(base_doc)
            write_row = next(r for r in tamper_wp["measurements"] if r["operation"] == "write")
            write_row["execution"]["write_pattern_uint64_decimal"] = "0"
            self._assert_tamper_rejected(cwd, "tamper_wp.json", tamper_wp, "write-pattern-invalid")

            # 5. Sparse sentinel isolation tamper
            tamper_sent = copy.deepcopy(base_doc)
            sparse_w = next(
                r for r in tamper_sent["measurements"] if r["pattern"] == "strided_4096" and r["operation"] == "write"
            )
            sparse_w["execution"]["validation"]["checks"][4]["valid"] = False
            self._assert_tamper_rejected(cwd, "tamper_sent.json", tamper_sent, "required-validation-failed")

            # 6. Tick delta tamper
            tamper_tick = copy.deepcopy(base_doc)
            raw = tamper_tick["measurements"][0]["execution"]["timing"]["cpu_raw"]
            raw["delta_ticks"] = str(int(raw["delta_ticks"]) + 1)
            self._assert_tamper_rejected(cwd, "tamper_tick.json", tamper_tick, "tick-delta-mismatch")

            # 7-8. Live sweep-envelope tamper mutations
            live_sweep = cwd / "live_pat_sweep.json"
            proc_sw = self.run_binary(
                [
                    "-P",
                    "-t",
                    "2",
                    "-i",
                    "1",
                    "-r",
                    "1",
                    "-S",
                    "buffer-size=1,2",
                    "--seed",
                    "424242",
                    "-o",
                    str(live_sweep),
                ],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_sw, "live -P sweep for tamper")
            base_sweep = self.assert_atomic_json_file(live_sweep)
            self.verify_patterns_json(live_sweep)

            tamper_sw_conclusions = copy.deepcopy(base_sweep)
            tamper_sw_conclusions["conclusions_valid"] = False
            self._assert_tamper_rejected(
                cwd, "tamper_sw_conclusions.json", tamper_sw_conclusions, "sweep-status-mismatch"
            )

            tamper_sw_nested_acc = copy.deepcopy(base_sweep)
            tamper_sw_nested_acc["runs"][0]["result"]["run_accepted"] = False
            self._assert_tamper_rejected(
                cwd, "tamper_sw_nested_acc.json", tamper_sw_nested_acc, "run-acceptance-mismatch"
            )

    def test_t4_seed_determinism(self) -> None:
        with self.make_tempdir("e2e_pat_seed_") as tmp:
            cwd = Path(tmp)
            p1, p2, p3 = cwd / "p1.json", cwd / "p2.json", cwd / "p3.json"
            for out_path, seed in ((p1, "123456"), (p2, "123456"), (p3, "654321")):
                proc = self.run_binary(
                    ["-P", "-b", "1", "-t", "2", "-i", "1", "-r", "1", "--seed", seed, "-o", str(out_path)],
                    cwd=cwd,
                )
                self.assert_run_succeeded(proc, f"seed {seed}")
                self.verify_patterns_json(out_path)
            d1, d2, d3 = (json.loads(p.read_text(encoding="utf-8")) for p in (p1, p2, p3))
            self.assertEqual(d1["seeds"]["domain_seeds"], d2["seeds"]["domain_seeds"])
            self.assertNotEqual(d1["seeds"]["domain_seeds"], d3["seeds"]["domain_seeds"])
            self.assertEqual(
                d1["resolved_plan"]["patterns"]["random"]["random_workload"]["random_indices_sha256"],
                d2["resolved_plan"]["patterns"]["random"]["random_workload"]["random_indices_sha256"],
            )
            self.assertNotEqual(
                d1["resolved_plan"]["patterns"]["random"]["random_workload"]["random_indices_sha256"],
                d3["resolved_plan"]["patterns"]["random"]["random_workload"]["random_indices_sha256"],
            )

    @staticmethod
    def _strip_cpu_raw(node: object) -> None:
        if isinstance(node, dict):
            if "cpu_raw" in node:
                node["cpu_raw"] = None
            for val in node.values():
                Tier4PatternsFaultToleranceAndDeterminismTests._strip_cpu_raw(val)
        elif isinstance(node, list):
            for item in node:
                Tier4PatternsFaultToleranceAndDeterminismTests._strip_cpu_raw(item)

    def _assert_tamper_rejected(
        self, cwd: Path, filename: str, mutated_doc: dict, expected_reason: str
    ) -> None:
        path = cwd / filename
        path.write_text(json.dumps(mutated_doc), encoding="utf-8")
        verdict = self.verify_patterns_json(
            path,
            expected_exit=1,
            expected_consistent=False,
            expected_accepted=False,
        )
        self.assertEqual(verdict["reason_code"], expected_reason, verdict)


def iter_test_ids(suite: unittest.TestSuite) -> list[str]:
    ids: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(iter_test_ids(item))
        else:
            ids.append(item.id())
    return ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Tier 1-4 E2E acceptance tests for --patterns (-P).")
    parser.add_argument("--binary", default=None)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args, remaining = parser.parse_known_args(argv)

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    if args.list:
        for test_id in iter_test_ids(suite):
            print(test_id)
        return 0

    binary_path = resolve_binary_path(args.binary)
    err = validate_executable_binary(binary_path)
    if err is not None:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    os.environ["MEMORY_BENCHMARK_BIN"] = str(binary_path)

    unittest_argv = [sys.argv[0]]
    if args.verbose:
        unittest_argv.append("-v")
    unittest_argv.extend(remaining)
    program = unittest.main(module=__name__, argv=unittest_argv, exit=False)
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
