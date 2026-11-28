#!/usr/bin/env python3
# Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end Tier 1-4 acceptance test suite for standalone --analyze-tlb (-T).

Usage:
  python3 tests/test_tlb_e2e_acceptance.py [--binary ./memory_benchmark] [--list] [-v]
  MEMORY_BENCHMARK_BIN=./memory_benchmark python3 -m unittest -v tests/test_tlb_e2e_acceptance.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "script-examples"
TLB_VERIFIER = SCRIPT_DIR / "verify_tlb_result.py"

TLB_METHODOLOGY = "tlb-analysis-v5-arm64-paired-seeded-audited"

EXPECTED_TOP_LEVEL_KEYS = (
    "schema_version",
    "mode",
    "methodology_version",
    "component_identities",
    "software",
    "build_manifest",
    "environment",
    "configuration",
    "memory_budget",
    "buffer_lock",
    "resolved_plan",
    "counters",
    "pass_summaries",
    "measurement_records",
    "sweep",
    "l1_tlb_detection",
    "l2_tlb_detection",
    "private_cache_knee",
    "large_locality_paired_comparison",
    "status",
    "reason_code",
    "results_complete",
    "run_accepted",
    "conclusions_valid",
    "interruption_requested",
    "diagnostic",
    "interpretation",
    "checkpoint_lifecycle",
    "quality_warnings",
    "execution_time_sec",
)

EXPECTED_COMPONENT_IDENTITIES = {
    "version": "tlb-analysis-components-v5",
    "work_plan_version": "tlb-analysis-work-plan-v5",
    "chain_generator_version": "splitmix64-fisher-yates-rejection-v1",
    "chain_version": "tlb-chain-v5",
    "run_policy_version": "bounded-pass-snapshots-v1",
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
DECIMAL_UINT_RE = re.compile(r"^(0|[1-9][0-9]*)$")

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
        wait_for_output_timeout: float = 15.0,
        post_signal_delay: float = 0.25,
    ) -> subprocess.CompletedProcess[str]:
        """Launch binary, wait until runtime output begins, deliver sig, and capture clean shutdown."""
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

        saw_runtime_output = False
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
                    saw_runtime_output = True
                if saw_runtime_output:
                    time.sleep(post_signal_delay)
                    break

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

    def verify_tlb_json(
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
            TLB_VERIFIER,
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
            self.assertEqual(verdict["checks"]["checksum"], "independent-oracle")
            if require_raw_timing:
                self.assertEqual(verdict["checks"]["timing"], "cpu-raw-ticks")
            if include_binary:
                self.assertEqual(verdict["checks"]["build"], "binary-bound")
        return verdict


class Tier1TlbFeatureTests(E2EAcceptanceTestCase):
    """Tier 1: Help isolation, Schema-5 contract, transports, chain modes, and strides."""

    def test_t1_help_variants_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-help-") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-T", "-h"],
                ["--analyze-tlb", "--help"],
                ["-T", "-h", "-o", "-"],
                ["--analyze-tlb", "--output=should_not_exist.json", "--help"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_succeeded(proc, f"help {args}")
                    self.assertEqual(proc.stderr.strip(), "")
                    self.assertIn("TLB Analysis Mode Options:", proc.stdout)
                    self.assertIn("schema 5", proc.stdout)
                    self.assertNotIn("Running standalone TLB analysis...", proc.stdout)
            self.assertEqual(list(cwd.iterdir()), [])

    def test_t1_direct_low_file_schema5_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-direct-") as tmpdir:
            cwd = Path(tmpdir)
            out_path = cwd / "tlb_low.json"
            proc = self.run_binary(["-T", "-D", "low", "--seed", "42", "-o", str(out_path)], cwd=cwd)
            self.assert_run_succeeded(proc, "direct -T -D low")
            doc = self.assert_atomic_json_file(out_path)

            self.assertEqual(tuple(doc.keys()), EXPECTED_TOP_LEVEL_KEYS)
            self.assertEqual(doc["schema_version"], 5)
            self.assertEqual(doc["mode"], "analyze_tlb")
            self.assertEqual(doc["methodology_version"], TLB_METHODOLOGY)
            self.assertEqual(doc["component_identities"], EXPECTED_COMPONENT_IDENTITIES)

            cfg = doc["configuration"]
            self.assertEqual(cfg["tlb_density"], "low")
            self.assertEqual(cfg["runtime_profile"], "quick")
            self.assertEqual(cfg["latency_chain_mode_requested"], "auto")
            self.assertEqual(cfg["latency_chain_mode"], "random-box")
            self.assertIs(cfg["non_cacheable"], False)
            self.assertEqual(
                cfg["resolved_sources"],
                {"tlb_density": "explicit", "latency_stride_bytes": "default", "latency_chain_mode": "default", "seed": "explicit"},
            )
            self.assertTrue(doc["memory_budget"]["valid"])
            self.assertEqual(doc["buffer_lock"]["policy"], "best-effort; continue unlocked on failure")
            self.assertEqual(len(doc["sweep"]), 15)
            self.assertTrue(all(rec["status"] == "measured" for rec in doc["measurement_records"]))
            for rec in doc["measurement_records"]:
                for leg_name in ("spread", "packed"):
                    leg = rec["paired_control"][leg_name]
                    self.assertTrue(leg["pilot_end_pointer_verified"])
                    self.assertTrue(leg["end_pointer_verified"])
                    self.assertTrue(leg["chain_protected_read_only"])

            life = doc["checkpoint_lifecycle"]
            self.assertGreaterEqual(life["prior_file_writer_attempts"], 1)
            self.assertEqual(life["prior_file_writer_attempts"], life["prior_successful_file_writes"])
            self.assertIs(life["checkpoint_failed"], False)
            self.assertEqual(doc["status"], "complete")
            self.assertIs(doc["run_accepted"], True)
            self.assertIs(doc["conclusions_valid"], True)

            self.verify_tlb_json(out_path)

    def test_t1_transports_stdout_console_only_and_inline_equals(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-transport-") as tmpdir:
            cwd = Path(tmpdir)

            # 1. -o - stdout transport
            proc_stdout = self.run_binary(["-T", "-D", "low", "--seed", "42", "-o", "-"], cwd=cwd)
            self.assert_run_succeeded(proc_stdout, "-T -o -")
            doc_stdout = self.assert_stdout_json_transport(proc_stdout, cwd)
            self.assertEqual(doc_stdout["configuration"]["output_file"], "-")
            life = doc_stdout["checkpoint_lifecycle"]
            self.assertEqual(life["prior_file_writer_attempts"], 0)
            self.assertEqual(life["prior_successful_file_writes"], 0)
            self.assertIs(life["stdout_intermediate_checkpoints_are_lazy"], True)
            stdout_copy = cwd / "stdout_capture.json"
            stdout_copy.write_text(proc_stdout.stdout, encoding="utf-8")
            self.verify_tlb_json(stdout_copy)

            # 2. Console-only (omitted -o) creates no files
            console_cwd = cwd / "console_only"
            console_cwd.mkdir()
            proc_console = self.run_binary(["-T", "-D", "low", "--seed", "42"], cwd=console_cwd)
            self.assert_run_succeeded(proc_console, "-T console-only")
            self.assertIn("--- TLB Analysis Report ---", proc_console.stdout)
            self.assertEqual(list(console_cwd.iterdir()), [])

            # 3. Inline --option=value syntax
            eq_out = cwd / "inline_eq.json"
            proc_eq = self.run_binary(
                [
                    "--analyze-tlb",
                    "--tlb-density=low",
                    "--latency-stride-bytes=128",
                    "--latency-chain-mode=random-box",
                    "--seed=424242",
                    f"--output={eq_out}",
                ],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_eq, "inline equals")
            doc_eq = self.assert_atomic_json_file(eq_out)
            self.assertEqual(doc_eq["configuration"]["latency_stride_bytes"], 128)
            self.assertEqual(doc_eq["configuration"]["latency_chain_mode"], "random-box")
            self.assertEqual(doc_eq["configuration"]["base_seed_uint64_decimal"], "424242")
            self.verify_tlb_json(eq_out)

    def test_t1_chain_modes_and_normalized_aliases(self) -> None:
        cases = (
            ("random-box", "random-box", "random-box", "random-pages-random-offsets"),
            ("same-random-in-box", "same-random-in-box", "same-random-in-box", "increasing-pages-shared-offset"),
            ("diff-random-in-box", "diff-random-in-box", "diff-random-in-box", "increasing-pages-random-offsets"),
            ("same_random_in_box_increasing_box", "same-random-in-box", "same-random-in-box", "increasing-pages-shared-offset"),
        )
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-modes-") as tmpdir:
            cwd = Path(tmpdir)
            for idx, (arg_mode, exp_req, exp_eff, exp_policy) in enumerate(cases):
                with self.subTest(mode=arg_mode):
                    out = cwd / f"mode_{idx}.json"
                    proc = self.run_binary(
                        ["-T", "-D", "low", "--seed", "42", "-m", arg_mode, "-o", str(out)],
                        cwd=cwd,
                    )
                    self.assert_run_succeeded(proc, f"mode {arg_mode}")
                    doc = self.assert_atomic_json_file(out)
                    self.assertEqual(doc["configuration"]["latency_chain_mode_requested"], exp_req)
                    self.assertEqual(doc["configuration"]["latency_chain_mode"], exp_eff)
                    self.assertEqual(
                        doc["measurement_records"][0]["paired_control"]["spread"]["chain"]["traversal_policy"],
                        exp_policy,
                    )
                    self.verify_tlb_json(out)

    def test_t1_stride_variants_including_non_page_divisor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-strides-") as tmpdir:
            cwd = Path(tmpdir)
            for stride, exp_spacing in ((64, 64), (136, 192)):
                with self.subTest(stride=stride):
                    out = cwd / f"stride_{stride}.json"
                    proc = self.run_binary(
                        ["-T", "-D", "low", "--seed", "42", "-s", str(stride), "-o", str(out)],
                        cwd=cwd,
                    )
                    self.assert_run_succeeded(proc, f"stride {stride}")
                    doc = self.assert_atomic_json_file(out)
                    spread_chain = doc["measurement_records"][0]["paired_control"]["spread"]["chain"]
                    self.assertEqual(spread_chain["requested_stride_bytes"], stride)
                    self.assertEqual(spread_chain["effective_node_spacing_bytes"], exp_spacing)
                    self.verify_tlb_json(out)

    def test_t1_flag_shaped_output_targets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-flag-out-") as tmpdir:
            cwd = Path(tmpdir)
            for target in ("-B", "./-"):
                with self.subTest(target=target):
                    sub_cwd = cwd / target.replace("/", "_").replace(".", "dot")
                    sub_cwd.mkdir()
                    proc = self.run_binary(["-T", "-D", "low", "--seed", "42", "-o", target], cwd=sub_cwd)
                    self.assert_run_succeeded(proc, f"flag-shaped output {target}")
                    out_path = sub_cwd / target
                    self.assert_atomic_json_file(out_path)
                    self.verify_tlb_json(out_path)


class Tier2TlbBoundaryAndSweepTests(E2EAcceptanceTestCase):
    """Tier 2: Sweep axes, cartesian sweeps, seed/sweep boundaries, and raw Mach timing."""

    def test_t2_sweep_all_three_keys_and_stdout_transport(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-sweep-keys-") as tmpdir:
            cwd = Path(tmpdir)

            # 1. latency-stride-bytes
            out_stride = cwd / "sweep_stride.json"
            p1 = self.run_binary(
                ["-T", "-D", "low", "--seed", "42", "-S", "latency-stride-bytes=64,256", "-o", str(out_stride)],
                cwd=cwd,
            )
            self.assert_run_succeeded(p1, "sweep stride")
            d1 = self.assert_atomic_json_file(out_stride)
            self.assertEqual(d1["completed_runs"], 2)
            self.assertEqual(d1["runs"][0]["result"]["configuration"]["resolved_sources"]["latency_stride_bytes"], "sweep")
            self.verify_tlb_json(out_stride)

            # 2. latency-chain-mode
            out_mode = cwd / "sweep_mode.json"
            p2 = self.run_binary(
                ["-T", "-D", "low", "--seed", "42", "-S", "latency-chain-mode=auto,same-random-in-box", "-o", str(out_mode)],
                cwd=cwd,
            )
            self.assert_run_succeeded(p2, "sweep mode")
            d2 = self.assert_atomic_json_file(out_mode)
            self.assertEqual(d2["completed_runs"], 2)
            self.assertEqual(d2["runs"][0]["result"]["configuration"]["resolved_sources"]["latency_chain_mode"], "sweep")
            self.verify_tlb_json(out_mode)

            # 3. tlb-density + -X 1 + -o - stdout transport
            p3 = self.run_binary(["-T", "--seed", "42", "-S", "tlb-density=low", "-X", "1", "-o", "-"], cwd=cwd)
            self.assert_run_succeeded(p3, "sweep tlb-density stdout")
            d3 = self.assert_stdout_json_transport(p3, cwd)
            self.assertEqual(d3["completed_runs"], 1)
            self.assertEqual(d3["runs"][0]["result"]["configuration"]["resolved_sources"]["tlb_density"], "sweep")
            stdout_file = cwd / "sweep_density.json"
            stdout_file.write_text(p3.stdout, encoding="utf-8")
            self.verify_tlb_json(stdout_file)

    def test_t2_sweep_multi_axis_cartesian_with_shared_generated_seed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-cartesian-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "cartesian.json"
            proc = self.run_binary(
                [
                    "-T", "-D", "low",
                    "-S", "latency-stride-bytes=64,128",
                    "-S", "latency-chain-mode=random-box,same-random-in-box",
                    "-X", "4",
                    "-o", str(out),
                ],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc, "cartesian sweep")
            doc = self.assert_atomic_json_file(out)
            self.assertEqual(doc["planned_runs"], 4)
            self.assertEqual(doc["completed_runs"], 4)
            seeds = {r["result"]["configuration"]["base_seed_uint64_decimal"] for r in doc["runs"]}
            self.assertEqual(len(seeds), 1)
            for r in doc["runs"]:
                res = r["result"]
                self.assertEqual(res["configuration"]["seed_source"], "generated")
                self.assertEqual(res["configuration"]["output_file"], "")
                self.assertEqual(res["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0)
            self.verify_tlb_json(out)

    def test_t2_seed_zero_and_uint64_max_and_sweep_max_runs_safe_int(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-bounds-") as tmpdir:
            cwd = Path(tmpdir)
            for seed_str in ("0", "18446744073709551615"):
                with self.subTest(seed=seed_str):
                    out = cwd / f"seed_{seed_str}.json"
                    proc = self.run_binary(["-T", "-D", "low", "--seed", seed_str, "-o", str(out)], cwd=cwd)
                    self.assert_run_succeeded(proc, f"seed {seed_str}")
                    doc = self.assert_atomic_json_file(out)
                    self.assertEqual(doc["configuration"]["base_seed_uint64_decimal"], seed_str)
                    self.verify_tlb_json(out)

            max_safe_out = cwd / "max_safe_sweep.json"
            proc_sw = self.run_binary(
                ["-T", "--seed", "42", "-S", "tlb-density=low", "-X", "9007199254740991", "-o", str(max_safe_out)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_sw, "-X MAX_SAFE_INT")
            doc_sw = self.assert_atomic_json_file(max_safe_out)
            self.assertEqual(doc_sw["configuration"]["sweep_max_runs"], 9007199254740991)
            self.verify_tlb_json(max_safe_out)

    def test_t2_raw_timing_timebase_and_delta_ticks_exact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-raw-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "raw_check.json"
            proc = self.run_binary(["-T", "-D", "low", "--seed", "42", "-o", str(out)], cwd=cwd)
            self.assert_run_succeeded(proc, "raw timing check")
            doc = self.assert_atomic_json_file(out)
            for rec in doc["measurement_records"]:
                for leg_name in ("spread", "packed"):
                    leg = rec["paired_control"][leg_name]
                    for raw_key, dur_key in (("pilot_cpu_raw", "pilot_duration_ns"), ("cpu_raw", "duration_ns")):
                        raw = leg[raw_key]
                        start = int(raw["start_ticks"])
                        stop = int(raw["stop_ticks"])
                        delta = int(raw["delta_ticks"])
                        self.assertEqual(delta, (stop - start) & U64_MASK)
                        expected_ns = delta * float(raw["timebase_numer"]) / float(raw["timebase_denom"])
                        self.assertAlmostEqual(leg[dur_key], expected_ns, places=6)

            self.verify_tlb_json(
                out,
                expected_exit=2,
                expected_consistent=None,
                expected_accepted=False,
                extra_args=["--max-work", "10"],
            )


class Tier3TlbNegativeAndPreflightTests(E2EAcceptanceTestCase):
    """Tier 3: Whitelist enforcement, legacy-flag removal, syntax bounds, and sweep preflight."""

    def test_t3_mutual_exclusion_and_removed_legacy_flags(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-neg-excl-") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-T", "-B"],
                ["-T", "-L"],
                ["-T", "-P"],
                ["-T", "-C"],
                ["-T", "-G"],
                ["-T", "-M"],
                ["--analyze-tlb", "--cpu-latency"],
                ["--benchmark"],
                ["-W"],
                ["--only-bandwidth"],
                ["--only-latency"],
                ["-T", "-W"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"exclusion/legacy {args}")

    def test_t3_non_whitelist_and_modifier_only_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-neg-wl-") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-T", "-b", "16"],
                ["-T", "-k", "64"],
                ["-T", "-t", "2"],
                ["-T", "-i", "2"],
                ["-T", "-r", "2"],
                ["-T", "-n", "10"],
                ["-T", "-l", "16"],
                ["-T", "-u"],
                ["-T", "--compare-locality"],
                ["-T", "--weight-size-mb", "1"],
                ["-T", "--unknown-option"],
                ["-T", "--help", "--unknown"],
                ["--tlb-density", "low"],
                ["--seed", "42"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"whitelist/modifier {args}")

    def test_t3_invalid_direct_values_and_cli_syntax(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-neg-val-") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-T", "-D", "ultra"],
                ["-T", "-D", "quick"],
                ["-T", "-m", "global-random"],
                ["-T", "-m", "global"],
                ["-T", "-m", "invalid"],
                ["-T", "-s", "0"],
                ["-T", "-s", "-8"],
                ["-T", "-s", "65"],
                ["-T", "-s", "32768"],
                ["-T", "-s", "64x"],
                ["-T", "--seed", "-1"],
                ["-T", "--seed", "+1"],
                ["-T", "--seed", "18446744073709551616"],
                ["-T", "-X", "0"],
                ["-T", "-X", "-1"],
                ["-T", "-X", "9007199254740992"],
                ["--analyze-tlb=1"],
                ["-T", "--help=1"],
                ["-T", "-T"],
                ["-T", "--analyze-tlb"],
                ["-T", "-D=low"],
                ["-T", "-o"],
                ["-T", "--seed", "1", "--seed", "2"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"invalid syntax/value {args}")

    def test_t3_sweep_validation_and_preflight_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-neg-sweep-") as tmpdir:
            cwd = Path(tmpdir)
            no_file = cwd / "must_not_exist.json"
            bad_sweeps = (
                ["-T", "-S", "tlb-density=low"],
                ["-T", "-S", "tlb-density=low", "-o", ""],
                ["-T", "-S", "tlb-density=low", "--output="],
                ["-T", "-D", "low", "-S", "tlb-density=low", "-o", str(no_file)],
                ["-T", "-s", "64", "-S", "latency-stride-bytes=64,128", "-o", str(no_file)],
                ["-T", "-m", "auto", "-S", "latency-chain-mode=auto", "-o", str(no_file)],
                ["-T", "-S", "tlb-density=low", "-S", "tlb-density=medium", "-o", str(no_file)],
                ["-T", "-S", "tlb-density=", "-o", str(no_file)],
                ["-T", "-S", "tlb-density=low,,high", "-o", str(no_file)],
                ["-T", "-S", "buffer-size=8,16", "-o", str(no_file)],
                ["-T", "-S", "cache-size=32,64", "-o", str(no_file)],
                ["-T", "-S", "threads=1,2", "-o", str(no_file)],
                ["-T", "-S", "latency-tlb-locality-kb=16,64", "-o", str(no_file)],
                ["-T", "-S", "unknown=1,2", "-o", str(no_file)],
                ["-T", "-S", "latency-stride-bytes=64,128,256,512", "-X", "3", "-o", str(no_file)],
                ["-T", "-S", "latency-chain-mode=auto,global-random", "-o", str(no_file)],
                ["-T", "-S", "latency-stride-bytes=64,32768", "-o", str(no_file)],
            )
            for args in bad_sweeps:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"bad sweep {args}")
                    self.assertFalse(no_file.exists(), f"Preflight failure created output file for {args}")

    def test_t3_unwritable_output_path_rejected_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-neg-io-") as tmpdir:
            cwd = Path(tmpdir)
            blocker = cwd / "not_a_dir"
            blocker.write_text("file", encoding="utf-8")
            bad_out = blocker / "out.json"
            proc = self.run_binary(["-T", "-D", "low", "--seed", "42", "-o", str(bad_out)], cwd=cwd)
            self.assert_run_rejected(proc, "unwritable output path")


class Tier4TlbFaultToleranceDeterminismAndTamperTests(E2EAcceptanceTestCase):
    """Tier 4: Graceful interruption, seed determinism, live tamper gates, and sibling help."""

    def _assert_direct_interrupted(self, sig: int) -> None:
        with tempfile.TemporaryDirectory(prefix=f"tlb-e2e-sig-{sig}-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "interrupted.json"
            proc = self.run_binary_and_interrupt(
                ["-T", "-D", "medium", "--seed", "42", "-o", str(out)],
                cwd=cwd,
                sig=sig,
                post_signal_delay=0.25,
            )
            self.assert_graceful_interruption(proc, f"direct signal {sig}")
            doc = self.assert_atomic_json_file(out)
            self.assertEqual(doc["status"], "interrupted")
            self.assertEqual(doc["reason_code"], "interruption-requested")
            self.assertIs(doc["interruption_requested"], True)
            self.assertIs(doc["run_accepted"], False)
            self.assertIs(doc["conclusions_valid"], False)
            self.assertIs(doc["results_complete"], False)
            self.assertIs(doc["l1_tlb_detection"]["detected"], False)
            self.assertIs(doc["l2_tlb_detection"]["detected"], False)
            self.assertIs(doc["private_cache_knee"]["detected"], False)
            self.verify_tlb_json(
                out,
                expected_exit=1,
                expected_consistent=True,
                expected_accepted=False,
                require_raw_timing=False,
            )

    def test_t4_sigint_mid_direct_run_graceful_interruption(self) -> None:
        self._assert_direct_interrupted(signal.SIGINT)

    def test_t4_sigterm_mid_direct_run_graceful_interruption(self) -> None:
        self._assert_direct_interrupted(signal.SIGTERM)

    def test_t4_sigint_mid_sweep_graceful_interruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-sweep-sigint-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "sweep_interrupted.json"
            proc = self.run_binary_and_interrupt(
                [
                    "-T", "-D", "medium", "--seed", "42",
                    "-S", "latency-chain-mode=auto,random-box,same-random-in-box,diff-random-in-box",
                    "-X", "4",
                    "-o", str(out),
                ],
                cwd=cwd,
                sig=signal.SIGINT,
                post_signal_delay=0.5,
            )
            self.assert_graceful_interruption(proc, "sweep SIGINT")
            doc = self.assert_atomic_json_file(out)
            self.assertEqual(doc["configuration"]["mode"], "sweep")
            self.assertEqual(doc["configuration"]["base_mode"], "analyze_tlb")
            self.assertEqual(doc["status"], "interrupted")
            self.assertIs(doc["conclusions_valid"], False)
            self.verify_tlb_json(
                out,
                expected_exit=1,
                expected_consistent=True,
                expected_accepted=False,
                require_raw_timing=False,
            )

    def test_t4_seed_determinism_across_repeated_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-det-") as tmpdir:
            cwd = Path(tmpdir)
            out_a = cwd / "seed_123456_a.json"
            out_b = cwd / "seed_123456_b.json"
            out_c = cwd / "seed_654321.json"

            for args, label in (
                (["-T", "-D", "low", "--seed", "123456", "-o", str(out_a)], "seed A"),
                (["-T", "-D", "low", "--seed", "123456", "-o", str(out_b)], "seed B"),
                (["-T", "-D", "low", "--seed", "654321", "-o", str(out_c)], "seed C"),
            ):
                p = self.run_binary(args, cwd=cwd)
                self.assert_run_succeeded(p, label)

            doc_a = self.assert_atomic_json_file(out_a)
            doc_b = self.assert_atomic_json_file(out_b)
            doc_c = self.assert_atomic_json_file(out_c)
            for path in (out_a, out_b, out_c):
                self.verify_tlb_json(path)

            self.assertEqual(doc_a["configuration"]["base_seed_uint64_decimal"], "123456")
            self.assertEqual(doc_b["configuration"]["base_seed_uint64_decimal"], "123456")
            self.assertEqual(doc_a["resolved_plan"]["base_sweep_points"], doc_b["resolved_plan"]["base_sweep_points"])

            # Compare all shared base-pass records across rounds 0..6 (all 7 mandatory min rounds)
            rec_a = {(r["pass"], r["point_index"], r["round_index"]): r for r in doc_a["measurement_records"] if r["pass"] == "base" and r["round_index"] < 7}
            rec_b = {(r["pass"], r["point_index"], r["round_index"]): r for r in doc_b["measurement_records"] if r["pass"] == "base" and r["round_index"] < 7}
            rec_c = {(r["pass"], r["point_index"], r["round_index"]): r for r in doc_c["measurement_records"] if r["pass"] == "base" and r["round_index"] < 7}
            self.assertEqual(rec_a.keys(), rec_b.keys())
            for key in rec_a:
                ra, rb, rc = rec_a[key], rec_b[key], rec_c[key]
                self.assertEqual(ra["order_index"], rb["order_index"])
                self.assertEqual(ra["seed"], rb["seed"])
                self.assertNotEqual(ra["seed"], rc["seed"])
                self.assertEqual(ra["paired_control"]["pair_order"], rb["paired_control"]["pair_order"])
                for leg_name in ("spread", "packed"):
                    la, lb, lc = ra["paired_control"][leg_name], rb["paired_control"][leg_name], rc["paired_control"][leg_name]
                    self.assertEqual(la["seed"], lb["seed"])
                    self.assertNotEqual(la["seed"], lc["seed"])
                    self.assertEqual(la["chain_permutation_sha256"], lb["chain_permutation_sha256"])
                    if leg_name == "spread" or la["chain"]["pointer_nodes"] > 1:
                        self.assertNotEqual(la["chain_permutation_sha256"], lc["chain_permutation_sha256"])

    @staticmethod
    def _strip_cpu_raw(node: object) -> None:
        if isinstance(node, dict):
            if "cpu_raw" in node:
                node["cpu_raw"] = None
            if "pilot_cpu_raw" in node:
                node["pilot_cpu_raw"] = None
            for val in node.values():
                Tier4TlbFaultToleranceDeterminismAndTamperTests._strip_cpu_raw(val)
        elif isinstance(node, list):
            for item in node:
                Tier4TlbFaultToleranceDeterminismAndTamperTests._strip_cpu_raw(item)

    def test_t4_live_direct_artifact_tamper_and_verifier_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-tamper-") as tmpdir:
            cwd = Path(tmpdir)
            good = cwd / "good.json"
            proc = self.run_binary(["-T", "-D", "low", "--seed", "42", "-o", str(good)], cwd=cwd)
            self.assert_run_succeeded(proc, "live tamper baseline")
            base_doc = self.assert_atomic_json_file(good)
            self.verify_tlb_json(good)

            # Wrong binary mismatch
            fake_bin = cwd / "other_binary"
            fake_bin.write_bytes(b"not-the-real-binary")
            fake_bin.chmod(0o755)
            v_bin = self.verify_tlb_json(
                good,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                binary_path=fake_bin,
            )
            self.assertEqual(v_bin["reason_code"], "binary-hash-mismatch")

            # Stripped cpu_raw + pilot_cpu_raw
            no_raw = copy.deepcopy(base_doc)
            self._strip_cpu_raw(no_raw)
            no_raw_path = cwd / "no_raw.json"
            no_raw_path.write_text(json.dumps(no_raw), encoding="utf-8")
            v_elapsed = self.verify_tlb_json(
                no_raw_path, expected_exit=0, expected_consistent=True, expected_accepted=True, require_raw_timing=False
            )
            self.assertEqual(v_elapsed["checks"]["timing"], "elapsed-only")
            v_req_raw = self.verify_tlb_json(
                no_raw_path, expected_exit=2, expected_consistent=None, expected_accepted=False, require_raw_timing=True
            )
            self.assertEqual(v_req_raw["reason_code"], "unsupported-missing-raw-timing")

            # Tamper mutations
            tampers = [
                ("bad_sha", lambda d: d["measurement_records"][0]["paired_control"]["spread"].update(chain_permutation_sha256="0" * 64), "chain-digest-mismatch"),
                ("bad_leg_seed", lambda d: d["measurement_records"][0]["paired_control"]["packed"].update(seed="1"), "seed-mismatch"),
                ("bad_task_seed", lambda d: d["measurement_records"][0].update(seed="1"), "seed-mismatch"),
                ("bad_delta_ticks", lambda d: d["measurement_records"][0]["paired_control"]["spread"]["cpu_raw"].update(delta_ticks="1"), "tick-delta-mismatch"),
                ("bad_pilot_ticks", lambda d: d["measurement_records"][0]["paired_control"]["spread"]["pilot_cpu_raw"].update(delta_ticks="1"), "tick-delta-mismatch"),
                ("bad_fpv", lambda d: d["measurement_records"][0]["paired_control"]["spread"].update(end_pointer_verified=False), "end-pointer-mismatch"),
                ("bad_ro", lambda d: d["measurement_records"][0]["paired_control"]["spread"].update(chain_protected_read_only=False), "chain-readonly-protection-failed"),
                ("bad_p50", lambda d: d["sweep"][0].update(translation_delta_p50_ns=99.0), "sweep-summary-mismatch"),
                ("bad_accepted", lambda d: d.update(run_accepted=False), "run-acceptance-mismatch"),
            ]
            for name, mut_fn, exp_reason in tampers:
                with self.subTest(tamper=name):
                    mut = copy.deepcopy(base_doc)
                    mut_fn(mut)
                    p = cwd / f"{name}.json"
                    p.write_text(json.dumps(mut), encoding="utf-8")
                    v = self.verify_tlb_json(p, expected_exit=1, expected_consistent=False, expected_accepted=False)
                    self.assertEqual(v["reason_code"], exp_reason)

            # Strict JSON gates: duplicate key, NaN, depth > 64
            dup_path = cwd / "dup.json"
            dup_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            v_dup = self.verify_tlb_json(dup_path, expected_exit=1, expected_consistent=False, expected_accepted=False, include_binary=False, require_raw_timing=False)
            self.assertEqual(v_dup["reason_code"], "duplicate-json-key")

            nan_path = cwd / "nan.json"
            nan_path.write_text('{"schema_version": 5, "x": NaN}', encoding="utf-8")
            v_nan = self.verify_tlb_json(nan_path, expected_exit=1, expected_consistent=False, expected_accepted=False, include_binary=False, require_raw_timing=False)
            self.assertEqual(v_nan["reason_code"], "nonfinite-json-number")

            deep = {"tail": 1}
            for _ in range(70):
                deep = {"nest": deep}
            deep_path = cwd / "deep.json"
            deep_path.write_text(json.dumps(deep), encoding="utf-8")
            v_deep = self.verify_tlb_json(deep_path, expected_exit=2, expected_consistent=None, expected_accepted=False, include_binary=False, require_raw_timing=False)
            self.assertEqual(v_deep["reason_code"], "unsupported-structure-limit")

    def test_t4_live_sweep_artifact_tamper_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-sweep-tamper-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "sweep_good.json"
            proc = self.run_binary(
                ["-T", "-D", "low", "--seed", "42", "-S", "latency-chain-mode=random-box,same-random-in-box", "-o", str(out)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc, "live sweep tamper baseline")
            base_sweep = self.assert_atomic_json_file(out)
            self.verify_tlb_json(out)

            tampers = [
                ("bad_conclusions", lambda s: s.update(conclusions_valid=False), "sweep-status-mismatch"),
                ("bad_completed_runs", lambda s: s.update(completed_runs=1), "sweep-completed-runs-mismatch"),
                ("bad_nested_accepted", lambda s: s["runs"][1]["result"].update(run_accepted=False), "run-acceptance-mismatch"),
                ("bad_nested_rs", lambda s: s["runs"][0]["result"]["configuration"]["resolved_sources"].update(latency_chain_mode="explicit"), "resolved-sources-invalid"),
            ]
            for name, mut_fn, exp_reason in tampers:
                with self.subTest(tamper=name):
                    mut = copy.deepcopy(base_sweep)
                    mut_fn(mut)
                    p = cwd / f"{name}.json"
                    p.write_text(json.dumps(mut), encoding="utf-8")
                    v = self.verify_tlb_json(p, expected_exit=1, expected_consistent=False, expected_accepted=False)
                    self.assertEqual(v["reason_code"], exp_reason)

    def test_t4_sibling_modes_help_non_regression(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tlb-e2e-siblings-") as tmpdir:
            cwd = Path(tmpdir)
            for flag in ("-B", "-L", "-P", "-C", "-G", "-M"):
                with self.subTest(flag=flag):
                    proc = self.run_binary([flag, "-h"], cwd=cwd)
                    self.assert_run_succeeded(proc, f"sibling {flag} -h")
                    self.assertEqual(proc.stderr.strip(), "")


def iter_test_ids(suite: unittest.TestSuite) -> list[str]:
    ids: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(iter_test_ids(item))
        else:
            ids.append(item.id())
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier 1-4 TLB E2E acceptance suite.")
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
