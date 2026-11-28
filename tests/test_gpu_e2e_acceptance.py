#!/usr/bin/env python3
# Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end Tier 1-4 acceptance test suite for standalone --gpu-bandwidth (-G).

Usage:
  python3 tests/test_gpu_e2e_acceptance.py [--binary ./memory_benchmark] [--list] [-v]
  MEMORY_BENCHMARK_BIN=./memory_benchmark python3 -m unittest -v tests/test_gpu_e2e_acceptance.py
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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
GPU_VERIFIER = SCRIPT_DIR / "verify_gpu_bandwidth_result.py"

GPU_METHODOLOGY = (
    "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"
)

EXPECTED_TOP_LEVEL_KEYS = (
    "schema_version",
    "mode",
    "methodology_version",
    "component_identities",
    "software",
    "build_manifest",
    "status",
    "reason_code",
    "interruption_requested",
    "results_complete",
    "run_accepted",
    "operation_order_balance_complete",
    "execution_time_sec",
    "dram_residency",
    "payload_semantics",
    "copy_payload_semantics",
    "methodology",
    "configuration",
    "counters",
    "checkpoint_lifecycle",
    "environment",
    "backend",
    "memory_budget",
    "work_plans",
    "excluded_calibration_attempts",
    "measurements",
    "loop_records",
    "aggregates",
    "quality_warnings",
)

EXPECTED_COMPONENT_IDENTITIES = {
    "version": "gpu-bandwidth-components-v1",
    "kernel_revision": "gpu-linear-word-mod32-tg-reduce-v2",
    "msl_language_version": "2.3",
    "timed_accumulator_algorithm": "gpu-dual-mod32-v2",
    "final_checksum_algorithm": "gpu-dual-mod32-v1",
    "run_policy_version": "bounded-loop-snapshots-v1",
}

DEFAULT_RUN_TIMEOUT_SEC = 180
INTERRUPT_TIMEOUT_SEC = 30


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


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
        require_gpu_timing: bool = True,
        extra_args: list[str] | None = None,
        stdin_text: str | None = None,
    ) -> dict:
        self.assertTrue(verifier_script.is_file(), f"Missing verifier script: {verifier_script}")
        target = "-" if stdin_text is not None else str(json_path)
        cmd = [sys.executable, str(verifier_script), target]
        if include_binary:
            target_bin = binary_path if binary_path is not None else self.binary_path
            cmd.extend(["--binary", str(target_bin)])
        if require_gpu_timing:
            cmd.append("--require-gpu-timing")
        if extra_args:
            cmd.extend(extra_args)

        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            expected_exit,
            f"Verifier exit mismatch for {cmd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        try:
            verdict = json.loads(proc.stdout.strip())
        except json.JSONDecodeError as exc:
            self.fail(
                f"Verifier did not emit valid JSON on stdout: {exc}\n"
                f"cmd: {cmd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        self.assertIsInstance(verdict, dict)
        return verdict

    def verify_gpu_json(
        self,
        json_path: Path,
        *,
        expected_exit: int = 0,
        expected_consistent: bool | None = True,
        expected_accepted: bool = True,
        binary_path: Path | None = None,
        include_binary: bool = True,
        require_gpu_timing: bool = True,
        extra_args: list[str] | None = None,
        stdin_text: str | None = None,
    ) -> dict:
        verdict = self.invoke_verifier(
            GPU_VERIFIER,
            json_path,
            expected_exit=expected_exit,
            binary_path=binary_path,
            include_binary=include_binary,
            require_gpu_timing=require_gpu_timing,
            extra_args=extra_args,
            stdin_text=stdin_text,
        )
        self.assertEqual(verdict.get("artifact_consistent"), expected_consistent)
        self.assertEqual(verdict.get("run_accepted"), expected_accepted)
        return verdict


class Tier1GpuBandwidthFeatureTests(E2EAcceptanceTestCase):
    """Tier 1: Help isolation, auto-calibrated Schema-2 runs, explicit iterations, and transports."""

    def test_t1_help_variants_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-help-") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-G", "-h"],
                ["--gpu-bandwidth", "--help"],
                ["-G", "-h", "-o", "-"],
                ["--gpu-bandwidth", "--output=should_not_exist.json", "--help"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_succeeded(proc, f"help {args}")
                    self.assertEqual(proc.stderr.strip(), "")
                    self.assertIn("Options for standalone GPU memory bandwidth mode:", proc.stdout)
                    self.assertIn("schema 2", proc.stdout)
                    for token in ("-G, --gpu-bandwidth", "-b, --buffer-size", "-i, --iterations", "-r, --count", "--seed", "-o, --output", "-h, --help"):
                        self.assertIn(token, proc.stdout)
            self.assertEqual(list(cwd.iterdir()), [])

    def test_t1_auto_calibrated_direct_schema2_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-auto-") as tmpdir:
            cwd = Path(tmpdir)
            out = cwd / "auto_gpu.json"
            proc = self.run_binary(["-G", "-b", "64", "-o", str(out)], cwd=cwd)
            self.assert_run_succeeded(proc, "auto-calibrated -G -b 64")
            self.assertIn("GPU memory bandwidth", proc.stdout)
            self.assertIn(f"Results saved to: {out}", proc.stdout)

            doc = self.assert_atomic_json_file(out)
            self.assertEqual(tuple(doc.keys()), EXPECTED_TOP_LEVEL_KEYS)
            self.assertEqual(doc["schema_version"], 2)
            self.assertEqual(doc["mode"], "gpu_bandwidth")
            self.assertEqual(doc["methodology_version"], GPU_METHODOLOGY)
            self.assertEqual(doc["component_identities"], EXPECTED_COMPONENT_IDENTITIES)
            self.assertEqual(doc["software"]["version"], "0.66.0")
            self.assertEqual(doc["build_manifest"]["binary_sha256"], sha256_file(self.binary_path))
            self.assertEqual(doc["status"], "complete")
            self.assertEqual(doc["reason_code"], "complete")
            self.assertIs(doc["results_complete"], True)
            self.assertIs(doc["run_accepted"], True)
            self.assertIs(doc["operation_order_balance_complete"], True)

            cfg = doc["configuration"]
            self.assertEqual(cfg["buffer_size_mb"], 64)
            self.assertIsNone(cfg["iterations"])
            self.assertEqual(cfg["work_policy"], "automatic-calibration")
            self.assertEqual(cfg["loop_count"], 3)
            self.assertEqual(cfg["seed_source"], "generated")
            self.assertNotEqual(cfg["base_seed_uint64_decimal"], "0")

            life = doc["checkpoint_lifecycle"]
            self.assertEqual(life["snapshot_interval_loops"], 1)
            self.assertEqual(life["prior_file_writer_attempts"], 2)
            self.assertEqual(life["prior_successful_file_writes"], 2)
            self.assertIs(life["checkpoint_failed"], False)

            for op in ("read", "write", "copy"):
                self.assertGreater(len(doc["excluded_calibration_attempts"][op]), 0)

            verdict = self.verify_gpu_json(out)
            self.assertEqual(verdict["checks"]["build"], "binary-bound")
            self.assertEqual(verdict["checks"]["timing"], "gpu-timestamps")
            self.assertEqual(verdict["checks"]["checksum"], "independent-oracle")

    def test_t1_explicit_iterations_count_variants_and_transports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-t1-") as tmpdir:
            cwd = Path(tmpdir)

            # Unbalanced -r 1 with explicit -i 2
            unbal = cwd / "unbalanced.json"
            proc1 = self.run_binary(["-G", "-b", "64", "-i", "2", "-r", "1", "-o", str(unbal)], cwd=cwd)
            self.assert_run_succeeded(proc1, "explicit -i 2 -r 1")
            doc1 = self.assert_atomic_json_file(unbal)
            self.assertIs(doc1["results_complete"], True)
            self.assertIs(doc1["run_accepted"], True)
            self.assertIs(doc1["operation_order_balance_complete"], False)
            self.assertIn("operation-order-not-balanced", doc1["quality_warnings"])
            self.assertEqual(doc1["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0)
            self.verify_gpu_json(unbal)

            # Balanced -r 3 with explicit -i 2
            bal = cwd / "balanced.json"
            proc2 = self.run_binary(["-G", "-b", "64", "-i", "2", "-r", "3", "-o", str(bal)], cwd=cwd)
            self.assert_run_succeeded(proc2, "explicit -i 2 -r 3")
            doc2 = self.assert_atomic_json_file(bal)
            self.assertIs(doc2["operation_order_balance_complete"], True)
            self.assertEqual(doc2["checkpoint_lifecycle"]["prior_file_writer_attempts"], 2)
            self.verify_gpu_json(bal)

            # Console-only (no -o)
            console_dir = cwd / "console_only"
            console_dir.mkdir()
            proc_con = self.run_binary(["-G", "-b", "64", "-i", "1", "-r", "1"], cwd=console_dir)
            self.assert_run_succeeded(proc_con, "console-only")
            self.assertEqual(list(console_dir.iterdir()), [])
            self.assertIn("GPU memory bandwidth", proc_con.stdout)

            # Stdout transport (-o -) + stdin verifier check
            stdout_dir = cwd / "stdout_dir"
            stdout_dir.mkdir()
            proc_out = self.run_binary(["-G", "-b", "64", "-i", "1", "-r", "1", "-o", "-"], cwd=stdout_dir)
            self.assert_run_succeeded(proc_out, "stdout -o -")
            doc_out = self.assert_stdout_json_transport(proc_out, stdout_dir)
            self.assertEqual(doc_out["configuration"]["output_file"], "-")
            self.assertEqual(doc_out["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0)
            self.verify_gpu_json(stdout_dir / "unused.json", stdin_text=proc_out.stdout)

            # Inline --option=value
            inline = cwd / "inline.json"
            proc_in = self.run_binary(
                [
                    "--gpu-bandwidth",
                    "--buffer-size=64",
                    "--iterations=1",
                    "--count=1",
                    "--seed=424242",
                    f"--output={inline}",
                ],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_in, "inline --option=value")
            doc_in = self.assert_atomic_json_file(inline)
            self.assertEqual(doc_in["configuration"]["base_seed_uint64_decimal"], "424242")
            self.verify_gpu_json(inline)

            # Flag-shaped filenames (-o -B and -o ./-)
            for target_name in ("-B", "./-"):
                with self.subTest(target=target_name):
                    sub_dir = cwd / ("dash_b" if target_name == "-B" else "dot_dash")
                    sub_dir.mkdir()
                    proc_fs = self.run_binary(
                        ["-G", "-b", "64", "-i", "1", "-r", "1", "-o", target_name],
                        cwd=sub_dir,
                    )
                    self.assert_run_succeeded(proc_fs, f"flag-shaped -o {target_name}")
                    target_path = sub_dir / target_name
                    self.assert_atomic_json_file(target_path)
                    self.verify_gpu_json(target_path)


class Tier2GpuBandwidthBoundariesAndCheckpointsTests(E2EAcceptanceTestCase):
    """Tier 2: Bounded loop checkpoints, buffer sizes, seed determinism, and verifier budget."""

    def test_t2_nine_loop_bounded_file_checkpoints_vs_stdout_lazy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-ckpt-") as tmpdir:
            cwd = Path(tmpdir)
            file_out = cwd / "loops9.json"
            proc_file = self.run_binary(
                ["-G", "-b", "64", "-i", "1", "-r", "9", "--seed", "424242", "-o", str(file_out)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_file, "9-loop file checkpoints")
            doc_file = self.assert_atomic_json_file(file_out)
            life_file = doc_file["checkpoint_lifecycle"]
            self.assertEqual(life_file["snapshot_interval_loops"], 2)
            self.assertEqual(life_file["prior_file_writer_attempts"], 4)
            self.assertEqual(life_file["prior_successful_file_writes"], 4)
            self.assertIs(doc_file["run_accepted"], True)
            self.assertIs(doc_file["operation_order_balance_complete"], True)
            self.verify_gpu_json(file_out)

            proc_stdout = self.run_binary(
                ["-G", "-b", "64", "-i", "1", "-r", "9", "--seed", "424242", "-o", "-"],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_stdout, "9-loop stdout lazy checkpoints")
            doc_stdout = self.assert_stdout_json_transport(proc_stdout, cwd)
            life_stdout = doc_stdout["checkpoint_lifecycle"]
            self.assertEqual(life_stdout["snapshot_interval_loops"], 2)
            self.assertEqual(life_stdout["prior_file_writer_attempts"], 0)
            self.assertEqual(life_stdout["prior_successful_file_writes"], 0)
            self.assertIs(doc_stdout["run_accepted"], True)
            self.verify_gpu_json(cwd / "unused.json", stdin_text=proc_stdout.stdout)

    def test_t2_buffer_size_seed_determinism_and_work_limit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-det-") as tmpdir:
            cwd = Path(tmpdir)
            p_a1 = cwd / "seed_a1.json"
            p_a2 = cwd / "seed_a2.json"
            p_b1 = cwd / "seed_b1.json"
            for path, seed in ((p_a1, "123456"), (p_a2, "123456"), (p_b1, "654321")):
                proc = self.run_binary(
                    ["-G", "-b", "64", "-i", "2", "-r", "1", "--seed", seed, "-o", str(path)],
                    cwd=cwd,
                )
                self.assert_run_succeeded(proc, f"seed {seed}")
                self.verify_gpu_json(path)

            doc_a1 = self.assert_atomic_json_file(p_a1)
            doc_a2 = self.assert_atomic_json_file(p_a2)
            doc_b1 = self.assert_atomic_json_file(p_b1)
            for idx in range(3):
                self.assertEqual(
                    doc_a1["work_plans"][idx]["operation_seed_uint64_decimal"],
                    doc_a2["work_plans"][idx]["operation_seed_uint64_decimal"],
                )
                self.assertNotEqual(
                    doc_a1["work_plans"][idx]["operation_seed_uint64_decimal"],
                    doc_b1["work_plans"][idx]["operation_seed_uint64_decimal"],
                )
                self.assertEqual(
                    doc_a1["measurements"][idx]["timed"]["expected_timed_accumulator"],
                    doc_a2["measurements"][idx]["timed"]["expected_timed_accumulator"],
                )
                self.assertEqual(
                    doc_a1["measurements"][idx]["validation"]["expected_final_checksum"],
                    doc_a2["measurements"][idx]["validation"]["expected_final_checksum"],
                )

            # --seed 0 and -b 128
            p_zero = cwd / "seed_zero.json"
            proc_z = self.run_binary(
                ["-G", "-b", "128", "-i", "1", "-r", "1", "--seed", "0", "-o", str(p_zero)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc_z, "--seed 0 -b 128")
            doc_z = self.assert_atomic_json_file(p_zero)
            self.assertEqual(doc_z["configuration"]["base_seed_uint64_decimal"], "0")
            self.assertEqual(doc_z["configuration"]["seed_source"], "user")
            self.assertEqual(doc_z["configuration"]["buffer_size_mb"], 128)
            self.assertEqual(doc_z["configuration"]["buffer_size_bytes"], str(128 * 1024 * 1024))
            self.verify_gpu_json(p_zero)

            # --max-work 1 budget exhaustion -> exit 2
            verdict_lim = self.verify_gpu_json(
                p_a1,
                expected_exit=2,
                expected_consistent=None,
                expected_accepted=False,
                extra_args=["--max-work", "1"],
            )
            self.assertEqual(verdict_lim["reason_code"], "unsupported-work-limit")


class Tier3GpuBandwidthNegativeAndPreflightTests(E2EAcceptanceTestCase):
    """Tier 3: Direct-only whitelist enforcement, invalid inputs, unwritable I/O, and budget overflow."""

    def test_t3_whitelist_and_sweep_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-neg-") as tmpdir:
            cwd = Path(tmpdir)
            rejected_cases = [
                ["-G", "-S", "buffer-size=64,128"],
                ["-G", "--sweep", "buffer-size=64"],
                ["-G", "--sweep-max-runs", "2"],
                ["-G", "-X", "2"],
                ["-G", "-B"],
                ["-G", "-L"],
                ["-G", "-P"],
                ["-G", "-T"],
                ["-G", "-C"],
                ["-G", "-M"],
                ["-G", "-k", "16"],
                ["-G", "-t", "2"],
                ["-G", "-u"],
                ["-G", "-n", "1"],
                ["-G", "-s", "64"],
                ["-G", "-m", "auto"],
                ["-G", "-l", "16"],
                ["-G", "-D", "low"],
                ["-G", "--compare-locality"],
                ["-G", "--bogus-gpu-flag"],
                ["-b", "64"],
            ]
            for args in rejected_cases:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"rejected {args}")

    def test_t3_invalid_values_caps_and_unwritable_io(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-caps-") as tmpdir:
            cwd = Path(tmpdir)
            invalid_value_cases = [
                ["-G", "-b", "0"],
                ["-G", "-b", "63"],
                ["-G", "-i", "0"],
                ["-G", "-b", "64", "-i", "513"],
                ["-G", "-r", "0"],
                ["-G", "-r", "33334"],
                ["-G", "--seed", "-1"],
                ["-G", "-b", "64", "--seed", "abc"],
            ]
            for args in invalid_value_cases:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"invalid value {args}")

            # Empty -o "" cleanly disables JSON
            disabled_dir = cwd / "disabled_json"
            disabled_dir.mkdir()
            proc_dis = self.run_binary(
                ["-G", "-b", "64", "-i", "1", "-r", "1", "-o", ""],
                cwd=disabled_dir,
            )
            self.assert_run_succeeded(proc_dis, "empty -o disables JSON")
            self.assertEqual(list(disabled_dir.iterdir()), [])

            # Unwritable output target & directory target
            proc_bad_dir = self.run_binary(
                ["-G", "-b", "64", "-i", "1", "-r", "1", "-o", "/nonexistent_dir_e2e_gpu/out.json"],
                cwd=cwd,
            )
            self.assert_run_rejected(proc_bad_dir, "nonexistent parent dir")

            existing_dir = cwd / "already_a_dir"
            existing_dir.mkdir()
            proc_dir_target = self.run_binary(
                ["-G", "-b", "64", "-i", "1", "-r", "1", "-o", str(existing_dir)],
                cwd=cwd,
            )
            self.assert_run_rejected(proc_dir_target, "output path is directory")

            # Preflight max-buffer-length / memory-budget failure writes consistent failed JSON. The run ends
            # before resource allocation, so it publishes no schedule and its size does not follow --count.
            preflight_sizes = {}
            for loop_count in (1, 33333):
                with self.subTest(preflight_failure_loop_count=loop_count):
                    oversized_out = cwd / f"oversized_{loop_count}.json"
                    proc_big = self.run_binary(
                        ["-G", "-b", "1048576", "-r", str(loop_count), "-o", str(oversized_out)],
                        cwd=cwd,
                    )
                    self.assert_run_rejected(proc_big, "oversized buffer preflight failure")
                    big_doc = self.assert_atomic_json_file(oversized_out)
                    self.assertEqual(big_doc["status"], "failed")
                    self.assertIn(
                        big_doc["reason_code"], ("max-buffer-length-exceeded", "memory-budget-exceeded")
                    )
                    self.assertIs(big_doc["run_accepted"], False)
                    self.assertEqual(big_doc["backend"]["allocation"]["status"], "failed")
                    self.assertEqual(big_doc["backend"]["allocation"]["reason_code"], "allocation-not-attempted")
                    self.assertEqual(big_doc["measurements"], [])
                    self.assertEqual(big_doc["loop_records"], [])
                    self.assertEqual(big_doc["counters"]["planned_loops"], loop_count)
                    self.assertEqual(big_doc["counters"]["planned_measurements"], 0)
                    for operation in ("read", "write", "copy"):
                        self.assertEqual(big_doc["aggregates"][operation]["status"], "unavailable")
                    self.verify_gpu_json(
                        oversized_out,
                        expected_exit=1,
                        expected_consistent=True,
                        expected_accepted=False,
                        require_gpu_timing=False,
                    )
                    preflight_sizes[loop_count] = oversized_out.stat().st_size
            self.assertLess(abs(preflight_sizes[33333] - preflight_sizes[1]), 1024)


class Tier4GpuBandwidthFaultToleranceAndTamperTests(E2EAcceptanceTestCase):
    """Tier 4: Graceful SIGINT/SIGTERM, live verifier tamper checks, strict JSON, and sibling help."""

    def test_t4_sigint_and_sigterm_graceful_interruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-sig-") as tmpdir:
            cwd = Path(tmpdir)
            for sig, label in ((signal.SIGINT, "sigint"), (signal.SIGTERM, "sigterm")):
                with self.subTest(signal=label):
                    out = cwd / f"interrupted_{label}.json"
                    proc = self.run_binary_and_interrupt(
                        ["-G", "-b", "256", "-i", "100", "-r", "30", "--seed", "42", "-o", str(out)],
                        cwd=cwd,
                        sig=sig,
                        wait_for_marker="Running GPU memory bandwidth benchmark...",
                        wait_for_output_timeout=15.0,
                        post_signal_delay=0.25,
                    )
                    self.assert_graceful_interruption(proc, f"GPU {label}")
                    doc = self.assert_atomic_json_file(out)
                    self.assertEqual(doc["status"], "interrupted")
                    self.assertIs(doc["interruption_requested"], True)
                    self.assertIs(doc["results_complete"], False)
                    self.assertIs(doc["run_accepted"], False)
                    self.verify_gpu_json(
                        out,
                        expected_exit=1,
                        expected_consistent=True,
                        expected_accepted=False,
                        require_gpu_timing=False,
                    )

    def test_t4_live_verifier_tamper_sweep_rejection_and_strict_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-tamper-") as tmpdir:
            cwd = Path(tmpdir)
            good = cwd / "good.json"
            proc = self.run_binary(
                ["-G", "-b", "64", "-i", "2", "-r", "3", "--seed", "424242", "-o", str(good)],
                cwd=cwd,
            )
            self.assert_run_succeeded(proc, "live tamper baseline")
            base_doc = self.assert_atomic_json_file(good)
            self.verify_gpu_json(good)

            # --require-raw-timing accepted cleanly on valid GPU artifact
            self.verify_gpu_json(good, extra_args=["--require-raw-timing"])

            # Wrong binary mismatch
            fake_bin = cwd / "other_binary"
            fake_bin.write_bytes(b"not-the-real-binary")
            fake_bin.chmod(0o755)
            v_bin = self.verify_gpu_json(
                good,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                binary_path=fake_bin,
            )
            self.assertEqual(v_bin["reason_code"], "binary-hash-mismatch")

            # Live tamper mutations
            tampers = (
                ("bad_exp_acc", lambda d: d["measurements"][0]["timed"]["expected_timed_accumulator"].update(first_uint32_decimal="0"), "expected-timed-accumulator-mismatch"),
                ("bad_act_acc", lambda d: d["measurements"][0]["timed"]["actual_timed_accumulator"].update(first_uint32_decimal="0"), "actual-timed-accumulator-mismatch"),
                ("bad_exp_chk", lambda d: d["measurements"][1]["validation"]["expected_final_checksum"].update(first_uint32_decimal="0"), "expected-final-checksum-mismatch"),
                ("bad_act_chk", lambda d: d["measurements"][1]["validation"]["actual_final_checksum"].update(second_uint32_decimal="0"), "actual-final-checksum-mismatch"),
                ("bad_plan_id", lambda d: d["work_plans"][0].update(plan_identity="tampered"), "plan-identity-mismatch"),
                ("bad_payload_bytes", lambda d: d["work_plans"][0].update(exact_payload_bytes="1"), "plan-bytes-mismatch"),
                ("bad_gpu_ts", lambda d: d["measurements"][0]["timed"].update(gpu_elapsed_seconds=99.0), "gpu-timing-invalid"),
                ("bad_bw", lambda d: d["measurements"][0].update(value_gb_s=1.0), "rate-mismatch"),
                ("bad_loop_sync", lambda d: d["loop_records"][0]["measurements"][0].update(value_gb_s=1.0), "loop-measurements-mismatch"),
                ("bad_ckpt_attempts", lambda d: d["checkpoint_lifecycle"].update(prior_file_writer_attempts=0, prior_successful_file_writes=0), "checkpoint-counts"),
                ("bad_accepted", lambda d: d.update(run_accepted=False), "run-acceptance-mismatch"),
            )
            for name, mut_fn, exp_reason in tampers:
                with self.subTest(tamper=name):
                    mut = copy.deepcopy(base_doc)
                    mut_fn(mut)
                    p = cwd / f"{name}.json"
                    p.write_text(json.dumps(mut), encoding="utf-8")
                    v = self.verify_gpu_json(
                        p, expected_exit=1, expected_consistent=False, expected_accepted=False
                    )
                    self.assertEqual(v["reason_code"], exp_reason)

            # Sweep envelope passed to GPU verifier -> exit 2 unsupported-sweep
            sweep_path = cwd / "sweep.json"
            sweep_path.write_text(
                json.dumps({"configuration": {"mode": "sweep", "base_mode": "gpu_bandwidth"}}),
                encoding="utf-8",
            )
            v_sw = self.verify_gpu_json(
                sweep_path,
                expected_exit=2,
                expected_consistent=None,
                expected_accepted=False,
                include_binary=False,
                require_gpu_timing=False,
            )
            self.assertEqual(v_sw["reason_code"], "unsupported-sweep")

            # Strict JSON gates: duplicate key, NaN, depth > 64
            dup_path = cwd / "dup.json"
            dup_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            v_dup = self.verify_gpu_json(
                dup_path,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                include_binary=False,
                require_gpu_timing=False,
            )
            self.assertEqual(v_dup["reason_code"], "duplicate-json-key")

            nan_path = cwd / "nan.json"
            nan_path.write_text('{"schema_version": 2, "x": NaN}', encoding="utf-8")
            v_nan = self.verify_gpu_json(
                nan_path,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                include_binary=False,
                require_gpu_timing=False,
            )
            self.assertEqual(v_nan["reason_code"], "nonfinite-json-number")

            deep = {"tail": 1}
            for _ in range(70):
                deep = {"nest": deep}
            deep_path = cwd / "deep.json"
            deep_path.write_text(json.dumps(deep), encoding="utf-8")
            v_deep = self.verify_gpu_json(
                deep_path,
                expected_exit=2,
                expected_consistent=None,
                expected_accepted=False,
                include_binary=False,
                require_gpu_timing=False,
            )
            self.assertEqual(v_deep["reason_code"], "unsupported-structure-limit")

    def test_t4_sibling_modes_help_non_regression(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gpu-e2e-siblings-") as tmpdir:
            cwd = Path(tmpdir)
            for flag in ("-B", "-L", "-P", "-T", "-C", "-M"):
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
    parser = argparse.ArgumentParser(description="Run Tier 1-4 GPU bandwidth E2E acceptance suite.")
    parser.add_argument(
        "--binary",
        help="Path to memory_benchmark binary (default: MEMORY_BENCHMARK_BIN or ./memory_benchmark)",
    )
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
