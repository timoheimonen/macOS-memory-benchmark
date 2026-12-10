#!/usr/bin/env python3
# Copyright 2026 Timo Heimonen <timo.heimonen@proton.me>
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end Tier 1-4 acceptance test suite for standalone --llm-memory (-M).

Covers all 8 execution profiles (CPU & Metal × decode/prefill × contiguous/paged),
transports, parameter sweeps, CLI validation/preflight rejections, graceful
SIGINT/SIGTERM interruption, seed determinism, and live binary-bound tamper gates.

Usage:
  python3 tests/test_llm_e2e_acceptance.py [--binary ./memory_benchmark] [--list] [-v]
  MEMORY_BENCHMARK_BIN=./memory_benchmark python3 -m unittest -v tests/test_llm_e2e_acceptance.py
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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
LLM_VERIFIER = SCRIPT_DIR / "verify_llm_result.py"

DEFAULT_RUN_TIMEOUT_SEC = 180
INTERRUPT_TIMEOUT_SEC = 30


def read_expected_softversion() -> str:
    header = (REPO_ROOT / "src/core/config/version.h").read_text(encoding="utf-8")
    match = re.search(r'#define\s+SOFTVERSION\s+"([^"]+)"', header)
    if match is None:
        raise RuntimeError("Could not parse SOFTVERSION from src/core/config/version.h")
    return match.group(1)


EXPECTED_SOFTVERSION = read_expected_softversion()


def resolve_binary_path(raw_path: str | None = None) -> Path:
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


def base_profile_args(
    *,
    backend: str = "cpu",
    phase: str = "decode",
    kv_layout: str = "contiguous",
    iterations: int | None = 1,
    count: int = 1,
    seed: str = "42",
    threads: int | None = None,
) -> list[str]:
    args = [
        "-M",
        "--llm-memory-backend",
        backend,
        "--phase",
        phase,
        "--kv-layout",
        kv_layout,
        "--weight-size-mb",
        "1",
        "--layers",
        "2",
        "--query-heads",
        "4",
        "--kv-heads",
        "2",
        "--head-dim",
        "64",
        "--kv-element-bytes",
        "2",
        "--batch-size",
        "1",
        "-r",
        str(count),
        "--seed",
        seed,
    ]
    if phase == "decode":
        args.extend(["--context-tokens", "64"])
    else:
        args.extend(["--prompt-tokens", "64", "--attention-query-tile-tokens", "16"])
    if kv_layout == "paged":
        args.extend(["--kv-block-tokens", "16"])
    if iterations is not None:
        args.extend(["-i", str(iterations)])
    if threads is not None:
        args.extend(["-t", str(threads)])
    return args


class E2EAcceptanceTestCase(unittest.TestCase):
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
                    saw_output = True
                if saw_output:
                    time.sleep(post_signal_delay)
                    break

            if proc.poll() is None:
                proc.send_signal(sig)
            else:
                self.fail(
                    f"Process exited before signal {sig} could be delivered (rc={proc.returncode})\n"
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
                stdout_chunks.append(rem_out or "")
                stderr_chunks.append(rem_err or "")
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
                f"cmd: {proc.args}\nstdout tail:\n{proc.stdout[-2000:]}\nstderr tail:\n{proc.stderr[-2000:]}"
            )

    def assert_run_rejected(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        self.assertGreater(
            proc.returncode,
            0,
            f"Expected clean non-zero exit ({context}), got {proc.returncode}\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}",
        )
        self.assertTrue(
            bool(proc.stderr.strip()),
            f"Expected stderr diagnostic ({context}), got empty stderr\ncmd: {proc.args}",
        )

    def assert_graceful_interruption(self, proc: subprocess.CompletedProcess[str], context: str = "") -> None:
        self.assertEqual(
            proc.returncode,
            0,
            f"Expected clean graceful-interruption exit 0 ({context}), got {proc.returncode}\n"
            f"cmd: {proc.args}\nstdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}",
        )

    def assert_atomic_json_file(self, json_path: Path) -> dict:
        self.assertTrue(json_path.is_file(), f"Expected JSON output file: {json_path}")
        self.assertFalse(Path(f"{json_path}.tmp").exists(), f"Leftover atomic temp file: {json_path}.tmp")
        return json.loads(json_path.read_text(encoding="utf-8"))

    def assert_stdout_json_transport(self, proc: subprocess.CompletedProcess[str], cwd: Path) -> dict:
        self.assertFalse((cwd / "-").exists(), "Unexpected literal '-' file created in cwd")
        self.assertFalse((cwd / "-.tmp").exists(), "Unexpected '-.tmp' file created in cwd")
        doc = json.loads(proc.stdout.strip())
        self.assertIsInstance(doc, dict)
        self.assertTrue(proc.stderr.strip(), "Expected human log output on stderr for -o -")
        return doc

    def verify_llm_json(
        self,
        json_path: Path,
        *,
        expected_exit: int = 0,
        expected_consistent: bool | None = True,
        expected_accepted: bool = True,
        binary_path: Path | None = None,
        include_binary: bool = True,
        require_raw_timing: bool = True,
        extra_args: list[str] | None = None,
        stdin_text: str | None = None,
    ) -> dict:
        self.assertTrue(LLM_VERIFIER.is_file(), f"Missing verifier script: {LLM_VERIFIER}")
        target = "-" if stdin_text is not None else str(json_path)
        cmd = [sys.executable, str(LLM_VERIFIER), target]
        if include_binary:
            cmd.extend(["--binary", str(binary_path if binary_path is not None else self.binary_path)])
        if require_raw_timing:
            cmd.append("--require-raw-timing")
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
        verdict = json.loads(proc.stdout.strip())
        self.assertEqual(verdict.get("artifact_consistent"), expected_consistent)
        self.assertEqual(verdict.get("run_accepted"), expected_accepted)
        return verdict


class Tier1LlmFeatureTests(E2EAcceptanceTestCase):
    """Tier 1: Help isolation, all 8 CPU/Metal profiles, and output transports."""

    def test_t1_help_variants_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-help-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)
            for args in (
                ["-M", "-h"],
                ["--llm-memory", "--help"],
                ["-M", "-h", "-o", "never_created.json"],
            ):
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_succeeded(proc, f"help {args}")
                    self.assertEqual(proc.stderr.strip(), "")
                    self.assertIn("Options for standalone CPU/Metal synthetic LLM memory mode:", proc.stdout)
                    self.assertIn("schema 2", proc.stdout)
            self.assertEqual(list(cwd.iterdir()), [])

    def test_t1_all_four_cpu_profiles_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-cpu-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)
            for phase in ("decode", "prefill"):
                for layout in ("contiguous", "paged"):
                    with self.subTest(phase=phase, kv_layout=layout):
                        out = cwd / f"cpu_{phase}_{layout}.json"
                        args = base_profile_args(
                            backend="cpu",
                            phase=phase,
                            kv_layout=layout,
                            iterations=1,
                            count=1,
                            seed="42",
                            threads=2,
                        ) + ["-o", str(out)]
                        proc = self.run_binary(args, cwd=cwd)
                        self.assert_run_succeeded(proc, f"cpu {phase} {layout}")
                        doc = self.assert_atomic_json_file(out)
                        self.assertEqual(doc["schema_version"], 2)
                        self.assertEqual(doc["mode"], "llm_memory")
                        self.assertEqual(doc["software"]["version"], EXPECTED_SOFTVERSION)
                        self.assertEqual(doc["build_manifest"]["binary_sha256"], sha256_file(self.binary_path))
                        self.assertEqual(doc["configuration"]["backend"], "cpu")
                        self.assertEqual(doc["configuration"]["phase"], phase)
                        self.assertEqual(doc["configuration"]["kv_layout"], layout)
                        self.assertEqual(doc["status"], "complete")
                        self.assertIs(doc["run_accepted"], True)
                        v = self.verify_llm_json(out)
                        self.assertEqual(v["checks"]["build"], "binary-bound")
                        self.assertEqual(v["checks"]["checksum"], "independent-oracle")

    def test_t1_all_four_metal_profiles_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-metal-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)
            for phase in ("decode", "prefill"):
                for layout in ("contiguous", "paged"):
                    with self.subTest(phase=phase, kv_layout=layout):
                        out = cwd / f"metal_{phase}_{layout}.json"
                        args = base_profile_args(
                            backend="metal",
                            phase=phase,
                            kv_layout=layout,
                            iterations=1,
                            count=1,
                            seed="42",
                        ) + ["-o", str(out)]
                        proc = self.run_binary(args, cwd=cwd)
                        self.assert_run_succeeded(proc, f"metal {phase} {layout}")
                        doc = self.assert_atomic_json_file(out)
                        self.assertEqual(doc["schema_version"], 2)
                        self.assertEqual(doc["configuration"]["backend"], "metal")
                        self.assertEqual(doc["configuration"]["phase"], phase)
                        self.assertEqual(doc["configuration"]["kv_layout"], layout)
                        self.assertEqual(doc["status"], "complete")
                        self.assertIs(doc["run_accepted"], True)
                        v = self.verify_llm_json(out)
                        self.assertEqual(v["checks"]["build"], "binary-bound")
                        self.assertEqual(v["checks"]["checksum"], "independent-oracle")

    def test_t1_transports_stdout_console_only_and_flag_shaped(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-transports-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)

            # 1. -o - stdout JSON + verifier
            proc_out = self.run_binary(base_profile_args(threads=1) + ["-o", "-"], cwd=cwd)
            self.assert_run_succeeded(proc_out, "stdout -o -")
            doc_out = self.assert_stdout_json_transport(proc_out, cwd)
            self.assertEqual(doc_out["configuration"]["output_file"], "-")
            self.assertEqual(doc_out["checkpoint_lifecycle"]["prior_file_writer_attempts"], 0)
            captured_out = cwd / "captured_stdout.json"
            captured_out.write_text(proc_out.stdout, encoding="utf-8")
            self.verify_llm_json(captured_out)

            # 2. Console-only (no -o) creates no files
            con_dir = cwd / "console_only"
            con_dir.mkdir()
            proc_con = self.run_binary(base_profile_args(threads=1), cwd=con_dir)
            self.assert_run_succeeded(proc_con, "console only")
            self.assertEqual(list(con_dir.iterdir()), [])

            # 3. Flag-shaped output targets (-B, ./-)
            for target in ("-B", "./-"):
                with self.subTest(target=target):
                    sub = cwd / ("dash_b" if target == "-B" else "dot_dash")
                    sub.mkdir()
                    proc_fs = self.run_binary(base_profile_args(threads=1) + ["-o", target], cwd=sub)
                    self.assert_run_succeeded(proc_fs, f"flag-shaped {target}")
                    out_path = sub / target
                    self.assert_atomic_json_file(out_path)
                    self.verify_llm_json(out_path)


class Tier2LlmSweepAndBoundaryTests(E2EAcceptanceTestCase):
    """Tier 2: Sweeps, balanced counts, seed bounds, and verifier work limit."""

    def test_t2_sweeps_file_and_stdout_and_work_limit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-sweep-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)

            # 1. Decode paged multi-axis sweep (context-tokens x kv-block-tokens)
            sw_out = cwd / "llm_sweep.json"
            args_sw = [
                "-M",
                "--llm-memory-backend",
                "cpu",
                "--phase",
                "decode",
                "--kv-layout",
                "paged",
                "--weight-size-mb",
                "1",
                "--layers",
                "2",
                "--query-heads",
                "4",
                "--kv-heads",
                "2",
                "--head-dim",
                "64",
                "-t",
                "1",
                "-i",
                "1",
                "-r",
                "1",
                "--seed",
                "42",
                "-S",
                "context-tokens=32,64",
                "-S",
                "kv-block-tokens=16,32",
                "-X",
                "4",
                "-o",
                str(sw_out),
            ]
            proc_sw = self.run_binary(args_sw, cwd=cwd)
            self.assert_run_succeeded(proc_sw, "multi-axis LLM sweep")
            doc_sw = self.assert_atomic_json_file(sw_out)
            self.assertEqual(doc_sw["configuration"]["mode"], "sweep")
            self.assertEqual(doc_sw["configuration"]["base_mode"], "llm_memory")
            self.assertEqual(doc_sw["completed_runs"], 4)
            self.assertTrue(doc_sw["conclusions_valid"])
            self.verify_llm_json(sw_out)

            # 2. Stdout sweep (-o -)
            args_stdout_sw = [
                "-M",
                "--llm-memory-backend",
                "cpu",
                "--phase",
                "prefill",
                "--weight-size-mb",
                "1",
                "--layers",
                "2",
                "--query-heads",
                "4",
                "--kv-heads",
                "2",
                "--head-dim",
                "64",
                "--attention-query-tile-tokens",
                "16",
                "-t",
                "1",
                "-i",
                "1",
                "-r",
                "1",
                "--seed",
                "42",
                "-S",
                "prompt-tokens=32,64",
                "-o",
                "-",
            ]
            proc_std = self.run_binary(args_stdout_sw, cwd=cwd)
            self.assert_run_succeeded(proc_std, "stdout LLM sweep")
            doc_std = self.assert_stdout_json_transport(proc_std, cwd)
            self.assertEqual(doc_std["completed_runs"], 2)
            captured_sw = cwd / "captured_stdout_sweep.json"
            captured_sw.write_text(proc_std.stdout, encoding="utf-8")
            self.verify_llm_json(captured_sw)


class Tier3LlmNegativeAndPreflightTests(E2EAcceptanceTestCase):
    """Tier 3: Exclusions, invalid flags/values, sweep preflight, and unwritable I/O."""

    def test_t3_exclusions_invalid_values_and_unwritable_io(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-neg-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)
            unused = cwd / "must_not_exist.json"
            rejected_cases = [
                ["-M", "-B"],
                ["-M", "-L"],
                ["-M", "-P"],
                ["-M", "-T"],
                ["-M", "-C"],
                ["-M", "-G"],
                ["-M", "--unknown-option"],
                ["-M", "--llm-memory-backend", "metal", "-t", "2"],
                ["-M", "--phase", "decode", "--prompt-tokens", "64"],
                ["-M", "--phase", "prefill", "--context-tokens", "64"],
                ["-M", "--kv-layout", "contiguous", "--kv-block-tokens", "16"],
                ["-M", "--kv-layout", "paged", "--kv-block-tokens", "12"],
                ["-M", "--weight-size-mb", "1", "--layers", "2", "--query-heads", "3", "--kv-heads", "2", "--head-dim", "64", "--context-tokens", "64"],
                ["-M", "-S", "context-tokens=32,64"],
                base_profile_args(threads=1) + ["-S", "context-tokens=32,64", "-o", str(unused)],
            ]
            for args in rejected_cases:
                with self.subTest(args=args):
                    proc = self.run_binary(args, cwd=cwd)
                    self.assert_run_rejected(proc, f"rejected {args}")
                    self.assertFalse(unused.exists())

            blocker = cwd / "not_a_dir"
            blocker.write_text("file", encoding="utf-8")
            proc_io = self.run_binary(base_profile_args(threads=1) + ["-o", str(blocker / "out.json")], cwd=cwd)
            self.assert_run_rejected(proc_io, "unwritable output path")


class Tier4LlmFaultToleranceDeterminismAndTamperTests(E2EAcceptanceTestCase):
    """Tier 4: Graceful SIGINT/SIGTERM, seed determinism, and live binary-bound tampers."""

    def test_t4_sigint_and_sigterm_graceful_interruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-sig-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)
            for sig, label in ((signal.SIGINT, "sigint"), (signal.SIGTERM, "sigterm")):
                with self.subTest(signal=label):
                    out = cwd / f"interrupted_{label}.json"
                    args = base_profile_args(
                        backend="cpu",
                        phase="decode",
                        kv_layout="contiguous",
                        iterations=80,
                        count=40,
                        seed="42",
                        threads=2,
                    ) + ["-o", str(out)]
                    # Use a larger weight size (32 MiB) so 80 iterations takes >2s while staying within verifier --max-work.
                    args[args.index("--weight-size-mb") + 1] = "32"
                    proc = self.run_binary_and_interrupt(args, cwd=cwd, sig=sig, post_signal_delay=0.25)
                    self.assert_graceful_interruption(proc, f"LLM {label}")
                    doc = self.assert_atomic_json_file(out)
                    self.assertEqual(doc["status"], "interrupted")
                    self.assertIs(doc["interruption_requested"], True)
                    self.assertIs(doc["run_accepted"], False)
                    self.verify_llm_json(
                        out,
                        expected_exit=1,
                        expected_consistent=True,
                        expected_accepted=False,
                        require_raw_timing=False,
                    )

    def test_t4_seed_determinism_and_live_tamper_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-e2e-tamper-", dir="/tmp") as tmpdir:
            cwd = Path(tmpdir)
            out_a = cwd / "seed_a.json"
            out_b = cwd / "seed_b.json"
            out_c = cwd / "seed_c.json"
            for path, seed in ((out_a, "123456"), (out_b, "123456"), (out_c, "654321")):
                proc = self.run_binary(base_profile_args(count=3, seed=seed, threads=2) + ["-o", str(path)], cwd=cwd)
                self.assert_run_succeeded(proc, f"seed {seed}")
                self.verify_llm_json(path)

            doc_a = self.assert_atomic_json_file(out_a)
            doc_b = self.assert_atomic_json_file(out_b)
            doc_c = self.assert_atomic_json_file(out_c)
            self.assertEqual(
                doc_a["measurements"][0]["checksum"]["actual_run_checksum"],
                doc_b["measurements"][0]["checksum"]["actual_run_checksum"],
            )
            self.assertNotEqual(
                doc_a["measurements"][0]["checksum"]["actual_run_checksum"],
                doc_c["measurements"][0]["checksum"]["actual_run_checksum"],
            )

            # Wrong binary mismatch
            fake_bin = cwd / "other_binary"
            fake_bin.write_bytes(b"not-the-real-binary")
            fake_bin.chmod(0o755)
            v_bin = self.verify_llm_json(
                out_a,
                expected_exit=1,
                expected_consistent=False,
                expected_accepted=False,
                binary_path=fake_bin,
            )
            self.assertEqual(v_bin["reason_code"], "binary-hash-mismatch")

            # Live tamper mutations
            tampers = (
                ("bad_accepted", lambda d: d.update(run_accepted=False), "run-acceptance-mismatch"),
                ("bad_ckpt_policy", lambda d: d["checkpoint_lifecycle"].update(snapshot_interval_loops=99), "checkpoint-policy"),
                (
                    "bad_expected_checksum",
                    lambda d: d["resolved_plan"]["scenario_plans"][0]["expected_checksum"][
                        "expected_run_checksum"
                    ].update(state_a_uint64_decimal="0"),
                    "expected-run-checksum-mismatch",
                ),
                (
                    "bad_checksum_valid",
                    lambda d: d["measurements"][0]["checksum"].update(checksum_valid=False),
                    "checksum-valid-mismatch",
                ),
            )
            for name, mut_fn, exp_reason in tampers:
                with self.subTest(tamper=name):
                    mut = copy.deepcopy(doc_a)
                    mut_fn(mut)
                    p = cwd / f"{name}.json"
                    p.write_text(json.dumps(mut), encoding="utf-8")
                    v = self.verify_llm_json(p, expected_exit=1, expected_consistent=False, expected_accepted=False)
                    self.assertEqual(v["reason_code"], exp_reason)


def iter_test_ids(suite: unittest.TestSuite) -> list[str]:
    ids: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(iter_test_ids(item))
        else:
            ids.append(item.id())
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier 1-4 LLM memory E2E acceptance suite.")
    parser.add_argument("--binary", help="Path to memory_benchmark binary")
    parser.add_argument("--list", action="store_true", help="List discovered test cases")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose unittest output")
    args, _ = parser.parse_known_args()
    if args.binary:
        os.environ["MEMORY_BENCHMARK_BIN"] = args.binary

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    if args.list:
        for test_id in iter_test_ids(suite):
            print(test_id)
        return 0

    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
