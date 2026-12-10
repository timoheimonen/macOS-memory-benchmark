"""Independent SplitMix64 + LE uint64_t chain-oracle goldens (all chain layouts/policies,
stride rounding), schema-v5 fixture verification, --max-work bounded oracle,
truncated/interrupted/failed lifecycle states, sweep envelopes, and systematic
semantic tamper mutation tests for verify_tlb_result.py.
"""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "script-examples"))

import cpu_verify_common as common
import verify_tlb_result as verifier

FIXTURE_PATH = ROOT / "tests/fixtures/tlb-schema-v5-complete-current.json"


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _strip_cli_value_flag(argv, flags):
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in flags:
            i += 2
            continue
        if any(tok.startswith(f + "=") for f in flags if f.startswith("--")):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _rebuild_sweep_and_counters(doc, *, validation_planned=0):
    records = doc["measurement_records"]
    bv_records = [r for r in records if r["pass"] != "large-locality"]
    ll_records = [r for r in records if r["pass"] == "large-locality"]
    measured_disc = [
        r for r in bv_records if r["pass"] != "validation" and r["status"] == "measured" and r["paired_control"]["available"]
    ]
    final_locs = sorted({r["locality_bytes"] for r in measured_disc})
    page_size = int(doc["environment"]["page_size_bytes"])
    stride = doc["configuration"]["latency_stride_bytes"]

    by_loc_pt = {}
    for pt in doc["resolved_plan"]["base_sweep_points"]:
        by_loc_pt[pt["locality_bytes"]] = pt

    new_sweep = []
    for loc in final_locs:
        pt_recs = [r for r in bv_records if r["locality_bytes"] == loc]
        disc_recs = [r for r in pt_recs if r["pass"] != "validation" and r["status"] == "measured" and r["paired_control"]["available"]]
        s_lats = [r["paired_control"]["spread"]["latency_ns"] for r in disc_recs]
        p_lats = [r["paired_control"]["packed"]["latency_ns"] for r in disc_recs]
        d_lats = [r["paired_control"]["translation_delta_ns"] for r in disc_recs]
        first = disc_recs[0]["paired_control"]
        sp_meta = by_loc_pt[loc]
        entry = {
            "locality_bytes": loc,
            "locality_kb": loc // 1024,
            "point_index": sp_meta["point_index"],
            "requested_pages": sp_meta["requested_pages"],
            "effective_pages": sp_meta["effective_pages"],
            "stride_bytes": stride,
            "refinement_source": "base",
            "bracket_lower_bytes": loc,
            "bracket_upper_bytes": loc,
            "measurements": pt_recs,
            "actual_pages": first["spread"]["chain"]["actual_pages"],
            "packed_actual_pages": first["packed"]["chain"]["actual_pages"],
            "pointer_nodes": first["spread"]["chain"]["pointer_nodes"],
            "spread_pointers_per_page_max": first["spread"]["chain"]["pointers_per_page_max"],
            "packed_pointers_per_page_max": first["packed"]["chain"]["pointers_per_page_max"],
            "actual_unique_cache_lines": first["spread"]["chain"]["unique_cache_lines"],
            "spread_chain": first["spread"]["chain"],
            "packed_chain": first["packed"]["chain"],
            "spread_loop_latencies_ns": s_lats,
            "packed_loop_latencies_ns": p_lats,
            "translation_deltas_ns": d_lats,
        }
        if all(r["status"] == "measured" and r["paired_control"]["available"] for r in pt_recs if r["pass"] != "validation"):
            entry.update(
                spread_p50_latency_ns=verifier._median(s_lats),
                packed_p50_latency_ns=verifier._median(p_lats),
                translation_delta_p50_ns=verifier._median(d_lats),
                active_cache_line_footprint_bytes=sp_meta["requested_pages"] * 64,
                short_cycle_diagnostic=sp_meta["requested_pages"] < 64,
            )
        entry["translation_delta_definition"] = "same-round spread_latency_ns - packed_latency_ns"
        new_sweep.append(entry)
    doc["sweep"] = new_sweep

    c = doc["counters"]
    planned_pts = len(doc["resolved_plan"]["base_sweep_points"])
    profile = verifier.RUNTIME_PROFILES[doc["configuration"]["tlb_density"]]
    bv_pairs = sum(1 for r in bv_records if r["status"] == "measured" and r["paired_control"]["available"])
    ll_pairs = sum(1 for r in ll_records if r["status"] == "measured" and r["paired_control"]["available"])
    total_pairs = bv_pairs + ll_pairs
    total_planned = planned_pts + validation_planned
    c.update(
        planned_points=planned_pts,
        measured_points=len(final_locs),
        validation_planned_points=validation_planned,
        validation_measured_points=0,
        validation_required=validation_planned > 0,
        validation_status="not-run",
        validation_complete=False,
        minimum_planned_base_validation_pairs=total_planned * profile["min_rounds"],
        maximum_planned_base_validation_pairs=total_planned * profile["max_rounds"],
        planned_base_validation_pairs=total_planned * profile["max_rounds"],
        planned_base_validation_raw_measurements=total_planned * profile["max_rounds"] * 2,
        completed_base_validation_measurement_records=len(bv_records),
        completed_base_validation_pairs=bv_pairs,
        completed_base_validation_raw_measurements=bv_pairs * 2,
        completed_large_locality_measurement_records=len(ll_records),
        completed_large_locality_pairs=ll_pairs,
        completed_large_locality_raw_measurements=ll_pairs * 2,
        total_completed_measurement_records=len(records),
        total_completed_measurement_pairs=total_pairs,
        total_completed_raw_measurements=total_pairs * 2,
    )
    doc["configuration"]["fine_sweep_added_points"] = 0
    _ = page_size


def make_truncated(mode):
    """Build a consistent interrupted, partial, failed, or checkpoint-write-failed schema-5 doc."""
    doc = load_fixture()
    suppressed = {"detected": False, "reason": "analysis incomplete; conclusions suppressed"}
    doc["l1_tlb_detection"] = dict(suppressed)
    doc["l2_tlb_detection"] = dict(suppressed)
    doc["private_cache_knee"] = dict(suppressed)
    doc["large_locality_paired_comparison"] = {
        "available": False,
        "comparison_locality_mb": 512,
        "translation_delta_definition": "median of same-round (spread_latency_ns - packed_latency_ns)",
        "interpretation": "cache-hot paired translation stress; not DRAM latency and not an isolated page-table-walk cost",
        "reason": "analysis incomplete; paired comparison suppressed",
    }
    doc["results_complete"] = False
    doc["run_accepted"] = False
    doc["conclusions_valid"] = False

    base_records = [r for r in doc["measurement_records"] if r["pass"] == "base"]
    if mode == "checkpoint-write-failed":
        doc["measurement_records"] = base_records
        doc["pass_summaries"] = [doc["pass_summaries"][0]]
        doc["status"] = "failed"
        doc["reason_code"] = "checkpoint-write-failed"
        doc["diagnostic"] = "checkpoint write failed"
        doc["interruption_requested"] = False
        doc["checkpoint_lifecycle"]["checkpoint_failed"] = True
        doc["checkpoint_lifecycle"]["current_request"] = "progress"
        _rebuild_sweep_and_counters(doc)
        return doc

    n_pts = len(doc["resolved_plan"]["base_sweep_points"])
    if mode == "interrupted":
        doc["measurement_records"] = base_records[:n_pts]
        doc["pass_summaries"] = [
            {
                "pass": "base",
                "point_count": n_pts,
                "rounds_completed": 1,
                "converged": False,
                "status": "interrupted",
                "completion_reason": "interrupted",
            }
        ]
        doc["status"] = "interrupted"
        doc["reason_code"] = "interruption-requested"
        doc["interruption_requested"] = True
        _rebuild_sweep_and_counters(doc)
        return doc

    if mode == "failed":
        kept = copy.deepcopy(base_records[: n_pts + 1])
        bad = kept[-1]
        bad["status"] = "invalid"
        bad["reason_code"] = "main-end-pointer-mismatch"
        bad["paired_control"]["available"] = False
        bad["paired_control"]["translation_delta_ns"] = None
        # (round_index=1, order_index=0) is packed-first; fail packed leg, leave spread not_run
        bad_leg = bad["paired_control"]["packed"]
        bad_leg["status"] = "invalid"
        bad_leg["reason_code"] = "main-end-pointer-mismatch"
        bad_leg["end_pointer_verified"] = False
        bad_leg["latency_ns"] = None
        unrun_leg = bad["paired_control"]["spread"]
        unrun_leg["status"] = "not_run"
        unrun_leg["reason_code"] = "not-run"
        unrun_leg["latency_ns"] = None
        unrun_leg["pilot_cpu_raw"] = None
        unrun_leg["cpu_raw"] = None
        unrun_leg["pilot_end_pointer_verified"] = False
        unrun_leg["end_pointer_verified"] = False
        unrun_leg["chain_protected_read_only"] = False

        doc["measurement_records"] = kept
        doc["pass_summaries"] = [
            {
                "pass": "base",
                "point_count": n_pts,
                "rounds_completed": 1,
                "converged": False,
                "status": "failed",
                "completion_reason": "measurement-failed",
            }
        ]
        doc["status"] = "failed"
        doc["reason_code"] = "main-end-pointer-mismatch"
        doc["interruption_requested"] = False
        _rebuild_sweep_and_counters(doc)
        return doc

    if mode == "partial":
        orig_val_planned = doc["counters"]["validation_planned_points"]
        doc["measurement_records"] = base_records
        doc["pass_summaries"] = [doc["pass_summaries"][0]]
        doc["status"] = "partial"
        doc["reason_code"] = "partial-results"
        doc["interruption_requested"] = False
        _rebuild_sweep_and_counters(doc, validation_planned=orig_val_planned)
        return doc

    raise ValueError(f"Unknown truncate mode: {mode}")


class TlbVerifierTests(unittest.TestCase):
    def assert_reason(self, doc, reason, unsupported=None, **kwargs):
        with self.assertRaises(common.Rejected) as caught:
            verifier.verify(doc, **kwargs)
        self.assertEqual(caught.exception.reason, reason)
        if unsupported is not None:
            self.assertEqual(caught.exception.unsupported, unsupported)

    def test_valid_fixture_and_cli_raw_timing_and_stdin(self):
        doc = load_fixture()
        verdict = verifier.verify(doc, require_raw=True)
        self.assertTrue(verdict["artifact_consistent"])
        self.assertTrue(verdict["run_accepted"])
        self.assertEqual(verdict["artifact_kind"], "analyze_tlb")
        self.assertEqual(verdict["checks"]["checksum"], "independent-oracle")
        self.assertEqual(verdict["checks"]["timing"], "cpu-raw-ticks")
        self.assertEqual(verdict["checks"]["build"], "manifest-only")
        self.assertGreater(verdict["oracle_work_used"], 1_000_000)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "script-examples/verify_tlb_result.py"),
                str(FIXTURE_PATH),
                "--require-raw-timing",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        cli_verdict = json.loads(proc.stdout)
        self.assertTrue(cli_verdict["run_accepted"])
        self.assertTrue(cli_verdict["artifact_consistent"])

        stdin_proc = subprocess.run(
            [sys.executable, str(ROOT / "script-examples/verify_tlb_result.py"), "-", "--require-raw-timing"],
            input=FIXTURE_PATH.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(stdin_proc.returncode, 0, stdin_proc.stdout + stdin_proc.stderr)
        self.assertTrue(json.loads(stdin_proc.stdout)["run_accepted"])

    def test_splitmix64_seed_hierarchy_chain_modes_and_stride_136_goldens(self):
        # Exact C++ SplitMix64 seed-hierarchy goldens
        self.assertEqual(verifier.derive_tlb_measurement_seed(42, 0, 0, 0), 0x6310BF04D8207F46)
        self.assertEqual(verifier.derive_tlb_measurement_seed(42, 1, 2, 3), 0x64A0C8A842E4F6B4)
        self.assertEqual(
            verifier.derive_tlb_chain_layout_seed(0x6310BF04D8207F46, "spread"),
            common.splitmix64_mix(0x6310BF04D8207F46 ^ verifier.SPREAD_SALT),
        )
        self.assertEqual(
            verifier.derive_tlb_chain_layout_seed(0x6310BF04D8207F46, "packed"),
            common.splitmix64_mix(0x6310BF04D8207F46 ^ verifier.PACKED_SALT),
        )

        # All 3 traversal policies + spread/packed + non-power-of-two stride 136 -> 192 B spacing
        for layout in ("spread", "packed"):
            for policy in (
                "random-pages-random-offsets",
                "increasing-pages-shared-offset",
                "increasing-pages-random-offsets",
            ):
                with self.subTest(layout=layout, policy=policy):
                    chain = verifier.reconstruct_tlb_chain(
                        0x123456789ABCDEF0,
                        requested_pages=16,
                        page_size_bytes=16384,
                        requested_stride_bytes=136,
                        layout=layout,
                        traversal_policy=policy,
                    )
                    expected_spacing = 64 if layout == "packed" else 192
                    self.assertEqual(chain["effective_node_spacing_bytes"], expected_spacing)
                    self.assertEqual(chain["pointer_nodes"], 16)
                    self.assertEqual(chain["unique_cache_lines"], 16)
                    self.assertEqual(len(chain["chain_permutation_sha256"]), 64)
                    if layout == "spread":
                        self.assertEqual(chain["actual_pages"], 16)
                        self.assertEqual(chain["pointers_per_page_max"], 1)
                    else:
                        self.assertEqual(chain["actual_pages"], 1)
                        self.assertEqual(chain["pointers_per_page_max"], 16)
                        self.assertEqual(chain["byte_span"], 15 * 64 + 8)

    def test_max_work_bounded_oracle_and_preallocation_rejection_exit_2(self):
        # 1. --max-work smaller than fixture total exits 2
        with tempfile.TemporaryDirectory(prefix="tlb-max-work-", dir="/tmp") as directory:
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "script-examples/verify_tlb_result.py"),
                    str(FIXTURE_PATH),
                    "--max-work",
                    "100",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
            verdict = json.loads(res.stdout)
            self.assertIsNone(verdict["artifact_consistent"])
            self.assertFalse(verdict["run_accepted"])
            self.assertEqual(verdict["reason_code"], "unsupported-work-limit")

            # 2. Forged requested_pages = 10**12 rejects BEFORE allocating chain arrays
            budget = common.Budget(limit=1000)
            with self.assertRaises(common.Rejected) as caught:
                verifier.reconstruct_tlb_chain(
                    42,
                    requested_pages=10**12,
                    page_size_bytes=16384,
                    requested_stride_bytes=256,
                    layout="spread",
                    traversal_policy="random-pages-random-offsets",
                    budget=budget,
                )
            self.assertEqual(caught.exception.reason, "unsupported-work-limit")
            self.assertTrue(caught.exception.unsupported)

            # 3. Invalid --max-work <= 0 exits 1 invalid-input
            bad_res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "script-examples/verify_tlb_result.py"),
                    str(FIXTURE_PATH),
                    "--max-work",
                    "0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_res.returncode, 1, bad_res.stdout + bad_res.stderr)
            self.assertEqual(json.loads(bad_res.stdout)["reason_code"], "invalid-input")

    def test_truncated_lifecycle_states_consistent_not_accepted(self):
        with tempfile.TemporaryDirectory(prefix="tlb-trunc-", dir="/tmp") as directory:
            for mode in ("interrupted", "failed", "partial", "checkpoint-write-failed"):
                with self.subTest(mode=mode):
                    doc = make_truncated(mode)
                    verdict = verifier.verify(doc, require_raw=(mode in ("interrupted", "partial", "checkpoint-write-failed")))
                    self.assertTrue(verdict["artifact_consistent"])
                    self.assertFalse(verdict["run_accepted"])
                    self.assertEqual(verdict["reason_code"], "run-not-accepted")

                    p = Path(directory) / f"{mode}.json"
                    p.write_text(json.dumps(doc), encoding="utf-8")
                    res = subprocess.run(
                        [sys.executable, str(ROOT / "script-examples/verify_tlb_result.py"), str(p)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
                    cli_v = json.loads(res.stdout)
                    self.assertTrue(cli_v["artifact_consistent"])
                    self.assertFalse(cli_v["run_accepted"])

    def test_systematic_tamper_mutations(self):
        def mutate_rec0_leg(leg_name, fn):
            def _m(d):
                fn(d["measurement_records"][0]["paired_control"][leg_name])
            return _m

        def mutate_first_val_pt(fn):
            def _m(d):
                pt = next(p for p in d["sweep"] if "validation_spread_loop_latencies_ns" in p)
                fn(pt)
            return _m

        mutations = [
            ("unsupported-schema", lambda d: d.update(schema_version=4), True),
            ("unsupported-mode", lambda d: d.update(mode="cpu_latency"), True),
            ("unsupported-methodology", lambda d: d.update(methodology_version="tlb-v0"), True),
            ("component-mismatch", lambda d: d["component_identities"].update(chain_version="tlb-chain-v4"), False),
            ("resolved-sources-invalid", lambda d: d["configuration"]["resolved_sources"].update(tlb_density="default"), False),
            ("resolved-sources-invalid", lambda d: d["configuration"].update(argv=["./memory_benchmark", "-T", "--seed", "424242"]), False),
            ("seed-mismatch", lambda d: d["measurement_records"][0].update(seed="1"), False),
            ("seed-mismatch", mutate_rec0_leg("spread", lambda l: l.update(seed="1")), False),
            ("schedule-order-mismatch", lambda d: d["measurement_records"].__setitem__(0, d["measurement_records"][1]), False),
            ("schedule-order-mismatch", lambda d: d["measurement_records"][0]["paired_control"].update(pair_order="packed-first"), False),
            ("chain-digest-mismatch", mutate_rec0_leg("spread", lambda l: l.update(chain_permutation_sha256="0" * 64)), False),
            ("chain-geometry-invalid", mutate_rec0_leg("spread", lambda l: l["chain"].update(actual_pages=999)), False),
            ("chain-geometry-invalid", mutate_rec0_leg("packed", lambda l: l["chain"].update(unique_cache_lines=999)), False),
            ("chain-readonly-protection-failed", mutate_rec0_leg("spread", lambda l: l.update(chain_protected_read_only=False)), False),
            ("end-pointer-mismatch", mutate_rec0_leg("spread", lambda l: l.update(pilot_end_pointer_verified=False)), False),
            ("end-pointer-mismatch", mutate_rec0_leg("packed", lambda l: l.update(end_pointer_verified=False)), False),
            ("tick-delta-mismatch", mutate_rec0_leg("spread", lambda l: l["cpu_raw"].update(delta_ticks="1")), False),
            ("tick-delta-mismatch", mutate_rec0_leg("packed", lambda l: l["pilot_cpu_raw"].update(delta_ticks="1")), False),
            ("elapsed-mismatch", mutate_rec0_leg("spread", lambda l: l.update(duration_ns=12345.0)), False),
            ("work-mismatch", mutate_rec0_leg("spread", lambda l: l.update(pilot_access_count=10)), False),
            ("work-mismatch", mutate_rec0_leg("packed", lambda l: l.update(access_count=10)), False),
            ("latency-mismatch", mutate_rec0_leg("spread", lambda l: l.update(latency_ns=999.0)), False),
            ("translation-delta-mismatch", lambda d: d["measurement_records"][0]["paired_control"].update(translation_delta_ns=99.0), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0].update(translation_delta_p50_ns=99.0), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0]["measurements"][0]["paired_control"]["spread"].update(latency_ns=99999.0), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0]["spread_chain"].update(chain_permutation_sha256="0" * 64), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0]["packed_chain"].update(actual_pages=99999), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0].update(actual_pages=99999), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0].update(packed_actual_pages=99999), False),
            ("sweep-summary-mismatch", lambda d: d["sweep"][0].update(actual_unique_cache_lines=99999), False),
            ("sweep-summary-mismatch", mutate_first_val_pt(lambda p: p["validation_spread_loop_latencies_ns"].__setitem__(0, 99999.0)), False),
            ("sweep-summary-mismatch", mutate_first_val_pt(lambda p: p["validation_packed_loop_latencies_ns"].__setitem__(0, 99999.0)), False),
            ("sweep-summary-mismatch", mutate_first_val_pt(lambda p: p["validation_translation_deltas_ns"].__setitem__(0, 99999.0)), False),
            ("large-locality-invalid", lambda d: d["large_locality_paired_comparison"]["measurements"][0]["paired_control"].update(translation_delta_ns=99999.0), False),
            ("counter-mismatch", lambda d: d["counters"].update(completed_base_validation_pairs=1), False),
            ("boundary-detection-mismatch", lambda d: d["l1_tlb_detection"].update(inferred_entries=999), False),
            ("boundary-detection-mismatch", lambda d: d["l1_tlb_detection"]["discovery"]["effect_ci_95_ns"].update(lower=99.0), False),
            ("boundary-detection-mismatch", lambda d: d["l1_tlb_detection"]["validation"].update(passed=False), False),
            ("boundary-detection-mismatch", lambda d: d["private_cache_knee"].update(detected=not d["private_cache_knee"]["detected"]), False),
            ("chain-mode-invalid", lambda d: d["configuration"].update(latency_chain_mode="global-random"), False),
            ("large-locality-invalid", lambda d: d["large_locality_paired_comparison"].update(comparison_locality_mb=256), False),
            ("unsupported-measurement-limit", lambda d: d.update(measurement_records=[d["measurement_records"][0]] * 100_001), True),
            ("conclusions-suppression-mismatch", lambda d: d.update(conclusions_valid=False), False),
            ("checkpoint-policy", lambda d: d["checkpoint_lifecycle"].update(snapshot_interval_loops=2), False),
            ("checkpoint-current-persistence", lambda d: d["checkpoint_lifecycle"].update(current_persistence_success=True), False),
            ("checkpoint-counts", lambda d: d["checkpoint_lifecycle"].update(prior_file_writer_attempts=0, prior_successful_file_writes=0), False),
            ("run-acceptance-mismatch", lambda d: d.update(run_accepted=False), False),
            ("run-status-mismatch", lambda d: d.update(status="partial"), False),
            ("quality-warnings-invalid", lambda d: d.update(quality_warnings=["unknown-warning"]), False),
            ("quality-warnings-invalid", lambda d: d.update(quality_warnings=["mlock-failed"]), False),
            ("quality-warnings-invalid", lambda d: d["buffer_lock"].update(locked=False, errno=12, error="Cannot allocate memory"), False),
            ("interpretation-invalid", lambda d: d["interpretation"].update(dram_residency="verified"), False),
            ("resource-evidence-invalid", lambda d: d["configuration"].update(non_cacheable=True), False),
            ("resource-evidence-invalid", lambda d: d["resolved_plan"]["buffer"].update(requested_bytes="1024"), False),
            ("resource-evidence-invalid", lambda d: d["resolved_plan"]["buffer"].update(read_only_protected=True), False),
            ("resource-evidence-invalid", lambda d: d["resolved_plan"]["buffer"].update(mprotect_errno=13), False),
            ("memory-budget-arithmetic", lambda d: d["memory_budget"].update(known_owned_peak_bytes="1"), False),
            ("memory-budget-invalid", lambda d: d["memory_budget"].update(valid=False), False),
            ("buffer-lock-invalid", lambda d: d["buffer_lock"].update(errno=1), False),
        ]

        for reason, mutate, unsup in mutations:
            with self.subTest(reason=reason):
                doc = load_fixture()
                mutate(doc)
                self.assert_reason(doc, reason, unsupported=unsup)

        # Positive stdout case: output_file == "-" allows 0 prior file writer attempts
        stdout_doc = load_fixture()
        stdout_doc["configuration"]["output_file"] = "-"
        stdout_doc["checkpoint_lifecycle"].update(prior_file_writer_attempts=0, prior_successful_file_writes=0)
        self.assertTrue(verifier.verify(stdout_doc, require_raw=True)["run_accepted"])

        # Positive mlock-failed case: !locked and errno != 0 WITH "mlock-failed" warning passes
        mlock_doc = load_fixture()
        mlock_doc["buffer_lock"].update(locked=False, errno=12, error="Cannot allocate memory")
        mlock_doc["quality_warnings"] = ["mlock-failed"]
        self.assertTrue(verifier.verify(mlock_doc, require_raw=True)["run_accepted"])

        # --require-raw-timing missing raw timing -> exit 2 unsupported-missing-raw-timing
        no_raw = load_fixture()
        no_raw["measurement_records"][0]["paired_control"]["spread"]["cpu_raw"] = None
        loc0 = no_raw["measurement_records"][0]["locality_bytes"]
        for pt in no_raw["sweep"]:
            if pt["locality_bytes"] == loc0:
                pt["measurements"][0]["paired_control"]["spread"]["cpu_raw"] = None
        self.assert_reason(no_raw, "unsupported-missing-raw-timing", unsupported=True, require_raw=True)
        self.assertTrue(verifier.verify(no_raw, require_raw=False)["run_accepted"])

        # Binary binding mismatch
        with tempfile.TemporaryDirectory(prefix="tlb-bin-", dir="/tmp") as directory:
            bin_path = Path(directory) / "memory_benchmark"
            bin_path.write_bytes(b"tlb-verifier-test-binary")
            doc = load_fixture()
            doc["build_manifest"]["binary_sha256"] = hashlib.sha256(b"tlb-verifier-test-binary").hexdigest()
            self.assertEqual(verifier.verify(doc, binary=bin_path)["checks"]["build"], "binary-bound")
            doc["build_manifest"]["binary_sha256"] = "0" * 64
            self.assert_reason(doc, "binary-hash-mismatch", unsupported=False, binary=bin_path)

    def make_sweep(self, param_key="latency-chain-mode", values=("auto", "same-random-in-box")):
        base_doc = load_fixture()
        base_doc["configuration"]["output_file"] = ""
        flag_map = {
            "tlb-density": ("-D", "--tlb-density"),
            "latency-stride-bytes": ("-s", "--latency-stride-bytes"),
            "latency-chain-mode": ("-m", "--latency-chain-mode"),
        }
        rs_key = verifier.SWEEP_RESOLVED_SOURCE_MAP[param_key]
        argv = _strip_cli_value_flag(base_doc["configuration"]["argv"], flag_map[param_key])
        argv.extend(["-S", f"{param_key}={','.join(str(v) for v in values)}"])
        base_doc["configuration"]["argv"] = argv
        base_doc["configuration"]["resolved_sources"][rs_key] = "sweep"

        runs = []
        for idx, val in enumerate(values):
            doc = copy.deepcopy(base_doc)
            if param_key == "latency-chain-mode":
                doc["configuration"]["latency_chain_mode_requested"] = val
                eff = "random-box" if val == "auto" else val
                doc["configuration"]["latency_chain_mode"] = eff
                policy = verifier.expected_traversal_policy(eff)
                for rec in doc["measurement_records"]:
                    tseed = int(rec["seed"])
                    req_pages = rec["locality_bytes"] // int(doc["environment"]["page_size_bytes"])
                    for layout in ("spread", "packed"):
                        leg = rec["paired_control"][layout]
                        lseed = int(leg["seed"])
                        ch = verifier.reconstruct_tlb_chain(
                            lseed, req_pages, int(doc["environment"]["page_size_bytes"]),
                            doc["configuration"]["latency_stride_bytes"], layout, policy
                        )
                        leg["chain_permutation_sha256"] = ch["chain_permutation_sha256"]
                        leg["chain"]["traversal_policy"] = policy
                        leg["chain"]["byte_span"] = ch["byte_span"]
                        leg["chain"]["chain_permutation_sha256"] = ch["chain_permutation_sha256"]
                for pt in doc["sweep"]:
                    pt["measurements"] = [
                        copy.deepcopy(r)
                        for r in doc["measurement_records"]
                        if r["pass"] != "large-locality" and r["locality_bytes"] == pt["locality_bytes"]
                    ]
                    first = pt["measurements"][0]["paired_control"]
                    pt["spread_chain"] = copy.deepcopy(first["spread"]["chain"])
                    pt["packed_chain"] = copy.deepcopy(first["packed"]["chain"])
                if doc["large_locality_paired_comparison"]["available"]:
                    ll_recs = [r for r in doc["measurement_records"] if r["pass"] == "large-locality"]
                    doc["large_locality_paired_comparison"]["measurements"] = ll_recs
            runs.append(
                {
                    "index": idx,
                    "parameters": {param_key: val},
                    "status": "complete",
                    "status_reason": None,
                    "result": doc,
                }
            )
        return {
            "configuration": {
                "mode": "sweep",
                "base_mode": "analyze_tlb",
                "sweep_schema_version": 1,
                "run_count": len(values),
                "sweep_max_runs": 16,
                "sweep_parameters": {param_key: list(values)},
            },
            "planned_runs": len(values),
            "attempted_runs": len(values),
            "completed_runs": len(values),
            "status": "complete",
            "status_reason": None,
            "conclusions_valid": True,
            "execution_time_sec": 1.0,
            "timestamp": base_doc["software"]["timestamp"],
            "version": base_doc["software"]["version"],
            "runs": runs,
        }

    def test_sweep_envelope_single_hash_budget_and_mutations(self):
        sweep = self.make_sweep("latency-chain-mode", ("auto", "same-random-in-box"))
        verdict = verifier.verify(json.loads(json.dumps(sweep, sort_keys=True)), require_raw=True)
        self.assertTrue(verdict["artifact_consistent"])
        self.assertTrue(verdict["run_accepted"])
        self.assertEqual(verdict["artifact_kind"], "analyze_tlb_sweep")

        with tempfile.NamedTemporaryFile(dir="/tmp") as bin_file:
            bin_file.write(b"tlb-sweep-binary")
            bin_file.flush()
            digest = hashlib.sha256(b"tlb-sweep-binary").hexdigest()
            for r in sweep["runs"]:
                r["result"]["build_manifest"]["binary_sha256"] = digest
            with mock.patch.object(common, "hash_binary", wraps=common.hash_binary) as mocked:
                v = verifier.verify(sweep, binary=Path(bin_file.name), require_raw=True)
                self.assertEqual(v["checks"]["build"], "binary-bound")
                self.assertEqual(mocked.call_count, 1)

        single_work = verifier.verify(self.make_sweep("latency-chain-mode", ("auto",)))["oracle_work_used"]
        two_run = self.make_sweep("latency-chain-mode", ("auto", "same-random-in-box"))
        self.assert_reason(
            two_run,
            "unsupported-work-limit",
            unsupported=True,
            budget=common.Budget(limit=single_work + 1),
        )

        sweep_mutations = [
            ("unsupported-sweep-schema", lambda e: e["configuration"].update(sweep_schema_version=2), True),
            ("sweep-parameter-value-invalid", lambda e: e["configuration"]["sweep_parameters"].update({"latency-chain-mode": ["global-random"]}), False),
            ("sweep-parameter-unsupported", lambda e: e["configuration"]["sweep_parameters"].update({"cache-size": [1024]}), False),
            ("sweep-plan-count-mismatch", lambda e: e["configuration"].update(sweep_max_runs=1), False),
            ("sweep-nested-output-file-mismatch", lambda e: e["runs"][0]["result"]["configuration"].update(output_file="out.json"), False),
            ("sweep-nested-parameter-mismatch", lambda e: e["runs"][1].update(result=copy.deepcopy(e["runs"][0]["result"])), False),
            ("sweep-base-config-mismatch", lambda e: e["runs"][1]["result"]["build_manifest"].update(compiler="other"), False),
            ("sweep-invalid-execution-prefix", lambda e: e["runs"][0].update(status="failed", status_reason="err", result=None), False),
            ("resolved-sources-invalid", lambda e: e["runs"][0]["result"]["configuration"]["resolved_sources"].update(latency_chain_mode="explicit"), False),
        ]
        for reason, mutate, unsup in sweep_mutations:
            with self.subTest(reason=reason):
                env = self.make_sweep("latency-chain-mode", ("auto", "same-random-in-box"))
                mutate(env)
                self.assert_reason(env, reason, unsupported=unsup)


if __name__ == "__main__":
    unittest.main()
