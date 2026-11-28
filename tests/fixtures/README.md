# Test fixtures

## CPU Bandwidth, CPU Latency & Patterns schema-1 verifier fixtures

`cpu-bandwidth-schema-v1-complete-current.json`, `cpu-latency-schema-v1-complete-current.json`, `patterns-schema-v1-complete-current.json`, and `patterns-schema-v1-skipped-2mb-current.json` are schema-1 fixtures for the standalone `-B`/`--cpu-bandwidth` (`mode: "cpu_bandwidth"`), `-L`/`--cpu-latency` (`mode: "cpu_latency"`), and `-P`/`--patterns` (`mode: "patterns"`) modes, exercised by `tests/test_cpu_bandwidth_verifier.py`, `tests/test_cpu_latency_verifier.py`, and `tests/test_patterns_verifier.py` (`make test-patterns-verifier` and `make test-cpu-verifiers`) as well as `tests/test_script_examples.py` (`make test-script-examples`).

- `cpu-bandwidth-schema-v1-complete-current.json`: complete `-B` fixture covering main memory + custom cache bandwidth measurements, GF(2) oracle / write-pattern post-validation checks, and raw Mach timing evidence.
- `cpu-latency-schema-v1-complete-current.json`: complete `-L` fixture covering custom cache + main memory latency measurements, canonical pointer-chain permutation hashes, final-pointer verification, and `pooled_sample_distribution` sample-window evidence.
- `patterns-schema-v1-complete-current.json`: complete `-P` fixture (`-P -b 3 -t 2 -i 2 -r 3 --seed 424242 -o ...`) with all 7 patterns active, slot-tagged GF(2) read checksums (`patterns-read-checksum-v1`), 6-check write/copy cold post-validation, `splitmix64-coprime-fisher-yates-v1` random indices (`random_indices_sha256`), and raw Mach timing evidence (`cpu_raw`). Verified with `python3 script-examples/verify_patterns_result.py tests/fixtures/patterns-schema-v1-complete-current.json --require-raw-timing`.
- `patterns-schema-v1-skipped-2mb-current.json`: complete `-P` fixture (`-P -b 1 -t 2 -i 2 -r 3 --seed 424242 -o ...`) where `strided_2mb` is explicitly `status: "skipped"` (`reason_code: "buffer-too-small-for-stride-transition"`) and omitted from `calibration`, `measurements[]`, and `loop_records[]`. Verified with `python3 script-examples/verify_patterns_result.py tests/fixtures/patterns-schema-v1-skipped-2mb-current.json --require-raw-timing`.

## Standalone TLB schema-5 verifier fixture

- `tlb-schema-v5-complete-current.json`: complete `-T` fixture (`-T -D low --seed 424242 -o tests/fixtures/tlb-schema-v5-complete-current.json`) capturing schema-5 top-level `mode: "analyze_tlb"`, `SplitMix64` + rejection Fisher-Yates seed hierarchy, `mprotect(PROT_READ)` chain protection, `pilot_cpu_raw`/`cpu_raw` Mach snapshots, LE `uint64_t` `chain_permutation_sha256` digests, `base`/`validation`/`large-locality` passes, paired translation-delta bootstrap CIs, and `checkpoint_lifecycle` (`run_accepted: true`, `buffer_lock.locked: true`, `quality_warnings: []`). Captured provenance (`software.timestamp`, `build_manifest`) is immutable fixture data. Verified with `python3 script-examples/verify_tlb_result.py tests/fixtures/tlb-schema-v5-complete-current.json --binary ./memory_benchmark --require-raw-timing` and exercised by `tests/test_tlb_verifier.py` (`make test-tlb-verifier`) and `tests/test_script_examples.py` (`make test-script-examples`).

## Standalone Core-to-Core schema-3 verifier fixture

- `core2core-schema-v3-complete-current.json`: complete `-C` fixture (`-C --count 3 --latency-samples 5 -o tests/fixtures/core2core-schema-v3-complete-current.json`) capturing schema-3 top-level `mode: "analyze_core2core"`, `methodology_version: "core2core-v4-arm64-calibrated-balanced-128b-audited"`, `component_identities` (`core2core-components-v1`, `core2core-arm64-ldar-stlr-128b-v1`, `cyclic-latin-square-across-count-loops`, `bounded-loop-snapshots-v1`), `build_manifest` (`binary_sha256` recorded at capture), `timing.mach_timebase`, `calibration_cpu_raw`, per-loop `headline_cpu_raw` and `sample_window_delta_ticks[]`, 128-byte shared-state isolation (`shared_state_isolation_bytes: 128`), `checkpoint_lifecycle` (`snapshot_interval_loops: 1`, `prior_successful_file_writes: 2`, `run_accepted: true`), and `scenario_order_balance_complete: true`. Captured provenance (`software.timestamp`, `build_manifest`) is immutable fixture data, not a documentation release date. Verified with `python3 script-examples/verify_core_to_core_result.py tests/fixtures/core2core-schema-v3-complete-current.json --binary ./memory_benchmark --require-raw-timing` and exercised by `tests/test_core_to_core_verifier.py` (`make test-core2core-verifier`).

## LLM schema 2 verifier fixtures

`llm-schema-v2/` contains exact producer captures from the Phase 7A binary (build Git provenance
`870b175927d747fb1d90fadefebe8728da38407a`, dirty tree; executable SHA-256 retained in each artifact).
The eight admitted profiles used W=1 MiB, layers=2, query heads=2, KV heads=1, head dimension=3,
element bytes=1, batch=2, iterations=2, count=3 and seed=424242. CPU requested two workers.
Decode used context=5; prefill used P=5/Q=2; paged layouts used block tokens=2. Explicit file output
preserves the terminal snapshot. The unsupported fixture used Metal decode contiguous, layers/heads/dimension/
context/iterations/count=1, weight=1 MiB, seed=0 and default element width, under seatbelt without device access.
These captured timestamps/build values are immutable provenance data, not documentation release dates.

`test_llm_result_verifier.py` separately authors partial/interrupted/failed/invalid states with exact populations.
Its independent one-byte goldens cover every profile without treating these producer captures as the oracle.
The multi-byte affine arithmetic is also checked against direct byte enumeration, including unaligned boundaries.
The fixture gate has no device or producer executable dependency; real-device readback remains a separate gate.

## Standalone GPU Bandwidth schema-2 verifier fixture

- `gpu-bandwidth-schema-v2-complete-current.json`: complete `-G` fixture (`./memory_benchmark -G -b 64 -r 3 --seed 424242 -o tests/fixtures/gpu-bandwidth-schema-v2-complete-current.json`) capturing schema-2 top-level `mode: "gpu_bandwidth"`, `schema_version: 2`, `methodology_version: "gpu-bandwidth-v2-private-runtime-single-cmdbuf-calibrated-balanced-audited"`, `component_identities` (`gpu-bandwidth-components-v1`, `gpu-linear-word-mod32-tg-reduce-v2`, MSL `2.3`, `gpu-dual-mod32-v2`, `gpu-dual-mod32-v1`, `bounded-loop-snapshots-v1`), `build_manifest` (`binary_sha256` recorded at capture), `backend.compilation.kernel_source_sha256`, `work_plans[]` with 35-field `plan_identity`, Metal GPU timestamps (`gpu_start_seconds`, `gpu_end_seconds`, `gpu_elapsed_seconds`), dual-mod32 `timed_accumulator` and `final_checksum`, `checkpoint_lifecycle` (`snapshot_interval_loops: 1`, `prior_file_writer_attempts: 2`, `prior_successful_file_writes: 2`, `run_accepted: true`), and `operation_order_balance_complete: true`. Captured provenance (`software.timestamp`, `build_manifest`) is immutable fixture data, not a documentation release date. Verified with `python3 script-examples/verify_gpu_bandwidth_result.py tests/fixtures/gpu-bandwidth-schema-v2-complete-current.json --binary ./memory_benchmark --require-gpu-timing` and exercised by `tests/test_gpu_bandwidth_verifier.py` (`make test-gpu-verifier`).
