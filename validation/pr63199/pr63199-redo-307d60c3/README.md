# PR63199 redo kernel evidence at source 307d60c3

## Purpose

Review the complete prepared-FP8 kernel catalogue and its separate repeat/pressure controls. Every measured row is attached; no subset is substituted for the full catalogue. Final matched E2E acceptance and final comparative accuracy gates remain pending.

## This PR

The candidate provides native gfx1151 skinny W8A8 blockscale GEMM for M1–5 with the original fallback above5. Source: `307d60c33adfd2626e2dc7f5aa02061e0b352d74`. Native SHA256: `891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f`. This bundle describes kernel evidence, not a universal serving speedup.

## Test Plan

The original AUTO selector is evaluated with the skinny provider disabled, and candidate AUTO uses the same prepared FP8 activation/weight and FP32 scales, BF16 output and K+256 padded weight stride. Quantization/preparation are outside timing. Each isolated row asserts `torch.testing.assert_close(candidate, original, rtol=.05, atol=.1)` before timing. The 151 focused checks separately exercise numerical/reference, dispatch/fallback, changed-input graph replay, compiler and metadata behavior; one focused test loops over385 resource selections.

The full catalogue uses16 captured calls ×8 replays ×1 round. The separate40-row AITER-only followup uses64 calls ×8 replays ×3 rounds; its exact group arguments are retained in `timer-provenance/`. Three eager warmup batches and three graph warmup replays precede the measurements. `benchmark_w8a8_blockscale_skinny.py` and `wall_timer_adapter.py` are byte-identical measured sources; the adapter changes the timer only.

The CSV column `contention=moderate` is a default configuration label. Here `mode=isolated` selects the isolated branch, with empty stressor duration/repeat fields; that column alone does not mean a stressor was enabled. Actual independent-stream pressure measurements are separate in `pressure-tail-r2.summary.json`.

## Test Results

| Cohort | Rows | Min speedup | Max speedup | Arithmetic mean | Geometric mean |
|---|---:|---:|---:|---:|---:|
| Full original AUTO vs candidate AUTO |385|1.388147|91.131986|18.580191|12.706967|
| Original AITER portion of full catalogue |40|1.388147|4.115257|2.509248|2.402340|
| Original generic Triton portion |345|2.080840|91.131986|20.443489|15.413995|
| Separate AITER-only repeat |40|1.420515|4.232228|2.586653|2.488429|

All385 and all40 rows are unskipped numerical passes at the stated per-row tolerance, not measured zero-error equivalence. The focused summary retains151 passed/0failed. Full JSONs retain min/max, P5/P95, median, arithmetic/geometric means, all absolute latencies/saved microseconds and backend/per-M/per-N/per-K/per-NK facets. The older short summary JSONs calculate ratios from the independently rounded CSV speedup field; full aggregate JSONs and matrices recompute baseline_us/candidate_us. Their small rounding differences are preserved and checked, not edited away.

The coherent pressure control preserves all9 rows and all189 raw samples, all routes and enqueue orders. At M5/N4096/K12288 under compute pressure, complete foreground-plus-background time rises from2086.0704 to2647.6088µs (pressure-first) and2104.2556 to2685.2761µs (main-first):26.92% and27.61% longer. This approximately27% mixed-work loss is retained alongside clean isolated wins. Foreground-only timing can exaggerate the loss because AITER leaves more background tail. No pressure results are pooled into the clean-catalogue aggregate.

## Environment and limitations

GPU: AMD Radeon 8060S Graphics, gfx1151,20CUs,65536B shared memory per block. Exact dependency versions, native hashes, AMDSMI preinitialization and relevant environment flags are in sanitized timer/run provenance. Private infrastructure labels are omitted.

Timing is synchronized `perf_counter_ns` wall time per captured call because GPU event timing was invalid in the measured environment. Host graph-replay launch overhead is included symmetrically. Kernel-catalogue means do not predict model throughput. The recorded selected class and source-eligible prepared state do not establish independent native GPU invocation counts; graph replay does not repeat Python dispatch logging.

## Artifacts and local reproduction

- `provider-r2-385-bounded.csv`, `provider-r2-tuned40.csv`: byte-identical canonical CSVs, including all sample arrays.
- `full-aggregates.json`, `tuned40-full-aggregates.json`, `full-aggregates.csv`: complete existing aggregate products, copied byte-identically.
- `matrices/`, `catalogue385-matrices.md`, `tuned40-matrices.md`: every per-M N×K baseline/candidate-us and recomputed-speedup matrix; blank followup cells are unmeasured.
- `pressure-tail-r2.summary.json`: only the private `vllm_module` field is removed; every numeric value, row and sample is unchanged. `pressure-samples.csv` is the complete189-sample tidy export.
- `focused151-summary.json`, `timer-provenance/`, `run-provenance.json`, `pressure-source-identities.json`: sanitized provenance, with exact byte identities retained.
- `manifest.json` hashes every source by public role alias and every output. `SHA256SUMS` additionally hashes the manifest; the checksum list conventionally excludes itself.

Verify downloaded attachments without GPU/network/dependencies: `python3 build.py --verify .`

Regenerate all30 CSV matrices and both Markdown catalogues from the attached CSVs: `python3 build.py --derive NEW_DIRECTORY`. This verifies the attached full aggregates by independently recomputing every numeric facet first; no private input index is needed for this review path. The derived directory has its own input/output hashes and checksum list.

Rebuild from canonical inputs: `python3 build.py --inputs /path/to/source-index.json --output NEW_DIRECTORY`. The external index maps source role aliases to paths and optional private scan tokens; it is never attached. The builder hashes all inputs before and after packaging, recomputes every aggregate facet and checks numerical ratios, coverage, native identity and sanitization. Public roles and their source hashes are in the manifest. Rebuilding requires the same source inputs; no private paths are embedded in this builder or the bundle.

## Notes / Follow-ups

Complete the final matched E2E and comparative accuracy gates before a final PR performance/accuracy acceptance claim. Preserve the mixed-work loss and the wall-timer/selector-count limits when citing these results. No additional run, routing change, deployment or publication is authorized by this attachment bundle.
