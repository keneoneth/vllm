# PR63199 final added-M kernel evidence at 51c75d6d

## Purpose

Attach the complete final M6–8 kernel catalogue and the bounded selection evidence. All231 shapes, every configured-study arm, every pressure sample and all losses are retained. This is kernel evidence; final matched E2E acceptance and comparative full GSM8K/GPQA accuracy remain separate, pending gates at this snapshot.

## This PR

The selected Python admission change keeps native AUTO arithmetic/configuration unchanged. Existing M1–5 eligibility stays intact. Added M6–8 may use native Direct when the independently selected original fallback is generic Triton; tuned AITER fallbacks retain staged-only admission. There are no N/K exception tables, forced backend selections, new native configurations or per-case tuning cache.

Selected commit: `51c75d6d2e2001dbba01cb03b9e10f50907e5dad`. Provider SHA256: `2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4`. Unchanged native SHA256: `891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f`.

The retained [M1–5 bundle](../pr63199-redo-307d60c3/README.md) has385 unique shapes. These231 disjoint M6–8 shapes give616 total shape entries:613 native-eligible/native-routed entries plus3 protected fallback entries. The old385 selector/source evidence and this cohort's actual eager-route proof have different scopes. Overlapping tuned40 repeats,151 focused tests,14 source checks and diagnostic studies are not additional shapes. No cross-cohort speedup is pooled, and an identical physical GPU across the two catalogues is not claimed. Each final231 row compares both routes on its own execution role.

## Test Plan

The domain is M={6,7,8}, N={512,1024,1536,2048,2176,3072,4096,6144,8192,12288,16384}, K={1024,2048,4096,6144,8192,12288,16384}. All231 rows independently select the actual original provider with skinny disabled and the selected provider with skinny enabled. Original selection is24 AITER and207 generic Triton; no backend is forced. The selected factory class is skinny for all rows, while one actual eager route probe per row establishes228 native custom-op routes and3 original-fallback method routes. Probe wrappers are restored before capture/timing. These counts are not GPU kernel invocation counts or model invocation fractions.

Every row compares policy, independently selected original and FP32 dequantized reference pairwise at `rtol=.05, atol=.1` BEFORE timing. Prepared A is contiguous FP8, with row pitch K. Weight B is FP8 with padded row pitch K+256; FP32 block scales use block size128 and output is BF16. Preparation/dequantization/reference work is outside timing. The padding applies to WEIGHT B, not activation A; this also clarifies any earlier prose using “activation row stride K+256.” Seeds, dtype/shape/stride, backend configuration, max/mean/RMS/quantile/relative error, BF16 mismatch counts and raw-output hashes are retained for every shape.

Changing-input graph replay covers BF16(6,512,1024), Packed(7,2176,8192), new generic Direct(8,1536,8192) and protected AITER fallback(6,4096,12288). A is sign-flipped and As multiplied by1.5 at the same pointers, with padded B/Bs unchanged; both outputs must change and match eager/reference within the same tolerance.

The broad protocol matches retained385:16 captured calls ×8 measured replays ×1 round, three eager warmup batches and three graph warmup replays, synchronized `perf_counter_ns` wall time per captured call. Original/policy order alternates by global row index. A predeclared native speedup≤1.05 threshold triggers separate64×8×3 rechecks while preserving the broad result; no native row triggered it. The three intentional fallback rows are retained as fallback coverage, never native wins. Broad timing has one batch sample per route and no confidence interval; synchronized wall time includes host graph-launch/synchronization overhead and does not isolate device kernel time.

`command-protocol.json` gives both actual recorded argv lists with only interpreter/package/staging paths replaced by named variables. The measured driver and its helper chain are preserved as non-executable, path-sanitized review text under `source-references/`, with original/public hashes. `sources/` contains byte-identical canonical benchmark, wall adapter and selected provider. The reference texts retain measured integrity constants; they are not a drop-in launch kit after redaction. No GPU, model or network action is performed by this attachment's builder/verifier.

## Test Results

All231 correctness rows and all four changed-input graph boundaries pass. There are no nonfinite values or out-of-tolerance pairs. Native staging is99 BF16,55 Packed and74 Direct. The three protected AITER fallback shapes are M6/7/8,N4096,K12288.

|Measured group|Rows|Min speedup|Max speedup|Arithmetic mean|Geometric mean|
|---|---:|---:|---:|---:|---:|
|Native routes, all original backends|228|1.176848|52.898179|9.468489|6.195656|
|Native versus original AITER|21|1.176848|2.870701|1.984170|1.921117|
|Native versus original generic Triton|207|1.532365|52.898179|10.227768|6.977143|
|Protected original AITER fallback|3|0.996223|0.999590|0.997562|0.997561|

Ratios are original_us/policy_us. Every latency, sample and ratio is attached. `aggregate231.json` also keeps arithmetic/geometric/min/max, ratio of mean latencies, absolute means, backend/staging/per-M facets and all losing-row counts. AITER and generic Triton comparisons remain separate. The all231 aggregate includes intentional fallback noise and is not substituted for native228.

Maximum observed absolute error is0.015625 versus selected original and0.015644073486328125 versus FP32 reference. These are observed synthetic-input errors under the stated tolerance, not zero-error equivalence, a universal numerical bound, real-weight coverage or model-accuracy proof.

## Why this admission rule was selected

The preceding bounded study tested12 representative shapes with27 new configured arms, omitting five exact AUTO duplicates. Separate causal Direct controls, four BF16 heldouts and three-case rotating/pressure controls followed. All result rows and raw samples are attached under `selection/`; their overlapping cases do not extend the catalogue shape count. Diagnostic timings use64×8×3 rather than the broad catalogue's16×8×1.

- BF16 waves8/Y4 lost broadly by roughly40–46%; Y4 was mixed. All16 BF16 Y4/waves8 outputs were bit-identical to current AUTO. KW1 changed a few BF16 outputs and initially helped an actual M6/N4096/K4096 case by1.10829×; it lost at N1536(0.938319×). Four predeclared isolated heldouts improved1.116637×,1.055913×,1.048044× and1.027298×.
- The proposed BF16 work-balance rule was rejected by its robustness criterion. For affected M6/N4096/K4096, full foreground-plus-background speedups KW1/AUTO were0.991493× rotation,0.969653× memory pressure-first,1.024887× memory main-first,0.942567× compute pressure-first and0.999607× compute main-first. The unselected small-N negative arm retained0.834731–0.905411× losses. No threshold/shape table was added to rescue isolated wins.
- Packed/Y4 appeared6.334567× and3.331818× faster than the original generic fallback at M8/K8192,N1536/4096, but the required raw-native Direct control reduced these to1.004517× and1.323911×. The large gain was not attributed entirely to Packed. At N4096,Y8 lost to Direct(0.947238×) and to Y4. The legacy M4/N2176/K16384 Packed/Y4 case lost to current Direct(0.975233×); the N8192 case gained only1.015848× in the first study.
- For M8/N4096/K8192, Packed/Y4 versus raw Direct gave1.444043× rotation,1.241320×/1.235330× memory orders, but0.962900×/0.964510× compute orders. It still beat the actual original generic fallback in those contexts(2.148216–3.273098×). This supports native admission over that fallback, not a universal Packed replacement.

Accordingly native AUTO, KW/reduction order and existing M1–5 behavior are unchanged. The selected minimal change admits additional Direct routes only where the original selection is generic Triton; it preserves the tuned AITER fallback. It does not claim every unused configured variant was exhausted.

The retained historical M5/N4096/K12288 mixed-compute limit remains: full joint time rose2086.0704→2647.6088µs(26.92%) for pressure-first and2104.2556→2685.2761µs(27.61%) for main-first. That approximately27% loss is not erased by clean isolated wins or the new domain. It is recorded in the separate old bundle's complete9-row/189-sample pressure evidence and is not pooled into either isolated catalogue. In the old isolated CSV, `contention=moderate` is a default label; `mode=isolated` and empty stressor fields mean that column alone does not establish enabled pressure.

## Environment and overlay provenance

GPU family: AMD Radeon 8060S Graphics/gfx1151,20CUs,65536B LDS per block. Dependency/native identities and public execution-role proofs are in `environment-provenance.json`. Private machine/container/image identifiers are deliberately omitted. The public role labels partition this cohort's rows; they do not identify infrastructure or assert hardware identity with the retained cohort.

Actual kernel processes used the existing verified installed package(manifest `25da3b48e5a29a4393cc1f9b0db317f6ed9296cba84958ae0db008ef248f6a90`, provider `ac6d02147249a76b90c64320244805af2c5d32d052255a67bbea9614e23bb781`) with an explicit process-local overlay of the EXISTING class's `_initialize_launch_budget` method plus its Triton type import. The class object/factory aliases were preserved. AST normalization verifies no other semantic source delta; installed source/package/native were not modified. Method AST SHA256 is `98819987ecdf57fd9d36559148591653b31da2b6743f0d69ef7ee857cea8275e`.

The selected whole-package reference is `47691dca4a6e6586dcf3811cf8d8458f467b5dfb57e86722696060da2e245ecd`: one provider-file delta among3971 files; all3970 others and native891 are unchanged. This selected reference was not falsely labeled installed during timings. Separate selected-image CPU/cold-registry audits do not turn this into an image-launched GPU cohort; the explicit overlay is part of the evidence provenance.

## Artifacts

- `all231-rows.json`: every original row, preserving all nested numerical/sample/content values except role aliases.
- `final231-broad.csv`, `aggregate231.json`, `FINAL231_AUDIT.json`: all absolute means/ratios/route counts, complete aggregates and secured audit.
- `matrices/`:18 complete N×K matrices, six for each M6/M7/M8: original/policyµs, speedup, original backend, actual route and AUTO staging. No missing cells.
- `selection/`: full isolated and135-sample pressure CSVs, bounded-study result/calibration projection and selection summary, preserving all arms/losses.
- `sources/`, `source-references/`, `case-plan.json`, `command-protocol.json`, `environment-provenance.json`: exact public-safe sources or explicitly labeled normalized references/projections.
- `coverage.json`, `source-provenance.json`, `manifest.json`, `SHA256SUMS`: disjoint coverage, input versus output identities and explicit sanitization transformations. Raw tensors remain in the secured archives, with per-shape hashes attached here; this public package includes their numerical summaries rather than binary tensors.

Verify all attachments,231 unique rows, every backend/route/staging count, error contract, all ratios/aggregates, all18 matrices, sample counts and public-safe text using only Python's standard library:

```bash
python3 build.py --verify .
```

Rebuild into a fresh directory from the same local source inputs with `python3 build.py --inputs SOURCE_INDEX.json --output NEW_DIRECTORY`. The external index maps the logical aliases in `source-provenance.json` to local canonical input paths and is not attached. The builder checks input bytes again after packaging; source artifacts and the sealed retained bundle are never edited. `manifest.json` hashes every public output except itself and `SHA256SUMS`; `SHA256SUMS` additionally hashes the manifest and conventionally excludes itself.

## Notes / Follow-ups

Final E2E/accuracy acceptance is not established by this kernel snapshot. Keep the wall-timer, route-count, synthetic-correctness, explicit overlay and mixed-compute limitations when citing it. No deployment, additional experiment or publication is authorized by these attachments.
