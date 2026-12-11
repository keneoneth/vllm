# PR63199 native host-contract addendum at e256e3f0

## Purpose

Attach the complete evidence for shared host-side index bounds, configured-int64 validation and a benchmark attribution-label correction. The existing [385-row kernel bundle](../pr63199-redo-307d60c3/README.md) and [231-row added-M bundle](../pr63199-final231-51c75d6d/README.md) remain sealed and keep their actual measured revisions/native891 identities. This addendum supplies a bounded transfer-of-evidence rationale; it does not relabel those timings as a rerun on the new native. Final matched E2E acceptance and full comparative GSM8K/GPQA accuracy remain pending at this snapshot.

## This PR

Selected signed source is `e256e3f01f458c7d56c486e0d69ed247913e511f`, parent `51c75d6d2e2001dbba01cb03b9e10f50907e5dad`. The exact three-file parent delta is attached as `source/parent-to-selected.diff`, SHA256 `f3cc2a07687493beaa8ad9222d8592dc363b4ca70940d716ce96cfa0ce6c7193`. Full base700f104e→selected binary-patch identity isc14a7b18292bd693964f57efc62fa1b87c3efb3ef9b206846a48c734923c1d1c; no binary payload is attached.

- Shared `validate_index_domain` runs in the scalar metadata endpoint and both raw tensor entrypoints before integer narrowing. Ordered int64 checks enforce M1..8, positive128-aligned N/K, M×N and M×K index bounds, block-scale count, K-loop overshoot, positive bounded launch budget and persistent-grid stride. The scale-count division occurs after positive alignment checks. This is index-domain validation, not a blanket2GiB weight-byte limit.
- Configured wave/Y/K-wave enums, grid range and staging code are checked in their original int64 representation before narrowing; aliases such as waves=2^32+16 and staging_code=2^32 are rejected.
- The raw native AUTO benchmark path formerly labeled `production_auto` is now labeled `native_auto`; its directly coupled description changes too. Raw native AUTO bypasses provider admission. `PROVIDER_AUTO` still uses the actual factory/admission path. No old timing, old raw label or benchmark execution protocol is rewritten.

The first771 device/AUTO/launch/dispatch source lines are byte-identical, prefix SHA256 `9a74f2b9e323a06ffa92996e6c208f516a778d150f367cd4cfe0d8db80dd278c`. Provider SHA2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4 and native AUTO/configuration/valid-input arithmetic are unchanged. Full committed source for all three changed files is attached and checked against signed source hashes.

## Test Plan and invocation provenance

The GPU checks use small custom Python drivers that import the exact pinned pytest test module and directly call its functions. They use `pytest.raises` and `pytest.MonkeyPatch`; **this is not a full pytest suite run or an eleven-test pytest session**. `checks/invocation-provenance.json`, byte-identical `checks/regressions.py` and `checks/positive_graphs.py`, and the exact test source retain the function names, parameter lists and normalized inner commands.

Six metadata cases exercise output/activation/scale/loop/grid/budget rejection without allocating oversized tensors. Five configured cases use small M1/N512/K1024 tensors to reject int64 aliases. The same functions run against old/native891 and new/native5cff. All616 M1..8×11N×7K AUTO configurations are recorded before and after, with every field compared. Metadata equality is not616 numerical tests or a new performance cohort.

Four existing changed-input provider graph functions are called directly: BF16(6,1536,4096), PackedFP8(7,4096,8192), generic-original Direct(8,1536,8192) and original AITER fallback(6,4096,12288). They check graph storage/lifetime/dispatch and changed-input math with the existing test's tolerances. No new tolerance, timing or serving/model request is introduced. The source shows each check's exact assertions; the observed pass is limited to those four invocations.

The exact all-files hook command at selected sourcee256 is:

```bash
uvx pre-commit run --show-diff-on-failure --color=never --all-files --hook-stage manual
```

It exited0, all hooks passed and the worktree remained clean. The COMPLETE raw5759-byte log is attached, unchanged, SHA256 `a305ac2739e0c6901d6c0ad55a2efea89c5e7f923ebb333d19ebe5bd8eeb8e9c`. The historical hook-result record notes native checks were pending at hook time; actual completed native-check records are attached separately. Hook results are not model or numerical validation.

## Test Results

|Evidence|Observed result|
|---|---|
|Old raw-native contract|10 unsafe acceptances plus1 existing-rejection message control|
|Corrected contract|11/11 expected rejections|
|AUTO metadata|All616 full configurations equal before/after|
|Changed-input graph functions|4/4 actual direct function invocations passed|
|All-files pre-commit|Exit0; complete raw log attached|
|GPU image section|Entire8,966,354-byte `.hip_fatbin` identical|

The old launch-budget control already rejected the invalid input; its new test's expected message did not match the old generic error. It is explicitly not counted as an eleventh unsafe acceptance. `checks/before-regressions.json` retains all original observed exceptions/flags, `checks/after-regressions.json` retains every corrected outcome, and `checks/regression-comparison.csv` joins all eleven. No unsafe oversized tensor launch is claimed: huge-domain cases use the scalar metadata endpoint.

`checks/before-metadata616.json`, `checks/after-metadata616.json` and `checks/metadata616-equality.csv` retain every shape and waves/Y/K-waves/grid/staging/pipeline field. These616 entries overlap the retained385+231 domain and are not added to shape/test counts. No performance samples are generated here.

## Exact build and image provenance

Old full native SHA256 is `891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f`; new full native SHA256 is `5cff75e55842b70b945f24f82c06573fca38c4949a47e3ec03729a93e10abf8d`. Full native ELF bytes differ because host validation changed. The ENTIRE `.hip_fatbin` is byte-identical,8,966,354 bytes on each side, SHA256 `07f0d7bd62b84565d9094d5ab998f86d09221787abb3008f9759db4e7bb9854e`. This proof compares section bytes, not just source text or disassembly.

The adopted native was built with the exact original coherent compiler/runtime. `build/compiler-identities.json` records actual compiler/hipcc/runtime-library hashes and version: AMD clang23.0.0git at43215c73116c407735c85a180d174f718798c328 with the recorded patch. A different-toolchain attempt was detected and its output was not adopted. The target-only rebuild compiled only `skinny_gemms_fp8_blockscale.hip.o` and linked `_rocm_C`; recorded hipify/generated-source steps are preserved separately in the full generation records, not described as additional compiled objects.

Ninja automatically regenerated CMake bookkeeping; the complete comparison retains only TARGET_PDB/TARGET_COMPILE_PDB differences. All81 actual command edges/compiler defines/includes/flags/link dependencies remained equivalent. `build/command-closure-summary.json` and full `build/post-regeneration-command-comparison.json` preserve that scope. The build was a no-GPU, no-model, single-job target rebuild; this is distinct from the later bounded GPU checks.

Torch2.13.0+rocm10.0.0, its headers/core library hashes, C10 resolutions, helper bytes, ELF dependency/RUNPATH contract and the other six native-library hashes are preserved. `build/native-linkage-audit.json` keeps all seven CPU-loaded native identities and normalized actual Torch/C10/SDK resolutions, including the historical optional diagnostic publication label rather than rewriting it as a GPU result. The source/image/fatbin/check evidence here supplies the actual selected provenance.

The new3971-file package manifest SHA ise9ac53da8c9508d3b5446c9b45c705b8cbf844b9fd37eff02efc1c3071f2eef0. Its sole change from the previous selected package is `_rocm_C`; provider2c and the other3970 files/dependencies/runtime helpers remain fixed. `build/four-role-image-audits.json` includes EVERY actual image-role CPU audit under role_a/b/c/d, with source/native/package, exact-change and native-load checks. Private machine names, image IDs/base IDs/tags, origins and build locations are omitted. These are actual built-image audits; their historical not-deployed status is preserved and is not a claim of final serving adoption.

## Transfer rationale and limits

The signed valid-device-code prefix, entire GPU section identity, provider identity, unchanged616 AUTO configurations, preserved toolchain/dependencies/native6 and four changed-input paths support reusing the existing kernel numerical/timing evidence without rerunning the full catalogue for host-contract-only changes. They do not establish zero host overhead change, broader arbitrary-input numerical correctness or new model/E2E accuracy. Old catalogues retain their actual measured source/native and wall timer; no new-native performance run is claimed. Their selector/eager-route evidence is not GPU invocation fractions.

The full retained catalogue used16 captured calls×8 replays×1 round and synchronized wall timing, including replay-launch/synchronization overhead; separate diagnostics used64×8×3. Those facts are inherited evidence, not measurements performed by this addendum. Keep original AITER versus generic Triton aggregates separate and avoid assuming identical physical GPUs across cohorts.

The historical M5/N4096/K12288 mixed-compute loss remains: full joint time2086.0704→2647.6088µs(26.92% longer) for pressure-first and2104.2556→2685.2761µs(27.61% longer) for main-first. GPU-section identity and host bounds do not remove that limit. Final all-case matched E2E acceptance, runtime stability and full comparative GSM8K/GPQA remain pending separate gates; earlier baseline accuracy proves only its combined runtime mitigation.

## Artifacts and offline verification

`source/` contains the exact three-file delta, all changed sources and public signed-source projection. `checks/` contains every before/after rejection, all616 before/after metadata rows, four graph results, exact custom drivers and the full hook log. `build/` contains exact GPU-section/command comparisons plus explicit sanitized compiler/build/native/linkage/image projections. `retained-evidence-seals.json` hashes the unchanged old public manifests. `source-provenance.json` records every source input hash and every documented transformation; `manifest.json`/`SHA256SUMS` seal all public outputs.

Verify all attachments using only Python's standard library, with no GPU, network or dependency installation:

```bash
python3 build.py --verify .
```

Rebuild from the same local inputs using `python3 build.py --inputs SOURCE_INDEX.json --output NEW_DIRECTORY`. The external source index maps the logical input aliases to private local files and is not attached. The builder checks source bytes again after packaging. It never edits canonical artifacts or either sealed kernel bundle. The manifest excludes itself/checksum list; SHA256SUMS additionally covers the manifest and conventionally excludes itself. No binaries, model tensors, credentials, deployment or public upload are included or authorized.
