# PR63199 serving runtime appendix

## Purpose

These are separate runtime prerequisites used with source `307d60c33adfd2626e2dc7f5aa02061e0b352d74` and native SHA `891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f`. They are outside the #63199 skinny-kernel diff. Keep the dependency-preserving runtime and the original M>5 fallback when interpreting or reproducing serving evidence.

This appendix supplies exact source and application settings; it adds no container-build validation. No Dockerfile, image or binary is supplied or claimed newly tested. The kernel evidence is a separate attachment bundle.

## This runtime prerequisite set

| Source | Purpose |
|---|---|
| `phase9_runtime_guard_20261210.py` | Exact tested core SHA `93bfc4910330fd241115306a08207d0c8dad8d4cba1fe75a1cf04062b936dd59`: synchronized post-warmup allocator transition, Base-only collective completion and pre-logits sync. |
| `gfx1151_steady_state_api.py` | Exact API adapter SHA `3ae2ac01234c863cadb11c0d4851e8dcc482052eeddb12c28629b87e3bd44c80`: arms that same core on return from the existing worker warmup method. |
| `patches/env_override_import.patch` | Disable early global LibTorch symbol promotion; normal Torch import owns ROCm initialization, avoiding the observed duplicate LLVM-pass registration. |
| `patches/profile_cache_release.patch` | Release unused allocator blocks between dummy profile layers on ROCm when attention metadata is absent and the current stream is not capturing. It does not add live-forward empty-cache calls. |
| `patches/aiter_paged_mqa_wide_offsets.patch` | Widen loaded physical KV page IDs to int64 before packed-stride address multiplication. AITER is pinned to `93e1cb6be4deac2896fce35498ef44ca7fb269ad`. |
| `preinit/sitecustomize.head.py.reference`, `preinit/sitecustomize.worker.py.reference` | Actual AMDSMI startup sources, SHA `171963c0162cc39c5d1fb7ed440ca881f62ea7e5989497b66a3e7b114ecedb5b` and `e501f2a9c54712a18d32c063e16983c2ea574c2972251644efa536f6d79359a8`. Their ASTs are identical; only quotes/blank-line formatting differ. |

All source files and patch headers are byte-identical copies. Original/public hashes are recorded separately in `manifest.json`; no header-only or body transformation was needed. Patch headers already use public relative `a/` and `b/` source paths. The core's generic temporary evidence root and standard proc interfaces remain unchanged to preserve its tested SHA.

## Test Plan / application

Apply the two vLLM patches against source307d60 and the attention patch against pinned AITER93e1cb6 in a dedicated runtime build, separately from the PR diff. `manifest.json` records exact base and tested patched file hashes. Check existing patched bytes before applying; do not apply a patch twice or replace unrelated dependencies/native binaries.

AMDSMI preinitialization requires the actual source, not just a flag. Before starting Python/Ray workers, install the retained role-appropriate reference as `sitecustomize.py` on that role's preinit search path. The tested common launcher wrote the worker form; the server launcher subsequently rewrote the head form. Keep both exact variants in provenance. For example, with directories supplied by the operator:

```sh
cp "$ROLE_PREINIT_REFERENCE" "$PREINIT_DIR/sitecustomize.py"
export PYTHONPATH="$PREINIT_DIR:$HELPER_DIR${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_AMDSMI_PREINIT=1
export RAY_memory_monitor_refresh_ms=0
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
unset HSA_TOOLS_LIB
```

`HELPER_DIR` contains the two exact helper modules. Make the same qualified preinit/helper imports available to every rank before worker creation. Existing processes do not reread a newly copied sitecustomize automatically. Full environment/dependency values and serving geometry are retained in `serving-settings.json`; provide model location, Ray address and transport interfaces externally.

For the qualified API surface, retain 100000 context, utilization0.79, batch9216, server cap8, TP2, fixed FP8 KV, prefix off and requested FULL_AND_PIECEWISE legacy[4,8]/breakable1. Add:

```text
--worker-extension-cls gfx1151_steady_state_api.ApiRuntimeMitigationExtension
```

Set `VLLM_GFX1151_RUNTIME_EVIDENCE_DIR` to a fresh evidence directory. The adapter performs the live transition only after the existing startup/profile/KV/warmup/capture method returns. The offline full-GSM path instead selects `phase9_runtime_guard_20261210.RuntimeMitigationExtension`, constructs the LLM completely, then manually invokes:

```python
states = llm.collective_rpc("arm_runtime_mitigation", timeout=60)
assert all(s["armed"] and s["live_expandable_segments"] is False for s in states)
```

The core synchronizes the device before changing only `expandable_segments` to False through the allocator helpers, preserving other flags. It wraps the historical DeviceCommunicatorBase methods and adds pre-logits current-stream synchronization outside capture; CudaCommunicator/PyNccl model-layer overrides remain untouched. Preserve startupTrue/steadyFalse and actual per-rank hook evidence. An environment-string edit alone is not the tested live allocator transition. Baseline disables only `RocmGfx1151SkinnyFp8BlockScaledMMKernel`; candidate clears that disablement, with these prerequisites common to both.

## Test Results and limits

The secured baseline completed1319/1319 serial5-shot GSM8K questions:1241 correct (94.0864%),0invalid,1capped/wrong. It used sequence cap1, DSpark5, greedy/seed0, output cap256 and the retained100000/.79/9216/FP8/legacy[4,8] runtime. This proves the **combined** allocator/collective mitigation and prerequisites on that full run. It does not isolate which component caused earlier failures or prove a historical C4 cure. API cap8 qualification is separate from that serial full-GSM proof.

Historical prolonged C4 stability, final candidate full GSM8K, both full GPQA runs and final matched E2E acceptance remain pending. These sources alone are not final comparative accuracy/performance acceptance.

Local packaging checked hashes, AST-equivalent AMDSMI variants and public relative patch headers. Applying each patch in memory to its pinned source reproduced the exact tested targets: env_override `bb36f762…`, profile model `66d39246…`, AITER attention `10fe4680…`. No source was modified and no install, host/network/GPU call or new build/test run occurred during packaging.

## Artifacts / follow-ups

`manifest.json` contains full source/base/patched hashes; `SHA256SUMS` covers every attached file except itself. Verify without importing the runtime: `python3 verify.py`. With checked-out pinned sources, optional `--vllm-source SOURCE_DIR --aiter-source SOURCE_DIR` also verifies patch application entirely in memory. `local-verification.json` records the packaging check scope. No private infrastructure identifiers or aggregate lab inventory are included. Complete the pending full accuracy/E2E gates and preserve this prerequisite distinction in final claims.
