# GPQA Diamond results

Purpose: compare the original provider and selected gfx1151 native provider on the same TP2 study.

Test plan: all198 pinned Diamond questions, fixed order/Random0, temperature0/seed0, cap4096, final-content reference grading and default high thinking. Matched fixed greedyDSpark5, server sequence cap8/client concurrency1,100000 context,.79 utilization, batch9216, fixed FP8 KV, prefix caching disabled, FULL_AND_PIECEWISE captures4,8/breakable1. Provider disablement is the only comparison change.

Test results:

| Provider | Correct /198 | Accuracy | Invalid | Truncated | At cap | Error attempts |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 115 | 58.0808% | 75 | 75 | 75 | 0 |
| skinny | 117 | 59.0909% | 73 | 73 | 73 | 0 |

Environment: selected sourcee256e3f0, gfx1151 TP2, same1Gb transport for both providers. Exact source/native/provider/package hashes and settings are in runtime.public.json. Native invocation counts were not measured.

Artifacts: responses and all durable transport outcomes under results/, frozen protocol/prompt identities, projected audits, source-provenance.json, manifest.json and SHA256SUMS. Verify offline with `python3 build_gpqa.py --verify .`.

Notes: all wrong/invalid/capped/recovered/error attempts remain visible. Model-generated text and usage were not silently edited. Input datasets/prompts are not redistributed; independent prompt reconstruction requires the separately obtained pinned dataset. Accuracy completion does not assert uninterrupted runtime stability.
