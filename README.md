# gfx1151 FP8 blockscale M9–24: online review evidence

This branch contains public-safe evidence for the separate higher-M review draft. Source and measurements are frozen; no new experiment is created by this publication. The code review compares the M24 extension with its M8 parent, not with unmodified upstream.

## Results and material limits

- Short concurrency 2/3/4 throughput improves 10.35%/12.74%/10.05–10.79% against matched M8 controls. C1 has no observed regression. All 16 short/long concurrency 1–8 cases, original losses and trailing controls are retained.
- **Short C8 is 19.36% slower in the primary measurement.** A repeat reproduces the loss; reverse-order controls also produce a slow M8 baseline. The initiating cause remains unresolved. Long C8's gain is acceptance/tail-confounded. These results do not establish broad performance non-regression.
- Focused GPU tests: 202 passed, 14 warnings in 125.45s. The new-region catalogue has 528 numerically valid native shapes, 704 untimed fallback dispositions and 20 changed-input/scale graph controls. Isolated losses remain included; backend attribution distinguishes AITER from generic Triton.
- GSM8K: 1,251/1,319 (94.8446%), zero invalid, two capped; historical M8 accuracy reference 1,237/1,319. GPQA: 112/198 (56.5657%), 80 capped-invalid and six other wrong; historical M8 reference 117/198. Candidate fixed groups4 and historical serial schedules differ; no causal accuracy gain or parity/noninferiority is inferred.
- The new full GSM run completed once with driver exit0, no retry/resume and no evaluation-time guard breach or frozen fatal-pattern match. Intended post-question Ray teardown was preserved. Unexposed corruption fields remain unknown; full-run native invocation counts were not measured.

## Complete datasets

| Dataset | Online tables | Complete source export |
|---|---|---|
| Kernel catalogue | [All losses](kernel/all-losses.csv) | [All 1,232 dispositions and original manifests](kernel/source-export.tar.gz) |
| Serving | [All 34 legs](serving/all34-legs.csv), [151 timed requests](serving/all151-timed-requests.csv), [negative metrics](serving/all-negative-metrics.csv), [full JSON](serving/serving.public.json) | [Complete serving export](serving/source-export.tar.gz) |
| GPQA | [Outcomes](gpqa/outcomes.csv), [summary](gpqa/summary.json), [protocol](gpqa/protocol.json) | [Full 396-outcome export](gpqa/source-export.tar.gz) |
| GSM8K | [Outcomes](gsm8k/outcomes.csv), [summary](gsm8k/summary.json), [protocol](gsm8k/protocol.json) | [Full 2,638-outcome export](gsm8k/source-export.tar.gz) |

The compressed source exports preserve every original file byte, manifest and checksum. Their documentation records the export-time state and can contain historical pending statements; the completed results above and in the PR description supersede that wording. Dataset bytes and observed losses are unchanged. Raw private question/response text, token-ID arrays, infrastructure, credentials and process metadata are excluded by the original exporters; hash/offset references identify their secured originals. The public exports are sanitized derivatives, not byte-exact private transport logs.

## Source and validation scopes

Measured source: `d6b2383af5391adbcc8df62b4fb2c5eb180708ad`; native SHA256 `3b929e538570db6b6bb2b6e868e9d9a375060caee8784c413bf29dcdbab3ab02`. Review parent: `a958363554464ba5c05df3ab57d473baac53addb`; review extension: `f884fdc39c9ae46749782a42981bf4207370191a`.

The current-main ordinary/stable binding adaptation preserves all 1,152 parent and 1,184 extension FP8 device functions/resources. Parent/extension native builds, both library-load orders, scalar metadata and bounded numerical Tensor/changed-input-scale graph/stable-library GPU checks passed on the pinned Torch2.13 closure. Full model E2E/accuracy was measured on the source above; it was not rerun on a newer-Torch/current-main model runtime.

Runtime: two Radeon8060S/gfx1151 devices with120GiB GTT each, TP2/Ray over1Gb/s Ethernet; Python3.12.13, Torch2.13.0+rocm10.0.0, ROCm10, Triton3.8.0+git4cff872c.rocm10.0.0, AITER0.1.31+rocm10.0.0.torch2.13.93e1cb6.d20261208, Ray2.55.1. The historical frozen Python3.12 surface is retained for matched comparisons; this is not a newer-Python performance qualification. Device timestamps were zero and remain unavailable, so no GPU-time-share or occupancy claim is made.

## Reproduction and test records

[Kernel reproduction notes](kernel/reproduction/README.md) distinguish the exact recorded catalogue protocol from limited public CLI commands. They link the previously public pinned runtime prerequisites. [Serving protocol](serving/protocol.json) records workloads, warmup, seed, sampling, graph sizes and detailed metrics.

[Recorded pytest arguments](tests/recorded-argv.normalized.json) preserve all arguments with only private path prefixes/interpreter replaced by variables. [Exact node list](tests/pytest-nodeids.txt), [pytest summary](tests/pytest-summary.txt) and [structured result](tests/pytest-result.json) preserve the actual 202-case validation. A selection-only reproduction in the same installed GPU runtime is:

```bash
mapfile -t nodes < pytest-nodeids.txt
"$GPU_PYTHON" -m pytest -v -s -rA --tb=long --import-mode=prepend "${nodes[@]}"
```

The original invocation additionally used an external lifecycle-recording plugin and an isolated source payload, as shown in the normalized argument record. No new test execution is claimed. On the review extension, the complete all-files manual pre-commit workflow passed once with no skipped hooks or source changes, using Python3.14.10.

AI assistance was used. This is evidence for human review; it grants no merge, rollout or universal non-regression approval.
