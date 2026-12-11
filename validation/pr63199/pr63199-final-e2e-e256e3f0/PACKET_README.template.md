# Fixed-pair final E2E attachment snapshot

Read `STATUS.json` first. A staging snapshot is INCOMPLETE_LOCAL_STAGING_NOT_ACCEPTED and is never final performance acceptance, even if some or all rows have completed. A FINAL_ACCEPTED_PUBLIC_PACKET exists only when the authoritative reader has38 eligible original rows and a separately supplied, actual root-reviewed acceptance file passes its exact hash/source/report/reader/baseline-audit/pair/transport bindings. The reader's own `performance_accepted=false` is preserved separately; it never accepts performance automatically.

## Purpose and scope

Final scope is38 original rows on one fixed TP2 pair: retained A16 original-provider DSpark baselines; new B16 skinny DSpark rows; new D6 skinny no-speculation rows(C6–8,short/long). A/B covers C1–8,1024/1024 and8192/1024 input/output tokens. D is a speculation ON/OFF ablation against matched B rows, not a separate original-provider comparison. The superseded44-row plan and supplemental diagnostics are not counted here. Legacy S1 workload identifiers are labels; actual retained serving is S2r3 and selected serving is the coherent final R6 runtime.

Original attempts stay primary. Every report-flagged primary regression requires an actual root per-case disposition before a final packet can be accepted. The primary RECHECK status and its numeric changes stay visible even when a confirmation informs root's acceptance. `regression-review.public.json` preserves the actual status/disposition/reason/1-percent threshold and links all corresponding original/repeat/pending/orphan attempts by public alias, source hashes and attached files. Missing dispositions are explicit pending items in staging; they are never fabricated or inferred from a good repeat.

Every referenced original/repeat/pending attempt and every discovered orphan raw attempt stays separate, including failures and losses. Orphans cannot become primary. No fastest promotion, repeated-trial averaging, hardware-speed normalization or cherry-picking occurs. Primary timing rows are single bursts; at C1 request-level latency percentiles describe that single request. All losses remain observations until actual root review and acceptance.

## Measurements and raw values

`final-results.public.json`, `primary38.csv` and `all-attempt-metrics.csv` retain every available mean/P50/P90/P95/P99 TTFT/TPOT/ITL/E2E metric, completion/failure/input/output totals, throughput and speculative acceptance/draft counters. `attempts/` retains complete sanitized raw result JSONs, including all numeric timing/length/content arrays, generated texts, error records, per-position acceptance rates when present, exact protocol and normalized actual benchmark commands. Missing/in-flight files remain explicit gaps. Repeat/orphan metrics never replace original rows.

Numeric scalar and array values from raw result JSON are unchanged. Generated model text is unchanged and causes a privacy failure rather than silent editing if it contains an excluded infrastructure pattern. Model/tokenizer/runtime aliases are normalized; infrastructure in error/reason/failure-log strings is redacted by documented transformations. The source hashes identify original private inputs separately from sanitized output hashes.

Each row uses seed12345, greedy sampling, ignored EOS, one fixed warmup and exactly C timed requests, concurrency C, input/output lengths fixed by workload and server cap8. New rows have saved server request-accounting checks: warmup1 plus timedC, with extra/missing inference rejected. Retained old baseline lacks this later per-row server-accounting file; its raw C completions/lengths/errors and immutable compatibility audit remain explicit evidence. No missing old accounting/hook probe is fabricated.

The pinned CLI's `--no-stream` controls dataset loading; its OpenAI backend still streams generation. ITL describes streamed update intervals, which can contain multiple speculative tokens; it is not a forced per-token interval. TPOT divides generation span by output-token gaps. All original statistics are retained; offline verification independently checks eligible raw means/linear percentiles and throughput arithmetic without rewriting them.

## Source, runtime and transport provenance

Selected runtime source ise256e3f01f458c7d56c486e0d69ed247913e511f, provider2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4, native5cff75e55842b70b945f24f82c06573fca38c4949a47e3ec03729a93e10abf8d, packagee9ac53da8c9508d3b5446c9b45c705b8cbf844b9fd37eff02efc1c3071f2eef0. Actual retained source/native identities stay labeled as recorded; baseline source is not relabeled current. The native host-validation correction preserves the entire8,966,354-byte GPU fatbin, SHA07f0d7bd62b84565d9094d5ab998f86d09221787abb3008f9759db4e7bb9854e, while changing full ELF host code. [Public native-contract evidence](../pr63199-native-contract-e256e3f0/README.md) explains the exact compiler/native/package transfer limits.

The immutable baseline audit establishes the original provider was disabled before candidate support/constructor/preparation, with unchanged original fallback quantizer/runtime helpers. The R6 addendum binds preserved GPU bytes and original-provider inactive-code compatibility; no repeated A16 baseline is implied. Group-level baseline arms/hooks plus stable original API/rank identities across all16 rows are retained evidence; later per-row hook counters are not invented. New selected rows retain actual post-row arms/hook counters. Runtime/source/native/protocol hashes and normalized actual server/benchmark settings appear in `provenance/` and per-attempt projections.

Both endpoints are aliased role_a/role_b of fixed_pair. Actual private pair identities are compared locally before aliases are emitted. Saved negotiated Ethernet speed1000Mb/s and MTU1500 and configured socket/disabled-IB interface agree across retained/current evidence. Negotiated speed is distinct from application, RCCL or Internet bandwidth. Old observed RCCL NET logs were not retained; no transport backend measurement is invented. The actual acceptance file must explicitly review pair and transport equivalence on this disclosed basis.

TP2/100k context/.79 utilization/9216 batch/serverseq8/fixed FP8 KV/prefix off/FULL_AND_PIECEWISE[4,8]/breakable1 are retained. DSpark5 versus off follows the row. The common post-warmup allocator/collective mitigation remains separate from the production kernel diff; its full-runtime provenance is preserved. Model accuracy is a later dedicated gate and is not established by these fixed-length random benchmark outputs. Historical prolonged C4, long-output acceptance variation and approximately27% M5 mixed-compute kernel loss remain separate limitations.

## Artifacts and verification

- `STATUS.json`: actual snapshot completeness, missing rows/gaps and separate acceptance state.
- `final-results.public.json`: authoritative reader projection, originals/repeats/orphans and comparisons without private locations.
- `primary38.csv`, `all-attempt-metrics.csv`, `original-comparisons.json`, `speculation-ablation-comparisons.json`: all rows, means/percentiles, separate attempts and all comparison statuses/losses.
- `attempts/`: raw result numeric/content arrays, command/protocol, validation, request accounting when available and actual identity/runtime projections. Orphan failures remain labeled.
- `regression-review.public.json`: every report-flagged primary loss, unchanged primary changes, all related attempts and the actual root disposition or explicit pending state. Accepted dispositions also remain in `performance-acceptance.public.json`.
- `provenance/`: measured runtime/source/package/native hashes, immutable retained-baseline reuse proof, GPU section identity and disclosed negotiated/configured transport equivalence.
- `source-provenance.json`, `manifest.json`, `SHA256SUMS`: original-versus-sanitized hashes and explicit field transformations; no private source index or acceptance credentials are included.

Verify attachments offline with Python's standard library:

```bash
python3 build_e2e.py --verify .
```

This checks snapshot integrity; a staging result remains unaccepted. The final builder requires the actual root acceptance file and its externally supplied SHA256, complete38 eligible originals, report/reader/audit identities and pair/transport equivalence. No GPU/host/API/network action or publication is performed by this builder/verifier. Rebuilding uses the external private source-index file; it is deliberately not attached. Source artifacts and sealed kernel/runtime/accuracy bundles are never edited.


## Fresh matched R6 longC3 controls

The optional `phase8_final_c3_matched_20261211` cohort is a separate fresh A→B control on the same pair, not a replacement for any original38 row or existing repeat. `matched-C3-controls.public.json` and `control-attempt-metrics.csv` retain every actual control, repeat, pending and orphan attempt separately; all-attempt metrics include them with explicit control kinds. Missing/unexecuted controls remain pending with no generated result or inferred metric. Primary38 counts and comparison values remain unchanged.

Fresh control A uses the actual selected R6 source, native, package and role image contents with the skinny provider disabled in the actual API environment; it is never assigned retained old baseline metadata. Control B uses that same R6 runtime with the provider enabled. Each actual control retains its own runtime projection and image content SHA256 under role aliases; private tags/container/process/address identifiers are omitted. The builder checks the same selected hashes, graph settings, pair and configured interfaces, both actual row identities, exact provider state, post-row guard calls and request ledger. A fresh A cannot satisfy this proof by borrowing candidate disablement state or a historical runtime.

Every report-flagged primary case's root disposition must reference ALL corresponding original/repeat/orphan/control attempts. Control comparisons are shown separately with `replaces_primary=false`; no averaging, fastest promotion, or implicit clearance occurs. The root-reviewed acceptance still binds the actual immutable reader/report snapshot. A staging packet can contain complete38 primary rows while remaining unaccepted and showing missing controls or pending regression review.


## Selector correction and preserved setup failure

Worker `/proc/<pid>/environ` is diagnostic only: pinned Ray applies live Python environment updates after process execution, so that snapshot cannot attest the kernel selector. Actual head API disablement remains required, as do selected R6 source/native/package/images, canonical graph/benchmark settings, both-rank arms/post-row hooks and the request ledger. The actual per-group startup proof parses the unique rank0 backend table for279target+19draft selections: original AITER for A; skinny-wrapper class for B. Its log hash, actor PID/start ticks, arm time and startup log window are checked locally. Public projection omits private process identifiers but retains safe table excerpts, times, class/counts and original source hashes. Class selection is not an invocation-count measurement.

The first A setup failed only an added controller worker-environment assertion, before benchmark requests. Its original15 archived setup input hashes plus the owned CPU stale-environment reproduction are retained as a separate setup-failure record under `matched-C3-controls.public.json`. This record has zero benchmark requests, `measured_row=false` and `model_or_performance_failure=false`; it never counts as a measured A row or changes primary metrics. The C3 review links the setup-failure alias separately from actual control attempts. No A performance output or acceptance is inferred from startup selection.
