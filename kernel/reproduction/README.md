# Kernel reproduction notes — human review draft

These commands are source/parser-checked instructions, **not commands executed for the reported higher-M catalogue**. They provide a limited factory-policy sanity run. The exact primary protocol is in [recorded-catalogue-protocol.json](recorded-catalogue-protocol.json); the final attachment's [full rows](../catalogue.public.json), [all-row CSV](../all1232-rows.csv) and [all losses](../all-losses.csv) remain authoritative. Relative data links apply when this directory is included as `reproduction/` inside that attachment.

## Prerequisites and timer

Use the coherent gfx1151 GPU runtime and installed package/native built from commit `d6b2383af5391adbcc8df62b4fb2c5eb180708ad`, with native SHA256 `3b929e538570db6b6bb2b6e868e9d9a375060caee8784c413bf29dcdbab3ab02`. Recorded versions are Python 3.12.13, Torch 2.13.0+rocm10.0.0, Triton 3.8.0+git4cff872c.rocm10.0.0 and pinned AITER commit93e1cb6. Use that GPU runtime's interpreter for these commands; managed Python 3.14 is only for offline report/packaging work. A source checkout alone does not install the new native operator.

The included `wall_timer_adapter.py` is byte-identical to the [previously published timer](https://github.com/keneoneth/vllm/blob/ccc3f9a687ce4bf947f3973932b894c7ec80eaf3/validation/pr63199/pr63199-final231-51c75d6d/sources/wall_timer_adapter.py), SHA256 `f87bfc0a0dedb3d0cba1b43369eb581c90288f150935e64f6d0575a5042397a0`. It replaces only `bench_graph_calls`, using three eager warmup batches, three graph warmup replays, `perf_counter_ns` around the requested measured replays, and final stream synchronization. It reports wall microseconds per captured call, including host graph-launch and synchronization overhead. It does not use device events, which returned zero on the recorded runtime; do not use the benchmark's default event timer for these comparisons.

The [frozen runtime appendix](https://github.com/keneoneth/vllm/tree/ccc3f9a687ce4bf947f3973932b894c7ec80eaf3/validation/pr63199/pr63199-runtime-appendix-307d60c3/README.md) supplies separate exact runtime prerequisites, including actual AMDSMI preinitialization sources. Its source307/native891 and old-policy wording are historical; they do not describe this higher-M provider or establish its acceptance. Keep the runtime dependency closure/import setup intact, with no profiler or overlapping GPU workloads. The adapter initializes AMDSMI before Torch; a preinit environment flag alone does not substitute for the recorded runtime setup.

## Limited existing-CLI commands

Use Bash. Set `GPU_PYTHON` to the qualified GPU interpreter and `VLLM_SOURCE` to the commit above. Set `REPRO_DIR` to this directory; output metadata is local evidence and may contain the operator's paths/environment, so apply the public exporter before attaching it.

```bash
REPRO_DIR=reproduction
RESULT_DIR=kernel-cli-checks
mkdir -p "$RESULT_DIR"
shape_args=(
  --candidate PROVIDER_AUTO
  --m-values 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
  --n-values 512 1024 1536 2048 2176 3072 4096 6144 8192 12288 16384
  --k-values 1024 2048 4096 6144 8192 12288 16384
  --pad-cols 256 --graph-calls 16 --replays 8 --rounds 3
)

VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_LINEAR=1 VLLM_DISABLED_KERNELS='' \
  "$GPU_PYTHON" "$REPRO_DIR/wall_timer_adapter.py" \
  --benchmark-path "$VLLM_SOURCE/benchmarks/kernels/benchmark_w8a8_blockscale_skinny.py" \
  --wall-protocol-metadata "$RESULT_DIR/isolated.wall.json" \
  --output "$RESULT_DIR/isolated.provider.csv" \
  "${shape_args[@]}" --mode isolated

VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_LINEAR=1 VLLM_DISABLED_KERNELS='' \
  "$GPU_PYTHON" "$REPRO_DIR/wall_timer_adapter.py" \
  --benchmark-path "$VLLM_SOURCE/benchmarks/kernels/benchmark_w8a8_blockscale_skinny.py" \
  --wall-protocol-metadata "$RESULT_DIR/rotating.wall.json" \
  --output "$RESULT_DIR/rotating.provider.csv" \
  "${shape_args[@]}" --mode rotating --weight-pool-mib 64
```

`PROVIDER_AUTO` compares the actual independently selected upstream factory with skinny disabled against the factory with skinny enabled. It does not force untuned AITER. Both routes use the same original prepared FP8 payload within each comparison: activation is contiguous, weight row pitch is K+256, block scales are FP32 and output is BF16. The CLI checks selected candidate versus original at `rtol=.05, atol=.1`; preparing payloads and reference comparisons is outside the timed replay. In rotating mode, the captured call count is the actual weight-pool length, not the `--graph-calls` value.

These commands do **not** exactly reproduce the primary catalogue:

- `--rounds 3` collects all original rounds before all candidate rounds; it does not alternate A/C and C/A as the primary driver does. There is no CLI seed flag to recreate the recorded RNG history.
- `PROVIDER_AUTO` measures legitimate original-fallback cases too and does not populate native compiled/LDS/chunk metadata. Such rows must not be reported as native speedups. `--candidate AUTO` does expose that native metadata, but its baseline is a direct AITER call, not independent original AUTO; substituting it would change the comparison.
- The CLI checks only the first rotating-pool case and lacks the primary independent FP32 reference/error audit and 20 changed-input graph controls. It therefore cannot replace the primary correctness gate or catalogue.

## Cold native capability inventory

The native metadata operator is the authoritative way to classify compiled versus fallback families. For an optional separate inventory, use the same GPU runtime, obtain `multi_processor_count` and `shared_memory_per_block` from its actual device properties, and call:

```python
fields = ("waves", "y_tile", "k_waves", "grid", "staging", "pipeline",
          "lds_bytes", "compiled", "chunkK")
values = torch.ops._rocm_C.wvSplitKQBlockScaleLaunchInfo(
    m, n, k, props.multi_processor_count, props.shared_memory_per_block
)
info = dict(zip(fields, values))
```

This is a cold metadata query, not a timing, GPU-invocation or numerical result. Evaluate it over the explicit domain above without Python LDS/chunk formulas. Compiled0 means an untimed fallback disposition in the **primary** catalogue; do not assign it a native speedup of 1.0.

## Exact recorded primary scope

The primary driver consumes the frozen factory/payload/capture functions (benchmark SHA 072de7f9), the exact wall-timer function above and the actual installed production operator. The current committed CLI has SHA256 `52dc65c88fc1050782791c58b9a750fc67707b3d606424e8bdd968d023fad2d0`; its factory/payload/capture function ASTs match the frozen functions, but its overall control flow differs as listed above.

The full primary domain is M9–24 × 11 N × 7 K: 1,232 unique dispositions, 528 compiled native cases and 704 untimed fallbacks. All 528 primary cases clear pairwise native/original/FP32 checks before any timing; every extra rotating payload is checked before its timing. Twenty graph controls mutate A/As/Bs in place and require unchanged storage and every output row to change. Native metadata supplies compiled capability, staging, LDS and chunk size.

Primary timing uses 16 isolated captured calls or one call per case in a 64MiB rotating weight pool, eight measured replays and three alternating matched rounds, reversing the initial route by native-case index and mode. All samples, losses and fallback dispositions are retained. Exact domain, seed/order, layouts, numerical tolerance and source/native/timer hashes are preserved in the protocol JSON and data links above. Private SSH, process-lifecycle, credential and model-serving controllers are deliberately not part of this artifact; no unexecuted public harness rewrite is described as measured.
