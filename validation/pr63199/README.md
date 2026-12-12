# gfx1151 W8A8 FP8 blockscale validation

Measured production source:e256e3f01f458c7d56c486e0d69ed247913e511f. Reviewed source:1cd94392142cc22774ebd13a702be0c68ed690f9 (identical production/native/benchmark trees; docs and real integration tests only).

- [Consolidated final M1–8 kernel catalogue](pr63199-final-strategy-summary-e256e3f0/README.md):616 combinations,613native/3protectedfallback, uniform protocol and provider-specific aggregates.
- [Kernel M1–5 catalogue, repeat and contention](pr63199-redo-307d60c3/README.md)
- [Added M6–8 catalogue and strategy study](pr63199-final231-51c75d6d/README.md)
- [Native host-argument validation, GPU identity and image bindings](pr63199-native-contract-e256e3f0/README.md)
- [Matched serving results, original losses and longC3 controls](pr63199-final-e2e-e256e3f0/README.md)
- [Requested additional longC6 baseline](pr63199-longC6-confirmation-e256e3f0/README.md): essentially level with retained candidate; earlier23%gain did not repeat.
- [Six real-factory tests and complete pre-commit](pr63199-review-integration-1cd94392/README.md)
- [GSM8K accuracy, all1319 questions per provider](pr63199-gsm8k-accuracy-e256e3f0/README.md): original1241/1319 (94.0864%), skinny1237/1319 (93.7832%), zero invalid for both.
- [GPQA Diamond accuracy, all198 questions per provider](pr63199-gpqa-diamond198-e256e3f0/README.md): AITER115/198 (58.0808%), finalized skinny117/198 (59.0909%); all capped/invalid/wrong outcomes retained, zero error attempts.
- [Separate runtime prerequisites](pr63199-runtime-appendix-307d60c3/README.md), outside the kernel PR.

Each result retains its original protocol and revision. Existing serving artifacts are immutable; supplements do not rewrite original measurements. Task accuracy is reported separately and these fixed-length results do not claim task accuracy or uninterrupted model stability.

Each directory supplies integrity hashes. The complete embedded GPU payload is byte-identical between the timed native binary and the final host-validation build. Native M1–5 arithmetic/AUTO are unchanged; added M6–8 admission is fallback- and resource-aware. No exact N/K routing exceptions or second resident weight representation are introduced.
