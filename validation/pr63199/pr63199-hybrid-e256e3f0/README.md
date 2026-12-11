# Dynamic DSpark H versus the official AITER baseline

Same fixed physical pair and transport; the finalized skinny native implementation itself is unchanged.
Primary comparison: official original-provider AITER with fixed DSpark5 versus skinny-enabled H. H uses K5 for scheduled request counts1–5 and K0 for6–8, retaining maxK5 and drafter resources/context-KV work.
This is a policy-plus-kernel ablation, not a pure native-kernel gain or automatic adoption decision. All observations, including losses, are retained.

| Case | AITER tok/s | H tok/s | H change vs AITER | AITER TPOT ms | H TPOT ms | H change vs AITER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H-dspark-skinny-short-C6 | 31.87195 | 20.81604 | -34.689% | 128.208 | 229.312 | +78.859% |
| H-dspark-skinny-long-C6 | 10.31166 | 9.04336 | -12.300% | 317.688 | 399.979 | +25.903% |
| H-dspark-skinny-short-C7 | 24.37736 | 23.49235 | -3.630% | 156.094 | 230.202 | +47.477% |
| H-dspark-skinny-long-C7 | 10.48386 | 9.34135 | -10.898% | 366.953 | 449.431 | +22.476% |
| H-dspark-skinny-short-C8 | 34.10131 | 25.27960 | -25.869% | 154.440 | 239.368 | +54.991% |
| H-dspark-skinny-long-C8 | 10.47715 | 9.63922 | -7.998% | 420.661 | 493.892 | +17.409% |

| Case | AITER TTFT ms | H TTFT ms | H change vs AITER | AITER duration s | H duration s | H change vs AITER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H-dspark-skinny-short-C6 | 59761.060 | 60569.978 | +1.354% | 192.771 | 295.157 | +53.112% |
| H-dspark-skinny-long-C6 | 269271.178 | 270074.274 | +0.298% | 595.830 | 679.393 | +14.025% |
| H-dspark-skinny-short-C7 | 69754.831 | 69622.717 | -0.189% | 294.043 | 305.121 | +3.767% |
| H-dspark-skinny-long-C7 | 306765.498 | 307075.830 | +0.101% | 683.718 | 767.341 | +12.231% |
| H-dspark-skinny-short-C8 | 80134.009 | 79181.622 | -1.188% | 240.225 | 324.056 | +34.897% |
| H-dspark-skinny-long-C8 | 343485.125 | 344103.631 | +0.180% | 781.892 | 849.862 | +8.693% |

Positive throughput change is faster; positive TPOT/TTFT/duration change is slower. Full metrics/percentiles, exact generated outputs, request timings, commands and public runtime/source hashes are retained per case.

The first row's original INCONCLUSIVE status and validation remain unchanged. An external VALID_H disposition removes only an inapplicable fixed-DSpark positive-draft metadata requirement. The later five rows use the narrow H-only validation override; fixed-K5 validation/client/protocol remain unchanged.
Absent timed speculative counters are UNAVAILABLE, not zero. Whole-command counters include one canonical warmup and cannot be relabeled timed acceptance. No draft/acceptance values are manufactured.

Recorded scalar H acceptance is a timed aggregate under a variable proposal policy; it does not establish per-step K or query invocation counts.

Both actual loads separately proved real decode K0 context-KV/no-query then K5 query on surviving contexts, and exact removal of six temporary instance wrappers before timing. Public proofs omit request/token/process IDs. These are successful runtime path/replay calls, not GPU kernel timing/count evidence.
The primary AITER comparator is the corresponding official A observation. At the user's explicit request, long-C6 uses the additional A observation (10.3116576609tok/s,317.68770095msTPOT); its older retained A result remains a separate diagnostic artifact. This selection is explicit and does not rewrite the old packet.
Fixed-K5 skinny B remains secondary raw/metric diagnostic evidence, never the primary H table baseline. No fastest repeat is selected. H does not replace any fixed-on/off result or accuracy gate. Privacy scanning fails rather than rewriting generated text.
