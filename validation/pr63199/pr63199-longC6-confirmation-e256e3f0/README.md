# Additional baseline long C6 confirmation

One requested original-provider baseline observation, using the unchanged canonical 8192→1024/C6 client, seed 12345, one warmup and six timed requests. The exact request ledger passed with seven successful length completions. All observations below use the same physical TP2 serving pair and configured transport; each negotiated Ethernet link is 1000 Mb/s, MTU 1500.

| Saved observation | Output tok/s | Mean TPOT ms | Mean TTFT s | Acceptance | Timed wall s | Solo final tail s |
|---|---:|---:|---:|---:|---:|---:|
| retained_A | 8.382716 | 342.013464 | 269.811693 | 60.208605% | 732.936691 | 134.149110 |
| retained_B | 10.314782 | 316.603183 | 270.335532 | 95.804327% | 595.650006 | 0.644033 |
| additional_A | 10.311658 | 317.687701 | 269.271178 | 95.984920% | 595.830486 | 0.610267 |

Retained B versus the additional A: throughput +0.030300%; TPOT reduction +0.341379%. This is a comparison to an earlier B observation, not a fresh matched A/B experiment. No new B timed request was made.

The old A had a 134.149 s solitary final-request tail and 60.209% acceptance. The new A has near-96% acceptance and no comparable long tail. The old A→B throughput gain must not be described as repeatable. All original rows, accepted packets, and the original setup failure remain unchanged.

The additional A has four of six text hashes equal to retained B in the same saved output slot; three of six hashes occur in retained A's output multiset. Stored slot equality does not prove token-level prompt identity. The counts and latency changes establish continuation variability; they do not identify a kernel mechanism or prove an arithmetic defect.

The first setup attempt failed during Torch import before any measurement. Its files and successful unchanged-image B recovery remain preserved. The retry changed only task-local PID mapping; it did not reinstall or alter Torch, native code, provider, launchers, or runtime settings. The transient import cause remains unresolved.

File integrity: `sha256sum -c SHA256SUMS`. Complete numerical analysis, per-request results, provider/source identity and exact request accounting accompany this supplement.
