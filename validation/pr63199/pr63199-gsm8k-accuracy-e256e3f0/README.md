# GSM8K task accuracy

All1319 test questions per provider, frozen five-shot prompts, greedy sampling, 256-token cap and the same frozen numeric scorer. Every wrong, invalid and capped response stays in the denominator. Prompt/token identities are matched for every question. This packet reports task accuracy only.

The original-provider reference is retained with its actual revision; the selected candidate shares its runtime settings and original prepared weight storage. Native host-guard changes have byte-identical GPU code. Software and separate runtime prerequisites are documented in the other validation packets.

Full output texts/token IDs and frozen grading code are supplied. Dataset prompt text and input token IDs are omitted; hashes and gold answers permit identity checks. Verify integrity with `sha256sum -c SHA256SUMS` and scores with `python3 verify.py`.
