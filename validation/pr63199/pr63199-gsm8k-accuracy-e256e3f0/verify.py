"""Recompute complete accuracy from every exported model response."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from scoring_reference import INVALID, get_answer_value

ROOT = Path(__file__).resolve().parent
identities = json.loads((ROOT / "prompt-identities.json").read_text())
for provider in ("baseline", "skinny"):
    raw = (ROOT / (provider + ".responses.jsonl")).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line]
    audit = json.loads((ROOT / (provider + ".accuracy.json")).read_text())
    assert len(rows) == len(identities) == audit["questions"] == 1319
    assert hashlib.sha256(raw).hexdigest() == audit["responses_sha256"]
    for index, (row, expected) in enumerate(zip(rows, identities)):
        assert row["request_index"] == expected["index"] == index
        assert row["gold_answer"] == expected["gold_answer"]
        assert row["prompt_sha256"] == expected["prompt_sha256"]
        assert row["predicted_answer"] == get_answer_value(row["output_text"])
        assert row["output_tokens"] == len(row["output_token_ids"]) <= 256
    assert sum(r["predicted_answer"] == r["gold_answer"] for r in rows) == audit["correct"]
    assert sum(r["predicted_answer"] == INVALID for r in rows) == audit["invalid"]
    assert sum(r["finish_reason"] == "length" for r in rows) == audit["finish_reason_length"]
    assert sum(r["output_tokens"] == 256 for r in rows) == audit["output_at_256_cap"]
    assert audit["accuracy"] == audit["correct"] / 1319
    assert audit["all_answers_in_denominator"] is True
    print(provider, audit["correct"], "/1319", audit["accuracy"], "PASS")
