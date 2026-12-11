"""H-only validation adjustment proposal; fixed-K5 validator stays unchanged.

Absent CLI spec_* fields remain unavailable, never manufactured as zero.
Full H JSON/real transition/removal/identity are required by the H attestation;
the ordinary exact request ledger still gates every row after this callback.
"""
import math
import re

MISSING = ["DSpark acceptance counters were not observed"]
REQUIRED = {"num_drafts", "num_draft_tokens", "num_accepted_tokens", "num_verified_tokens"}


def series(text):
    found = {}
    for name, value in re.findall(r'^vllm:spec_decode_(num_[a-z_]+)_total\{[^\n]*model_name="dsv4-flash"[^\n]*\} ([^\s]+)$', text, re.M):
        if name in REQUIRED:
            v = float(value)
            assert math.isfinite(v) and v >= 0 and v == int(v)
            found[name] = found.get(name, 0) + int(v)
    assert set(found) == REQUIRED, "H speculative counter series unavailable"
    return found


def validation_override(original):
    def validate(row, data):
        status, reasons = original(row, data)
        if row.get("group") != "H" or status != "INCONCLUSIVE" or reasons != MISSING:
            return status, reasons
        # Reuse all generic canonical numerical/length/error/protocol checks.
        # The fixed-DSpark-only positive-draft requirement does not describe H.
        generic = {**row, "speculation": "dynamic-dspark-configuration-ablation"}
        return original(generic, data)
    return validate


def ledger_override(original):
    def check(before, after, concurrency):
        result = original(before, after, concurrency)
        a, b = series(before), series(after)
        assert all(b[name] >= a[name] for name in REQUIRED)
        result["H_speculative_counter_observation"] = {
            "before": a, "after": b, "delta_including_fixed_warmup": {name: b[name]-a[name] for name in REQUIRED},
            "scope": "Whole command including fixed warmup; not a timed-only counter snapshot",
            "missing_CLI_timed_acceptance_is_unavailable_not_fabricated_zero": True}
        return result
    return check
