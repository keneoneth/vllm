"""Qualification-only CPU-metadata observer. No torch import or tensor access.

Installed after normal graph capture/arm; exact instance bindings are restored
automatically after a real decode K0 -> surviving-context K5 transition.
"""
import functools
import hashlib
import inspect
import json
import marshal
import os
from pathlib import Path
import time

CONFIG = {"method": "dspark", "num_speculative_tokens": 5,
          "draft_sample_method": "greedy",
          "num_speculative_tokens_per_batch_size": [[1, 5, 5], [6, 8, 0]]}


def code_sha(method):
    function = getattr(method, "__func__", method)
    return hashlib.sha256(marshal.dumps(function.__code__)).hexdigest()


def same_callable(left, right):
    return (getattr(left, "__func__", left) is getattr(right, "__func__", right)
            and getattr(left, "__self__", None) is getattr(right, "__self__", None))


def descriptor(desc):
    return {name: str(getattr(desc, name)) if name == "cg_mode" else getattr(desc, name)
            for name in ("cg_mode", "num_tokens", "num_reqs", "uniform_token_count")}


class Observer:
    def __init__(self, worker, destination):
        self.worker, self.runner = worker, worker.model_runner
        self.spec = self.runner.speculator
        self.destination = Path(destination)
        self.patches, self.events, self.step = [], [], None
        self.sequence, self.outer, self.zero = 0, None, None
        self.removed, self.report = False, None
        config = worker.vllm_config.speculative_config
        assert config.method == "dspark" and config.num_speculative_tokens == 5
        assert config.draft_sample_method == "greedy"
        assert [list(x) for x in config.num_speculative_tokens_per_batch_size] == CONFIG["num_speculative_tokens_per_batch_size"]
        assert not config.prefill_context_kv_only and not config.prefill_skip_draft_verification
        assert worker.vllm_config.parallel_config.data_parallel_size == 1
        assert type(self.spec).__name__ == "DSparkSpeculator"
        assert self.spec.num_speculative_steps == 5 and self.spec.num_query_per_req == 5
        assert not self.spec.context_kv_only

    def patch(self, obj, name, factory):
        original = getattr(obj, name)
        had_own = name in obj.__dict__
        previous = obj.__dict__.get(name)
        wrapper = functools.wraps(original)(factory(original))
        self.patches.append((obj, name, original, had_own, previous, wrapper))
        setattr(obj, name, wrapper)

    def install(self):
        self.patch(self.runner, "execute_model", self.execute_wrapper)
        self.patch(self.spec, "propose", self.propose_wrapper)
        self.patch(self.spec, "_precompute_context_kv", self.counter_wrapper("context"))
        self.patch(self.spec, "_generate_draft", self.counter_wrapper("query_eager"))
        self.patch(self.spec.query_cudagraph_manager, "run_fullgraph", self.counter_wrapper("query_full", True))
        self.patch(self.runner.cudagraph_manager, "run_fullgraph", self.target_wrapper)

    def execute_wrapper(self, original):
        signature = inspect.signature(original)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            output = bound.arguments["scheduler_output"]
            self.sequence += 1
            self.step = {"sequence": self.sequence,
                "scheduled": {str(k): int(v) for k, v in output.num_scheduled_tokens.items()},
                "scheduler_K": int(output.num_spec_tokens_to_schedule),
                "skip_drafts": bool(output.skip_drafts),
                "dummy": bool(bound.arguments["dummy_run"]),
                "profile": bool(bound.arguments["is_profile"]), "target_descriptor": None}
            return original(*args, **kwargs)
        return wrapped

    def target_wrapper(self, original):
        def wrapped(desc, *args, **kwargs):
            result = original(desc, *args, **kwargs)
            if self.step is not None:
                self.step["target_descriptor"] = descriptor(desc)
            return result
        return wrapped

    def counter_wrapper(self, key, has_descriptor=False):
        def factory(original):
            def wrapped(*args, **kwargs):
                result = original(*args, **kwargs)
                if self.outer is not None:
                    self.outer[key] += 1
                    if has_descriptor:
                        self.outer["query_descriptor"] = descriptor(args[0])
                return result
            return wrapped
        return factory

    def propose_wrapper(self, original):
        signature = inspect.signature(original)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            batch = bound.arguments["input_batch"]
            step = dict(self.step) if self.step is not None else None
            event = {"step": step, "req_ids": list(batch.req_ids),
                "num_reqs": int(batch.num_reqs), "num_tokens": int(batch.num_tokens),
                "num_scheduled_tokens": [int(x) for x in batch.num_scheduled_tokens],
                "query_start_loc_np": [int(x) for x in batch.query_start_loc_np],
                "has_prefill": bool(batch.has_prefill),
                "is_prefilling": [bool(x) for x in batch.is_prefilling_np],
                "computed": [int(x) for x in batch.num_computed_tokens_np],
                "prefill_lengths": [int(x) for x in batch.prefill_len_np],
                "computed_prefill": [int(x) for x in batch.num_computed_prefill_tokens_np],
                "supplied_K": bound.arguments["num_speculative_tokens"],
                "dummy": bool(bound.arguments["dummy_run"]),
                "profile": bool(bound.arguments["is_profile"]),
                "context_kv_only": bool(self.spec.context_kv_only),
                "context": 0, "query_full": 0, "query_eager": 0,
                "query_descriptor": None}
            self.outer = event
            try:
                result = original(*args, **kwargs)
            finally:
                self.outer = None
            self.events.append(event)
            valid = self.decode_event(event)
            if valid and 6 <= event["num_reqs"] <= 8 and event["supplied_K"] == 0:
                if event["context"] > 0 and event["query_full"] + event["query_eager"] == 0:
                    self.zero = event
            if valid and self.zero and 1 <= event["num_reqs"] <= 5 and event["supplied_K"] == 5:
                survivors = sorted(set(self.zero["req_ids"]) & set(event["req_ids"]))
                if survivors and event["query_full"] + event["query_eager"] > 0:
                    self.remove("PASS_REAL_DECODE_K0_TO_K5_AND_EXACT_OBSERVER_REMOVAL",
                                {"K0": self.zero, "K5": event, "surviving_req_ids": survivors})
            if not self.removed and len(self.events) >= 2048:
                self.remove("FAILED_BOUNDED_EVENT_LIMIT_NO_TRANSITION", None)
            return result
        return wrapped

    @staticmethod
    def decode_event(event):
        step = event["step"]
        if not step or step["dummy"] or step["profile"] or step["skip_drafts"]:
            return False
        if event["dummy"] or event["profile"] or event["has_prefill"] or any(event["is_prefilling"]) or event["context_kv_only"]:
            return False
        if event["supplied_K"] != step["scheduler_K"]:
            return False
        if len(step["scheduled"]) != event["num_reqs"] or set(step["scheduled"]) != set(event["req_ids"]):
            return False
        if [step["scheduled"][rid] for rid in event["req_ids"]] != event["num_scheduled_tokens"]:
            return False
        return all(computed >= prefill for computed, prefill in zip(event["computed"], event["prefill_lengths"]))

    def remove(self, status, witness):
        restored = []
        for obj, name, original, had_own, previous, wrapper in reversed(self.patches):
            assert getattr(obj, name) is wrapper, "qualification observer was replaced"
            before = code_sha(original)
            if had_own:
                setattr(obj, name, previous)
            else:
                delattr(obj, name)
            actual = getattr(obj, name)
            assert same_callable(actual, original) and code_sha(actual) == before
            restored.append({"object_type": type(obj).__name__, "method": name,
                             "original_code_sha256": before, "restored_code_sha256": code_sha(actual),
                             "exact_callable_identity_restored": True,
                             "instance_attribute_restored": had_own == (name in obj.__dict__)})
        self.removed = True
        pid = os.getpid()
        start = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]
        self.report = {"status": status, "rank": int(self.worker.rank), "pid": pid, "start_ticks": start,
            "config": CONFIG, "num_query_per_req": self.spec.num_query_per_req,
            "context_kv_only": False, "data_parallel_size": 1, "observer_removed": True,
            "all_original_instance_bindings_restored": True, "restored_methods": restored,
            "events": self.events, "witness": witness, "exported_unix": time.time(),
            "tensor_reads_copies_or_synchronization": False,
            "inference_callbacks_or_background_pollers_remaining": False}
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.destination.write_text(json.dumps(self.report, indent=2) + "\n")
        self.patches.clear()
        if getattr(self.worker, "_hybrid_qualification_observer", None) is self:
            del self.worker._hybrid_qualification_observer


def install(worker, destination):
    assert not hasattr(worker, "_hybrid_qualification_observer")
    observer = Observer(worker, destination)
    worker._hybrid_qualification_observer = observer
    observer.install()
    return observer
