#!/usr/bin/env python3
"""Read-only H6 supplement builder. Default reports pending actual evidence."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

CONFIG = {"method": "dspark", "num_speculative_tokens": 5,
          "draft_sample_method": "greedy",
          "num_speculative_tokens_per_batch_size": [[1, 5, 5], [6, 8, 0]]}
IDS = [f"H-dspark-skinny-{length}-C{c}" for c in (6, 7, 8) for length in ("short", "long")]
FIRST = IDS[0]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def projection(path):
    spec = importlib.util.spec_from_file_location("public_e2e_projection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readiness(inputs):
    first, remaining = Path(inputs["first_cohort"]), Path(inputs["remaining_cohort"])
    old = read(first / "row-status.json")
    disposition = read(first / "H-short-C6-external-disposition.json")
    assert disposition["status"] == "VALID_H" and old[FIRST]["status"] == "INCONCLUSIVE"
    assert disposition["original_status_file_sha256"] == sha(first / "row-status.json")
    status = read(remaining / "row-status.json") if (remaining / "row-status.json").exists() else {}
    assert not (set(status) - (set(IDS) - {FIRST})), "Unexpected extra H measurement"
    pending = [name for name in IDS[1:] if status.get(name, {}).get("status") != "VALID"]
    release = Path(inputs["cleanup_release"])
    return {"status": "PENDING_ACTUAL_H6_AND_PRISTINE_CLEANUP" if pending or not release.exists() else "ACTUAL_INPUTS_PRESENT_NOT_YET_BUILT",
            "first_original_status": "INCONCLUSIVE", "first_external_disposition": "VALID_H",
            "pending_H_rows": pending, "actual_cleanup_release_present": release.is_file(),
            "no_H_adoption_or_kernel_only_gain_claim": True, "host_API_GPU_network_calls": 0}


def build(inputs, output):
    p = projection(inputs["projection_builder"])
    assert sha(inputs["projection_builder"]) == inputs["projection_builder_sha256"]
    ready = readiness(inputs)
    assert not ready["pending_H_rows"] and ready["actual_cleanup_release_present"], "Actual H6/cleanup still pending"
    assert not output.exists(), "Use a fresh output; existing packets remain immutable"
    first, remaining = Path(inputs["first_cohort"]), Path(inputs["remaining_cohort"])
    fixed_packet = Path(inputs["official_public_packet"])
    additional_packet = Path(inputs["additional_long_C6_AITER_packet"])
    assert read(fixed_packet / "STATUS.json")["status"] == "FINAL_ACCEPTED_PUBLIC_PACKET"
    fixed_manifest = read(fixed_packet / "manifest.json")["outputs"]
    source_index, files = {}, {}

    def obj(path, alias):
        data = Path(path).read_bytes()
        source_index[alias] = {"bytes": len(data), "sha256": p.digest(data)}
        return json.loads(data)

    def put(name, value):
        files[name] = value if isinstance(value, bytes) else p.enc(value)

    def fixed_file(name):
        data = (fixed_packet / name).read_bytes()
        assert p.digest(data) == fixed_manifest[name]["sha256"] and len(data) == fixed_manifest[name]["bytes"]
        return data

    report = json.loads(fixed_file("final-results.public.json"))
    obj(fixed_packet / "manifest.json", "official_E2E_public_packet_manifest")
    selected = obj(inputs["selected_private_runtime"], "selected_native_private_runtime_binding")
    origin = read(fixed_packet / "source-provenance.json")
    assert sha(inputs["selected_private_runtime"]) == origin["inputs_by_public_alias"]["selected_runtime"]["sha256"]
    fixed_runtime_public = json.loads(fixed_file("provenance/selected-runtime.public.json"))
    additional_manifest = obj(additional_packet / "manifest.json", "requested_long_C6_AITER_public_manifest")
    additional_source = obj(additional_packet / "source-provenance.json", "requested_long_C6_AITER_public_source")
    assert not additional_manifest["original_frozen_packet_changed"] and not additional_manifest["new_candidate_timed_row"]
    def additional_file(name):
        data = (additional_packet / name).read_bytes()
        expected = additional_manifest["outputs"][name]
        assert p.digest(data) == expected["sha256"] and len(data) == expected["bytes"]
        return data
    assert selected["source_revision"] == p.SOURCE and selected["package_manifest_sha256"] == p.PACKAGE
    disposition = obj(first / "H-short-C6-external-disposition.json", "first_H_external_VALID_H")
    first_status = obj(first / "row-status.json", "first_H_original_status_unchanged")
    remaining_status = obj(remaining / "row-status.json", "remaining_five_actual_status")
    for filename, expected in disposition["artifact_sha256"].items():
        assert sha(Path(first_status[FIRST]["artifact"]) / filename) == expected
    cleanup = obj(inputs["cleanup_release"], "actual_post_H_owned_idle_release")
    assert cleanup["released"] and cleanup["artifacts_secured"] and cleanup["H_six_complete"]
    assert cleanup["actual_api_absent_both_roles"] and cleanup["actual_native_model_processes_absent_both_roles"]
    assert cleanup["source_revision"] == p.SOURCE and cleanup["provider_sha256"] == p.PROVIDER
    assert cleanup["native_sha256"] == p.NATIVE and cleanup["package_manifest_sha256"] == p.PACKAGE
    assert cleanup["ray_idle"] and cleanup["ray_gpus_free"] == 2
    assert sha(cleanup["ray_status_log"]) == cleanup["ray_status_log_sha256"]
    assert "0.0/2.0 GPU" in Path(cleanup["ray_status_log"]).read_text()
    cleanup_runtime = obj(cleanup["runtime"], "actual_post_H_fixed_K5_runtime")
    assert sha(cleanup["runtime"]) == cleanup["runtime_sha256"]
    fixed_config = {k: v for k, v in CONFIG.items() if k != "num_speculative_tokens_per_batch_size"}
    if cleanup_runtime["env"].get("SPECULATIVE_CONFIG_JSON"):
        assert json.loads(cleanup_runtime["env"]["SPECULATIVE_CONFIG_JSON"]) == fixed_config
    fixed_identity = obj(inputs["post_H_fixed_B_identity"], "actual_fixed_K5_initial_identity_before_owned_stop")
    p.control_identity_check(fixed_identity, cleanup_runtime, "S1-dspark-skinny-release", require_calls=False)
    argv = fixed_identity["head"]["process"]["argv"]
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == fixed_config
    assert argv[argv.index("--worker-extension-cls") + 1] == "gfx1151_steady_state_api.ApiRuntimeMitigationExtension"
    inventory = obj(cleanup["H_six_inventory"], "actual_secured_six_artifact_inventory")
    assert sha(cleanup["H_six_inventory"]) == cleanup["H_six_inventory_sha256"] and inventory["H_six_complete"]
    assert set(inventory["rows"]) == set(IDS)
    assert all(sha(path) == value for path, value in inventory["file_sha256"].items())
    idle_public = {}
    for role, alias in (("head", "role_a"), ("worker", "role_b")):
        assert cleanup_runtime[role]["image_id"] == selected[role]["image_id"]
        assert all(cleanup_runtime[role]["file_sha256"].get(k) == v for k, v in selected[role]["file_sha256"].items())
        idle = obj(cleanup["idle_evidence"][role], "post_H_idle_" + alias)
        assert sha(cleanup["idle_evidence"][role]) == cleanup["idle_evidence_sha256"][role]
        assert idle["hashes"] == cleanup_runtime[role]["file_sha256"] and idle["image_id"] == cleanup_runtime[role]["image_id"]
        assert not idle["port_listening"] and not idle["mapped_native"] and idle["raylets"]
        audit = cleanup["package_post_audits"][role]
        assert sha(audit["log"]) == audit["sha256"] and audit["verified_files"] == 3971
        lines = Path(audit["log"]).read_text().splitlines()
        assert len(lines) == 3971 and all(line.endswith(": OK") for line in lines)
        idle_public[alias] = {"critical_runtime_hashes_equal": True, "image_content_sha256": idle["image_id"].removeprefix("sha256:"),
                              "API_absent": True, "mapped_model_native_owners_absent": True, "Ray_runtime_retained": True,
                              "postrun_package_files_verified": 3971, "postrun_package_audit_log_sha256": audit["sha256"]}
    secrets = {}
    for role in ("head", "worker"):
        for key in ("addr", "container"):
            secrets[selected[role][key]] = "${" + role.upper() + "_" + key.upper() + "}"
    for key in ("HEAD_NCCL_SOCKET_IFNAME", "WORKER_NCCL_SOCKET_IFNAME", "WORKER_GLOO_SOCKET_IFNAME"):
        if selected["env"].get(key):
            secrets[selected["env"][key]] = "${SOCKET_INTERFACE}"
    for runtime in (selected, cleanup_runtime):
        if runtime.get("surface_id"): secrets[runtime["surface_id"]] = "${RUNTIME_ALIAS}"
        if runtime["env"].get("IMAGE"): secrets[runtime["env"]["IMAGE"]] = "${IMAGE_ALIAS}"

    # Each actual H load has its own two-rank qualification. Request/token IDs
    # and process identities are verified privately, never exported.
    proofs = {}
    for number, cohort in enumerate((first, remaining), 1):
        per_rank = {}
        for rank, role in enumerate(("head", "worker")):
            raw = obj(cohort / "transition-qualification" / f"rank{rank}-transition-observer-removed.json", f"qualification_{number}_role_{rank}")
            assert raw["status"] == "PASS_REAL_DECODE_K0_TO_K5_AND_EXACT_OBSERVER_REMOVAL"
            assert raw["rank"] == rank and raw["config"] == CONFIG and raw["observer_removed"] and raw["all_original_instance_bindings_restored"]
            assert not raw["tensor_reads_copies_or_synchronization"] and not raw["inference_callbacks_or_background_pollers_remaining"]
            methods = raw["restored_methods"]
            assert len(methods) == 6 and all(x["exact_callable_identity_restored"] and x["instance_attribute_restored"] and x["original_code_sha256"] == x["restored_code_sha256"] for x in methods)
            zero, five = raw["witness"]["K0"], raw["witness"]["K5"]
            for event in (zero, five):
                assert not any(event[k] for k in ("dummy", "profile", "has_prefill", "context_kv_only")) and not any(event["is_prefilling"])
                assert not any(event["step"][k] for k in ("dummy", "profile", "skip_drafts"))
                assert event["supplied_K"] == event["step"]["scheduler_K"]
                assert set(event["req_ids"]) == set(event["step"]["scheduled"])
            survivors = set(zero["req_ids"]) & set(five["req_ids"])
            assert 6 <= zero["num_reqs"] <= 8 and zero["supplied_K"] == 0 and zero["context"] > 0 and zero["query_full"] + zero["query_eager"] == 0
            assert 1 <= five["num_reqs"] <= 5 and five["supplied_K"] == 5 and five["query_full"] + five["query_eager"] > 0 and survivors
            assert five["step"]["sequence"] > zero["step"]["sequence"]
            def witness(event):
                return {k: event[k] for k in ("num_reqs", "num_tokens", "supplied_K", "context", "query_full", "query_eager", "query_descriptor", "has_prefill", "dummy", "profile", "context_kv_only")}
            public = {"status": raw["status"], "role": "role_a" if rank == 0 else "role_b", "config": CONFIG,
                      "K0": witness(zero), "K5": witness(five), "same_surviving_request_count": len(survivors),
                      "later_step_verified": True, "restored_methods": methods, "observer_removed": True,
                      "no_inference_callbacks_remaining": True, "no_tensor_copy_or_synchronization": True,
                      "private_request_and_process_IDs_omitted": True, "not_GPU_kernel_time_or_launch_counts": True}
            put(f"qualifications/load_{number}/role_{rank}.json", public)
            per_rank[role] = raw
        proofs[cohort.resolve()] = per_rank
        ledger = obj(cohort / "transition-qualification/request-accounting.json", f"qualification_{number}_request_ledger")
        assert ledger["status"] == "PASS" and ledger["observed_total_delta"] == 6
        put(f"qualifications/load_{number}/request-accounting.json", p.norm_tree(ledger, secrets))

    comparisons, metrics = [], []
    for name in IDS:
        cohort, status = (first, first_status[name]) if name == FIRST else (remaining, remaining_status[name])
        assert status["status"] == ("INCONCLUSIVE" if name == FIRST else "VALID")
        path = Path(status["artifact"])
        runtime = obj(path.parent / "runtime.json", name + "_actual_runtime")
        frozen = p.hashjson({k: v for k, v in runtime.items() if k != "group_qualification"})
        assert frozen == status["runtime_sha256"] and runtime["source_revision"] == p.SOURCE and runtime["package_manifest_sha256"] == p.PACKAGE
        assert json.loads(runtime["env"]["SPECULATIVE_CONFIG_JSON"]) == CONFIG
        for role in ("head", "worker"):
            assert runtime[role]["addr"] == selected[role]["addr"] and runtime[role]["image_id"] == selected[role]["image_id"]
            assert all(runtime[role]["file_sha256"].get(k) == v for k, v in selected[role]["file_sha256"].items())
        for key in ("GPU_MEMORY_UTILIZATION", "MAX_MODEL_LEN", "MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS", "COMPILATION_CONFIG_JSON", "HEAD_NCCL_SOCKET_IFNAME", "WORKER_NCCL_SOCKET_IFNAME", "WORKER_GLOO_SOCKET_IFNAME"):
            assert runtime["env"].get(key) == selected["env"].get(key)
        raw = obj(path / "result.json", name + "_raw_result")
        p.check_result(raw, name)
        command = obj(path / "command.json", name + "_actual_command")
        assert command["runtime_sha256"] == frozen and command["protocol_sha256"] == p.PROTOCOL
        assert raw["runtime_manifest_id"] == runtime["surface_id"] and raw["protocol_sha256"] == p.PROTOCOL
        c = p.workload(name)["concurrency"]
        ledger = obj(path / "request-accounting.json", name + "_request_accounting")
        assert ledger["status"] == "PASS" and ledger["expected_total_delta"] == ledger["observed_total_delta"] == c + 1
        prefix = "cases/" + name
        put(prefix + "/H-result.json", p.result_projection(raw, "dynamic_H_configuration", secrets))
        put(prefix + "/H-command.json", {"argv": p.argv_projection(command["argv"], "dynamic_H_configuration"), "protocol": command["protocol"],
                                             "protocol_sha256": p.PROTOCOL, "runtime_sha256": frozen, "credentials_omitted": True})
        put(prefix + "/H-request-accounting.json", p.norm_tree(ledger, secrets))
        validation = obj(path / "validation.json", name + "_original_validation")
        validation_public = {k: validation[k] for k in ("workload_id", "group", "status", "source_revision", "runtime_sha256", "protocol_sha256", "error_count", "timeout_count", "metrics") if k in validation}
        validation_public["reasons"] = p.norm_tree(validation.get("reasons", []), secrets)
        validation_public["native_sha256"] = {("role_a" if role == "head" else "role_b"): {p.public_hash_path(k): v for k, v in values.items()} for role, values in validation.get("native_sha256", {}).items()}
        put(prefix + "/H-original-validation.json", validation_public)
        put(prefix + "/H-runtime.public.json", {**p.runtime_projection(runtime), "speculative_config": CONFIG})
        for phase in ("before", "after"):
            identity = obj(path / f"identity-{phase}.json", name + "_identity_" + phase)
            p.control_identity_check(identity, runtime, name, require_calls=True)
            assert json.loads(identity["head"]["process"]["argv"][identity["head"]["process"]["argv"].index("--speculative-config") + 1]) == CONFIG
            for role in ("head", "worker"):
                proof = proofs[cohort.resolve()][role]
                assert identity[role]["hybrid_transition"]["sha256"] == p.digest((cohort / "transition-qualification" / f"rank{0 if role == 'head' else 1}-transition-observer-removed.json").read_bytes())
                assert identity[role]["runtime_guard"]["arm"]["pid"] == proof["pid"]
                assert str(identity[role]["runtime_guard"]["arm"]["start_ticks"]) == str(proof["start_ticks"])
            put(prefix + f"/H-identity-{phase}.public.json", p.identity_projection(identity, secrets, "dynamic_H_configuration"))
        skinny_name = name.replace("H-", "S1-", 1)
        aiter_name = skinny_name.replace("-skinny-", "-baseline-")
        def primary(case):
            match = [x for x in report["attempts"] if x["workload_id"] == case and x["primary"]]
            assert len(match) == 1 and match[0]["eligible"] and match[0]["record_status"] == "VALID"
            return match[0]
        skinny, retained_A = primary(skinny_name), primary(aiter_name)
        skinny_raw = json.loads(fixed_file(skinny["files"]["result.json"]))
        p.check_result(skinny_raw, skinny_name)
        if name == "H-dspark-skinny-long-C6":
            baseline = json.loads(additional_file("additional_A/result.json"))
            baseline_command = json.loads(additional_file("additional_A/command.json"))
            assert json.loads(additional_file("additional_A/validation.json"))["status"] == "VALID"
            p.close(baseline["output_throughput"], 10.311657660927967)
            p.close(baseline["mean_tpot_ms"], 317.6877009540584)
            baseline_alias = "user_requested_additional_long_C6_AITER"
            baseline_source_hash = additional_source["input_hashes"]["additional_A"]["result_sha256"]
            for filename in ("result.json", "command.json", "runtime.public.json", "identity-before.json", "identity-after.json", "request-accounting.json"):
                put(prefix + "/AITER-" + filename, additional_file("additional_A/" + filename))
            for filename in ("result.json", "command.json", "runtime.json", "identity-before.json", "identity-after.json"):
                put(prefix + "/retained-original-A-" + ("runtime.public.json" if filename == "runtime.json" else filename), fixed_file(retained_A["files"][filename]))
        else:
            baseline = json.loads(fixed_file(retained_A["files"]["result.json"]))
            baseline_command = json.loads(fixed_file(retained_A["files"]["command.json"]))
            baseline_alias = retained_A["attempt_id"]
            baseline_source_hash = retained_A["source_hashes"]["result.json"]
            for filename in ("result.json", "command.json", "runtime.json", "identity-before.json", "identity-after.json"):
                put(prefix + "/AITER-" + ("runtime.public.json" if filename == "runtime.json" else filename), fixed_file(retained_A["files"][filename]))
        p.check_result(baseline, aiter_name)
        assert baseline_command["protocol_sha256"] == p.PROTOCOL
        if "protocol" in baseline_command:
            assert command["protocol"] == baseline_command["protocol"]
        def invariant_argv(argv):
            # The existing long-C6 public projection omits bookkeeping metadata.
            return argv[:argv.index("--metadata")] if "--metadata" in argv else argv
        assert invariant_argv(p.argv_projection(command["argv"], "dynamic_H_configuration")) == invariant_argv(baseline_command["argv"])
        for filename in ("result.json", "command.json", "runtime.json", "identity-before.json", "identity-after.json"):
            put(prefix + "/fixed-K5-skinny-secondary-" + ("runtime.public.json" if filename == "runtime.json" else filename), fixed_file(skinny["files"][filename]))
        timed_spec = {k: v for k, v in raw.items() if k.startswith("spec_")}
        item = {"workload_id": name, "concurrency": c, "input_len": p.workload(name)["input_len"], "output_len": 1024,
                "H_original_record_status": status["status"], "H_effective_disposition": "VALID_H" if name == FIRST else "VALID",
                "primary_comparator": "OFFICIAL_DSPARK_ENABLED_AITER", "AITER_baseline_alias": baseline_alias,
                "AITER_source_result_sha256": baseline_source_hash, "retained_original_A_public_alias": retained_A["attempt_id"],
                "fixed_K5_skinny_secondary_public_alias": skinny["attempt_id"],
                "H_raw_result_sha256": sha(path / "result.json"), "timed_speculative_fields": timed_spec,
                "timed_acceptance_status": "RECORDED_IN_RAW" if timed_spec else "UNAVAILABLE_NOT_FABRICATED_ZERO",
                "AITER_metrics": {k: baseline.get(k) for k in p.METRICS}, "H_metrics": {k: raw.get(k) for k in p.METRICS},
                "fixed_K5_skinny_secondary_metrics": {k: skinny_raw.get(k) for k in p.METRICS},
                "H_vs_AITER_percent_change": {k: 100 * (raw[k] / baseline[k] - 1) for k in ("output_throughput", "mean_tpot_ms", "mean_ttft_ms", "duration")}}
        comparisons.append(item)
        for label, values in (("official_AITER_primary", baseline), ("dynamic_H", raw), ("fixed_K5_skinny_secondary", skinny_raw)):
            metrics.append({"workload_id": name, "configuration": label, **{k: values.get(k) for k in p.METRICS}})
        if name == "H-dspark-skinny-long-C6":
            retained_raw = json.loads(fixed_file(retained_A["files"]["result.json"]))
            metrics.append({"workload_id": name, "configuration": "retained_original_A_diagnostic", **{k: retained_raw.get(k) for k in p.METRICS}})

    put("first-original-status-and-external-disposition.json", {
        "original_status": {k: first_status[FIRST][k] for k in ("status", "reasons", "runtime_sha256", "protocol_sha256")},
        "external_disposition": {k: disposition[k] for k in ("status", "root_authorization", "raw_and_original_validation_modified", "artifact_sha256", "timed_speculative_acceptance", "timed_draft_count", "not_a_zero_draft_proof", "all_generic_numerical_length_error_protocol_checks", "actual_full_H_policy_both_rank_transition_and_observer_removal", "exact_successful_request_delta", "fixed_B_validation_changed", "new_timing_or_retry", "configuration_ablation_not_kernel_only_gain")}})
    put("first-H-counter-window-observation.json", obj(first / "H-short-C6-counter-evidence.json", "first_H_counter_window_observation"))
    put("fixed-K5-runtime.public.json", fixed_runtime_public)
    put("retained-A-runtime.public.json", fixed_file("provenance/retained-runtime.public.json"))
    put("retained-baseline-compatibility.public.json", fixed_file("provenance/baseline-compatibility.public.json"))
    put("transport-equivalence.public.json", fixed_file("provenance/transport-equivalence.public.json"))
    put("post-H-cleanup.public.json", {"H_six_complete": True, "source_revision": p.SOURCE, "provider_sha256": p.PROVIDER,
        "native_sha256": p.NATIVE, "package_manifest_sha256": p.PACKAGE, "roles": idle_public,
        "Ray_idle_with_two_GPU_resources_free_verified": True,
        "owner_reported_ray_address_omitted": True, "all_critical_runtime_hashes_match_actual_fixed_K5_release": True,
        "fixed_K5_no_H_schedule_observed_before_owned_stop": True,
        "scope": "Actual owner release, per-role idle identities and full3971-file postrun package audits"})
    for filename, cohort in (("hybrid_observer.py", first), ("hybrid_extension.py", first), ("h_validation.py", remaining)):
        data = (cohort / filename).read_bytes()
        source_index[filename] = {"bytes": len(data), "sha256": p.digest(data)}
        put("source/" + filename, data)
    put("comparisons.json", comparisons)
    put("all-metrics-and-percentiles.csv", p.csvbytes(metrics, ["workload_id", "configuration", *p.METRICS]))
    lines = ["# Dynamic DSpark H versus the official AITER baseline", "", "Same fixed physical pair and transport; the finalized skinny native implementation itself is unchanged.",
             "Primary comparison: official original-provider AITER with fixed DSpark5 versus skinny-enabled H. H uses K5 for scheduled request counts1–5 and K0 for6–8, retaining maxK5 and drafter resources/context-KV work.",
             "This is a policy-plus-kernel ablation, not a pure native-kernel gain or automatic adoption decision. All observations, including losses, are retained.", "",
             "| Case | AITER tok/s | H tok/s | H change vs AITER | AITER TPOT ms | H TPOT ms | H change vs AITER |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in comparisons:
        a, b, d = item["AITER_metrics"], item["H_metrics"], item["H_vs_AITER_percent_change"]
        lines.append(f"| {item['workload_id']} | {a['output_throughput']:.5f} | {b['output_throughput']:.5f} | {d['output_throughput']:+.3f}% | {a['mean_tpot_ms']:.3f} | {b['mean_tpot_ms']:.3f} | {d['mean_tpot_ms']:+.3f}% |")
    lines += ["", "| Case | AITER TTFT ms | H TTFT ms | H change vs AITER | AITER duration s | H duration s | H change vs AITER |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in comparisons:
        a, b, d = item["AITER_metrics"], item["H_metrics"], item["H_vs_AITER_percent_change"]
        lines.append(f"| {item['workload_id']} | {a['mean_ttft_ms']:.3f} | {b['mean_ttft_ms']:.3f} | {d['mean_ttft_ms']:+.3f}% | {a['duration']:.3f} | {b['duration']:.3f} | {d['duration']:+.3f}% |")
    lines += ["", "Positive throughput change is faster; positive TPOT/TTFT/duration change is slower. Full metrics/percentiles, exact generated outputs, request timings, commands and public runtime/source hashes are retained per case.", "",
              "The first row's original INCONCLUSIVE status and validation remain unchanged. An external VALID_H disposition removes only an inapplicable fixed-DSpark positive-draft metadata requirement. The later five rows use the narrow H-only validation override; fixed-K5 validation/client/protocol remain unchanged.",
              "Absent timed speculative counters are UNAVAILABLE, not zero. Whole-command counters include one canonical warmup and cannot be relabeled timed acceptance. No draft/acceptance values are manufactured.", "",
              "Recorded scalar H acceptance is a timed aggregate under a variable proposal policy; it does not establish per-step K or query invocation counts.", "",
              "Both actual loads separately proved real decode K0 context-KV/no-query then K5 query on surviving contexts, and exact removal of six temporary instance wrappers before timing. Public proofs omit request/token/process IDs. These are successful runtime path/replay calls, not GPU kernel timing/count evidence.",
              "The primary AITER comparator is the corresponding official A observation. At the user's explicit request, long-C6 uses the additional A observation (10.3116576609tok/s,317.68770095msTPOT); its older retained A result remains a separate diagnostic artifact. This selection is explicit and does not rewrite the old packet.",
              "Fixed-K5 skinny B remains secondary raw/metric diagnostic evidence, never the primary H table baseline. No fastest repeat is selected. H does not replace any fixed-on/off result or accuracy gate. Privacy scanning fails rather than rewriting generated text."]
    put("README.md", ("\n".join(lines) + "\n").encode())
    put("STATUS.json", {"status": "COMPLETE_H6_CONFIGURATION_ABLATION", "rows": 6, "configuration_ablation": True,
                        "H_performance_acceptance_or_adoption": False, "old_results_modified": False,
                        "no_host_API_GPU_network_actions": True})
    put("source-provenance.json", {"source_inputs_by_public_alias": source_index, "selected_source_revision": p.SOURCE,
                                  "projection_builder_sha256": inputs["projection_builder_sha256"], "raw_numeric_and_generated_text_values_unchanged": True,
                                  "private_addresses_hostnames_paths_prompt_token_IDs_and_process_IDs_omitted": True})
    put("build_e2e_projection.py", Path(inputs["projection_builder"]).read_bytes())
    put("build_hybrid.py", Path(__file__).read_bytes())
    p.scan(files)
    put("manifest.json", {"status": "COMPLETE_H6_CONFIGURATION_ABLATION", "outputs": {name: {"bytes": len(data), "sha256": p.digest(data)} for name, data in sorted(files.items())}})
    put("SHA256SUMS", "".join(p.digest(data) + "  " + name + "\n" for name, data in sorted(files.items())).encode())
    output.mkdir(parents=True)
    for name, data in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(json.dumps({"status": "COMPLETE_LOCAL_H6_SUPPLEMENT_NOT_PUBLISHED", "files": len(files), "rows": 6}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = read(args.inputs)
    if args.build:
        assert args.output is not None
        build(inputs, args.output)
    else:
        print(json.dumps(readiness(inputs), indent=2))


if __name__ == "__main__":
    main()
