from collections import Counter

from .gates import write_gate
from .telemetry import local_peak_bytes
from .verifier import MISSING


def records(store):
    rows = []
    for path in store.root.glob("telemetry/*/*.json"):
        if not path.name.endswith(".meta.json"):
            rows.append({"stage": path.parent.name, **store.read(path.relative_to(store.root).as_posix())})
    return rows


def assess(config, store):
    if config.profile != "pilot":
        raise ValueError("G5 is measured on the pilot")
    groups, labels = store.read("groups.parquet"), store.read("labels.parquet")
    prefixes = {p["prefix_id"]: p for p in store.read("prefix_index.parquet")}
    pilots = [row for row in labels if prefixes[row["prefix_id"]]["cohort"] == "primary"]
    status = Counter(r["verification_status"] for r in store.shards("rollouts"))
    cont_status = Counter()
    comparison_errors = 0
    for stage in ("continuations", "reliability"):
        for row in store.shards(stage):
            cont_status[row["verification_status"]] += 1
            comparison_errors += bool(row["comparison_error"])
    n = status.total()
    successes = sum(r["recovery_s"] for r in pilots)
    observations = sum(r["recovery_n"] for r in pilots)
    failed = sum(group["all_failed"] for group in groups)
    truncation = status["TRUNCATED"] / n if n else 1
    all_missing = sum(status[key] + cont_status[key] for key in MISSING)
    all_missing += comparison_errors
    gpu = records(store)
    seconds = sum(r["wall_seconds"] for r in gpu)
    generation_seconds = sum(r["generation_seconds"] for r in gpu)
    estimate = sum(r["estimated_usd"] for r in gpu)
    reliability_estimate = sum(r["estimated_usd"] for r in gpu if r["stage"] == "reliability")
    rollout_estimate = sum(r["estimated_usd"] for r in gpu if r["stage"] == "rollouts")
    # Full runs scale the core workload by problem count. The reliability sample remains fixed and
    # the allocation experiment adds eight original-prompt rollouts per projected all-failed test problem.
    additional_rollout_estimate = 2 * rollout_estimate * failed / len(groups) if groups else 0
    memory = max((r["peak_reserved"] for r in gpu), default=0)
    local_ram = local_peak_bytes()
    for path in store.root.glob("orchestration/*.json"):
        if not path.name.endswith(".meta.json"):
            local_ram = max(local_ram, store.read(path.relative_to(store.root).as_posix())["local_peak_bytes"])
    if store.complete("pilot_grouped_cv.json"):
        local_ram = max(local_ram, store.read("pilot_grouped_cv.json")["local_peak_bytes"])
    result = dict(problems=len(groups), rollouts=n, student_accuracy=status["CORRECT"] / n if n else None,
                  all_failed_problems=failed, primary_prefixes=len(pilots), successes=successes,
                  continuation_outcomes=observations, recovery_rate_distribution=dict(Counter(
                      str(r["recoverability"]) for r in pilots)), truncation_rate=truncation,
                  verifier_error_rate=status["VERIFIER_ERROR"] / n if n else None,
                  rollout_statuses=dict(status), continuation_statuses=dict(cont_status), unresolved_errors=all_missing,
                  throughput=sum(r["generated_tokens"] for r in gpu) / generation_seconds if generation_seconds else None,
                  gpu_hours=seconds / 3600, peak_reserved_gpu_bytes=memory, estimated_pilot_gpu_usd=estimate,
                  projected_full_gpu_usd=5 * (estimate - reliability_estimate) + reliability_estimate
                  + additional_rollout_estimate, local_peak_bytes=local_ram)
    store.json("pilot_summary.json", result, replace=True)
    return write_gate(store, 5, {
        "pilot_workload": (len(groups) == 100 and n == 400, {"problems": 100, "rollouts": 400}, [len(groups), n]),
        "failed_problem_count": (failed >= 10, "At least 10 all-failed problems", failed),
        "recoverability_not_degenerate": (0 < successes < observations and len(result["recovery_rate_distribution"]) > 1,
                                         "Both outcomes and varying prefix rates", [successes, observations]),
        "truncation": (truncation < 0.1 or config.truncation_mitigation is not None,
                       "<10% or documented mitigation",
                       {"rate": truncation, "mitigation": config.truncation_mitigation}),
        "verification_and_infrastructure": (all_missing == 0 and all(r["complete_recovery"] and r["complete_consistency"]
                                                                    for r in pilots),
                                             "No unresolved errors or incomplete primary observations", all_missing),
        "local_memory": (local_ram < 12 * 10**9, "<12 GB", local_ram),
        "gpu_telemetry": (bool(memory and generation_seconds), "GPU memory and throughput measured", memory),
    }, artifacts=["pilot_summary.json", "pilot_grouped_cv.json", "labels.parquet"], resource=result)
