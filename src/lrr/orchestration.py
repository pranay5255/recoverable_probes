import fcntl
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import chain
from pathlib import Path
from time import monotonic, time_ns

import numpy as np

from .activations import MAX_REL_ERROR, MIN_COSINE, validated
from .cohorts import select
from .config import Config
from .dataset import prepare, selection
from .gates import gate_path, label_fixture, require, verify_dataset, write_gate
from .generation import rollout_request
from .labels import construct
from .prefixes import exact_tokens, prefixes
from .storage import Store, atomic_json, digest, file_digest, sidecar, temporary
from .telemetry import CREDENTIAL_PATTERN, local_peak_bytes, packages
from .verifier import MISSING


def root_path():
    return Path(os.environ.get("LRR_ARTIFACTS", "artifacts"))


def select_cohort(config, store):
    rollouts = list(store.shards("rollouts"))
    if len(rollouts) != len(selection(config, store)) * config.rollouts:
        raise ValueError("Original rollouts are incomplete")
    rows, groups = select(rollouts, config.rollouts, smoke=config.profile == "smoke")
    store.parquet("groups.parquet", groups)
    if config.calibration_levels is not None:
        rollouts_by_id = {r["rollout_id"]: r for r in rollouts}
        eligible = calibration_examples(config, rollouts_by_id, rows)
        appearances = Counter(r["verification_status"] for r in rollouts)
        tokens = sum(r["generated_token_count"] for r in rollouts)
        store.json("calibration_screen.json", {
            "thinking_cap": config.thinking_tokens,
            "answer_cap": config.answer_tokens,
            "problems": len(groups),
            "problem_ids": sorted(g["problem_id"] for g in groups),
            "rollouts": len(rollouts),
            "outcomes": dict(appearances),
            "forced_answers": sum(r["answer_forced"] for r in rollouts),
            "thinking_tokens_sampled": sum(r["thinking_token_count"] for r in rollouts),
            "answer_tokens_sampled": sum(r["answer_token_count"] for r in rollouts),
            "generated_tokens": tokens,
            "all_failed_problems": sum(g["all_failed"] for g in groups),
            "eligible_primary_problems": len(eligible),
            "eligible_primary_problems_per_million_tokens": 1_000_000 * len(eligible) / tokens,
            "sampled_prefix_ids": [ps[0]["prefix_id"] for _, ps in eligible[:6]],
        })
    store.parquet("cohort.parquet", rows)
    return rows


def calibration_examples(config, rollouts, cohort):
    primary = [rollouts[row["rollout_id"]] for row in cohort if row["cohort"] == "primary"]
    primary.sort(key=lambda r: digest([config.seed, r["problem_id"], r["rollout_index"]]))
    examples = {}
    for rollout in primary:
        eligible = [p for p in prefixes(config, rollout, "primary") if p["eligibility_status"] == "eligible"]
        if eligible and rollout["problem_id"] not in examples:
            examples[rollout["problem_id"]] = (rollout, eligible)
    return [examples[pid] for pid in sorted(examples, key=lambda pid: digest([config.seed, pid]))]


def candidates(store):
    rows = list(store.shards("prefixes"))
    return [p for p in rows if p["eligibility_status"] == "eligible"]


def jobs(action, config, store):
    problems = {p["problem_id"]: p for p in selection(config, store)}
    if action == "rollouts":
        return [(pid, p, config.rollouts * config.max_new_tokens * 2) for pid, p in problems.items()]
    if action == "allocation_rollouts":
        return [(g["problem_id"], problems[g["problem_id"]], 8 * config.max_new_tokens * 2)
                for g in store.read("groups.parquet") if g["split"] == "test" and g["all_failed"]]

    rollouts = {r["rollout_id"]: r for r in store.shards("rollouts")}
    if action == "prefixes":
        cohort = store.read("cohort.parquet")
        if config.calibration_levels is not None:
            examples = calibration_examples(config, rollouts, cohort)[:6]
            return [(r["rollout_id"], (r, ps), 0) for r, ps in examples]
        work = []
        for row in cohort:
            if row["cohort"]:
                source = rollouts[row["rollout_id"]]
                work.append((row["rollout_id"], (source, list(prefixes(config, source, row["cohort"]))), 0))
        return work

    if not store.complete("prefix_index.parquet"):
        raise ValueError("Complete activation extraction before regeneration")
    eligible = candidates(store)
    if action == "reliability":
        eligible = [p for p in eligible if p["split"] != "test" and p["checkpoint_type"] == "fixed"
                    and p["cohort"] in {"primary", "secondary"}]
        eligible.sort(key=lambda p: (p["cohort"] != "primary", digest([config.seed, p["prefix_id"]])))
        eligible = eligible[:30]
        store.json("reliability_prefixes.json", [p["prefix_id"] for p in eligible])
    indices = list(range(config.continuations, 32)) if action == "reliability" else list(range(config.continuations))
    return [(p["prefix_id"], (p, rollouts[p["rollout_id"]], problems[p["problem_id"]], indices),
             len(indices) * p["remaining_generation_budget"] * 2) for p in eligible]


def paths_for(action, identifier):
    paths = [f"{action}/shard_{identifier}.parquet", f"telemetry/{action}/{identifier}.json"]
    if action == "prefixes":
        paths.append(f"residuals/shard_{identifier}.npy")
    return paths


def summarize_budget(action, work):
    return {"stage": action, "jobs": len(work), "generated_token_upper_bound": sum(bound for _, _, bound in work)}


def download(volume, store, rel):
    if store.complete(rel):
        return
    path = store.root / rel
    for destination in (path, sidecar(path)):
        remote = f"{store.run_id}/{destination.relative_to(store.root).as_posix()}"
        with temporary(destination) as temp, temp.open("wb") as stream:
            volume.read_file_into_fileobj(remote, stream)
            stream.flush()
            os.replace(temp, destination)
    if not store.complete(rel):
        raise ValueError(f"Remote shard {rel} failed validation")


def receive(store, rel, data):
    if store.complete(rel):
        return
    path = store.root / rel
    for destination, content in zip((path, sidecar(path)), data, strict=True):
        with temporary(destination) as temp:
            temp.write_bytes(content)
            os.replace(temp, destination)
    if not store.complete(rel):
        raise ValueError(f"Remote shard {rel} failed validation")


def upload_local(volume, store):
    # Transfer local, validated CPU artifacts. CUDA workers commit their own shards.
    paths = [p for p in store.root.rglob("*.meta.json")
             if p.name.removesuffix(".meta.json") != "gpu_infrastructure.json"]
    with volume.batch_upload(force=True) as batch:
        for marker in paths:
            path = marker.with_name(marker.name.removesuffix(".meta.json"))
            rel = path.relative_to(store.root).as_posix()
            if rel.split("/")[0] in {"rollouts", "prefixes", "residuals", "continuations", "reliability", "telemetry", "allocation_rollouts"}:
                continue
            if store.complete(rel):
                batch.put_file(path, f"/{store.run_id}/{rel}")
                batch.put_file(marker, f"/{store.run_id}/{rel}.meta.json")


def label(config, store):
    if not store.complete("prefix_index.parquet"):
        raise ValueError("Missing prefix index")
    all_prefixes = candidates(store)
    ids = store.read("reliability_prefixes.json") if store.complete("reliability_prefixes.json") else []
    for stage, identifiers in (("continuations", [p["prefix_id"] for p in all_prefixes]), ("reliability", ids)):
        if any(not store.complete(f"{stage}/shard_{identifier}.parquet") for identifier in identifiers):
            raise ValueError(f"Resume {stage} before finalizing labels")
    cont = chain(store.shards("continuations"), store.shards("reliability"))
    primary, reliability = construct(config, all_prefixes, cont, ids)
    store.parquet("labels.parquet", primary)
    for split in ("train", "validation", "test"):
        store.parquet(f"labels/{split}.parquet", [row for row in primary if row["split"] == split])
    if ids:
        store.parquet("reliability_labels.parquet", reliability)
    return primary


def prerequisites(config, store, action):
    if config.profile == "smoke":
        if action in ("rollouts", "prefixes", "continuations"):
            require(store, 0, 1)
        if action in ("prefixes", "continuations"):
            require(store, 2)
        if action == "continuations":
            require(store, 3)
    else:
        require(store, 0, 1, 2, 3, 4)
        if config.calibration_levels is not None and action in {"prefixes", "continuations"}:
            comparison = store.read("calibration_comparison.json")
            if comparison["selected_run"] != store.run_id:
                raise ValueError("The continuation check uses the selected calibration arm")
        if config.profile == "full":
            approval = store.read("full_approval.json")
            if not approval.get("approved") or not approval.get("pilot_run"):
                raise ValueError("A reviewed pilot and explicit full-run approval are required")
            require(store, 5)
    if config.relative_checkpoints:
        require(store, 3)


class Budget:
    def __init__(self, max_gpu_hours, max_generated_tokens, concurrency, previous):
        if max_gpu_hours <= 0 or max_generated_tokens < 0:
            raise ValueError("GPU-hour limit must be positive and token limit nonnegative")
        previous_seconds = sum(r["wall_seconds"] for r in previous)
        self.seconds = max_gpu_hours * 3600 - previous_seconds
        self.tokens = max_generated_tokens - sum(r.get("budget_charge_generated_tokens", r["generated_tokens"]) for r in previous)
        self.concurrency = concurrency
        self.started = monotonic()

    def remaining(self):
        # Charge the configured parallelism for elapsed orchestration time as an upper bound.
        return self.seconds / self.concurrency - (monotonic() - self.started)

    def spawn(self, fn, *args):
        if self.remaining() <= 0:
            raise TimeoutError("Configured GPU-hour limit exhausted")
        return fn.spawn(*args)

    def result(self, call):
        from modal.exception import ConnectionError

        for attempt in range(3):
            try:
                return call.get(timeout=max(0.01, self.remaining()))
            except ConnectionError:
                if attempt == 2 or self.remaining() <= 0:
                    raise


def dispatch(action, config, store, student, budget):
    work = jobs(action, config, store)
    todo = [(identifier, payload, bound) for identifier, payload, bound in work
            if not all(store.complete(path) for path in paths_for(action, identifier))]
    if todo and budget.tokens < min(bound for _, _, bound in todo):
        raise RuntimeError(f"Configured token limit cannot cover one {action} shard")
    print({**summarize_budget(action, todo), "skipped": len(work) - len(todo)}, flush=True)
    pending, reserved, next_job = {}, 0, 0
    with ThreadPoolExecutor(max_workers=budget.concurrency) as pool:
        try:
            while next_job < len(todo) or pending:
                while next_job < len(todo) and len(pending) < budget.concurrency:
                    identifier, payload, bound = todo[next_job]
                    if reserved + bound > budget.tokens:
                        break
                    call = budget.spawn(student.shard, store.run_id, action, identifier, payload)
                    pending[pool.submit(budget.result, call)] = identifier, call, bound
                    reserved += bound
                    next_job += 1
                if not pending:
                    raise RuntimeError(f"Configured token limit exhausted during {action}")
                done, _ = wait(pending, timeout=max(0.01, budget.remaining()), return_when=FIRST_COMPLETED)
                if not done:
                    raise TimeoutError(f"Configured GPU-hour limit exhausted during {action}")
                for future in done:
                    shards, metrics = future.result()
                    for path, data in shards.items():
                        receive(store, path, data)
                    _, _, bound = pending.pop(future)
                    reserved -= bound
                    budget.tokens -= metrics.get("budget_charge_generated_tokens", metrics["generated_tokens"])
        except BaseException as exc:
            failure = store.root / "failures" / f"{action}_{time_ns()}.json"
            unresolved = list(pending.values())
            atomic_json(failure, dict(stage=action, error=type(exc).__name__, pending=[i for i, _, _ in unresolved],
                                      call_ids=[call.object_id for _, call, _ in unresolved]))
            for _, call, _ in unresolved:
                call.cancel()
            raise
    if action == "prefixes":
        rows = list(store.shards(action))
        store.parquet("prefix_index.parquet", rows)


def g0(config, store, student, volume, restart, budget, app_id):
    verify_dataset(config, store)
    live = budget.result(budget.spawn(student.gpu_smoke, store.run_id))
    persisted = budget.result(budget.spawn(restart, config.model_dump_json(), store.run_id))
    download(volume, store, "gpu_infrastructure.json")
    local = packages(["lrr", "modal", "datasets", "math-verify", "pyarrow"])
    package_match = all(live["packages"].get(key) == local[key] for key in ("modal", "datasets", "math-verify"))
    lock_path = Path("uv.lock")
    versions = {(p["name"], p["version"]) for p in tomllib.loads(lock_path.read_text())["package"]}
    lock_match = all((name, value) in versions for name, value in live["packages"].items())
    logs = subprocess.run([sys.executable, "-m", "modal", "app", "logs", app_id, "--tail", "500"],
                          capture_output=True, text=True, timeout=30)
    credentials_found = bool(re.search(CREDENTIAL_PATTERN, logs.stdout + logs.stderr))
    log_check = dict(app_id=app_id, log_cli_exit=logs.returncode, lines=len(logs.stdout.splitlines()),
                     credential_pattern_found=credentials_found)
    return write_gate(store, 0, {
        "python": (sys.version_info[:2] == (3, 11), "3.11", sys.version.split()[0]),
        "installed_locked_stack": (package_match and lock_match, {"local": local, "lock_sha256": file_digest(lock_path)},
                                   live["packages"]),
        "authenticated_modal_execution": (True, "Authenticated CUDA and fresh cache-reader calls", live["gpu"]),
        "hugging_face_dataset_access": (store.complete("dataset_manifest.json"), config.dataset_revision,
                                        store.read("dataset_manifest.json")["revision"]),
        "cuda": (live["cuda"] and "A100" in live["gpu"] and live["gpu_bytes"] > 75 * 10**9,
                 "CUDA on A100-80GB", live["gpu"]),
        "volume_persistence": (all(persisted[key] for key in ("volume_read", "weights_cached", "exact_revision")),
                               "Committed marker and model weights visible in a fresh container", persisted),
        "runtime_log_credentials": (logs.returncode == 0 and not credentials_found,
                                    "Modal logs contain no recognized HF or Modal credentials", log_check),
    }, artifacts=["dataset_manifest.json", "gpu_infrastructure.json"], resource=live)


def g2(config, store, student, budget):
    rows = list(store.shards("rollouts"))
    problems = {p["problem_id"]: p for p in selection(config, store)}
    validation_tokens = 4 * (config.max_new_tokens if config.capped else 48)
    if budget.tokens < validation_tokens:
        raise RuntimeError("Token limit cannot cover the rollout validation samples")
    budget.tokens -= validation_tokens
    sample = budget.result(budget.spawn(student.rollout_smoke, next(iter(problems.values()))))
    ids = {r["rollout_id"] for r in rows}
    seeds = {r["seed"] for r in rows}
    prompt_counts = {pid: len({tuple(r["prompt_token_ids"]) for r in rows if r["problem_id"] == pid}) for pid in problems}
    generation_counts = {pid: len({tuple(r["generated_token_ids"]) for r in rows if r["problem_id"] == pid})
                         for pid in problems}
    prompts_only_problem = sample["prompt"] == (
        "<|im_start|>user\n" + config.prompt.format(problem=next(iter(problems.values()))["problem"])
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    checks = {
        "count": (len(rows) == len(ids) == len(seeds) == 20, 20, [len(rows), len(ids), len(seeds)]),
        "training_only": (all(r["split"] == "train" and r["problem_id"] in problems for r in rows), "5 train problems", len(problems)),
        "deterministic_rollout_identity": (
            all(all(r[key] == value for key, value in rollout_request(config, problems[r["problem_id"]], r["rollout_index"]).items())
                for r in rows), "matched seeds and IDs", len(ids)),
        "one_prompt_per_group": (set(prompt_counts.values()) == {1}, 1, prompt_counts),
        "prompt_only_problem": (prompts_only_problem, "Native chat template with problem sentence only", sample["prompt"]),
        "generation_smoke": (sample["seed_reproducible"] and sample["finish_reasons"],
                             "Same seed reproducible; EOS and length validated", sample),
        "sampling_variation": (any(count > 1 for count in generation_counts.values()),
                               "Distinct token sequences under at least one shared smoke prompt", generation_counts),
        "no_missing_grades": (not any(r["verification_status"] in MISSING for r in rows), 0,
                              dict(Counter(r["verification_status"] for r in rows))),
    }
    if config.capped:
        checks["capped_sampling"] = capped_samples(config, rows)
    return write_gate(store, 2, checks, artifacts=["rollouts"])


def capped_samples(config, rows, offsets=None):
    counts = Counter()
    for row in rows:
        offset = offsets[row["prefix_id"]] if offsets is not None else 0
        thought, answer = row["thinking_token_count"], row["answer_token_count"]
        valid = (0 < thought <= config.thinking_tokens - offset and 0 <= answer <= config.answer_tokens
                 and len(row["generated_token_ids"]) == row["generated_token_count"] == thought + answer
                 and (not row["answer_forced"] or (offset + thought == config.thinking_tokens
                        and row["injected_token_ids"] and "</think>" in row["generated_text"])))
        counts["valid"] += bool(valid)
        counts["forced"] += row["answer_forced"]
        counts["boxed_answers"] += row["verification_status"] in {"CORRECT", "INCORRECT"}
    return (counts["valid"] == len(rows) and counts["forced"] > 0 and counts["boxed_answers"] > 0,
            "All samples respect both caps, with a forced transition and a gradeable boxed answer", dict(counts))


def g3(config, store, student, budget):
    rows = candidates(store)
    original = {r["rollout_id"]: r for r in store.shards("rollouts")}
    arch = store.read("gpu_infrastructure.json")["architecture"]
    expected = [arch["layers"], arch["hidden_size"]]
    requests = []
    for p in rows:
        r = original[p["rollout_id"]]
        short = exact_tokens(r, p["generated_prefix_length"])
        long = exact_tokens(r, p["generated_prefix_length"] + 1)
        requests.append((short, long))
    samples = budget.result(budget.spawn(student.activation_smoke, requests[:3])) if len(requests) >= 3 else []
    index_ok = all(digest(short) == p["prefix_token_hash"] and len(short) == p["input_token_length"]
                   for p, (short, _) in zip(rows, requests, strict=True))
    shape_ok = []
    for p in rows:
        arr = np.load(store.root / p["activation_shard"], mmap_mode="r", allow_pickle=False)
        shape_ok.append(list(arr.shape[1:]) == expected and arr.dtype == np.float16
                        and bool(np.isfinite(arr[p["activation_row_index"]]).all()))
    sample_ok = len(samples) >= 3 and all(
        r["shape"] == expected and r["dtype"] == "torch.bfloat16"
        and r["position"] == r["short_length"] - 1 and r["finite"]
        and r["trace_logits_unchanged"] and r["hook_logits_unchanged"]
        and all(validated(r[field]) for field in ("hooks", "causal", "storage")) for r in samples
    )
    return write_gate(store, 3, {
        "exact_prefix_tokens": (bool(rows) and index_ok, "Every eligible prefix exactly matches stored token slice", len(rows)),
        "activation_shards": (bool(shape_ok) and all(shape_ok), {"shape": expected, "dtype": "float16", "finite": True}, sum(shape_ok)),
        "bf16_native_causality_logits_and_storage": (sample_ok, {"examples": 3, "min_cosine": MIN_COSINE,
                                                               "max_relative_error": MAX_REL_ERROR}, samples),
    }, artifacts=["prefix_index.parquet", "prefixes", "residuals"])


def g4(config, store, labels):
    fixture = label_fixture()
    continuations = list(store.shards("continuations"))
    counts = dict(Counter(r["outcome_category"] or "missing" for r in continuations))
    wrong = {r["rollout_id"] for r in store.shards("rollouts") if r["reward"] == 0}
    exclusive = all(not r["same_answer"] or r["reward"] != 1
                    for r in continuations if r["rollout_id"] in wrong)
    checks = {
        "fixture_verified": (fixture["recoverability"] == 0.375 and fixture["prefix_consistency"] == 0.5,
                             {"recoverability": 0.375, "prefix_consistency": 0.5}, fixture),
        "real_continuation_and_label_integrity": (bool(labels) and all(r["complete_recovery"] for r in labels)
                                                   and exclusive and not any(r["comparison_error"] for r in continuations),
                                                   {"K": config.continuations, "verified_partition": True},
                                                   {"prefixes": len(labels), "categories": counts}),
    }
    if config.capped:
        offsets = {p["prefix_id"]: p["generated_prefix_length"] for p in candidates(store)}
        checks["capped_continuations"] = capped_samples(config, continuations, offsets)
    return write_gate(store, 4, checks, artifacts=["prefix_index.parquet", "continuations", "labels.parquet"])


def verify_smoke(config, store, student, volume, restart, budget, app_id):
    if config.profile != "smoke":
        raise ValueError("Use the smoke config for G0–G4")
    active = 1
    try:
        if not store.complete("dataset_manifest.json"):
            prepare(config, store)
        if not store.complete(gate_path(1)) or store.read(gate_path(1))["status"] != "PASS":
            verify_dataset(config, store)
        require(store, 1)
        active = 0
        if not store.complete(gate_path(0)) or store.read(gate_path(0))["status"] != "PASS":
            g0(config, store, student, volume, restart, budget, app_id)
        require(store, 0)
        store.json("model_architecture.json", store.read("gpu_infrastructure.json")["architecture"])
        active = 2
        dispatch("rollouts", config, store, student, budget)
        if not store.complete(gate_path(2)) or store.read(gate_path(2))["status"] != "PASS":
            g2(config, store, student, budget)
        require(store, 2)
        active = 3
        select_cohort(config, store)
        dispatch("prefixes", config, store, student, budget)
        if not store.complete(gate_path(3)) or store.read(gate_path(3))["status"] != "PASS":
            g3(config, store, student, budget)
        require(store, 3)
        active = 4
        dispatch("continuations", config, store, student, budget)
        g4(config, store, label(config, store))
        require(store, 4)
    except Exception as exc:
        if not store.complete(gate_path(active)):
            state = "BLOCKED" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "FAIL"
            write_gate(store, active, {"execution": (False, "Smoke stage completes", type(exc).__name__)},
                       status=state, resource={"app_id": app_id})
        raise


def run_gpu(action, config_path, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume,
            student_class=None, volume=None, restart=None, app_id=None):
    config = Config.load(config_path)
    store = Store(root_path(), config, run_id)
    if max_concurrency > config.max_concurrency or max_concurrency < 1:
        raise ValueError("Requested concurrency exceeds the profile limit")
    if dry_run:
        if action == "smoke":
            print({"profile": config.profile, "problems": 5, "checkpoints": config.fixed_checkpoints,
                   "continuations": config.continuations, "max_gpu_hours": max_gpu_hours,
                   "max_generated_tokens": max_generated_tokens})
        else:
            print(summarize_budget(action, jobs(action, config, store)))
        return
    lock_path = store.root / ".run.lock"
    with lock_path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = [store.read(p.relative_to(store.root).as_posix())
                    for p in store.root.glob("telemetry/*/*.json") if not p.name.endswith(".meta.json")]
        budget = Budget(max_gpu_hours, max_generated_tokens, max_concurrency, previous)
        if action == "prefixes":
            budget.tokens = 0
        student = student_class(config_json=config.model_dump_json())
        if action == "smoke":
            verify_smoke(config, store, student, volume, restart, budget, app_id)
        else:
            prerequisites(config, store, action)
            if config.profile == "full":
                approval = store.read("full_approval.json")
                if max_gpu_hours > approval["max_gpu_hours"] or max_generated_tokens > approval["max_generated_tokens"]:
                    raise ValueError("Requested limits exceed the approved full-run budget")
            dispatch(action, config, store, student, budget)
            if action == "continuations" and config.profile != "smoke":
                if config.calibration_levels is None:
                    dispatch("reliability", config, store, student, budget)
                if config.profile == "full":
                    dispatch("allocation_rollouts", config, store, student, budget)
        peak = local_peak_bytes()
        local_record = f"orchestration/{action}.json"
        peak = max(peak, store.read(local_record)["local_peak_bytes"]) if store.complete(local_record) else peak
        store.json(local_record, {"local_peak_bytes": peak, "modal_app_id": app_id,
                                 "billing_tag": digest(run_id)[:32]}, replace=True)
        upload_local(volume, store)
        print({"run_id": run_id, "local_peak_bytes": peak}, flush=True)
