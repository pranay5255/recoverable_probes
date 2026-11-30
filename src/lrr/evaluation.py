from collections import defaultdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import bootstrap
from .allocation import replay
from .gates import gate_path, write_gate
from .metrics import curves, metrics, score
from .pilot import records
from .probes import TARGETS, analysis_sources, arrays, features, joined, predict
from .storage import digest, file_digest
from .telemetry import local_peak_bytes
from .verifier import MISSING


def key_for(item, variant):
    layer = item["layer"] if variant in {"B5", "B7", "P1", "P2", "P3"} else "base"
    return f'{item["target"]}_{item["checkpoint_type"]}_{item["checkpoint"]:g}_{variant}_{layer}'


def matching(rows, item):
    return [r for r in rows if r["checkpoint_type"] == item["checkpoint_type"]
            and r["checkpoint_value"] == item["checkpoint"] and r[TARGETS[item["target"]][2]]]


def reliability_data(store):
    if not store.complete("reliability_labels.parquet"):
        return []
    normal = {row["prefix_id"]: row for row in store.read("labels.parquet")}
    rows = []
    for extended in store.read("reliability_labels.parquet"):
        initial = normal[extended["prefix_id"]]
        rows.append(dict(prefix_id=extended["prefix_id"], problem_id=extended["problem_id"], split=extended["split"],
                         recovery_8=initial["recoverability"], recovery_32=extended["recoverability"],
                         consistency_8=initial["prefix_consistency"], consistency_32=extended["prefix_consistency"],
                         complete=all(row[key] for row in (extended, initial)
                                      for key in ("complete_recovery", "complete_consistency"))))
    return rows


def interval(comparison, group, metric):
    return comparison.get("bootstrap", {}).get(group, {}).get(metric, {}).get("interval")


def decide(thresholds, support, recovery, consistency, controls, controls_valid, prerequisites_valid):
    if not prerequisites_valid or not support["adequate"] or not controls_valid:
        return "INCONCLUSIVE"
    selected, baseline = recovery["probe"], recovery["baseline"]
    pct_gain = (baseline["log_loss"] - selected["log_loss"]) / baseline["log_loss"]
    loss_ci = interval(recovery, "paired_delta", "relative_log_loss")
    ranking_ci = interval(recovery, "paired_delta", "ranking")
    if not loss_ci or not ranking_ci:
        return "INCONCLUSIVE"
    rank = selected["ranking"]
    rank_delta = rank - baseline["ranking"]
    if (selected["auroc"] >= thresholds["auroc"] and pct_gain >= thresholds["relative_log_loss"]
            and loss_ci[0] > 0 and rank >= thresholds["ranking"] and rank_delta >= thresholds["ranking_delta"]
            and ranking_ci[0] > 0):
        return "GO"
    consistent_ci = interval(consistency, "paired_delta", "relative_log_loss")
    if (consistent_ci and consistent_ci[0] > 0
            and (consistency["probe"]["auroc"] or 0) >= thresholds["auroc"] and loss_ci[1] < thresholds["relative_log_loss"]):
        return "PIVOT"
    control_aucs = [row["auroc"] for row in controls if row["auroc"] is not None]
    if (loss_ci[1] < thresholds["relative_log_loss"] and ranking_ci[1] < thresholds["ranking_delta"]
            and control_aucs and selected["auroc"] <= max(control_aucs)):
        return "NO-GO"
    if pct_gain > 0 and (loss_ci[0] > 0 or pct_gain >= thresholds["relative_log_loss"]):
        return "CONDITIONAL GO"
    return "INCONCLUSIVE"


def comparison(config, rows, target, probe, baseline):
    s, n = arrays(rows, target)
    result = {"probe": metrics(rows, s, n, probe)["continuation_weighted"],
              "baseline": metrics(rows, s, n, baseline)["continuation_weighted"]}
    result["bootstrap"] = bootstrap.paired(rows, s, n, probe, baseline, seed=config.seed,
                                           iterations=config.bootstrap_iterations)
    return result


@threadpool_limits.wrap(limits=2)
def evaluate(config, store):
    if config.profile != "full":
        raise ValueError("Held-out evaluation requires the full profile and a frozen manifest")
    if store.complete("evaluation.json"):
        return store.read("evaluation.json")
    manifest = store.read("analysis_manifest.json")
    split = store.read("splits.json")
    if (manifest["config_hash"] != store.config_hash or manifest["dataset_split_sha256"] != digest(split)
            or manifest["lock_sha256"] != file_digest(Path("uv.lock")) or manifest["analysis_sources"] != analysis_sources()):
        raise ValueError("Frozen manifest does not match the current run")
    if any(set(v) & set(split["test"]) for v in manifest["dev_problem_ids"].values()):
        raise ValueError("Held-out problems were accessed during development")
    for name, expected in manifest["model_artifacts"].items():
        if not store.complete(name) or file_digest(store.root / name) != expected:
            raise ValueError(f"Frozen model changed: {name}")

    test = joined(store, ("test",))
    if any(r["split"] != "test" or r["problem_id"] not in set(split["test"]) for r in test):
        raise ValueError("Held-out artifact contains a development prefix")
    primary = [r for r in test if r["cohort"] == "primary"]
    models = manifest["models"]
    outputs, predictions, focus, comparisons, negative, curve_data = [], [], {}, {}, [], []
    result_path = "evaluation.json"
    model_seconds = 0.0

    def apply(item, subset, variant=None, random_seed=None, path=None):
        nonlocal model_seconds
        if not subset:
            return np.empty(0)
        x, _ = features(store, subset, item["layer"], variant or item["variant"], random_seed=random_seed)
        probe = joblib.load(store.root / (path or item["path"]))
        start = perf_counter()
        values = predict(probe, x)
        model_seconds += perf_counter() - start
        return values

    for key, item in models.items():
        for cohort, cohort_rows in (("primary", primary), ("all_incorrect", test)):
            chosen = manifest["selection"][item["target"]].get(item["variant"]) == key
            if cohort == "all_incorrect" and not chosen:
                continue
            rows = matching(cohort_rows, item)
            if not rows:
                continue
            s, n = arrays(rows, item["target"])
            p = apply(item, rows)
            values = metrics(rows, s, n, p)
            outputs.append(dict(key=key, cohort=cohort, chosen=chosen, target=item["target"], variant=item["variant"],
                                checkpoint_type=item["checkpoint_type"], checkpoint=item["checkpoint"],
                                layer=item["layer"], **values))
            predictions.extend(dict(key=key, cohort=cohort, target=item["target"], prefix_id=row["prefix_id"],
                                    problem_id=row["problem_id"], successes=int(successes), observations=int(counts),
                                    probability=float(prob)) for row, successes, counts, prob in zip(rows, s, n, p, strict=True))
            if chosen and cohort == "primary":
                for curve, points in curves(s, n, p).items():
                    curve_data.extend({"key": key, "target": item["target"], "variant": item["variant"],
                                       "curve": curve, **point} for point in points)

    for target, choices in manifest["selection"].items():
        if "P3" not in choices:
            continue
        item = models[choices["P3"]]
        rows = matching(primary, item)
        matched = models.get(key_for(item, "B7"))
        if not rows or matched is None:
            continue
        s, n = arrays(rows, target)
        probe, baseline = apply(item, rows), apply(matched, rows)
        result = comparison(config, rows, target, probe, baseline)
        result.update(probe_key=choices["P3"], baseline_key=key_for(item, "B7"))
        comparisons[target] = result
        focus[target] = (rows, item, probe)
        for control in manifest["controls"]:
            if control["target"] != target:
                continue
            variant = "P1" if control["kind"] == "random_features" else "P3"
            p = apply(item, rows, variant, control.get("test_seed"), control["path"])
            negative.append(dict(key=control["key"], target=target, kind=control["kind"], **score(s, n, p)))

    thresholds = manifest["decision_thresholds"]
    recovery, consistency = (comparisons.get(target, {}) for target in TARGETS)
    recovery_controls = [r for r in negative if r["target"] == "recovery"]
    perm = [r["auroc"] for r in recovery_controls if r["kind"] == "permutation" and r["auroc"] is not None]
    random = [r["auroc"] for r in recovery_controls if r["kind"] == "random_features" and r["auroc"] is not None]
    controls_valid = (len(perm) >= 20 and len(random) == 1
                      and thresholds["permutation_median_range"][0] <= np.median(perm) <= thresholds["permutation_median_range"][1]
                      and thresholds["random_range"][0] <= random[0] <= thresholds["random_range"][1])
    groups = store.read("groups.parquet")
    heldout_failed = sum(r["split"] == "test" and r["all_failed"] for r in groups)
    support = dict(heldout_all_failed=heldout_failed, positive_problems=0, negative_problems=0,
                   ranking_problems=0, ranking_pairs=0, valid_bootstrap=0, adequate=False)
    allocation, cross_target, qualitative = [], {}, []
    if recovery:
        rows, item, p = focus["recovery"]
        s, n = arrays(rows, "recovery")
        m = metrics(rows, s, n, p)
        support.update(positive_problems=len({r["problem_id"] for r in rows if r["recovery_s"] > 0}),
                       negative_problems=len({r["problem_id"] for r in rows if r["recovery_s"] < r["recovery_n"]}),
                       ranking_problems=m["ranking_problems"], ranking_pairs=m["ranking_pairs"],
                       valid_bootstrap=recovery["bootstrap"]["paired_delta"]["relative_log_loss"]["valid_iterations"])
        support["adequate"] = (
            heldout_failed >= thresholds["min_problems"] and support["positive_problems"] >= thresholds["min_outcome_problems"]
            and support["negative_problems"] >= thresholds["min_outcome_problems"]
            and support["ranking_problems"] >= thresholds["min_ranking_problems"]
            and support["ranking_pairs"] >= thresholds["min_ranking_pairs"]
            and support["valid_bootstrap"] >= manifest["bootstrap_iterations"] * thresholds["min_bootstrap_fraction"]
            and interval(recovery, "paired_delta", "ranking") is not None
        )
        b6 = apply(models[key_for(item, "B6")], rows)
        p1 = apply(models[key_for(item, "P1")], rows)
        baseline = apply(models[key_for(item, "B7")], rows)
        recovery["matched_b6"] = comparison(config, rows, "recovery", p, b6)
        baseline_choices = [models[key_for(item, f"B{i}")] for i in range(8)]
        strongest = min(baseline_choices, key=lambda model: model["validation_log_loss"])
        recovery["strongest_relevant_baseline"] = strongest["variant"]
        if strongest["variant"] not in {"B6", "B7"}:
            recovery["matched_strongest"] = comparison(config, rows, "recovery", p, apply(strongest, rows))
        cons_item = {**item, "target": "consistency"}
        cons_model = models.get(key_for(cons_item, "P3"))
        cp = apply(cons_model, rows) if cons_model else None
        if cp is not None:
            cross_target["consistency_probe_on_recovery"] = metrics(rows, s, n, cp)
        adjustment = manifest.get("consistency_adjustment")
        if adjustment and cp is not None:
            adjusted_baseline, adjusted_probe = [
                predict(joblib.load(store.root / path), np.column_stack([raw, cp]))
                for raw, path in zip((baseline, p), adjustment["paths"], strict=True)
            ]
            cross_target["recovery_beyond_predicted_consistency"] = {
                "baseline": metrics(rows, s, n, adjusted_baseline)["continuation_weighted"],
                "activation": metrics(rows, s, n, adjusted_probe)["continuation_weighted"],
            }
        replay_rows = [{**r, **r["features"], "B6": float(b), "P1": float(a), "P3": float(pp)}
                       for r, b, a, pp in zip(rows, b6, p1, p, strict=True)]
        tokens = [{key: c[key] for key in ("prefix_id", "problem_id", "reward", "generated_token_count", "continuation_index")}
                  for c in store.shards("continuations") if c["split"] == "test"]
        fresh = list(store.shards("allocation_rollouts"))
        telemetry = [r for r in records(store) if r["stage"] == "prefixes"]
        overhead = dict(prefill_tokens=sum(r["prefill_tokens"] for r in telemetry),
                        extraction_wall_seconds=sum(r["wall_seconds"] for r in telemetry),
                        all_probe_prediction_seconds=model_seconds)
        allocation = replay(replay_rows, tokens, config.seed, fresh_rollouts=fresh, overhead=overhead)
        qualitative = [dict(prefix_id=r["prefix_id"], rollout_id=r["rollout_id"], problem_id=r["problem_id"],
                           recovery=r["recoverability"], consistency=r["prefix_consistency"],
                           outcomes=r["outcome_categories"], checkpoint=r["checkpoint_value"],
                           recovery_prediction=float(pp), consistency_prediction=float(cp[i]) if cp is not None else None,
                           entropy=r["features"]["entropy_last"], self_certainty=r["features"]["certainty_mean"],
                           baseline_prediction=float(baseline[i]))
                       for i, (r, pp) in enumerate(zip(rows, p, strict=True))]

    qualifications = all(store.complete(gate_path(n)) and store.read(gate_path(n))["status"] == "PASS" for n in range(7))
    unresolved = sum(r["verification_status"] in MISSING or bool(r.get("comparison_error"))
                     for stage in ("rollouts", "continuations") for r in store.shards(stage))
    decision = decide(thresholds, support, recovery, consistency, recovery_controls, bool(controls_valid),
                      qualifications and unresolved == 0)
    reliability_rows = reliability_data(store)
    store.parquet("predictions.parquet", predictions)
    store.parquet("metrics.parquet", outputs)
    store.parquet("curve_data.parquet", curve_data)
    store.parquet("qualitative_candidates.parquet", qualitative)
    store.parquet("reliability_comparison.parquet", reliability_rows)
    store.parquet("allocation.parquet", allocation)
    result = dict(decision=decision, support=support, comparisons=comparisons, negative_controls=negative,
                  controls_valid=bool(controls_valid), unresolved_grades=unresolved, cross_target=cross_target,
                  reliability=bootstrap.reliability(reliability_rows, config.seed, config.bootstrap_iterations),
                  allocation=allocation, local_peak_bytes=local_peak_bytes(), probe_prediction_seconds=model_seconds)
    store.json(result_path, result)
    write_gate(store, 7, {
        "heldout_support": (support["adequate"], thresholds, support),
        "data_integrity": (qualifications and unresolved == 0, "G0–G6 PASS with no unresolved grades",
                           {"qualified": qualifications, "unresolved": unresolved}),
        "negative_controls": (bool(controls_valid), "Permutation and random feature controls near chance",
                              {"permutations": len(perm), "median_auroc": float(np.median(perm)) if perm else None, "random": random}),
    }, artifacts=[result_path, "predictions.parquet", "metrics.parquet", "analysis_manifest.json"],
        status="PASS" if support["adequate"] and controls_valid and qualifications and unresolved == 0 else "INCONCLUSIVE")
    return result
