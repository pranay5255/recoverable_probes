from collections import defaultdict

import numpy as np


def replay(predictions, continuations, seed, token_budget=None, fresh_rollouts=None, overhead=None):
    if not predictions:
        return []
    indexed = defaultdict(list)
    for row in continuations:
        if row["reward"] is not None:
            indexed[row["prefix_id"]].append(row)
    for group in indexed.values():
        group.sort(key=lambda row: row["continuation_index"])
    rows = [r for r in predictions if r["prefix_id"] in indexed]
    rows.sort(key=lambda row: row["prefix_id"])
    rng = np.random.default_rng(seed)
    policies = {
        "random": rng.random(len(rows)),
        "entropy": [-r["entropy_last"] for r in rows],
        "self_certainty": [r["certainty_mean"] for r in rows],
        "behavioral": [r["B6"] for r in rows],
        "activation": [r["P1"] for r in rows],
        "behavioral_activation": [r["P3"] for r in rows],
    }
    feed = {name: [item for i in np.argsort(-np.asarray(scores), kind="stable")
                   for item in indexed[rows[i]["prefix_id"]]] for name, scores in policies.items()}
    if fresh_rollouts:
        pool = sorted((r for r in fresh_rollouts if r["reward"] is not None),
                      key=lambda r: (r["rollout_index"], r["problem_id"]))
        if pool:
            feed["independent_original_prompts"] = pool
    capacities = [sum(r["generated_token_count"] for r in pool) for pool in feed.values()]
    budget = min(capacities, default=0) // 4 if token_budget is None else token_budget
    if budget <= 0 or any(capacity < budget for capacity in capacities):
        return []
    results = []
    for name, pool in feed.items():
        remaining, successes, recovered = budget, 0, set()
        for row in pool:
            length = row["generated_token_count"]
            if length <= remaining and row["reward"] == 1:
                successes += 1
                recovered.add(row["problem_id"])
            remaining -= min(remaining, length)
            if remaining == 0:
                break
        results.append(dict(policy=name, budget=budget, actual_tokens=budget - remaining, successes=successes,
                            recovered_problems=len(recovered), successes_per_1000_tokens=1000 * successes / budget,
                            activation_overhead=(overhead or {}) if name in ("activation", "behavioral_activation") else {}))
    for row in results:
        row["improvement_over_random_per_1000_tokens"] = (
            row["successes_per_1000_tokens"] - results[0]["successes_per_1000_tokens"]
        )
    return results
