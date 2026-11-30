from collections import defaultdict

from .continuations import continuation_request


def aggregate(prefix, rows, k):
    observations = sorted((r for r in rows if r["continuation_index"] < k), key=lambda r: r["continuation_index"])
    indices = [r["continuation_index"] for r in observations]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate continuation index")
    recovery = [r["reward"] for r in observations]
    consistency = [None if r["same_answer"] is None else int(r["same_answer"]) for r in observations]
    n_recovery = sum(v is not None for v in recovery)
    n_consistency = sum(v is not None for v in consistency)
    successes = sum(v for v in recovery if v is not None)
    reproductions = sum(v for v in consistency if v is not None)
    return dict(prefix_id=prefix["prefix_id"], problem_id=prefix["problem_id"], split=prefix["split"],
                k=k, received=len(indices), recovery_n=n_recovery, recovery_s=successes,
                consistency_n=n_consistency, consistency_s=reproductions,
                recoverability=successes / n_recovery if n_recovery else None,
                prefix_consistency=reproductions / n_consistency if n_consistency else None,
                complete_recovery=indices == list(range(k)) and n_recovery == k,
                complete_consistency=indices == list(range(k)) and n_consistency == k,
                recovery_outcomes=recovery, consistency_outcomes=consistency,
                outcome_categories=[r["outcome_category"] for r in observations])


def construct(config, prefixes, continuations, reliability_ids=()):
    indexed = defaultdict(list)
    by_id = {p["prefix_id"]: p for p in prefixes}
    seeds = set()
    for row in continuations:
        p = by_id[row["prefix_id"]]
        index = row["continuation_index"]
        bound = 32 if p["prefix_id"] in reliability_ids else config.continuations
        expected = continuation_request(config, p, index)
        if (not 0 <= index < bound or row["seed"] in seeds or row["sample_source"] != "regenerated"
                or any(row[key] != value for key, value in expected.items())
                or row["input_token_hash"] != p["prefix_token_hash"]
                or row["input_token_length"] != p["input_token_length"]
                or row["generated_token_count"] != len(row["generated_token_ids"])
                or not 0 < row["generated_token_count"] <= p["remaining_generation_budget"]):
            raise ValueError(f"Invalid continuation {row['continuation_id']}")
        seeds.add(row["seed"])
        indexed[row["prefix_id"]].append({key: row[key] for key in
                                         ("continuation_index", "reward", "same_answer", "outcome_category")})
    rows = [aggregate(p, indexed[p["prefix_id"]], config.continuations) for p in prefixes]
    reliability = [aggregate(by_id[pid], indexed[pid], 32) for pid in sorted(reliability_ids)]
    return rows, reliability
