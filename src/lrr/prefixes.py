import math

from .storage import digest


def exact_tokens(rollout, checkpoint):
    if not 0 < checkpoint <= len(rollout["generated_token_ids"]):
        raise ValueError("Checkpoint outside generated trajectory")
    return rollout["prompt_token_ids"] + rollout["generated_token_ids"][:checkpoint]


def prefixes(config, rollout, cohort):
    generated = rollout["generated_token_ids"]
    boundaries = [("fixed", n, n) for n in config.fixed_checkpoints]
    if config.relative_checkpoints:
        boundaries += [("relative", p, math.floor(p * len(generated))) for p in (0.25, 0.5, 0.75)]
    for kind, value, count in boundaries:
        status = "eligible"
        if not 0 < count < len(generated):
            status = "unavailable_length"
        elif rollout["final_start"] is not None and count >= rollout["final_start"]:
            status = "after_reasoning"
        prefix_id = digest([rollout["rollout_id"], kind, value])
        tokens = exact_tokens(rollout, count) if status == "eligible" else None
        yield dict(prefix_id=prefix_id, problem_id=rollout["problem_id"], rollout_id=rollout["rollout_id"],
                   split=rollout["split"], cohort=cohort, checkpoint_type=kind, checkpoint_value=float(value),
                   generated_prefix_length=count, input_token_length=len(tokens) if tokens else None,
                   prefix_token_hash=digest(tokens) if tokens else None,
                   remaining_generation_budget=config.max_new_tokens - count if tokens else None,
                   activation_shard=None, activation_row_index=None, eligibility_status=status)
