from math_verify.errors import TimeoutException

from .generation import decode, generate
from .prefixes import exact_tokens
from .storage import digest, seed
from .verifier import equivalent, grade


def continuation_request(config, prefix, index):
    identity = [prefix["problem_id"], prefix["rollout_id"], prefix["prefix_id"], index]
    return dict(continuation_id=digest(identity), seed=seed(config.seed, "continuation", *identity))


def regenerate(config, run_id, model, tokenizer, prefix, rollout, problem, index, *, generated=None):
    count = prefix["generated_prefix_length"]
    tokens = exact_tokens(rollout, count)
    if digest(tokens) != prefix["prefix_token_hash"]:
        raise ValueError("Continuation input does not match prefix hash")
    request = continuation_request(config, prefix, index)
    suffix, finish, duration = generated or generate(model, tokenizer, tokens, prefix["remaining_generation_budget"],
                                                     request["seed"], config.sampling)
    output = decode(tokenizer, rollout["generated_token_ids"][:count] + suffix)
    result = grade(output, problem["answer"], finish)
    same, comparison_error = None, None
    if result["reward"] is not None and rollout["extracted_answer"]:
        try:
            same = bool(result["extracted_answer"] and equivalent(rollout["extracted_answer"], result["extracted_answer"]))
        except (Exception, TimeoutException) as exc:
            comparison_error = type(exc).__name__
    if rollout["reward"] == 0 and same and result["reward"] == 1:
        comparison_error = "Correct continuation also matches original wrong answer"
        same = None
    category = None
    if result["reward"] == 1:
        category = "correct"
    elif result["reward"] == 0 and not result["extracted_answer"]:
        category = "no_valid_answer"
    elif result["reward"] == 0 and same is not None:
        category = "same_incorrect" if same else "different_incorrect"
    return dict(run_id=run_id, prefix_id=prefix["prefix_id"], problem_id=prefix["problem_id"], split=prefix["split"],
                rollout_id=prefix["rollout_id"], **request, continuation_index=index,
                input_token_hash=digest(tokens), input_token_length=len(tokens), generated_token_ids=suffix,
                generated_token_count=len(suffix), generated_text=output, finish_reason=finish,
                generation_duration=duration, same_answer=same, comparison_error=comparison_error,
                outcome_category=category, sample_source="regenerated", **result)
