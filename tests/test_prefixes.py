from pathlib import Path

from lrr.config import Config
from lrr.prefixes import exact_tokens, prefixes
from lrr.storage import digest


def test_prefix_is_original_token_slice():
    config = Config.load(Path("configs/smoke.yaml"))
    rollout = dict(rollout_id="r1", problem_id="p", split="train", final_start=70,
                   prompt_token_ids=[90, 91], generated_token_ids=list(range(100)))
    a, b, c = list(prefixes(config, rollout, "primary"))
    for row, count in ((a, 32), (b, 64)):
        assert row["input_token_length"] == count + 2
        assert row["prefix_token_hash"] == digest([90, 91] + list(range(count)))
        assert row["remaining_generation_budget"] == config.max_new_tokens - count
        assert exact_tokens(rollout, count)[-1] == count - 1
    assert c["eligibility_status"] == "unavailable_length"
    rollout["final_start"] = 64
    assert list(prefixes(config, rollout, "primary"))[1]["eligibility_status"] == "after_reasoning"
