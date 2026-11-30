from typer.testing import CliRunner

from lrr.allocation import replay
from lrr.cli import app


def test_smoke_dry_run_no_remote(tmp_path, monkeypatch):
    monkeypatch.setenv("LRR_ARTIFACTS", str(tmp_path))
    result = CliRunner().invoke(app, ["smoke", "--config", "configs/smoke.yaml", "--run-id", "test", "--dry-run"])
    assert result.exit_code == 0
    assert "'problems': 5" in result.output


def test_replay_counts_partial_final_sample_as_tokens_only():
    predictions = [dict(prefix_id="a", B6=.3, P1=.6, P3=.7, entropy_last=1, certainty_mean=1)]
    responses = [dict(prefix_id="a", problem_id="p", continuation_index=i, reward=1,
                      generated_token_count=10) for i in range(2)]
    policies = replay(predictions, responses, 42, token_budget=15)
    assert len(policies) == 6
    assert all(r["successes"] == 1 and r["actual_tokens"] == 15 for r in policies)


def test_dispatch_refills_available_worker(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    from lrr import orchestration

    third_started = Event()
    received = []

    class Call:
        def __init__(self, name):
            self.object_id = name

        def get(self, timeout):
            if self.object_id == "slow":
                assert third_started.wait(min(timeout, 2))
            return {self.object_id: b"receipt"}, {"generated_tokens": 3, "budget_charge_generated_tokens": 4}

        def cancel(self):
            third_started.set()

    def spawn(run_id, stage, identifier, payload):
        if identifier == "third":
            third_started.set()
        return Call(identifier)

    planned = ["slow", "fast", "third"]
    monkeypatch.setattr(orchestration, "jobs", lambda action, config, store: [(name, None, 10) for name in planned])
    monkeypatch.setattr(orchestration, "receive", lambda store, rel, data: received.append(rel))
    store = SimpleNamespace(run_id="test", root=tmp_path, complete=lambda name: False)
    student = SimpleNamespace(shard=SimpleNamespace(spawn=spawn))
    budget = orchestration.Budget(1, 50, 2, [])
    orchestration.dispatch("rollouts", None, store, student, budget)
    assert received[0] == "fast"
    assert sorted(received) == sorted(planned)
    assert budget.tokens == 38


def test_budget_comparison_requires_matching_development_rollouts(tmp_path):
    from pathlib import Path

    import pytest

    from lrr.config import Config
    from lrr.pilot import budget_pairs, matched_cohort_counts
    from lrr.storage import Store

    short_config = Config.load(Path("configs/pilot.yaml"))
    long_config = Config.load(Path("configs/pilot-8192.yaml"))
    short, long = (Store(tmp_path, config, name) for name, config in (("short", short_config), ("long", long_config)))
    long.json("development_truncation_evidence.json", dict(source_run=short.run_id,
              source_config_hash=short.config_hash, earlier_budget=4096, comparison_budget=8192))
    rollout = dict(problem_id="problem", rollout_index=0, seed=42, split="train", prompt_token_ids=[1, 2],
                   verification_status="TRUNCATED", generated_token_count=3, generated_token_ids=[3, 4, 5])
    short.parquet("rollouts/shard_test.parquet", [rollout])
    longer = {**rollout, "verification_status": "INCORRECT", "generated_token_count": 4, "generated_token_ids": [3, 4, 5, 6]}
    pair, = budget_pairs(long_config, long, [longer])
    assert (pair["baseline_status"], pair["longer_status"]) == ("TRUNCATED", "INCORRECT")
    assert pair["baseline_tokens_reproduced"]
    assert matched_cohort_counts([pair], 1) == [
        dict(budget="earlier", matched_problems=1, all_failed_problems=1, primary_completed_incorrect=0),
        dict(budget="longer", matched_problems=1, all_failed_problems=1, primary_completed_incorrect=1),
    ]
    with pytest.raises(ValueError, match="unmatched development rollout"):
        budget_pairs(long_config, long, [{**longer, "seed": 43}])
