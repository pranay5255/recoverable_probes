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
            return {self.object_id: b"receipt"}, {"generated_tokens": 3}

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
    assert budget.tokens == 41
