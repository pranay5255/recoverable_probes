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
