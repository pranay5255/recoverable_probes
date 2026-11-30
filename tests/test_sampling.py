from pathlib import Path

from lrr.config import Config
from lrr.continuations import continuation_request
from lrr.generation import rollout_request


def test_seed_namespaces_are_reproducible_and_unique():
    cfg = Config.load(Path("configs/pilot.yaml"))
    problem = {"problem_id": "a"}
    originals = [rollout_request(cfg, problem, i) for i in range(4)]
    prefix = dict(problem_id="a", rollout_id=originals[0]["rollout_id"], prefix_id="p")
    requests = [continuation_request(cfg, prefix, i) for i in range(32)]
    assert requests == [continuation_request(cfg, prefix, i) for i in range(32)]
    assert len({r["seed"] for r in requests + originals}) == 36
    assert len({r["continuation_id"] for r in requests}) == 32


def test_batched_sampler_reproducible_and_independent():
    from types import SimpleNamespace

    import pytest

    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from lrr.generation import batched_generate

    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = Config.load(Path("configs/smoke.yaml"))
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, num_hidden_layers=2, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, eos_token_id=31, bos_token_id=0
    )).eval()
    tokenizer = SimpleNamespace(pad_token_id=31)

    def sample(seeds):
        return [row[:2] for row in batched_generate(model, tokenizer, [1, 2, 3], 8, seeds, config.sampling)]

    first = sample([42, 43])
    assert first == sample([42, 43])
    assert first[0] == sample([42, 44])[0]
    assert first[0] != first[1]
    assert all(0 < len(tokens) <= 8 for tokens, _ in first)
