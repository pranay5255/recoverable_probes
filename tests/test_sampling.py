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


def test_cuda_oom_repeats_the_same_seeded_batch_once(monkeypatch):
    from types import SimpleNamespace

    import pytest

    torch = pytest.importorskip("torch")
    from lrr import generation

    calls = []
    stale_cache_dropped = []
    model = SimpleNamespace(device=torch.device("cuda"))

    def generate(*args):
        calls.append(args)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("controlled allocation failure")
        return [([24], "eos", 0.1)]

    monkeypatch.setattr(generation, "generate_group", generate)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: stale_cache_dropped.append(True))
    result, retries = generation.generate_group_with_retry(None, model, None, [1], 2, [42])
    assert retries == 1 and stale_cache_dropped == [True]
    assert calls[0] == calls[1]
    assert result == [([24], "eos", 0.1)]


def test_capped_continuation_deducts_prefix_and_seeds_answer_separately(monkeypatch):
    from types import SimpleNamespace

    from lrr import generation
    from lrr.storage import seed

    config = Config.load(Path("configs/calibration-1024.yaml"))
    prefix_tokens = [1, 2, 3]
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 17,
                                encode=lambda text, **kwargs: [22] if text == "\n\n\\boxed{" else [21, 17, 22])
    calls = []

    def sample(config, model, tokenizer, context, budget, seeds, *, added_stop=None):
        calls.append((context, budget, seeds, added_stop))
        if added_stop is not None:
            return [([11] * budget, "length", 0.1), ([12, 17], "eos", 0.1)]
        return [([13], "eos", 0.1)]

    monkeypatch.setattr(generation, "raw_group", sample)
    forced, natural = generation.generate_group(config, None, tokenizer, prefix_tokens, 1088 - 256, [42, 43])
    assert calls == [
        (prefix_tokens, 768, [42, 43], 17),
        (prefix_tokens + [11] * 768 + [21, 17, 22], 64, [seed(42, "answer")], None),
        (prefix_tokens + [12, 17, 22], 64, [seed(43, "answer")], None),
    ]
    assert forced.injected == [21, 17, 22]
    assert natural.injected == [22]
    assert forced.answer_forced and not natural.answer_forced
    assert forced.answer == natural.answer == [13]
