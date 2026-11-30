import pytest


def test_qwen_trace_and_hooks():
    torch = pytest.importorskip("torch")
    from nnsight import NNsight
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from lrr.activations import validated, validation_sample

    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, num_hidden_layers=2, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
    )).eval()
    result = validation_sample(model, NNsight(model), [1, 3, 4, 5], [1, 3, 4, 5, 8])
    assert result["position"] == 3
    assert result["shape"] == [2, 16]
    assert result["trace_logits_unchanged"] and result["hook_logits_unchanged"]
    assert all(validated(result[key]) for key in ("hooks", "causal", "storage"))


def test_entropy_and_self_certainty_use_raw_log_probabilities():
    import math

    torch = pytest.importorskip("torch")
    from lrr.features import summarize

    logits = torch.tensor([[[0.0, 0.0], [math.log(3), 0.0]]])
    features = summarize(logits, 1, [1], True)
    assert features["logp_mean"] == pytest.approx(-math.log(2))
    assert features["entropy_last"] == pytest.approx(-0.75 * math.log(0.75) - 0.25 * math.log(0.25))
    assert features["certainty_last"] == pytest.approx(-0.5 * (math.log(0.75) + math.log(0.25)) - math.log(2))
