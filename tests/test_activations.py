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
