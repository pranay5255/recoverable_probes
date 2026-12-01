from time import perf_counter

from .config import PROMPT


def load_model(config, *, local_files_only=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = perf_counter()
    options = dict(revision=config.model_revision, local_files_only=local_files_only, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(config.model, **options)
    model = AutoModelForCausalLM.from_pretrained(
        config.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", **options
    ).eval().requires_grad_(False)
    return model, tokenizer, perf_counter() - start


def prompt_tokens(tokenizer, problem, template=PROMPT):
    return tokenizer.apply_chat_template([{"role": "user", "content": template.format(problem=problem)}],
                                         tokenize=True, add_generation_prompt=True, enable_thinking=True)


def architecture(model):
    return dict(layers=model.config.num_hidden_layers, hidden_size=model.config.hidden_size,
                vocab_size=model.config.vocab_size, model_type=model.config.model_type,
                dtype=str(model.dtype))
