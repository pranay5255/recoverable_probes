import numpy as np

from .features import summarize
from .prefixes import exact_tokens
from .reference_hooks import extract_native
from .storage import digest

MIN_COSINE = 0.999
MAX_REL_ERROR = 0.03


def forward_args(model, ids):
    import torch

    tokens = torch.tensor([ids], dtype=torch.long, device=model.device)
    return dict(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False)


def extract_trace(trace_model, arguments, position, *, logits_from=None):
    import torch
    from nnsight import save

    with torch.inference_mode():
        with trace_model.trace(arguments["input_ids"], attention_mask=arguments["attention_mask"], use_cache=False):
            saved_vectors = save([
                layer.output[0, position].detach().clone()
                for layer in trace_model.model.layers
            ])
            if logits_from is not None:
                saved_logits = save(trace_model.output.logits[:, logits_from:].detach())
        return torch.stack(saved_vectors), saved_logits if logits_from is not None else None


def comparison(first, second):
    import torch

    a, b = first.float().reshape(-1, first.shape[-1]), second.float().reshape(-1, second.shape[-1])
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    relative = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
    return dict(min_cosine=float(cosine.min()), max_relative_error=float(relative.max()),
                shape_match=first.shape == second.shape, dtype_match=first.dtype == second.dtype)


def validated(observation):
    return (observation["shape_match"] and observation["dtype_match"]
            and observation["min_cosine"] >= MIN_COSINE and observation["max_relative_error"] <= MAX_REL_ERROR)


def validation_sample(model, trace_model, short, long):
    import torch

    if not short or long[:len(short)] != short or len(long) <= len(short):
        raise ValueError("Expected an earlier position in the same causal sequence")
    kwargs = forward_args(model, short)
    position = len(short) - 1
    traced, logits = extract_trace(trace_model, kwargs, position, logits_from=0)
    native, hooked_logits = extract_native(model, kwargs, position)
    later, _ = extract_trace(trace_model, forward_args(model, long), position)
    with torch.inference_mode():
        plain = model(**kwargs).logits
    stored = traced.to(torch.float16).float()
    storage = comparison(stored, traced.float())
    return dict(hooks=comparison(traced, native), causal=comparison(traced, later),
                trace_logits_unchanged=torch.equal(logits, plain), hook_logits_unchanged=torch.equal(hooked_logits, plain),
                storage=storage, finite=bool(torch.isfinite(traced).all()), shape=list(traced.shape),
                dtype=str(traced.dtype), position=position, short_length=len(short), long_length=len(long))


def extract_rollout(model, tokenizer, trace_model, rollout, rows):
    output, vectors, prefill = [], [], 0
    prompt = rollout["prompt_token_ids"]
    question, _ = extract_trace(trace_model, forward_args(model, prompt), len(prompt) - 1)
    vectors.append(question.half().cpu().numpy())
    prefill += len(prompt)
    close = tokenizer.convert_tokens_to_ids("</think>")
    for row in rows:
        row = dict(row)
        if row["eligibility_status"] == "eligible":
            ids = exact_tokens(rollout, row["generated_prefix_length"])
            if digest(ids) != row["prefix_token_hash"] or len(ids) != row["input_token_length"]:
                raise ValueError("Activation input does not match stored prefix")
            residual, logits = extract_trace(trace_model, forward_args(model, ids), len(ids) - 1,
                                             logits_from=len(prompt) - 1)
            generated = ids[len(prompt):]
            row["features"] = summarize(logits, 1, generated, close not in generated)
            row["features"]["prompt_length"] = len(prompt)
            row["activation_row_index"] = len(vectors)
            row["question_row_index"] = 0
            vectors.append(residual.half().cpu().numpy())
            prefill += len(ids)
        output.append(row)
    values = np.stack(vectors)
    expected = (model.config.num_hidden_layers, model.config.hidden_size)
    if values.shape[1:] != expected or not np.isfinite(values).all():
        raise ValueError("Unexpected activation shape or nonfinite activation")
    return output, values, prefill


def load_layer(root, rows, layer, field):
    """Gather one layer across mmap-backed float16 shards into a float32 matrix."""
    by_shard = {}
    for i, row in enumerate(rows):
        by_shard.setdefault(row["activation_shard"], []).append((i, row[field]))
    result = None
    for shard, indices in by_shard.items():
        arr = np.load(root / shard, mmap_mode="r", allow_pickle=False)
        if result is None:
            result = np.empty((len(rows), arr.shape[-1]), dtype=np.float32)
        dest, source = zip(*indices)
        result[list(dest)] = arr[list(source), layer, :]
    return result
