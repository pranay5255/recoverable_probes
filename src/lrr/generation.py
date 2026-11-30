from time import perf_counter

from .config import PROMPT
from .model import prompt_tokens
from .storage import digest, seed
from .verifier import grade


def generate(model, tokenizer, input_ids, budget, rng_seed, sampling):
    import torch
    from transformers import GenerationConfig

    if budget <= 0:
        raise ValueError("Generation requires a positive budget")
    ids = torch.tensor([input_ids], dtype=torch.long, device=model.device)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    settings = GenerationConfig(
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, max_new_tokens=budget,
        use_cache=True, **sampling,
    )
    start = perf_counter()
    # One sequence per generate call. Restore RNG state before serving any subsequent request.
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device] if ids.is_cuda else []):
        torch.random.default_generator.manual_seed(rng_seed)
        if ids.is_cuda:
            torch.cuda.manual_seed(rng_seed)
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=settings)
    tokens = output[0, len(input_ids):].tolist()
    finish = "eos" if tokens and tokens[-1] in eos_ids else "length"
    if finish == "length" and len(tokens) != budget:
        raise RuntimeError("Generation stopped without EOS before exhausting its budget")
    return tokens, finish, perf_counter() - start


def generation_hash(config):
    payload = dict(model=config.model, revision=config.model_revision, prompt=PROMPT, thinking=True,
                   seed=config.seed, max_new_tokens=config.max_new_tokens, sampling=config.sampling)
    if config.sampler == "batched":
        payload["sampler"] = "independent_torch_inverse_cdf"
    return digest(payload)


def rollout_request(config, problem, index):
    rollout_id = digest([generation_hash(config), problem["problem_id"], index])
    return {"rollout_id": rollout_id, "seed": seed(config.seed, "rollout", problem["problem_id"], index)}


def decode(tokenizer, tokens):
    text = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    for marker in ("<|im_end|>", "<|endoftext|>"):
        text = text.removesuffix(marker)
    return text


def original(config, run_id, model, tokenizer, problem, index, *, verifier=grade, generated=None):
    request = rollout_request(config, problem, index)
    prompt = prompt_tokens(tokenizer, problem["problem"])
    tokens, finish, duration = generated or generate(model, tokenizer, prompt, config.max_new_tokens,
                                                     request["seed"], config.sampling)
    text = decode(tokenizer, tokens)
    close = tokenizer.convert_tokens_to_ids("</think>")
    final_start = tokens.index(close) + 1 if close in tokens else None
    return dict(run_id=run_id, problem_id=problem["problem_id"], split=problem["split"],
                **request, rollout_index=index, prompt_token_ids=prompt, generated_token_ids=tokens,
                generated_text=text, generated_token_count=len(tokens), **verifier(text, problem["answer"], finish),
                finish_reason=finish, generation_duration=duration, final_start=final_start,
                model_revision=config.model_revision, generation_config_hash=generation_hash(config))


def batched_generate(model, tokenizer, input_ids, budget, seeds, sampling):
    import torch
    from transformers import GenerationConfig, LogitsProcessorList
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    if budget <= 0 or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Sampling requires distinct RNG seeds and a positive token budget")
    warpers = LogitsProcessorList([
        TemperatureLogitsWarper(sampling["temperature"]),
        TopKLogitsWarper(sampling["top_k"]),
        TopPLogitsWarper(sampling["top_p"]),
    ])
    assert sampling["do_sample"] and sampling["min_p"] == 0
    generators = [torch.Generator(device=model.device).manual_seed(value) for value in seeds]
    draws = torch.stack([torch.rand(budget, generator=g, device=model.device) for g in generators], dim=1)
    ids = torch.tensor([input_ids] * len(seeds), dtype=torch.long, device=model.device)
    start_token = len(input_ids)

    def independent_sample(current, logits):
        filtered = warpers(current, logits)
        cdf = filtered.softmax(dim=-1).cumsum(dim=-1)
        total = cdf[:, -1]
        draw = torch.minimum(draws[current.shape[1] - start_token] * total, torch.nextafter(total, total * 0))
        chosen = torch.searchsorted(cdf.contiguous(), draw[:, None].contiguous(), right=True)
        # Transformers still manages KV cache, stopping, and per-row EOS padding.
        return torch.full_like(logits, -torch.inf).scatter_(1, chosen, 0)

    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    settings = GenerationConfig(
        bos_token_id=model.generation_config.bos_token_id, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
        max_new_tokens=budget, use_cache=True, do_sample=False,
    )
    start = perf_counter()
    with torch.inference_mode():
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=settings,
                                logits_processor=LogitsProcessorList([independent_sample]), use_model_defaults=False)
    elapsed = perf_counter() - start
    result = []
    for row in output[:, start_token:].tolist():
        stop = next((i for i, token in enumerate(row) if token in eos_ids), None)
        tokens = row if stop is None else row[:stop + 1]
        finish = "length" if stop is None else "eos"
        if stop is None and len(tokens) != budget:
            raise RuntimeError("Generation stopped early without EOS")
        result.append((tokens, finish, elapsed / len(seeds)))
    return result


def generate_group(config, model, tokenizer, input_ids, budget, seeds):
    if config.sampler == "batched":
        return batched_generate(model, tokenizer, input_ids, budget, seeds, config.sampling)
    return [generate(model, tokenizer, input_ids, budget, seed, config.sampling) for seed in seeds]


def generate_group_with_retry(config, model, tokenizer, input_ids, budget, seeds):
    import torch

    try:
        return generate_group(config, model, tokenizer, input_ids, budget, seeds), 0
    except torch.OutOfMemoryError:
        if model.device.type != "cuda":
            raise
    # The failed call's traceback no longer holds allocations when the cache is emptied.
    torch.cuda.empty_cache()
    return generate_group(config, model, tokenizer, input_ids, budget, seeds), 1
