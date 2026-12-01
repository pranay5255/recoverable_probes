from dataclasses import dataclass
from time import perf_counter

from .config import BOXED_ANSWER_PREFIX, STOP_THINKING
from .model import prompt_tokens
from .storage import digest, seed
from .verifier import grade


def stop_ids(model, added_stop):
    eos = model.generation_config.eos_token_id
    native = [eos] if isinstance(eos, int) else list(eos)
    return list(dict.fromkeys([*native, added_stop])) if added_stop is not None else eos


def generate(model, tokenizer, input_ids, budget, rng_seed, sampling, *, added_stop=None):
    import torch
    from transformers import GenerationConfig

    if budget <= 0:
        raise ValueError("Generation requires a positive budget")
    ids = torch.tensor([input_ids], dtype=torch.long, device=model.device)
    eos = stop_ids(model, added_stop)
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
    payload = dict(model=config.model, revision=config.model_revision, prompt=config.prompt, thinking=True,
                   seed=config.seed, max_new_tokens=config.max_new_tokens, sampling=config.sampling)
    if config.capped:
        payload.update(thinking_tokens=config.thinking_tokens, answer_tokens=config.answer_tokens,
                       stop_thinking=STOP_THINKING, answer_prefix=BOXED_ANSWER_PREFIX, verifier="boxed_final")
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


@dataclass
class CappedSample:
    thought: list[int]
    answer: list[int]
    injected: list[int]
    finish: str
    duration: float
    answer_prefill: int
    answer_forced: bool


def generation_fields(tokenizer, generated, prefix=()):
    if isinstance(generated, CappedSample):
        tokens = generated.thought + generated.answer
        return dict(generated_token_ids=tokens, generated_token_count=len(tokens),
                    generated_text=decode(tokenizer, [*prefix, *generated.thought, *generated.injected, *generated.answer]),
                    finish_reason=generated.finish, generation_duration=generated.duration,
                    thinking_token_count=len(generated.thought), answer_token_count=len(generated.answer),
                    answer_forced=generated.answer_forced, injected_token_ids=generated.injected,
                    answer_prefill_token_count=generated.answer_prefill)
    tokens, finish, duration = generated
    return dict(generated_token_ids=tokens, generated_token_count=len(tokens),
                generated_text=decode(tokenizer, [*prefix, *tokens]), finish_reason=finish, generation_duration=duration)


def sample_one(config, model, tokenizer, context, budget, rng_seed):
    if config.capped:
        return generate_group(config, model, tokenizer, context, budget, [rng_seed])[0]
    return generate(model, tokenizer, context, budget, rng_seed, config.sampling)


def original(config, run_id, model, tokenizer, problem, index, *, verifier=grade, generated=None):
    request = rollout_request(config, problem, index)
    prompt = prompt_tokens(tokenizer, problem["problem"], config.prompt)
    generated = generated or sample_one(config, model, tokenizer, prompt, config.max_new_tokens, request["seed"])
    fields = generation_fields(tokenizer, generated)
    tokens = fields["generated_token_ids"]
    close = tokenizer.convert_tokens_to_ids("</think>")
    final_start = (len(generated.thought) if fields.get("answer_forced")
                   else tokens.index(close) + 1 if close in tokens else None)
    grading_options = {"boxed_only": True} if config.capped else {}
    return dict(run_id=run_id, problem_id=problem["problem_id"], split=problem["split"],
                **request, rollout_index=index, prompt_token_ids=prompt, **fields, final_start=final_start,
                **verifier(fields["generated_text"], problem["answer"], fields["finish_reason"], **grading_options),
                model_revision=config.model_revision, generation_config_hash=generation_hash(config))


def batched_generate(model, tokenizer, input_ids, budget, seeds, sampling, *, added_stop=None):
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

    eos = stop_ids(model, added_stop)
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


def raw_group(config, model, tokenizer, input_ids, budget, seeds, *, added_stop=None):
    if config.sampler == "batched":
        return batched_generate(model, tokenizer, input_ids, budget, seeds, config.sampling, added_stop=added_stop)
    return [generate(model, tokenizer, input_ids, budget, rng_seed, config.sampling, added_stop=added_stop)
            for rng_seed in seeds]


def generate_group(config, model, tokenizer, input_ids, budget, seeds):
    if not config.capped:
        return raw_group(config, model, tokenizer, input_ids, budget, seeds)

    thinking_left = budget - config.answer_tokens
    if not 0 < thinking_left <= config.thinking_tokens:
        raise ValueError("Capped sampling requires a prefix within the thinking budget")
    close = tokenizer.convert_tokens_to_ids("</think>")
    directive = tokenizer.encode(STOP_THINKING + BOXED_ANSWER_PREFIX, add_special_tokens=False)
    answer_prefix = tokenizer.encode(BOXED_ANSWER_PREFIX, add_special_tokens=False)
    if directive.count(close) != 1:
        raise ValueError("The stop-thinking prompt requires a unique native Qwen delimiter")
    thoughts = raw_group(config, model, tokenizer, input_ids, thinking_left, seeds, added_stop=close)
    result = []
    for (thought, finish, duration), rng_seed in zip(thoughts, seeds, strict=True):
        if finish == "eos" and thought[-1] != close:
            result.append(CappedSample(thought, [], [], finish, duration, 0, False))
            continue
        forced = finish == "length"
        injected = directive if forced else answer_prefix
        answer_context = input_ids + thought + injected
        (answer, finish, elapsed), = raw_group(config, model, tokenizer, answer_context, config.answer_tokens,
                                               [seed(rng_seed, "answer")])
        result.append(CappedSample(thought, answer, injected, finish, duration + elapsed, len(answer_context), forced))
    return result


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
