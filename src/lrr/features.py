STRUCTURAL = ["prefix_length", "prompt_length", "repeat_unigram", "repeat_bigram", "thinking_open"]
ENTROPY = ["entropy_last", "entropy_mean", "entropy_std", "entropy_last32", "entropy_last64", "entropy_trend"]
CERTAINTY = ["certainty_mean", "certainty_last", "certainty_last32"]
LIKELIHOOD = ["logp_mean", "logp_min", "nll_mean", "max_probability", "probability_margin"]
CHEAP = STRUCTURAL + ENTROPY + CERTAINTY + LIKELIHOOD


def summarize(logits, prompt_length, generated, thinking_open):
    import torch

    # Positions P through P+t-1 describe the next-token distribution after each reasoning token.
    # The corresponding likelihood starts one position earlier and scores observed tokens only.
    log_probs = logits[0, prompt_length - 1:].float().log_softmax(dim=-1)
    scores = log_probs[:-1].gather(1, torch.tensor(generated, device=logits.device)[:, None]).flatten()
    predicted = log_probs[1:]
    probabilities = predicted.exp()
    entropy = -(probabilities * predicted).sum(dim=-1)
    certainty = -predicted.mean(dim=-1) - torch.log(torch.tensor(predicted.shape[-1], device=logits.device))
    first, second = probabilities[-1].topk(2).values
    positions = torch.arange(len(generated), dtype=torch.float32, device=logits.device)
    centered = positions - positions.mean()
    trend = (centered * entropy).sum() / centered.square().sum().clamp_min(1)
    bigrams = set(zip(generated, generated[1:]))
    return dict(zip(CHEAP, map(float, [
        len(generated), prompt_length, 1 - len(set(generated)) / len(generated),
        1 - len(bigrams) / max(1, len(generated) - 1) if len(generated) > 1 else 0,
        thinking_open, entropy[-1], entropy.mean(), entropy.std(unbiased=False), entropy[-32:].mean(),
        entropy[-64:].mean(), trend, certainty.mean(), certainty[-1], certainty[-32:].mean(),
        scores.mean(), scores.min(), -scores.mean(), first, first - second,
    ]), strict=True))
