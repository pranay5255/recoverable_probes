import resource
from importlib.metadata import version
from time import perf_counter

CREDENTIAL_PATTERN = r"(?i)(?:\bhf_[a-z0-9]{24,}\b|\b(?:MODAL_TOKEN_SECRET|HF_TOKEN)\s*[:=]\s*[^\s<>]{24,})"


def packages(names):
    return {name: version(name) for name in names}


def local_peak_bytes():
    # Linux reports the maximum resident set size in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def gpu_record(config, start, load_seconds, generated, prefill, retries=0, generation_seconds=0):
    import torch

    elapsed = perf_counter() - start
    return dict(gpu=torch.cuda.get_device_name(), peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), model_load_seconds=load_seconds,
                generated_tokens=generated, prefill_tokens=prefill, generation_seconds=generation_seconds,
                generation_tokens_per_second=generated / generation_seconds if generation_seconds else None,
                wall_seconds=elapsed, retries=retries, estimated_usd=elapsed / 3600 * config.gpu_usd_hour)
