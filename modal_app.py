import os
from pathlib import Path
from time import perf_counter

import modal

from lrr.config import Config

app = modal.App("latent-reasoning-recoverability")
model_cache = modal.Volume.from_name("lrr-model-cache", create_if_missing=True)
experiment_data = modal.Volume.from_name("lrr-experiment-data", create_if_missing=True)
volumes = {"/cache": model_cache, "/artifacts": experiment_data}
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_sync(extras=["gpu"], extra_options="--no-dev", uv_version="0.13.7")
    .env({"HF_HOME": "/cache/huggingface", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_python_source("lrr")
)
secrets = [modal.Secret.from_name(os.environ["LRR_HF_SECRET"])] if os.getenv("LRR_HF_SECRET") else []


@app.cls(image=image, gpu="A100-80GB", cpu=4, memory=32768, max_containers=4, timeout=3600,
         scaledown_window=60, volumes=volumes, secrets=secrets)
class Student:
    config_json: str = modal.parameter()

    @modal.enter()
    def initialize(self):
        import torch
        from nnsight import NNsight

        from lrr.model import load_model

        self.config = Config.model_validate_json(self.config_json)
        self.model, self.tokenizer, self.load_seconds = load_model(self.config)
        self.trace = NNsight(self.model)
        model_cache.commit()
        self.torch = torch

    @modal.method()
    def gpu_smoke(self, run_id):
        from lrr.model import architecture
        from lrr.storage import Store
        from lrr.telemetry import packages

        experiment_data.reload()
        store = Store("/artifacts", self.config, run_id)
        names = ["modal", "torch", "transformers", "accelerate", "nnsight", "math-verify", "datasets"]
        result = dict(revision=self.config.model_revision, architecture=architecture(self.model),
                      packages=packages(names), cuda=self.torch.cuda.is_available(), cuda_version=self.torch.version.cuda,
                      gpu=self.torch.cuda.get_device_name(), gpu_bytes=self.torch.cuda.get_device_properties(0).total_memory,
                      allocated=self.torch.cuda.max_memory_allocated(), reserved=self.torch.cuda.max_memory_reserved(),
                      model_load_seconds=self.load_seconds)
        marker = "gpu_infrastructure.json"
        store.json(marker, result, replace=True)
        experiment_data.commit()
        return result

    @modal.method()
    def rollout_smoke(self, problem):
        from lrr.generation import generate_group, generation_fields, rollout_request
        from lrr.model import prompt_tokens

        prompt = prompt_tokens(self.tokenizer, problem["problem"], self.config.prompt)
        r0 = rollout_request(self.config, problem, 0)
        r1 = rollout_request(self.config, problem, 1)
        def sample(seeds):
            cap = self.config.max_new_tokens if self.config.capped else 48
            rows = generate_group(self.config, self.model, self.tokenizer, prompt, cap, seeds)
            eos = self.model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else eos
            rows = [generation_fields(self.tokenizer, row) for row in rows]
            finish_ok = []
            for row in rows:
                tokens = row["generated_token_ids"]
                used = row["answer_token_count"] if self.config.capped else len(tokens)
                limit = self.config.answer_tokens if self.config.capped else cap
                finish_ok.append(tokens[-1] in eos if row["finish_reason"] == "eos" else used == limit and tokens[-1] not in eos)
            return [row["generated_token_ids"] for row in rows], all(finish_ok)

        seeds = [r0["seed"], r1["seed"]]
        a, finish_a = sample(seeds)
        b, finish_b = sample(seeds)
        return dict(seed_reproducible=a == b, varied=a[0] != a[1], finish_reasons=finish_a and finish_b,
                    prompt=self.tokenizer.decode(prompt, skip_special_tokens=False))

    @modal.method()
    def activation_smoke(self, requests):
        from lrr.activations import validation_sample

        return [validation_sample(self.model, self.trace, short, long) for short, long in requests]

    @modal.method()
    def shard(self, run_id, stage, shard_id, payload):
        from lrr.activations import extract_rollout
        from lrr.continuations import continuation_request, regenerate
        from lrr.generation import generate_group_with_retry, original, rollout_request
        from lrr.prefixes import exact_tokens
        from lrr.storage import Store, sidecar
        from lrr.telemetry import gpu_record
        from lrr.verifier import MISSING

        config = self.config
        start = perf_counter()
        self.torch.cuda.reset_peak_memory_stats()
        experiment_data.reload()
        store = Store("/artifacts", config, run_id)
        data = f"{stage}/shard_{shard_id}.parquet"
        record = f"telemetry/{stage}/{shard_id}.json"
        vector_path = f"residuals/shard_{shard_id}.npy"
        paths = [data, record] + ([vector_path] if stage == "prefixes" else [])
        def completed_shards():
            output = {}
            for rel in paths:
                path = store.root / rel
                output[rel] = (path.read_bytes(), sidecar(path).read_bytes())
            return output, store.read(record)

        if all(store.complete(path) for path in paths):
            return completed_shards()

        generated, prefill, retries, generation_seconds = 0, 0, 0, 0.0
        retry_token_bound = 0

        def samples(indices, seeds, ids, token_budget, record):
            nonlocal generated, prefill, retries, generation_seconds, retry_token_bound
            output = []
            for offset in range(0, len(seeds), 8):
                batch_indices, batch_seeds = indices[offset:offset + 8], seeds[offset:offset + 8]
                raw, repeated = generate_group_with_retry(config, self.model, self.tokenizer, ids, token_budget, batch_seeds)
                retries += repeated
                retry_token_bound += repeated * token_budget * len(batch_seeds)
                prefill += len(ids) * len(raw)
                for index, candidate in zip(batch_indices, raw, strict=True):
                    row = record(index, candidate)
                    generated += row["generated_token_count"]
                    generation_seconds += row["generation_duration"]
                    prefill += row.get("answer_prefill_token_count", 0)
                    if row["verification_status"] in MISSING:
                        retries += 1
                        # Re-grade the same independent sample without drawing from a different batch.
                        row = record(index, candidate)
                    output.append(row)
            return output

        if store.complete(data):
            rows = store.read(data)
            generated = sum(row.get("generated_token_count", 0) for row in rows)
            generation_seconds = sum(row.get("generation_duration", 0) for row in rows)
            prefill = sum((row.get("input_token_length", 0) or len(row.get("prompt_token_ids", [])))
                          + row.get("answer_prefill_token_count", 0) for row in rows)
        elif stage in {"rollouts", "allocation_rollouts"}:
            from lrr.model import prompt_tokens

            problem = payload
            prompt = prompt_tokens(self.tokenizer, problem["problem"], config.prompt)
            indices = list(range(config.rollouts)) if stage == "rollouts" else list(range(config.rollouts, config.rollouts + 8))
            seeds = [rollout_request(config, problem, index)["seed"] for index in indices]
            rows = samples(indices, seeds, prompt, config.max_new_tokens,
                           lambda i, raw: original(config, run_id, self.model, self.tokenizer, problem, i, generated=raw))
        elif stage == "prefixes":
            import numpy as np

            rollout, rows = payload
            rows, vectors, prefill = extract_rollout(self.model, self.tokenizer, self.trace, rollout, rows)
            for row in rows:
                if row["eligibility_status"] == "eligible":
                    row["activation_shard"] = vector_path

            def write(path):
                with path.open("wb") as file:
                    np.save(file, vectors, allow_pickle=False)

            store.save(vector_path, write)
            restored = np.load(store.root / vector_path, mmap_mode="r", allow_pickle=False)
            if not np.array_equal(vectors, restored):
                raise ValueError("Activation shard round-trip changed FP16 vectors")
        elif stage in {"continuations", "reliability"}:
            prefix, rollout, problem, indices = payload
            ids = exact_tokens(rollout, prefix["generated_prefix_length"])
            seeds = [continuation_request(config, prefix, index)["seed"] for index in indices]
            rows = samples(indices, seeds, ids, prefix["remaining_generation_budget"],
                           lambda i, raw: regenerate(config, run_id, self.model, self.tokenizer, prefix, rollout, problem,
                                                     i, generated=raw))
        else:
            raise ValueError(f"Unexpected stage {stage}")
        if not store.complete(data):
            store.parquet(data, rows)
        self.torch.cuda.synchronize()
        metrics = gpu_record(config, start, self.load_seconds, generated, prefill, retries, generation_seconds)
        metrics["budget_charge_generated_tokens"] = generated + retry_token_bound
        # Model initialization is charged once per process.
        metrics["wall_seconds"] += self.load_seconds
        metrics["estimated_usd"] += self.load_seconds / 3600 * config.gpu_usd_hour
        self.load_seconds = 0
        store.json(record, metrics)
        experiment_data.commit()
        return completed_shards()


@app.function(image=image, volumes=volumes, timeout=180)
def cache_restart(config_json, run_id):
    import json

    from huggingface_hub import snapshot_download

    from lrr.storage import Store

    config = Config.model_validate_json(config_json)
    model_cache.reload()
    experiment_data.reload()
    directory = Path(snapshot_download(config.model, revision=config.model_revision, local_files_only=True))
    index = directory / "model.safetensors.index.json"
    weights = (set(json.loads(index.read_text())["weight_map"].values())
               if index.is_file() else {"model.safetensors"})
    return dict(weights_cached=bool(weights) and all((directory / name).is_file() for name in weights),
                weight_files=len(weights), exact_revision=directory.name == config.model_revision,
                volume_read=Store("/artifacts", config, run_id, create=False).complete("gpu_infrastructure.json"))


def _launch(action, config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume):
    from lrr.orchestration import run_gpu
    from lrr.storage import digest, run_path

    run_path("/artifacts", run_id)
    if not dry_run:
        try:
            app.set_tags({"experiment": "LRR-001", "lrr_run": digest(run_id)[:32]})
        except modal.exception.Error:
            print("Run billing tag unavailable. GPU telemetry estimates remain enabled.", flush=True)
    run_gpu(action, Path(config), run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume,
            Student, experiment_data, cache_restart, app.app_id)


@app.local_entrypoint()
def smoke(config: str, run_id: str, dry_run: bool = False, max_gpu_hours: float = 1.0,
          max_generated_tokens: int = 200_000, max_concurrency: int = 1, resume: bool = False):
    _launch("smoke", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.local_entrypoint()
def generate(config: str, run_id: str, dry_run: bool = False, max_gpu_hours: float = 2.0,
             max_generated_tokens: int = 2_000_000, max_concurrency: int = 1, resume: bool = False):
    _launch("rollouts", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.local_entrypoint()
def extract(config: str, run_id: str, dry_run: bool = False, max_gpu_hours: float = 1.0,
            max_generated_tokens: int = 0, max_concurrency: int = 1, resume: bool = False):
    _launch("prefixes", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.local_entrypoint()
def regenerate(config: str, run_id: str, dry_run: bool = False, max_gpu_hours: float = 4.0,
               max_generated_tokens: int = 4_000_000, max_concurrency: int = 1, resume: bool = False):
    _launch("continuations", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)
