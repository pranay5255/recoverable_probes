from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROMPT = (
    "Solve the following mathematical problem. Reason step by step and provide your final answer "
    "in LaTeX boxed notation.\n\nProblem: {problem}"
)
MODELS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: Literal["smoke", "pilot", "full"]
    model: str = "Qwen/Qwen3-4B"
    model_revision: str = MODELS["Qwen/Qwen3-4B"]
    dataset: str = "HuggingFaceH4/MATH-500"
    dataset_revision: str = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
    seed: int = 42
    max_new_tokens: int = Field(4096, gt=128)
    max_concurrency: int = Field(1, ge=1, le=4)
    rollouts: Literal[4] = 4
    fixed_checkpoints: tuple[int, ...] = (128, 256, 512)
    relative_checkpoints: bool = False
    continuations: Literal[2, 8] = 8
    sampler: Literal["sequential", "batched"] = "sequential"
    bootstrap_iterations: int = Field(2000, ge=2000)
    gpu_usd_hour: float = Field(gt=0)
    # User-supplied rationale recorded before a follow-up run.
    deviations: tuple[str, ...] = ()
    truncation_mitigation: str | None = None

    @model_validator(mode="after")
    def check(self):
        if self.model_revision != MODELS.get(self.model):
            raise ValueError("Use a pinned primary or development fallback checkpoint")
        if self.model != "Qwen/Qwen3-4B" and self.profile == "full" and not self.deviations:
            raise ValueError("Document the development-only selection of the fallback model")
        if tuple(sorted(set(self.fixed_checkpoints))) != self.fixed_checkpoints:
            raise ValueError("Checkpoints must be unique and increasing")
        if not self.fixed_checkpoints or not 0 < self.fixed_checkpoints[0] <= self.fixed_checkpoints[-1] < self.max_new_tokens:
            raise ValueError("Fixed checkpoints must lie inside the generation budget")
        if (self.profile == "smoke") != (self.continuations == 2):
            raise ValueError("Use two continuations for smoke and eight for science profiles")
        if self.profile == "smoke" and self.max_concurrency != 1:
            raise ValueError("Smoke uses one GPU worker")
        if self.profile == "smoke" and self.relative_checkpoints:
            raise ValueError("Qualify the fixed-checkpoint pipeline in smoke first")
        if self.truncation_mitigation is not None and not self.truncation_mitigation.strip():
            raise ValueError("Describe the truncation mitigation and its empirical support")
        return self

    @property
    def sampling(self):
        return dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate(yaml.safe_load(path.read_text()))
