import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from .storage import digest, file_digest

SIZES = {"train": 300, "validation": 100, "test": 100}
PUBLISHED_SOURCE_SHA256 = {"6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be":
                          "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"}


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def split_problems(rows, seed):
    # Collapse sparse difficulty strata to subject before each stratification.
    def strata(indices):
        labels = [(rows[i]["subject"], rows[i]["difficulty"]) for i in indices]
        counts = Counter(labels)
        return [str(label) if counts[label] >= 5 else label[0] for label in labels]

    def partition(indices, n, random_state):
        stratify = strata(indices)
        if min(Counter(stratify).values()) < 2:
            stratify = [rows[i]["subject"] for i in indices]
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=n, random_state=random_state)
        left, right = next(splitter.split(indices, stratify))
        return indices[left], indices[right]

    train, development = partition(np.arange(len(rows)), 200, seed)
    validation, test = partition(development, 100, seed + 1)
    rng = np.random.default_rng(seed)
    return {
        key: [rows[i]["problem_id"] for i in rng.permutation(indices)]
        for key, indices in zip(SIZES, (train, validation, test), strict=True)
    }


def validate_dataset(rows, splits):
    ids = [row["problem_id"] for row in rows]
    combined = [item for key in SIZES for item in splits[key]]
    if len(ids) != 500 or len(set(ids)) != 500 or len({normalize(r["problem"]) for r in rows}) != 500:
        raise ValueError("Expected 500 unique problems")
    if {key: len(value) for key, value in splits.items()} != SIZES or sorted(ids) != sorted(combined):
        raise ValueError("Invalid or overlapping splits")
    membership = {pid: key for key, values in splits.items() for pid in values}
    if not all(normalize(r["problem"]) and normalize(r["answer"]) and r["subject"] and r["difficulty"] > 0
               and r["split"] == membership[r["problem_id"]] for r in rows):
        raise ValueError("Missing problem metadata or inconsistent split assignment")


def prepare(config, store, source=None):
    if source is None:
        from huggingface_hub import hf_hub_download

        source = hf_hub_download(config.dataset, "test.jsonl", repo_type="dataset",
                                 revision=config.dataset_revision, token=False)
    source = Path(source)
    source_sha = file_digest(source)
    if source_sha != PUBLISHED_SOURCE_SHA256.get(config.dataset_revision):
        raise ValueError("Dataset file does not match the pinned official test split")
    raw = [json.loads(line) for line in source.read_text().splitlines()]
    rows = [
        {"problem_id": digest([config.dataset_revision, normalize(r["problem"])]),
         "problem": r["problem"], "answer": r["answer"], "solution": r.get("solution"),
         "subject": r["subject"], "difficulty": int(r["level"]), "original_id": r.get("unique_id")}
        for r in raw
    ]
    rows.sort(key=lambda r: r["problem_id"])
    splits = split_problems(rows, config.seed)
    membership = {pid: key for key, values in splits.items() for pid in values}
    for row in rows:
        row["split"] = membership[row["problem_id"]]
    validate_dataset(rows, splits)
    store.parquet("problems.parquet", rows)
    store.json("splits.json", splits)
    return store.json("dataset_manifest.json", {
        "dataset": config.dataset, "revision": config.dataset_revision, "source_sha256": source_sha,
        "content_sha256": digest(rows), "source_split": "test", "sizes": SIZES,
    })


def selection(config, store):
    splits = store.read("splits.json")
    ids = {
        "smoke": splits["train"][:5],
        "pilot": splits["train"][:100],
        "full": [pid for key in SIZES for pid in splits[key]],
    }[config.profile]
    rows = {r["problem_id"]: r for r in store.read("problems.parquet")}
    if config.calibration_levels is not None:
        ids = [pid for pid in splits["train"] if rows[pid]["difficulty"] in config.calibration_levels][:24]
        if len(ids) != 24:
            raise ValueError("Calibration requires 24 training problems at the selected levels")
    return [rows[pid] for pid in ids]
