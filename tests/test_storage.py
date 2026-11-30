from pathlib import Path

import pytest

from lrr.config import Config
from lrr.storage import Store


def test_resume_checks_hashes_and_config(tmp_path):
    cfg = Config.load(Path("configs/smoke.yaml"))
    store = Store(tmp_path, cfg, "test")
    store.json("shard.json", {"x": 42})
    reopened = Store(tmp_path, cfg, "test")
    assert reopened.complete("shard.json")
    with pytest.raises(ValueError, match="overwrite"):
        reopened.json("shard.json", {"x": 17})
    with pytest.raises(ValueError, match="Incompatible"):
        Store(tmp_path, cfg.model_copy(update={"seed": 7}), "test")
    (store.root / "shard.json").write_text("{}")
    with pytest.raises(ValueError, match="corrupt"):
        reopened.complete("shard.json")


def test_parquet_keeps_columns_from_later_rows(tmp_path):
    store = Store(tmp_path, Config.load(Path("configs/smoke.yaml")), "test")
    store.parquet("index.parquet", [{"prefix": 1}, {"prefix": 2, "features": {"entropy": 1.0}}])
    assert store.read("index.parquet")[1]["features"] == {"entropy": 1.0}
