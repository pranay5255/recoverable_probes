import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = 1


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def seed(*parts):
    return int(digest(parts)[:16], 16) & ((1 << 63) - 1)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_path(root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", run_id):
        raise ValueError("Invalid run ID")
    return Path(root) / run_id


@contextmanager
def temporary(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
    try:
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, obj):
    with temporary(path) as temp:
        temp.write_text(canonical(obj) + "\n")
        os.replace(temp, path)


def read_json(path):
    return json.loads(path.read_text())


def sidecar(path):
    return path.with_name(path.name + ".meta.json")


class Store:
    """A shard is visible only through a matching, verified completion marker."""

    def __init__(self, root, config, run_id, create=True):
        self.root = run_path(root, run_id)
        payload = config.model_dump(mode="json", exclude_none=True)
        if payload["sampler"] == "sequential":
            del payload["sampler"]  # The original sequential profile did not serialize this default.
        self.config_hash = digest(payload)
        self.run_id = run_id
        self.manifest = {"run_id": run_id, "config_hash": self.config_hash, "config": payload}
        manifest_path = self.root / "run_manifest.json"
        if manifest_path.exists() or create:
            self.json("run_manifest.json", self.manifest)

    def marker(self, rel):
        return {
            "artifact_id": digest([self.run_id, str(rel)]),
            "config_hash": self.config_hash,
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
        }

    def complete(self, rel):
        path = self.root / rel
        marker = sidecar(path)
        if not marker.exists():
            return False
        record = read_json(marker)
        if any(record.get(k) != v for k, v in self.marker(rel).items()):
            raise ValueError(f"Incompatible artifact {path}")
        if not path.is_file() or file_digest(path) != record.get("sha256"):
            raise ValueError(f"Missing or corrupt completed artifact {path}")
        return True

    def save(self, rel, writer, *, replace=False):
        path = self.root / rel
        complete = self.complete(rel)
        with temporary(path) as temp:
            writer(temp)
            checksum = file_digest(temp)
            if complete:
                if read_json(sidecar(path))["sha256"] == checksum:
                    return path
                if not replace:
                    raise ValueError(f"Refusing to overwrite completed artifact {path}")
            os.replace(temp, path)
            atomic_json(sidecar(path), {**self.marker(rel), "sha256": checksum})
        return path

    def json(self, rel, obj, *, replace=False):
        return self.save(rel, lambda path: path.write_text(canonical(obj) + "\n"), replace=replace)

    def parquet(self, rel, rows):
        rows = list(rows)
        if rows:
            columns = dict.fromkeys(key for row in rows for key in row)
            rows[0] = {key: rows[0].get(key) for key in columns}
        return self.save(rel, lambda path: pq.write_table(pa.Table.from_pylist(rows), path))

    def read(self, rel):
        if not self.complete(rel):
            raise FileNotFoundError(f"Incomplete artifact {rel}")
        path = self.root / rel
        if path.suffix == ".parquet":
            return pq.read_table(path).to_pylist()
        return read_json(path)

    def shards(self, stage):
        for path in sorted((self.root / stage).glob("shard_*.parquet")):
            rel = path.relative_to(self.root).as_posix()
            if self.complete(rel):
                yield from self.read(rel)
