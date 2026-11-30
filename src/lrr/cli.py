import json
import re
import subprocess
import sys
from pathlib import Path
from time import time_ns
from typing import Annotated

import typer

from .config import Config
from .dataset import prepare as prepare_data
from .gates import gate_path, require, verify_dataset
from .orchestration import label as construct_labels
from .orchestration import root_path, run_gpu, select_cohort as choose_cohort, upload_local
from .storage import Store, file_digest, read_json
from .telemetry import CREDENTIAL_PATTERN, local_peak_bytes, packages

app = typer.Typer(no_args_is_help=True, add_completion=False)
ConfigPath = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)]
RunID = Annotated[str, typer.Option("--run-id")]
DryRun = Annotated[bool, typer.Option("--dry-run")]
GPUHours = Annotated[float, typer.Option("--max-gpu-hours", min=0.01)]
Tokens = Annotated[int, typer.Option("--max-generated-tokens", min=0)]
Concurrency = Annotated[int, typer.Option("--max-concurrency", min=1, max=4)]


def show(value):
    typer.echo(json.dumps(value, indent=2, sort_keys=True))


def context(config, run_id, *, create=True):
    settings = Config.load(config)
    return settings, Store(root_path(), settings, run_id, create=create)


def known_run(run_id):
    from .storage import run_path

    manifest = run_path(root_path(), run_id) / "run_manifest.json"
    settings = Config.model_validate(read_json(manifest)["config"])
    return settings, Store(root_path(), settings, run_id, create=False)


def qualify(config, store, smoke_run):
    source_cfg, source = known_run(smoke_run)
    if (source_cfg.profile != "smoke" or source_cfg.model_revision != config.model_revision
            or source_cfg.dataset_revision != config.dataset_revision or source_cfg.sampler != config.sampler):
        raise ValueError("Qualification must come from a smoke run with the same revisions and sampler")
    require(source, 0, 1, 2, 3, 4)
    for n in (0, 2, 3, 4):
        path = gate_path(n)
        evidence = source.read(path)
        store.json(path, {**evidence, "qualified_by": smoke_run, "source_config_hash": source.config_hash,
                          "source_gate_sha256": file_digest(source.root / path)})
    gpu = source.read("gpu_infrastructure.json")
    store.json("model_architecture.json", gpu["architecture"])
    store.json("qualification.json", {"smoke_run": smoke_run, "model_revision": config.model_revision,
                                    "dataset_revision": config.dataset_revision, "packages": gpu["packages"]})


def gpu(action, config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume):
    if dry_run:
        mapped = {"generate": "rollouts", "extract": "prefixes", "regenerate": "continuations"}
        return run_gpu(mapped.get(action, action), config, run_id, True, max_gpu_hours, max_generated_tokens,
                       max_concurrency, resume)
    argv = [sys.executable, "-m", "modal", "run", f"modal_app.py::{action}",
            "--config", str(config), "--run-id", run_id, "--max-gpu-hours", str(max_gpu_hours),
            "--max-generated-tokens", str(max_generated_tokens), "--max-concurrency", str(max_concurrency)]
    if resume:
        argv.append("--resume")
    _, store = context(config, run_id)
    log = store.root / "logs" / f"{action}_{time_ns()}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("w", buffering=1) as stream, subprocess.Popen(
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    ) as process:
        for line in process.stdout:
            line = re.sub(CREDENTIAL_PATTERN, "[redacted credential]", line)
            stream.write(line)
            typer.echo(line, nl=False)
        if process.wait():
            raise typer.Exit(process.returncode)


@app.command()
def doctor(config: ConfigPath, run_id: RunID):
    settings, store = context(config, run_id)
    versions = packages(["lrr", "modal", "datasets", "huggingface-hub", "math-verify", "pyarrow"])
    cli = {}
    for name, command in [("modal_cli", [sys.executable, "-m", "modal", "profile", "current"]),
                          ("hf_cli", ["hf", "auth", "whoami"]), ("uv_lock", ["uv", "lock", "--check"])]:
        try:
            cli[name] = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=30).returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            cli[name] = False
    data = dict(python=sys.version.split()[0], package_versions=versions, cli=cli, profile=settings.profile,
                local_peak_bytes=local_peak_bytes(), lock_sha256=file_digest(Path("uv.lock")))
    store.json("doctor.json", data, replace=True)
    show(data)


@app.command()
def prepare(config: ConfigPath, run_id: RunID,
            source: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
            smoke_run: Annotated[str | None, typer.Option()] = None,
            pilot_run: Annotated[str | None, typer.Option()] = None,
            approve_full: Annotated[bool, typer.Option()] = False,
            approved_gpu_hours: Annotated[float | None, typer.Option(min=0.01)] = None,
            approved_generated_tokens: Annotated[int | None, typer.Option(min=1)] = None):
    settings, store = context(config, run_id)
    if not store.complete("dataset_manifest.json"):
        prepare_data(settings, store, source)
    show(verify_dataset(settings, store))
    if smoke_run:
        qualify(settings, store, smoke_run)
    if pilot_run or approve_full:
        if settings.profile != "full" or not (pilot_run and approve_full and approved_gpu_hours and approved_generated_tokens):
            raise typer.BadParameter("Full execution requires the reviewed pilot and explicitly approved GPU-hour and token limits")
        pilot_cfg, pilot = known_run(pilot_run)
        require(pilot, 5)
        if (pilot_cfg.profile != "pilot" or pilot_cfg.model_revision != settings.model_revision
                or pilot_cfg.dataset_revision != settings.dataset_revision
                or pilot_cfg.max_new_tokens != settings.max_new_tokens or pilot_cfg.seed != settings.seed
                or pilot_cfg.sampler != settings.sampler):
            raise ValueError("Pilot and full generation settings differ")
        evidence = pilot.read(gate_path(5))
        store.json(gate_path(5), {**evidence, "source_run": pilot_run,
                                 "source_gate_sha256": file_digest(pilot.root / gate_path(5))})
        store.json("full_approval.json", {"approved": True, "pilot_run": pilot_run,
                                         "max_gpu_hours": approved_gpu_hours, "max_generated_tokens": approved_generated_tokens,
                                         "pilot_summary_sha256": file_digest(pilot.root / "pilot_summary.json")})


@app.command()
def smoke(config: ConfigPath, run_id: RunID, dry_run: DryRun = False, max_gpu_hours: GPUHours = 1.0,
          max_generated_tokens: Tokens = 200_000, max_concurrency: Concurrency = 1, resume: bool = False):
    gpu("smoke", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.command()
def generate(config: ConfigPath, run_id: RunID, dry_run: DryRun = False, max_gpu_hours: GPUHours = 2.0,
             max_generated_tokens: Tokens = 2_000_000, max_concurrency: Concurrency = 1, resume: bool = False):
    gpu("generate", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.command()
def select_cohort(config: ConfigPath, run_id: RunID):
    settings, store = context(config, run_id)
    rows = choose_cohort(settings, store)
    show({"rollouts": len(rows), "primary": sum(r["cohort"] == "primary" for r in rows)})


@app.command()
def extract(config: ConfigPath, run_id: RunID, dry_run: DryRun = False, max_gpu_hours: GPUHours = 1.0,
            max_generated_tokens: Tokens = 0, max_concurrency: Concurrency = 1, resume: bool = False):
    gpu("extract", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.command()
def regenerate(config: ConfigPath, run_id: RunID, dry_run: DryRun = False, max_gpu_hours: GPUHours = 4.0,
               max_generated_tokens: Tokens = 4_000_000, max_concurrency: Concurrency = 1, resume: bool = False):
    gpu("regenerate", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, resume)


@app.command()
def label(config: ConfigPath, run_id: RunID):
    settings, store = context(config, run_id)
    rows = construct_labels(settings, store)
    show({"prefixes": len(rows), "complete_recovery": sum(r["complete_recovery"] for r in rows),
          "complete_consistency": sum(r["complete_consistency"] for r in rows)})


@app.command()
def train_probes(config: ConfigPath, run_id: RunID):
    from .pilot import assess
    from .probes import train_probes as fit

    settings, store = context(config, run_id)
    if settings.profile == "smoke":
        raise ValueError("Smoke data is for implementation validation only")
    require(store, 0, 1, 2, 3, 4)
    fit(settings, store)
    if settings.profile == "pilot":
        show(assess(settings, store))
    else:
        show(store.read(gate_path(6)))


@app.command()
def evaluate(config: ConfigPath, run_id: RunID):
    from .evaluation import evaluate as score

    settings, store = context(config, run_id)
    result = score(settings, store)
    show({"decision": result["decision"], "support": result["support"]})


@app.command()
def report(config: ConfigPath, run_id: RunID, publish_artifacts: bool = False):
    from .reporting import report as render

    settings, store = context(config, run_id)
    result = render(settings, store)
    if publish_artifacts:
        import modal

        upload_local(modal.Volume.from_name("lrr-experiment-data"), store)
    show({"report": str(store.root / "report.html"), "gate": result["status"]})


@app.command()
def status(config: ConfigPath, run_id: RunID):
    _, store = context(config, run_id, create=False)
    show(dict(run_id=run_id, config_hash=store.config_hash,
              gates={f"G{n}": store.read(gate_path(n))["status"] if store.complete(gate_path(n)) else "PENDING"
                     for n in range(9)},
              shards={stage: len(list((store.root / stage).glob("shard_*.parquet.meta.json")))
                      for stage in ("rollouts", "prefixes", "continuations", "reliability")}))


@app.command()
def validate(config: ConfigPath, run_id: RunID):
    _, store = context(config, run_id, create=False)
    completed, incomplete = 0, []
    if not store.complete("run_manifest.json"):
        raise typer.BadParameter("Unknown run ID")
    for path in store.root.rglob("*"):
        if not path.is_file() or path.name.startswith(".") or path.parent.name in {"failures", "logs"}:
            continue
        if path.name.endswith(".meta.json"):
            rel = path.relative_to(store.root).as_posix().removesuffix(".meta.json")
            completed += int(store.complete(rel))
        elif not store.complete(path.relative_to(store.root).as_posix()):
            incomplete.append(path.relative_to(store.root).as_posix())
    show({"validated_artifacts": completed, "incomplete_artifacts": incomplete})
    status(config, run_id)
    if incomplete:
        raise typer.Exit(1)


@app.command()
def resume(config: ConfigPath, run_id: RunID, dry_run: DryRun = False, max_gpu_hours: GPUHours = 12.0,
           max_generated_tokens: Tokens = 20_000_000, max_concurrency: Concurrency = 1):
    settings, store = context(config, run_id, create=False)
    if settings.profile == "smoke":
        if not (store.complete(gate_path(4)) and store.read(gate_path(4))["status"] == "PASS"):
            gpu("smoke", config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, True)
        return
    for action, after, next_stage in (("generate", "cohort.parquet", select_cohort),
                                       ("extract", "prefix_index.parquet", None),
                                       ("regenerate", "labels.parquet", label)):
        if not store.complete(after):
            gpu(action, config, run_id, dry_run, max_gpu_hours, max_generated_tokens, max_concurrency, True)
            if dry_run:
                return
            if next_stage:
                next_stage(config, run_id)
    if dry_run:
        show({"run_id": run_id, "gpu_stages": "complete"})
        return
    train_probes(config, run_id)
    if settings.profile == "full":
        evaluate(config, run_id)
    report(config, run_id, publish_artifacts=True)
