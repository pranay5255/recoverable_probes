# Latent reasoning recoverability

LRR-001 measures whether a linear probe of a student model's residual stream can predict recovery from an incomplete math trajectory. The primary comparison is P3 against B7 on held-out all-failed MATH-500 problems. Both use confidence features and the question representation. P3 additionally uses the reasoning-prefix residual. See [SPEC.md](SPEC.md) for the hypotheses, gates, and decision criteria.

## Setup

Use Linux x86-64, Python 3.11, uv, an authenticated Modal workspace, and the HF CLI. Qwen3-4B and MATH-500 are public. Set `LRR_HF_SECRET` to the name of a Modal secret containing `HF_TOKEN` only if the remote container needs authenticated Hub access.

```bash
git clone https://github.com/pranay5255/recoverable_probes.git && cd recoverable_probes
uv python install 3.11
uv sync --locked --extra cpu-model
uv run --locked --extra cpu-model pytest -q -p no:cacheprovider
uv run --locked modal setup   # once per machine; authenticates the Modal CLI
uv run --locked lrr doctor --config configs/smoke.yaml --run-id lrr-batched-smoke
```

`make sync`, `make test`, and `make doctor` wrap the same commands. `.env.example` lists the optional environment variables. Nothing loads `.env` automatically, so export them in your shell. `LRR_ARTIFACTS` moves the local artifact root, and `LRR_HF_SECRET` names a Modal secret. The Modal volumes `lrr-model-cache` and `lrr-experiment-data` are created on first use.

The CPU-only model extra runs the small tracing and sampling tests. Local orchestration does not load the student weights. Modal builds the CUDA environment directly from `uv.lock` and caches the pinned checkpoint on `lrr-model-cache`. Per-run artifacts live under `artifacts/<run-id>` and in `lrr-experiment-data`.

## Smoke and pilot

```bash
hf download HuggingFaceH4/MATH-500 test.jsonl \
  --repo-type dataset --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be \
  --local-dir /tmp/lrr-math500

uv run --locked lrr prepare --config configs/smoke.yaml --run-id lrr-batched-smoke \
  --source /tmp/lrr-math500/test.jsonl
uv run --locked lrr smoke --config configs/smoke.yaml --run-id lrr-batched-smoke \
  --max-gpu-hours 1 --max-generated-tokens 100000 --max-concurrency 1
uv run --locked lrr validate --config configs/smoke.yaml --run-id lrr-batched-smoke
```

Smoke uses five training problems, 192 generated tokens per original rollout, and two continuations per eligible prefix. It includes truncated and correct originals to exercise the activation and regeneration stages. Smoke data is excluded from probe fitting and evidence decisions.

Once G0–G4 pass, prepare the separate pilot namespace. The pilot uses 100 training problems and measures feasibility in G5. The budget in the command below is an example. Apply the agreed limits to any empirical run.

```bash
uv run --locked lrr prepare --config configs/pilot.yaml --run-id lrr-pilot \
  --source /tmp/lrr-math500/test.jsonl --smoke-run lrr-batched-smoke
uv run --locked lrr resume --config configs/pilot.yaml --run-id lrr-pilot \
  --max-gpu-hours 12 --max-generated-tokens 20000000 --max-concurrency 2
```

G5 records failure frequency, truncation, grading integrity, and compute estimates. The grouped pilot probe analysis uses C=0.01, checkpoint 256, and the middle layer, chosen before pilot outcomes. The BF16 residual checks require cosine similarity at least 0.999 and relative numerical error at most 0.03. Activation extraction uses a separate forward pass per eligible prefix and stores only the requested vector at every layer and the final prompt vectors. The smoke permits validating the causal equivalence of earlier positions without enabling multi-checkpoint extraction.

When the 4,096-token pilot exceeds the truncation threshold, use `configs/pilot-8192.yaml` and a separate run ID for the development comparison. It preserves the training problems, per-rollout seeds, and sampler. For `lrr-pilot-8192`, the report reads the recorded baseline reference and exports matched rollout outcomes to `plot_data/development_budget_pairs.csv`. Compare the observed truncation rate and number of valid completed failures before selecting the full-run generation budget. G5 evaluates the measured rate unless the configuration explicitly records a `truncation_mitigation` with its empirical support.

The pinned Qwen3-1.7B fallback has a separate infrastructure profile. Qualify it with `lrr smoke --config configs/smoke-fallback.yaml --run-id lrr-fallback-smoke`. If the development pilot shows insufficient usable failures, prepare a separate run with `configs/pilot-fallback.yaml` and `--smoke-run lrr-fallback-smoke`. This profile uses the same 8,192-token budget and training problems as the longer 4B comparison. Model choice uses only development results, and activation and probe artifacts stay separate by model.

## Capped development calibration

Qualify `configs/smoke-capped.yaml` with run ID `lrr-capped-box-smoke`. Prepare both calibration configs with that smoke run and use `lrr resume` to generate and grade the 24 matched training problems per arm. The sampler prefills the opening box after the thinking phase. The first resume stops at the comparison. The initial draws have a combined ceiling of 307,200 generated tokens before retries.

The full sequence uses the MATH-500 file downloaded in [Smoke and pilot](#smoke-and-pilot). The limits below leave headroom over each arm's ceiling. The ceiling is 96 originals plus 48 continuations at the arm's total cap, which is 1,088 or 2,112 tokens.

```bash
SRC=/tmp/lrr-math500/test.jsonl

# 1. Qualify capped generation (G0–G4)
uv run --locked lrr prepare --config configs/smoke-capped.yaml --run-id lrr-capped-box-smoke --source $SRC
uv run --locked lrr smoke --config configs/smoke-capped.yaml --run-id lrr-capped-box-smoke \
  --max-gpu-hours 1 --max-generated-tokens 100000 --max-concurrency 1
uv run --locked lrr validate --config configs/smoke-capped.yaml --run-id lrr-capped-box-smoke

# 2. Generate and grade both arms; each resume stops at the comparison
for cap in 1024 2048; do
  uv run --locked lrr prepare --config configs/calibration-$cap.yaml --run-id lrr-capped-$cap \
    --source $SRC --smoke-run lrr-capped-box-smoke
  uv run --locked lrr resume --config configs/calibration-$cap.yaml --run-id lrr-capped-$cap \
    --max-gpu-hours 2 --max-generated-tokens 400000 --max-concurrency 1
done

# 3. Rank the arms
uv run --locked lrr compare-calibration --config configs/calibration-1024.yaml \
  --run-id lrr-capped-1024 --other-run lrr-capped-2048

# 4. Resume both arms again. The selected arm runs continuations and publishes its report.
#    The other arm publishes its report only.
for cap in 1024 2048; do
  uv run --locked lrr resume --config configs/calibration-$cap.yaml --run-id lrr-capped-$cap \
    --max-gpu-hours 2 --max-generated-tokens 400000 --max-concurrency 1
done
```

Resume the selected run to extract up to six 256-token prefixes from distinct primary problems, generate eight continuations per prefix, and publish its development report. Token and GPU limits are cumulative within each arm. The comparison and chosen prefix IDs are recorded in `calibration_comparison.json` and `calibration_screen.json`.

**Reference result.** These numbers are from the run on 2026-11-30 on an A100-SXM4-80GB. Batched sampling on a different GPU type or driver may not reproduce token-for-token.

| arm | correct / incorrect / no answer | forced answers | generated tokens | all-failed problems | eligible per M tokens |
| --- | --- | --- | --- | --- | --- |
| `lrr-capped-1024` | 32 / 61 / 3 | 95 | 98,954 | 14 | 141.5 |
| `lrr-capped-2048` | 47 / 46 / 3 | 80 | 190,067 | 8 | 42.1 |

`compare-calibration` selected `lrr-capped-1024`. All 96 rollouts were paired, and each pair shared its thinking prefix up to the shorter thinking length. The billed Modal cost was about $0.70 for the smoke run, $1.24 for the 1,024-token arm including continuations, and $1.51 for the 2,048-token arm. Run artifacts are not committed. Regenerate them with the commands above.

## Full experiment

Review `artifacts/lrr-pilot/pilot_summary.json` and the pilot report before approving the full budget. Run `lrr prepare` with the full config, a new run ID, `--smoke-run`, and the reviewed `--pilot-run`. Record the approved limits using `--approve-full --approved-gpu-hours <hours> --approved-generated-tokens <tokens>`. The full orchestrator requires the recorded approval and a passing G5. The current implementation generates fresh full-run shards.

Run the stages using the same `--config` and `--run-id` each time.

1. `lrr generate`
2. `lrr select-cohort`
3. `lrr extract`
4. `lrr regenerate`
5. `lrr label`
6. `lrr train-probes`
7. `lrr evaluate`
8. `lrr report --publish-artifacts`

Pass the approved `--max-gpu-hours`, `--max-generated-tokens`, and `--max-concurrency` to GPU commands. Token and wall-time limits are cumulative within a run. Check `lrr status` and `lrr validate` before restarting. Completed shards with matching checksums are reused, including those recovered from the Modal volume when running with `--resume`. Local `--dry-run` estimates stage size without starting a Modal app.

The corresponding native Modal CLI entrypoints are below. Each invocation starts an app with persistent worker containers and the stage enforces its prerequisites.

```bash
uv run --locked modal run modal_app.py::smoke --config configs/smoke.yaml --run-id lrr-batched-smoke
uv run --locked modal run modal_app.py::generate --config configs/pilot.yaml --run-id lrr-pilot
uv run --locked modal run modal_app.py::extract --config configs/pilot.yaml --run-id lrr-pilot
uv run --locked modal run modal_app.py::regenerate --config configs/pilot.yaml --run-id lrr-pilot
```

The first entrypoint exercises CUDA initialization, a fresh cache reader, rollout sampling, activation tracing, and continuation generation. The other entrypoints execute their respective remote work independently. Reports can be rebuilt with `lrr report` from stored artifacts, including `predictions.parquet`, `metrics.parquet`, and the exported `plot_data/` CSV files.

## Analysis choices and limitations

- For throughput, batched generation uses one deterministically seeded Torch generator per sequence. It applies the pinned Transformers temperature, top-k, and top-p transformations and independently samples each transformed distribution. Changing sampler requires a distinct smoke qualification and run configuration.
- The primary analysis fits binomial logistic regression with train-only scaling. Selection uses validation only. The frozen manifest fixes P3 and the matched B7 comparison, negative controls, and support thresholds before test scoring. Relative checkpoints and the all-incorrect cohort are exploratory.
- The evidence gate operationalizes adequate support as at least 20 all-failed held-out problems, at least five problems per outcome class, and at least 20 usable within-problem pairs across 10 problems. The GO criterion also requires within-problem ranking at least 0.55, at least 0.02 improvement over B7, and a clustered interval above zero.
- The K=32 reliability extension prioritizes primary development prefixes and fills remaining slots from the secondary cohort, up to 30 eligible prefixes. Fewer eligible examples limit interpretation and are visible in the artifact. No-answer and generated-length outcomes receive zero reward. Grading and infrastructure errors are missing observations.
- The inference-allocation replay respects actual generated lengths and applies a common token budget. Activation prefill and probe execution are reported separately. The original-prompt comparison uses fresh independently seeded samples collected in the full profile.
- GPU cost estimates use the configured A100-80GB rate and exclude CPU, memory, and idle billing. Modal jobs are tagged with the run hash recorded in `orchestration/`. Use `modal billing report --tag-names lrr_run --show-resources --json` to locate billed values when available. The report reads billed values from `billed_cost.json` with a completion marker. [Modal pricing](https://modal.com/pricing)
- Known ambiguous grading cases include multi-part answers, units, unparseable reference notation, and ambiguous intervals. The verifier selects the final box or an explicit final-answer line and records unresolved parser or comparison errors. It does not adjudicate ambiguous natural-language answers.

## Author

[@pranay5255](https://github.com/pranay5255) on GitHub · [@pranay5255](https://x.com/pranay5255) on X

## License

[MIT](LICENSE)
